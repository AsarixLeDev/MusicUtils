#!/usr/bin/env python3
# inpainting/train_voice_inpainter_v2.py
# Clean, robust voice inpainting trainer with core-gated time loss,
# polar/absolute heads, scheduleable weights, and safe TF alignment.

import argparse, json, math, random
from pathlib import Path
import numpy as np
import soundfile as sf

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from torch.amp import autocast, GradScaler


# ----------------- small utils -----------------
def latest_ckpt_path(ckpt_dir: str, pattern: str = "inpaint_epoch*.pt"):
    d = Path(ckpt_dir)
    if not d.is_dir():
        return None
    ckpts = list(d.glob(pattern))
    if not ckpts:
        return None
    # Pick the most recent by modification time
    return max(ckpts, key=lambda p: p.stat().st_mtime)


def log(x):
    print(x, flush=True)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def masked_mae(y_hat: torch.Tensor, clean: torch.Tensor, m_t: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute error between y_hat and clean restricted to time samples
    where m_t == 1.

    y_hat, clean: [B, 2, T]
    m_t:         [B, T] or [B, 1, T] (0/1 mask in time)
    """
    mask = m_t
    diff = (y_hat - clean).abs() * mask
    return diff.sum() / (mask.sum() * y_hat.size(1) + 1e-8)


def piecewise_schedule(pairs, epoch):
    """
    pairs: list of [epoch, value] sorted by epoch.
    Returns the value active at `epoch`. If the value is numeric, returns float(value);
    otherwise returns value as-is (e.g., strings like 'resid'/'ratio').
    """
    if not pairs:
        return None
    v = pairs[0][1]
    for e, val in pairs:
        if epoch >= int(e):
            v = val
        else:
            break
    # Try to cast numerics to float; leave non-numerics (e.g. strings) unchanged
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# ----------------- metrics / losses -----------------
def _stft(x, n, h, win):  # x: [B,T] real
    # keep fp32 for numerics even if AMP is on
    with autocast("cuda", enabled=False):
        return torch.stft(x, n, h, window=win, return_complex=True)


def mrstft_mag_loss(wav_est, wav_ref, ffts, hops, winbank):
    loss = 0.0
    for n, h in zip(ffts, hops):
        w = winbank[n]
        Se0 = _stft(wav_est[:, 0, :], n, h, w).abs()
        Sr0 = _stft(wav_ref[:, 0, :], n, h, w).abs()
        Se1 = _stft(wav_est[:, 1, :], n, h, w).abs()
        Sr1 = _stft(wav_ref[:, 1, :], n, h, w).abs()
        loss += F.l1_loss(Se0, Sr0) + F.l1_loss(Se1, Sr1)
    return loss / max(1, len(ffts))


def mrstft_cpx_loss(wav_est, wav_ref, ffts, hops, winbank):
    loss = 0.0
    for n, h in zip(ffts, hops):
        w = winbank[n]
        Se0 = _stft(wav_est[:, 0, :], n, h, w)
        Sr0 = _stft(wav_ref[:, 0, :], n, h, w)
        Se1 = _stft(wav_est[:, 1, :], n, h, w)
        Sr1 = _stft(wav_ref[:, 1, :], n, h, w)
        loss += (
            F.l1_loss(Se0.real, Sr0.real)
            + F.l1_loss(Se0.imag, Sr0.imag)
            + F.l1_loss(Se1.real, Sr1.real)
            + F.l1_loss(Se1.imag, Sr1.imag)
        )
    return loss / max(1, len(ffts))


def si_sdr_batch(estimate: torch.Tensor, reference: torch.Tensor, eps=1e-8) -> torch.Tensor:
    """
    Per-sample SI-SDR (dB), averaged over channels.
    estimate, reference: [B, C, T]
    """
    B, C, T = estimate.shape
    e = estimate.reshape(B * C, T)
    r = reference.reshape(B * C, T)
    ref_energy = (r ** 2).sum(dim=1, keepdim=True) + eps
    scale = (e * r).sum(dim=1, keepdim=True) / ref_energy
    s_target = scale * r
    e_noise = e - s_target
    ratio = (s_target.pow(2).sum(dim=1) + eps) / (e_noise.pow(2).sum(dim=1) + eps)
    sdr = 10.0 * torch.log10(ratio + eps)
    return sdr.view(B, C).mean(dim=1)


def write_wav(path, x, sr):
    x = x.detach().cpu().numpy().T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr)


# ---- time mask -> TF mask (with optional erosion) ----
def time_mask_to_spec_mask(
    m_t: torch.Tensor,
    n_fft: int,
    hop: int,
    Tspec: int,
    center: bool = True,
    erode_frames: int = 0,
):
    """
    m_t: [B,T] (1=inside)
    returns m_spec: [B, Tspec] aligned to STFT
    """
    x = m_t[:, None, :]  # [B,1,T]
    if center:
        pad = n_fft // 2
        x = F.pad(x, (pad, pad))
    y = F.max_pool1d(x, kernel_size=n_fft, stride=hop, padding=0)  # [B,1,L]
    y = y.squeeze(1)  # [B, L]
    # adjust length
    if y.shape[-1] < Tspec:
        y = F.pad(y, (0, Tspec - y.shape[-1]))
    elif y.shape[-1] > Tspec:
        y = y[..., :Tspec]
    # erode to emphasize centers
    if erode_frames and erode_frames > 0:
        k = erode_frames * 2 + 1
        y_pad = F.pad(y[:, None, :], (erode_frames, erode_frames))  # [B,1,T+2e]
        y_er = 1.0 - F.max_pool1d(1.0 - y_pad, kernel_size=k, stride=1)  # [B,1,T+?]
        y = y_er.squeeze(1)[..., erode_frames:-erode_frames].clamp(0, 1)
    return y


def spec_mask_from_time_mask(
    m_t: torch.Tensor, n_fft: int, hop: int, Tspec_ref: int, center: bool
) -> torch.Tensor:
    y = time_mask_to_spec_mask(m_t, n_fft, hop, Tspec_ref, center=center)  # [B, Tspec_ref]
    return y[:, None, :]  # [B,1,Tspec_ref]


def erode_time_mask(m_t: torch.Tensor, erode_samples: int) -> torch.Tensor:
    """
    Erode a time mask in waveform domain (1=inside), keeping the SAME length [B,T].
    We erode by max-pooling the complement with stride=1 and symmetric padding.
    """
    if erode_samples <= 0:
        return m_t
    k = erode_samples * 2 + 1
    pad = erode_samples
    x = m_t[:, None, :]  # [B,1,T]
    # after this, length is T + 2*pad
    x_pad = F.pad(x, (pad, pad))
    # (T + 2*pad - k + 1) == T  → keeps original length
    er = 1.0 - F.max_pool1d(1.0 - x_pad, kernel_size=k, stride=1)
    return er.squeeze(1).clamp(0, 1)  # [B,T]


def align_to_spec(S_ref_3d: torch.Tensor, S_pred_3d: torch.Tensor) -> torch.Tensor:
    """
    Center-crop or pad S_pred [B,Fp,Tp] to S_ref [B,Fr,Tr] so we can compare/mix.
    """
    B, Fr, Tr = S_ref_3d.shape
    _, Fp, Tp = S_pred_3d.shape
    S = S_pred_3d
    # pad/crop F
    if Fp < Fr:
        padF = Fr - Fp
        S = F.pad(S, (0, 0, padF // 2, padF - padF // 2))
    elif Fp > Fr:
        ofs = (Fp - Fr) // 2
        S = S[:, ofs : ofs + Fr, :]
    # pad/crop T
    if Tp < Tr:
        padT = Tr - Tp
        S = F.pad(S, (padT // 2, padT - padT // 2, 0, 0))
    elif Tp > Tr:
        ofs = (Tp - Tr) // 2
        S = S[:, :, ofs : ofs + Tr]
    return S


def align_mask_to_spec(x_2f: torch.Tensor, m2d_f_t: torch.Tensor) -> torch.Tensor:
    """
    Make a [B,1,F,T] mask aligned to x=[B,2,F,T] from m2d=[B,F?,T?].
    If F/T differ, crop or zero-pad conservatively (top-left align).
    """
    B, C, F_x, T_x = x_2f.shape
    Bm, F_m, T_m = m2d_f_t.shape
    assert B == Bm, "Batch mismatch"
    mask = torch.zeros((B, 1, F_x, T_x), dtype=x_2f.dtype, device=x_2f.device)
    F_min = min(F_x, F_m)
    T_min = min(T_x, T_m)
    mask[:, 0, :F_min, :T_min] = m2d_f_t[:, :F_min, :T_min]
    return mask


def hard_mix_outside(S_noisy_L, S_noisy_R, S_est_L, S_est_R, m_tf_1: torch.Tensor):
    """
    Force outside to be exactly the input.
    S_*: [B,F,Tspec], m_tf_1: [B,1,Tspec] in {0,1} (1=in-hole)
    """
    m = m_tf_1
    Smix_L = (1.0 - m) * S_noisy_L + m * S_est_L
    Smix_R = (1.0 - m) * S_noisy_R + m * S_est_R
    return Smix_L, Smix_R


# ----------------- heads -----------------
def head_polar_param(
    out, amp_max: float, phi_cap: float, a_min: float = 0.0, mode: str = "ratio", beta: float = 0.5
):
    """
    Polar head with options:
      - mode='ratio'  : a in [a_min, amp_max]  (floor prevents collapse)
      - mode='resid'  : a = 1 + beta * tanh(.) (identity-biased)
    """
    if mode == "resid":
        aL = 1.0 + beta * torch.tanh(out[:, 0])
        dL = torch.tanh(out[:, 1]) * phi_cap
        aR = 1.0 + beta * torch.tanh(out[:, 2])
        dR = torch.tanh(out[:, 3]) * phi_cap
        aL = aL.clamp(0.5, amp_max)
        aR = aR.clamp(0.5, amp_max)
        return aL.float(), dL.float(), aR.float(), dR.float()

    # ratio + floor
    sL = torch.sigmoid(out[:, 0])
    sR = torch.sigmoid(out[:, 2])
    aL = a_min + (amp_max - a_min) * sL
    aR = a_min + (amp_max - a_min) * sR
    dL = torch.tanh(out[:, 1]) * phi_cap
    dR = torch.tanh(out[:, 3]) * phi_cap
    return aL.float(), dL.float(), aR.float(), dR.float()


def mask_from_polar(a: torch.Tensor, dphi: torch.Tensor):
    m_re = a.to(torch.float32) * torch.cos(dphi.to(torch.float32))
    m_im = a.to(torch.float32) * torch.sin(dphi.to(torch.float32))
    return torch.complex(m_re, m_im).to(torch.complex64)


# ----------------- model -----------------
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, groups=8, p_drop=0.0):
        super().__init__()
        g = groups if (c_out % groups) == 0 else 1
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out, eps=1e-5),
            nn.SiLU(True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out, eps=1e-5),
            nn.SiLU(True),
            nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    """in: [B,3,F,Tspec] -> out: [B,4,F,Tspec]"""

    def __init__(self, in_ch=3, base=64, out_ch=4, p_drop=0.05):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base, p_drop=p_drop)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base * 2, p_drop=p_drop)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base * 2, base * 4, p_drop=p_drop)
        self.pool3 = nn.MaxPool2d(2)
        self.bott = ConvBlock(base * 4, base * 8, p_drop=p_drop)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = ConvBlock(base * 8, base * 4, p_drop=p_drop)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = ConvBlock(base * 4, base * 2, p_drop=p_drop)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = ConvBlock(base * 2, base, p_drop=p_drop)
        self.proj = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        B, C, Fq, Tq = x.shape
        pF = (8 - Fq % 8) % 8
        pT = (8 - Tq % 8) % 8
        if pF or pT:
            x = F.pad(x, (0, pT, 0, pF))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bott(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        y = self.proj(d1)
        if pF or pT:
            y = y[..., :Fq, :Tq]
        return y


# ----------------- dataset -----------------
class InpaintDataset(torch.utils.data.Dataset):
    """
    manifest.jsonl lines:
      { "id": "ex-0000001",
        "corrupt": "wavs/..._corrupt.wav",
        "clean":   "wavs/..._clean.wav",
        "mask_t":  "masks/..._time_mask.npz",
        "stft": {"mag_corrupt": "...", "ang_corrupt": "..."}  # optional
      }
    """

    def __init__(self, root: str, use_stft: bool):
        self.root = Path(root)
        with open(self.root / "manifest.jsonl", "r", encoding="utf-8") as f:
            self.man = [json.loads(l) for l in f if l.strip() and l.strip() != "null"]
        self.use_stft = use_stft and all(("stft" in r) for r in self.man)

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        r = self.man[i]
        cpt, _ = sf.read(self.root / r["corrupt"], dtype="float32", always_2d=True)
        cln, _ = sf.read(self.root / r["clean"], dtype="float32", always_2d=True)
        m_t = np.load(self.root / r["mask_t"])["x"].astype("float32")  # [T]
        corrupt = torch.from_numpy(cpt.T)  # [2,T]
        clean = torch.from_numpy(cln.T)
        m_t = torch.from_numpy(m_t)
        if self.use_stft:
            M = np.load(self.root / r["stft"]["mag_corrupt"])["x"].astype("float32")
            A = np.load(self.root / r["stft"]["ang_corrupt"])["x"].astype("float32")
            return corrupt, clean, m_t, torch.from_numpy(M), torch.from_numpy(A), r
        return corrupt, clean, m_t, None, None, r


def collate(batch):
    c, cl, m, M, A, rec = zip(*batch)
    c = torch.stack(c, 0)  # [B,2,T]
    cl = torch.stack(cl, 0)  # [B,2,T]
    m = torch.stack(m, 0)  # [B,T]
    if any(x is None for x in M):
        M = None
        A = None
    else:
        M = torch.stack(M, 0)  # [B,2,F?,T?]
        A = torch.stack(A, 0)
    return c, cl, m, M, A, rec


# -------- windows --------
def make_hann_bank(ffts: list, device):
    bank = {}
    for n in set(ffts):
        bank[n] = torch.hann_window(int(n), device=device)
    return bank


# -------------- train / eval --------------
def train(cfg):
    # perf knobs (TF32 ok on Ampere+)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])

    log("==== Voice Inpainting (v2) ====")
    log(f"Device: {device} | AMP: {bool(cfg['amp'])}")
    log(f"SR={cfg['sr']} | n_fft={cfg['n_fft']} hop={cfg['hop']}")
    log(f"Root: {cfg['prepared_root']} (val: {cfg.get('val_root', '')})")
    log(f"Base={cfg['base']} | Batch={cfg['batch']} | Epochs={cfg['epochs']}")
    log("================================")

    # model / ema
    model = (
        UNet2D(
            in_ch=3,
            base=int(cfg["base"]),
            out_ch=4,
            p_drop=float(cfg.get("dropout", 0.05)),
        )
        .to(device)
        .to(memory_format=torch.channels_last)
    )
    ema = None
    if cfg["ema"]["enabled"]:
        ema = (
            UNet2D(in_ch=3, base=int(cfg["base"]), out_ch=4, p_drop=0.0)
            .to(device)
            .to(memory_format=torch.channels_last)
        )
        ema.load_state_dict(model.state_dict())
        ema.requires_grad_(False)

    # optim / scaler
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = GradScaler("cuda", enabled=bool(cfg["amp"]))

    # data
    use_stft = bool(cfg["use_precomputed_stft"])
    ds = InpaintDataset(cfg["prepared_root"], use_stft)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=int(cfg["batch"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        pin_memory=True,
        persistent_workers=(int(cfg["num_workers"]) > 0),
        prefetch_factor=(4 if int(cfg["num_workers"]) > 0 else None),
        collate_fn=collate,
    )
    dl_val = None
    if cfg.get("val_root", ""):
        ds_val = InpaintDataset(cfg["val_root"], use_stft)
        dl_val = torch.utils.data.DataLoader(
            ds_val,
            batch_size=min(4, int(cfg["batch"])),
            shuffle=False,
            num_workers=int(cfg["num_workers"]),
            pin_memory=True,
            persistent_workers=(int(cfg["num_workers"]) > 0),
            prefetch_factor=(4 if int(cfg["num_workers"]) > 0 else None),
            collate_fn=collate,
        )
        log(f"Validation set: {len(ds_val)} examples")
    log(f"Train set: {len(ds)} examples | Params: {count_params(model) / 1e6:.2f} M")

    # scheduler (cosine with warmup), account for grad_accum
    effective_batch = int(cfg["batch"]) * int(cfg.get("grad_accum", 1))
    steps_per_epoch = max(1, math.ceil(len(ds) / effective_batch))
    total_steps = steps_per_epoch * int(cfg["epochs"])
    warmup_steps = int(total_steps * float(cfg.get("warmup_frac", 0.05)))

    start_epoch = 1
    global_step = 0

    # ---- optional resume from latest checkpoint ----
    print(cfg.get("resume"))
    if cfg.get("resume", False):
        ckpt_path = latest_ckpt_path(cfg["ckpt_dir"])
        print(ckpt_path)
        if ckpt_path is not None:
            log(f"Resuming from checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)

            # training model weights
            model.load_state_dict(ckpt["model"])
            # optimizer state
            opt.load_state_dict(ckpt["optimizer"])

            # EMA weights if present and ema is enabled
            if ema is not None:
                if "ema_model" in ckpt:
                    ema.load_state_dict(ckpt["ema_model"])
                else:
                    # backward compatible: use same weights as model
                    ema.load_state_dict(ckpt["model"])

            # next epoch to run
            ckpt_epoch = int(ckpt.get("epoch", 0))
            start_epoch = ckpt_epoch + 1
            global_step = ckpt_epoch * steps_per_epoch

            log(f" -> last finished epoch: {ckpt_epoch}, resuming at epoch {start_epoch}")
        else:
            log(f"No checkpoint found in {cfg['ckpt_dir']}, starting from scratch.")

    # define LR schedule AFTER we know total_steps and (possibly) global_step
    def lr_lambda(step):
        if step < warmup_steps:
            return max(1e-8, step / max(1, warmup_steps))
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda,
        last_epoch=global_step - 1 if global_step > 0 else -1,
    )

    # windows / mr-stft
    base_win = torch.hann_window(int(cfg["n_fft"]), device=device)
    mr_ffts = cfg["mrstft"]["ffts"]
    mr_hops = cfg["mrstft"]["hops"]
    mr_bank = make_hann_bank(mr_ffts, device)

    best = None

    # if we've already done all epochs, just exit gracefully
    if start_epoch > int(cfg["epochs"]):
        log(
            f"All epochs already completed "
            f"(last ckpt epoch={start_epoch - 1}, cfg.epochs={cfg['epochs']}). Nothing to do."
        )
        return

    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        # ---- schedules for caps/weights/param mode ----
        amp_sched = piecewise_schedule(cfg.get("amp_max_schedule", []), epoch)
        if isinstance(amp_sched, (int, float)):
            amp_max = float(amp_sched)
        else:
            amp_max = float(cfg["amp_max"])

        phi_sched = piecewise_schedule(cfg.get("phi_cap_schedule", []), epoch)
        if isinstance(phi_sched, (int, float)):
            phi_cap = float(phi_sched)
        else:
            phi_cap = float(cfg["phi_cap"])

        def getw(name, default):
            sched_pairs = cfg.get(f"{name}_schedule", [])
            if sched_pairs:
                v = piecewise_schedule(sched_pairs, epoch)
                if isinstance(v, (int, float)):
                    return float(v)
            return float(cfg.get(name, default))

        w_time_in = getw("w_time_in", cfg["w_time_in"])
        w_time_out = getw("w_time_out", cfg["w_time_out"])
        w_mr_in = getw("w_mr_in", cfg["w_mr_in"])
        w_mrcpx_in = getw("w_mrcpx_in", cfg.get("w_mrcpx_in", 0.0))
        w_ratio_in = getw("w_ratio_in", cfg.get("w_ratio_in", 0.0))
        w_mag_in = getw("w_mag_in", cfg.get("w_mag_in", 0.15))
        w_rms_in = getw("w_rms_in", cfg.get("w_rms_in", 0.03))
        w_cpx_abs = getw("w_cpx_abs", cfg.get("w_cpx_abs", 0.5))
        w_l1_in = getw("w_l1_in", cfg.get("w_l1_in", 0.0))

        param_mode = piecewise_schedule(cfg.get("param_schedule", []), epoch)
        if param_mode is None:
            param_mode = cfg.get("polar_param", "resid")

        a_min_sched = piecewise_schedule(cfg.get("a_min_schedule", []), epoch)
        if isinstance(a_min_sched, (int, float)):
            a_min_now = float(a_min_sched)
        else:
            a_min_now = float(cfg.get("a_min", 0.0))

        beta_res = float(cfg.get("beta_resid", 1.2))
        head_mode = str(cfg.get("head_mode", "polar_ratio")).lower()

        # emphasis
        center_gamma = float(cfg.get("center_gamma", 1.25))
        erode_frames = int(cfg.get("erode_frames", 2))

        model.train()
        run = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{cfg['epochs']}")

        for step, (corrupt, clean, m_t, M, A, _) in enumerate(pbar, start=1):
            corrupt = corrupt.to(device, non_blocking=True)  # [B,2,T]
            clean = clean.to(device, non_blocking=True)  # [B,2,T]
            m_t = m_t.to(device, non_blocking=True)  # [B,T]
            B, C, T = corrupt.shape

            # STFT of corrupt (or load precomputed)
            if use_stft and (M is not None) and (A is not None):
                M = M.to(device)
                A = A.to(device)  # [B,2,F?,T?]
                SL = (M[:, 0] * torch.exp(1j * A[:, 0])).to(torch.complex64)  # [B,F?,T?]
                SR = (M[:, 1] * torch.exp(1j * A[:, 1])).to(torch.complex64)
            else:
                with autocast("cuda", enabled=False):
                    SL = torch.stft(
                        corrupt[:, 0, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    SR = torch.stft(
                        corrupt[:, 1, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                M = torch.stack([SL.abs(), SR.abs()], dim=1)  # [B,2,F?,T?]

            # TF hole mask on STFT grid (reference = SL grid)
            Tspec_ref = SL.size(-1)
            m_spec = time_mask_to_spec_mask(
                m_t, int(cfg["n_fft"]), int(cfg["hop"]), Tspec_ref, center=True, erode_frames=erode_frames
            )  # [B, Tspec_ref]
            m2d = m_spec[:, None, :].expand(-1, M.size(-2), -1)  # [B,F?,Tspec_ref] on SL/SR grid

            # features for the net (log1p mag + aligned mask)
            x = torch.log1p(M).contiguous(memory_format=torch.channels_last)  # [B,2,F?,T?]
            m1f = align_mask_to_spec(x, m2d)  # [B,1,Fm,Tm]
            x_in = torch.cat([x, m1f], dim=1)  # [B,3,Fm,Tm]

            # Forward → heads
            with autocast("cuda", enabled=bool(cfg["amp"])):
                out = model(x_in)  # [B,4,Fm,Tm]

            if head_mode == "abs_rect":
                # NN predicts absolute complex clean re/im (on model grid)
                reL, imL, reR, imR = out[:, 0], out[:, 1], out[:, 2], out[:, 3]  # [B,Fm,Tm]

                # scale/tanh-cap using reference magnitude from inside-hole noisy
                with torch.no_grad():
                    m_tf_1 = spec_mask_from_time_mask(
                        m_t, int(cfg["n_fft"]), int(cfg["hop"]), SL.size(-1), center=True
                    )  # [B,1,Tspec_ref]
                    M_in = (SL.abs() + SR.abs()) * 0.5  # [B,Fref,Tref]
                    mask_in = (m_tf_1 > 0.5).expand(-1, M_in.size(1), -1)  # [B,Fref,Tref]
                    vals = M_in[mask_in]
                    if vals.numel() == 0:
                        ref_mag = torch.tensor(1.0, device=M_in.device, dtype=M_in.dtype)
                    else:
                        if str(cfg.get("abs", {}).get("ref", "median_in")).lower().startswith("median"):
                            ref_mag = torch.median(vals)
                        else:
                            ref_mag = torch.mean(vals)
                    ref_scale = ref_mag * float(cfg.get("abs", {}).get("amp_scale", 3.0)) + 1e-6

                cap = float(cfg.get("abs", {}).get("reim_cap", 2.0))
                reL = torch.tanh(reL) * cap * ref_scale
                imL = torch.tanh(imL) * cap * ref_scale
                reR = torch.tanh(reR) * cap * ref_scale
                imR = torch.tanh(imR) * cap * ref_scale

                S_pred_L = torch.complex(reL.to(torch.float32), imL.to(torch.float32))  # [B,Fm,Tm]
                S_pred_R = torch.complex(reR.to(torch.float32), imR.to(torch.float32))

                # align to SL/SR grid, mix bit-perfect outside
                S_pred_L = align_to_spec(SL, S_pred_L)
                S_pred_R = align_to_spec(SR, S_pred_R)
                Smix_L, Smix_R = hard_mix_outside(SL, SR, S_pred_L, S_pred_R, m_tf_1)

                # ISTFT
                with autocast("cuda", enabled=False):
                    yL = torch.istft(
                        Smix_L, int(cfg["n_fft"]), int(cfg["hop"]), window=base_win, length=T
                    )
                    yR = torch.istft(
                        Smix_R, int(cfg["n_fft"]), int(cfg["hop"]), window=base_win, length=T
                    )
                    y_hat = torch.stack([yL, yR], dim=1)

                # LOSSES (abs head)
                mt_time = m_t[:, None, :]  # [B,1,T] full inside
                mt_core = erode_time_mask(
                    m_t, int(cfg.get("train_erode_frames", 3)) * int(cfg["hop"])
                )[:, None, :]
                with autocast("cuda", enabled=False):
                    S_clean_L = torch.stft(
                        clean[:, 0, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    S_clean_R = torch.stft(
                        clean[:, 1, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    w_inside = (m_tf_1 > 0.5).expand_as(S_clean_L.real)  # [B,Fref,Tref]
                    l_cpx_abs = (
                        (w_inside * (S_pred_L.real - S_clean_L.real).abs()).sum()
                        + (w_inside * (S_pred_L.imag - S_clean_L.imag).abs()).sum()
                        + (w_inside * (S_pred_R.real - S_clean_R.real).abs()).sum()
                        + (w_inside * (S_pred_R.imag - S_clean_R.imag).abs()).sum()
                    ) / (w_inside.sum() * 4 + 1e-6)

                    # core-focused SI-SDR (time)
                    l_in_sisdr = -si_sdr_batch(y_hat * mt_core, clean * mt_core).mean()

                    # identity outside
                    l_out_id = F.l1_loss(y_hat * (1 - mt_time), corrupt * (1 - mt_time))

                    # MR-STFT (full inside)
                    l_mr_in = mrstft_mag_loss(
                        y_hat * mt_time, clean * mt_time, mr_ffts, mr_hops, mr_bank
                    )

                    loss = (
                        w_time_in * l_in_sisdr
                        + w_time_out * l_out_id
                        + w_mr_in * l_mr_in
                        + w_cpx_abs * l_cpx_abs
                    )

                # debug tensors (abs head)
                with torch.no_grad():
                    McleanL = align_to_spec(x[:, 0], S_clean_L.abs())
                    McleanR = align_to_spec(x[:, 1], S_clean_R.abs())
                    MpredL = align_to_spec(x[:, 0], S_pred_L.abs())
                    MpredR = align_to_spec(x[:, 1], S_pred_R.abs())
                    log_pred_dbg = torch.stack(
                        [torch.log1p(MpredL), torch.log1p(MpredR)], dim=1
                    )
                    log_tgt_dbg = torch.stack(
                        [torch.log1p(McleanL), torch.log1p(McleanR)], dim=1
                    )
                    inside_mask_dbg = align_mask_to_spec(x, m2d).expand(-1, 2, -1, -1)

            else:
                # -------- polar-ratio/resid head --------
                with autocast("cuda", enabled=bool(cfg["amp"])):
                    aL, dL, aR, dR = head_polar_param(
                        out,
                        amp_max,
                        phi_cap,
                        a_min=a_min_now,
                        mode=str(param_mode),
                        beta=beta_res,
                    )

                # reconstruct STFT on SL/SR grid and mix bit-perfect outside
                ML = mask_from_polar(aL, dL)  # [B,Fm,Tm]
                MR = mask_from_polar(aR, dR)
                ML_ref = align_to_spec(SL, ML)  # [B,Fref,Tref]
                MR_ref = align_to_spec(SR, MR)
                m_tf_1 = spec_mask_from_time_mask(
                    m_t, int(cfg["n_fft"]), int(cfg["hop"]), SL.size(-1), center=True
                )  # [B,1,Tspec_ref]
                S_est_L = ML_ref * SL
                S_est_R = MR_ref * SR
                Smix_L, Smix_R = hard_mix_outside(SL, SR, S_est_L, S_est_R, m_tf_1)
                with autocast("cuda", enabled=False):
                    yL = torch.istft(
                        Smix_L, int(cfg["n_fft"]), int(cfg["hop"]), window=base_win, length=T
                    )
                    yR = torch.istft(
                        Smix_R, int(cfg["n_fft"]), int(cfg["hop"]), window=base_win, length=T
                    )
                    y_hat = torch.stack([yL, yR], dim=1)

                # time masks
                mt = m_t[:, None, :]  # [B,1,T]
                mt_pow = torch.clamp(mt, 0, 1) ** center_gamma
                m_out = 1.0 - mt

                # --- losses (pure time + MR-STFT mag) ---
                ffts, hops = mr_ffts, mr_hops
                with autocast("cuda", enabled=False):
                    l_in_sisdr = -si_sdr_batch(y_hat * mt_pow, clean * mt_pow).mean()
                    l_out_id = F.l1_loss(y_hat * m_out, corrupt * m_out)
                    l_mr_in = mrstft_mag_loss(
                        y_hat * mt_pow, clean * mt_pow, ffts, hops, mr_bank
                    )

                    mt_core = erode_time_mask(
                        m_t, int(cfg.get("train_erode_frames", 3)) * int(cfg["hop"])
                    )[:, None, :]
                    l_l1_in = F.l1_loss(
                        y_hat * mt_core, clean * mt_core
                    )  # where mt_core is a slightly eroded mask

                    loss = (
                        w_time_in * l_in_sisdr
                        + w_time_out * l_out_id
                        + w_mr_in * l_mr_in
                        + w_l1_in * l_l1_in
                    )

                # --- debug tensors for quantiles (ratio view) ---
                with torch.no_grad():
                    S_clean_L = torch.stft(
                        clean[:, 0, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    S_clean_R = torch.stft(
                        clean[:, 1, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    R_L = (S_clean_L.abs() / (SL.abs() + 1e-4)).clamp_(0.0, amp_max)
                    R_R = (S_clean_R.abs() / (SR.abs() + 1e-4)).clamp_(0.0, amp_max)
                    logR_L = align_to_spec(ML, torch.log1p(R_L))
                    logR_R = align_to_spec(MR, torch.log1p(R_R))
                    logR_tgt = torch.stack([logR_L, logR_R], dim=1)  # [B,2,Fm,Tm]
                    logA_pred = torch.stack([torch.log1p(aL), torch.log1p(aR)], dim=1)
                    inside_tf = align_mask_to_spec(x, m2d).expand(-1, 2, -1, -1)
                    log_pred_dbg = logA_pred
                    log_tgt_dbg = logR_tgt
                    inside_mask_dbg = inside_tf

            # --------- optimizer step ----------
            scaler.scale(loss / int(cfg["grad_accum"])).backward()
            if (step % int(cfg["grad_accum"])) == 0:
                scaler.unscale_(opt)
                if float(cfg.get("grad_clip_norm", 1.0)) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(cfg["grad_clip_norm"])
                    )
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

                # EMA after warm-up epochs
                if ema is not None and epoch >= int(cfg["ema"].get("warmup_epochs", 2)):
                    d = float(cfg["ema"]["decay"])
                    with torch.no_grad():
                        for pe, p in zip(ema.parameters(), model.parameters()):
                            pe.mul_(d).add_(p, alpha=1 - d)

                # LR schedule AFTER optimizer step
                sched.step()
                global_step += 1

            # ---- debug stats (first mini-batch each epoch) ----
            if step == 1:
                with torch.no_grad():
                    # Quantiles inside the hole (works for both heads)
                    mask_tf = inside_mask_dbg > 0.5
                    if mask_tf.any():
                        def q(t, frac):
                            return float(
                                torch.quantile(
                                    t[mask_tf].to(torch.float32), frac
                                ).item()
                            )

                        logA_med = q(log_pred_dbg, 0.5)
                        logA_p90 = q(log_pred_dbg, 0.9)
                        logR_med = q(log_tgt_dbg, 0.5)
                        logR_p90 = q(log_tgt_dbg, 0.9)
                    else:
                        logA_med = logA_p90 = logR_med = logR_p90 = 0.0

                    # RMS (time) inside hole
                    def rms_db(sig):
                        return 20 * math.log10(
                            float(torch.sqrt((sig ** 2).mean()) + 1e-12)
                        )

                    mt_dbg = m_t[:, None, :]
                    mt_core_dbg = erode_time_mask(
                        m_t, int(cfg.get("train_erode_frames", 3)) * int(cfg["hop"])
                    )[:, None, :]
                    mt_border_dbg = (mt_dbg - mt_core_dbg).clamp(0.0, 1.0)
                    rms_noisy_in = rms_db((corrupt * mt_dbg).contiguous())
                    rms_est_in = rms_db((y_hat * mt_dbg).contiguous())
                    rms_clean_in = rms_db((clean * mt_dbg).contiguous())
                    d_sisdr_core = float(
                        si_sdr_batch(
                            y_hat * mt_core_dbg, clean * mt_core_dbg
                        ).mean().item()
                        - si_sdr_batch(
                            corrupt * mt_core_dbg, clean * mt_core_dbg
                        ).mean().item()
                    )
                    d_sisdr_in = float(
                        si_sdr_batch(y_hat * mt_dbg, clean * mt_dbg).mean().item()
                        - si_sdr_batch(
                            corrupt * mt_dbg, clean * mt_dbg
                        ).mean().item()
                    )
                    drift_out = float(
                        torch.mean(
                            torch.abs(
                                (y_hat * (1 - mt_dbg) - corrupt * (1 - mt_dbg))
                            )
                        ).item()
                    )
                    cov = float(mt_dbg.mean().item()) * 100.0

                    log(
                        f"[train stats] cov={cov:.2f}%  "
                        f"RMS_in dB noisy/est/clean={rms_noisy_in:.2f}/{rms_est_in:.2f}/{rms_clean_in:.2f}  "
                        f"ΔSI-SDR_in={d_sisdr_in:+.2f} dB"
                    )
                    log(
                        f"[core ΔSI-SDR] {d_sisdr_core:+.2f} dB  |  [inside ΔSI-SDR] {d_sisdr_in:+.2f} dB"
                    )
                    log(f"[train dbg] outside L1 drift={drift_out:.5f}")
                    log(
                        f"[amp inside] pred log1p p50={logA_med:.3f}  p90={logA_p90:.3f} | "
                        f"tgt log1p p50={logR_med:.3f}  p90={logR_p90:.3f}"
                    )

                    mae_in = float(masked_mae(y_hat, clean, mt_dbg).item())
                    mae_core = float(masked_mae(y_hat, clean, mt_core_dbg).item())
                    mae_border = float(masked_mae(y_hat, clean, mt_border_dbg).item())

                    log(
                        f"[MAE] inside={mae_in:.5f}  core={mae_core:.5f}  border={mae_border:.5f}"
                    )

            run += float(loss.item())
            si_sdr_display = -l_in_sisdr.detach().item()
            pbar.set_postfix(
                loss=f"{run / step:.4f}",
                lr=f"{sched.get_last_lr()[0]:.2e}",
                si_sdr=f"{si_sdr_display:.2f}",
            )

        with torch.no_grad():
            corrupt_o, clean_o, m_t_o, _, _, _ = next(iter(dl))
            corrupt_o = corrupt_o.to(device)
            clean_o = clean_o.to(device)
            m_t_o = m_t_o.to(device)
            B, C, T = corrupt_o.shape

            # STFT on same grid as training
            with autocast("cuda", enabled=False):
                SL_o = torch.stft(corrupt_o[:, 0, :],
                                  int(cfg["n_fft"]), int(cfg["hop"]),
                                  window=base_win, return_complex=True).to(torch.complex64)
                SR_o = torch.stft(corrupt_o[:, 1, :],
                                  int(cfg["n_fft"]), int(cfg["hop"]),
                                  window=base_win, return_complex=True).to(torch.complex64)
                S_clean_L = torch.stft(clean_o[:, 0, :],
                                       int(cfg["n_fft"]), int(cfg["hop"]),
                                       window=base_win, return_complex=True).to(torch.complex64)
                S_clean_R = torch.stft(clean_o[:, 1, :],
                                       int(cfg["n_fft"]), int(cfg["hop"]),
                                       window=base_win, return_complex=True).to(torch.complex64)

            # TF mask as in training
            m_tf_1_o = spec_mask_from_time_mask(
                m_t_o, int(cfg["n_fft"]), int(cfg["hop"]), SL_o.size(-1), center=True
            )  # [B,1,Tspec]

            # Ideal mixing: outside = corrupt STFT, inside = *clean* STFT
            Smix_L_o, Smix_R_o = hard_mix_outside(SL_o, SR_o, S_clean_L, S_clean_R, m_tf_1_o)

            with autocast("cuda", enabled=False):
                yL_o = torch.istft(Smix_L_o, int(cfg["n_fft"]), int(cfg["hop"]),
                                   window=base_win, length=T)
                yR_o = torch.istft(Smix_R_o, int(cfg["n_fft"]), int(cfg["hop"]),
                                   window=base_win, length=T)
            y_oracle = torch.stack([yL_o, yR_o], dim=1)

            mt = m_t_o[:, None, :]

            mae_oracle_in = float(masked_mae(y_oracle, clean_o, mt).item())
            mae_corrupt_in = float(masked_mae(corrupt_o, clean_o, mt).item())
            sdr_oracle_in = float(si_sdr_batch(y_oracle * mt, clean_o * mt).mean().item())
            sdr_corrupt_in = float(si_sdr_batch(corrupt_o * mt, clean_o * mt).mean().item())

            log(f"[oracle] MAE_in_oracle={mae_oracle_in:.5f} vs corrupt={mae_corrupt_in:.5f} | "
                f"SI-SDR_in_oracle={sdr_oracle_in:.2f} dB vs corrupt={sdr_corrupt_in:.2f} dB")

        # quick val
        if dl_val is not None:
            ev = evaluate(
                ema if ema is not None else model,
                dl_val,
                cfg,
                device,
                base_win,
                mr_bank,
                epoch,
            )
            log(
                f"[val epoch {epoch}] loss={ev['loss']:+.4f} | "
                f"si_sdr_in={ev['si_sdr_in']:+.2f} dB | Δsi_sdr_in={ev['si_sdr_impr_in']:+.2f} dB | "
                f"si_sdr_core={ev.get('si_sdr_core', float('nan')):+.2f} dB | "
                f"MAE_in={ev['mae_in']:.5f}  MAE_core={ev['mae_core']:.5f}  MAE_border={ev['mae_border']:.5f} | "
                f"si_sdr_all={ev['si_sdr_all']:+.2f} dB | n={ev['n']}"
            )

        # save debug wavs (last batch)
        dbg = Path("work/debug/inpaint_v2")
        dbg.mkdir(parents=True, exist_ok=True)
        write_wav(dbg / f"ep{epoch:02d}_corrupt.wav", corrupt[0], cfg["sr"])
        write_wav(dbg / f"ep{epoch:02d}_est.wav", y_hat[0], cfg["sr"])
        write_wav(dbg / f"ep{epoch:02d}_clean.wav", clean[0], cfg["sr"])
        err_in = (y_hat[0:1] - clean[0:1]) * m_t[0:1]  # [1,2,T]
        write_wav(dbg / f"ep{epoch:02d}_err_in.wav", err_in[0], cfg["sr"])

        # per-epoch ckpt (EMA if enabled)
        save_ckpt(
            cfg,
            model,
            opt,
            epoch,
            {},
            f"inpaint_epoch{epoch:02d}.pt",
            ema=ema,
        )


def evaluate(model, dl_val, cfg, device, base_win, mr_bank, epoch=0):
    model.eval()
    losses, sdr_in_all, sdr_noisy_in_all, sdr_all_all = [], [], [], []
    sdr_core_all, sdr_noisy_core_all = [], []

    mae_in_all = []
    mae_core_all = []
    mae_border_all = []

    # caps for eval (polar head)
    amp_caps = cfg.get("eval_caps", {})
    amp_max_eval = amp_caps.get("amp_max", None)
    if amp_max_eval is None:
        amp_sched = piecewise_schedule(cfg.get("amp_max_schedule", []), epoch)
        if isinstance(amp_sched, (int, float)):
            amp_max_eval = float(amp_sched)
        else:
            amp_max_eval = float(cfg["amp_max"])
    else:
        amp_max_eval = float(amp_max_eval)

    phi_cap_eval = amp_caps.get("phi_cap", None)
    if phi_cap_eval is None:
        phi_sched = piecewise_schedule(cfg.get("phi_cap_schedule", []), epoch)
        if isinstance(phi_sched, (int, float)):
            phi_cap_eval = float(phi_sched)
        else:
            phi_cap_eval = float(cfg["phi_cap"])
    else:
        phi_cap_eval = float(phi_cap_eval)

    head_mode = str(cfg.get("head_mode", "polar_ratio")).lower()

    # polar param / a_min schedules for eval too
    param_mode = piecewise_schedule(cfg.get("param_schedule", []), epoch)
    if param_mode is None:
        param_mode = cfg.get("polar_param", "resid")

    a_min_sched = piecewise_schedule(cfg.get("a_min_schedule", []), epoch)
    if isinstance(a_min_sched, (int, float)):
        a_min_now = float(a_min_sched)
    else:
        a_min_now = float(cfg.get("a_min", 0.0))

    beta_res = float(cfg.get("beta_resid", 1.2))

    with torch.no_grad():
        for corrupt, clean, m_t, M, A, _ in dl_val:
            corrupt, clean, m_t = (
                corrupt.to(device),
                clean.to(device),
                m_t.to(device),
            )

            # STFT / features
            if bool(cfg["use_precomputed_stft"]) and (M is not None) and (A is not None):
                M = M.to(device)
                A = A.to(device)
                SL = (M[:, 0] * torch.exp(1j * A[:, 0])).to(torch.complex64)
                SR = (M[:, 1] * torch.exp(1j * A[:, 1])).to(torch.complex64)
            else:
                with autocast("cuda", enabled=False):
                    SL = torch.stft(
                        corrupt[:, 0, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                    SR = torch.stft(
                        corrupt[:, 1, :],
                        int(cfg["n_fft"]),
                        int(cfg["hop"]),
                        window=base_win,
                        return_complex=True,
                    ).to(torch.complex64)
                M = torch.stack([SL.abs(), SR.abs()], dim=1)

            # TF mask on SL grid
            Tspec = SL.size(-1)
            m_spec = time_mask_to_spec_mask(
                m_t, int(cfg["n_fft"]), int(cfg["hop"]), Tspec, center=True
            )
            m2d = m_spec[:, None, :].expand(-1, M.size(2), -1)  # [B,Fref,Tspec]
            m_tf_1 = m2d[:, :1, :]  # [B,1,Tspec]

            # net input (on model grid)
            x = torch.log1p(M)
            mask_1f = align_mask_to_spec(x, m2d)  # [B,1,Fm,Tm]
            x_in = torch.cat([x, mask_1f], dim=1)
            out = model(x_in)

            if head_mode == "abs_rect":
                reL, imL, reR, imR = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
                with torch.no_grad():
                    M_in = (SL.abs() + SR.abs()) * 0.5
                    vals = M_in[(m_tf_1 > 0.5).expand_as(M_in)]
                    if vals.numel():
                        if str(cfg.get("abs", {}).get("ref", "median_in")).lower().startswith(
                            "median"
                        ):
                            ref_mag = torch.median(vals)
                        else:
                            ref_mag = torch.mean(vals)
                    else:
                        ref_mag = torch.tensor(1.0, device=M_in.device)
                    ref_scale = (
                        ref_mag * float(cfg.get("abs", {}).get("amp_scale", 3.0)) + 1e-6
                    )
                cap = float(cfg.get("abs", {}).get("reim_cap", 2.0))
                reL = torch.tanh(reL) * cap * ref_scale
                imL = torch.tanh(imL) * cap * ref_scale
                reR = torch.tanh(reR) * cap * ref_scale
                imR = torch.tanh(imR) * cap * ref_scale
                S_pred_L = torch.complex(reL.to(torch.float32), imL.to(torch.float32))
                S_pred_R = torch.complex(reR.to(torch.float32), imR.to(torch.float32))
                S_pred_L = align_to_spec(SL, S_pred_L)
                S_pred_R = align_to_spec(SR, S_pred_R)
                Smix_L, Smix_R = hard_mix_outside(SL, SR, S_pred_L, S_pred_R, m_tf_1)
                yL = torch.istft(
                    Smix_L,
                    int(cfg["n_fft"]),
                    int(cfg["hop"]),
                    window=base_win,
                    length=corrupt.shape[-1],
                )
                yR = torch.istft(
                    Smix_R,
                    int(cfg["n_fft"]),
                    int(cfg["hop"]),
                    window=base_win,
                    length=corrupt.shape[-1],
                )
                y_hat = torch.stack([yL, yR], dim=1)

            else:
                # polar (ratio/resid) – same head as training
                aL, dL, aR, dR = head_polar_param(
                    out,
                    amp_max_eval,
                    phi_cap_eval,
                    a_min=a_min_now,
                    mode=str(param_mode),
                    beta=beta_res,
                )
                ML = mask_from_polar(aL, dL)
                MR = mask_from_polar(aR, dR)
                ML_ref = align_to_spec(SL, ML)
                MR_ref = align_to_spec(SR, MR)
                Smix_L, Smix_R = hard_mix_outside(
                    SL, SR, ML_ref * SL, MR_ref * SR, m_tf_1
                )
                yL = torch.istft(
                    Smix_L,
                    int(cfg["n_fft"]),
                    int(cfg["hop"]),
                    window=base_win,
                    length=corrupt.shape[-1],
                )
                yR = torch.istft(
                    Smix_R,
                    int(cfg["n_fft"]),
                    int(cfg["hop"]),
                    window=base_win,
                    length=corrupt.shape[-1],
                )
                y_hat = torch.stack([yL, yR], dim=1)

            if cfg.get("oracle_eval", 0):
                y_hat = clean.clone()

            # losses / metrics (time-domain masks ONLY)
            ffts, hops = cfg["mrstft"]["ffts"], cfg["mrstft"]["hops"]

            mt_time = m_t[:, None, :]  # [B,1,T]
            core_samples = int(cfg.get("train_erode_frames", 3)) * int(cfg["hop"])
            mt_core_flat = erode_time_mask(m_t, core_samples)  # [B,T]
            mt_core = mt_core_flat[:, None, :]  # [B,1,T]

            l_in = -si_sdr_batch(y_hat * mt_core, clean * mt_core).mean()  # core SI-SDR
            l_out = F.l1_loss(y_hat * (1 - mt_time), corrupt * (1 - mt_time))
            l_mr = mrstft_mag_loss(
                y_hat * mt_time, clean * mt_time, ffts, hops, mr_bank
            )
            loss = float(
                (
                    cfg["w_time_in"] * l_in
                    + cfg["w_time_out"] * l_out
                    + cfg["w_mr_in"] * l_mr
                ).item()
            )
            losses.append(loss)

            # SI-SDRs
            sdr_noisy_in = si_sdr_batch(
                corrupt * mt_time, clean * mt_time
            ).cpu().numpy()
            sdr_in = si_sdr_batch(y_hat * mt_time, clean * mt_time).cpu().numpy()
            sdr_noisy_core = si_sdr_batch(
                corrupt * mt_core, clean * mt_core
            ).cpu().numpy()
            sdr_core = si_sdr_batch(y_hat * mt_core, clean * mt_core).cpu().numpy()
            sdr_all = si_sdr_batch(y_hat, clean).cpu().numpy()

            # MAEs: full inside / core / border (core defined via same erosion)
            mt_border_flat = (m_t - mt_core_flat).clamp(0.0, 1.0)

            mae_in = masked_mae(y_hat, clean, m_t).item()
            mae_core = masked_mae(y_hat, clean, mt_core_flat).item()
            mae_border = masked_mae(y_hat, clean, mt_border_flat).item()

            mae_in_all.append(mae_in)
            mae_core_all.append(mae_core)
            mae_border_all.append(mae_border)

            sdr_noisy_in_all.append(sdr_noisy_in)
            sdr_in_all.append(sdr_in)
            sdr_noisy_core_all.append(sdr_noisy_core)
            sdr_core_all.append(sdr_core)
            sdr_all_all.append(sdr_all)

    L = float(np.mean(losses)) if losses else 0.0
    sdr_noisy_in = np.concatenate(sdr_noisy_in_all)
    sdr_in = np.concatenate(sdr_in_all)
    sdr_noisy_c = np.concatenate(sdr_noisy_core_all)
    sdr_core = np.concatenate(sdr_core_all)
    sdr_all = np.concatenate(sdr_all_all)
    return {
        "loss": L,
        "si_sdr_in": float(np.mean(sdr_in)),
        "si_sdr_impr_in": float(np.mean(sdr_in - sdr_noisy_in)),
        "si_sdr_core": float(np.mean(sdr_core)),
        "si_sdr_core_impr": float(np.mean(sdr_core - sdr_noisy_c)),
        "si_sdr_all": float(np.mean(sdr_all)),
        "mae_in": float(np.mean(mae_in_all)),
        "mae_core": float(np.mean(mae_core_all)),
        "mae_border": float(np.mean(mae_border_all)),
        "n": sdr_in.size,
    }


def save_ckpt(cfg, model, opt, epoch, val_dict, name, ema=None):
    Path(cfg["ckpt_dir"]).mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "epoch": epoch,
        "cfg": cfg,
        "val": val_dict,
    }
    if ema is not None:
        state["ema_model"] = ema.state_dict()
    torch.save(state, Path(cfg["ckpt_dir"]) / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--resume", action="store_true",
                    help="Resume training from latest checkpoint in ckpt_dir")
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # -------- defaults --------
    cfg.setdefault("prepared_root", "data/prepared_voice_inpaint_v2")
    cfg.setdefault("val_root", "")
    cfg.setdefault("ckpt_dir", "checkpoints/voice_inpaint_v2")
    cfg.setdefault("sr", 44100)
    cfg.setdefault("n_fft", 2048)
    cfg.setdefault("hop", 512)
    cfg.setdefault("use_precomputed_stft", 1)
    cfg.setdefault("base", 64)
    cfg.setdefault("batch", 6)
    cfg.setdefault("epochs", 40)
    cfg.setdefault("lr", 2e-4)
    cfg.setdefault("weight_decay", 1e-4)
    cfg.setdefault("num_workers", 6)
    cfg.setdefault("grad_accum", 1)
    cfg.setdefault("grad_clip_norm", 1.0)
    cfg.setdefault("amp", 1)
    cfg.setdefault("seed", 1337)
    cfg.setdefault("ema", {"enabled": 1, "decay": 0.999, "warmup_epochs": 2})
    cfg.setdefault("mrstft", {"ffts": [1024, 2048, 4096], "hops": [256, 512, 1024]})

    # base weights
    cfg.setdefault("w_time_in", 1.0)
    cfg.setdefault("w_mr_in", 0.20)
    cfg.setdefault("w_mrcpx_in", 0.00)
    cfg.setdefault("w_time_out", 0.05)
    cfg.setdefault("w_ratio_in", 0.02)
    cfg.setdefault("w_mag_in", 0.15)
    cfg.setdefault("w_rms_in", 0.03)
    cfg.setdefault("w_cpx_abs", 0.50)
    cfg.setdefault("w_l1_in", 0.0)

    # erode/core & emphasis
    cfg.setdefault("erode_frames", 2)
    cfg.setdefault("train_erode_frames", 3)  # in hop units
    cfg.setdefault("center_gamma", 1.25)

    # caps / heads
    cfg.setdefault("amp_max", 6.0)
    cfg.setdefault("phi_cap", 0.60)
    cfg.setdefault("dropout", 0.05)
    cfg.setdefault("head_mode", "polar_ratio")  # or "abs_rect"
    cfg.setdefault("abs", {"ref": "median_in", "reim_cap": 2.0, "amp_scale": 3.0})
    cfg.setdefault("eval_caps", {})  # e.g. {"amp_max": 6.0, "phi_cap": 0.6}

    # polar param head
    cfg.setdefault("polar_param", "resid")  # resid → ratio mid-training
    cfg.setdefault("beta_resid", 1.2)
    cfg.setdefault("a_min", 0.90)
    cfg.setdefault("param_schedule", [])  # e.g. [[0,"resid"], [10,"ratio"]]
    cfg.setdefault("a_min_schedule", [])  # e.g. [[10, 0.95]]

    # schedules (optional)
    cfg.setdefault("amp_max_schedule", [[0, cfg["amp_max"]]])
    cfg.setdefault("phi_cap_schedule", [[0, cfg["phi_cap"]]])
    cfg.setdefault("warmup_frac", 0.05)
    # weight schedules placeholders (example use):
    cfg.setdefault("w_time_out_schedule", [])
    cfg.setdefault("w_rms_in_schedule", [])
    cfg.setdefault("w_ratio_in_schedule", [])
    cfg.setdefault("w_mag_in_schedule", [])
    cfg.setdefault("w_time_in_schedule", [])
    cfg.setdefault("w_mr_in_schedule", [])
    cfg.setdefault("w_l1_in_schedule", [])
    cfg.setdefault("resume", False)
    if args.resume:
        cfg["resume"] = True

    train(cfg)


if __name__ == "__main__":
    main()
