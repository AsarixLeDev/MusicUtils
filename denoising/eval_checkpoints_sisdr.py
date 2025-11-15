
#!/usr/bin/env python3
"""
eval_checkpoints_sisdr.py
-------------------------
Evaluate SI-SDR improvement (si_sdr_impr) across all checkpoints in a folder.

It will:
- Discover checkpoints in --ckpt_dir (e.g., music_unet_v2_epochXX.pt)
- For each, build the model using the saved config (base) and load weights
- Run evaluation on a prepared dataset (with or without STFT cache)
- Save results to CSV and a PNG plot

PowerShell example:
python eval_checkpoints_sisdr.py `
  --ckpt_dir "checkpoints" `
  --prepared_root "data/prepared_val" `
  --use_precomputed_stft 0 `
  --sr 44100 --n_fft 2048 --hop 512 `
  --num_val 1000 `
  --batch 4 --num_workers 2

If your prepared_val has STFT cache, set --use_precomputed_stft 1.
"""

import os, re, glob, json, math, argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import soundfile as sf
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------- Utils -----------------------
def log(msg): print(msg, flush=True)

def si_sdr_batch(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, C, T = estimate.shape
    e = estimate.reshape(B*C, T)
    r = reference.reshape(B*C, T)
    ref_energy = (r**2).sum(dim=1, keepdim=True) + eps
    scale = (e*r).sum(dim=1, keepdim=True) / ref_energy
    s_target = scale * r
    e_noise = e - s_target
    ratio = (s_target.pow(2).sum(dim=1) + eps) / (e_noise.pow(2).sum(dim=1) + eps)
    sdr = 10.0 * torch.log10(ratio + eps)
    sdr = sdr.view(B, C).mean(dim=1)
    return sdr

def list_checkpoints(ckpt_dir: str):
    paths = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    if not paths: return []
    # prefer epoch-number sorting if pattern matches
    tagged = []
    for p in paths:
        m = re.search(r"epoch(\d+)\.pt$", os.path.basename(p))
        if m:
            tagged.append((int(m.group(1)), p))
    if tagged:
        tagged.sort(key=lambda t: t[0])
        return [p for _, p in tagged]
    # fallback: mtime sort
    paths.sort(key=lambda p: os.path.getmtime(p))
    return paths

# ----------------------- Model -----------------------
class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),

            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet2D(nn.Module):
    def __init__(self, in_ch=2, base=32, out_ch=2):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base*2, base*4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(base*4, base*8)

        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, 2)
        self.dec3 = ConvBlock(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, 2)
        self.dec2 = ConvBlock(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, 2)
        self.dec1 = ConvBlock(base*2, base)
        self.out  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        # x: [B, C, Freq, Time]
        B, C, Freq, Time = x.shape
        padF = (8 - Freq % 8) % 8
        padT = (8 - Time % 8) % 8
        if padF or padT:
            x = F.pad(x, (0, padT, 0, padF))  # (W_left, W_right, H_top, H_bottom)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.enc4(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        y = torch.sigmoid(self.out(d1))

        if padF or padT:
            y = y[..., :Freq, :Time]
        return y

# ----------------------- Dataset -----------------------
class PreparedPairsDataset(torch.utils.data.Dataset):
    def __init__(self, root, use_stft=False):
        self.root = Path(root)
        with open(self.root/'manifest.jsonl','r',encoding='utf-8') as f:
            self.manifest = [json.loads(l) for l in f]
        # If any record lacks 'stft', disable stft mode
        self.use_stft = use_stft and all('stft' in r for r in self.manifest)
    def __len__(self): return len(self.manifest)
    def __getitem__(self, i):
        rec = self.manifest[i]
        noisy, _ = sf.read(self.root/rec['noisy'], always_2d=True)
        clean, _ = sf.read(self.root/rec['clean'], always_2d=True)
        noisy = torch.tensor(noisy.T, dtype=torch.float32)  # [2,T]
        clean = torch.tensor(clean.T, dtype=torch.float32)  # [2,T]
        if self.use_stft:
            import numpy as np
            M_N = np.load(self.root/rec['stft']['mag_noisy'])['x'].astype('float32')
            M_C = np.load(self.root/rec['stft']['mag_clean'])['x'].astype('float32')
            A_N = np.load(self.root/rec['stft']['ang_noisy'])['x'].astype('float32')
            M_N = torch.from_numpy(M_N); M_C = torch.from_numpy(M_C); A_N = torch.from_numpy(A_N)
            return noisy, clean, M_N, M_C, A_N, rec
        else:
            return noisy, clean, None, None, None, rec

def collate_maybe_stft(batch):
    noisy, clean, M_N, M_C, A_N, rec = zip(*batch)
    noisy = torch.stack(noisy, dim=0)
    clean = torch.stack(clean, dim=0)
    if any(m is None for m in M_N):
        return noisy, clean, None, None, None, rec
    M_N = torch.stack(M_N, dim=0)
    M_C = torch.stack(M_C, dim=0)
    A_N = torch.stack(A_N, dim=0)
    return noisy, clean, M_N, M_C, A_N, rec

# ----------------------- Eval core -----------------------
@torch.no_grad()
def evaluate_ckpt(model, dl, device, n_fft, hop, use_stft, n_limit=0):
    model.eval()
    win = torch.hann_window(n_fft, device=device)
    n_seen = 0
    sdr_noisy_all = []
    sdr_est_all = []

    for batch in dl:
        noisy, clean, M_N, M_C, A_N, rec = batch
        noisy = noisy.to(device)
        clean = clean.to(device)

        if use_stft and M_N is not None:
            M_N = M_N.to(device); A_N = A_N.to(device)
            x = torch.log1p(M_N)
            mask = model(x)
            mag_est = M_N * mask
            S_est_L = mag_est[:,0] * torch.exp(1j*A_N[:,0])
            S_est_R = mag_est[:,1] * torch.exp(1j*A_N[:,1])
            yL = torch.istft(S_est_L, n_fft=n_fft, hop_length=hop, window=win, length=noisy.shape[-1])
            yR = torch.istft(S_est_R, n_fft=n_fft, hop_length=hop, window=win, length=noisy.shape[-1])
            y_hat = torch.stack([yL, yR], dim=1)
        else:
            S_noisy_L = torch.stft(noisy[:,0,:], n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            S_noisy_R = torch.stft(noisy[:,1,:], n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            mag_noisy = torch.stack([S_noisy_L.abs(), S_noisy_R.abs()], dim=1)
            x = torch.log1p(mag_noisy)
            mask = model(x)
            mag_est = mag_noisy * mask
            S_est_L = mag_est[:,0] * torch.exp(1j*torch.angle(S_noisy_L))
            S_est_R = mag_est[:,1] * torch.exp(1j*torch.angle(S_noisy_R))
            yL = torch.istft(S_est_L, n_fft=n_fft, hop_length=hop, window=win, length=noisy.shape[-1])
            yR = torch.istft(S_est_R, n_fft=n_fft, hop_length=hop, window=win, length=noisy.shape[-1])
            y_hat = torch.stack([yL, yR], dim=1)

        sdr_noisy = si_sdr_batch(noisy, clean).cpu().numpy()
        sdr_est   = si_sdr_batch(y_hat, clean).cpu().numpy()
        sdr_noisy_all.append(sdr_noisy)
        sdr_est_all.append(sdr_est)

        n_seen += noisy.size(0)
        if n_limit and n_seen >= n_limit:
            break

    if not sdr_est_all:
        return float("nan"), float("nan")

    sdr_noisy_all = np.concatenate(sdr_noisy_all)
    sdr_est_all   = np.concatenate(sdr_est_all)
    si_sdr        = float(np.mean(sdr_est_all))
    si_sdr_impr   = float(np.mean(sdr_est_all - sdr_noisy_all))
    return si_sdr, si_sdr_impr

# ----------------------- Main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", type=str, required=True)
    ap.add_argument("--prepared_root", type=str, required=True, help="Prepared validation dataset")
    ap.add_argument("--use_precomputed_stft", type=int, default=0)
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--n_fft", type=int, default=2048)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--num_val", type=int, default=1000, help="Max examples to evaluate (0=all)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_csv", type=str, default="sisdr_impr_vs_epoch.csv")
    ap.add_argument("--out_png", type=str, default="sisdr_impr_vs_epoch.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")

    # Dataset / loader
    ds = PreparedPairsDataset(args.prepared_root, use_stft=bool(args.use_precomputed_stft))
    if args.num_val and args.num_val < len(ds):
        # create a subset view by slicing manifest (uniform sample would need indices shuffle;
        # for stability we just take first num_val)
        ds.manifest = ds.manifest[:args.num_val]
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=False,
                                     num_workers=args.num_workers, pin_memory=True,
                                     collate_fn=collate_maybe_stft)

    ckpts = list_checkpoints(args.ckpt_dir)
    if not ckpts:
        log(f"No checkpoints found in {args.ckpt_dir}")
        return

    rows = []
    for p in tqdm(ckpts, desc="checkpoints"):
        ckpt = torch.load(p, map_location=device)

        # Build model with the right base
        state = ckpt["model"]
        cfg = ckpt.get("cfg", {})
        base = int(cfg.get("base", 0))

        # If base not recorded, infer from first conv weight
        if not base or base <= 0:
            # enc1.net.0.weight is [base, in_ch, 3, 3]
            w0 = state.get("enc1.net.0.weight") or state.get("_orig_mod.enc1.net.0.weight")
            if w0 is None:
                raise RuntimeError("Cannot infer 'base' width from checkpoint (missing enc1.net.0.weight)")
            base = w0.shape[0]

        # Build model and load weights
        model = UNet2D(in_ch=2, base=base, out_ch=2).to(device)

        # Robust load (handle optional '_orig_mod.' prefix)
        try:
            missing, unexpected = model.load_state_dict(state, strict=False)
        except Exception:
            state2 = {(k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k): v
                      for k, v in state.items()}
            missing, unexpected = model.load_state_dict(state2, strict=False)

        if missing or unexpected:
            log(f"[warn] load_state_dict issues for {os.path.basename(p)}: "
                f"missing={len(missing)} unexpected={len(unexpected)}")

        # Evaluate
        si_sdr, si_sdr_impr = evaluate_ckpt(
            model, dl, device,
            n_fft=args.n_fft, hop=args.hop,
            use_stft=ds.use_stft,
            n_limit=args.num_val
        )

        # Extract epoch
        m = re.search(r"epoch(\d+)\.pt$", os.path.basename(p))
        epoch = int(m.group(1)) if m else None

        rows.append((epoch, os.path.basename(p), si_sdr, si_sdr_impr))

    # Sort by epoch (None last)
    rows.sort(key=lambda r: (999999 if r[0] is None else r[0], r[1]))

    # Write CSV
    import csv
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch","checkpoint","si_sdr","si_sdr_impr"])
        for r in rows:
            w.writerow(r)

    # Plot
    xs = [r[0] if r[0] is not None else float('nan') for r in rows]
    ys = [r[3] for r in rows]
    plt.figure(figsize=(8,4.5))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("SI-SDR improvement (dB)")
    plt.title("Validation SI-SDR Improvement vs Checkpoint")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_png, dpi=150)

    log(f"Wrote CSV: {args.out_csv}")
    log(f"Wrote PNG: {args.out_png}")

if __name__ == "__main__":
    main()
