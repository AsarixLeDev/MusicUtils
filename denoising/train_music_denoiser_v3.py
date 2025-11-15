#!/usr/bin/env python3
"""
train_music_denoiser_v3.py
--------------------------
High-fidelity denoising with a complex U-Net and phase-aware masking.

What you get
- Complex ratio masking (heads: polar | rect | mag)
- Phase-residual loss (energy-weighted, gated, ramped)
- (Mag + Complex) MR-STFT losses
- Stable fp32 complex STFT/iSTFT under AMP
- EMA validation; ReduceLROnPlateau schedule
- Precomputed STFT cache support
- Clear debug prints each epoch/batch:
  * RMS(est)/RMS(noisy)
  * |M| mean/p50/p90 (+ cap)
  * mag-only & phase-only ΔSI-SDR
  * phase residual error (deg) & cosine similarity
  * phase-gate coverage (% of TF bins)
  * phase |Δφ| p50 / p90 and cap

CLI:
  python train_music_denoiser_v3.py --config cfg/train_voice_denoise.yml
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm


# ----------------- utils -----------------
def log(msg): print(msg, flush=True)
def count_params(m): return sum(p.numel() for p in m.parameters())


def set_fast_kernels():
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


# === SI-SDR (training-compatible: no mean-centering) ===
def si_sdr_batch(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Per-sample SI-SDR (dB) averaged over channels (no mean-centering).
    estimate, reference: [B, C, T] -> [B]
    """
    B, C, T = estimate.shape
    e = estimate.reshape(B*C, T)
    r = reference.reshape(B*C, T)
    ref_energy = (r**2).sum(dim=1, keepdim=True) + eps
    scale = (e*r).sum(dim=1, keepdim=True) / ref_energy
    s_target = scale * r
    e_noise  = e - s_target
    ratio = (s_target.pow(2).sum(dim=1) + eps) / (e_noise.pow(2).sum(dim=1) + eps)
    sdr = 10.0 * torch.log10(ratio + eps)
    return sdr.view(B, C).mean(dim=1)


def si_sdr_loss(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return -si_sdr_batch(estimate, reference, eps=eps).mean()


# ----------------- MR-STFT losses -----------------
def mrstft_mag_loss(wav_est, wav_ref, ffts, hops, device):
    loss = 0.0
    for n, h in zip(ffts, hops):
        win = torch.hann_window(n, device=device)
        Se0 = torch.stft(wav_est[:, 0, :], n, h, window=win, return_complex=True).abs()
        Se1 = torch.stft(wav_est[:, 1, :], n, h, window=win, return_complex=True).abs()
        Sr0 = torch.stft(wav_ref[:, 0, :], n, h, window=win, return_complex=True).abs()
        Sr1 = torch.stft(wav_ref[:, 1, :], n, h, window=win, return_complex=True).abs()
        loss += F.l1_loss(Se0, Sr0) + F.l1_loss(Se1, Sr1)
    return loss / max(1, len(ffts))


def mrstft_cpx_loss(wav_est: torch.Tensor, wav_ref: torch.Tensor, ffts, hops, device):
    """
    Complex MR-STFT L1 on real+imag, per channel. wav_*: [B, 2, T]
    """
    loss = 0.0
    for n, h in zip(ffts, hops):
        win = torch.hann_window(n, device=device)
        SeL = torch.stft(wav_est[:, 0, :], n, h, window=win, return_complex=True)
        SrL = torch.stft(wav_ref[:, 0, :], n, h, window=win, return_complex=True)
        SeR = torch.stft(wav_est[:, 1, :], n, h, window=win, return_complex=True)
        SrR = torch.stft(wav_ref[:, 1, :], n, h, window=win, return_complex=True)
        loss += (F.l1_loss(SeL.real, SrL.real) + F.l1_loss(SeL.imag, SrL.imag) +
                 F.l1_loss(SeR.real, SrR.real) + F.l1_loss(SeR.imag, SrR.imag))
    return loss / max(1, len(ffts))


# ----------------- IO helpers -----------------
def write_wav(path, x, sr):
    x = x.detach().cpu().numpy().T  # [T,C]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sr)


def debug_diff(noisy, clean, scale=0.5):
    d = (noisy - clean)
    peak = max(1e-6, float(d.abs().max()))
    return torch.clamp(d / peak * scale, -1, 1)


def strip_orig_mod_keys(sd: dict):
    return {(k.replace("_orig_mod.", "") if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}


# ----------------- complex reconstruction -----------------
def istft_from_masked(S_noisy, m_re, m_im, win, n_fft, hop, length):
    ML = torch.complex(m_re.to(torch.float32), m_im.to(torch.float32))
    Y  = ML.to(torch.complex64) * S_noisy
    with torch.amp.autocast("cuda", enabled=False):
        y = torch.istft(Y, n_fft, hop, window=win, length=length)
    return y


def istft_from_polar(S_noisy, amp, dphi, win, n_fft, hop, length):
    m_re = amp.to(torch.float32) * torch.cos(dphi.to(torch.float32))
    m_im = amp.to(torch.float32) * torch.sin(dphi.to(torch.float32))
    return istft_from_masked(S_noisy, m_re, m_im, win, n_fft, hop, length)


# ----------------- model -----------------
class ConvBlock(nn.Module):
    """GN+SiLU for stability (swap BN if you prefer)."""
    def __init__(self, c_in, c_out, groups=8):
        super().__init__()
        g = groups if (c_out % groups) == 0 else 1
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out, eps=1e-5, affine=True),
            nn.SiLU(True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(g, c_out, eps=1e-5, affine=True),
            nn.SiLU(True),
        )
    def forward(self, x): return self.net(x)


class UNet2D(nn.Module):
    """
    Input : [B, 2, F, T]
    Output: [B, 4, F, T] (polar/rect) or [B, 2, F, T] (mag)
    """
    def __init__(self, in_ch=2, base=48, out_ch=4):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base);     self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base*2);    self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base*2, base*4);  self.pool3 = nn.MaxPool2d(2)
        self.bott = ConvBlock(base*4, base*8)
        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, 2); self.dec3 = ConvBlock(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, 2); self.dec2 = ConvBlock(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base,   2, 2); self.dec1 = ConvBlock(base*2, base)
        self.proj = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        B, C, Fq, Tq = x.shape
        pF = (8 - Fq % 8) % 8; pT = (8 - Tq % 8) % 8
        if pF or pT: x = F.pad(x, (0, pT, 0, pF))  # pad time then freq

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b  = self.bott(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        y  = self.proj(d1)
        if pF or pT: y = y[..., :Fq, :Tq]
        return y


# ----------------- dataset -----------------
class PreparedPairsDataset(torch.utils.data.Dataset):
    """
    manifest.jsonl lines:
      {
        "id": "...",
        "noisy": "wavs/ex-000001_noisy.wav",
        "clean": "wavs/ex-000001_clean.wav",
        "stft": {"mag_noisy": "stft/ex-000001_mag_noisy.npz",
                 "ang_noisy": "stft/ex-000001_ang_noisy.npz"}  # optional
      }
    """
    def __init__(self, root: str, use_stft: bool):
        self.root = Path(root)
        with open(self.root/'manifest.jsonl','r',encoding='utf-8') as f:
            self.manifest = [json.loads(l) for l in f]
        self.use_stft = use_stft and all('stft' in r for r in self.manifest)
    def __len__(self): return len(self.manifest)
    def __getitem__(self, i):
        rec = self.manifest[i]
        noisy, _ = sf.read(self.root/rec['noisy'], always_2d=True)
        clean, _ = sf.read(self.root/rec['clean'], always_2d=True)
        noisy = torch.tensor(noisy.T, dtype=torch.float32)  # [2,T]
        clean = torch.tensor(clean.T, dtype=torch.float32)  # [2,T]
        if self.use_stft:
            M = np.load(self.root/rec['stft']['mag_noisy'])['x'].astype('float32')  # [2,F,T]
            A = np.load(self.root/rec['stft']['ang_noisy'])['x'].astype('float32')  # [2,F,T]
            return noisy, clean, torch.from_numpy(M), torch.from_numpy(A), rec
        else:
            return noisy, clean, None, None, rec


def collate_maybe_stft(batch):
    noisy, clean, M_N, A_N, rec = zip(*batch)
    noisy = torch.stack(noisy, 0); clean = torch.stack(clean, 0)
    M_N = None if any(m is None for m in M_N) else torch.stack(M_N, 0)
    A_N = None if any(a is None for a in A_N) else torch.stack(A_N, 0)
    return noisy, clean, M_N, A_N, rec


# ----------------- heads -----------------
def head_rect(out):
    m = torch.tanh(out).float()  # [B,4,F,T]
    return m[:,0], m[:,1], m[:,2], m[:,3]  # reL, imL, reR, imR


def head_polar(out, amp_max: float, phase_max: float):
    aL = torch.sigmoid(out[:,0]).float() * amp_max
    dL = torch.tanh(   out[:,1]).float() * phase_max
    aR = torch.sigmoid(out[:,2]).float() * amp_max
    dR = torch.tanh(   out[:,3]).float() * phase_max
    return aL, dL, aR, dR


def head_mag(out, amp_max: float):
    m = torch.sigmoid(out).float() * amp_max  # [B,2,F,T]
    return m[:,0], m[:,1]


# ----------------- phase residual loss (gated) -----------------
def phase_residual_loss(dphi_hat_L, dphi_hat_R,
                        S_noisy_L, S_noisy_R,
                        S_clean_L, S_clean_R,
                        alpha=0.5, mag_floor=1e-3, weight=0.2,
                        keep_L=None, keep_R=None):
    """
    Energy-weighted residual phase loss: 1 - cos(Δφ_hat - Δφ*).
    Δφ* = wrap(angle(S_clean) - angle(S_noisy)).
    'keep_L/R' are boolean masks to gate bins where phase matters.
    """
    if weight <= 0:
        return torch.tensor(0.0, device=S_noisy_L.device)

    phi_noisy_L = torch.angle(S_noisy_L);  phi_clean_L = torch.angle(S_clean_L)
    phi_noisy_R = torch.angle(S_noisy_R);  phi_clean_R = torch.angle(S_clean_R)
    dphi_tgt_L  = torch.atan2(torch.sin(phi_clean_L - phi_noisy_L), torch.cos(phi_clean_L - phi_noisy_L))
    dphi_tgt_R  = torch.atan2(torch.sin(phi_clean_R - phi_noisy_R), torch.cos(phi_clean_R - phi_noisy_R))

    mag_ref_L = torch.abs(S_clean_L); mag_mix_L = torch.abs(S_noisy_L)
    mag_ref_R = torch.abs(S_clean_R); mag_mix_R = torch.abs(S_noisy_R)

    # Energy-based weights
    wL = (mag_ref_L / (mag_ref_L + mag_mix_L + 1e-6)).pow(alpha) * (mag_ref_L > mag_floor)
    wR = (mag_ref_R / (mag_ref_R + mag_mix_R + 1e-6)).pow(alpha) * (mag_ref_R > mag_floor)

    # Apply keep masks (if provided)
    if keep_L is not None: wL = wL * keep_L
    if keep_R is not None: wR = wR * keep_R

    phase_err_L = 1.0 - torch.cos(dphi_hat_L - dphi_tgt_L)
    phase_err_R = 1.0 - torch.cos(dphi_hat_R - dphi_tgt_R)

    num = (wL * phase_err_L).sum() + (wR * phase_err_R).sum()
    den = (wL.sum() + wR.sum() + 1e-6)
    return (num / den) * weight


# ----------------- evaluation -----------------
@torch.no_grad()
def evaluate(model, dl_val, cfg, device, win, use_stft: bool, n_limit: int = 0):
    model.eval()
    head_mode = str(cfg.get("head", "polar"))
    amp_max   = float(cfg.get("amp_max", 1.3))
    phase_max = float(cfg.get("phase_max", math.pi))

    ffts, hops = cfg['mrstft']['ffts'], cfg['mrstft']['hops']
    w_time = float(cfg['lambda_time'])
    w_mag  = float(cfg['lambda_mag'])
    w_cpx  = float(cfg.get('w_cpx', 0.05))
    w_mr   = float(cfg['mrstft']['weight'])
    w_wave = float(cfg['lambda_wave'])
    w_ratio= float(cfg.get("w_ratio", 0.0))
    w_mrcpx = float(cfg.get('mrstft_cpx_weight', 0.0))

    phase_cfg    = cfg.get("phase_loss", {})
    w_phase_now  = float(phase_cfg.get("weight", 0.0))
    alpha        = float(phase_cfg.get("alpha", 0.5))
    mag_floor    = float(phase_cfg.get("mag_floor", 1e-3))
    gate_span_pct= float(phase_cfg.get("amp_gate_span_pct", 15.0))
    phi_cap_eval = float(cfg.get("phi_cap_eval", 0.0))  # optional, for print

    n_seen = 0
    losses = []
    sdr_noisy_all, sdr_est_all = [], []

    for b_idx, batch in enumerate(dl_val):
        noisy, clean, M_N, A_N, rec = batch
        noisy = noisy.to(device); clean = clean.to(device)

        # STFT inputs
        if use_stft and (M_N is not None) and (A_N is not None):
            M = M_N.to(device); A = A_N.to(device)
            x = torch.log1p(M)
            with torch.amp.autocast("cuda", enabled=bool(cfg["amp"])):
                out = model(x)
            with torch.amp.autocast("cuda", enabled=False):
                SL = (M[:,0]*torch.exp(1j*A[:,0])).to(torch.complex64)
                SR = (M[:,1]*torch.exp(1j*A[:,1])).to(torch.complex64)
        else:
            with torch.amp.autocast("cuda", enabled=False):
                SL = torch.stft(noisy[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                SR = torch.stft(noisy[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
            M = torch.stack([SL.abs(), SR.abs()], dim=1); A = torch.stack([torch.angle(SL), torch.angle(SR)], dim=1)
            with torch.amp.autocast("cuda", enabled=bool(cfg["amp"])):
                out = model(torch.log1p(M))

        # reconstruct estimate + gather head vars
        if head_mode == "rect":
            m = torch.tanh(out).float()
            reL, imL, reR, imR = m[:,0], m[:,1], m[:,2], m[:,3]
            with torch.amp.autocast("cuda", enabled=False):
                yL = istft_from_masked(SL, reL, imL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                yR = istft_from_masked(SR, reR, imR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                y_hat = torch.stack([yL, yR], dim=1)
            dphi_hat_L = torch.atan2(imL, reL); dphi_hat_R = torch.atan2(imR, reR)
            amp_hat_L = torch.sqrt(reL**2 + imL**2); amp_hat_R = torch.sqrt(reR**2 + imR**2)

        elif head_mode == "polar":
            aL, dL, aR, dR = head_polar(out, amp_max, phase_max)
            with torch.amp.autocast("cuda", enabled=False):
                yL = istft_from_polar(SL, aL, dL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                yR = istft_from_polar(SR, aR, dR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                y_hat = torch.stack([yL, yR], dim=1)
            dphi_hat_L, dphi_hat_R = dL, dR
            amp_hat_L,  amp_hat_R  = aL, aR

        else:  # mag
            mL, mR = head_mag(out, amp_max)
            with torch.amp.autocast("cuda", enabled=False):
                yL = torch.istft((M[:,0]*mL).to(torch.complex64) * torch.exp(1j*A[:,0]),
                                 cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
                yR = torch.istft((M[:,1]*mR).to(torch.complex64) * torch.exp(1j*A[:,1]),
                                 cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
                y_hat = torch.stack([yL, yR], dim=1)
            dphi_hat_L = dphi_hat_R = None
            amp_hat_L,  amp_hat_R  = mL, mR

        # losses (fp32)
        with torch.amp.autocast("cuda", enabled=False):
            S_est_L = torch.stft(y_hat[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
            S_est_R = torch.stft(y_hat[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
            S_clean_L = torch.stft(clean[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
            S_clean_R = torch.stft(clean[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)

            l_time = si_sdr_loss(y_hat, clean)
            l_mag  = F.l1_loss(S_est_L.abs(), S_clean_L.abs()) + F.l1_loss(S_est_R.abs(), S_clean_R.abs())
            l_cpx  = (F.l1_loss(S_est_L.real,S_clean_L.real) + F.l1_loss(S_est_L.imag,S_clean_L.imag) +
                      F.l1_loss(S_est_R.real,S_clean_R.real) + F.l1_loss(S_est_R.imag,S_clean_R.imag)) \
                      if head_mode in ("rect","polar") else torch.tensor(0.0, device=device)
            l_mr   = mrstft_mag_loss(y_hat, clean, ffts, hops, device)
            l_wave = F.l1_loss(y_hat, clean)
            l_mrcpx = mrstft_cpx_loss(y_hat, clean, ffts, hops, device) if (w_mrcpx>0) else 0.0

            # ratio reg (magnitude domain)
            if w_ratio > 0 and head_mode in ("polar","mag"):
                with torch.amp.autocast("cuda", enabled=False):
                    S_noisy_L2 = torch.stft(noisy[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                    S_noisy_R2 = torch.stft(noisy[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                R_L = (S_clean_L.abs()/(S_noisy_L2.abs()+1e-4)).clamp_(0.0, amp_max)
                R_R = (S_clean_R.abs()/(S_noisy_R2.abs()+1e-4)).clamp_(0.0, amp_max)
                ratio_reg = F.l1_loss(amp_hat_L, R_L) + F.l1_loss(amp_hat_R, R_R)
            else:
                ratio_reg = torch.tensor(0.0, device=device)

            # === gated phase loss ===
            if head_mode in ("rect","polar") and w_phase_now > 0:
                mag_ref_L = torch.abs(S_clean_L); mag_ref_R = torch.abs(S_clean_R)
                span = gate_span_pct / 100.0
                keep_L = (mag_ref_L > mag_floor) & (amp_hat_L > (1.0 - span)) & (amp_hat_L < (1.0 + span))
                keep_R = (mag_ref_R > mag_floor) & (amp_hat_R > (1.0 - span)) & (amp_hat_R < (1.0 + span))
                L_phase = phase_residual_loss(
                    dphi_hat_L, dphi_hat_R, SL, SR, S_clean_L, S_clean_R,
                    alpha=alpha, mag_floor=mag_floor, weight=w_phase_now,
                    keep_L=keep_L, keep_R=keep_R
                )
            else:
                L_phase = torch.tensor(0.0, device=device)

            loss = (w_time * l_time
                    + w_mag  * l_mag
                    + w_cpx  * l_cpx
                    + w_mr   * l_mr
                    + w_wave * l_wave
                    + w_ratio * ratio_reg
                    + w_mrcpx * l_mrcpx
                    + L_phase)

        losses.append(loss.item())
        sdr_noisy_all.append(si_sdr_batch(noisy, clean).cpu().numpy())
        sdr_est_all.append(  si_sdr_batch(y_hat, clean).cpu().numpy())

        # eval debug (first batch)
        if b_idx == 0 and cfg.get("debug_mag_phase", 1):
            with torch.amp.autocast("cuda", enabled=False):
                yL_mag = istft_from_polar(SL, amp_hat_L, torch.zeros_like(amp_hat_L), win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                yR_mag = istft_from_polar(SR, amp_hat_R, torch.zeros_like(amp_hat_R), win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                y_mag  = torch.stack([yL_mag, yR_mag], dim=1)
                yL_ph = istft_from_polar(SL, torch.ones_like(amp_hat_L), dphi_hat_L if dphi_hat_L is not None else torch.zeros_like(amp_hat_L),
                                         win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                yR_ph = istft_from_polar(SR, torch.ones_like(amp_hat_R), dphi_hat_R if dphi_hat_R is not None else torch.zeros_like(amp_hat_R),
                                         win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                y_ph = torch.stack([yL_ph, yR_ph], dim=1)

            d_mag = float((si_sdr_batch(y_mag, clean) - si_sdr_batch(noisy, clean)).mean().item())
            d_phi = float((si_sdr_batch(y_ph,  clean) - si_sdr_batch(noisy, clean)).mean().item())
            num = (y_hat**2).mean().sqrt().item()+1e-9; den=(noisy**2).mean().sqrt().item()+1e-9
            log(f"[eval dbg] RMS(est)/RMS(noisy) = {num/den:.3f}")
            log(f"[eval dbg] mag-only ΔSI-SDR = {d_mag:+.2f} dB | phase-only ΔSI-SDR = {d_phi:+.2f} dB")

            # Phase residual error & cosine similarity (on gated bins)
            if head_mode in ("rect","polar") and w_phase_now > 0:
                phi_noisy_L = torch.angle(SL);  phi_clean_L = torch.angle(S_clean_L)
                phi_noisy_R = torch.angle(SR);  phi_clean_R = torch.angle(S_clean_R)
                dphi_tgt_L  = torch.atan2(torch.sin(phi_clean_L - phi_noisy_L), torch.cos(phi_clean_L - phi_noisy_L))
                dphi_tgt_R  = torch.atan2(torch.sin(phi_clean_R - phi_noisy_R), torch.cos(phi_clean_R - phi_noisy_R))
                span = gate_span_pct / 100.0
                keep_L = (torch.abs(S_clean_L) > mag_floor) & (amp_hat_L > (1.0 - span)) & (amp_hat_L < (1.0 + span))
                keep_R = (torch.abs(S_clean_R) > mag_floor) & (amp_hat_R > (1.0 - span)) & (amp_hat_R < (1.0 + span))
                cov = float((keep_L.float().mean() + keep_R.float().mean()).item() / 2.0)
                log(f"[eval dbg] phase-gate coverage ≈ {cov*100:.1f}% of TF bins")
                # magnitude of predicted delta phase (for print)
                dabs = torch.cat([torch.abs(dphi_hat_L.reshape(-1)), torch.abs(dphi_hat_R.reshape(-1))], 0)
                p50 = float(torch.rad2deg(torch.quantile(dabs, 0.5)).item())
                p90 = float(torch.rad2deg(torch.quantile(dabs, 0.9)).item())
                cap_deg = float(torch.rad2deg(torch.tensor(phi_cap_eval))) if phi_cap_eval > 0 else 0.0
                if cap_deg > 0: log(f"[eval dbg] phase |Δφ| p50={p50:.1f}°  p90={p90:.1f}°  (cap={cap_deg:.1f}°)")

                cos_sim = (torch.cos((dphi_hat_L - dphi_tgt_L))[keep_L].mean() + torch.cos((dphi_hat_R - dphi_tgt_R))[keep_R].mean())/2.0
                phase_err = (1.0 - torch.cos((dphi_hat_L - dphi_tgt_L)))[keep_L].mean() * 0.5 + \
                            (1.0 - torch.cos((dphi_hat_R - dphi_tgt_R)))[keep_R].mean() * 0.5
                err_deg = float(torch.rad2deg(torch.arccos(torch.clamp(1.0 - phase_err, -1, 1))).item())
                log(f"[eval dbg] phase residual: error≈{err_deg:.1f}°  cos-sim≈{float(cos_sim.item()):.3f}")

        n_seen += noisy.size(0)
        if n_limit and n_seen >= n_limit: break

    loss_mean = float(np.mean(losses)) if losses else float('inf')
    sdr_noisy_all = np.concatenate(sdr_noisy_all) if sdr_noisy_all else np.array([])
    sdr_est_all   = np.concatenate(sdr_est_all)   if sdr_est_all   else np.array([])
    si_sdr        = float(np.mean(sdr_est_all)) if sdr_est_all.size else float('-inf')
    si_sdr_impr   = float(np.mean(sdr_est_all - sdr_noisy_all)) if sdr_est_all.size else float('-inf')

    # waveform stats (last batch)
    wave_L1   = float(torch.mean(torch.abs(y_hat - clean)).item())
    clean_rms = torch.sqrt(torch.mean(clean**2, dim=(1,2)) + 1e-12)
    err_rms   = torch.sqrt(torch.mean((y_hat - clean)**2, dim=(1,2)))
    wave_NRMSE = float(torch.mean(err_rms / (clean_rms + 1e-12)).item())

    return {"loss": loss_mean, "si_sdr": si_sdr, "si_sdr_impr": si_sdr_impr,
            "wave_l1": wave_L1, "wave_nrmse": wave_NRMSE, "n_seen": int(n_seen)}


def find_latest_checkpoint(ckpt_dir: str):
    paths = sorted(Path(ckpt_dir).glob("*.pt"))
    if not paths: return None
    import re
    tagged = [(int(m.group(1)), p) for p in paths if (m := re.search(r"epoch(\d+)\.pt$", p.name))]
    if tagged:
        tagged.sort(key=lambda t: t[0])
        return str(tagged[-1][1])
    return str(sorted(paths, key=lambda p: p.stat().st_mtime)[-1])


# ----------------- schedules -----------------
def ramped(w: float, ep: int, ramp: int) -> float:
    return 0.0 if ramp <= 0 else (w * min(1.0, max(0.0, ep / ramp)))


def get_sched(epoch: int, cfg: dict):
    """
    Magnitude-first curriculum, then phase with a cap and gated loss.
    Also performs a **final polish** on the last K epochs:
      - boosts lambda_wave, MR-STFT mag weight and MR-STFT complex weight
        (linearly ramped across the final K epochs).
    """
    sch = {
        "lam_t": cfg["lambda_time"],
        "lam_m": cfg["lambda_mag"],
        "lam_w": cfg["lambda_wave"],
        "mr_w":  cfg["mrstft"]["weight"],
        "w_cpx": float(cfg.get("w_cpx", 0.05)),
        "w_ratio": float(cfg.get("w_ratio", 0.0)),
        "w_mrcpx": float(cfg.get("mrstft_cpx_weight", 0.0)),
        "m_cap": float(cfg.get("mask_cap", 1.12)),
        "m_floor": float(cfg.get("mask_floor", 0.94)),
        "phi_cap": 0.0,  # phase cap (rad) grows after freeze
        "gate_span_pct": float(cfg.get("phase_loss", {}).get("amp_gate_span_pct", 15.0)),
    }

    freeze = int(cfg.get("phase_freeze_epochs", 8))
    ramp_ep = int(cfg.get("phase_loss", {}).get("ramp_epochs", 10))
    phi_cap_max = float(cfg.get("phi_cap_max", 1.20))
    phi_cap_gain = float(cfg.get("phi_cap_gain", 0.10))

    # E1-2: conservative
    if epoch < 3:
        sch.update({"lam_m": 0.10, "mr_w": 0.0, "lam_w": 0.0, "w_cpx": 0.0, "w_ratio": 0.0,
                    "m_cap": 1.05, "m_floor": 0.98, "gate_span_pct": 25.0})
    # E3..freeze-1: magnitude uptake, phase frozen
    elif epoch < freeze:
        sch.update({"lam_m": 0.15, "mr_w": 0.05, "lam_w": 0.0, "w_cpx": 0.0, "w_ratio": 0.0,
                    "m_cap": min(1.12, 1.05 + 0.015 * (epoch - 2)), "m_floor": 0.95,
                    "gate_span_pct": 25.0})
    else:
        # E>=freeze: open phase; ramp phase cap; gradually tighten amplitude gate
        phi_cap = min(phi_cap_max, phi_cap_gain * (epoch - freeze))
        # shrink from 25% to 12% linearly over ~ (freeze..freeze+12)
        span_hi, span_lo = 25.0, 12.0
        tspan = max(0.0, min(1.0, (epoch - freeze) / 12.0))
        span_now = span_hi + (span_lo - span_hi) * tspan

        sch["phi_cap"] = phi_cap
        if epoch < freeze + 4:
            sch.update({"lam_m": 0.15, "mr_w": 0.05, "lam_w": 0.0, "w_cpx": 0.0, "w_ratio": 0.0,
                        "m_cap": 1.12, "m_floor": 0.94, "gate_span_pct": span_now})
        elif epoch < 20:
            sch.update({"lam_t": 0.9, "lam_m": 0.18, "mr_w": 0.08, "lam_w": 0.01,
                        "w_cpx": 0.05, "w_ratio": 0.01, "m_cap": 1.14, "m_floor": 0.93,
                        "gate_span_pct": span_now})
            # small complex MR-STFT ramp (optional)
            base_cpx = float(cfg.get("mrstft_cpx_weight", 0.0))
            sch["w_mrcpx"] = max(sch["w_mrcpx"], min(0.03, base_cpx + 0.03 * ((epoch - (freeze + 4)) / 6.0)))
        else:
            sch.update({"lam_t": 0.8, "lam_m": 0.20, "mr_w": 0.08, "lam_w": 0.02,
                        "w_cpx": 0.05, "w_ratio": 0.01, "m_cap": 1.18, "m_floor": 0.93,
                        "gate_span_pct": max(10.0, span_now)})

    # -------- Final 3‑epoch polish (ramped) --------
    fp = dict(cfg.get("final_polish", {}))
    last_k      = int(fp.get("last_k", 3))
    tgt_lam_w   = float(fp.get("lambda_wave", 0.03))
    tgt_mr_w    = float(fp.get("mrstft_weight", 0.10))
    tgt_mrcpx_w = float(fp.get("mrstft_cpx_weight", 0.02))

    total_epochs = int(cfg["epochs"])
    start_polish = max(1, total_epochs - last_k + 1)  # e.g., 68 for 70 with last_k=3
    if epoch >= start_polish:
        if last_k <= 1:
            frac = 1.0
        else:
            frac = (epoch - start_polish) / (last_k - 1)
            frac = max(0.0, min(1.0, frac))
        # linear ramp from current schedule to final targets
        sch["lam_w"] = sch["lam_w"] + (tgt_lam_w - sch["lam_w"]) * frac
        sch["mr_w"]  = sch["mr_w"]  + (tgt_mr_w  - sch["mr_w"])  * frac
        sch["w_mrcpx"]=sch["w_mrcpx"] + (tgt_mrcpx_w - sch["w_mrcpx"]) * frac

    return sch


# ----------------- train -----------------
def train(cfg):
    set_fast_kernels()
    torch.manual_seed(cfg['seed']); random.seed(cfg['seed'])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    log("========== TRAINING SUMMARY (v3+) ==========")
    log(f"Device: {device} | AMP: {bool(cfg['amp'])}")
    if device == "cuda": log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"SR={cfg['sr']} | n_fft={cfg['n_fft']} hop={cfg['hop']}")
    log(f"Prepared root: {cfg['prepared_root']} | use_precomputed_stft: {bool(cfg['use_precomputed_stft'])}")
    log(f"Base={cfg['base']} | Batch={cfg['batch']} | Epochs={cfg['epochs']}")
    log(f"Head: {cfg.get('head','polar')} | EMA: {bool(cfg['ema']['enabled'])}")
    log("============================================")

    head_mode = str(cfg.get("head", "polar")).lower()
    out_ch = 4 if head_mode in ("polar","rect") else 2
    model = UNet2D(in_ch=2, base=cfg['base'], out_ch=out_ch).to(device)
    if cfg.get("channels_last", 0): model = model.to(memory_format=torch.channels_last)

    try:
        if int(cfg.get("compile", 0)) == 1:
            model = torch.compile(model, mode="reduce-overhead"); log("[compile] enabled")
        else:
            log("[compile] disabled")
    except Exception as e:
        log(f"[compile] skipped: {e}")

    ema = None
    if cfg['ema']['enabled']:
        ema = UNet2D(in_ch=2, base=cfg['base'], out_ch=out_ch).to(device)
        ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["amp"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, cooldown=0, min_lr=1e-6)
    win = torch.hann_window(cfg['n_fft'], device=device)

    use_stft = bool(cfg['use_precomputed_stft'])
    ds  = PreparedPairsDataset(cfg['prepared_root'], use_stft=use_stft)
    dl  = torch.utils.data.DataLoader(ds, batch_size=cfg['batch'], shuffle=True,
                                      num_workers=cfg['num_workers'], pin_memory=True,
                                      collate_fn=collate_maybe_stft)
    dl_val = None
    if cfg.get("val_root", ""):
        ds_val = PreparedPairsDataset(cfg['val_root'], use_stft=use_stft)
        vb = min(4, cfg['batch'])
        dl_val = torch.utils.data.DataLoader(ds_val, batch_size=vb, shuffle=False,
                                             num_workers=cfg['num_workers'], pin_memory=True,
                                             collate_fn=collate_maybe_stft)
        log(f"Validation set: {len(ds_val)} examples")
    else:
        log("Validation set: (none)")
    log(f"Dataset size: {len(ds)} examples")
    log(f"Model params: {count_params(model)/1e6:.2f} M")

    # === Resume ===
    start_epoch = 0; global_step = 0
    Path(cfg['ckpt_dir']).mkdir(parents=True, exist_ok=True)
    resume_from = cfg.get("ckpt") or (find_latest_checkpoint(cfg['ckpt_dir']) if int(cfg.get("resume", 1))==1 else None)
    if resume_from and Path(resume_from).exists():
        log(f"[resume] Loading checkpoint: {resume_from}")
        ckpt = torch.load(resume_from, map_location=device)
        if "phase_loss" in cfg and "phase_loss" in ckpt.get("cfg", {}):
            ckpt["cfg"]["phase_loss"].update(cfg["phase_loss"])
        try:    model.load_state_dict(ckpt["model"], strict=False)
        except: model.load_state_dict(strip_orig_mod_keys(ckpt["model"]), strict=False)
        if "optimizer" in ckpt:
            try: opt.load_state_dict(ckpt["optimizer"])
            except Exception as e: log(f"[resume] optimizer not loaded: {e}")
        if "scaler" in ckpt and bool(cfg["amp"]) and ckpt["scaler"] is not None:
            try: scaler.load_state_dict(ckpt["scaler"])
            except Exception as e: log(f"[resume] scaler not loaded: {e}")
        start_epoch = int(ckpt.get("epoch", 0)); global_step = int(ckpt.get("global_step", 0))
        log(f"[resume] start_epoch={start_epoch} global_step={global_step}")

    # === Dry run ===
    log("Dry-run forward/backward...")
    noisy, clean, M_N, A_N, rec = next(iter(dl))
    noisy = noisy.to(device); clean = clean.to(device)
    if use_stft and (M_N is not None) and (A_N is not None):
        M = M_N.to(device); A = A_N.to(device)
        x = torch.log1p(M)
        with torch.amp.autocast("cuda", enabled=bool(cfg["amp"])): out = model(x)
        with torch.amp.autocast("cuda", enabled=False):
            SL = (M[:,0]*torch.exp(1j*A[:,0])).to(torch.complex64)
            SR = (M[:,1]*torch.exp(1j*A[:,1])).to(torch.complex64)
    else:
        with torch.amp.autocast("cuda", enabled=False):
            SL = torch.stft(noisy[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
            SR = torch.stft(noisy[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
        M = torch.stack([SL.abs(), SR.abs()], dim=1); A = torch.stack([torch.angle(SL), torch.angle(SR)], dim=1)
        with torch.amp.autocast("cuda", enabled=bool(cfg["amp"])): out = model(torch.log1p(M))

    amp_max   = float(cfg.get("amp_max", 1.3))
    phase_max = float(cfg.get("phase_max", math.pi))

    if head_mode == "rect":
        m = torch.tanh(out).float()
        reL, imL, reR, imR = m[:,0], m[:,1], m[:,2], m[:,3]
        with torch.amp.autocast("cuda", enabled=False):
            yL = istft_from_masked(SL, reL, imL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
            yR = istft_from_masked(SR, reR, imR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
            y_hat = torch.stack([yL, yR], dim=1)
    elif head_mode == "polar":
        ampL, dphiL, ampR, dphiR = head_polar(out, amp_max, phase_max)
        with torch.amp.autocast("cuda", enabled=False):
            yL = istft_from_polar(SL, ampL, dphiL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
            yR = istft_from_polar(SR, ampR, dphiR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
            y_hat = torch.stack([yL, yR], dim=1)
    else:
        mL, mR = head_mag(out, amp_max)
        with torch.amp.autocast("cuda", enabled=False):
            yL = torch.istft((M[:,0]*mL).to(torch.complex64) * torch.exp(1j*A[:,0]),
                             cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
            yR = torch.istft((M[:,1]*mR).to(torch.complex64) * torch.exp(1j*A[:,1]),
                             cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
            y_hat = torch.stack([yL, yR], dim=1)

    loss_dry = si_sdr_loss(y_hat, clean) + F.l1_loss(y_hat, clean)
    scaler.scale(loss_dry).backward(); opt.zero_grad(set_to_none=True)
    log(f"Dry-run OK. loss={loss_dry.item():.4f}")

    # === Training ===
    best_metric = None; no_improve = 0
    grad_clip = float(cfg.get("grad_clip_norm", 1.0))

    for epoch in range(start_epoch + 1, cfg['epochs'] + 1):
        freeze_ep = int(cfg.get("phase_freeze_epochs", 0))
        model.train()
        running = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch}/{cfg['epochs']}")
        opt.zero_grad(set_to_none=True)

        # schedules this epoch
        sch = get_sched(epoch, cfg)
        # phase loss ramp (after freeze)
        phase_cfg = cfg.get("phase_loss", {})
        w_phase_target = float(phase_cfg.get("weight", 0.0))
        ramp_ep        = int(phase_cfg.get("ramp_epochs", 0))
        w_phase_now    = ramped(w_phase_target, max(0, epoch - freeze_ep), ramp_ep)

        cur_lr = next(iter(opt.param_groups))["lr"]
        log(f"[train epoch {epoch}] lr={cur_lr:.3g} | w_phase={w_phase_now:.3f} "
            f"(target={w_phase_target:.3f}, freeze≤{freeze_ep}, ramp={ramp_ep}) "
            f"| w_cpx={sch['w_cpx']:.3f} | mr_w={sch['mr_w']:.3f} | w_mrcpx={sch['w_mrcpx']:.3f} | lam_w={sch['lam_w']:.3f}")

        for i, batch in enumerate(pbar):
            noisy, clean, M_N, A_N, rec = batch
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            # inputs
            if use_stft and (M_N is not None) and (A_N is not None):
                M = M_N.to(device); A = A_N.to(device)
                x = torch.log1p(M)
            else:
                with torch.amp.autocast("cuda", enabled=False):
                    SL = torch.stft(noisy[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                    SR = torch.stft(noisy[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                M = torch.stack([SL.abs(), SR.abs()], dim=1)
                A = torch.stack([torch.angle(SL), torch.angle(SR)], dim=1)
                x = torch.log1p(M)

            with torch.amp.autocast("cuda", enabled=bool(cfg["amp"])):
                out = model(x)

            # complex STFTs (ensure SL/SR exist for both modes)
            if use_stft and (M_N is not None) and (A_N is not None):
                with torch.amp.autocast("cuda", enabled=False):
                    SL = (M[:,0]*torch.exp(1j*A[:,0])).to(torch.complex64)
                    SR = (M[:,1]*torch.exp(1j*A[:,1])).to(torch.complex64)

            # reconstruct per head (+ derive amp/phase predictions)
            if head_mode == "rect":
                m = torch.tanh(out).float()
                reL, imL, reR, imR = m[:,0], m[:,1], m[:,2], m[:,3]
                # clamp residual magnitude towards cap
                magL = torch.sqrt(reL**2 + imL**2) + 1e-6
                magR = torch.sqrt(reR**2 + imR**2) + 1e-6
                scaleL = (sch["m_cap"]/magL).clamp_max(1.0)
                scaleR = (sch["m_cap"]/magR).clamp_max(1.0)
                reL, imL = reL*scaleL, imL*scaleL
                reR, imR = reR*scaleR, imR*scaleR
                with torch.amp.autocast("cuda", enabled=False):
                    yL = istft_from_masked(SL, reL, imL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                    yR = istft_from_masked(SR, reR, imR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                    y_hat = torch.stack([yL, yR], dim=1)
                dphi_hat_L = torch.atan2(imL, reL); dphi_hat_R = torch.atan2(imR, reR)
                amp_hat_L = torch.sqrt(reL**2 + imL**2); amp_hat_R = torch.sqrt(reR**2 + imR**2)

            elif head_mode == "polar":
                aL, dL, aR, dR = head_polar(out, float(cfg.get("amp_max", 1.3)), float(cfg.get("phase_max", math.pi)))
                # clamp towards cap
                magL = aL + 1e-6; magR = aR + 1e-6
                scaleL = (sch["m_cap"]/magL).clamp_max(1.0)
                scaleR = (sch["m_cap"]/magR).clamp_max(1.0)
                aL = aL*scaleL; aR = aR*scaleR
                # phase warm-up / cap
                if epoch <= freeze_ep:
                    dL = torch.zeros_like(dL); dR = torch.zeros_like(dR)
                else:
                    dL = dL.clamp(min=-sch["phi_cap"], max=sch["phi_cap"])
                    dR = dR.clamp(min=-sch["phi_cap"], max=sch["phi_cap"])
                with torch.amp.autocast("cuda", enabled=False):
                    yL = istft_from_polar(SL, aL, dL, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                    yR = istft_from_polar(SR, aR, dR, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                    y_hat = torch.stack([yL, yR], dim=1)
                dphi_hat_L, dphi_hat_R = dL, dR
                amp_hat_L,  amp_hat_R  = aL, aR

            else:  # mag
                mL, mR = head_mag(out, float(cfg.get("amp_max", 1.3)))
                with torch.amp.autocast("cuda", enabled=False):
                    yL = torch.istft((M[:,0]*mL).to(torch.complex64) * torch.exp(1j*A[:,0]),
                                     cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
                    yR = torch.istft((M[:,1]*mR).to(torch.complex64) * torch.exp(1j*A[:,1]),
                                     cfg['n_fft'], cfg['hop'], window=win, length=noisy.shape[-1])
                    y_hat = torch.stack([yL, yR], dim=1)
                dphi_hat_L = dphi_hat_R = None
                amp_hat_L,  amp_hat_R  = mL, mR

            # ---- first batch debug prints ----
            if i == 0:
                with torch.no_grad():
                    rms_est = torch.sqrt(torch.mean(y_hat**2) + 1e-12)
                    rms_in  = torch.sqrt(torch.mean(noisy**2) + 1e-12)
                    log(f"[train dbg] RMS(est)/RMS(noisy) = {float(rms_est/rms_in):.3f}")
                try:
                    Mmag_L = amp_hat_L if head_mode == "polar" else (torch.sqrt(reL**2 + imL**2) if head_mode=="rect" else mL)
                    Mmag_R = amp_hat_R if head_mode == "polar" else (torch.sqrt(reR**2 + imR**2) if head_mode=="rect" else mR)
                    mflat = torch.stack([Mmag_L, Mmag_R], dim=1).detach().flatten()
                    mmean = float(mflat.mean().item())
                    mp50  = float(torch.quantile(mflat, 0.5).item())
                    mp90  = float(torch.quantile(mflat, 0.9).item())
                    log(f"[train dbg] |M| mean={mmean:.3f}  p50={mp50:.3f}  p90={mp90:.3f}")
                except Exception:
                    pass
                try:
                    with torch.amp.autocast("cuda", enabled=False):
                        # mag-only
                        yL_mag = istft_from_polar(SL, amp_hat_L, torch.zeros_like(amp_hat_L), win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                        yR_mag = istft_from_polar(SR, amp_hat_R, torch.zeros_like(amp_hat_R), win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                        y_mag = torch.stack([yL_mag, yR_mag], dim=1)
                        # phase-only
                        if head_mode in ("polar","rect"):
                            dL_ph = dphi_hat_L if head_mode=="polar" else torch.atan2(imL, reL)
                            dR_ph = dphi_hat_R if head_mode=="polar" else torch.atan2(imR, reR)
                            yL_ph = istft_from_polar(SL, torch.ones_like(amp_hat_L), dL_ph, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                            yR_ph = istft_from_polar(SR, torch.ones_like(amp_hat_R), dR_ph, win, cfg['n_fft'], cfg['hop'], noisy.shape[-1])
                            y_ph = torch.stack([yL_ph, yR_ph], dim=1)
                        else:
                            y_ph = noisy.detach()
                    d_mag = float((si_sdr_batch(y_mag, clean) - si_sdr_batch(noisy, clean)).mean().item())
                    d_phi = float((si_sdr_batch(y_ph,  clean) - si_sdr_batch(noisy, clean)).mean().item())
                    log(f"[train dbg] mag-only ΔSI-SDR = {d_mag:+.2f} dB | phase-only ΔSI-SDR = {d_phi:+.2f} dB")
                except Exception:
                    pass

            # losses
            with torch.amp.autocast("cuda", enabled=False):
                S_est_L = torch.stft(y_hat[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                S_est_R = torch.stft(y_hat[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                S_clean_L = torch.stft(clean[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                S_clean_R = torch.stft(clean[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)

                l_time = si_sdr_loss(y_hat, clean)
                l_mag  = F.l1_loss(S_est_L.abs(), S_clean_L.abs()) + F.l1_loss(S_est_R.abs(), S_clean_R.abs())
                l_cpx  = (F.l1_loss(S_est_L.real, S_clean_L.real) + F.l1_loss(S_est_L.imag, S_clean_L.imag) +
                          F.l1_loss(S_est_R.real, S_clean_R.real) + F.l1_loss(S_est_R.imag, S_clean_R.imag)) \
                          if head_mode in ("rect","polar") else torch.tensor(0.0, device=device)
                l_mr   = mrstft_mag_loss(y_hat, clean, cfg['mrstft']['ffts'], cfg['mrstft']['hops'], device)
                l_wave = F.l1_loss(y_hat, clean)
                l_mrcpx = mrstft_cpx_loss(y_hat, clean, cfg['mrstft']['ffts'], cfg['mrstft']['hops'], device) if (sch["w_mrcpx"]>0) else 0.0

                # ratio reg
                if sch["w_ratio"] > 0 and head_mode in ("polar","mag"):
                    with torch.amp.autocast("cuda", enabled=False):
                        S_noisy_L2 = torch.stft(noisy[:,0,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                        S_noisy_R2 = torch.stft(noisy[:,1,:], cfg['n_fft'], cfg['hop'], window=win, return_complex=True).to(torch.complex64)
                    R_L = (S_clean_L.abs()/(S_noisy_L2.abs()+1e-4)).clamp_(0.0, float(cfg.get("amp_max", 1.3)))
                    R_R = (S_clean_R.abs()/(S_noisy_R2.abs()+1e-4)).clamp_(0.0, float(cfg.get("amp_max", 1.3)))
                    ratio_reg = F.l1_loss(amp_hat_L, R_L) + F.l1_loss(amp_hat_R, R_R)
                else:
                    ratio_reg = torch.tensor(0.0, device=device)

                # gated phase loss
                if head_mode in ("rect","polar") and w_phase_now > 0:
                    mag_ref_L = torch.abs(S_clean_L); mag_ref_R = torch.abs(S_clean_R)
                    span = sch["gate_span_pct"] / 100.0
                    keep_L = (mag_ref_L > float(cfg.get("phase_loss", {}).get("mag_floor", 1e-3))) & (amp_hat_L > (1.0 - span)) & (amp_hat_L < (1.0 + span))
                    keep_R = (mag_ref_R > float(cfg.get("phase_loss", {}).get("mag_floor", 1e-3))) & (amp_hat_R > (1.0 - span)) & (amp_hat_R < (1.0 + span))
                    L_phase = phase_residual_loss(
                        dphi_hat_L, dphi_hat_R, SL, SR, S_clean_L, S_clean_R,
                        alpha=float(cfg.get("phase_loss", {}).get("alpha", 0.5)),
                        mag_floor=float(cfg.get("phase_loss", {}).get("mag_floor", 1e-3)),
                        weight=w_phase_now, keep_L=keep_L, keep_R=keep_R
                    )
                    if i == 0:
                        cov = float((keep_L.float().mean() + keep_R.float().mean()).item() / 2.0)
                        log(f"[train dbg] phase-gate coverage ≈ {cov*100:.1f}% of TF bins  (span=±{sch['gate_span_pct']:.1f}%)")
                else:
                    L_phase = torch.tensor(0.0, device=device)

                # optional RMS guard
                if cfg.get("rms_guard", {}).get("enabled", 0):
                    rg = cfg["rms_guard"]
                    target = float(rg.get("target", 1.0))
                    tol = float(rg.get("tol", 0.08))
                    w_rms = float(rg.get("weight", 0.05))
                    with torch.amp.autocast("cuda", enabled=False):
                        rms_est = torch.sqrt(torch.mean(y_hat ** 2) + 1e-12)
                        rms_in = torch.sqrt(torch.mean(noisy ** 2) + 1e-12)
                        r = rms_est / (rms_in + 1e-12)
                        lo = math.log(max(1e-6, target * (1.0 - tol)))
                        hi = math.log(target * (1.0 + tol))
                        drift = torch.clamp(torch.abs(torch.log(r)) - min(abs(lo), abs(hi)), min=0.0)
                        loss_rms = w_rms * drift
                else:
                    loss_rms = 0.0

                # mask floor (optional)
                lfloor = float(cfg.get("mask_floor", 0.0))
                w_floor = float(cfg.get("mask_floor_w", 0.0))
                if head_mode in ("polar", "rect") and w_floor > 0 and lfloor > 0:
                    Mmag_L = amp_hat_L if head_mode == "polar" else torch.sqrt(reL ** 2 + imL ** 2)
                    Mmag_R = amp_hat_R if head_mode == "polar" else torch.sqrt(reR ** 2 + imR ** 2)
                    loss_floor = w_floor * (F.relu(lfloor - Mmag_L).mean() + F.relu(lfloor - Mmag_R).mean())
                else:
                    loss_floor = 0.0

                loss = (sch["lam_t"] * l_time
                        + sch["lam_m"] * l_mag
                        + sch["mr_w"]  * l_mr
                        + sch["lam_w"] * l_wave
                        + sch["w_cpx"] * l_cpx
                        + sch["w_ratio"] * ratio_reg
                        + sch["w_mrcpx"] * l_mrcpx
                        + loss_rms
                        + loss_floor
                        + L_phase)

            # backward
            scaler.scale(loss / cfg['grad_accum']).backward()
            if (i+1) % cfg['grad_accum'] == 0:
                scaler.unscale_(opt)
                if grad_clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                if ema is not None:
                    with torch.no_grad():
                        d = float(cfg['ema']['decay'])
                        for pe, p in zip(ema.parameters(), model.parameters()):
                            pe.data.mul_(d).add_(p.data, alpha=1-d)

            running += loss.item()
            pbar.set_postfix(loss=f"{running/(i+1):.4f}")

        # train summary
        try:
            train_avg_loss = running / max(1, (i+1))
            train_sisdr_impr = float((si_sdr_batch(y_hat, clean) - si_sdr_batch(noisy, clean)).mean().item())
            log(f"[train epoch {epoch} summary] loss={train_avg_loss:.4f}  ΔSI-SDR(last-batch)={train_sisdr_impr:+.2f} dB")
        except Exception:
            pass

        # debug WAVs
        dbg = Path("work/debug/debug_wavs"); dbg.mkdir(parents=True, exist_ok=True)
        write_wav(dbg/f"epoch{epoch:02d}_noisy.wav", noisy[0], cfg['sr'])
        write_wav(dbg/f"epoch{epoch:02d}_est.wav",   y_hat[0], cfg['sr'])
        write_wav(dbg/f"epoch{epoch:02d}_clean.wav", clean[0], cfg['sr'])
        write_wav(dbg/f"epoch{epoch:02d}_noisy_minus_clean.wav", debug_diff(noisy[0], clean[0]), cfg['sr'])

        # save checkpoint
        save_path = Path(cfg['ckpt_dir'])/f"music_unet_v3_epoch{epoch:02d}.pt"
        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict() if bool(cfg["amp"]) else None,
            "epoch": epoch,
            "global_step": global_step,
            "cfg": cfg,
        }, save_path)
        log(f"[epoch {epoch}] checkpoint saved: {save_path}")

        # validation
        if dl_val is not None and (epoch % int(cfg['val_every']) == 0):
            eval_model = ema if (ema is not None) else model
            cfg_eval = dict(cfg)
            # carry scheduled weights to eval so val loss reflects training weights
            cfg_eval.setdefault("phase_loss", dict(cfg.get("phase_loss", {})))
            cfg_eval["phase_loss"]["weight"] = w_phase_now
            cfg_eval["phase_loss"]["amp_gate_span_pct"] = sch["gate_span_pct"]
            cfg_eval["lambda_wave"] = sch["lam_w"]
            cfg_eval["mrstft"] = dict(cfg["mrstft"])
            cfg_eval["mrstft"]["weight"] = sch["mr_w"]
            cfg_eval["mrstft_cpx_weight"] = sch["w_mrcpx"]
            cfg_eval["phi_cap_eval"] = sch["phi_cap"]

            results = evaluate(eval_model, dl_val, cfg_eval, device, win, use_stft, n_limit=int(cfg['num_val']))
            cur_lr = next(iter(opt.param_groups))["lr"]
            log(f"[val epoch {epoch}] loss={results['loss']:.4f}  si_sdr={results['si_sdr']:.2f} dB  "
                f"si_sdr_impr={results['si_sdr_impr']:.2f} dB  wave_L1={results['wave_l1']:.5f}  "
                f"NRMSE={results['wave_nrmse']:.5f}  n={results['n_seen']} | lr={cur_lr:.6g}")

            scheduler.step(results['si_sdr_impr'])

            metric_name  = cfg.get("save_best_metric", "si_sdr_impr")
            metric_value = results.get(metric_name, None)
            better = None
            if metric_value is not None:
                if metric_name in ["si_sdr", "si_sdr_impr"]:
                    better = (best_metric is None) or (metric_value > best_metric)
                else:
                    better = (best_metric is None) or (metric_value < best_metric)

            if better:
                best_metric = metric_value; no_improve = 0
                best_path = Path(cfg['ckpt_dir'])/f"best_{metric_name}.pt"
                torch.save({
                    "model": eval_model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict() if bool(cfg["amp"]) else None,
                    "epoch": epoch,
                    "global_step": global_step,
                    "cfg": cfg_eval,
                    "val": results
                }, best_path)
                log(f"[val] New best {metric_name}={metric_value:.4f} → saved {best_path}")
            else:
                no_improve += 1
                log(f"[val] No improvement on {metric_name} (best={best_metric:.4f}) "
                    f"patience={no_improve}/{int(cfg['early_stop_patience'])}")
                if int(cfg['early_stop_patience']) > 0 and no_improve >= int(cfg['early_stop_patience']):
                    log("[val] Early stop triggered."); break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Paths
    cfg.setdefault("prepared_root", "data/prepared_voice_dn")
    cfg.setdefault("val_root", "data/prepared_val_voice_dn")
    cfg.setdefault("ckpt_dir", "checkpoints/voice_dn")

    # Audio
    cfg.setdefault("sr", 44100); cfg.setdefault("n_fft", 2048); cfg.setdefault("hop", 512)
    cfg.setdefault("use_precomputed_stft", 1)

    # Model/optim
    cfg.setdefault("head", "polar")  # 'polar' | 'rect' | 'mag'
    cfg.setdefault("amp_max", 1.30); cfg.setdefault("phase_max", math.pi)
    cfg.setdefault("phase_freeze_epochs", 8)
    cfg.setdefault("base", 48); cfg.setdefault("batch", 6); cfg.setdefault("epochs", 60)
    cfg.setdefault("lr", 2e-4); cfg.setdefault("weight_decay", 1e-4)
    cfg.setdefault("num_workers", 6); cfg.setdefault("grad_accum", 1); cfg.setdefault("grad_clip_norm", 1.0)
    cfg.setdefault("amp", 1); cfg.setdefault("compile", 0); cfg.setdefault("channels_last", 0)
    cfg.setdefault("seed", 1337); cfg.setdefault("resume", 1)

    # Loss weights (base)
    cfg.setdefault("lambda_time", 1.0)
    cfg.setdefault("lambda_mag",  0.15)
    cfg.setdefault("lambda_wave", 0.00)
    cfg.setdefault("w_cpx", 0.05)
    cfg.setdefault("w_ratio", 0.00)
    cfg.setdefault("mrstft", {"ffts":[1024,2048,4096], "hops":[256,512,1024], "weight":0.05})

    # Complex MR-STFT (base)
    cfg.setdefault("mrstft_cpx_weight", 0.00)

    # Phase residual loss (ramped after phase_freeze_epochs)
    cfg.setdefault("phase_loss", {
        "weight": 0.20,         # final weight
        "ramp_epochs": 10,      # ramp length after freeze
        "alpha": 0.50,          # energy weighting exponent
        "mag_floor": 0.001,     # ignore tiny bins
        "amp_gate_span_pct": 15.0  # amplitude gate span around 1.0 (±%)
    })

    # Mask caps (for schedule usage)
    cfg.setdefault("mask_cap", 1.12)
    cfg.setdefault("mask_floor", 0.94)
    cfg.setdefault("phi_cap_max", 1.20)
    cfg.setdefault("phi_cap_gain", 0.10)

    # Final 3-epoch polish (scheduler override; smoothly ramped)
    cfg.setdefault("final_polish", {
        "last_k": 3,
        "lambda_wave": 0.03,
        "mrstft_weight": 0.10,
        "mrstft_cpx_weight": 0.02
    })

    # EMA
    cfg.setdefault("ema", {"enabled": 1, "decay": 0.999})

    # Val/saving
    cfg.setdefault("val_every", 1); cfg.setdefault("num_val", 1000)
    cfg.setdefault("save_best_metric", "si_sdr_impr")
    cfg.setdefault("early_stop_patience", 10)
    cfg.setdefault("debug_mag_phase", 1)

    # Diagnostics helpers (optional)
    cfg.setdefault("mask_floor_w", 0.00)
    cfg.setdefault("rms_guard", {"enabled": 0, "target": 1.0, "tol": 0.08, "weight": 0.05})

    log(f"[cfg] phase_loss={cfg.get('phase_loss')}")
    train(cfg)


if __name__ == "__main__":
    main()
