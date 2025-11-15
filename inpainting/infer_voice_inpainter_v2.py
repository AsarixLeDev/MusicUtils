#!/usr/bin/env python3
# infer_voice_inpainter_v2.py

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.amp import autocast
import yaml

# Import the building blocks from your training script.
# Make sure train_voice_inpainter_v2.py AND train_hole_mask_detector.py
# are in the same folder as this script, and run it from that folder.
from train_voice_inpainter_v2 import (
    UNet2D,
    head_polar_param,
    mask_from_polar,
    time_mask_to_spec_mask,
    align_mask_to_spec,
    align_to_spec,
    hard_mix_outside,
)

# NEW: import the tiny mask detector
from train_hole_mask_detector import TinyHoleMaskNet


def log(x):
    print(x, flush=True)


# ---------- config helpers ----------

def load_cfg_with_defaults(cfg_path: str):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Only the bits we need for inference
    cfg.setdefault("sr", 44100)
    cfg.setdefault("n_fft", 2048)
    cfg.setdefault("hop", 512)
    cfg.setdefault("base", 64)
    cfg.setdefault("dropout", 0.05)
    cfg.setdefault("amp", 1)

    cfg.setdefault("head_mode", "polar_ratio")  # or "abs_rect"
    cfg.setdefault("amp_max", 6.0)
    cfg.setdefault("phi_cap", 0.60)
    cfg.setdefault("eval_caps", {})  # e.g. {"amp_max": 6.0, "phi_cap": 0.6}

    cfg.setdefault("polar_param", "resid")
    cfg.setdefault("beta_resid", 1.2)
    cfg.setdefault("a_min", 0.90)

    cfg.setdefault("abs", {"ref": "median_in", "reim_cap": 2.0, "amp_scale": 3.0})

    return cfg


# ---------- model loading (inpainting) ----------

def load_inpaint_model_from_ckpt(cfg, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)

    model = UNet2D(
        in_ch=3,
        base=int(cfg["base"]),
        out_ch=4,
        p_drop=float(cfg.get("dropout", 0.0)),
    ).to(device)
    model = model.to(memory_format=torch.channels_last)

    # Prefer EMA weights if they exist
    state_dict = ckpt.get("ema_model", ckpt.get("model"))
    if state_dict is None:
        raise RuntimeError("Checkpoint missing 'model' / 'ema_model' state_dict.")
    model.load_state_dict(state_dict)
    model.eval()
    log(f"[inpaint] Loaded checkpoint from {ckpt_path}")
    return model


# ---------- I/O helpers ----------

def load_audio(corrupt_path: str, sr_expected: int):
    """
    Load stereo (or mono) audio and adapt to [2,T] float32 at sr_expected.
    """
    wav, sr = sf.read(corrupt_path, dtype="float32", always_2d=True)  # [T, C]
    if sr != sr_expected:
        raise ValueError(f"Sample rate mismatch: file={sr}, cfg.sr={sr_expected}")

    wav = wav.T  # [C, T]
    if wav.shape[0] == 1:
        # Make mono → fake stereo
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        # Keep only first two channels
        wav = wav[:2, :]

    return wav, sr


# ---------- mask post-processing ----------

def clean_mask(mask_1d: np.ndarray, min_len_samples: int) -> np.ndarray:
    """
    mask_1d: [T] in {0,1}
    Remove positive segments shorter than min_len_samples.
    """
    mask = (mask_1d > 0.5).astype(np.uint8)
    T = mask.shape[0]
    out = np.zeros_like(mask, dtype=np.uint8)

    i = 0
    while i < T:
        if mask[i]:
            j = i + 1
            while j < T and mask[j]:
                j += 1
            seg_len = j - i
            if seg_len >= min_len_samples:
                out[i:j] = 1
            i = j
        else:
            i += 1

    return out.astype(np.float32)


# ---------- mask inference ----------

def infer_time_mask(
    mask_ckpt: str,
    wav_np: np.ndarray,
    sr: int,
    device: str,
    thresh: float = 0.6,
    min_len_ms: float = 15.0,
    base: int = 32,
    num_blocks: int = 6,
):
    """
    wav_np: [2, T] float32
    Returns:
      m_t:     [T] float32 in {0,1} (cleaned binary mask)
      probs_t: [T] float32, sigmoid logits (useful for debugging)
    """
    log(f"[mask] Loading mask detector from {mask_ckpt}")
    ckpt = torch.load(mask_ckpt, map_location=device)

    mask_model = TinyHoleMaskNet(base=base, num_blocks=num_blocks).to(device)
    mask_model.load_state_dict(ckpt["model"])
    mask_model.eval()

    with torch.no_grad():
        audio = torch.from_numpy(wav_np).unsqueeze(0).to(device)  # [1,2,T]
        logits = mask_model(audio)  # [1,1,T]
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()  # [T]

    # Threshold
    raw_mask = (probs > thresh).astype(np.float32)

    # Remove tiny segments
    min_len_samples = int(min_len_ms * 1e-3 * sr)
    m_t = clean_mask(raw_mask, min_len_samples=min_len_samples)

    cov = float(m_t.mean()) * 100.0
    log(
        f"[mask] thresh={thresh:.2f}  min_len={min_len_ms:.1f} ms  "
        f"coverage={cov:.2f}%"
    )

    return m_t, probs


# ---------- core inpainting inference ----------

def run_inference(model, cfg, corrupt_np: np.ndarray, m_t_np: np.ndarray, device: str):
    """
    corrupt_np: [2, T]
    m_t_np:     [T] (1=inside hole)
    returns inpainted waveform [2, T]
    """
    model.eval()
    with torch.no_grad():
        corrupt = torch.from_numpy(corrupt_np).unsqueeze(0).to(device)  # [1,2,T]
        m_t = torch.from_numpy(m_t_np).unsqueeze(0).to(device)          # [1,T]

        B, C, T = corrupt.shape
        base_win = torch.hann_window(int(cfg["n_fft"]), device=device)

        # ---- STFT of corrupt ----
        use_amp = bool(cfg.get("amp", 0)) and (device == "cuda")
        with autocast("cuda", enabled=use_amp):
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

        M = torch.stack([SL.abs(), SR.abs()], dim=1)  # [B,2,F,Tspec]

        # ---- Time→TF mask (same as in training/evaluate) ----
        Tspec = SL.size(-1)
        m_spec = time_mask_to_spec_mask(
            m_t, int(cfg["n_fft"]), int(cfg["hop"]), Tspec, center=True
        )  # [B, Tspec]
        m2d = m_spec[:, None, :].expand(-1, M.size(2), -1)  # [B,F,Tspec]
        m_tf_1 = m2d[:, :1, :]  # [B,1,Tspec]

        # ---- Net input: log1p mag + aligned mask ----
        x = torch.log1p(M).contiguous(memory_format=torch.channels_last)  # [B,2,F,T]
        mask_1f = align_mask_to_spec(x, m2d)  # [B,1,Fm,Tm]
        x_in = torch.cat([x, mask_1f], dim=1)  # [B,3,Fm,Tm]

        head_mode = str(cfg.get("head_mode", "polar_ratio")).lower()
        eval_caps = cfg.get("eval_caps") or {}
        amp_max = float(eval_caps.get("amp_max", cfg.get("amp_max", 6.0)))
        phi_cap = float(eval_caps.get("phi_cap", cfg.get("phi_cap", 0.6)))
        param_mode = cfg.get("polar_param", "resid")
        a_min_now = float(cfg.get("a_min", 0.0))
        beta_res = float(cfg.get("beta_resid", 1.2))

        # ---- Forward pass ----
        with autocast("cuda", enabled=use_amp):
            out = model(x_in)  # [B,4,Fm,Tm]

        # ---- Head reconstruction ----
        if head_mode == "abs_rect":
            # Same logic as in evaluate() / train()
            reL, imL, reR, imR = out[:, 0], out[:, 1], out[:, 2], out[:, 3]

            with torch.no_grad():
                M_in = (SL.abs() + SR.abs()) * 0.5  # [B,F,Tspec]
                vals = M_in[(m_tf_1 > 0.5).expand_as(M_in)]
                if vals.numel():
                    if str(cfg.get("abs", {}).get("ref", "median_in")).lower().startswith("median"):
                        ref_mag = torch.median(vals)
                    else:
                        ref_mag = torch.mean(vals)
                else:
                    ref_mag = torch.tensor(1.0, device=M_in.device)
                ref_scale = ref_mag * float(cfg.get("abs", {}).get("amp_scale", 3.0)) + 1e-6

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

        else:
            # Polar ratio / resid head
            aL, dL, aR, dR = head_polar_param(
                out,
                amp_max,
                phi_cap,
                a_min=a_min_now,
                mode=str(param_mode),
                beta=beta_res,
            )

            ML = mask_from_polar(aL, dL)  # [B,Fm,Tm]
            MR = mask_from_polar(aR, dR)

            ML_ref = align_to_spec(SL, ML)
            MR_ref = align_to_spec(SR, MR)

            S_est_L = ML_ref * SL
            S_est_R = MR_ref * SR

            Smix_L, Smix_R = hard_mix_outside(SL, SR, S_est_L, S_est_R, m_tf_1)

        # ---- ISTFT ----
        with autocast("cuda", enabled=False):
            yL = torch.istft(
                Smix_L,
                int(cfg["n_fft"]),
                int(cfg["hop"]),
                window=base_win,
                length=T,
            )
            yR = torch.istft(
                Smix_R,
                int(cfg["n_fft"]),
                int(cfg["hop"]),
                window=base_win,
                length=T,
            )

        y_hat = torch.stack([yL, yR], dim=1)  # [1,2,T]
        return y_hat.squeeze(0).cpu().numpy()  # [2,T]


# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True,
                    help="YAML config used for inpainting training")
    ap.add_argument("--ckpt", type=str, required=True,
                    help="Inpainting checkpoint .pt file")
    ap.add_argument("--corrupt", type=str, required=True,
                    help="Input corrupt stereo wav")

    # NEW: mask detector options
    ap.add_argument("--mask_ckpt", type=str, required=True,
                    help="Checkpoint .pt for the hole mask detector (best.pt)")
    ap.add_argument("--mask_thresh", type=float, default=0.6,
                    help="Threshold on mask probabilities (default 0.6)")
    ap.add_argument("--mask_min_len_ms", type=float, default=15.0,
                    help="Minimum mask segment length in ms (default 15 ms)")
    ap.add_argument("--mask_base", type=int, default=32,
                    help="Base channels for TinyHoleMaskNet (must match training)")
    ap.add_argument("--mask_num_blocks", type=int, default=6,
                    help="Num blocks for TinyHoleMaskNet (must match training)")
    ap.add_argument("--save_mask_npz", type=str, default="",
                    help="Optional path to save inferred mask as NPZ with key 'x'")

    ap.add_argument("--out", type=str, required=True,
                    help="Output inpainted wav path")
    args = ap.parse_args()

    cfg = load_cfg_with_defaults(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")

    inpaint_model = load_inpaint_model_from_ckpt(cfg, args.ckpt, device)

    wav_c, sr = load_audio(args.corrupt, cfg["sr"])
    log(f"Loaded corrupt audio: {args.corrupt} | T={wav_c.shape[1]} samples")

    # --- infer the time mask blindly ---
    m_t, mask_probs = infer_time_mask(
        mask_ckpt=args.mask_ckpt,
        wav_np=wav_c,
        sr=sr,
        device=device,
        thresh=args.mask_thresh,
        min_len_ms=args.mask_min_len_ms,
        base=args.mask_base,
        num_blocks=args.mask_num_blocks,
    )

    if args.save_mask_npz:
        Path(args.save_mask_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_mask_npz, x=m_t.astype("float32"))
        log(f"[mask] Saved inferred mask to {args.save_mask_npz}")

    # --- run inpainting conditioned on inferred mask ---
    y_hat = run_inference(inpaint_model, cfg, wav_c, m_t, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y_hat.T, sr)
    log(f"Saved inpainted audio to {out_path}")


if __name__ == "__main__":
    main()
