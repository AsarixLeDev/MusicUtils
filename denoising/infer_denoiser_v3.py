#!/usr/bin/env python3
import argparse, math
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import soundfile as sf
import torchaudio

# ------- Model (same as training) -------
class ConvBlock(nn.Module):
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
        B,C,Fq,Tq = x.shape
        pF = (8 - Fq % 8) % 8; pT = (8 - Tq % 8) % 8
        if pF or pT: x = F.pad(x, (0, pT, 0, pF))
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2))
        b = self.bott(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        y = self.proj(d1)
        if pF or pT: y = y[..., :Fq, :Tq]
        return y

def head_polar(out, amp_max, phase_max):
    aL = torch.sigmoid(out[:,0]).float() * amp_max
    dL = torch.tanh(   out[:,1]).float() * phase_max
    aR = torch.sigmoid(out[:,2]).float() * amp_max
    dR = torch.tanh(   out[:,3]).float() * phase_max
    return aL, dL, aR, dR

# ------- STFT helpers -------
def stft(wav, n_fft, hop, win):  # wav: [B,C,T]
    S = []
    for c in range(wav.shape[1]):
        S.append(torch.stft(wav[:,c,:], n_fft, hop, window=win, return_complex=True))
    return torch.stack(S, 1)  # [B,2,F,T]

def istft_from_polar(S_noisy, amp, dphi, win, n_fft, hop, length):
    # S_noisy: [B,2,F,T] complex; amp,dphi: [B,F,T]
    YL = torch.complex(amp[:,0]*torch.cos(dphi[:,0]), amp[:,0]*torch.sin(dphi[:,0])) * S_noisy[:,0]
    YR = torch.complex(amp[:,1]*torch.cos(dphi[:,1]), amp[:,1]*torch.sin(dphi[:,1])) * S_noisy[:,1]
    yL = torch.istft(YL, n_fft, hop, window=win, length=length)
    yR = torch.istft(YR, n_fft, hop, window=win, length=length)
    return torch.stack([yL, yR], 1)  # [B,2,T]

def load_audio(path, sr, stereo=True):
    # Read with soundfile to avoid torchcodec/ffmpeg dependency
    x_np, srx = sf.read(str(path), dtype="float32", always_2d=True)  # [T, C]
    if x_np.ndim == 1:
        x_np = x_np[:, None]
    # to torch, [C, T]
    x = torch.from_numpy(x_np).transpose(0, 1).contiguous()  # [C, T], float32

    # stereo handling
    if stereo and x.shape[0] == 1:
        x = x.repeat(2, 1)
    elif not stereo and x.shape[0] > 1:
        x = x.mean(0, keepdim=True)

    # resample if needed (uses torchaudio.functional only; no torchcodec)
    srx = int(srx)
    if srx != sr:
        x = torchaudio.functional.resample(x, srx, sr)

    return x  # [C, T]

def save_audio(path, x, sr):
    x = x.detach().cpu().numpy().T
    sf.write(str(path), x, sr)

# ------- OLA windows -------
def make_ola_weights(T, fade):
    # fade in/out lengths = int(T*fade)
    L = int(round(T*fade))
    w = torch.ones(T, dtype=torch.float32)
    if L > 0:
        ramp = torch.linspace(0, 1, L)
        w[:L] = ramp; w[-L:] = torch.flip(ramp, dims=[0])
    return w  # [T]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--n_fft", type=int, default=2048)
    ap.add_argument("--hop", type=int, default=512)
    ap.add_argument("--chunk-secs", type=float, default=8.0)
    ap.add_argument("--overlap", type=float, default=0.5)   # 0..0.9
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt.get("cfg", {})
    head = str(cfg.get("head","polar"))
    base = int(cfg.get("base", 48))
    amp_max = float(cfg.get("amp_max", 1.3))
    phase_max = float(cfg.get("phase_max", math.pi))
    n_fft = int(cfg.get("n_fft", args.n_fft))
    hop   = int(cfg.get("hop", args.hop))
    sr    = int(cfg.get("sr",  args.sr))

    out_ch = 4 if head in ("polar","rect") else 2
    model = UNet2D(in_ch=2, base=base, out_ch=out_ch).to(dev)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    wav = load_audio(Path(args.inp), sr, stereo=True)  # [2,T]
    Ttot = wav.shape[1]
    chunk = int(round(args.chunk_secs*sr))
    chunk = max(chunk, n_fft*2)
    ov = float(args.overlap)
    step = int(round(chunk*(1.0-ov))) if ov < 0.99 else chunk
    win = torch.hann_window(n_fft, device=dev)

    # prepare accumulators
    out = torch.zeros_like(wav)
    weight = torch.zeros(Ttot, dtype=torch.float32)
    wfade = make_ola_weights(chunk, fade=0.1)  # mild fade to avoid seams

    # streaming
    with torch.no_grad():
        for s in range(0, Ttot, step):
            e = min(Ttot, s+chunk)
            x = wav[:, s:e]
            if x.shape[1] < chunk:
                pad = x[:, -1:].repeat(1, chunk - x.shape[1])
                x = torch.cat([x, pad], 1)
            B = 1
            xin = x.unsqueeze(0).to(dev)  # [1,2,Tc]
            # STFT
            with torch.amp.autocast("cuda", enabled=True if dev.type=="cuda" else False):
                SL = torch.stft(xin[:,0,:], n_fft, hop, window=win, return_complex=True)
                SR = torch.stft(xin[:,1,:], n_fft, hop, window=win, return_complex=True)
                M = torch.stack([SL.abs(), SR.abs()], 1)  # [1,2,F,T]
                X = torch.log1p(M)
                out_head = model(X)                       # [1,4,F,T]
                aL,dL,aR,dR = head_polar(out_head, amp_max, phase_max)
                a = torch.stack([aL, aR], 1)             # [1,2,F,T]
                d = torch.stack([dL, dR], 1)
                y = istft_from_polar(torch.stack([SL,SR],1), a, d, win, n_fft, hop, length=x.shape[1])  # [1,2,T]
            y = y.squeeze(0).cpu()  # [2,T]

            # OLA accumulate
            seg_w = wfade.clone()
            if e - s < chunk:  # last segment shorter
                seg_w = seg_w[:(e - s)]
                y = y[:, : (e - s)]
            out[:, s:s+seg_w.numel()] += (y * seg_w)
            weight[s:s+seg_w.numel()] += seg_w

    weight = torch.clamp(weight, min=1e-6)
    out = (out / weight.unsqueeze(0))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_audio(Path(args.out), out, sr)
    print(f"[infer] wrote: {args.out}")

if __name__ == "__main__":
    main()
