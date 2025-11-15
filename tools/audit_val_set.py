#!/usr/bin/env python3
import os, json, random, argparse, numpy as np, soundfile as sf
from pathlib import Path

def si_sdr(x, s, eps=1e-8):
    x = x - x.mean(); s = s - s.mean()
    a = (x @ s) / (s @ s + eps)
    e = x - a * s
    return 10*np.log10(( (a*s)@(a*s) + eps ) / ( e@e + eps ))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_root", required=True)
    ap.add_argument("--num", type=int, default=300)
    ap.add_argument("--previews", type=int, default=12)
    ap.add_argument("--out_dir", default="val_debug")
    args = ap.parse_args()

    root = Path(args.val_root)
    man  = root / "manifest.jsonl"
    recs = [json.loads(l) for l in open(man, "r", encoding="utf-8")]
    random.seed(1337)
    sample = random.sample(recs, min(args.num, len(recs)))

    sis = []
    for r in sample:
        pn = root / r["noisy"]; pc = root / r["clean"]
        xn, sr = sf.read(pn, always_2d=True); xc, _ = sf.read(pc, always_2d=True)
        xn = xn.mean(1).astype(np.float32); xc = xc.mean(1).astype(np.float32)
        L = min(len(xn), len(xc)); xn = xn[:L]; xc = xc[:L]
        sis.append(si_sdr(xn, xc))

    sis = np.array(sis, dtype=np.float32)
    print(f"[val audit] N={len(sis)}  mean SI-SDR(noisy→clean)={sis.mean():.2f} dB  "
          f"p10={np.percentile(sis,10):.2f}  p50={np.median(sis):.2f}  p90={np.percentile(sis,90):.2f}")

    # write previews
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(sample[:args.previews]):
        pn = root / r["noisy"]; pc = root / r["clean"]
        xn, sr = sf.read(pn, always_2d=True); xc, _ = sf.read(pc, always_2d=True)
        L = min(len(xn), len(xc)); xn = xn[:L]; xc = xc[:L]
        diff = np.clip((xn - xc), -1, 1)
        stem = f"val_{i:02d}"
        sf.write(out/f"{stem}_noisy.wav", xn, sr)
        sf.write(out/f"{stem}_clean.wav", xc, sr)
        sf.write(out/f"{stem}_diff.wav",  diff, sr)
    print(f"[val audit] wrote {min(args.previews,len(sample))} previews to {out}")

if __name__ == "__main__":
    main()
