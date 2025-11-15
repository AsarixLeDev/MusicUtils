#!/usr/bin/env python3
# inpainting/build_voice_inpaint_v2.py
import os, json, math, argparse, random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import soundfile as sf
import torch
import torchaudio
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from tqdm import tqdm

# Keep small threadpools per process (avoid oversubscription)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

AUDIO_EXT = {".wav", ".flac"}

def log(x): print(x, flush=True)

def list_audio_files(dirs: List[str], glob_pat="") -> List[Path]:
    out = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        if glob_pat:
            out += [p for p in d.rglob(glob_pat) if p.is_file()]
        else:
            out += [p for p in d.rglob("*") if p.suffix.lower() in AUDIO_EXT and p.is_file()]
    return sorted(out)

@dataclass
class AInfo:
    path: Path
    sr: int
    frames: int

def probe_audio(path: Path) -> Optional[AInfo]:
    """Fast header probe; WAV/FLAC via soundfile, fallback torchaudio if needed."""
    try:
        info = sf.info(str(path))
        return AInfo(path=path, sr=int(info.samplerate), frames=int(info.frames))
    except Exception:
        try:
            info = torchaudio.info(str(path))
            return AInfo(path=path, sr=int(info.sample_rate), frames=int(info.num_frames))
        except Exception:
            return None

def rms_db(x: torch.Tensor, eps=1e-12) -> float:
    return float(20.0 * torch.log10(torch.sqrt(torch.mean(x**2)) + eps))

def ensure_len_trim(x: torch.Tensor, T: int) -> torch.Tensor:
    """Trim or pad-last-sample to exactly T."""
    n = x.shape[1]
    if n == T: return x
    if n > T:  return x[:, :T]
    pad = x[:, -1:].repeat(1, T - n)
    return torch.cat([x, pad], dim=1)

def read_chunk_src(path: Path, srx: int, start_src: int, frames_src: int) -> torch.Tensor:
    """Return float32 [C,T]."""
    try:
        with sf.SoundFile(str(path), "r") as f:
            f.seek(int(start_src))
            x = f.read(int(frames_src), dtype="float32", always_2d=True).T
        x = torch.from_numpy(x)
    except Exception:
        x, _ = torchaudio.load(str(path), frame_offset=int(start_src), num_frames=int(frames_src))
        x = x.to(torch.float32)
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    return x

def read_chunk_resampled(info: AInfo, sr_target: int, start_src: int, frames_src: int) -> torch.Tensor:
    """Read from source SR with optional wrap, then resample once. Returns [2,T] float32 at sr_target."""
    srx, total = info.sr, info.frames
    # Handle wrap if needed
    if start_src + frames_src <= total:
        x = read_chunk_src(info.path, srx, start_src, frames_src)
    else:
        n1 = max(0, total - start_src)
        n2 = max(0, frames_src - n1)
        x1 = read_chunk_src(info.path, srx, start_src, n1) if n1 > 0 else torch.zeros((2,0), dtype=torch.float32)
        x2 = read_chunk_src(info.path, srx, 0, n2) if n2 > 0 else torch.zeros((2,0), dtype=torch.float32)
        x = torch.cat([x1, x2], dim=1)
    if srx != sr_target:
        x = torchaudio.functional.resample(x, srx, sr_target)
    return x

def pick_offset(frames_total: int, need_src: int, rng: random.Random) -> Optional[int]:
    max_off = frames_total - need_src
    if max_off < 0: return None
    if max_off == 0: return 0
    return rng.randint(0, max_off)

@lru_cache(maxsize=16)
def hann(n: int) -> torch.Tensor:
    return torch.hann_window(n)

def stft_mag_ang(wav: torch.Tensor, n_fft: int, hop: int) -> Tuple[np.ndarray, np.ndarray]:
    """wav: [2,T] -> (mag, ang) as numpy [2,F,Ts]."""
    S = torch.stft(wav, n_fft, hop, window=hann(n_fft), return_complex=True)
    mag = S.abs().cpu().numpy()
    ang = torch.angle(S).cpu().numpy()
    return mag, ang

def make_faded_hole(T: int,
                    sr: int,
                    rng: random.Random,
                    min_sec: float, max_sec: float,
                    min_fade: float, max_fade: float) -> np.ndarray:
    """Soft hole mask in [0,1], with linear fade-in/out, length/random position."""
    hole_len = int(rng.uniform(min_sec, max_sec) * sr)
    if hole_len < 8: hole_len = 8
    start = rng.randint(0, max(0, T - hole_len - 1))
    end = start + hole_len
    # fade lengths
    fin = int(hole_len * rng.uniform(min_fade, max_fade))
    fout = int(hole_len * rng.uniform(min_fade, max_fade))
    fin = max(1, fin); fout = max(1, fout)
    # envelope
    m = np.zeros(T, dtype=np.float32)
    # rise
    if fin > 0:
        m[start:start+fin] = np.linspace(0, 1, fin, dtype=np.float32)
    # flat
    flat_s = start + fin
    flat_e = max(flat_s, end - fout)
    m[flat_s:flat_e] = 1.0
    # fall
    if fout > 0:
        seg = np.linspace(1, 0, end - flat_e, dtype=np.float32)
        m[flat_e:end] = seg
    return m

def lowpass_iir(x: torch.Tensor, sr: int, cutoff_hz: float) -> torch.Tensor:
    """Lightweight moving-average style lowpass (no heavy scipy)."""
    # kernel ~ Hann 21 taps scaled to cutoff roughly
    taps = max(5, int(0.01 * sr / max(50.0, cutoff_hz) * 21))
    taps = min(129, taps | 1)  # odd
    w = torch.hann_window(taps, dtype=x.dtype, device=x.device)
    w = (w / w.sum()).view(1,1,-1)
    # depthwise 1D conv per channel
    xp = x.unsqueeze(0)  # [1,C,T]
    yL = torch.nn.functional.conv1d(xp[:,0:1,:], w, padding=taps//2)
    yR = torch.nn.functional.conv1d(xp[:,1:2,:], w, padding=taps//2)
    return torch.cat([yL, yR], dim=1).squeeze(0)

def build_one(job_id: int,
              exid: str,
              out_root: str,
              sr: int,
              T: int,
              clean_info: Tuple[str, int, int],
              cfg: dict,
              seed: int):
    """Worker: returns a dict to record, or None to retry."""
    torch.set_num_threads(1)
    rng = random.Random(seed)

    path, srx, frames = clean_info
    need_src = int(math.ceil(T * (srx / float(sr)))) + 8
    off = pick_offset(frames, need_src, rng)
    if off is None:
        return None

    # read + resample
    info = AInfo(Path(path), srx, frames)
    clean = read_chunk_resampled(info, sr, off, need_src)
    clean = ensure_len_trim(clean, T)   # [2,T]
    if rms_db(clean) < float(cfg["min_rms_db"]):
        return None

    # Make K holes and aggregate soft mask
    holes_min = int(cfg["gap"]["holes_min"])
    holes_max = int(cfg["gap"]["holes_max"])
    K = rng.randint(holes_min, holes_max)
    m = np.zeros(T, dtype=np.float32)
    for _ in range(K):
        m += make_faded_hole(
            T, sr, rng,
            float(cfg["gap"]["min_sec"]),
            float(cfg["gap"]["max_sec"]),
            float(cfg["gap"]["min_fade"]),
            float(cfg["gap"]["max_fade"])
        )
    m = np.clip(m, 0.0, 1.0)  # soft mask [0,1]
    m_t = torch.from_numpy(m).to(clean.dtype)  # [T]

    # Attenuate inside gap (no hard silence)
    attn_db_lo, attn_db_hi = cfg["gap"]["attenuation_db"]
    attn_db = rng.uniform(float(attn_db_lo), float(attn_db_hi))  # negative magnitude
    attn_lin = float(10.0 ** (attn_db / 20.0))                   # 0..1
    # Optional "shade": low-passed + further attenuated
    corrupt = clean.clone()
    if int(cfg["shade"]["enabled"]) == 1 and rng.random() < float(cfg["shade"]["prob"]):
        cutoff = rng.uniform(float(cfg["shade"]["lowpass_hz"][0]), float(cfg["shade"]["lowpass_hz"][1]))
        shade = lowpass_iir(clean, sr, cutoff)
        shade_db = rng.uniform(float(cfg["shade"]["level_db"][0]), float(cfg["shade"]["level_db"][1]))
        shade_lin = 10.0 ** (shade_db / 20.0)
        # corrupt = outside*(clean) + inside*(attn*clean + shade*shade_gain)
        mt = m_t[None, :]
        corrupt = clean * (1.0 - mt + mt * attn_lin) + shade * (mt * shade_lin)
    else:
        mt = m_t[None, :]
        corrupt = clean * (1.0 - mt + mt * attn_lin)

    # Clip safety
    corrupt = torch.clamp(corrupt, -1, 1)

    # Persist
    out = Path(out_root)
    p_noisy = out / "wavs" / f"{exid}_corrupt.wav"
    p_clean = out / "wavs" / f"{exid}_clean.wav"
    p_mask  = out / "masks" / f"{exid}_time_mask.npz"
    p_noisy.parent.mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    sf.write(str(p_noisy), corrupt.T.numpy(), sr)
    sf.write(str(p_clean), clean.T.numpy(), sr)
    np.savez_compressed(str(p_mask), x=m.astype(np.float32))

    st = None
    if int(cfg["stft_cache"]) == 1:
        n_fft = int(cfg["n_fft"]); hop = int(cfg["hop"])
        magC, angC = stft_mag_ang(clean, n_fft, hop)
        magX, angX = stft_mag_ang(corrupt, n_fft, hop)
        st_dir = out / "stft"; st_dir.mkdir(parents=True, exist_ok=True)
        dtype = "float16" if str(cfg.get("stft_dtype","float16")) == "float16" else "float32"
        def save_npz(path, x): np.savez_compressed(str(path), x=x.astype(dtype))
        pMC = st_dir / f"{exid}_mag_clean.npz"
        pAC = st_dir / f"{exid}_ang_clean.npz"
        pMX = st_dir / f"{exid}_mag_corrupt.npz"
        pAX = st_dir / f"{exid}_ang_corrupt.npz"
        save_npz(pMC, magC); np.savez_compressed(str(pAC), x=angC.astype("float32"))
        save_npz(pMX, magX); np.savez_compressed(str(pAX), x=angX.astype("float32"))
        st = {
            "mag_corrupt": str(pMX.relative_to(out)).replace("\\","/"),
            "ang_corrupt": str(pAX.relative_to(out)).replace("\\","/"),
            "mag_clean": str(pMC.relative_to(out)).replace("\\","/"),
            "ang_clean": str(pAC.relative_to(out)).replace("\\","/"),
        }

    rec = {
        "id": exid,
        "corrupt": str(p_noisy.relative_to(out)).replace("\\","/"),
        "clean":   str(p_clean.relative_to(out)).replace("\\","/"),
        "mask_t":  str(p_mask.relative_to(out)).replace("\\","/"),
    }
    if st: rec["stft"] = st
    return rec

def collect_clean(cfg: dict) -> List[AInfo]:
    # 1) standard dirs
    clean_paths = list_audio_files(cfg["clean_dirs"], cfg.get("clean_glob",""))
    # 2) MoisesDB support
    m = cfg.get("moises", {})
    if int(m.get("enabled", 0)) == 1:
        root = Path(m["root"])
        vocal_folders = [s.lower() for s in m.get("vocal_folders", ["vocals","vocal"])]
        for track in root.iterdir():
            if not track.is_dir(): continue
            for vf in vocal_folders:
                d = track / vf
                if d.exists():
                    clean_paths += list(p for p in d.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    # probe
    infos = []
    for p in sorted(set(clean_paths)):
        ai = probe_audio(p)
        if ai: infos.append(ai)
    return infos

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.loads(json.dumps(__import__("yaml").safe_load(f)))  # round-trip safe

    seed = int(cfg.get("seed", 1337))
    random.seed(seed); torch.manual_seed(seed)

    out_root = Path(cfg["out_root"])
    (out_root/"wavs").mkdir(parents=True, exist_ok=True)
    (out_root/"masks").mkdir(parents=True, exist_ok=True)
    if int(cfg.get("stft_cache", 1)) == 1:
        (out_root/"stft").mkdir(parents=True, exist_ok=True)

    clean_infos = collect_clean(cfg)
    if not clean_infos:
        raise RuntimeError("No clean files found (check clean_dirs / moises).")

    sr = int(cfg["sr"]); secs = float(cfg["secs"]); T = int(round(sr * secs))
    # Filter too short at source SR after resample
    ok = []
    for ai in clean_infos:
        need_src = int(math.ceil(T * (ai.sr / float(sr))))
        if ai.frames >= need_src:
            ok.append(ai)
    clean_infos = ok
    if not clean_infos:
        raise RuntimeError("No clean files long enough for target secs at sr.")

    chunks_per_track = int(cfg["chunks_per_track"])
    target = min(int(cfg["max_examples"]), len(clean_infos) * chunks_per_track)
    log(f"Found {len(clean_infos)} clean files -> target {target} examples")

    # Defaults for robustness
    cfg.setdefault("min_rms_db", -40)
    cfg.setdefault("stft_cache", 1)
    cfg.setdefault("stft_dtype", "float16")
    cfg.setdefault("gap", {
        "holes_min": 1, "holes_max": 3,
        "min_sec": 0.10, "max_sec": 0.80,
        "min_fade": 0.05, "max_fade": 0.25,
        "attenuation_db": [-36.0, -8.0]
    })
    cfg.setdefault("shade", {
        "enabled": 1, "prob": 0.65,
        "lowpass_hz": [250.0, 600.0],
        "level_db":   [-28.0, -16.0]
    })

    num_workers = int(cfg.get("num_workers", max(1, (os.cpu_count() or 4) // 2)))
    max_jobs_inflight = num_workers * 4
    man_path = out_root / "manifest.jsonl"

    # sequential manifest write (atomic lines)
    done = 0
    ex_counter = 0
    pbar = tqdm(total=target, desc="build")
    with open(man_path, "w", encoding="utf-8") as fout, \
         ProcessPoolExecutor(max_workers=num_workers) as ex:

        def submit(job_id: int):
            nonlocal ex_counter
            c_idx = (job_id // chunks_per_track) % len(clean_infos)
            ci = clean_infos[c_idx]
            exid = f"ex-{ex_counter:07d}"
            ex_counter += 1
            return ex.submit(
                build_one, job_id, exid, str(out_root), sr, T,
                (str(ci.path), ci.sr, ci.frames), cfg, seed + job_id
            )

        # prime
        futures = [submit(j) for j in range(min(max_jobs_inflight, target))]
        next_j = len(futures)

        while done < target:
            for fut in as_completed(futures):
                futures.remove(fut)
                rec = None
                try:
                    rec = fut.result()
                except Exception as e:
                    rec = None
                if rec is None:
                    # re-submit
                    futures.append(submit(next_j)); next_j += 1
                    continue
                fout.write(json.dumps(rec) + "\n")
                done += 1; pbar.update(1)
                if next_j < target + max_jobs_inflight:
                    futures.append(submit(next_j)); next_j += 1
                break

    pbar.close()
    log(f"Done. Manifest: {man_path}")

if __name__ == "__main__":
    main()
