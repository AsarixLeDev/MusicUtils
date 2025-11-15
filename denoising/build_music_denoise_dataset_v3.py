#!/usr/bin/env python3
"""
build_music_denoise_dataset_v4.py
---------------------------------
Parallel builder for (noisy, clean) pairs with optional STFT cache.

Additions in this version:
- First-class MoisesDB support (per-track folders with /vocals + other stems)
- Option to pair each vocal chunk with the sum of non-vocal stems from the
  *same* track (aligned), with random per-stem gain for variety.

Config keys (new):
  moises.enabled: 0/1
  moises.root: str
  moises.vocal_folders: [str,...]
  moises.noise_folders: [str,...]
  moises.paired_same_track: bool (default True)
  moises.per_stem_gain: [lo, hi] (default [0.9, 1.1])
  moises.keep_individual_vocal_files: bool (default True)

Everything else remains compatible with v4.
"""

import os, json, math, argparse, random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union
import numpy as np
import yaml
import soundfile as sf
import torch
import torchaudio
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from tqdm import tqdm

# --- keep small threadpools per process to avoid oversubscription ---
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

AUDIO_EXT = {".wav",".flac",".mp3",".ogg",".m4a",".aac"}

def log(x): print(x, flush=True)

def list_audio_files(dirs: List[str], glob_pat="") -> List[Path]:
    out = []
    for d in dirs:
        d = Path(d)
        if not d.exists(): continue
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
    return float(20.0*torch.log10(torch.sqrt(torch.mean(x**2))+eps))

def ensure_len_trim(x: torch.Tensor, T: int) -> torch.Tensor:
    n = x.shape[1]
    if n == T: return x
    if n > T:  return x[:, :T]
    pad = x[:, -1:].repeat(1, T - n)
    return torch.cat([x, pad], dim=1)

def choose_snr_local(cfg_snr: dict, rng: random.Random) -> float:
    if rng.random() < float(cfg_snr['hard_prob']):
        lo, hi = cfg_snr['hard']
    else:
        lo, hi = cfg_snr['easy']
    return rng.uniform(float(lo), float(hi))

def scale_noise_for_snr(clean: torch.Tensor, noise: torch.Tensor, snr_db: float, eps=1e-12) -> torch.Tensor:
    cr = torch.sqrt(torch.mean(clean**2))
    nr = torch.sqrt(torch.mean(noise**2)) + eps
    target_nr = cr / (10.0**(snr_db/20.0))
    return noise * (target_nr / nr)

@lru_cache(maxsize=32)
def get_hann_window(n_fft: int) -> torch.Tensor:
    return torch.hann_window(int(n_fft))

def stft_mag_ang(wav: torch.Tensor, n_fft: int, hop: int):
    win = get_hann_window(n_fft)
    S = torch.stft(wav, n_fft, hop, window=win, return_complex=True)  # [2,F,T]
    mag = S.abs().cpu().numpy()
    ang = torch.angle(S).cpu().numpy()
    return mag, ang

def save_npz(path: Path, x: np.ndarray, dtype="float32"):
    x = x.astype(dtype)
    np.savez_compressed(str(path), x=x)

def read_chunk_src(path: Path, srx: int, start_src: int, frames_src: int) -> torch.Tensor:
    try:
        with sf.SoundFile(str(path), "r") as f:
            f.seek(int(start_src))
            x = f.read(int(frames_src), dtype="float32", always_2d=True).T  # [C,T]
        x = torch.from_numpy(x)
    except Exception:
        x, _ = torchaudio.load(str(path), frame_offset=int(start_src), num_frames=int(frames_src))
        x = x.to(torch.float32)
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    return x

def read_chunk_resampled(info: AInfo, sr_target: int, start_src: int, frames_src: int,
                         allow_wrap: bool) -> torch.Tensor:
    srx, total = info.sr, info.frames
    if not allow_wrap or start_src + frames_src <= total:
        x = read_chunk_src(info.path, srx, start_src, frames_src)
    else:
        n1 = total - start_src
        n2 = frames_src - n1
        x1 = read_chunk_src(info.path, srx, start_src, n1)
        x2 = read_chunk_src(info.path, srx, 0, max(0, n2))
        x = torch.cat([x1, x2], dim=1)
    if srx != sr_target:
        x = torchaudio.functional.resample(x, srx, sr_target)
    return x

def pick_random_offset(frames_total: int, need_frames_src: int, rng: random.Random) -> Optional[int]:
    max_off = frames_total - need_frames_src
    if max_off < 0:
        return None
    if max_off == 0:
        return 0
    return rng.randint(0, max_off)

# ---------- MoisesDB discovery ----------
def _is_audio(p: Path) -> bool:
    return (p.suffix.lower() in AUDIO_EXT) and p.is_file()

def discover_moises(root: Path,
                    vocal_folders: List[str],
                    noise_folders: List[str],
                    keep_individual_vocal_files: bool = True) -> Tuple[List[Tuple[AInfo, Optional[int]]], List[List[AInfo]]]:
    """
    Returns:
      clean_list: [(AInfo, track_idx)]  (track_idx is index into noise_groups)
      noise_groups: [ [AInfo(noise stem 1), AInfo(noise stem 2), ...], ... ]
    Each track directory under root is expected to contain subfolders named
    like 'vocals', 'drums', 'bass', 'guitar', 'other', ...
    """
    root = Path(root)
    if not root.exists():
        return [], []
    track_dirs = [d for d in root.iterdir() if d.is_dir()]
    clean_list: List[Tuple[AInfo, Optional[int]]] = []
    noise_groups: List[List[AInfo]] = []

    for t_idx, td in enumerate(sorted(track_dirs)):
        # Collect stems in this track
        per_stem: Dict[str, List[Path]] = {}
        for sub in td.iterdir():
            if not sub.is_dir(): continue
            files = [p for p in sub.rglob("*") if _is_audio(p)]
            if not files: continue
            per_stem[sub.name.lower()] = files

        # Build noise group (non-vocals)
        ng: List[AInfo] = []
        for nm, files in per_stem.items():
            if nm in vocal_folders:  # skip vocals for noise group
                continue
            if nm not in noise_folders:
                continue
            for p in files:
                ai = probe_audio(p)
                if ai: ng.append(ai)

        if ng:
            noise_groups.append(ng)
            this_group_idx = len(noise_groups) - 1
        else:
            this_group_idx = None

        # Add clean items (vocals)
        for vn in vocal_folders:
            if vn in per_stem:
                files = per_stem[vn]
                if not files: continue
                if keep_individual_vocal_files:
                    for p in files:
                        ai = probe_audio(p)
                        if ai: clean_list.append((ai, this_group_idx))
                else:
                    # fuse multiple files by just taking the first (simple policy)
                    p = files[0]
                    ai = probe_audio(p)
                    if ai: clean_list.append((ai, this_group_idx))
    return clean_list, noise_groups

# --------- worker: optionally use paired noise group ---------
def _read_noise_group_sum(
    group: List[Tuple[str,int,int]],
    sr_target: int,
    start_src: int,
    frames_src: int,
    per_stem_gain: Tuple[float, float],
    rng: random.Random,
    try_align_sr: Optional[int] = None,
) -> torch.Tensor:
    """
    Read a chunk from each stem in the group with *same* start offset (source domain),
    then resample to sr_target and sum. Returns [2, T].
    """
    acc = None
    for (p, srx, frames) in group:
        off = start_src
        need_src = frames_src
        # if stems have different SR, reuse same start_src (in their native SR)
        x = read_chunk_resampled(AInfo(Path(p), srx, frames), sr_target, off, need_src, allow_wrap=False)
        g = rng.uniform(per_stem_gain[0], per_stem_gain[1])
        x = x * g
        acc = x if acc is None else (acc + x)
    if acc is None:
        acc = torch.zeros(2, int(round(frames_src * (sr_target/try_align_sr if try_align_sr else 1.0))), dtype=torch.float32)
    return acc

def _worker_build_one(
    job_id: int,
    exid: str,
    out_root_str: str,
    sr: int,
    T: int,
    clean_info: Tuple[str,int,int],
    noise_infos: List[Tuple[str,int,int]],
    paired_noise_group: Optional[List[Tuple[str,int,int]]],
    per_stem_gain: Tuple[float,float],
    cfg_min_rms_db: float,
    cfg_min_noise_rms_db: float,
    cfg_snr: dict,
    stft_cache: int,
    n_fft: int,
    hop: int,
    stft_dtype: str,
    debug_every: int,
    seed: int,
    max_tries: int,
):
    torch.set_num_threads(1)
    rng = random.Random(seed)
    out_root = Path(out_root_str)

    c_path = Path(clean_info[0]); c_sr = int(clean_info[1]); c_frames = int(clean_info[2])
    need_c_src = int(math.ceil(T * (c_sr / float(sr)))) + 8

    tries = 0
    while tries < max_tries:
        tries += 1

        off_c = pick_random_offset(c_frames, need_c_src, rng)
        if off_c is None:
            return None

        clean = read_chunk_resampled(AInfo(c_path, c_sr, c_frames), sr, off_c, need_c_src, allow_wrap=False)
        clean = ensure_len_trim(clean, T)
        if rms_db(clean) < cfg_min_rms_db:
            continue

        # --- Noise selection ---
        use_group = paired_noise_group is not None
        group = paired_noise_group

        if not use_group:
            # fall back to single-file noise list (classic v4 path)
            # Try a few choices to avoid too-quiet noise
            for _ in range(10):
                n_path, n_sr, n_frames = rng.choice(noise_infos)
                need_n_src = int(math.ceil(T * (n_sr / float(sr)))) + 8
                off_n = pick_random_offset(n_frames, need_n_src, rng)
                allow_wrap = False
                if off_n is None:
                    allow_wrap = True
                    off_n = rng.randint(0, max(0, n_frames-1)) if n_frames > 0 else 0
                noise = read_chunk_resampled(AInfo(Path(n_path), n_sr, n_frames), sr, off_n, need_n_src, allow_wrap=allow_wrap)
                noise = ensure_len_trim(noise, T)
                if rms_db(noise) >= cfg_min_noise_rms_db:
                    break
            else:
                continue
        else:
            # Group sum (non-vocal stems of the *same* track)
            # Try to align offsets with the clean chunk when SR matches.
            # Use the first stem as reference for offset & need_src.
            p0, n_sr0, n_frames0 = group[0]
            need_n_src = int(math.ceil(T * (n_sr0 / float(sr)))) + 8
            off_n = int(round(off_c * (n_sr0 / float(c_sr)))) if (n_sr0 == c_sr) else pick_random_offset(n_frames0, need_n_src, rng)
            if off_n is None:
                off_n = 0
            # Build sum with common offset
            noise = _read_noise_group_sum(group, sr, off_n, need_n_src, per_stem_gain, rng, try_align_sr=n_sr0)
            noise = ensure_len_trim(noise, T)
            if rms_db(noise) < cfg_min_noise_rms_db:
                continue

        # Mix and save
        snr_db = choose_snr_local(cfg_snr, rng)
        noise_s = scale_noise_for_snr(clean, noise, snr_db)
        noisy = torch.clamp(clean + noise_s, -1, 1)

        p_noisy = out_root / "wavs" / f"{exid}_noisy.wav"
        p_clean = out_root / "wavs" / f"{exid}_clean.wav"
        p_noisy.parent.mkdir(parents=True, exist_ok=True)

        sf.write(str(p_noisy), noisy.T.numpy(), sr)
        sf.write(str(p_clean), clean.T.numpy(), sr)

        st = None
        if int(stft_cache) == 1:
            magN, angN = stft_mag_ang(noisy, n_fft, hop)
            magC, _    = stft_mag_ang(clean, n_fft, hop)
            dtype = "float16" if str(stft_dtype) == "float16" else "float32"
            st_dir = out_root / "stft"; st_dir.mkdir(parents=True, exist_ok=True)
            pMN = st_dir / f"{exid}_mag_noisy.npz"
            pMC = st_dir / f"{exid}_mag_clean.npz"
            pAN = st_dir / f"{exid}_ang_noisy.npz"
            save_npz(pMN, magN, dtype=dtype)
            save_npz(pMC, magC, dtype=dtype)
            save_npz(pAN, angN, dtype="float32")
            st = {
                "mag_noisy": str(pMN.relative_to(out_root)).replace("\\","/"),
                "mag_clean": str(pMC.relative_to(out_root)).replace("\\","/"),
                "ang_noisy": str(pAN.relative_to(out_root)).replace("\\","/"),
            }

        if int(debug_every or 0) > 0 and (job_id % int(debug_every) == 0):
            dbg = out_root / "build_debug"; dbg.mkdir(parents=True, exist_ok=True)
            d = torch.clamp((noisy - clean), -1, 1)
            sf.write(str(dbg/f"{exid}_noisy_minus_clean.wav"), d.T.numpy(), sr)

        rec = {
            "id": exid,
            "noisy": str(p_noisy.relative_to(out_root)).replace("\\","/"),
            "clean": str(p_clean.relative_to(out_root)).replace("\\","/"),
        }
        if st: rec["stft"] = st
        return rec

    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)

    out_root = Path(cfg["out_root"])
    (out_root/"wavs").mkdir(parents=True, exist_ok=True)
    if int(cfg["stft_cache"]) == 1:
        (out_root/"stft").mkdir(parents=True, exist_ok=True)

    # Collect classic (clean/noise) files if provided
    clean_paths = list_audio_files(cfg.get("clean_dirs", []), cfg.get("clean_glob",""))
    noise_paths = list_audio_files(cfg.get("noise_dirs", []))

    clean_infos: List[AInfo] = []
    for p in clean_paths:
        ai = probe_audio(p)
        if ai: clean_infos.append(ai)
    noise_infos: List[AInfo] = []
    for p in noise_paths:
        ai = probe_audio(p)
        if ai: noise_infos.append(ai)

    # --- MoisesDB augmentation ---
    mo = cfg.get("moises", {}) or {}
    use_moises = bool(mo.get("enabled", 0))
    paired_same_track = bool(mo.get("paired_same_track", True))
    per_stem_gain = mo.get("per_stem_gain", [0.9, 1.1])
    keep_vocal_files = bool(mo.get("keep_individual_vocal_files", True))
    clean_track_pairs: List[Tuple[AInfo, Optional[int]]] = []
    noise_groups: List[List[AInfo]] = []
    if use_moises:
        vocal_folders = [s.lower() for s in mo.get("vocal_folders", ["vocals","vocal"])]
        noise_folders = [s.lower() for s in mo.get("noise_folders", ["drums","bass","guitar","other","other_keys","piano","accompaniment","instrumental"])]
        c_pairs, ng = discover_moises(Path(mo["root"]), vocal_folders, noise_folders, keep_vocal_files)
        clean_track_pairs = c_pairs
        noise_groups = ng
        # Append Moises vocals into clean_infos
        for ai, _ in clean_track_pairs:
            clean_infos.append(ai)
        # If we also want to allow random noise across tracks, append the group stems to noise_infos
        # (We always can fall back to classic v4 noise path.)
        for g in noise_groups:
            for ai in g:
                noise_infos.append(ai)

    log(f"Found {len(clean_infos)} clean files, {len(noise_infos)} noise files.")
    if use_moises:
        log(f"Moises: {len(clean_track_pairs)} clean-vocal files across {len(noise_groups)} tracks.")

    # Plan
    secs = float(cfg["secs"]); sr = int(cfg["sr"]); T = int(round(secs * sr))

    # Filter clean files too short for requested chunk
    ok_clean = []
    for ai in clean_infos:
        need_src = int(math.ceil(T * (ai.sr / float(sr))))
        if ai.frames >= need_src:
            ok_clean.append(ai)
    clean_infos = ok_clean
    if not clean_infos:
        raise RuntimeError("No clean files long enough for requested secs at target sr.")

    # Build mapping from clean AInfo -> its Moises noise group (if any)
    moises_group_by_clean: Dict[str, List[Tuple[str,int,int]]] = {}
    if use_moises and paired_same_track and clean_track_pairs:
        # Key by absolute path string
        for ai, g_idx in clean_track_pairs:
            if g_idx is None: continue
            group = noise_groups[g_idx]
            moises_group_by_clean[str(ai.path)] = [(str(x.path), x.sr, x.frames) for x in group]

    chunks_per_track = int(cfg["chunks_per_track"])
    target = min(int(cfg["max_examples"]), len(clean_infos)*chunks_per_track)
    log(f"Target examples: {target} (secs={secs}, sr={sr}, chunks_per_track={chunks_per_track})")

    num_workers = int(cfg.get("num_workers", os.cpu_count() or 4))
    max_tries   = int(cfg.get("max_tries_per_example", 50))
    stft_dtype  = str(cfg.get("stft_dtype","float32"))
    debug_every = int(cfg.get("debug_every", 0))

    man_path = out_root/"manifest.jsonl"
    done = 0
    ex_counter = 0
    pbar = tqdm(total=target, desc="build")

    with open(man_path, "w", encoding="utf-8") as man_f, \
         ProcessPoolExecutor(max_workers=num_workers) as ex:

        pending = set()

        def submit_job(job_id: int):
            nonlocal ex_counter
            c_idx = (job_id // chunks_per_track) % len(clean_infos)
            c = clean_infos[c_idx]
            exid = f"ex-{ex_counter:07d}"
            ex_counter += 1

            paired_group = moises_group_by_clean.get(str(c.path), None)
            fut = ex.submit(
                _worker_build_one,
                job_id,
                exid,
                str(out_root),
                sr, T,
                (str(c.path), c.sr, c.frames),
                [(str(n.path), n.sr, n.frames) for n in noise_infos],
                paired_group,
                (float(per_stem_gain[0]), float(per_stem_gain[1])),
                float(cfg["min_rms_db"]),
                float(cfg["min_noise_rms_db"]),
                cfg["snr"],
                int(cfg["stft_cache"]),
                int(cfg["n_fft"]),
                int(cfg["hop"]),
                stft_dtype,
                debug_every,
                seed + job_id,
                max_tries,
            )
            pending.add(fut)

        initial_jobs = min(num_workers, target*2)
        for j in range(initial_jobs):
            submit_job(j)
        next_job_id = initial_jobs

        while done < target:
            if not pending:
                submit_job(next_job_id)
                next_job_id += 1
            finished = []
            for fut in as_completed(pending, timeout=None):
                finished.append(fut)
                break
            for fut in finished:
                pending.remove(fut)
                rec = fut.result()
                if rec is None:
                    submit_job(next_job_id); next_job_id += 1
                    continue
                man_f.write(json.dumps(rec) + "\n")
                done += 1
                pbar.update(1)
                if next_job_id < (target + num_workers * 4):
                    submit_job(next_job_id); next_job_id += 1

    pbar.close()
    log(f"Done. Manifest: {man_path}")

if __name__ == "__main__":
    main()
