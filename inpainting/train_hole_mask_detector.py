#!/usr/bin/env python3
# train_hole_mask_detector.py
#
# Tiny 1D conv net to detect "hole" time masks m_t from corrupt stereo audio.
# Uses the same manifest.jsonl as the inpainting trainer:
#   { "id": ..., "corrupt": "...wav", "clean": "...wav", "mask_t": "...npz", ... }

import argparse, json, math, random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def log(x: str):
    print(x, flush=True)


# ---------------- Dataset ----------------
@torch.no_grad()
def eval_threshold_sweep(model, loader, device, thresholds):
    model.eval()
    all_logits = []
    all_targets = []

    for audio, mask in loader:
        audio = audio.to(device)
        mask = mask.to(device)
        target = mask.unsqueeze(1)  # [B,1,L]
        logits = model(audio)       # [B,1,L]
        all_logits.append(logits.cpu())
        all_targets.append(target.cpu())

    logits = torch.cat(all_logits, dim=0).view(-1)      # [N]
    y_true = torch.cat(all_targets, dim=0).view(-1)     # [N]

    probs = torch.sigmoid(logits)

    def stats_for_thresh(th):
        pred = (probs > th).float()
        tp = ((pred == 1) & (y_true == 1)).sum().item()
        tn = ((pred == 0) & (y_true == 0)).sum().item()
        fp = ((pred == 1) & (y_true == 0)).sum().item()
        fn = ((pred == 0) & (y_true == 1)).sum().item()

        acc  = (tp + tn) / max(1, tp + tn + fp + fn)
        prec = tp / max(1, tp + fp)
        rec  = tp / max(1, tp + fn)
        f1   = 2 * prec * rec / max(1e-8, prec + rec)
        return acc, prec, rec, f1

    log("Threshold sweep on validation:")
    for th in thresholds:
        acc, prec, rec, f1 = stats_for_thresh(th)
        log(f"  th={th:.2f}  acc={acc:.4f}  prec={prec:.4f}  "
            f"rec={rec:.4f}  f1={f1:.4f}")

class HoleMaskDataset(Dataset):
    """
    Dataset for hole mask detection.

    root / manifest.jsonl where each line has:
      {
        "id": "ex-0000001",
        "corrupt": "wavs/..._corrupt.wav",
        "clean":   "wavs/..._clean.wav",
        "mask_t":  "masks/..._time_mask.npz",
        ...
      }

    Returns:
      audio: [2, L] float32
      mask:  [L]   float32 (0/1)
    """

    def __init__(self, root: str, segment_seconds: float = 4.0,
                 sr: int = 44100, random_crop: bool = True,
                 compute_pos_weight: bool = False):
        super().__init__()
        self.root = Path(root)
        man_path = self.root / "manifest.jsonl"
        if not man_path.is_file():
            raise FileNotFoundError(f"manifest.jsonl not found under {self.root}")

        with open(man_path, "r", encoding="utf-8") as f:
            self.manifest = [json.loads(l) for l in f if l.strip() and l.strip() != "null"]

        self.segment_seconds = float(segment_seconds)
        self.sr = int(sr)
        self.segment_samples = int(round(self.segment_seconds * self.sr))
        self.random_crop = bool(random_crop)

        # Optionally compute class balance stats
        self.pos_weight = None
        if compute_pos_weight:
            pos, neg = 0, 0
            log("Scanning dataset to estimate pos_weight for BCE...")
            for r in tqdm(self.manifest, desc="pos_weight"):
                m_t = np.load(self.root / r["mask_t"])["x"].astype("float32")
                m_t = (m_t > 0.5).astype("int64")
                pos += int(m_t.sum())
                neg += int(m_t.size - m_t.sum())
            if pos == 0:
                self.pos_weight = 1.0
            else:
                self.pos_weight = float(neg / max(1, pos))
            log(f"Estimated pos_weight (neg/pos) = {self.pos_weight:.3f}")

    def __len__(self):
        return len(self.manifest)

    def _load_example(self, rec):
        # Load corrupt stereo audio
        wav, sr = sf.read(self.root / rec["corrupt"], dtype="float32", always_2d=True)
        if sr != self.sr:
            raise ValueError(f"Sample rate mismatch: file={sr}, dataset.sr={self.sr}")
        wav = wav.T  # [C, T]
        if wav.shape[0] == 1:
            wav = np.repeat(wav, 2, axis=0)
        elif wav.shape[0] > 2:
            wav = wav[:2, :]
        # mask_t
        m_t = np.load(self.root / rec["mask_t"])["x"].astype("float32")  # [T_mask]
        T = wav.shape[1]
        if m_t.shape[0] < T:
            pad = T - m_t.shape[0]
            m_t = np.pad(m_t, (0, pad), constant_values=0.0)
        elif m_t.shape[0] > T:
            m_t = m_t[:T]
        return wav, m_t

    def __getitem__(self, idx):
        rec = self.manifest[idx]
        wav, m_t = self._load_example(rec)  # wav [2,T], m_t [T]
        T = wav.shape[1]

        L = self.segment_samples
        if L <= 0 or L >= T:
            # Use full length (padded to L if specified)
            audio = wav
            mask = m_t
        else:
            # Random / centered crop of length L
            if self.random_crop:
                start = random.randint(0, max(0, T - L))
            else:
                start = max(0, (T - L) // 2)
            end = start + L
            audio = wav[:, start:end]
            mask = m_t[start:end]

        # If still shorter than L (rare for very short clips), pad
        if audio.shape[1] < L:
            pad = L - audio.shape[1]
            audio = np.pad(audio, ((0, 0), (0, pad)), constant_values=0.0)
            mask = np.pad(mask, (0, pad), constant_values=0.0)

        # binarize mask
        mask = (mask > 0.5).astype("float32")

        audio_t = torch.from_numpy(audio)  # [2,L]
        mask_t = torch.from_numpy(mask)    # [L]
        return audio_t, mask_t


# ------------- Tiny 1D ConvNet -------------

class Conv1DBlock(nn.Module):
    def __init__(self, c_in, c_out, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=3,
                              padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(1, c_out, eps=1e-5)
        self.act = nn.SiLU(True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class TinyHoleMaskNet(nn.Module):
    """
    Input:  [B,2,L]
    Output: [B,1,L] (logits for hole probability at each sample)
    """
    def __init__(self, base: int = 32, num_blocks: int = 6):
        super().__init__()
        blocks = []
        c_in = 2
        for i in range(num_blocks):
            c_out = base
            dilation = 2 ** (i % 4)  # cycle dilations [1,2,4,8,...]
            blocks.append(Conv1DBlock(c_in, c_out, dilation=dilation))
            c_in = c_out
        self.backbone = nn.Sequential(*blocks)
        self.head = nn.Conv1d(base, 1, kernel_size=1)

    def forward(self, x):
        # x: [B,2,L] -> [B,1,L]
        h = self.backbone(x)
        logits = self.head(h)
        return logits


# ------------- Training / Eval -------------

def train_one_epoch(model, loader, opt, device, pos_weight=None,
                    max_grad_norm=5.0, threshold: float = 0.5):
    model.train()
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    ) if pos_weight is not None else nn.BCEWithLogitsLoss()

    running_loss = 0.0
    n_batches = 0
    # Simple running metrics
    tp = fp = tn = fn = 0

    for audio, mask in tqdm(loader, desc="train", leave=False):
        audio = audio.to(device)  # [B,2,L]
        mask = mask.to(device)    # [B,L]
        target = mask.unsqueeze(1)  # [B,1,L]

        opt.zero_grad(set_to_none=True)
        logits = model(audio)  # [B,1,L]
        loss = criterion(logits, target)
        loss.backward()
        if max_grad_norm is not None and max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        opt.step()

        running_loss += float(loss.item())
        n_batches += 1

        # metrics (threshold 0.5)
        with torch.no_grad():
            probs = torch.sigmoid(logits)
            pred = (probs > threshold).float()
            tp += int(((pred == 1) & (target == 1)).sum().item())
            tn += int(((pred == 0) & (target == 0)).sum().item())
            fp += int(((pred == 1) & (target == 0)).sum().item())
            fn += int(((pred == 0) & (target == 1)).sum().item())

    loss_avg = running_loss / max(1, n_batches)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)

    stats = {
        "loss": loss_avg,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
    }
    return stats


@torch.no_grad()
def evaluate(model, loader, device, pos_weight=None,
             threshold: float = 0.5):
    model.eval()
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    ) if pos_weight is not None else nn.BCEWithLogitsLoss()

    running_loss = 0.0
    n_batches = 0
    tp = fp = tn = fn = 0

    for audio, mask in tqdm(loader, desc="val", leave=False):
        audio = audio.to(device)
        mask = mask.to(device)
        target = mask.unsqueeze(1)

        logits = model(audio)
        loss = criterion(logits, target)

        running_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(logits)
        pred = (probs > threshold).float()
        tp += int(((pred == 1) & (target == 1)).sum().item())
        tn += int(((pred == 0) & (target == 0)).sum().item())
        fp += int(((pred == 1) & (target == 0)).sum().item())
        fn += int(((pred == 0) & (target == 1)).sum().item())

    loss_avg = running_loss / max(1, n_batches)
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)

    stats = {
        "loss": loss_avg,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
    }
    return stats


def save_ckpt(model, opt, epoch, stats, ckpt_dir: str, name: str):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "epoch": epoch,
        "stats": stats,
    }
    torch.save(state, ckpt_dir / name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True,
                    help="Prepared dataset root (with manifest.jsonl)")
    ap.add_argument("--val_root", type=str, default="",
                    help="Optional validation root (same structure)")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--segment_seconds", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--num_blocks", type=int, default=6)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pos_weight_scan", action="store_true",
                    help="Scan dataset once to estimate pos_weight (neg/pos)")
    ap.add_argument("--ckpt_dir", type=str, default="checkpoints/hole_mask_detector")
    ap.add_argument("--seed", type=int, default=1337)

    # NEW:
    ap.add_argument("--resume_from", type=str, default="",
                    help="Optional: checkpoint path to fine-tune from (e.g. best.pt)")
    ap.add_argument("--thresh", type=float, default=0.5,
                    help="Threshold on sigmoid output used for metrics")

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")

    # Train dataset / loader
    ds_train = HoleMaskDataset(
        root=args.root,
        segment_seconds=args.segment_seconds,
        sr=args.sr,
        random_crop=True,
        compute_pos_weight=args.pos_weight_scan,
    )
    pos_weight = ds_train.pos_weight
    if pos_weight is not None:
        log(f"Using pos_weight={pos_weight:.3f} for BCEWithLogitsLoss")

    dl_train = DataLoader(
        ds_train,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # Optional val dataset
    dl_val = None
    if args.val_root:
        ds_val = HoleMaskDataset(
            root=args.val_root,
            segment_seconds=args.segment_seconds,
            sr=args.sr,
            random_crop=False,
            compute_pos_weight=False,
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
        )
        log(f"Validation set: {len(ds_val)} examples")

    log(f"Train set: {len(ds_train)} examples")

    # Model / optimizer
    model = TinyHoleMaskNet(base=args.base, num_blocks=args.num_blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model params: {n_params / 1e6:.3f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)

    start_epoch = 1
    best_val_f1 = None

    if args.resume_from:
        ckpt_path = Path(args.resume_from)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])

        # optional: keep previous best F1 just for logging
        stats_prev = ckpt.get("stats") or {}
        best_val_f1 = stats_prev.get("f1", None)

        log(f"Loaded pretrained model from {ckpt_path}")
        if best_val_f1 is not None:
            log(f"Previous best F1 (stored in ckpt): {best_val_f1:.4f}")

    # Optional cosine scheduler
    total_steps = args.epochs * max(1, math.ceil(len(ds_train) / args.batch))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return max(1e-8, step / max(1, warmup_steps))
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    global_step = 0

    for epoch in range(start_epoch, args.epochs + 1):
        log(f"==== Epoch {epoch}/{args.epochs} ====")
        train_stats = train_one_epoch(
            model, dl_train, opt, device,
            pos_weight=pos_weight,
            threshold=args.thresh,  # NEW
        )
        sched.step()
        global_step += len(dl_train)

        log(f"[train] loss={train_stats['loss']:.4f}  "
            f"acc={train_stats['acc']:.4f}  "
            f"prec={train_stats['prec']:.4f}  "
            f"rec={train_stats['rec']:.4f}  "
            f"f1={train_stats['f1']:.4f}  "
            f"lr={sched.get_last_lr()[0]:.2e}")

        val_stats = None
        if dl_val is not None:
            val_stats = evaluate(
                model, dl_val, device,
                pos_weight=pos_weight,
                threshold=args.thresh,  # NEW
            )
            log(f"[val]   loss={val_stats['loss']:.4f}  "
                f"acc={val_stats['acc']:.4f}  "
                f"prec={val_stats['prec']:.4f}  "
                f"rec={val_stats['rec']:.4f}  "
                f"f1={val_stats['f1']:.4f}")

            if best_val_f1 is None or val_stats["f1"] > best_val_f1:
                best_val_f1 = val_stats["f1"]
                save_ckpt(model, opt, epoch, val_stats,
                          args.ckpt_dir, "best.pt")
                log(f"Saved new best checkpoint with F1={best_val_f1:.4f}")

        # Always save last
        save_ckpt(model, opt, epoch, val_stats or train_stats,
                  args.ckpt_dir, f"epoch{epoch:03d}.pt")

    log("Training complete.")

    if dl_val is not None:
        log("Running threshold sweep on best model...")
        # Reload best.pt if you want, or just use current model.
        # Here we just use the current one:
        eval_threshold_sweep(model, dl_val, device,
                             thresholds=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])


if __name__ == "__main__":
    main()
