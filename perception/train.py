"""Train the learned-BEV models (Phase 4 step 4, D-052). Run with CARLA stopped (VRAM budget, docs/SYSTEM_REPORT.md).

  python -m perception.train --task bev   --out results/phase4/bev_v1
  python -m perception.train --task light --out results/phase4/light_v1

Saves: best.pt (by validation score), last.pt, curves.csv, run.json (args, git commit, sizes, times).
Validation = source C (Town13, held out from training); it also picks the best epoch, so the step 5 numbers are
slightly optimistic (one selection over ~25 epochs, not tuning).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from perception.dataset import LIGHT_CLASSES, BEVDataset, LightDataset, selection_split
from perception.dataset_filters import masked_bce_with_logits
from perception.model import LightNet, PillarUNet, n_params


def masked_dice(logits: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
    """1 - soft Dice per channel over the non-ignored cells, averaged over channels. Dice counts overlap relative
    to object size, so small, rare pedestrians weigh as much as cars (BCE alone is dominated by empty cells)."""
    keep = 1.0 - ignore
    p = torch.sigmoid(logits.float()) * keep
    t = target * keep
    dims = (0, 2, 3)
    dice = (2 * (p * t).sum(dims) + 1.0) / (p.sum(dims) + t.sum(dims) + 1.0)
    return 1.0 - dice.mean()


def bev_loss(logits, target, ignore, pos_weight=None):
    return masked_bce_with_logits(logits.float(), target, ignore, pos_weight) + masked_dice(logits, target, ignore)


def _git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _loader(ds, bs, shuffle, workers):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, drop_last=shuffle)


def train_bev(a, out: Path, dev) -> dict:
    if a.select:  # D-052: validate on held-out training episodes; C (val) stays untouched as the test set
        index = json.loads((Path(a.cache) / "train" / "index.json").read_text())
        sel = selection_split(index, frac=0.1, seed=0)
        tr = BEVDataset(Path(a.cache) / "train", flip=True, rows=np.where(~sel)[0])
        va = BEVDataset(Path(a.cache) / "train", rows=np.where(sel)[0])
        (out / "split.json").write_text(json.dumps({"train_rows": int((~sel).sum()), "select_rows": int(sel.sum())}))
    else:
        tr = BEVDataset(Path(a.cache) / "train", flip=True)
        va = BEVDataset(Path(a.cache) / "val")
    pw = torch.tensor([1.0, a.ped_pos_weight], device=dev) if a.ped_pos_weight != 1.0 else None
    model = PillarUNet().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tl, vl = _loader(tr, a.batch, True, a.workers), _loader(va, a.batch, False, a.workers)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.05)
    best, rows = -1.0, []
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        model.train()
        for x, t, g in tl:
            x, t, g = (v.to(dev, non_blocking=True) for v in (x, t, g))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = bev_loss(logits, t, g, pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        train_s = time.time() - t0
        model.eval()
        inter, union, vloss = np.zeros(2), np.zeros(2), 0.0
        with torch.no_grad():
            for x, t, g in vl:
                x, t, g = (v.to(dev, non_blocking=True) for v in (x, t, g))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                vloss += bev_loss(logits, t, g, pw).item()
                p, keep, tb = logits.float() > 0, g < 0.5, t > 0.5
                inter += ((p & tb & keep).sum((0, 2, 3))).cpu().numpy()
                union += (((p | tb) & keep).sum((0, 2, 3))).cpu().numpy()
        iou = inter / np.maximum(union, 1)
        row = {"epoch": ep, "train_loss": tot / len(tl), "val_loss": vloss / len(vl), "iou_vehicles": iou[0],
               "iou_pedestrians": iou[1], "lr": sched.get_last_lr()[0], "train_s": train_s,
               "epoch_s": time.time() - t0}
        rows.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if iou.mean() > best:
            best = float(iou.mean())
            torch.save(model.state_dict(), out / "best.pt")
        torch.save(model.state_dict(), out / "last.pt")
    _write_curves(out, rows)
    return {"params": n_params(model), "best_mean_iou": best, "train_frames": len(tr), "val_frames": len(va)}


def train_light(a, out: Path, dev) -> dict:
    tr = LightDataset(Path(a.cache) / "train", augment=True)
    va = LightDataset(Path(a.cache) / "val")
    tr_cls = tr.cls
    if a.select:  # D-053: held-out training groups, for choosing the step 7 light smoothing N on unseen frames
        index = json.loads((Path(a.index_cache) / "train" / "index.json").read_text())  # crop cache has no index
        sel = selection_split(index, frac=0.1, seed=0)
        assert len(sel) == len(tr), "index and light cache disagree"
        va = torch.utils.data.Subset(LightDataset(Path(a.cache) / "train"), np.where(sel)[0].tolist())
        tr = torch.utils.data.Subset(tr, np.where(~sel)[0].tolist())
        tr_cls = tr_cls[~sel]
        (out / "split.json").write_text(json.dumps({"train_rows": int((~sel).sum()), "select_rows": int(sel.sum())}))
    counts = np.bincount(tr_cls, minlength=3).astype(np.float64)
    w = torch.tensor((counts.sum() / (3 * np.maximum(counts, 1))) ** 0.5, dtype=torch.float32, device=dev)
    model = LightNet().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    tl, vl = _loader(tr, a.batch, True, a.workers), _loader(va, a.batch, False, a.workers)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    best, rows = -1.0, []
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        model.train()
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(x.contiguous(memory_format=torch.channels_last)).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        cm = np.zeros((3, 3), np.int64)
        with torch.no_grad():
            for x, y in vl:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(x.to(dev)).argmax(1).cpu().numpy()
                np.add.at(cm, (y.numpy(), p), 1)
        per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
        bal = float(per_class.mean())
        row = {"epoch": ep, "train_loss": tot / len(tl), "val_balanced_acc": bal,
               **{f"acc_{c}": float(v) for c, v in zip(LIGHT_CLASSES, per_class)}, "epoch_s": time.time() - t0}
        rows.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if bal > best:
            best = bal
            torch.save(model.state_dict(), out / "best.pt")
        torch.save(model.state_dict(), out / "last.pt")
    _write_curves(out, rows)
    return {"params": n_params(model), "best_balanced_acc": best, "class_counts_train": counts.tolist(),
            "class_weights": w.tolist(), "train_frames": len(tr), "val_frames": len(va)}


def _write_curves(out: Path, rows: list[dict]) -> None:
    with open(out / "curves.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["bev", "light"], required=True)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index-cache", default="data/cache", help="where train/index.json lives (with --select)")
    ap.add_argument("--select", action="store_true", help="validate on the held-out training episodes (D-052)")
    ap.add_argument("--ped-pos-weight", type=float, default=1.0, help="BCE positive weight, pedestrian channel")
    a = ap.parse_args()
    defaults = {"bev": (25, 32, 2e-3), "light": (8, 64, 3e-4)}[a.task]
    a.epochs, a.batch, a.lr = a.epochs or defaults[0], a.batch or defaults[1], a.lr or defaults[2]
    out = Path(a.out)
    if (out / "run.json").exists():
        raise SystemExit(f"refusing to overwrite a finished training run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    t0 = time.time()
    res = (train_bev if a.task == "bev" else train_light)(a, out, dev)
    res.update({"args": vars(a), "git": _git(), "wall_s": round(time.time() - t0),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "torch": torch.__version__, "best_pt_mb": round((out / "best.pt").stat().st_size / 2**20, 1)})
    (out / "run.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "args"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
