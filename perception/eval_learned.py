"""Offline evaluation of the learned BEV on source C (Town13, held out) (Phase 4 step 5, D-052).

  python -m perception.eval_learned --bev results/phase4/bev_v1 --light results/phase4/light_v1 \
      --out results/phase4/eval_v1

Fixed decision threshold 0.5 (sigmoid) and argmax for lights: nothing is tuned on the validation set here.
Writes report.json, report.md and a few rendered frames (prediction vs label).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bev.rasterize import GridSpec
from perception.collect_data import decode_frame
from perception.dataset import LIGHT_CLASSES, BEVDataset, LightDataset
from perception.eval_iou import BANDS, CHANNELS, channel_iou, merge, object_metrics
from perception.model import LightNet, PillarUNet
from perception.pillars import pillar_features

LIGHT_BANDS = ((0, 20), (20, 40), (40, 61))


def _pct(h, n):
    return f"{100 * h / n:.1f} % ({h}/{n})" if n else "– (0)"


def light_route_metrics(cls: np.ndarray, dist: np.ndarray, pred: np.ndarray, bands=LIGHT_BANDS) -> dict:
    """Lights where B4 uses them: frames whose route has a light within 60 m (finite distance). The dangerous error
    (true stop -> predicted go or none: we'd run a red) is reported apart from the costly one (true go -> predicted
    stop: a needless stop). Values are (hits or errors, frames)."""
    on = np.isfinite(dist)
    c, d, p = cls[on], dist[on], pred[on]
    acc = {}
    for lo, hi in bands:
        for k in (0, 1):
            sel = (c == k) & (d >= lo) & (d < hi)
            acc[f"{LIGHT_CLASSES[k]} {lo}-{min(hi, 60)} m"] = (int((p[sel] == k).sum()), int(sel.sum()))
    stop, go = c == 0, c == 1
    return {"n_route_light_frames": int(on.sum()), "accuracy_by_band": acc,
            "dangerous_stop_to_go_or_none": (int((p[stop] != 0).sum()), int(stop.sum())),
            "costly_go_to_stop": (int((p[go] == 0).sum()), int(go.sum()))}


def eval_bev(run: Path, cache: Path, dev, batch: int = 64):
    ds = BEVDataset(cache / "val")
    objs = np.load(cache / "val" / "objects.npy", allow_pickle=True)
    m = PillarUNet().to(dev).eval()
    m.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    spec = GridSpec()
    iou_vis, iou_all, om = np.zeros((2, 2), np.int64), np.zeros((2, 2), np.int64), None
    probs_keep = {}
    with torch.no_grad():
        for s in range(0, len(ds), batch):
            idx = range(s, min(s + batch, len(ds)))
            x = torch.from_numpy(np.asarray(ds.feats[s:idx[-1] + 1], np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prob = torch.sigmoid(m(x).float()).cpu().numpy()
            for j, i in enumerate(idx):
                pred = prob[j] > 0.5
                tgt, ign = np.asarray(ds.tgt[i]) > 0, np.asarray(ds.ign[i]) > 0
                for c in range(2):
                    iou_vis[c] += channel_iou(pred[c], tgt[c], ign[c])
                    iou_all[c] += channel_iou(pred[c], tgt[c] | ign[c], np.zeros_like(ign[c]))
                om = merge(om, object_metrics(pred, objs[i], spec, BANDS))
                probs_keep[i] = prob[j]
    return iou_vis, iou_all, om, probs_keep


def eval_light(run: Path, cache: Path, dev, batch: int = 64):
    ds = LightDataset(cache / "val")
    m = LightNet(pretrained=False).to(dev).eval()
    m.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    preds = np.zeros(len(ds), np.int64)
    with torch.no_grad():
        for s in range(0, len(ds), batch):
            x = torch.stack([ds[i][0] for i in range(s, min(s + batch, len(ds)))]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                preds[s:s + len(x)] = m(x).argmax(1).cpu().numpy()
    return ds.cls.astype(np.int64), ds.dist, preds


def latency(cache: Path, bev_run: Path, light_run: Path, dev) -> dict:
    """Warm, batch 1, bf16 autocast, CUDA-synchronised; pillar rasterisation on the CPU from raw merged LiDAR."""
    index = json.loads((cache / "val" / "index.json").read_text())
    spec = GridSpec()
    raw = [decode_frame(Path(index[i]["path"]).read_bytes())["lidar"] for i in range(0, len(index), max(len(index) // 200, 1))]
    t_pil = []
    for p in raw:
        t0 = time.perf_counter()
        pillar_features(p, spec)
        t_pil.append((time.perf_counter() - t0) * 1e3)
    out = {"pillars_cpu_ms": _q(t_pil), "lidar_points_p50": int(np.median([len(p) for p in raw]))}
    torch.cuda.reset_peak_memory_stats()
    for name, model, x in (("unet_gpu_ms", PillarUNet(), torch.zeros(1, 7, 160, 96)),
                           ("light_gpu_ms", LightNet(pretrained=False), torch.zeros(1, 3, 224, 448))):
        model = model.to(dev).eval()
        model.load_state_dict(torch.load((bev_run if name.startswith("unet") else light_run) / "best.pt",
                                         map_location=dev))
        x = x.to(dev)
        ts = []
        with torch.no_grad():
            for k in range(350):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x)
                torch.cuda.synchronize()
                if k >= 50:
                    ts.append((time.perf_counter() - t0) * 1e3)
        out[name] = _q(ts)
    out["peak_vram_inference_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    return out


def _q(v):
    return {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2)}


def render(cache: Path, probs: dict, light: tuple, out: Path, picks: list[int]) -> list[str]:
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = BEVDataset(cache / "val")
    lds = LightDataset(cache / "val")
    cls, dist, pred_l = light
    paths = []
    for i in picks:
        x, tgt, ign, p = np.asarray(ds.feats[i], np.float32), np.asarray(ds.tgt[i]), np.asarray(ds.ign[i]), probs[i]
        fig, ax = plt.subplots(1, 4, figsize=(17, 6), gridspec_kw={"width_ratios": [1, 1, 1, 1.9]})
        ax[0].imshow(x[0], cmap="gray_r")
        ax[0].set_title("LiDAR log count")
        lab = np.ones((*tgt.shape[1:], 3))
        lab[ign[0] > 0] = (0.75, 0.75, 0.75)
        lab[ign[1] > 0] = (0.85, 0.7, 0.85)
        lab[tgt[0] > 0] = (0.85, 0.1, 0.1)
        lab[tgt[1] > 0] = (0.6, 0.0, 0.8)
        ax[1].imshow(lab)
        ax[1].set_title("label: veh red, ped purple\n(grey = < 5 points, ignored)")
        pr = np.ones((*p.shape[1:], 3))
        pr[p[0] > 0.5] = (0.85, 0.1, 0.1)
        pr[p[1] > 0.5] = (0.6, 0.0, 0.8)
        ax[2].imshow(pr)
        ax[2].set_title("prediction (p > 0.5)")
        for a in ax[:3]:
            a.plot([48], [128], "k^", ms=6)
            a.set_xticks([])
            a.set_yticks([])
        ax[3].imshow(cv2.cvtColor(lds.image(i), cv2.COLOR_BGR2RGB))
        ax[3].set_title(f"light label: {LIGHT_CLASSES[cls[i]]}"
                        f"{'' if not np.isfinite(dist[i]) else f' @ {dist[i]:.0f} m'}; predicted: {LIGHT_CLASSES[pred_l[i]]}")
        ax[3].axis("off")
        fig.tight_layout()
        path = out / f"val_{i:05d}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        paths.append(str(path))
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bev", required=True)
    ap.add_argument("--light", required=True)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--light-cache", default=None, help="cache for the light classifier (crop variant)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, cache, dev = Path(a.out), Path(a.cache), torch.device("cuda")
    out.mkdir(parents=True, exist_ok=True)
    iou_vis, iou_all, om, probs = eval_bev(Path(a.bev), cache, dev)
    cls, dist, pl = eval_light(Path(a.light), Path(a.light_cache) if a.light_cache else cache, dev)
    lat = latency(cache, Path(a.bev), Path(a.light), dev)
    cm = np.zeros((3, 3), np.int64)
    np.add.at(cm, (cls, pl), 1)
    route = light_route_metrics(cls, dist, pl)
    # renders: frames with the most visible pedestrians, the most vehicles, and a stop light
    tg = np.load(cache / "val" / "tgt.npy", mmap_mode="r")
    ped = np.array([tg[i, 1].sum() for i in range(len(tg))])
    veh = np.array([tg[i, 0].sum() for i in range(len(tg))])
    picks = [int(np.argmax(ped)), int(np.argsort(ped)[-25]), int(np.argmax(veh))]
    stop = np.where((cls == 0) & (dist > 15) & (dist < 45))[0]
    if len(stop):
        picks.append(int(stop[len(stop) // 2]))
    rendered = render(cache, probs, (cls, dist, pl), out, picks)
    report = {"iou_visible": {c: iou_vis[k].tolist() for k, c in enumerate(CHANNELS)},
              "iou_all": {c: iou_all[k].tolist() for k, c in enumerate(CHANNELS)},
              "objects": om, "light_confusion": cm.tolist(), "light_route": route, "latency": lat,
              "rendered": rendered, "val_frames": len(cls)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    md = ["| channel | IoU vs visible (ignored cells excluded) | IoU vs all objects |", "|---|---|---|"]
    for k, c in enumerate(CHANNELS):
        md.append(f"| {c} | {iou_vis[k][0] / max(iou_vis[k][1], 1):.3f} | {iou_all[k][0] / max(iou_all[k][1], 1):.3f} |")
    for c in CHANNELS:
        md += ["", f"**{c}** | " + " | ".join(f"{lo}-{hi} m" for lo, hi in BANDS), "|---" * (len(BANDS) + 1) + "|"]
        for kind, label in (("recall_all", "recall vs all"), ("recall_visible", "recall vs visible"), ("recall_any_channel", "recall, either channel"),
                            ("precision", "precision (blobs)")):
            md.append(f"| {label} | " + " | ".join(_pct(*om[c][kind][f'{lo}-{hi}']) for lo, hi in BANDS) + " |")
    md += ["", "light confusion (rows = label, cols = predicted; stop, go, none):", str(cm.tolist()),
           "", f"light, frames with a route light within 60 m: {route['n_route_light_frames']}",
           "| class / band | accuracy |", "|---|---|",
           *[f"| {k} | {_pct(*v)} |" for k, v in route["accuracy_by_band"].items()],
           f"| DANGEROUS stop -> go/none | {_pct(*route['dangerous_stop_to_go_or_none'])} |",
           f"| costly go -> stop | {_pct(*route['costly_go_to_stop'])} |", "", "latency: " + json.dumps(lat)]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
