"""TensorRT FP16 vs PyTorch parity on split C (Town13, held out) (Phase 5, D-056).

Reference = exactly what B4 ran: the PyTorch models under bf16 autocast. Pass rules, fixed before the first run:
  BEV     per-channel IoU (vs visible and vs all objects) within 0.005 of PyTorch
  lights  top-1 agreement with PyTorch >= 99.5 % for each model on its own val cache
  logic   switched models + LightSmoother(N = 2) on C episodes: dangerous stop->go rate within 0.5 points
Also reported: thresholded-cell disagreement, max |prob| difference, per-model accuracy.

  python -m perception.parity_trt --engines results/phase5/engines --out results/phase5/parity.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from perception.dataset import BEVDataset, LightDataset
from perception.eval_iou import CHANNELS, channel_iou
from perception.eval_light_logic import evaluate
from perception.export_trt import MODELS, REPO
from perception.trt_runtime import TRTModule

IOU_TOL, AGREE_MIN, DANGER_TOL = 0.005, 99.5, 0.5


def torch_model(name: str, dev):
    cls, kw, ckpt, _ = MODELS[name]
    m = cls(**kw).to(dev).eval()
    m.load_state_dict(torch.load(REPO / ckpt, map_location=dev))
    return m


def logits(m, x, use_autocast: bool):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        return m(x).float()


def bev_parity(cache: Path, pt, rt, dev, batch: int = 64) -> dict:
    ds = BEVDataset(cache / "val")
    acc = {k: {"vis": np.zeros((2, 2), np.int64), "all": np.zeros((2, 2), np.int64)} for k in ("torch", "trt")}
    diff_cells = total_cells = 0
    max_dp = 0.0
    for s in range(0, len(ds), batch):
        idx = range(s, min(s + batch, len(ds)))
        x = torch.from_numpy(np.asarray(ds.feats[s:idx[-1] + 1], np.float32)).to(dev)
        p = {"torch": torch.sigmoid(logits(pt, x, True)).cpu().numpy(),
             "trt": torch.sigmoid(logits(rt, x, False)).cpu().numpy()}
        max_dp = max(max_dp, float(np.abs(p["torch"] - p["trt"]).max()))
        diff_cells += int(((p["torch"] > 0.5) != (p["trt"] > 0.5)).sum())
        total_cells += p["torch"].size
        for j, i in enumerate(idx):
            tgt, ign = np.asarray(ds.tgt[i]) > 0, np.asarray(ds.ign[i]) > 0
            for k in ("torch", "trt"):
                pred = p[k][j] > 0.5
                for c in range(2):
                    acc[k]["vis"][c] += channel_iou(pred[c], tgt[c], ign[c])
                    acc[k]["all"][c] += channel_iou(pred[c], tgt[c] | ign[c], np.zeros_like(ign[c]))
    iou = {k: {f"{c}_{v}": round(float(acc[k][v][ci][0] / max(acc[k][v][ci][1], 1)), 4)
               for ci, c in enumerate(CHANNELS) for v in ("vis", "all")} for k in acc}
    worst = max(abs(iou["torch"][m] - iou["trt"][m]) for m in iou["torch"])
    return {"frames": len(ds), "iou": iou, "max_abs_iou_delta": round(worst, 4),
            "cell_disagreement_pct": round(100 * diff_cells / total_cells, 4), "max_abs_prob_delta": round(max_dp, 4),
            "pass": worst <= IOU_TOL}


def light_parity(cache: Path, pt, rt, dev, batch: int = 64) -> dict:
    ds = LightDataset(cache / "val")
    y = ds.cls.astype(np.int64)
    pred = {"torch": np.zeros(len(ds), np.int64), "trt": np.zeros(len(ds), np.int64)}
    for s in range(0, len(ds), batch):
        x = torch.stack([ds[i][0] for i in range(s, min(s + batch, len(ds)))]).to(dev)
        pred["torch"][s:s + len(x)] = logits(pt, x, True).argmax(1).cpu().numpy()
        pred["trt"][s:s + len(x)] = logits(rt, x, False).argmax(1).cpu().numpy()
    agree = 100 * float(np.mean(pred["torch"] == pred["trt"]))
    return {"frames": len(ds), "agreement_pct": round(agree, 3),
            "accuracy_pct": {k: round(100 * float(np.mean(v == y)), 3) for k, v in pred.items()},
            "pass": agree >= AGREE_MIN}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="results/phase5/engines")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--crop-cache", default="data/cache_lightcrop")
    ap.add_argument("--n", type=int, default=2, help="the smoother N chosen in D-053")
    ap.add_argument("--out", default="results/phase5/parity.json")
    a = ap.parse_args()
    dev, eng = torch.device("cuda"), Path(a.engines)
    trt_m = {n: TRTModule(eng / f"{n}.engine", dev) for n in MODELS}
    pt_m = {n: torch_model(n, dev) for n in MODELS}
    rep = {"rules": {"iou_tol": IOU_TOL, "agreement_min_pct": AGREE_MIN, "danger_tol_points": DANGER_TOL},
           "bev": bev_parity(Path(a.cache), pt_m["unet"], trt_m["unet"], dev),
           "light": light_parity(Path(a.cache), pt_m["light"], trt_m["light"], dev),
           "light_crop": light_parity(Path(a.crop_cache), pt_m["light_crop"], trt_m["light_crop"], dev)}
    print(json.dumps(rep, indent=1), flush=True)

    # Route-level logic on C. evaluate() runs bf16 autocast around the models; TensorRT ignores it (its own fp16).
    index = json.loads((Path(a.cache) / "val" / "index.json").read_text())
    eps = [Path(e) for e in sorted({str(Path(r["path"]).parent) for r in index})]
    logic = {k: evaluate(eps, [m["light"], m["light_crop"]], [a.n])["by_N"][a.n]
             for k, m in (("torch", pt_m), ("trt", trt_m))}
    rep["logic"] = logic
    d = {k: v["dangerous_stop_to_go"][2] for k, v in logic.items()}  # [count, n, pct]
    rep["logic_pass"] = abs(d["torch"] - d["trt"]) <= DANGER_TOL
    rep["pass"] = all(rep[k]["pass"] for k in ("bev", "light", "light_crop")) and rep["logic_pass"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"logic": logic, "logic_pass": rep["logic_pass"], "pass": rep["pass"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
