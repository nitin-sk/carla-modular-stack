"""Offline evaluation of the B4 light logic on whole frame sequences (Phase 4 step 7, D-053).

Uses the RAW saved frames of each episode (2 Hz), not the training cache: the cache keeps only 1 in 10 standstill
frames, which would cut out most of the waiting at red lights, exactly where release timing matters.
Frames whose light label the dataset filter distrusts (source B: CARLA's hero light disagrees) are run through the
logic but not scored.

  --split select: the selection split's episodes, with light models trained WITHOUT them (light_v1r,
                  light_crop_v1r); used to choose N.
  --split test:   C (Town13), with B4's models (light_v1, light_crop_v1), once, with the chosen N.
Prediction = the distance switch (crop beyond 20 m, whole frame otherwise; D-052), then LightSmoother.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from perception.dataset import LIGHT_CLASSES, light_class, selection_split
from perception.dataset_filters import light_label_keep
from perception.light_logic import smooth_sequence
from perception.model import LightNet

N_SWEEP = range(1, 9)


def load_light_models(whole: Path, crop: Path, dev):
    ms = []
    for p in (whole, crop):
        m = LightNet(pretrained=False).to(dev).eval()
        m.load_state_dict(torch.load(p, map_location=dev))
        ms.append(m)
    return ms


def light_inputs(bgr: np.ndarray, jpeg_roundtrip: bool = False):
    """(whole, crop) image tensors exactly as the caches built them: the 960 x 480 frame resized to 448 x 224
    (INTER_AREA) or cropped (perception/light_crop.py), each JPEG q92 round-tripped. jpeg_roundtrip adds the
    collector's q90 encoding first (live camera frames; saved frames already carry it)."""
    import cv2

    from perception.dataset import LIGHT_SIZE, image_tensor
    from perception.light_crop import CROP

    def rt(img, q):
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

    if jpeg_roundtrip:
        bgr = rt(bgr, 90)
    x0, x1, y0, y1 = CROP
    whole = rt(cv2.resize(bgr, LIGHT_SIZE, interpolation=cv2.INTER_AREA), 92)
    return image_tensor(whole), image_tensor(rt(np.ascontiguousarray(bgr[y0:y1, x0:x1]), 92))


def predict_switched(models, whole_x, crop_x, dist, crop_beyond_m: float = 20.0) -> list[str]:
    """Batched: class names for each frame, crop model where the map's light is beyond crop_beyond_m."""
    dev = next(models[0].parameters()).device
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pw = models[0](torch.stack(whole_x).to(dev)).argmax(1).cpu().numpy()
        pc = models[1](torch.stack(crop_x).to(dev)).argmax(1).cpu().numpy()
    for a, b, d in zip(pw, pc, dist):
        out.append(LIGHT_CLASSES[int(b if d > crop_beyond_m else a)])
    return out


def episode_frames(ep: Path):
    import cv2

    from perception.collect_data import decode_frame

    sc = ep / "tl_check.jsonl"
    side = {json.loads(x)["tick"]: json.loads(x) for x in sc.read_text().splitlines()} if sc.exists() else None
    rows = []
    for f in sorted(ep.glob("*.npz")):
        d = decode_frame(f.read_bytes())
        li, m = d["light"], d["meta"]
        img = cv2.imdecode(d["jpeg"], cv2.IMREAD_COLOR) if math.isfinite(li["dist"]) else None
        rows.append({"t": m["t"], "id": li["id"], "dist": li["dist"], "cls": light_class(li), "img": img,
                     "hero": (side or {}).get(m["tick"], {}).get("hero_tl_id")})
    keep = light_label_keep([r["id"] for r in rows], [r["hero"] for r in rows]) if side else np.ones(len(rows), bool)
    return rows, keep


def evaluate(episodes: list[Path], models, ns=N_SWEEP) -> dict:
    seqs = []
    for ep in episodes:
        rows, keep = episode_frames(ep)
        idx = [i for i, r in enumerate(rows) if r["img"] is not None]
        preds = ["none"] * len(rows)
        for s in range(0, len(idx), 64):
            chunk = idx[s:s + 64]
            ins = [light_inputs(rows[i]["img"]) for i in chunk]
            for i, p in zip(chunk, predict_switched(models, [a for a, _ in ins], [b for _, b in ins],
                                                    [rows[i]["dist"] for i in chunk])):
                preds[i] = p
        seqs.append(([r["id"] for r in rows], preds, [r["t"] for r in rows], [r["cls"] for r in rows],
                     [r["dist"] for r in rows], keep))
    out = {"episodes": len(episodes), "frames": sum(len(s[0]) for s in seqs)}

    def score(release_s):
        dang, stop_n, cost, go_n, dang_near = 0, 0, 0, 0, 0
        for lids, preds, ts, cls, dist, keep in seqs:
            if release_s is None:  # raw switched classifier, "none" = go (no logic)
                sm = ["stop" if p == "stop" else "go" for p in preds]
            else:
                sm = smooth_sequence(lids, preds, ts, release_s)
            for s_, c, d, k in zip(sm, cls, dist, keep):
                if not k or not math.isfinite(d):
                    continue
                if c == 0:
                    stop_n += 1
                    dang += s_ != "stop"
                    dang_near += (s_ != "stop") and d < 20
                elif c == 1:
                    go_n += 1
                    cost += s_ == "stop"
        return {"dangerous_stop_to_go": [dang, stop_n, round(100 * dang / max(stop_n, 1), 2)],
                "dangerous_within_20m": dang_near,
                "costly_go_to_stop": [cost, go_n, round(100 * cost / max(go_n, 1), 2)]}

    out["raw_switched"] = score(None)
    out["by_N"] = {n: {"release_s": (n - 1) * 0.5, **score((n - 1) * 0.5)} for n in ns}
    return out


def choose_n(by_n: dict) -> int:
    """Pre-fixed rule (D-053): the smallest N whose dangerous rate is within 0.5 points of the sweep's minimum."""
    best = min(v["dangerous_stop_to_go"][2] for v in by_n.values())
    return min(n for n, v in by_n.items() if v["dangerous_stop_to_go"][2] <= best + 0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["select", "test"], required=True)
    ap.add_argument("--whole", required=True)
    ap.add_argument("--crop", required=True)
    ap.add_argument("--n", type=int, default=None, help="test: the N chosen on the selection split")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.split == "select":
        index = json.loads((Path(a.cache) / "train" / "index.json").read_text())
        sel = selection_split(index, frac=0.1, seed=0)
        eps = sorted({str(Path(r["path"]).parent) for r, s in zip(index, sel) if s})
    else:
        index = json.loads((Path(a.cache) / "val" / "index.json").read_text())
        eps = sorted({str(Path(r["path"]).parent) for r in index})
    models = load_light_models(Path(a.whole), Path(a.crop), dev)
    rep = evaluate([Path(e) for e in eps], models, N_SWEEP if a.split == "select" else [a.n])  # C: chosen N only
    if a.split == "select":
        rep["chosen_N"] = choose_n(rep["by_N"])
    else:
        rep = {**rep, "N": a.n, "result": rep["by_N"][a.n]}
    rep["models"] = [a.whole, a.crop]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_N"}, indent=1))
    for n, v in rep["by_N"].items():
        print(n, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
