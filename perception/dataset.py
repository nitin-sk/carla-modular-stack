"""Learned-BEV dataset: frame selection (all D-051 filters), cache build, torch datasets (Phase 4 step 3, D-052).

Cache layout per split (<cache>/<split>/):
  feats.npy  (N, 7, 160, 96) float16   pillar features (perception/pillars.py)
  tgt.npy    (N, 2, 160, 96) uint8     visible vehicles / pedestrians (>= 5 LiDAR points)
  ign.npy    (N, 2, 160, 96) uint8     objects under the visibility threshold: masked out of the loss
  light.npz  cls (N,) int8 [stop, go, none], dist (N,) float32 [m to the stop line, inf for none]
  jpeg.npy + jpeg_off.npy              the narrow camera resized to 448 x 224 (light classifier input)
  objects.npy (N,) object arrays       all oracle objects (evaluation: recall vs ALL objects)
  index.json                           source frame path, source label, town, speed per row
Usage: python -m perception.dataset --out data/cache --workers 16
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bev.rasterize import GridSpec
from perception.collect_data import decode_frame
from perception.dataset_filters import ego_contact, implausible_speed, light_label_keep, object_targets
from perception.pillars import N_FEATURES, pillar_features

LIGHT_CLASSES = ("stop", "go", "none")
LIGHT_SIZE = (448, 224)  # (w, h): lights at 40-60 m are still a few pixels; ResNet-18's cost stays small
STANDSTILL_MPS, STANDSTILL_KEEP = 0.5, 10  # keep 1 in 10 standstill frames (deterministic, by path hash)
SPLITS = {"train": ["data/collect/A/seed0", "data/collect/A/seed1", "data/collect/B/seed0"],
          "val": ["data/collect/C/seed0"]}


def light_class(light: dict) -> int:
    """stop (red/yellow) = 0, go (green) = 1, none (no light on our route ahead, or off/unknown) = 2."""
    if light.get("id") is None:
        return 2
    return {"red": 0, "yellow": 0, "green": 1}.get(str(light.get("state")), 2)


def episode_group(path: str) -> str:
    """Hold-out unit for the selection split. Source A replays the same training route with seeds 0 and 1, so both
    seeds of a route form one group (otherwise a held-out route leaks through its other seed); B/C: one episode."""
    src = str(path).split("data/collect/")[-1].split("/")[0]
    ep = Path(path).parent.name
    m = re.match(r"(RouteScenario_\d+)_", ep) if src == "A" else None
    return f"{src}:{m.group(1) if m else ep}"


def selection_split(index: list[dict], frac: float = 0.1, seed: int = 0) -> np.ndarray:
    """Boolean mask over cache rows: True = selection (checkpoint/variant choice), False = training. Whole groups,
    ~frac of the groups in each (source, town) stratum (at least one where a stratum has >= 2 groups)."""
    strata: dict[tuple, set] = {}
    for r in index:
        strata.setdefault((r["source"], r["town"]), set()).add(episode_group(r["path"]))
    held: set = set()
    for key in sorted(strata):
        groups = sorted(strata[key])
        if len(groups) < 2:
            continue
        rng = np.random.default_rng([seed, zlib.crc32(repr(key).encode())])
        k = max(1, round(frac * len(groups)))
        held |= {groups[i] for i in rng.permutation(len(groups))[:k]}
    return np.array([episode_group(r["path"]) in held for r in index], bool)


def _source(root: str) -> str:
    return root.split("data/collect/")[-1].split("/")[0]


def _tick_limits(ep: Path) -> dict:
    f = ep.parent.parent / "ticks" / (ep.name + ".csv")
    if not f.exists():
        return {}
    with open(f) as fh:
        return {round(float(r["t"]), 2): (float(r["speed_limit"]) if r["speed_limit"] not in ("", "nan") else np.nan)
                for r in csv.DictReader(fh)}


def select_episode(ep: Path) -> tuple[list[Path], dict]:
    """Frames of one episode that pass every filter, in order: contact, implausible speed, light labels (source B:
    CARLA's hero light, propagated back over the approach), then 1 in 10 standstill frames."""
    files = sorted(ep.glob("*.npz"))
    rows = []
    for f in files:
        z = np.load(f)
        m, li = json.loads(str(z["meta"])), json.loads(str(z["light"]))
        rows.append((m["tick"], m["t"], m["speed"], li["id"], ego_contact(z["objects"])))
    sc = ep / "tl_check.jsonl"
    side = {json.loads(x)["tick"]: json.loads(x) for x in sc.read_text().splitlines()} if sc.exists() else None
    if side is not None:
        lim = np.array([side.get(r[0], {}).get("speed_limit") or np.nan for r in rows], float)
        keep_light = light_label_keep([r[3] for r in rows], [side.get(r[0], {}).get("hero_tl_id") for r in rows])
    else:
        tl = _tick_limits(ep)
        lim = np.array([tl.get(round(r[1], 2), np.nan) for r in rows], float)
        keep_light = np.ones(len(rows), bool)
    bad_speed = implausible_speed(np.array([r[2] for r in rows]), lim)
    stats = {"raw": len(rows), "contact": 0, "speed": 0, "light": 0, "standstill_dropped": 0}
    out = []
    for i, (f, r) in enumerate(zip(files, rows)):
        if r[4]:
            stats["contact"] += 1
        elif bad_speed[i]:
            stats["speed"] += 1
        elif not keep_light[i]:
            stats["light"] += 1
        elif r[2] < STANDSTILL_MPS and zlib.crc32(str(f).encode()) % STANDSTILL_KEEP != 0:
            stats["standstill_dropped"] += 1
        else:
            out.append(f)
    return out, stats


def _process(path: str):
    import cv2

    d = decode_frame(Path(path).read_bytes())
    spec = GridSpec()
    feats = pillar_features(d["lidar"], spec).astype(np.float16)
    tgt, ign = object_targets(d["objects"], spec)
    img = cv2.imdecode(d["jpeg"], cv2.IMREAD_COLOR)
    small = cv2.resize(img, LIGHT_SIZE, interpolation=cv2.INTER_AREA) if img is not None else \
        np.zeros((LIGHT_SIZE[1], LIGHT_SIZE[0], 3), np.uint8)
    _, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return (feats, tgt.astype(np.uint8), ign.astype(np.uint8), light_class(d["light"]), float(d["light"]["dist"]),
            jpg.ravel().tobytes(), d["objects"], d["meta"].get("town"), float(d["meta"]["speed"]))


def build_split(split: str, out: Path, workers: int) -> dict:
    sel, stats = [], {}
    for root in SPLITS[split]:
        st = {"raw": 0, "contact": 0, "speed": 0, "light": 0, "standstill_dropped": 0}
        eps = sorted({p.parent for p in Path(root).rglob("*.npz")})
        with Pool(workers) as pool:
            for files, s in pool.imap(select_episode, eps):
                sel += [(str(f), _source(root)) for f in files]
                for k in st:
                    st[k] += s[k]
        st["kept"] = st["raw"] - st["contact"] - st["speed"] - st["light"] - st["standstill_dropped"]
        stats[root] = st
    n = len(sel)
    d = out / split
    d.mkdir(parents=True, exist_ok=True)
    spec = GridSpec()
    from numpy.lib.format import open_memmap

    feats = open_memmap(d / "feats.npy", "w+", np.float16, (n, N_FEATURES, spec.height, spec.width))
    tgt = open_memmap(d / "tgt.npy", "w+", np.uint8, (n, 2, spec.height, spec.width))
    ign = open_memmap(d / "ign.npy", "w+", np.uint8, (n, 2, spec.height, spec.width))
    cls, dist, jpegs, objs, index = np.zeros(n, np.int8), np.zeros(n, np.float32), [], [], []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(_process, [p for p, _ in sel], chunksize=16)):
            feats[i], tgt[i], ign[i], cls[i], dist[i] = r[0], r[1], r[2], r[3], r[4]
            jpegs.append(r[5])
            objs.append(r[6])
            index.append({"path": sel[i][0], "source": sel[i][1], "town": r[7], "speed": r[8]})
    feats.flush()
    tgt.flush()
    ign.flush()
    off = np.cumsum([0] + [len(j) for j in jpegs]).astype(np.int64)
    np.save(d / "jpeg.npy", np.frombuffer(b"".join(jpegs), np.uint8))
    np.save(d / "jpeg_off.npy", off)
    np.savez(d / "light.npz", cls=cls, dist=dist)
    oa = np.empty(n, object)
    oa[:] = objs
    np.save(d / "objects.npy", oa, allow_pickle=True)
    (d / "index.json").write_text(json.dumps(index))
    return {"frames": n, "per_source": stats}


# ---- torch datasets -------------------------------------------------------------------------------------------------
class BEVDataset:
    """Pillar features -> (target, ignore). flip: mirror left/right (r -> -r) as augmentation; occupancy is
    mirror-symmetric even though traffic drives on the right."""

    def __init__(self, split_dir: Path, flip: bool = False, rows: np.ndarray | None = None):
        d = Path(split_dir)
        self.feats = np.load(d / "feats.npy", mmap_mode="r")
        self.tgt = np.load(d / "tgt.npy", mmap_mode="r")
        self.ign = np.load(d / "ign.npy", mmap_mode="r")
        self.flip = flip
        self.rows = np.arange(len(self.feats)) if rows is None else np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch

        i = int(self.rows[i])
        x, t, g = (np.asarray(a[i], np.float32) for a in (self.feats, self.tgt, self.ign))
        if self.flip and torch.rand(()) < 0.5:  # torch RNG: seeded per DataLoader worker (NumPy's is not)
            x, t, g = x[..., ::-1], t[..., ::-1], g[..., ::-1]
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (x, t, g))


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def image_tensor(bgr: np.ndarray):
    import torch

    x = (bgr[:, :, ::-1].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class LightDataset:
    """Narrow camera (448 x 224) -> light class. Train-time augmentation: brightness/contrast only (no flips or
    crops: the light's position in the image is part of which light is ours)."""

    def __init__(self, split_dir: Path, augment: bool = False):
        d = Path(split_dir)
        self.blob = np.load(d / "jpeg.npy", mmap_mode="r")
        self.off = np.load(d / "jpeg_off.npy")
        z = np.load(d / "light.npz")
        self.cls, self.dist = z["cls"], z["dist"]
        self.augment = augment

    def __len__(self):
        return len(self.cls)

    def image(self, i) -> np.ndarray:
        import cv2

        return cv2.imdecode(np.asarray(self.blob[self.off[i]:self.off[i + 1]]), cv2.IMREAD_COLOR)

    def __getitem__(self, i):
        import torch

        img = self.image(i)
        if self.augment:
            a, b = 0.7 + 0.6 * float(torch.rand(())), -25 + 50 * float(torch.rand(()))
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        return image_tensor(img), int(self.cls[i])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/cache")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--splits", default="val,train")
    a = ap.parse_args()
    out = Path(a.out)
    report = {}
    for s in a.splits.split(","):
        t0 = time.time()
        report[s] = build_split(s, out, a.workers)
        report[s]["build_s"] = round(time.time() - t0)
        print(s, json.dumps(report[s]), flush=True)
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
