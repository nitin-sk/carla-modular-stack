"""Sanity check of collected Phase 4 frames (D-051): LiDAR alignment, light-label agreement, sizes; renders a few
frames (LiDAR points over the oracle object boxes, next to the narrow-camera image) for a visual check.

Usage: python scripts/diag/check_frames.py <frames_root> [--render 3] [--out <dir>]
  <frames_root> holds <episode>/<tick>.npz (and, for source B, <episode>/tl_check.jsonl).
"""

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception.collect_data import decode_frame

BANDS = ((0, 10), (10, 20), (20, 40), (40, 80))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--render", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.root}/**/*.npz", recursive=True))
    if not files:
        print("no frames")
        return 1
    pts = {0: [], 1: []}
    speeds, sizes, agree, n_hero, route_only = [], [], 0, 0, 0
    sidecars = {}
    for f in files:
        ep = Path(f).parent
        if ep not in sidecars:
            sc = ep / "tl_check.jsonl"
            sidecars[ep] = {json.loads(x)["tick"]: json.loads(x) for x in sc.read_text().splitlines()} \
                if sc.exists() else None
        b = Path(f).read_bytes()
        sizes.append(len(b))
        d = decode_frame(b)
        speeds.append(d["meta"]["speed"])
        for o in d["objects"]:
            if int(o["kind"]) in pts:
                pts[int(o["kind"])].append((math.hypot(o["f"], o["r"]), int(o["n_points"])))
        sc = sidecars[ep]
        if sc is not None and d["meta"]["tick"] in sc:
            h = sc[d["meta"]["tick"]]
            if h["hero_tl_id"] is not None:
                n_hero += 1
                agree += int(h["hero_tl_id"] == d["light"]["id"])
            elif d["light"]["id"] is not None:
                route_only += 1
    sp = np.array(speeds)
    print(f"frames {len(files)}, {np.mean(sizes) / 1e6:.3f} MB/frame, standstill (< 0.5 m/s) {100 * np.mean(sp < 0.5):.0f} %")
    for k, name in ((0, "vehicles"), (1, "pedestrians")):
        p = np.array(pts[k]) if pts[k] else np.zeros((0, 2))
        for lo, hi in BANDS:
            b = p[(p[:, 0] >= lo) & (p[:, 0] < hi)] if len(p) else p
            if len(b):
                print(f"  {name} {lo}-{hi} m: n={len(b)} points p10/p50/p90 {np.percentile(b[:, 1], 10):.0f}/"
                      f"{np.median(b[:, 1]):.0f}/{np.percentile(b[:, 1], 90):.0f}, < 5 points "
                      f"{100 * np.mean(b[:, 1] < 5):.0f} %")
    if any(v is not None for v in sidecars.values()):
        print(f"  light cross-check: hero light present in {n_hero} frames, route label agrees in {agree} "
              f"({100 * agree / max(n_hero, 1):.1f} %); route label set but hero light none: {route_only}")
    if a.render:
        _render(files, a.render, Path(a.out or a.root) / "_check")
    return 0


def _render(files, n, out: Path) -> None:
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    # frames with the most nearby vehicles are the most informative
    scored = []
    for f in files[:: max(len(files) // 200, 1)]:
        d = decode_frame(Path(f).read_bytes())
        near = sum(1 for o in d["objects"] if int(o["kind"]) == 0 and math.hypot(o["f"], o["r"]) < 30)
        scored.append((near, f))
    for _, f in sorted(scored, reverse=True)[:n]:
        d = decode_frame(Path(f).read_bytes())
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.6]})
        L = d["lidar"]
        keep = (L[:, 2] > 0.2) & (np.abs(L[:, 1]) < 24) & (L[:, 0] > -16) & (L[:, 0] < 64)
        ax.scatter(L[keep, 1], L[keep, 0], s=0.3, c=L[keep, 2], cmap="viridis", vmin=0, vmax=3)
        for o in d["objects"]:
            c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
            hl, hw = o["length"] / 2, o["width"] / 2
            cr = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw], [hl, hw]])
            fr = np.column_stack([o["f"] + c * cr[:, 0] - s * cr[:, 1], o["r"] + s * cr[:, 0] + c * cr[:, 1]])
            col = {0: "r", 1: "m"}.get(int(o["kind"]), "orange")
            ax.plot(fr[:, 1], fr[:, 0], col, lw=1)
            if -24 < o["r"] < 24 and -16 < o["f"] < 64:
                ax.text(o["r"], o["f"], str(int(o["n_points"])), fontsize=6, color=col, clip_on=True)
        ax.plot([0], [0], "k^")
        ax.set_xlim(-24, 24)
        ax.set_ylim(-16, 64)
        ax.set_aspect("equal")
        ax.set_xlabel("right [m]")
        ax.set_ylabel("forward [m]")
        ax.set_title(f"LiDAR z > 0.2 m + oracle boxes (label = points)  v={d['meta']['speed']:.1f} m/s")
        img = cv2.imdecode(d["jpeg"], cv2.IMREAD_COLOR)
        if img is not None:
            ax2.imshow(img[:, :, ::-1])
        ax2.set_title(f"narrow camera; route light: {d['light']['state']} @ {d['light']['dist']:.0f} m")
        ax2.axis("off")
        p = out / (Path(f).parent.name + "_" + Path(f).stem + ".png")
        fig.tight_layout()
        fig.savefig(p, dpi=90)
        plt.close(fig)
        print(f"  rendered {p}")


if __name__ == "__main__":
    sys.exit(main())
