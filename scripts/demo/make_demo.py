"""Compose the ~60 s demo video (Phase 6) from a scratch rerun of three routes with the final stack (B5).

Inputs (all under results/scratch/demo/, from configs/demo/b5_demo.yaml + scripts/demo/render_camera.sh):
  run/seed0/part01/ticks/*_bev.mp4   learned BEV + candidate trajectories, one frame per agent tick (bev/viz.py)
  grids/RouteScenario_<id>_<tick>.npz  learned + oracle grids and ego pose per tick (bev.params.dump_dir)
  cam/<id>/NNNNN.jpg + frames.json      chase-camera frames from the recorder replay, with the hero's position

Camera and BEV clocks differ (recorder time vs agent time), so the offset is found by matching the hero's position
in both. Layout per frame: camera | oracle BEV (simulator truth, logging only) | learned BEV (what the car drives on).
Captions quote the REPORTED results (results/b5_*, results/b3_*), not the scratch reruns.

  python scripts/demo/make_demo.py --out docs/media/demo.mp4
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bev.channels import CHANNELS
from bev.rasterize import GridSpec
from bev.viz import render

D = Path("results/scratch/demo")
FPS, DT = 20, 0.05
W, H = 1728, 780
CAM_W, CAM_H, PANEL_W, PANEL_H, TOP = 960, 540, 384, 640, 34
FONT = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
FONT_B = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")

SEGMENTS = [
    {"route": "17749", "t0": 30.0, "t1": 47.0, "speed": 1.0,
     "title": "1/3  Success: pedestrian steps out (route 17749, Town12, DynamicObjectCrossing)",
     "text": ["The learned BEV picks up the pedestrian (magenta); the planner stops and waits, then continues.",
              "Reported B5 held-out result for this route: Completed, DS 100."]},
    {"route": "18490", "t0": 6.0, "t1": 22.5, "speed": 1.0,
     "title": "2/3  Failure: construction props (route 18490, Town12, ConstructionObstacle)",
     "text": ["The props are in the oracle BEV (middle) but not in the learned BEV (right): they were never a",
              "training class. B5 drives on and hits a traffic-warning sign.",
              "Reported: B5 DS 21.5; B3 (oracle BEV) stalls in front of the props, DS 27.1.",
              "Over all 22 construction routes, B4 − B3 ΔDS = −6.25 [−10.57, −1.41]:",
              "the largest single perception loss."]},
    {"route": "26370", "t0": 18.0, "t1": 36.0, "speed": 2.0,
     "title": "3/3  Known planner limit: close-quarters deadlock (route 26370, Town15)",
     "text": ["VehicleOpensDoorTwoWays: the car stops at close quarters, no lattice candidate passes the",
              "collision check and the planner never uses the oncoming lane, so it waits out the time limit",
              "(another ~170 s). Shown at 2× speed. Reported: B5 dev seed 0 DS 40.6.",
              "Planner stalls, not perception, cost the most DS in every run (B1–B5)."]},
]
TITLE = ["carla-modular-stack: a modular driving stack on Bench2Drive (CARLA 0.9.15)",
         "Final stack (B5): learned LiDAR BEV + camera lights on TensorRT → Frenet lattice planner",
         "→ TTC safety layer → pure pursuit + PID",
         "PRIVILEGED inputs: exact ego pose, dense route, speed limit, HD map",
         "Clips are scratch re-runs of reported routes; scores in captions are the reported runs."]
END_HEAD = "Held-out 200 routes (bench2drive_0.0.4_val.xml, seed 0, PRIVILEGED)"
END_ROWS = [("", "DS", "paired ΔDS [95 % CI]", "collisions/km"),
            ("B3 oracle BEV", "50.76", "", "0.75"),
            ("B4 learned BEV", "51.78", "+1.03 [−1.74, +3.92] vs B3", "2.31 (1.11 w/o props)"),
            ("B5 learned, TensorRT", "51.90", "+0.11 [−1.63, +1.84] vs B4", "2.13 (1.10 w/o props)")]
END_FOOT = "No detectable DS gap; the cost is collisions: untrained props and late merge prediction."


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def text_canvas(lines, sizes=None) -> np.ndarray:
    img = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(img)
    y = 230
    for i, line in enumerate(lines):
        s = (sizes or {}).get(i, 26)
        d.text((80, y), line, font=font(s, bold=i == 0), fill=(240, 239, 236))
        y += int(s * 1.7)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def end_canvas() -> np.ndarray:
    img = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(img)
    d.text((80, 220), END_HEAD, font=font(28, True), fill=(240, 239, 236))
    cols = (80, 470, 640, 1100)
    for r, row in enumerate(END_ROWS):
        for x, cell in zip(cols, row, strict=True):
            d.text((x, 290 + 46 * r), cell, font=font(24, r == 0), fill=(240, 239, 236) if r else (195, 194, 183))
    d.text((80, 290 + 46 * len(END_ROWS) + 30), END_FOOT, font=font(24), fill=(240, 239, 236))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def load_grids(rid):
    fs = sorted(glob.glob(str(D / f"grids/RouteScenario_{rid}_*.npz")))
    return fs, np.array([np.load(f)["pose"] for f in fs])


def offset(cam, pose) -> float:
    """agent_t = cam_t + δ: δ minimising the mean hero-position mismatch over the camera window."""
    ct = np.array([c["t"] for c in cam])
    cxy = np.array([[c["x"], c["y"]] for c in cam])
    best = (1e9, 0.0)
    for dl in np.arange(-15, 15, DT):
        k = np.round((ct + dl) / DT).astype(int) - 1
        ok = (k >= 0) & (k < len(pose))
        if ok.sum() < len(ct) // 2:
            continue
        e = np.hypot(*(pose[k[ok], :2] - cxy[ok]).T).mean()
        best = min(best, (e, dl))
    print(f"  offset {best[1]:+.2f} s, mean position error {best[0]:.2f} m")
    return best[1]


def frame(cam_img, oracle_img, learned_img, title, text, t, speed) -> np.ndarray:
    canvas = np.full((H, W, 3), 18, np.uint8)
    canvas[TOP:TOP + CAM_H, :CAM_W] = cv2.resize(cam_img, (CAM_W, CAM_H))
    for j, p in enumerate((oracle_img, learned_img)):
        x = CAM_W + j * PANEL_W
        canvas[TOP:TOP + PANEL_H, x:x + PANEL_W] = cv2.resize(p, (PANEL_W, PANEL_H), interpolation=cv2.INTER_NEAREST)
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.text((10, 6), title, font=font(20, True), fill=(240, 239, 236))
    d.text((CAM_W + 8, TOP + PANEL_H + 6), "oracle BEV (simulator truth, logged only)", font=font(14), fill=(195, 194, 183))
    d.text((CAM_W + PANEL_W + 8, TOP + PANEL_H + 6), "learned BEV (drives the car) + candidates",
           font=font(14), fill=(195, 194, 183))
    d.text((CAM_W + 8, TOP + PANEL_H + 28), "orange vehicles/props · magenta pedestrians · green chosen path",
           font=font(13), fill=(195, 194, 183))
    for i, line in enumerate(text):
        d.text((12, TOP + CAM_H + 12 + 30 * i), line, font=font(19), fill=(240, 239, 236))
    d.text((12, H - 28), f"t = {t:5.1f} s   ×{speed:g}", font=font(15), fill=(195, 194, 183))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def segment(seg, spec, writer):
    rid = seg["route"]
    cam = json.loads((D / f"cam/{rid}/frames.json").read_text())
    fs, pose = load_grids(rid)
    dl = offset(cam, pose)
    mp4 = glob.glob(str(D / f"run/seed0/part*/ticks/RouteScenario_{rid}_*_bev.mp4"))[0]
    vid = cv2.VideoCapture(mp4)
    t0 = cam[0]["t"]
    step = round(seg["speed"])
    for k in range(int(seg["t0"] / DT) - 1, int(seg["t1"] / DT) - 1, step):
        ci = round(((k + 1) * DT - dl - t0) / DT)
        if not (0 <= ci < len(cam)) or k >= len(fs):
            continue
        vid.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, learned = vid.read()
        if not ok:
            continue
        z = np.load(fs[k])
        oracle = render(z["oracle"], CHANNELS, spec, ego_pose=tuple(z["pose"][:3]))
        writer.write(frame(cv2.imread(str(D / f"cam/{rid}/{ci:05d}.jpg")), oracle, learned, seg["title"], seg["text"],
                           (k + 1) * DT, seg["speed"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/media/demo.mp4")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    spec = GridSpec()
    for _ in range(int(4.5 * FPS)):
        w.write(text_canvas(TITLE, {0: 30}))
    for seg in SEGMENTS:
        print(seg["route"], flush=True)
        segment(seg, spec, w)
    for _ in range(int(6 * FPS)):
        w.write(end_canvas())
    w.release()
    n = cv2.VideoCapture(a.out).get(cv2.CAP_PROP_FRAME_COUNT)
    print(f"wrote {a.out}: {n / FPS:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
