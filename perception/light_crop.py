"""Light-classifier input variant (D-052, run only if far-range stop accuracy is clearly worse): a crop of the
upper centre of the full-resolution narrow camera instead of the whole frame resized.

Whole frame: 960 x 480 -> 448 x 224, i.e. 0.47 px per original px. Crop: x 240-720, y 0-240 of the original
(480 x 240, 1.0 px per px), so a light at 50 m is ~2x larger. The crop covers about ±15° horizontally and 0 to +16°
above the camera axis: a light 40 m ahead and 8 m to the side is at 11°; very close lights (< ~15 m) can leave it.

Writes <out>/<split>/{jpeg.npy, jpeg_off.npy, light.npz} in the same layout as perception/dataset.py, so
`python -m perception.train --task light --cache <out>` trains on it unchanged.
  python -m perception.light_crop --cache data/cache --out data/cache_lightcrop
"""

from __future__ import annotations

import argparse
import json
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CROP = (240, 720, 0, 240)  # x0, x1, y0, y1 in the 960 x 480 original


def crop_jpeg(path: str) -> bytes:
    import cv2

    from perception.collect_data import decode_frame

    img = cv2.imdecode(decode_frame(Path(path).read_bytes())["jpeg"], cv2.IMREAD_COLOR)
    x0, x1, y0, y1 = CROP
    c = img[y0:y1, x0:x1] if img is not None else np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel().tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="data/cache_lightcrop")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for split in ("val", "train"):
        src, dst = Path(a.cache) / split, Path(a.out) / split
        dst.mkdir(parents=True, exist_ok=True)
        paths = [r["path"] for r in json.loads((src / "index.json").read_text())]
        with Pool(a.workers) as pool:
            jpegs = pool.map(crop_jpeg, paths, chunksize=32)
        np.save(dst / "jpeg.npy", np.frombuffer(b"".join(jpegs), np.uint8))
        np.save(dst / "jpeg_off.npy", np.cumsum([0] + [len(j) for j in jpegs]).astype(np.int64))
        shutil.copy(src / "light.npz", dst / "light.npz")
        print(split, len(jpegs), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
