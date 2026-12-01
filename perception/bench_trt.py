"""Warm, batch-1 latency: PyTorch bf16 autocast (B4) vs TensorRT FP16 (B5) (Phase 5, D-056).

Timed as bev/learned.py uses each model (that is what lat_unet_ms / lat_light_ms measure in the tick logs):
  unet        pillars on GPU -> logits -> sigmoid -> .cpu().numpy()   (the copy waits for the GPU)
  light(s)    image on GPU -> logits -> argmax -> .item()
Inputs are real split-C frames (cycled), 50 warm-up calls, then N timed calls, CUDA-synchronised.

  python -m perception.bench_trt --label no_carla --out results/phase5/latency_no_carla.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from perception.dataset import BEVDataset, LightDataset
from perception.export_trt import MODELS
from perception.parity_trt import torch_model
from perception.trt_runtime import TRTModule


def time_calls(fn, inputs, n: int, warm: int = 50) -> list[float]:
    for i in range(warm):
        fn(inputs[i % len(inputs)])
    torch.cuda.synchronize()
    out = []
    for i in range(n):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def stats(v) -> dict:
    v = np.asarray(v)
    return {"p50": round(float(np.percentile(v, 50)), 3), "p95": round(float(np.percentile(v, 95)), 3),
            "max": round(float(v.max()), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="results/phase5/engines")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    bev = BEVDataset("data/cache/val")
    pil = [torch.from_numpy(np.asarray(bev.feats[i], np.float32))[None].to(dev) for i in range(0, 2000, 10)]
    imgs = {"light": LightDataset("data/cache/val"), "light_crop": LightDataset("data/cache_lightcrop/val")}
    imgs = {k: [ds[i][0][None].to(dev) for i in range(0, 2000, 10)] for k, ds in imgs.items()}
    inputs = {"unet": pil, **imgs}
    rep = {"label": a.label, "gpu_used_mib_before": subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=False, capture_output=True,
        text=True).stdout.strip(), "models": {}}
    for name in MODELS:
        pt, rt = torch_model(name, dev), TRTModule(Path(a.engines) / f"{name}.engine", dev)

        def run(m, x, amp, name=name):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                y = m(x).float()
            return torch.sigmoid(y).cpu().numpy() if name == "unet" else int(y.argmax(1).item())

        rep["models"][name] = {"torch_bf16": stats(time_calls(lambda x, m=pt: run(m, x, True), inputs[name], a.n)),
                               "trt_fp16": stats(time_calls(lambda x, m=rt: run(m, x, False), inputs[name], a.n))}
        print(name, rep["models"][name], flush=True)
        del pt, rt
        torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
