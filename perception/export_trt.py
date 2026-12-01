"""Export the B4 models to ONNX and build TensorRT FP16 engines (Phase 5, D-056).

  python -m perception.export_trt --out results/phase5/engines

Models (the frozen B4 checkpoints, bev/learned.py LearnedBEVConfig):
  unet        results/phase4/ped_b/best.pt          input (B, 7, 160, 96)  pillar features
  light       results/phase4/light_v1/best.pt       input (B, 3, 224, 448) whole narrow-camera frame
  light_crop  results/phase4/light_crop_v1/best.pt  input (B, 3, 240, 480) upper-centre crop

FP16 in TensorRT 11: the builder no longer has an FP16 flag; networks are strongly typed, so the precision is the
ONNX graph's own. Each model is wrapped as  x(fp32) -> cast fp16 -> model in fp16 -> cast fp32,  so callers keep
float32 in and out. Batch is dynamic (1..64) for the offline parity check; the profile is optimised for batch 1,
the closed-loop case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import tensorrt as trt
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from perception.model import LightNet, PillarUNet

REPO = Path(__file__).resolve().parent.parent
MODELS = {
    "unet": (PillarUNet, {}, "results/phase4/ped_b/best.pt", (7, 160, 96)),
    "light": (LightNet, {"pretrained": False}, "results/phase4/light_v1/best.pt", (3, 224, 448)),
    "light_crop": (LightNet, {"pretrained": False}, "results/phase4/light_crop_v1/best.pt", (3, 240, 480)),
}
MAX_BATCH = 64


def fold_batchnorm(m: nn.Module) -> nn.Module:
    """Fold every Conv2d -> BatchNorm2d pair inside an nn.Sequential into one conv, in fp32, BEFORE the fp16 cast.

    Why: ped_b's bottleneck decoder BN (dec.0.1) has running variances up to 1.9e5. Cast to fp16 they overflow to
    inf (max 65504), scale = w / sqrt(var + eps) becomes 0 and 235 channels die: vehicle IoU 0.81 -> 0.73,
    pedestrian 0.34 -> 0.15 on C (D-056). TensorRT folds BN too, but from the already-cast fp16 values. Folded in
    fp32 the per-channel scales are <= 1.6 and identical in math to the unfolded model.
    """
    for name, child in m.named_children():
        if isinstance(child, nn.Sequential):
            mods = list(child)
            out, i = [], 0
            while i < len(mods):
                if i + 1 < len(mods) and isinstance(mods[i], nn.Conv2d) and isinstance(mods[i + 1], nn.BatchNorm2d):
                    out.append(fuse_conv_bn_eval(mods[i], mods[i + 1]))
                    i += 2
                else:
                    out.append(fold_batchnorm(mods[i]))
                    i += 1
            setattr(m, name, nn.Sequential(*out))
        else:
            fold_batchnorm(child)
    return m


class HalfIO(nn.Module):
    """fp32 in/out, fp16 inside: the strongly typed graph TensorRT 11 builds as FP16."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m.half()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x.half()).float()


def export_onnx(name: str, path: Path) -> None:
    cls, kw, ckpt, shape = MODELS[name]
    m = cls(**kw)
    m.load_state_dict(torch.load(REPO / ckpt, map_location="cpu"))
    w = HalfIO(fold_batchnorm(m.eval())).eval().cuda()
    x = torch.zeros(2, *shape, device="cuda")
    torch.onnx.export(w, (x,), str(path), input_names=["x"], output_names=["y"], opset_version=18,
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)


def build_engine(onnx_path: Path, engine_path: Path, shape: tuple[int, ...]) -> float:
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GiB: must fit next to CARLA (~9 GB)
    prof = builder.create_optimization_profile()
    prof.set_shape("x", (1, *shape), (1, *shape), (MAX_BATCH, *shape))
    cfg.add_optimization_profile(prof)
    t0 = time.time()
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError(f"engine build failed for {onnx_path}")
    engine_path.write_bytes(bytes(plan))
    return time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase5/engines")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"tensorrt": trt.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                "precision": "fp16 (strongly typed graph, fp32 IO; Conv+BN folded in fp32 before the cast)", "max_batch": MAX_BATCH, "models": {}}
    for name, (_, _, ckpt, shape) in MODELS.items():
        onnx_p, eng_p = out / f"{name}.onnx", out / f"{name}.engine"
        export_onnx(name, onnx_p)
        secs = build_engine(onnx_p, eng_p, shape)
        manifest["models"][name] = {
            "checkpoint": ckpt, "checkpoint_sha256": hashlib.sha256((REPO / ckpt).read_bytes()).hexdigest()[:16],
            "input": [-1, *shape], "onnx_mb": round(onnx_p.stat().st_size / 2**20, 1),
            "engine_mb": round(eng_p.stat().st_size / 2**20, 1), "build_s": round(secs, 1)}
        print(name, manifest["models"][name], flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
