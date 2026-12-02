"""B5 BEV provider: B4's LearnedBEV with the networks run by TensorRT FP16 engines (Phase 5, D-056).

Everything else is inherited unchanged from bev/learned.py (frozen at 0353a74): pillars, threshold, detections,
tracker, lane paths, light selection, smoother, JPEG round trip, debug fields. Only self.unet and self.light are
swapped for TRTModule objects that take and return the same float32 tensors, so B4 -> B5 changes only the
inference engine. The engines are built by perception/export_trt.py (Conv+BN folded in fp32, then fp16).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from bev.learned import LearnedBEV, LearnedBEVConfig
from perception.trt_runtime import TRTModule


@dataclass
class LearnedTRTBEVConfig(LearnedBEVConfig):
    engine_dir: str = "results/phase5/engines"  # unet.engine, light.engine, light_crop.engine + manifest.json


class LearnedTRTBEV(LearnedBEV):
    def __init__(self, cfg: LearnedTRTBEVConfig | None = None, spec=None):
        cfg = cfg or LearnedTRTBEVConfig()
        super().__init__(cfg, spec)  # loads the torch models too (frozen code); released right below
        d = Path(cfg.engine_dir)
        d = d if d.is_absolute() else Path(__file__).resolve().parent.parent / d
        del self.unet, self.light
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.unet = TRTModule(d / "unet.engine", self.dev)
        self.light = [TRTModule(d / "light.engine", self.dev), TRTModule(d / "light_crop.engine", self.dev)]
        # TensorRT memory is outside torch's allocator: weights + activation scratch, for the run summary.
        self.trt_device_mib = round(sum(m.engine.device_memory_size_v2 for m in (self.unet, *self.light)) / 2**20, 1)
