"""TensorRT engine as a drop-in torch module (Phase 5, D-056).

TRTModule(engine_path)(x) behaves like the PyTorch model it was built from: float32 CUDA tensor in, float32 CUDA
tensor out, ordered with the current torch stream. So bev/learned.py's code path (sigmoid, threshold, argmax) is reused
unchanged, and B4 -> B5 changes only what computes the logits.

Why the buffers are torch tensors: TensorRT only needs device pointers. Using torch's allocator and stream avoids a
second CUDA library (pycuda) and an extra host round trip; execution runs on its own stream, ordered
with torch's current stream both ways, so a following .cpu() or .item() waits for it, exactly as with the torch model.
"""

from __future__ import annotations

from pathlib import Path

import tensorrt as trt
import torch
from torch import nn

_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTModule(nn.Module):
    def __init__(self, engine_path: str | Path, device: torch.device | None = None):
        super().__init__()
        self.device = device or torch.device("cuda")
        # Callers like perception.eval_light_logic.predict_switched find the device via parameters(): one empty one.
        self._dev_anchor = nn.Parameter(torch.empty(0, device=self.device), requires_grad=False)
        self.runtime = trt.Runtime(_LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {engine_path} (TensorRT version or GPU mismatch?)")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        # Own stream: on the legacy default stream TensorRT adds cudaStreamSynchronize calls (its own warning).
        # Ordering with torch is kept by making each stream wait on the other.
        self.stream = torch.cuda.Stream(self.device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device, torch.float32).contiguous()
        self.context.set_input_shape(self.inp, tuple(x.shape))
        y = torch.empty(tuple(self.context.get_tensor_shape(self.out)), dtype=torch.float32, device=self.device)
        self.context.set_tensor_address(self.inp, x.data_ptr())
        self.context.set_tensor_address(self.out, y.data_ptr())
        cur = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(cur)  # x is ready
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        cur.wait_stream(self.stream)  # y is ready before torch uses it
        x.record_stream(self.stream)
        y.record_stream(self.stream)
        return y
