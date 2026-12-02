# TensorRT (Phase 5, B5)

## Intuition
PyTorch runs a network as many small steps chosen while it runs: launch a conv kernel, write the result to GPU
memory, launch the BatchNorm kernel, read it back, launch the ReLU, and so on. TensorRT is a **compiler** for a fixed
network on a fixed GPU. Ahead of time it:
- **fuses** layers (conv + BN + ReLU become one kernel, so no intermediate round trips to memory);
- **chooses kernels** by timing several implementations on this exact GPU (the "build" step);
- runs in **lower precision** (FP16 here), which halves memory traffic and uses the tensor cores.

The result is a serialized **engine**: valid only for this TensorRT version and GPU architecture (sm_120 here).

Analogy: an interpreter vs a compiled binary. Same program, same answers (almost), much less overhead per call.

## The math
**FP16 vs BF16.** Both are 16 bits.
- FP16: 5 exponent bits, 10 mantissa bits. Max ≈ 65,504; precise but short range.
- BF16: 8 exponent bits (same range as FP32, max ≈ 3.4e38), 7 mantissa bits. Coarse but rarely overflows.

B4 ran under BF16 autocast, which also keeps BatchNorm in FP32. TensorRT 11 runs FP16. So a value that's harmless in
BF16 can become `inf` in FP16.

**BatchNorm folding.** In eval mode, BN is an affine map per channel *c*:
`y = γ_c (x − μ_c) / √(σ²_c + ε) + β_c = s_c · x + (β_c − s_c μ_c)`, with `s_c = γ_c / √(σ²_c + ε)`.
After a conv `x = W * u` (no bias), the pair is one conv with weights `s_c W_c` and bias `β_c − s_c μ_c`.
**Where you fold matters.** In FP32, `σ² = 1.9e5` gives `s ≈ 0.002`, which is fine. Cast to FP16 first, and
`σ² = 1.9e5 → inf`, so `s = 0`: the channel is dead.

**Latency statistics.** Warm (after 50 calls, so lazy initialisation and autotuning are excluded), batch 1,
`torch.cuda.synchronize()` after each call; report p50 and p95, because the tail is what breaks a 50 ms tick budget.

## Worked example (what we measured)
```
 PillarUNet ped_b, 1×7×160×96 input, warm, batch 1 (no CARLA)          p50      p95
   PyTorch, bf16 autocast (B4)                                         1.10 ms  1.13 ms
   TensorRT FP16 (B5)                                                  0.25 ms  0.26 ms   ≈ 4.4× faster

 But per tick next to CARLA (B4 dev seed 0, all ticks), BEV p50 ≈ 17 ms:
   map layer ~8 ms | pillars ~1.6 | U-Net ~1.9 | tracker ~1.7 | lights ~3 (incl. JPEG + preprocessing)
 → removing ~1.7 ms of network time can save at most ~10 % of the BEV time.
```
Closed loop, next to CARLA (held-out 200, all ticks after the first, p50 / p95 ms, B4 → B5; D-057):
```
 U-Net       1.92 / 3.66  →  0.73 / 3.23
 BEV        18.07 / 27.00 → 16.90 / 25.09
 whole tick 31.93 / 53.25 → 30.90 / 52.17      (map layer 8.9 ms, unchanged)
 Driving Score 51.78 → 51.90, paired ΔDS +0.11 [−1.63, +1.84] → "B5 ≈ B4" under the ±3 rule
```
Next to CARLA the U-Net p95 is 3.2 ms (vs 0.26 ms alone): GPU contention with the renderer. The p95 tail is
mostly CPU work (JPEG decode, preprocessing, map), which TensorRT doesn't touch.

Light latency is the clearest example (D-057). `lat_light_ms` p50 2.92 → 2.86 ms on dev because 85 % of ticks
have no light in range and run no network at all. On a light tick (~11 ms closed loop) the offline breakdown is:
```
 q90 JPEG round trip (960×480) 1.67 | resize 0.49 | q92 round trips 1.58 | image_tensor ×2 2.10   = 5.3 ms preprocessing
 network: PyTorch 1.07 → TensorRT 0.27 ms                                                         (~10 % of the tick)
```

## How it maps to our code
- `perception/export_trt.py`: `fold_batchnorm`, `HalfIO`, `export_onnx`, `build_engine` (writes `results/phase5/engines/`)
- `perception/trt_runtime.py`: `TRTModule`, a torch-module drop-in (own CUDA stream, torch-owned buffers)
- `perception/parity_trt.py`: IoU and light parity on split C, rules fixed in advance
- `perception/bench_trt.py`: warm batch-1 latency, PyTorch vs TensorRT
- `bev/learned_trt.py`: `LearnedTRTBEV`, B4's provider with only the networks swapped; `configs/b5.yaml`
- `eval/b5_report.py`: the B5 ≈ B4 rule and the per-module latency next to CARLA
- `tests/test_trt.py`: folding equivalence, the FP16 overflow regression, engine vs torch

## Common pitfalls (ones we hit)
- **FP16 overflow in stored statistics, not activations.** Activations peaked at about 4,400 (fine); a BN running
  variance of 1.9e5 wasn't. The symptom was IoU 0.81 → 0.73 (vehicles) and 0.34 → 0.15 (pedestrians). Diagnosis:
  pure PyTorch FP16 reproduced the TensorRT numbers exactly, so the engine was faithful and the precision was the
  problem. Fix: fold in FP32, then cast.
- **TensorRT 11 has no FP16 flag.** Networks are strongly typed: the ONNX graph decides the precision.
- **The default CUDA stream** makes TensorRT add synchronisations (its own warning). Use a dedicated stream and order
  it against torch's.
- **Debugging hooks and in-place ops.** A forward hook that keeps a reference to a BN output sees it after an
  in-place ReLU has changed it. That made the very first layer look broken in our layer-by-layer comparison.
- **Speeding up the wrong thing.** Profile the whole tick first. The networks were about 2–3 ms of a 17 ms BEV step.
- Engines are tied to the TensorRT version and GPU. Rebuild after upgrading either; the manifest records both.

## Explain it in 60 seconds
"TensorRT compiles a trained network for one GPU: it fuses layers, times kernels and runs in FP16. I exported our
LiDAR U-Net and two traffic-light classifiers to ONNX and built FP16 engines. The first engine quietly lost half the
pedestrian IoU. The cause was a BatchNorm variance of 190,000, which overflows FP16's 65,504 and zeroes 235 channels.
Folding BatchNorm into the convolutions in FP32 before the cast fixed it, and parity on the held-out town came back
to within 0.0002 IoU and 99.9 % light agreement. The networks got about 4× faster. But the tick profile showed they
were only a small part of perception time: the map rasteriser dominates. So the honest result is that TensorRT
helps, the bigger win would come from somewhere else, and you only find that out by measuring the whole loop."
