# System Report (Phase 0)

Audit date: 2026-11-23. All commands are read-only, and the raw output is summarised below.
Status key: ✅ pass · ⚠️ pass with caveat or workaround · ❌ fail · ⏳ not yet checked

## Summary table

| # | Check | Command | Result | Status |
|---|---|---|---|---|
| 1 | OS | `cat /etc/os-release` | Ubuntu 24.04.5 LTS | ✅ |
| 2 | Kernel | `uname -r` | 7.0.0-43-generic | ⚠️ very new; NVIDIA module builds and loads fine (see #4) |
| 3 | GPU / VRAM | `nvidia-smi` | RTX 5070 Ti Laptop, compute cap 12.0 (sm_120), **12 GB VRAM** (12227 MiB) | ⚠️ **12 GB, not 16 GB** as the original plan assumed |
| 4 | Driver | `nvidia-smi`, `/proc/driver/nvidia/version` | 595.99.02, **open** kernel module (`nvidia-driver-595-open`), CUDA 13.2 driver API | ✅ meets Blackwell's need for 570+; CARLA stability untested (pitfall #1) |
| 5 | Hybrid graphics | `lspci`, `prime-select query` | Intel Arrow Lake iGPU + NVIDIA dGPU; PRIME profile = `nvidia` | ✅ |
| 6 | Display session | `$XDG_SESSION_TYPE` | **Wayland** (with Xwayland on `:1`) | ⚠️ CARLA's window runs via Xwayland; we'll mostly run `-RenderOffScreen` anyway |
| 7 | Which GPU renders GL | `glxinfo -B` | desktop default: Mesa Intel (normal on Wayland hybrid). With PRIME offload (`__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia`): NVIDIA RTX 5070 Ti, OpenGL 4.6.0 NVIDIA 595.99.02 | ✅ |
| 8 | Vulkan devices | `vulkaninfo --summary` | device order: **0 = Intel iGPU**, 1 = NVIDIA RTX (discrete), 2 = llvmpipe (CPU). With `VK_ICD_FILENAMES=…/nvidia_icd.json`: exactly one device, the RTX | ✅ (and explains D-002: UE4 took device 0) |
| 9 | CPU | `lscpu` | Intel Core Ultra 9 275HX, 24 cores / 24 threads (no SMT), up to 5.4 GHz | ✅ |
| 10 | RAM / swap | `free -h` | 30 GiB RAM, 8 GiB swap file | ✅ |
| 11 | Disk | `df -h /` | `/` is 590 GB, **491 GB free** | ✅ (partition is 590 GB, not ~700 GB; the 250 GB project budget still fits) |
| 12 | conda | `command -v conda` | not installed | ❌ → install Miniforge in `~/miniforge3` (user space, no sudo) |
| 13 | gcc | `gcc --version` | 13.3.0 | ✅ |
| 14 | cmake | `cmake --version` | 3.28.3 | ✅ |
| 15 | git | `git --version` | 2.43.0 | ✅ |
| 16 | CUDA toolkit (`nvcc`) | `nvcc --version` | not installed | ✅ not needed yet: PyTorch wheels bundle their CUDA runtime. Revisit for TensorRT (Phase 5) |
| 17 | System Python | `python3 --version` | 3.12.3 (do not touch) | ✅ |
| 18 | Docker | `docker --version` | not installed | ⚠️ only needed as a fallback if native CARLA is unstable |
| 19 | CARLA 0.9.15 + AdditionalMaps | `ls ~/av/carla` | installed in `~/av/carla` (36 GB on disk); Town11/12/13/15 load (Town12: 18.9 s, Town13: 44.2 s) | ✅ |
| 20 | CARLA runs ≥10 min | `scripts/soak_test.sh 12` | server up 13.6 min (21:51:24 → 22:04:59), 13 drives, 0 client failures, alive at end. Peak GPU 9,001 MiB, 64 °C | ✅ |
| 21 | CARLA client on py3.10 | `pip install carla==0.9.15` in env `av` | installs from PyPI cp310 wheel; server and client both report 0.9.15 and drive works | ✅ one env (D-001) |
| 22 | PyTorch cu128 + sm_120 matmul | `torch.cuda.get_arch_list()` | torch 2.11.0+cu128, `sm_120` listed, 4096² fp32 matmul 12.66 ms (~10.9 TFLOP/s), max err vs CPU 8e-4 | ✅ |
| 23 | CARLA renders on RTX | `nvidia-smi` during run | first launch: **0 MiB on RTX** (wrong Vulkan device) ❌ → fixed with `VK_ICD_FILENAMES` → 5,655 MiB, 99 % util | ⚠️ workaround (D-002) |

## What each check means and why it matters

**OS / kernel.** CARLA 0.9.15 is officially built for Ubuntu 18.04/20.04, but it ships as a
self-contained Unreal Engine 4 binary, so newer Ubuntu usually works. The kernel matters only
because the NVIDIA kernel module has to compile against it. A 7.x kernel is newer than most
guides assume, but `lsmod` shows `nvidia`, `nvidia_drm`, `nvidia_modeset` and `nvidia_uvm` all
loaded, so it's fine. *Good looks like:* the modules are loaded and `nvidia-smi` responds.

**GPU, VRAM, compute capability.** CARLA renders the world (camera sensors, the spectator
view) on the GPU, and PyTorch trains and runs our learned BEV on it. *Compute capability 12.0*
(`sm_120`) is Blackwell's instruction-set version, and PyTorch must be compiled for it or CUDA
kernels fail with "no kernel image is available". **12 GB VRAM** matters because CARLA itself
uses roughly 3–6 GB while rendering, which leaves about 6–8 GB for model training if both run at
once. In Phase 4 we'll collect data first and then train with CARLA shut down.

**Driver.** The driver is the bridge between the OS and the GPU. Blackwell needs 570 or newer.
Bench2Drive's authors found older drivers (470) most stable for CARLA and some 550s buggy.
We're on 595 because we have no choice (older drivers don't support this GPU), so whether
CARLA stays up for 10 minutes is the real test. The *open* kernel module is NVIDIA's
recommended (and, for Blackwell, required) variant.

**Hybrid graphics / PRIME.** Laptops have two GPUs: the Intel iGPU drives the screen, and the
NVIDIA dGPU does heavy work. If CARLA accidentally renders on Intel (or on `llvmpipe`, a CPU
software renderer), it runs at about 1 FPS or crashes. `prime-select = nvidia` means the
NVIDIA GPU is the default for GL/Vulkan. *Good looks like:* `glxinfo -B` reports
"OpenGL renderer: NVIDIA…" and `vulkaninfo --summary` lists the RTX GPU as a discrete GPU.

**Vulkan.** CARLA 0.9.x (UE4.26) renders with Vulkan on Linux. The Vulkan loader
(`libvulkan1`) picks a driver via ICD JSON files, and the NVIDIA ICD is present, which is a
good sign. Only `vulkaninfo` confirms the device actually enumerates.

**Wayland.** Ubuntu 24.04 defaults to Wayland. UE4 talks X11, so CARLA's window goes through
Xwayland. This mostly works with NVIDIA 595. For headless runs (all evaluation)
`-RenderOffScreen` skips the window entirely.

**CPU / RAM.** CARLA's server simulation, the Traffic Manager and our Python stack are
CPU-bound, and 24 cores is plenty. 30 GB of RAM handles CARLA (about 6–10 GB) plus training.

**Disk.** CARLA + AdditionalMaps take about 16 GB compressed and roughly 25–30 GB extracted.
Sensor datasets in Phase 4 are the big consumer, and we'll budget them explicitly.

**conda.** Lets us run Python 3.8 (if the CARLA client demands it) next to Python 3.10+
(for PyTorch) without touching the system Python. Miniforge is the community-maintained conda
distribution that defaults to the conda-forge channel, which avoids the Anaconda `defaults`
channel's commercial-use terms. (Same idea as Miniconda, but with conda-forge as the default channel.)

**gcc / cmake / git.** Needed for building any pybind11 extensions later and for version control.

**CUDA toolkit.** Not needed: `pip install torch` with a `cu128` wheel bundles the CUDA runtime
libraries. The *driver* (CUDA 13.2 API) is backward-compatible with cu128 wheels.

## Fixes applied
1. ✅ Miniforge installed in `~/miniforge3` (conda 26.9.4); env `av` (Python 3.10.22). `CARLA_ROOT` and `PYTHONPATH` are set as conda env vars (active only inside `av`). Package list in `docs/env_av_freeze.txt`.
2. ✅ CARLA 0.9.15 + AdditionalMaps installed (sizes verified against server Content-Length).
3. ✅ Wrong-GPU rendering fixed with `VK_ICD_FILENAMES` (D-002).
4. ✅ `mesa-utils` + `vulkan-tools` installed manually; `scripts/check_setup.sh` all PASS.

## How to launch CARLA (canonical)
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  $CARLA_ROOT/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000
```

## hello_drive results (Town03, BasicAgent at 30 km/h, sync mode, dt = 0.05 s)
Same seed ⇒ same start/goal, so the NPC count is the only variable per row.

| Seed | Route | NPCs | Mode | Reached | Sim time | Vehicle collisions | Other collisions | Realtime factor |
|---|---|---|---|---|---|---|---|---|
| 0 | 1,610.5 m | 0 | default | ✓ | 337.3 s | 0 | 1 (wall, t≈82 s, 0.2 s contact) | 13.1× |
| 1 | 365.1 m | 0 | default | ✓ | 60.4 s | 0 | 0 | 13.1× |
| 2 | 888.0 m | 0 | default | ✓ | 181.1 s | 0 | 1 (wall, t≈33 s) | 13.1× |
| 0 | 1,610.5 m | 40 | default | ✓ | 337.4 s | 0 | 1 (wall) | 6.5× |
| 1 | 365.1 m | 40 | default | ✓ | 61.3 s | 0 | 0 | 6.2× |
| 2 | 888.0 m | 40 | default | ✓ | 182.6 s | 0 | 1 (wall) | 6.5× |
| 0 | 1,610.5 m | 40 | **blind** | ✓ | 288.5 s | **3** (longest contact 64.8 s) | 1 (wall) | 4.9× |
| 1 | 365.1 m | 40 | **blind** | ✓ | 60.0 s | **2** | 0 | 4.7× |
| 2 | 888.0 m | 40 | **blind** | ✓ | 172.6 s | **4** | 1 (wall) | 5.6× |

*Default* = BasicAgent brakes for lead vehicles and red lights. *Blind* = `--blind` (both
off), i.e. pure route following like B0. **B0 motivation number: 9 vehicle collisions over
2,863.6 m ≈ 3.1 per km with 40 NPCs (3 routes, 1 seed each).** Raw JSON: `results/phase0/`.

Observations:
- The stock BasicAgent hits a `static.wall` at the same place on seeds 0 and 2 with or
  without traffic (path-tracking error at a specific corner, not a traffic issue).
- Runs are near-deterministic: the wall hit repeats at t = 82.1–82.2 s across 4 runs (±0.1 s).
  Not bit-exact, probably because of multithreaded physics/TM; to be revisited for B-runs.
- The first drives after loading Town12/13 ran slowly (realtime factor 2.9× / 1.5×), then
  settled at ~13× (0 NPCs) and ~6.5× (40 NPCs). Discard the first run after a map change
  when timing.
- **VRAM:** CARLA alone peaked at 9.0 GB (after loading Town13) on a 12 GB card, so training
  and CARLA can't share the GPU comfortably. Plan Phase 4 as collect-then-train.

### Visible CARLA window (2026-12-01, scripts/view_replay.sh)
- Windowed CARLA on this Wayland hybrid laptop needs `VK_ICD_FILENAMES` + PRIME offload (`__NV_PRIME_RENDER_OFFLOAD=1 __VK_LAYER_NV_optimus=NVIDIA_only __GLX_VENDOR_LIBRARY_NAME=nvidia`) and `-quality-level=Low`. Without them: `VK_ERROR_DEVICE_LOST` at startup (Epic quality).
- With them, replaying Town15 route 26370 (B3 and B4) worked 4/4. But loading **Town03** in windowed mode segfaulted the server 3/3, even with a 180 s client timeout. Offscreen (`-RenderOffScreen`), Town03 + `manual_control.py` worked. So: manual driving uses an offscreen server (manual_control draws its own pygame window). Windowed replay of other maps is untested; if one crashes, the fallback is an offscreen server plus a pygame chase camera.
- A `carla.Client` created before the server listens can block forever despite `set_timeout`: wait for the port first (view_replay.sh does).
