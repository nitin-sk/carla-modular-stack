# Design Decisions

Each entry records a choice between real alternatives. Format: context, options considered, decision, why, trade-offs, how we'll know it was right, outcome.

## D-001: One conda env (`av`, Python 3.10) for CARLA client + PyTorch (Phase 0) — CONFIRMED in Phase 1 (with D-006 patch)
**Context:** Bench2Drive notes say the CARLA 0.9.15 client supports only py3.7/3.8, while PyTorch with Blackwell (sm_120) support needs CUDA 12.8 wheels and py ≥ 3.9.
**Options considered:** (a) one py3.10 env; (b) two envs (`carla` py3.8 + `ml` py3.10) with the learned BEV running as a separate inference server over ZeroMQ.
**Decision:** (a), provisionally.
**Why:** measured on 2026-11-23: `pip install carla==0.9.15` succeeds on Python 3.10.22 (PyPI has a cp310 wheel) and `import carla` works; `torch 2.11.0+cu128` lists `sm_120` and runs a GPU matmul. One env means in-process inference with no serialization or IPC latency, and simpler debugging.
**Trade-offs / risks:** (1) import ≠ working, so this must still pass a real client↔server test (hello_drive). (2) Bench2Drive's leaderboard/scenario_runner code may use py3.8-only dependencies; we'll find out in Phase 1. Fallback is option (b). numpy is pinned `<2` because the CARLA 0.9.15 / leaderboard code predates numpy 2.
**How we'll know it was right:** hello_drive runs in `av`; the Bench2Drive evaluator runs in `av` in Phase 1.
**Interview soundbite:** "The docs said the CARLA client was py3.8-only, which would have forced a two-process design for the neural net. I tested it instead of assuming, found a py3.10 wheel worked, and kept inference in-process. That removed a whole IPC layer."

## D-002: CARLA launch flags: `VK_ICD_FILENAMES=<nvidia_icd.json> CarlaUE4.sh -RenderOffScreen -nosound` (Phase 0)
**Context:** first launch with `-RenderOffScreen -nosound` worked (client connected, map loaded), but `nvidia-smi` showed 14 MiB used and 0 % utilisation: CARLA was **not rendering on the RTX GPU**. `/proc/<pid>/maps` showed the Vulkan loader had loaded every installed driver (Intel, lvp/llvmpipe, nouveau, NVIDIA), and UE4 picked a non-NVIDIA one.
**Options considered:** (a) `-prefernvidia` flag; (b) PRIME offload env vars (`__NV_PRIME_RENDER_OFFLOAD=1`, `__VK_LAYER_NV_optimus=NVIDIA_only`); (c) `VK_ICD_FILENAMES` pointing only at the NVIDIA ICD; (d) Docker image.
**Decision:** (c), plus `-RenderOffScreen` (headless, sidesteps Wayland) and `-nosound`.
**Why:** (c) is the most direct and verifiable: the Vulkan loader physically can't see any other device, so UE4 has nothing else to pick. Verified: 5,655 MiB on the RTX, 99 % utilisation. Process-local, so no sudo and no system change.
**Trade-offs / risks:** path is hard-coded to `/usr/share/vulkan/icd.d/nvidia_icd.json`; newer Vulkan loaders prefer `VK_DRIVER_FILES` (the old name still works with loader 1.3.275). Didn't test (a) or (b), so we can't say they'd fail. **Confirmed later with `vulkaninfo`:** the loader enumerates Intel as device 0, NVIDIA as 1, llvmpipe as 2, and UE4 took device 0.
**How we'll know it was right:** soak test (`scripts/soak_test.sh`) ≥ 10 min with no crash and GPU memory on the RTX.
**Interview soundbite:** "On a hybrid-graphics laptop CARLA silently rendered on the wrong GPU. It still 'worked', just slowly. I caught it because GPU memory didn't move, traced it to Vulkan device selection, and pinned the loader to the NVIDIA driver."

## D-003: Keep NVIDIA driver 595.99.02 (open kernel module) (Phase 0)
**Context:** Bench2Drive reports 470 as most stable for CARLA and some 550s as buggy, but Blackwell (sm_120) requires ≥ 570.
**Options considered:** (a) keep 595 (installed); (b) downgrade to a 570-series driver; (c) run CARLA in Docker.
**Decision:** (a).
**Why:** no driver older than 570 supports this GPU, so the Bench2Drive "use 470" advice can't apply. The 595 driver passed the client/server test and the soak test (see SYSTEM_REPORT). Changing drivers carries real risk (black screen) for no measured benefit.
**Trade-offs / risks:** if CARLA crashes appear during long Bench2Drive runs, suspect the driver first; fallback is (c) or (b).
**How we'll know it was right:** no driver-attributed crashes across the Phase 1 dev-subset runs.
**Interview soundbite:** "The benchmark's recommended driver doesn't support Blackwell, so I measured stability on the newest driver with a soak test instead of following outdated advice."

## D-004: hello_drive counts collisions per actor with a 1 s gap from LAST contact (Phase 0)
**Context:** the collision sensor fires every physics frame while touching something. The first counter merged events by actor *type* with a 1 s window from the *first* contact frame, so one 65 s shove counted as ~60 collisions (91 for one route).
**Options considered:** (a) count raw callbacks; (b) window from first contact; (c) per-actor events, new event only after a > 1 s break in contact.
**Decision:** (c), in `collision_events()` with unit tests.
**Why:** matches the intuitive (and leaderboard-like) meaning of "a collision". Contact duration is kept separately because a long shove is a different failure than a graze.
**Trade-offs / risks:** this is only for Phase 0 smoke testing; Bench2Drive's own infraction counting will replace it from Phase 1.
**How we'll know it was right:** tests in `tests/test_hello_drive.py`; counts look plausible against contact durations.
**Interview soundbite:** "My first metric was off by 20x because the sensor reports per frame, not per event. A unit test for 'one continuous push equals one collision' catches that class of bug."

## D-005: Use Bench2Drive unmodified, as an external tool; our agent lives in our repo (Phase 1)
**Context:** Bench2Drive's README says its assets and code are CC-BY-NC-ND "unless specified otherwise" (individual leaderboard files carry MIT headers from the original CARLA leaderboard). ND = no distributing modified versions. Their README suggests putting agents inside `leaderboard/team_code/`.
**Options considered:** (a) fork Bench2Drive and add our agent/fixes inside it; (b) vendor a copy into our repo; (c) clone it untouched at `~/av/Bench2Drive`, pin the commit, and point the evaluator at our agent file by absolute path.
**Decision:** (c). `eval/run_b2d.sh` sets `PYTHONPATH` and passes `--agent <our file>`; every result records the Bench2Drive commit.
**Why:** keeps our repo cleanly ours (publishable on GitHub) and avoids redistributing modified CC-BY-NC-ND code. It's also better science: the evaluator is provably the official one.
**Trade-offs / risks:** if we ever need an evaluator change (e.g. longer `sleep` on crash-prone runs, as their README suggests), it must stay a local, unpublished patch, documented here. Not legal advice; non-commercial portfolio use fits the NC term.
**How we'll know it was right:** no Bench2Drive files in our git history; results are reproducible from `provenance.txt`.
**Interview soundbite:** "I treated the benchmark as a read-only dependency pinned by commit, so nobody can ask whether I tweaked the scorer."

## D-006: 3-line local patch so the Bench2Drive evaluator runs on Python 3.10 (Phase 1) (amends D-001, D-005)
**Context:** first evaluator smoke test crashed in `route_parser.py:132` with `AttributeError: 'Element' object has no attribute 'getchildren'`. `Element.getchildren()` was removed in Python 3.9, which is the concrete reason behind Bench2Drive's "py3.7/3.8 only" advice. A scan for other 3.9+/numpy-1.24 breakages (`getiterator`, `collections.Mapping`, `time.clock`, `np.float`, `imp`, …) found only 3 `getchildren()` calls on the evaluation path (+1 `np.bool` in the unused `manual_control.py`).
**Options considered:** (a) idempotent local patch `x.getchildren()` → `list(x)`; (b) runtime shim forcing pure-Python ElementTree and re-adding the method; (c) two envs (py3.8 evaluator + py3.10 ML server over ZeroMQ).
**Decision:** (a), chosen by Nitin. `eval/patch_b2d.sh` applies it (only for the audited commit 55831bf); `eval/run_b2d.sh` refuses to run unpatched and logs the local diff in `provenance.txt`.
**Why:** `list(elem)` returns exactly the children `getchildren()` returned, so behaviour is identical and scoring code is untouched. Smallest, most transparent change; keeps one env and in-process inference (D-001).
**Trade-offs / risks:** other 3.10 incompatibilities may hide in code paths only specific scenarios hit (dynamic imports, rare branches). Mitigation: a full pass over the Dev10/dev-subset scenarios before trusting results; any new patch is added to the script and logged here.
**How we'll know it was right:** DummyAgent smoke route runs to a scored result; all dev-subset scenario types load without Python errors.
**Interview soundbite:** "The benchmark said Python 3.7 only. I found the actual cause, a removed XML API in three lines, patched it reproducibly, and logged the diff with every result so the scoring is provably unchanged."

