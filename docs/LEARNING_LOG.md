# Learning Log

## 2026-11-23: Phase 0 (system audit + environment)
- **Built:** SYSTEM_REPORT, conda env `av` (py3.10, carla 0.9.15 + torch 2.11 cu128), CARLA 0.9.15 + AdditionalMaps, `hello_drive.py`, `check_setup.sh`, `soak_test.sh`, collision de-dup tests (5 pass), concept note `carla_basics.md`, decisions D-001…D-004.
- **Learned:** the CARLA tarball only ships py3.7 wheels, but PyPI has cp310, so one env works. On a hybrid laptop CARLA silently rendered on the wrong GPU (caught via `nvidia-smi`, fixed with `VK_ICD_FILENAMES`). Collision sensors fire per frame (first counter was ~20× too high). BasicAgent isn't "route following only".
- **Numbers:** CARLA stable 13.6 min; peak VRAM 9.0 GB of 12 GB. Blind route following with 40 NPCs: 9 vehicle collisions / 2.86 km (≈3.1/km); with BasicAgent's braking: 0.
- **Open questions:** run-to-run jitter (±0.1 s) means runs aren't bit-exact; does Bench2Drive's leaderboard code run on py3.10? `glxinfo`/`vulkaninfo` still to install (sudo).
- **Next:** Phase 1: clone Bench2Drive, read the leaderboard agent API, summarise the lifecycle.

## 2026-11-24: Phase 1 (evaluation tooling, B0 on dev)
- **Built:** frozen dev20 subset; official-parity analyze.py (all/held-out/dev, privileged labels, missing vs not-run); seeds = TM + scenario RNG (seed 0 = official); run_matrix with crash-resume, finalization (manifest + read-only), scratch policy; baselines.json tagged by route file; comfort metrics; recorder-based control check; pure_pursuit_steer (exercise skipped).
- **Ran:** B0 on dev, 3 seeds (64 min): DS 54.90 ± 1.75, SR 23.3 %, RC 90.4 % (privileged; dev only).
- **Learned:** Bench2Drive has two different 220-route files; its seed only controls the Traffic Manager; the leaderboard piles '+save_name' suffixes per route; large maps rebase physics frames; a blind route follower still scores ~55 DS on dev because DS rewards completion; Bench2DriveZoo's PID controller (not the evaluator) overrides baselines' steering.
- **Open:** re-analysis location for finalized runs; crash policy (route 24906 crashed CARLA 2/3 seeds while loading after Town04); evaluator --timeout 600 → 120 s?; seed allocation for the full matrix.
- **Next:** Nitin's decisions above → Phase 1 gate (B0 on dev is the acceptance run) → Phase 2.

