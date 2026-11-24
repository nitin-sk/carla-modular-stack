# Learning Log

## 2026-11-23: Phase 0 (system audit + environment)
- **Built:** SYSTEM_REPORT, conda env `av` (py3.10, carla 0.9.15 + torch 2.11 cu128), CARLA 0.9.15 + AdditionalMaps, `hello_drive.py`, `check_setup.sh`, `soak_test.sh`, collision de-dup tests (5 pass), concept note `carla_basics.md`, decisions D-001…D-004.
- **Learned:** the CARLA tarball only ships py3.7 wheels, but PyPI has cp310, so one env works. On a hybrid laptop CARLA silently rendered on the wrong GPU (caught via `nvidia-smi`, fixed with `VK_ICD_FILENAMES`). Collision sensors fire per frame (first counter was ~20× too high). BasicAgent isn't "route following only".
- **Numbers:** CARLA stable 13.6 min; peak VRAM 9.0 GB of 12 GB. Blind route following with 40 NPCs: 9 vehicle collisions / 2.86 km (≈3.1/km); with BasicAgent's braking: 0.
- **Open questions:** run-to-run jitter (±0.1 s) means runs aren't bit-exact; does Bench2Drive's leaderboard code run on py3.10? `glxinfo`/`vulkaninfo` still to install (sudo).
- **Next:** Phase 1: clone Bench2Drive, read the leaderboard agent API, summarise the lifecycle.

