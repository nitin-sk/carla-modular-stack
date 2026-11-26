# Phase 1 diagnostics (scratch-only tools)

They produced the evidence in `docs/evidence/D-021_crash_24906.json` and
`docs/evidence/phase1_emergency_brake_replays.json`. They write only to `results/scratch/` and are
never used for reported runs.

| Script | What it does |
|---|---|
| `repro_load_crash.py` | fresh CARLA per trial; a sequence of `load_world` calls with VRAM/RSS logged per load (D-021) |
| `dump_recorder_info.py` | dumps `show_recorder_file_info(show_all)` for chosen routes of a run (needs a CARLA server) |
| `eb_analyze.py` | from those dumps: scenario-actor motion, conflict point, timing, min distance to the ego |
| `check_6673_trigger.py` | exact offline replica of OppositeVehicleRunningRedLight's collision-location math (route 6673) |
| `inject_24519/sitecustomize.py` | via `EXTRA_PYTHONPATH` + `DIAG_LOG`: logs trigger and `KeepVelocity` atomics in memory (Bench2Drive files untouched; `run_b2d.sh` refuses injection for real runs) |
| `walker_align_agent.py` | B0 agent + per-walker frame checks while driving (closes D-014's pedestrian gap) |
| `braking_lead_1d.py` | 1-D braking-lead table of the safety layer, before (`--no-ca`) and after D-048 (a); offline, instant braking, no planner |
