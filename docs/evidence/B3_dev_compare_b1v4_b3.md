# B3 dev run vs B1 v4 (dev20 × seeds 0–2, bench2drive_0.0.4_val.xml, PRIVILEGED)
Sources: `results/b3_dev` (finalized; code fda0e1f, D-049), `results/b1_dev_v4`; `eval/compare_control.py` → `results/analysis/b3_dev/compare_control_b1v4_merged` (adds the merged override count).

| | B1 v4 | B3 |
|---|---|---|
| DS mean ± std [min–max] | 64.64 ± 1.56 [62.85–65.74] | 63.88 ± 4.00 [59.38–67.02] |
| DS seed 0 / 1 / 2 | 65.74 / 62.85 / 65.32 | 65.26 / 59.38 / 67.02 |
| km driven | 5.207 | 5.163 |
| collisions / km (count) | 1.152 (6) | 0.968 (5) |
| override events / km, raw (count) | 0 | 53.7 (277); 5.8 (30) without 26023 s1 |
| override events / km, merged < 0.5 s (count) | 0 | 14.3 (74); 26023 s1: 47 |
| moving time under override | 0 | 1.3 % |
| safety p95 / stack p95 [ms] | – / 63.5 | 1.45 / 63.3 |

Overrides by reason: merge_side 259 (247 on 26023 s1), front 13, pedestrian_in_path 4, crossing 1. Stalls (≥ 5 s standstill under override): none.
**26023 s1 flicker (D-049 known issue):** 247 one-tick events while the ego is stopped. Every profile conflicts with an adjacent car at 1.1–1.8 s; at standstill the profiles are nearly equal, `choose_profile` returns 0, and the `k == 0` branch resets the hold, so the hysteresis is defeated. DS there 57.9 → 56.25 (RC 63.8 → 56.3, both TickRuntime).
Routes with |mean ΔDS| ≥ 3, per seed (B1 → B3):
- 36792: 60/100/60 → 60/60/60 (s1: a rear-end collision B1 didn't have; same merge-behind mechanism as D-048).
- 25134: 100/49.7/83.6 → 91.7/39.1/83.6 (s0, s1: TickRuntime with lower RC).
- 10791: 52.9/52.9/36.0 → 52.9/37.0/70.0 (s1: a new red-light infraction; s2: 2 collisions → 0, but 1 red light).

In-lane lead `lead_accel` (106 870 ticks with an estimate): −1 to −3.5 m/s² 2.83 %; below −3.5 4.90 %; below −10 2.22 %.
Lead bumper gap below the 1-D crash onset at our speed (onset interpolated 2.0 m at 8.3 → 3.0 m at 13.9 m/s, clamped at 2.0 m below 8.3; gap ≥ 0; moving ticks): v ≥ 8.3 m/s 0 of 420; 5–8.3 m/s 6 of 3 433 (0.3 s); 0.5–5 m/s 282 of 43 611 (onset not measured at these speeds, so the clamp overstates it; mostly 0–0.5 m gaps in creeping queues).
