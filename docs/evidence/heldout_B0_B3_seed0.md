# Held-out 200 routes, seed 0 (bench2drive_0.0.4_val.xml minus dev20, PRIVILEGED), frozen commits
B0 b7cee89, B1 v4 7d4f057, B2 = b2_mpc_only 97a93de (D-046), B3 62e21b1 (D-049). 0 crashes, 0 retries.

| | DS mean | per-route sd (IQR) | RC % | collisions / km (count) | dev20 seed 0 DS | dev20 3-seed DS |
|---|---|---|---|---|---|---|
| B0 | 47.37 | 27.3 (24–60) | 85.7 | 13.31 (243) | 57.27 | 55.25 ± 2.19 |
| B1 | 51.32 | 33.6 (30–100) | 54.7 | 0.90 (11) | 65.74 | 64.64 ± 1.56 |
| B2 | 46.78 | 31.2 (29–60) | 51.5 | 1.82 (21) | 55.68 | 57.10 ± 1.95 |
| B3 | 50.76 | 33.1 (30–98) | 53.9 | 0.75 (9) | 65.26 | 63.88 ± 4.00 |

Paired per-route ΔDS, bootstrap 95 % CI over routes (10 000 resamples; route variation only, single seed), `eval/paired_bootstrap.py`:
| pair | held-out | better / worse / equal | dev20 seed 0 |
|---|---|---|---|
| B1 − B0 | +3.95 [−0.57, +8.57] | 95 / 75 / 30 | +8.47 [−1.23, +20.33] |
| B2 − B1 | −4.54 [−6.79, −2.50] | 19 / 58 / 123 | −10.06 [−19.04, −2.50] |
| B3 − B1 | −0.56 [−1.70, +0.34] | 12 / 8 / 180 | −0.48 [−1.38, +0.00] |

B3 overrides (`results/analysis/b3_heldout/compare_control_b1`): 734 raw (61.0 / km), 311 merged < 0.5 s (25.9 / km); merge_side 701, front 19, pedestrian_in_path 7, crossing 6, oncoming 1. Four routes (24099, 28008, 24207, 17615) carry 518 of the raw events (169 merged): the standstill flicker (D-049 known issue).
Ranking: held-out B1 > B3 > B0 > B2; dev20 seed 0 the same; dev20 3-seed B1 > B3 > B2 > B0 (B0 and B2 swap, 1.9 DS apart on dev).
