# B1.2 freeze: per-route comparison b1_dev_v3 vs b1_dev_v4 (D-040)

`python eval/compare_runs.py results/b1_dev_v3 results/b1_dev_v4` (dev20 = TUNING SET, seeds 0–2, PRIVILEGED).

Route file: `bench2drive_0.0.4_val.xml` (all runs); per-route cells: mean over seeds, then per-seed DS

| Route | Town | Scenario | b1_dev_v3 DS (RC) [min-spd n<100, mean%] | b1_dev_v4 DS (RC) [min-spd n<100, mean%] |
|---|---|---|---|---|
| 334 | Town07 | SignalizedJunctionLeftTurn | 43.9 (44) [3.7, 79%] · 44/43/44 | 43.9 (44) [3.7, 79%] · 44/43/44 |
| 6673 | Town12 | OppositeVehicleRunningRedLight | 100.0 (100) [10.3, 71%] · 100/100/100 | 100.0 (100) [10.3, 71%] · 100/100/100 |
| 10791 | Town12 | VehicleTurningRoutePedestrian | 47.2 (69) [7.0, 69%] · 53/53/36 | 47.2 (69) [7.0, 69%] · 53/53/36 |
| 11658 | Town12 | EnterActorFlow | 38.1 (46) [3.3, 81%] · 29/29/57 | 38.1 (46) [3.0, 83%] · 29/29/57 |
| 18868 | Town12 | ConstructionObstacle | 29.1 (29) [5.0, 32%] · 29/29/29 | 29.1 (29) [5.0, 32%] · 29/29/29 |
| 22983 | Town12 | HardBreakRoute | 100.0 (100) [20.0, 54%] · 100/100/100 | 100.0 (100) [20.0, 54%] · 100/100/100 |
| 23469 | Town12 | ControlLoss | 100.0 (100) [16.7, 45%] · 100/100/100 | 100.0 (100) [18.0, 43%] · 100/100/100 |
| 24519 | Town05 | ParkingCrossingPedestrian | 100.0 (100) [17.3, 55%] · 100/100/100 | 100.0 (100) [17.7, 56%] · 100/100/100 |
| 24906 | Town03 | Accident | 27.1 (27) [5.0, 28%] · 28/28/26 | 27.1 (27) [5.0, 28%] · 28/28/26 |
| 25134 | Town10HD | T_Junction | 88.1 (97) [9.0, 69%] · 100/84/81 | 77.8 (87) [9.7, 63%] · 100/50/84 |
| 25538 | Town04 | YieldToEmergencyVehicle | 70.0 (100) [19.0, 62%] · 70/70/70 | 70.0 (100) [19.0, 63%] · 70/70/70 |
| 25613 | Town11 | HazardAtSideLaneTwoWays | 100.0 (100) [14.3, 77%] · 100/100/100 | 100.0 (100) [14.3, 77%] · 100/100/100 |
| 25727 | Town04 | AccidentTwoWays | 43.1 (43) [7.0, 47%] · 43/43/43 | 43.1 (43) [7.0, 47%] · 43/43/43 |
| 26023 | Town06 | MergerIntoSlowTraffic | 58.6 (76) [2.7, 88%] · 58/58/60 | 58.6 (76) [2.7, 88%] · 58/58/60 |
| 26370 | Town15 | VehicleOpensDoorTwoWays | 86.7 (100) [9.3, 83%] · 100/60/100 | 86.7 (100) [9.0, 83%] · 100/60/100 |
| 26828 | Town15 | InvadingTurn | 100.0 (100) [13.7, 74%] · 100/100/100 | 100.0 (100) [13.0, 75%] · 100/100/100 |
| 26872 | Town11 | NonSignalizedJunctionLeftTurn | 33.2 (33) [3.0, 62%] · 34/33/33 | 32.4 (32) [2.7, 67%] · 33/32/33 |
| 34183 | Town13 | NonSignalizedJunctionLeftTurnEnterFlow | 35.8 (36) [3.7, 71%] · 37/35/35 | 35.8 (36) [3.7, 71%] · 37/35/35 |
| 34436 | Town13 | SignalizedJunctionLeftTurnEnterFlow | 29.6 (30) [4.0, 60%] · 32/28/29 | 29.6 (30) [4.0, 60%] · 32/28/29 |
| 36792 | Town13 | MergerIntoSlowTrafficV2 | 73.3 (100) [6.3, 96%] · 60/100/60 | 73.3 (100) [6.3, 96%] · 60/100/60 |

| Run | DS (official) | DS_lb2 (non-official) | RC | min-spd checkpoints <100 % per route |
|---|---|---|---|---|
| b1_dev_v3 | 65.19 ± 0.60 | 18.34 ± 1.16 | 71.5 | 9.0 |
| b1_dev_v4 | 64.64 ± 1.56 | 18.58 ± 1.38 | 70.9 | 9.1 |

## Lock-in and infractions (60 route-runs each)
| | b1_dev_v3 | b1_dev_v4 |
|---|---|---|
| lock-in ticks (emergency chosen, ≥ 80 % of rejects `accel`, speed > 0.5 m/s) | 83 (20 episodes) | **0** |
| statuses Completed / TickRuntime / Blocked | 30 / 28 / 2 | 30 / 28 / 2 |
| vehicle collisions | 6 (36792 ×2, 26023, 26370, 10791 ×2) | 6 (same routes and seeds) |
| red lights | 2 (11658) | 2 (11658) |
| outside route lanes | 4 | 4 |
| stack latency p95 | 62.8 ms | 63.5 ms |

## Routes that changed
- 25134 seed 1: 83.6 → 49.7 (RC 97 → 63). Identical to v3 until tick 774 (red-light stop during a lane change); the clamped start acceleration brakes slightly later, the car stops ~1 m further, and traffic then plays out differently; v4 stalls behind a stationary vehicle at s = 93 (v3 stalled at s = 143). Within this route's seed spread (v3: 100 / 84 / 81).
- 26872 seed 1/2: 33.2 → 32.4 mean (small RC change).
- 26023 seed 2: same collision as v3, trajectory identical to the cm until tick 576. With the fix, ticks 194–202 evaluate normal candidates again, and **all of them collide with car 144** (blockers logged): the emergency stop there was genuine, so the D-039 claim that the lock-in caused that braking is withdrawn.
