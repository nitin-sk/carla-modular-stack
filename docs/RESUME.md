# Resume bullets, interview walkthrough, demo notes

Every number here is measured and traceable. Most come from `results/analysis/final/final_table.json`
(`eval/final_table.py`); latency comes from D-057, and TensorRT parity from `results/phase5/parity.json`.
Our results all use privileged inputs (exact ego pose, dense route, speed limit; plus the HD map in the learned-BEV
runs). Say so if asked to compare with end-to-end leaderboard methods.

## Resume bullets

- **Built a modular self-driving stack in CARLA and evaluated it closed-loop on Bench2Drive (200 held-out routes).** The
  stack has a 0.5 m bird's-eye-view (BEV) grid, a Frenet lattice planner, a time-to-collision (TTC) safety layer, and
  pure-pursuit/PID and MPC controllers. Adding the planner cut collisions from 13.3 to 0.9 per km, and the safety layer
  cut them to 0.75 per km.
- **Replaced simulator-truth perception with a LiDAR U-Net plus camera traffic-light classifiers.** The learned BEV
  matched the oracle on Driving Score: paired ΔDS +1.0, 95 % CI [−1.7, +3.9], over 200 routes. Failure analysis showed the
  added collisions (0.75 → 2.31 per km) came from two sources: an untrained object class (15 of 29 collisions) and
  late velocity estimates for merging cars.
- **Deployed the perception networks as TensorRT FP16 engines, 4× faster per network (U-Net p50 1.10 → 0.25 ms).**
  Found and fixed a silent FP16 overflow in the BatchNorm statistics, which had cut pedestrian IoU from 0.34 to 0.15.
  Closed-loop driving was equivalent under a rule fixed before the runs: ΔDS +0.1 [−1.6, +1.8]. Profiling showed the
  network was only about 1 ms of the 31 ms tick.

## 2-minute interview walkthrough

> I built a modular driving stack in CARLA to answer one question: how much driving do you lose when you replace
> perfect, simulator-truth perception with a learned model, and why?
>
> The pipeline is the classic modular one. A bird's-eye-view grid at half a metre per cell feeds a Frenet lattice
> planner. The planner samples lateral and speed polynomials, checks them against predicted traffic in space and time,
> and picks the cheapest. A time-to-collision safety layer can only slow the plan down. Then pure pursuit and PID
> follow the result. I evaluated on Bench2Drive with 200 held-out routes, and froze a separate 20-route tuning set
> before running anything, so I couldn't overfit to the routes I report.
>
> Each experiment changes one thing. Adding the planner to plain route following cut collisions from 13.3 to 0.9 per
> km. The safety layer brought it to 0.75. Then I swapped the oracle BEV for a LiDAR U-Net plus a camera light
> classifier. Driving Score didn't move: plus 1.0, with a confidence interval from minus 1.7 to plus 3.9. But
> collisions per km tripled to 2.3. The failure analysis explained why. Fifteen of the 29 collisions were construction
> cones, a class the model was never trained on. Most of the rest were cars merging from the side. They were in the
> BEV, but the tracker's velocity estimate was too slow to predict the merge. Offline IoU didn't predict which routes
> got worse: I found no detectable per-route relationship. That's why you need closed-loop evaluation.
>
> The last step was TensorRT. The first FP16 engine quietly lost half the pedestrian accuracy, because a BatchNorm
> variance of 190,000 overflowed FP16's 65,504. Folding BatchNorm into the convolutions in FP32 fixed it. The networks
> got 4× faster, and driving stayed equivalent under a rule I'd fixed in advance. But the network was only about a
> millisecond of a 31 ms tick; the map rasteriser was the real cost.
>
> What I'd do next: overtaking through the oncoming lane and a deadlock escape. Planner stalls, not perception, are
> where most of the score is lost.

**Source for each number:**

| number | source |
|---|---|
| 13.3, 0.9, 0.75 collisions/km; ΔDS +1.0 [−1.7, +3.9]; 2.3 collisions/km | `final_table.json` (held-out) |
| 15 of 29 collisions were props | D-055 |
| no detectable per-route IoU relationship (ρ 0.11) | D-055 |
| BatchNorm variance 190,000; pedestrian IoU 0.34 → 0.15 | D-056 |
| U-Net 1.10 → 0.25 ms; whole tick 31 ms; B5 ΔDS +0.1 | D-056 and D-057 |
| planner stalls are about 95 % of B1's lost DS | D-050 |

## Demo

`docs/media/demo.mp4`, built by `scripts/demo/make_demo.py`. It uses scratch reruns of three held-out and dev routes
with the final stack (B5 config, logging switches on: `configs/demo/b5_demo.yaml`, run via `scripts/demo/run_demo.sh`). These are new episodes and are not
reported results. The reported results for these routes are quoted in the video captions from `results/b5_*`.
