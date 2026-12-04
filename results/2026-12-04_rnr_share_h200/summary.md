# Full-range RNR vs LocalSlumbot: 1, 2 and 4 processes sharing one H200

Details: `notes/safe_resolving.md`, section "2026-12-04: sharing one H200 with the C++ rollouts". Before: `2026-11-30_rnr_full_share_h200` (853 hands per GPU-hour with 8 processes and 16 CPUs).

**Result: four processes on one H200 play 2376 hands per GPU-hour, 1.9× one process.** 100 000 hands would take about 39 GPU-hours (35–44).

| Processes | Hands | Wall time | Hands per GPU-hour | Solve time per hand, per process (s) | Per GPU (s, ±95%) | GPU use | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| 1 | 100 | 4 min 42 s | 1277 | 2.50 | 2.50 ± 0.51 | 46% | 1.7 GiB |
| 2 | 200 | 6 min 25 s | 1870 | 3.33 | 1.67 ± 0.24 | 73% | 3.3 GiB |
| 4 | 400 | 10 min 6 s | **2376** | 5.33 | 1.33 ± 0.15 | 92% | 6.6 GiB |

- Hands per GPU-hour come from the phase's wall time, start-up included. The solve times leave out each process's first 10 hands, where JAX compiles.
- **Four processes nearly fill the GPU** (92% busy), so more would gain little. 6 and 8 processes were not run.
- **The 100 000-hand estimate** takes 400 seeds of 250 hands, four at a time per GPU. One seed then takes 606 s (this run's 100 hands, start-up included) plus 150 hands × 5.4 s, about 24 min, so 100 × 24 min ≈ 39 GPU-hours. The range is the ±11% of the per-hand time.

## Winnings (not interpretable at these sizes)

Duplicate, mbb/hand: 1605 ± 4620 (N = 1), 2350 ± 3226 (N = 2), 904 ± 2058 (N = 4).

## Runtime

Wall time 21 min 14 s on one H200 NVL with 16 CPUs and 48G, 0.35 GPU-hours, peak RSS 12.8 GiB. Queue wait 1 s.

## Checks

- COMPLETED, all 7 processes exited 0, 700 of 700 hands: 0 lost hands, desyncs, string mismatches, zero-probability Slumbot steps, model refusals or rollout refusals.
- Phases with different N play different hand mixes (process k plays seed 2000 + k).
- The preflop cache covered all preflop solves but 2, both in the N = 4 phase.
