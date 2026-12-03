# Full-range (safe) RNR re-solving against LocalSlumbot: time per hand on CPU, V100 and H200

Details: `notes/safe_resolving.md`, section "2026-11-30: full-range RNR re-solving in HUNL, timing".

**Result: one H200 plays a hand in 27 s with the caches on, against 66 s on a V100 and 374 s on a CPU.** Once every preflop solve is cached, the time per hand is the postflop solves alone: about 20 s on the H200, 48 s on the V100 and 270 s on the CPU. The solve cache halves the time per hand on every device, but only through preflop solves. No leaf table was reused on any street. The free-branch rollouts, the largest cost on the V100 and the CPU, almost vanish on the H200. Its remaining cost is the known-branch (Slumbot) rollouts, the alternative values and CFR.

All runs play the same 10 hands (seed 2000, 5 duplicate pairs) with p = 0.2, 500 DCFR iterations, depth 4, 8 buckets, 8 free / 16 known games per cell.

## Seconds per hand (time in solves)

| Run | Device | Caches | Games per call | Per hand | Postflop solves per hand | Wall time of the job |
|---|---|---|---|---|---|---|
| cpu_cacheoff | CPU, 4 cores | off | 4096 | 761 | 269 | 2:06:59 |
| cpu_cacheon | CPU, 4 cores | on | 4096 | 374 | 274 | 1:02:25 |
| gpu_cacheoff | V100 | off | 4096 | 124 | 49 | 0:20:47 |
| gpu_cacheon | V100 | on | 4096 | 66 | 48 | 0:11:11 |
| h200_cacheon_g4096 | H200 | on | 4096 | **27** | **20** | 0:04:35 |
| h200_cacheon_g65536 | H200 | on | 65536 | 36 | 27 | 0:06:02 |

- Each run made 24 solves: 10 preflop, 7 flop, 6 turn and 1 river. With the caches on, 8 of the 10 preflop solves were read from the cache (a solve covers all of our hands, so it depends only on the seat and the public history, and those repeat across hands).
- "Postflop solves per hand" is the time per hand once the preflop cache is warm. Postflop solves are never cached, so this is the steady-state estimate. It rests on 14 postflop solves and is good to perhaps ±30%.

## A fresh solve, by part (mean seconds)

| Street | Run | Total | Free leaves | Known leaves | alt | CFR |
|---|---|---|---|---|---|---|
| preflop | cpu_cacheoff | 491.6 | 368.1 | 42.5 | 0.7 | 80.1 |
| | gpu_cacheoff | 74.9 | 50.3 | 16.9 | 0.5 | 6.8 |
| | h200_cacheon_g4096 | 33.7 | 5.5 | 18.8 | 2.6 | 6.4 |
| | h200_cacheon_g65536 | 43.0 | 4.2 | 29.5 | 2.5 | 6.3 |
| flop | cpu_cacheoff | 269.4 | 174.0 | 26.6 | 2.7 | 51.1 |
| | gpu_cacheoff | 45.2 | 22.2 | 11.8 | 2.7 | 4.8 |
| | h200_cacheon_g4096 | 15.6 | 1.5 | 6.0 | 3.6 | 3.6 |
| | h200_cacheon_g65536 | 20.9 | 0.9 | 11.9 | 3.6 | 3.5 |
| turn | cpu_cacheoff | 130.0 | 77.7 | 12.5 | 3.3 | 33.8 |
| | gpu_cacheoff | 26.6 | 9.6 | 5.9 | 3.6 | 5.0 |
| | h200_cacheon_g4096 | 13.7 | 1.1 | 2.7 | 4.4 | 4.6 |
| | h200_cacheon_g65536 | 19.0 | 0.8 | 8.4 | 4.4 | 4.4 |
| river | cpu_cacheoff | 28.1 | 10.0 | 0.0 | 2.8 | 13.7 |
| | gpu_cacheoff | 10.1 | 0.9 | 0.0 | 2.5 | 5.0 |
| | h200_cacheon_g4096 | 8.9 | 0.1 | 0.0 | 3.4 | 4.5 |

- The H200 preflop rows are the 2 uncached solves, which include compilation. So are 2 of the 10 V100 cache-off ones. The V100 cache-on run's 2 fresh preflop solves took 91.5 s.
- The total also contains building the subgame and the bucket and showdown matrices, which are not split out.
- **Larger batches on the H200 lose.** The free rollouts gain under a second per solve at 65 536 games per call, while the known (Slumbot) rollouts, which take `65536 / 16` rows per call, slow down by 4–11 s.

## Free-rollout throughput (benchmark, the root's 439 preflop leaves, 8 games per cell)

| Games per call | V100 (games/s) | H200 (games/s) |
|---|---|---|
| 1 024 | — | 388 000 |
| 4 096 | 56 100 | 957 000 |
| 16 384 | 55 100 | 1 606 000 |
| 65 536 | 46 700 | 1 768 000 |
| 262 144 | 41 600 | 1 824 000 |

The H200 is 17× the V100 at 4096 games per call and 38× at 65 536. The V100 is saturated at 4096.

## Same play?

Largest and median difference in our probabilities, over the decisions where both runs reached the same history (29 decisions):

| Run | vs cpu_cacheoff: largest / median | vs gpu_cacheoff: largest / median |
|---|---|---|
| cpu_cacheon | 0 / 0 (29 of 29 identical) | 0.35 / 5.5e-3 |
| gpu_cacheoff | 0.35 / 5.5e-3 | — |
| gpu_cacheon | 0.40 / 4.5e-3 | 0.30 / 3.6e-3 |
| h200_cacheon_g4096 | 0.23 / 2.2e-2 | 0.18 / 1.5e-2 |
| h200_cacheon_g65536 | 0.24 / 1.6e-2 | 0.38 / 2.2e-2 |

- On the CPU the caches are exact: cached and fresh solves play bit for bit alike.
- Two V100 runs differ from each other as much as from the CPU (median 0.4%, largest 0.30). GPU reductions are nondeterministic, which moves the rollout values slightly. Most decisions then move by under 1%, but a few near-indifferent ones move a lot. On a GPU, play is reproducible only up to this noise.
- Every run won the same amount (−450 mbb/hand over 10 hands, not meaningful), with 33 Slumbot moves each.

## Checks

- **Jobs:** the six pooled runs COMPLETED, each with all 10 hands. 12122569 (H200, caches off) was cancelled on purpose after 2 hands and replaced by 12122595; it is not pooled. The first versions 12121787–12121790 are superseded (correlated leaf rows, slow GPU keys) and not pooled.
- **Health:** in every run, 0 lost hands, desyncs, string mismatches, zero-probability Slumbot steps or model refusals; 33 Slumbot moves, 0 refused.
- **Leaf-table reuse:** 0 of all fresh tables in every run (e.g. 0 of 2800 on the flop). None was possible: every street of these hands needed a single solve (depth 4 covered the rest of the street), and the two fresh preflop solves were for different seats.
- **Validation of the solver, before these runs (not logged as an experiment):** in the 10 BB preflop game, `scripts/rnr_range_preflop.py` matched the joint RNR of `oppex.cfr.general.rnr` (|ΔF| ≤ 2.6e-5 BB, perturbed model).
- **Not measured:** winnings and exploitability; whether 8 buckets and 8 / 16 games are accurate enough.
