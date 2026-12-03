# Alternative values in full-range RNR vs LocalSlumbot: timing of cbv vs prof_cf (H200, 100 hands)

Details: `notes/subgame_cfv_options.md`, section "2026-12-02: HUNL timing of `prof_cf` against the CBV".

**Result: once warmed up, `prof_cf` costs 0.08 s per postflop solve (max 0.13 s) against a mean of 0.47 s for the CBV. But the CBV's median is only 0.05 s: its cost is almost all JAX compilation of trees of new shapes.** The 5.5 s per hand that `2026-11-30_rnr_full_timing` charged to alt came from 10 hands in which almost every tree was new. The cbv run repeats those 10 hands action for action, with alt at 4.4 s per postflop solve, and the cost then falls to a median of 0.04–0.05 s. Over the 100 hands, alt is 1.6 s per hand with cbv and 0.2 s with prof_cf, of a summed solve time of 11.9 and 11.0 s. As the CBV's compile spikes thin out over a long run, prof_cf saves little time. Its case is correctness: the value is against what we played, per card. `prof_cf` is 8–13 chips (0.08–0.13 BB) per unit of our mass below the CBV on the same states, so its gadget is stricter.

Both runs: 100 duplicate hands of seed 2000 against LocalSlumbot, p = 0.2, depth 4, 500 DCFR iterations, 8 buckets, 8 free and 16 known games per cell, a fresh cache each. 100 BB = 10 000 chips.

## Time per fresh postflop solve over the run (s)

| Run | Hands | Solves | alt mean | alt median | alt max | CFR mean | Total mean |
|---|---|---|---|---|---|---|---|
| 2026-11-30 timing run (cbv) | 0–9 | 14 | 3.91 | 4.32 | 11.84 | 4.11 | 14.31 |
| cbv | 0–9 | 14 | 4.36 | 4.80 | 11.77 | 4.60 | 14.08 |
| cbv | 10–49 | 55 | 1.30 | 0.04 | 6.87 | 2.94 | 9.18 |
| cbv | 50–99 | 50 | 0.47 | 0.05 | 5.58 | 2.49 | 8.44 |
| prof_cf | 0–9 | 9 | 0.45 | 0.10 | 3.22 | 4.64 | 10.88 |
| prof_cf | 10–49 | 68 | 0.09 | 0.08 | 0.54 | 2.82 | 6.91 |
| prof_cf | 50–99 | 63 | 0.08 | 0.07 | 0.13 | 2.37 | 7.45 |

- **The CBV's time is compilation.** `exploit.best_response` runs op by op (it is not jitted), and JAX compiles its ops once per new array shape. Its median falls from 4.8 s to 0.04 s after 10 hands, while the maximum stays at 5–7 s: a new shape still appears now and then. CFR falls from 4.6 s to 2.5 s for the same reason, but its step function is also recompiled in every solve, even for a tree seen before (`make_step` builds a new jitted function each time). It is now the largest part of a solve with the known-leaf rollouts.
- **prof_cf compiles one rollout call per shape of the root's path**, so it warms up within the first hands. After that it is 0.06–0.12 s of rollouts plus under 0.01 s of contraction, and its maximum is 0.13 s.

## By street (all hands, fresh solves; means in s)

| Run | Street | Solves (cached) | alt used | Free leaves | Known leaves | alt | alt rollouts | CFR | Total |
|---|---|---|---|---|---|---|---|---|---|
| cbv | preflop | 93 (91) | cbv 1, none 1 | 5.44 | 20.17 | 2.53 | – | 6.69 | 35.26 |
| | flop | 60 | cbv 60 | 1.70 | 4.78 | 0.62 | – | 2.45 | 10.39 |
| | turn | 42 | cbv 42 | 0.94 | 2.02 | 1.84 | – | 3.24 | 8.83 |
| | river | 17 | cbv 17 | 0.26 | 0.16 | 2.45 | – | 3.98 | 7.63 |
| prof_cf | preflop | 93 (91) | cbv 1, none 1 | 5.13 | 15.62 | 3.91 | – | 6.43 | 31.61 |
| | flop | 63 | prof_cf 63 | 1.73 | 4.61 | 0.13 | 0.12 | 2.46 | 9.76 |
| | turn | 44 | prof_cf 44 | 1.02 | 1.60 | 0.08 | 0.06 | 2.76 | 6.15 |
| | river | 33 | prof_cf 33 | 0.41 | 0.13 | 0.09 | 0.06 | 3.23 | 4.61 |

- **prof_cf applied in every postflop solve** (140 of 140). Only the BB's first preflop solve, which has no previous solve, fell back to the CBV, as intended.
- **Per hand:** summed solve time 11.9 s (cbv) and 11.0 s (prof_cf), of which alt is 1.61 and 0.23 s. In hands 50–99 it is 8.4 and 9.4 s, with alt 0.47 and 0.10 s. The prof_cf run played more solves, 233 against 212, including 33 river solves against 17, because its hands went to the river more often. So its time per hand is not lower even though each solve is.

## The values (mean over the solve of alt weighted by our mass, chips per unit)

| Street | cbv run: n, mean (min, max) | prof_cf run: n, mean (min, max) | Same state in both runs: n, mean difference prof_cf − cbv (median) |
|---|---|---|---|
| flop | 60, +10.7 (+3.6, +27.0) | 63, +1.0 (−16.2, +7.5) | 48, −8.8 (−7.8) |
| turn | 42, +12.8 (−112.2, +45.3) | 44, −0.4 (−18.2, +9.7) | 13, −12.7 (−10.4) |
| river | 17, +18.1 (−24.3, +77.2) | 33, −1.2 (−35.4, +9.7) | 2, −10.1 |

- **The two values have different references.** The CBV takes the best response against our range playing the blueprint, while prof_cf values an average strategy against what we actually played. So prof_cf being lower is expected, but its size is not a measured gap to the CBV against our previous solve. That CBV was not computed.
- **A lower alt makes the gadget stricter.** The re-solve keeps every opponent hand at or below its alt and has less room to exploit the model. The prof_cf run's lines check down more often (`kk/kk` to the river), but 100 hands cannot show whether that is systematic.

## Winnings (not interpretable at 100 hands)

| Run | Duplicate mbb/hand ± 95% | Per-hand std (BB/hand) |
|---|---|---|
| cbv | −1165 ± 4066 | 20.75 |
| prof_cf | −7770 ± 7463 | 38.08 |

## Runtime

Wall time 20 min 32 s for both jobs in parallel: 20 min 6 s (cbv, h02) and 18 min 31 s (prof_cf, h01), each on one H200 NVL with 8 CPUs and 32G. Compute 0.65 GPU-hours. Peak RSS 8.6 and 8.1 GB.

The 2026-11-30 timing run was the outlier here, not either of these runs. Its 10 hands measured mostly compilation, so its steady-state estimate of about 20 s per hand on the H200 is too high. In hands 50–99 here a fresh postflop solve takes 7.5–8.4 s.

## Checks

- Both jobs COMPLETED, 100 of 100 hands each: 0 lost hands, desyncs, string mismatches, zero-probability Slumbot steps, model refusals or rollout refusals.
- The cbv run's first 10 hands repeat the actions of `2026-11-30_rnr_full_timing` (same seed and settings) in 10 of 10 hands.
- prof_cf was used at every postflop root, 140 of 140. The CBV fallback ran only at the BB's first preflop solve.
- Before the run, a CPU smoke test passed: blueprint as the known model, p = 0, 2 games per cell, two flop roots, one with an opponent action after the leaf. Both roots used prof_cf, all values were finite, and the iteration-only averages summed to 1.
- Not measured: the CBV against our previous solve, which is the reference prof_cf should be compared with; rollout noise in prof_cf; a run long enough to see the CBV's compile spikes stop; winnings.
