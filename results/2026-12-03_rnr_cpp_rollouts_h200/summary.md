# Full-range RNR vs LocalSlumbot with the Slumbot rollouts in C++ (H200, 100 hands)

Details: `notes/safe_resolving.md`, section "2026-12-03: Slumbot rollouts in C++, H200 benchmark". Before: `2026-12-03_rnr_padded_cfr_h200` (same seed and settings).

**Result: solve time per hand falls from 7.1 s to 3.6 s, and to 3.0 s with 16 384 games per rollout call.** The Slumbot (known-leaf) rollouts take 0.65 s per hand instead of 3.98 s.

## Summed solve time per hand (s)

| Run | Games per call | Belief and tree probabilities | Free leaves | Slumbot leaves | CBV | CFR | Total |
|---|---|---|---|---|---|---|---|
| before (Python loop) | 4 096 | 0.90 | 1.58 | 3.98 | 0.11 | 0.45 | 7.14 |
| C++ | 4 096 | 0.63 | 1.63 | 0.65 | 0.12 | 0.47 | 3.61 |
| C++ | 16 384 | 0.63 | 1.10 | 0.54 | 0.11 | 0.48 | 2.98 |
| C++, repeat | 4 096 | 0.54 | 1.60 | 0.62 | 0.12 | 0.47 | 3.48 |

The totals also include 0.1 s of setup.

## Mean time per fresh solve (s)

| Run | Solves | Belief and tree probabilities | Free leaves | Slumbot leaves | CBV | CFR | Total |
|---|---|---|---|---|---|---|---|
| before | 120 | 0.75 | 1.32 | 3.31 | 0.09 | 0.38 | 5.94 |
| C++, 4 096 | 130 | 0.48 | 1.25 | 0.50 | 0.09 | 0.36 | 2.78 |
| C++, 16 384 | 132 | 0.48 | 0.84 | 0.41 | 0.09 | 0.36 | 2.26 |

- **The free-opponent rollouts are now the largest part**: 45% of the solve time at 4 096 games per call and 37% at 16 384.
- **Slumbot's probabilities in the tree got cheaper too** (0.48 s instead of 0.75 s per solve), because its library reads less per lookup.
- **The slowest postflop solve** spends 2.3 s on Slumbot leaves (before: 10.6 s).

## Winnings (not interpretable at 100 hands)

Duplicate, mbb/hand: −580 ± 5809 (4 096) 1250 ± 4656 (16 384) and −920 ± 4173 (repeat); before −600 ± 4199.

## Runtime

Wall time 6 min 8 s, 5 min 7 s and 5 min 56 s (repeat) (before 12 min 2 s) on one H200 NVL with 8 CPUs and 32G, 0.29 GPU-hours in total. The earlier run was on another node of the same type (h02, these on h03).

## Checks

- All three COMPLETED, 100 of 100 hands: 0 lost hands, desyncs, string mismatches, zero-probability Slumbot steps, model refusals or rollout refusals.
- In both runs with 4 096 games per call, all 682 preflop leaf tables of either kind are bit-identical to the earlier run's.
- **The new code reproduces the old one; the CFR does not repeat exactly between GPU runs.** The first C++ run has the same actions as the earlier run in only 66 of 100 hands. A repeat of it with unchanged code (12145496) has the same actions as the first C++ run in 70 hands, and as the earlier (Python loop) run in 96. The repeat's SB opening solve is bit-identical to the earlier run's, while the first C++ run's differs from both by 6.5e-4 on average (max 0.07) on identical leaf tables. Which GPU operation varies is not known.
- With 16 384 games per call a few leaf cells change (53 of 698 368 free and 4 of 174 592 Slumbot cells by more than 0.001 chips), because the batch size changes the network's rounding and so, rarely, an action.
