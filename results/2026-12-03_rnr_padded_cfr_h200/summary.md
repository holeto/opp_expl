# Full-range RNR vs LocalSlumbot with the padded, compile-once CFR and CBV (H200, 100 hands)

Details: `notes/tree_padding.md`, section "2026-12-03: H200 benchmark (job 12143261)". Before: `2026-12-02_rnr_full_alt_bench`, variant `cbv` (same seed, settings and node).

**Result: solve time per hand falls from 11.9 s to 7.1 s, and the run from 20 min 6 s to 12 min 2 s.** CFR takes 0.38 s per fresh solve instead of 3.01 s, and the CBV 0.09 s instead of 1.33 s. Each compiled twice in the whole run, once per padded tree size. The Slumbot (known-leaf) rollouts are now 56% of the solve time.

## Mean time per fresh solve (s)

| Run | Solves | Belief and tree probabilities | Free leaves | Slumbot leaves | CBV | CFR | Total |
|---|---|---|---|---|---|---|---|
| before | 121 | 0.73 | 1.29 | 3.43 | 1.33 | 3.01 | 9.87 |
| padded | 120 | 0.75 | 1.32 | 3.31 | 0.09 | 0.38 | 5.94 |

## Summed solve time per hand (s)

| Run | Belief and tree probabilities | Free leaves | Slumbot leaves | CBV | CFR | Total |
|---|---|---|---|---|---|---|
| before | 0.89 | 1.57 | 4.15 | 1.61 | 3.64 | 11.95 |
| padded | 0.90 | 1.58 | 3.98 | 0.11 | 0.45 | 7.14 |

- **The speedup is larger early in the run**, where the old code compiled most: a postflop solve in hands 0–9 takes 6.4 s instead of 14.1 s, and in hands 50–99 6.0 s instead of 8.4 s.
- **No more spikes.** From hand 10 on, CFR takes at most 0.39 s per postflop solve (before: 7.57 s) and the CBV at most 0.08 s (6.87 s).
- **Padding costs little on the H200.** 500 iterations take a median of 0.19 s for trees of at most 85 nodes and 0.37 s for larger ones.

## Compiles in the padded run

| Function | Compiles | Time (s) |
|---|---|---|
| CFR (`_solve`) | 2 | 10.2 |
| CBV (`_opponent_values`) | 2 | 4.2 |
| rollouts and model (`pair_rows`, `probs`, `start_pair`) | 6 | 11.2 |
| everything else, mostly tiny | 173 | 5.3 |
| total | 183 | 30.9 |

## Winnings (not interpretable at 100 hands)

Duplicate −600 ± 4199 mbb/hand (before: −1165 ± 4066).

## Runtime

Wall time 12 min 2 s on one H200 NVL with 8 CPUs and 32G, 0.20 GPU-hours, peak RSS 6.4 GiB. Queue wait 2 min.

## Checks

- COMPLETED, 100 of 100 hands: 0 lost hands, desyncs, string mismatches, zero-probability Slumbot steps, model refusals or rollout refusals.
- The actions are identical to the earlier run in 84 of 100 hands; the first difference is in hand 2.
- The CBV agrees with the earlier run where its inputs do: 4e-7 chips per unit at the BB's first preflop solve (43 hands, one cached solve). On later streets it differs by 0.23 on average (max 3.6), because our range there comes from the previous solve, and two free-running solves drift apart in rounding. The first-iteration gate fix also changes the SB's opening solve.
- Before the run: old and new solver agree to 1e-12 after 5 iterations on HUNL subgames in float64, and the new one reproduces the Leduc RNR walk (`scripts/rnr_leduc_range.py`).
- Not measured: the old run's compile counts (its compile log was off), and winnings.
