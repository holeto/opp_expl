# RNR on the public tree reproduces the history-game RNR on Leduc

Details: `notes/safe_resolving.md`, section "2026-11-26: RNR on the public tree, Leduc reproduction and preflop HUNL". History-game results: `2026-11-26_rnr_leduc_chump`, `2026-11-26_rnr_leduc_perturbed`.

**Result: the native public-tree RNR is the history-game RNR.** The games agree under random strategies to 1.7e-16. After 10 iterations the full-game RNR and the depth-limited walks agree to 4.2e-13 per infoset, for both models, every p and every variant. The one exception is a seat where the native solve alone moves further when p changes by 1e-14. At the full budget (1000 / 3000 / 3000) the free-running solves drift apart in summation order, as earlier same-game comparisons did. F still agrees to 5.8e-5 for variant B and to 9.1e-6 for the full-game RNR.

## Short budget (root 10, re-solves 10, full-game RNR 10 iterations)

| Model | Largest strategy difference | Largest \|ΔF\| | Seats past 1e-9 |
|---|---|---|---|
| chump | 4.2e-13 | 5.0e-15 | 0 |
| perturbed | 2.9e-13 | 8.9e-15 | 1: A+cbv, p = 0.5, seat 0 (gap 2.6e-2, \|ΔF\| 7.9e-5) |

- Strategy difference: the largest absolute difference of the average strategy over infosets and actions, full-game RNR and compound alike. Both constructions re-solve the same 15 round-2 states (6 at p = 1 against the chump, which never bets or raises).
- The exception is rounding, not a construction error. Rerunning the native walk with p·(1 + 1e-14) moves its strategy by 4.6e-2, more than the 2.6e-2 gap to the history walk. Variant A's re-solves amplify rounding; variant B moves by about 1e-12 under the same change.

## Full budget (root 1000, re-solves 3000, full-game RNR 3000 iterations; worst seat)

| Model | p | full-game RNR \|ΔF\| / strategy gap | B+cbv | B+avg | A+cbv |
|---|---|---|---|---|---|
| chump | 0 | 0 / 0 | 1.1e-5 / 3.4e-2 | | |
| chump | 0.1 | 9.1e-6 / 2.8e-2 | 5.4e-5 / 0.21 | 3.4e-5 / 0.39 | 4.2e-3 / 0.35 |
| chump | 0.5 | 0 / 0 | 3.4e-6 / 1.6e-2 | 2.3e-6 / 1.9e-3 | 1.5e-5 / 9.7e-3 |
| chump | 1 | 0 / 0 | 0 / 1.1e-16 | | |
| perturbed | 0 | 0 / 0 | 1.1e-5 / 3.4e-2 | | |
| perturbed | 0.1 | 4.5e-6 / 1.9e-2 | 3.9e-5 / 0.76 | 3.9e-5 / 8.3e-2 | 7.8e-5 / 0.80 |
| perturbed | 0.5 | 0 / 0 | 4.3e-5 / 0.50 | 5.8e-5 / 0.50 | 1.8e-3 / 0.17 |
| perturbed | 1 | 0 / 0 | 1.1e-16 / 2.6e-11 | | |

- Each cell is |ΔF| / largest strategy difference between the history and the native run, worst seat.
- The full-game RNR is bit-identical at p = 0, 0.5 and 1, where the branch weights multiply exactly in floating point. At p = 0.1 the two weightings round differently.
- The walks drift apart even at p = 0, where nothing depends on p: two free-running solves that differ only in summation order separate over thousands of iterations (Leduc root game: 1e-15 after 10 iterations, 3e-4 after 100). Round-2 equilibria are not unique, so the largest per-infoset difference can reach 0.5–0.8 at infosets of little weight while F agrees.
- Variant A is again the outlier (4.2e-3 and 1.8e-3), consistent with its rounding amplification above.
- The history columns reproduce `2026-11-26_rnr_leduc_chump` and `_perturbed`: for example, the full-game RNR at p = 0.1 wins 1.0793 from the chump and 0.1165 from the perturbed model (mean over seats).

## Runtime

- Two local runs one after the other: chump 65 min 0 s (2026-11-26 15:34:32 to 16:39:32), perturbed 50 min 50 s (16:39:32 to 17:30:22). 12th Gen Intel i5-12450H, WSL2, numpy and JAX on CPU. They shared the CPU with the preflop runs until 17:17:06, so the times are upper bounds.
- History vs native at the full budget, both seats: full-game RNR 31–98 s vs 31–97 s; walks 95–252 s vs 90–242 s per variant. The native walk is faster in 12 of 14 walk rows. The CPU was shared, so these times are noisy.

## Checks

- All assertions passed in both runs (exit 0):
  1. native full and depth-limited RNR games under random strategies worth p·u(model) + (1 − p)·u(free) (largest error 1.1e-16 / 1.7e-16);
  2. native and history seat metrics of the reference Nash agree (largest gap 2.2e-16 / 1.1e-16);
  3. short budget: strategy difference below 1e-9 in every seat, or explained by the amplification control (1 seat);
  4. full budget: the metrics are printed and compared, with no assertion, because free-running solves drift.
- Deterministic; check 1 draws its random strategies from seed 0.
