# Depth-limited RNR on the public tree, preflop HUNL (10 BB limp game), against a perturbed Nash

Details: `notes/safe_resolving.md`, section "2026-11-26: RNR on the public tree, Leduc reproduction and preflop HUNL". Derivation: `notes/rnr_resolve_derivation.md`.

**Result: depth-limited RNR on the public tree reproduces the full-game RNR trade-off against a mild leak.** The model is the sequence-form LP Nash with half of its folds facing an all-in turned into calls. With variant B and CBV alternative values, F is within 2.9e-5 BB of the full-game RNR in every seat and at every p, and re-solving never lowers F. At p = 0.1 we win 0.1360 BB/hand from the model (the LP Nash wins 0.1219, a best response 0.1884) at an exploitability of 7.9e-4. At p = 0.5 we keep 96% of the gain for 0.018.

## Trade-off (BB per hand, mean over both seats; root solve 300 iterations, re-solves 1000, full-game RNR 1000)

| p | Method | Value vs model | Exploitability | F | F − F_parent | F_full − F |
|---|---|---|---|---|---|---|
| 0 | full-game RNR | +0.12182 | 4.7e-6 | −0.00000 | | |
| 0 | depth-limited B+cbv | +0.12158 | 2.8e-5 | −0.00003 | +5.0e-6 | +2.3e-5 |
| 0.1 | full-game RNR | +0.13523 | 6.79e-4 | +0.01291 | | |
| 0.1 | depth-limited B+cbv | +0.13604 | 7.86e-4 | +0.01290 | +9.0e-7 | +1.4e-5 |
| 0.5 | full-game RNR | +0.18569 | 0.01781 | +0.08394 | | |
| 0.5 | depth-limited B+cbv | +0.18570 | 0.01782 | +0.08394 | +5.1e-8 | +2.7e-7 |
| 1 | full-game RNR | +0.18838 | 0.0572 | +0.18838 | | |
| 1 | depth-limited B+cbv | +0.18838 | 0.0568 | +0.18838 | +3.5e-8 | +1.3e-7 |

- Exploitability is that of our strategy alone (the seat's LP value minus our worst case), averaged over seats. F = p·(value vs model) + (1 − p)·(worst case).
- The model: a best response wins +0.26098 (SB) and +0.11577 (BB), mean +0.18838; the LP Nash wins +0.12187.
- Share of the gain from Nash to best response that RNR keeps: 21% at p = 0.1, 96% at p = 0.5.
- At p = 0.1 in the BB seat the compound and the full-game RNR sit at different points with the same F (+0.02999): the compound wins 0.0755 against 0.0738 and is worse off in the worst case by 1.9e-4. F is flat there at this accuracy.
- As with the chump, the depth-limited root solve equals the full-game solve iteration for iteration, so the parent is the full-game RNR at 300 iterations.
- Re-solved subgames: 1 of 2 in the SB seat (the SB does not act after shoving), 2 of 2 in the BB seat.
- Per-seat rows are in `run.log`.

## Variants at p = 0.1 and 0.5 (mean over seats; worst seat in brackets)

| p | Variant | Exploitability | F − F_parent | F_full − F | Max exceedance over alt |
|---|---|---|---|---|---|
| 0.1 | B+cbv | 7.859e-4 | +9.0e-7 (+5.3e-8) | +1.4e-5 | +4.0e-3 |
| 0.1 | B+avg | 7.859e-4 | +9.7e-7 (+1.7e-7) | +1.4e-5 | +4.0e-3 |
| 0.1 | A+cbv | 7.931e-4 | +1.9e-6 (+5.3e-8) | +1.3e-5 | +4.7e-3 |
| 0.5 | B+cbv | 0.01782 | +5.1e-8 (+1.4e-8) | +2.7e-7 | +6.0e-4 |
| 0.5 | B+avg | 0.01782 | +5.1e-8 (+1.5e-8) | +2.7e-7 | +0.13 |
| 0.5 | A+cbv | 0.01782 | +4.0e-8 (+1.4e-8) | +2.8e-7 | +6.0e-4 |

- The three variants agree to the solves' accuracy. B+avg's exceedance of 0.13 BB at p = 0.5 in the SB seat is measured against averaged cfvs, which lie below the CBVs; F does not suffer.
- Exceedances are in BB per unit of opponent mass. At p = 1 there is no unknown branch and nothing to exceed (`nan` in `run.log`).

## Runtime

- One local run, 50 min 41 s (2026-11-26 16:26:25 to 17:17:06), 12th Gen Intel i5-12450H, WSL2, numpy and JAX on CPU. It shared the CPU with `2026-11-26_rnr_leduc_public` for the whole run, so the times are upper bounds.
- LP of the game 41 s. Per p (both seats): full-game RNR 207–229 s; depth-limited walk 190–285 s per variant.

## Checks

- All assertions passed (exit 0):
  1. frozen model rows bit-identical inside every solve;
  2. full and depth-limited RNR games under random strategies worth p·u(model) + (1 − p)·u(free) in the full game (largest relative error 5.5e-15, both seats);
  3. p = 0: exploitability of the compound 3.2e-5 (SB) / 2.3e-5 (BB), below 1e-3; full-game solve 3.4e-6 / 6.0e-6;
  4. p = 1: |value − best-response value| against the model 3.1e-7 / 1.6e-9 (compound) and 4.5e-8 / 1.6e-9 (full RNR), below 1e-4;
  5. B+cbv: F ≥ F_parent − 1e-3 in each seat (smallest margin +1.3e-8, at p = 1 in the SB seat).
- The p = 0 rows do not depend on the model and equal those of `2026-11-26_rnr_preflop_chump`, apart from the value against the model.
- Deterministic; no seeds.
