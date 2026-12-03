# Depth-limited RNR on the public tree, preflop HUNL (10 BB limp game), against the always-call chump

Details: `notes/safe_resolving.md`, section "2026-11-26: RNR on the public tree, Leduc reproduction and preflop HUNL". Derivation: `notes/rnr_resolve_derivation.md`.

**Result: depth-limited RNR on the public tree reproduces the full-game RNR trade-off in the preflop game.** Showdowns pay stake·EV with the Monte Carlo equity matrix. With variant B and CBV alternative values, F is within 2.9e-5 BB of the full-game RNR in every seat and at every p, and re-solving never lowers F. At p = 0.1 we win 0.5787 BB/hand from the chump (the LP Nash wins 0.4341, a best response 0.7217): half the exploitation gain, at an exploitability of 4.2e-3 BB/hand.

## Trade-off (BB per hand, mean over both seats; root solve 300 iterations, re-solves 1000, full-game RNR 1000)

| p | Method | Value vs model | Exploitability | F | F − F_parent | F_full − F |
|---|---|---|---|---|---|---|
| 0 | full-game RNR | +0.43398 | 4.7e-6 | −0.00000 | | |
| 0 | depth-limited B+cbv | +0.43201 | 2.8e-5 | −0.00003 | +5.0e-6 | +2.3e-5 |
| 0.1 | full-game RNR | +0.57854 | 4.18e-3 | +0.05409 | | |
| 0.1 | depth-limited B+cbv | +0.57865 | 4.20e-3 | +0.05409 | +6.9e-8 | +2.9e-6 |
| 0.5 | full-game RNR | +0.67764 | 0.0439 | +0.31686 | | |
| 0.5 | depth-limited B+cbv | +0.67787 | 0.0442 | +0.31686 | +7.0e-8 | +2.2e-6 |
| 1 | full-game RNR | +0.72174 | 0.526 | +0.72174 | | |
| 1 | depth-limited B+cbv | +0.72174 | 0.526 | +0.72174 | +3.9e-8 | +6.3e-8 |

- Exploitability is that of our strategy alone (the seat's LP value minus our worst case), averaged over seats. F = p·(value vs model) + (1 − p)·(worst case).
- The model: a best response wins +0.72174 in each seat; the LP Nash wins +0.43414. LP game value −0.025627 BB to the SB.
- Share of the gain from Nash to best response that RNR keeps: 50% at p = 0.1, 85% at p = 0.5.
- The root solve is cut after the SB's first action. Each leaf's pure strategies are exactly one decision's actions, so the depth-limited root solve equals the full-game solve iteration for iteration. The parent is therefore the full-game RNR at 300 iterations, and the test is mainly of the gadget re-solves.
- Re-solved subgames: 1 of 2 in the SB seat (the SB does not act after shoving), 2 of 2 in the BB seat. The exception is p = 1 in the BB seat, with 1 of 2: the chump never shoves, so the shove subgame has no weight.
- Per-seat rows are in `run.log`.

## Variants at p = 0.1 and 0.5 (mean over seats; worst seat in brackets)

| p | Variant | Exploitability | F − F_parent | F_full − F | Max exceedance over alt |
|---|---|---|---|---|---|
| 0.1 | B+cbv | 4.198e-3 | +6.9e-8 (+2.9e-8) | +2.9e-6 | +1.2e-4 |
| 0.1 | B+avg | 4.198e-3 | +7.0e-8 (+3.2e-8) | +2.9e-6 | +1.2e-3 |
| 0.1 | A+cbv | 4.202e-3 | −2.3e-6 (−4.7e-6) | +5.3e-6 | +8.2e-5 |
| 0.5 | B+cbv | 0.04416 | +7.0e-8 (+4.2e-8) | +2.2e-6 | +5.1e-5 |
| 0.5 | B+avg | 0.04416 | +7.5e-8 (+5.2e-8) | +2.2e-6 | +4.0e-3 |
| 0.5 | A+cbv | 0.04416 | +4.9e-8 (+4.2e-8) | +2.2e-6 | +5.1e-5 |

- All three variants agree to the solves' accuracy here. Variant A is the only one to lower F (−4.7e-6 in the BB seat at p = 0.1), as it carries no guarantee; the drop is within the solve error.
- Exceedances are in BB per unit of opponent mass. At p = 1 there is no unknown branch and nothing to exceed (`nan` in `run.log`).

## Runtime

- One local run, 51 min 53 s (2026-11-26 15:34:32 to 16:26:25), 12th Gen Intel i5-12450H, WSL2, numpy and JAX on CPU. It shared the CPU with `2026-11-26_rnr_leduc_public` for the whole run, so the times are upper bounds.
- About 150 ms per PSCFR iteration (two traversals over 1326 × 2652 float64 matrices). The budgets are a third of the Leduc runs' for that reason.
- LP of the game 43 s. Per p (both seats): full-game RNR 223–233 s; depth-limited walk 180–297 s per variant.

## Checks

- All assertions passed (exit 0):
  1. frozen model rows bit-identical inside every solve;
  2. full and depth-limited RNR games under random strategies worth p·u(model) + (1 − p)·u(free) in the full game (largest relative error 8.7e-15, both seats);
  3. p = 0: exploitability of the compound 3.2e-5 (SB) / 2.3e-5 (BB), below 1e-3; full-game solve 3.4e-6 / 6.0e-6;
  4. p = 1: |value − best-response value| against the model 1.3e-7 / 2.2e-9 (compound) and 3.5e-9 / 2.2e-9 (full RNR), below 1e-4;
  5. B+cbv: F ≥ F_parent − 1e-3 in each seat (smallest margin 0, at p = 1 in the SB seat).
- The p = 0 rows do not depend on the model and equal those of `2026-11-26_rnr_preflop_perturbed`, apart from the value against the model.
- Deterministic; no seeds.
