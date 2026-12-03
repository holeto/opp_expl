# Per-hand (UNSAFE) RNR re-solving in the 10 BB preflop game, measured exactly

Details: `notes/hunl_unsafe_rnr.md`, section "2026-11-26: exact measurement in the 10 BB preflop game".

**Result: per-hand re-solving is far more exploitable than the joint RNR, and usually wins less from the model.** Every hand was re-solved on its own, our other hands fixed at the LP Nash (the blueprint's stand-in). The compound's exploitability is 3–17× the joint RNR's at the same p. F is lower at every p, and the value against the model is lower too except for the chump at p ≥ 0.3. The damage is in the SB seat (exploitability 0.12–0.29 BB/hand). This is the formulation of the first HUNL sweep, so its exploitability may be large.

## Compound vs joint RNR (BB per hand, mean over seats; row solves 300 DCFR iterations, joint RNR 1000)

| Model | p | Method | Value vs model | Exploitability | F |
|---|---|---|---|---|---|
| chump | 0.1 | joint RNR | +0.57854 | 4.18e-3 | +0.05409 |
| chump | 0.1 | per-hand from Nash | +0.54922 | 0.0614 | −0.00033 |
| chump | 0.3 | joint RNR | +0.64328 | 0.0176 | +0.18067 |
| chump | 0.3 | per-hand from Nash | +0.67786 | 0.1335 | +0.10988 |
| chump | 0.5 | joint RNR | +0.67764 | 0.0439 | +0.31686 |
| chump | 0.5 | per-hand from Nash | +0.71199 | 0.1484 | +0.28178 |
| perturbed | 0.1 | joint RNR | +0.13523 | 6.79e-4 | +0.01291 |
| perturbed | 0.1 | per-hand from Nash | +0.12961 | 0.0118 | +0.00234 |
| perturbed | 0.3 | joint RNR | +0.17154 | 9.34e-3 | +0.04493 |
| perturbed | 0.3 | per-hand from Nash | +0.14919 | 0.0605 | +0.00241 |
| perturbed | 0.5 | joint RNR | +0.18569 | 0.0178 | +0.08394 |
| perturbed | 0.5 | per-hand from Nash | +0.15757 | 0.0680 | +0.04480 |

- References: against the chump, a best response wins 0.7217 and the LP Nash 0.4341; against the perturbed model, 0.1884 and 0.1219.
- Per seat, the SB carries the damage: exploitability 0.121 / 0.262 / 0.289 (chump) and 0.024 / 0.121 / 0.119 (perturbed) at p = 0.1 / 0.3 / 0.5. The BB's is 5e-6 to 1.7e-2. Per-seat rows are in the logs.
- **Why.** Each row's gadget keeps every opponent hand at or below its value against the Nash, assuming the other rows stay at the Nash. Many SB hands deviate the same way (exploiting a caller), each within its own slack, and together they leave a range the free opponent exploits.

## Checks

- All six runs exited 0.
- **Check 1** (single rows re-solved with the joint RNR as parent): the largest drop in F over 80 rows per run is between 2e-8 and 5.2e-4 BB, all below 1e-3. A lone re-solved row keeps F, as the formulation predicts. Only combining the rows breaks it.
- The joint-RNR rows equal those of `2026-11-26_rnr_preflop_chump` / `_perturbed` at the same p (same code path).
- Deterministic.

## Runtime

- Six local processes in parallel, one thread each, 20:42–22:03 (about 81 min each). Most of it is the compound's 2652 row solves at about 1.6 s each.
