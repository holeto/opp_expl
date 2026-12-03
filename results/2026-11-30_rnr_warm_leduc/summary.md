# Warm-started RNR gadget re-solves on Leduc

Details: `notes/safe_resolving.md`, section "2026-11-30: warm-started RNR re-solves on Leduc".

**Result: warm starts help only at small budgets, and can end worse at larger ones.**
- Policy warm starts reach the full-game RNR objective much faster at 10–30 iterations per re-solve. At 10 iterations, policy10 is 5–9× closer to the target than a cold start and policy100 is 80–350× closer.
- From about 100 iterations on, there is no consistent winner. At 100–1000 iterations policy10 ends further from the target than cold in 6 of the 15 (model, p, budget) cells, by 1.1–2.3×. Policy100 ends 10× further at perturbed, p = 0.1, 1000 iterations: it stalls near the parent.
- Brown & Sandholm's regret warm start (regret10) is worse than cold in 16 of the 20 cells up to 300 iterations.
- At 3000 iterations every start is within 4e-4 of the target.

## Gap to the full-game RNR objective, F_full − F (mean of the two seats; best start in bold)

Root solve 1000 iterations; full-game RNR 3000 iterations. p = 0 does not depend on the model, and both runs gave identical rows.

| Model | p | Iters | cold | regret10 | policy10 | policy100 |
|---|---|---|---|---|---|---|
| either | 0 | 10 | 4.0e-01 | 4.0e-01 | 8.6e-02 | **2.7e-03** |
|  |  | 30 | 4.9e-02 | 2.3e-01 | 1.9e-02 | **3.4e-03** |
|  |  | 100 | 5.5e-03 | 2.5e-02 | 3.2e-03 | **2.6e-03** |
|  |  | 300 | 7.1e-04 | 3.4e-03 | **5.8e-04** | 6.4e-04 |
|  |  | 1000 | 3.3e-04 | 3.1e-04 | **2.0e-04** | 3.8e-04 |
|  |  | 3000 | 1.3e-04 | 1.4e-04 | **1.0e-04** | 1.7e-04 |
| perturbed | 0.1 | 10 | 3.9e-01 | 3.5e-01 | 6.6e-02 | **2.3e-03** |
|  |  | 30 | 4.4e-02 | 2.2e-01 | 1.8e-02 | **3.3e-03** |
|  |  | 100 | 4.6e-03 | 2.6e-02 | 5.2e-03 | **1.9e-03** |
|  |  | 300 | 1.7e-03 | 2.0e-03 | **8.6e-04** | 1.6e-03 |
|  |  | 1000 | **2.3e-04** | 5.8e-04 | 5.2e-04 | 2.2e-03 |
|  |  | 3000 | 1.6e-04 | **1.5e-04** | 1.6e-04 | 2.4e-04 |
| perturbed | 0.5 | 10 | 1.5e-01 | 2.6e-01 | 1.7e-02 | **6.0e-04** |
|  |  | 30 | 3.1e-02 | 7.6e-02 | 9.3e-03 | **9.1e-04** |
|  |  | 100 | 2.3e-03 | 9.6e-03 | 1.6e-03 | **8.3e-04** |
|  |  | 300 | 5.1e-04 | 8.4e-04 | 7.6e-04 | **2.4e-04** |
|  |  | 1000 | 2.0e-04 | 2.0e-04 | 1.8e-04 | **1.8e-04** |
|  |  | 3000 | **1.3e-04** | 1.4e-04 | 1.5e-04 | 1.3e-04 |
| chump | 0.1 | 10 | 2.9e-01 | 3.8e-01 | 6.3e-02 | **8.2e-04** |
|  |  | 30 | 4.4e-02 | 1.9e-01 | 1.5e-02 | **1.4e-03** |
|  |  | 100 | 5.2e-03 | 2.8e-02 | 3.4e-03 | **2.1e-03** |
|  |  | 300 | **1.0e-03** | 3.8e-03 | 1.6e-03 | 1.4e-03 |
|  |  | 1000 | **4.2e-04** | 7.1e-04 | 5.2e-04 | 8.5e-04 |
|  |  | 3000 | 2.5e-04 | **2.1e-04** | 3.3e-04 | 3.8e-04 |
| chump | 0.5 | 10 | 1.5e-01 | 1.4e-01 | 2.1e-02 | **1.8e-03** |
|  |  | 30 | 1.9e-02 | 4.7e-02 | 8.0e-03 | **1.4e-03** |
|  |  | 100 | 3.2e-03 | **2.8e-03** | 4.9e-03 | 5.3e-03 |
|  |  | 300 | 1.0e-03 | 1.2e-03 | 7.4e-04 | **7.1e-04** |
|  |  | 1000 | 4.1e-04 | 3.4e-04 | **2.5e-04** | 2.5e-04 |
|  |  | 3000 | **3.4e-05** | 1.0e-04 | 3.8e-05 | 1.8e-04 |

- F is the RNR objective p·(value against the model) + (1 − p)·(value against a best response). Each cell rounds the mean of the two seats; ties are broken on the unrounded value.
- At p = 0 the gap equals the exploitability of our strategy to within the full-game RNR's own error (≤ 2e-5).
- Iterations are counted after the warm start: a warm-started re-solve does the same number of CFR iterations as a cold one.
- The exploitability of our strategy alone is printed in the logs (column expl). At p > 0 it is not a convergence measure, because the target has positive exploitability. It moves with F. Example: perturbed, p = 0.1, 1000 iterations: cold 7.3e-4, policy10 1.1e-3, policy100 3.0e-3, target 6.4e-4 at 3000 iterations.

## Checks

- Both runs completed (exit 0) in 29.5 min each, concurrently: 72 rows of per-seat results per run, 3 p × 6 budgets × 4 starts.
- The root solve is memoised, so every start re-solves under the same parent.
- The p = 0 rows of the two runs are identical, as they must be: the model has no weight there.
- Not measured: warm starts in HUNL. On an H200 CFR is about 4 s of a 15 s postflop solve (`2026-11-30_rnr_full_timing`), so warm starts could save at most that part.
