# Alternative values for the RNR gadget, 10 BB preflop: `cbv` vs `avg` vs `prof` vs `mix`

Details: `notes/subgame_cfv_options.md`, section "2026-12-02: 10 BB preflop comparison of the alternative values".

**Result: averaged cfvs (`avg`) and `mix` give the same re-solves as CBVs. The pure profile value (`prof`) does not.** In the BB seat most opponent hands almost never limp into the re-solved subgame. There the opponent's average continuation is close to the uniform default, so `prof` sits far below the CBV, and the re-solve loses F against its own parent: up to 1.4e-3 BB/hand in the mean over seats, and 2.8e-3 in the worst seat. Replacing `prof` by the CBV on hands with parent reach below 0.01 (`mix`) removes this.

- **On hands that do reach the cut, `prof` is closer to the CBV than `avg`.** Its cost term is below `avg`'s in 14 of 15 SB-seat cases, where every hand reaches, and `mix`'s is at or below `avg`'s in every BB-seat case.
- **`avg` does exceed the CBV**, as the DCFR argument allows. This happens in the SB seat, where the free opponent's only decision below the cut is its leaf continuation: up to +4.4e-3 BB per unit of our mass with a 30-iteration parent and +1.4e-4 with 300. The excess is at most 3.2e-5 BB/hand in the bound and does not show in F.

10 BB limp game, depth-limited RNR walk of `rnr_preflop.py` (root solve cut after the SB's first action, exact normal-form leaves, variant-B re-solves with 1000 iterations), parent solved for 30, 100 or 300 iterations. Each alternative value re-solves from the same parent. BB per hand, mean over the two seats.

## F − F_parent of the re-solved compound (mean over seats)

| Model | p | Parent iters | cbv | avg | prof | mix | expl, cbv | expl, prof |
|---|---|---|---|---|---|---|---|---|
| perturbed | 0 | 30 | +7.1e-04 | +8.2e-04 | +4.8e-04 | +7.2e-04 | 2.39e-03 | 2.62e-03 |
| | | 100 | +8.1e-05 | +8.1e-05 | −5.6e-04 | +8.5e-05 | 1.59e-04 | 8.03e-04 |
| | | 300 | +5.0e-06 | +4.8e-06 | −5.8e-04 | +5.0e-06 | 2.76e-05 | 6.15e-04 |
| | 0.1 | 30 | +4.2e-04 | +4.3e-04 | +2.7e-05 | +4.3e-04 | 2.97e-03 | 3.93e-03 |
| | | 100 | +2.7e-05 | +2.8e-05 | −4.9e-04 | +2.8e-05 | 1.27e-03 | 2.66e-03 |
| | | 300 | +9.0e-07 | +9.7e-07 | −5.3e-04 | +9.5e-07 | 7.86e-04 | 2.36e-03 |
| | 0.5 | 30 | +3.7e-05 | +3.9e-05 | −1.1e-03 | +3.8e-05 | 1.73e-02 | 1.69e-02 |
| | | 100 | +1.2e-06 | +1.2e-06 | −1.1e-03 | +1.2e-06 | 1.78e-02 | 1.75e-02 |
| | | 300 | +5.1e-08 | +5.1e-08 | −1.1e-03 | +5.1e-08 | 1.78e-02 | 1.75e-02 |
| chump | 0.1 | 30 | +4.8e-05 | +5.9e-05 | −1.3e-03 | +5.3e-05 | 5.45e-03 | 4.96e-03 |
| | | 100 | +2.1e-06 | +2.0e-06 | −1.4e-03 | +2.2e-06 | 4.21e-03 | 3.83e-03 |
| | | 300 | +6.9e-08 | +7.0e-08 | −1.4e-03 | +4.3e-08 | 4.20e-03 | 3.83e-03 |
| | 0.5 | 30 | +4.9e-05 | +6.4e-05 | −4.1e-04 | +5.8e-05 | 4.69e-02 | 4.72e-02 |
| | | 100 | +2.1e-06 | +1.3e-06 | −4.6e-04 | +2.1e-06 | 4.43e-02 | 4.46e-02 |
| | | 300 | +7.0e-08 | +7.5e-08 | −4.8e-04 | +7.6e-08 | 4.42e-02 | 4.45e-02 |

- **The p = 0 rows are the same for both models,** apart from the value against the model, which F does not use at p = 0. Only the perturbed rows are shown.
- **All four start from the same parent,** so differences in F − F_parent are differences in F:
  - `avg` minus `cbv`: between 0 and +1.2e-4 with a 30-iteration parent, within ±1.1e-6 at 100 and ±2e-7 at 300;
  - `mix` minus `cbv`: between 0 and +1.8e-5, and within ±5e-8 at 300;
  - per seat, `avg` and `mix` are within −2.6e-4 to +3.2e-4 of `cbv` at 30 iterations.
- **`prof` lowers F against the parent** in every case with a parent of 100 or more iterations. These losses stay within the bound, whose cost term for `prof` is 0.015–0.19 BB/hand (table below).
- **At p = 0 the strict gadget makes the compound more exploitable** (6.1e-4 against 2.8e-5 at 300 iterations). A likely reading, not measured here: many `prof` constraints are below anything a re-solved strategy can achieve, so the re-solve gives up other hands to push those down, the unsatisfiable-gadget effect seen in Goofspiel. With `prof` the compound is less exploitable in two cases (perturbed at p = 0.5, chump at p = 0.1), but it wins less from the model there, so F is still lower. In the others (perturbed at p = 0 and 0.1, chump at p = 0.5) it is more exploitable.
- **The 300-iteration `cbv` and `avg` rows reproduce `2026-11-26_rnr_preflop_perturbed` to every printed digit** (p = 0.1: F − F_par +9.04e-7 and +9.67e-7, exploitability 7.859e-4; p = 0.5: +5.06e-8, +5.08e-8). So the code changes did not alter them.

## The values per re-solved subgame (the limp subgame)

Gaps are in BB per unit of our parent mass m(j). Costs are the bound's term (1 − p)·Σ_j m(j)·(cbv(j) − alt(j)) in BB per hand. A negative excess of `avg` over the CBV lowers its cost. "Rare" counts the opponent hands with free parent reach below 0.01 at the cut: in the SB seat the opponent has not acted yet, so it has none.

| Model | p | Parent iters | Seat | max(avg − cbv) | cost avg | max(prof − cbv) | cost prof | rare | cost mix |
|---|---|---|---|---|---|---|---|---|---|
| perturbed | 0 | 30 | SB | +4.4e-03 | 4.3e-03 | −6.2e-06 | 2.5e-03 | 0 | 2.5e-03 |
| | | | BB | −7.3e-07 | 2.5e-03 | −7.5e-06 | 1.5e-02 | 378 | 2.5e-03 |
| | | 100 | SB | −7.7e-05 | 3.6e-04 | −1.6e-06 | 2.8e-04 | 0 | 2.8e-04 |
| | | | BB | −2.0e-08 | 7.6e-05 | −2.1e-07 | 1.5e-02 | 896 | 5.0e-05 |
| | | 300 | SB | +1.3e-04 | 4.6e-05 | −5.1e-08 | 4.0e-05 | 0 | 4.0e-05 |
| | | | BB | −7.6e-10 | 3.0e-06 | −7.9e-09 | 1.6e-02 | 962 | 1.8e-06 |
| | 0.1 | 30 | SB | −2.6e-03 | 3.2e-03 | −1.3e-05 | 1.7e-03 | 0 | 1.7e-03 |
| | | | BB | −7.3e-07 | 1.3e-03 | −7.1e-06 | 3.6e-02 | 644 | 1.4e-04 |
| | | 100 | SB | +7.8e-05 | 3.2e-04 | −1.5e-06 | 2.7e-04 | 0 | 2.7e-04 |
| | | | BB | −2.0e-08 | 4.0e-05 | −1.5e-07 | 3.5e-02 | 918 | 9.3e-07 |
| | | 300 | SB | +1.4e-04 | 3.9e-05 | −5.0e-08 | 3.7e-05 | 0 | 3.7e-05 |
| | | | BB | +5.1e-05 | 6.7e-06 | −4.6e-09 | 3.4e-02 | 980 | 9.6e-09 |
| | 0.5 | 30 | SB | +3.4e-03 | 2.0e-04 | −1.8e-05 | 9.6e-05 | 0 | 9.6e-05 |
| | | | BB | +6.6e-05 | 1.0e-04 | −6.2e-06 | 1.2e-01 | 856 | 1.9e-05 |
| | | 100 | SB | −3.3e-03 | 1.2e-05 | −3.2e-06 | 3.9e-06 | 0 | 3.9e-06 |
| | | | BB | −2.0e-08 | 2.9e-06 | −1.6e-07 | 1.2e-01 | 900 | 1.5e-07 |
| | | 300 | SB | −3.3e-03 | 4.5e-07 | −1.2e-07 | 1.4e-07 | 0 | 1.4e-07 |
| | | | BB | −7.6e-10 | 1.1e-07 | −5.9e-09 | 1.2e-01 | 906 | 4.2e-09 |
| chump | 0.1 | 30 | SB | +1.0e-03 | 7.2e-04 | −4.2e-06 | 5.1e-04 | 0 | 5.1e-04 |
| | | | BB | +2.4e-05 | 1.9e-04 | −9.4e-06 | 1.9e-01 | 860 | 4.0e-05 |
| | | 100 | SB | +2.6e-04 | 5.6e-05 | −8.1e-07 | 4.8e-05 | 0 | 4.8e-05 |
| | | | BB | −2.0e-08 | 5.6e-06 | −2.0e-07 | 1.9e-01 | 925 | 2.5e-07 |
| | | 300 | SB | +5.4e-05 | 8.2e-06 | −3.0e-08 | 7.2e-06 | 0 | 7.2e-06 |
| | | | BB | −7.6e-10 | 2.1e-07 | −5.3e-09 | 1.9e-01 | 934 | 1.4e-08 |
| | 0.5 | 30 | SB | +2.9e-03 | 3.7e-04 | −1.5e-05 | 2.3e-04 | 0 | 2.3e-04 |
| | | | BB | −7.3e-07 | 9.2e-05 | −6.1e-06 | 1.1e-01 | 872 | 1.0e-05 |
| | | 100 | SB | +7.3e-04 | 3.7e-05 | −4.5e-07 | 3.1e-05 | 0 | 3.1e-05 |
| | | | BB | −2.0e-08 | 2.7e-06 | −1.5e-07 | 1.1e-01 | 916 | 1.5e-07 |
| | | 300 | SB | +1.0e-04 | 5.7e-06 | −1.8e-08 | 6.3e-06 | 0 | 6.3e-06 |
| | | | BB | −7.6e-10 | 1.8e-07 | −5.5e-09 | 1.1e-01 | 923 | 4.0e-09 |

- **In the BB seat almost all of `prof`'s cost comes from the rare hands** (e.g. perturbed, p = 0.1, 300 iterations: 3.36e-2 of 3.36e-2 BB/hand). The 300-iteration parents limp with only 346–420 of the 1326 SB hands at reach 0.01 or more.
- **`mix` is the CBV on most hands of the BB-seat limp subgame,** so its match with `cbv` there is partly by construction. What it adds is the remaining hands: on those `prof` costs at most `avg`'s cost in every BB-seat case, and in the SB seat (no rare hands) in 14 of 15 cases. The exception is chump, p = 0.5, 300 iterations: 6.3e-6 against 5.7e-6, where `avg`'s cost is lowered by its excess over the CBV.
- **`avg` exceeds the CBV mostly in the SB seat,** where the free opponent (the BB) has not acted above the cut: up to +4.4e-3 BB/unit at 30 iterations and +1.0e-4 to +1.4e-4 at 300. Its excess cost is at most 3.2e-5 BB/hand (chump, p = 0.5, 30 iterations) and 1.5e-6 at 300 iterations. In the BB seat it is at most +6.6e-5 BB/unit.
- The shove subgame (re-solved only in the BB seat, since the SB does not act after shoving) has zero cost for all values in every case; `pool_output.txt` omits its rows. The opponent has no decision below that cut, so every value equals the CBV up to rounding.

## Runtime

- One local run of 6 processes in parallel (one per model and p, 2 BLAS threads each), 2026-12-02 10:00:50 to 10:42:48: 42 min wall time. 12th Gen Intel i5-12450H, WSL2, numpy and JAX on CPU. The processes shared the CPU, so the times are upper bounds.
- Per part, both seats: full-game RNR 116–254 s; one walk (one parent budget and alternative value, 1000-iteration re-solves) 67–290 s. The first walk of each budget includes its root solve, which is reused for the other three values.

## Checks

- All 6 processes exited 0 and passed the assertion `prof ≤ cbv` for every opponent hand (largest (prof − cbv)/max|cbv| 0.0).
- The p = 0 runs of the two models agree in every column except the value against the model.
- The 300-iteration `cbv` and `avg` rows equal `2026-11-26_rnr_preflop_perturbed`.
- Deterministic; no seeds.
- Not tested: rollout noise in the values, per-card values (the limp game has no card after preflop), and `rnr_range_cfr` (the HUNL solver, which still has no averaged leaf cfvs).
