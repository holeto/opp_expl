# Experiment results

One folder per experiment, named `<run date>_<name>`. Each folder holds:

- **`config.yaml`**: what was run, with these keys:
  - `question`, `checkpoint`, `opponent`, and `agent` (the settings that are not CLI flags).
  - `code`: the code version.
  - `jobs`: SLURM job IDs, dates, resources and final state.
  - `variants`: one entry per variant, with:
    - `command`: the exact CLI call per seed.
    - `seeds`, `hands_per_seed`, `total_hands`.
    - `resolved_args`: every argument with its argparse default filled in.
    - `evaluation`: the AIVAT command, where one was run.
  - `pooling`: how the per-seed logs were combined.
  - `raw_data`: where the per-hand logs and solves are.
- **`summary.md`**: the result tables and run checks. `notes/br_against_slumbot.md` has the discussion; each summary names its section there.
- **`pool.py`** (where one exists): the script that produced the summary from the raw logs. Run it from the project root unless its config says otherwise.

Commands name the CLI only. The scripts are in `scripts/policy_gradient/` and run as `uv run python scripts/policy_gradient/<script> ...`.

## Code versions

Runs used the working tree synced to the cluster, and no commit hash was logged. So `code` gives:

- `after_commit`: the last commit before the run.
- `committed_in`: the first commit after it, which contains the run's code.

Both are inferred from dates. From now on, a run should log `git rev-parse HEAD` and `git status --short` with its output.

## Experiments: DLBR (re-solver) and LBR against Slumbot

| Folder | What | Headline (mbb/hand, ±95%) |
|---|---|---|
| `2026-11-09_resolve_slumbotcom_1000` | re-solver vs slumbot.com, 1000 hands | +1929 ± 1373 (AIVAT) |
| `2026-11-10_resolve_local_1000` | re-solver vs LocalSlumbot, 1000 hands | +2678 ± 1227 (AIVAT) |
| `2026-11-11_base_vs_call2_1000` | base vs call2, 1000 hands each | base +3435 ± 1442, call2 +1922 ± 1192 (AIVAT) |
| `2026-11-11_checkdown_1000` | cd_base vs cd_call2, 1000 hands each | cd_base +2887 ± 1460, cd_call2 +2779 ± 1239 (AIVAT) |
| `2026-11-12_checkdown_10k` | cd_base vs cd_call2, 10 000 hands each | cd_base +2337 ± 504, cd_call2 +2864 ± 488 (AIVAT) |
| `2026-11-13_cd_call2_100k` | cd_call2, 100 000 hands | +2874 ± 169 (raw) |
| `2026-11-13_base_100k` | base, 100 000 hands (before the `_point` fix) | +2605 ± 211 (raw) |
| `2026-11-19_base_fix_100k` | base, 100 000 hands (with the fix) | +2694 ± 210 (raw) |
| `2026-11-19_lbr_100k` | LBR fc/fcpa/bins vs LocalSlumbot, 100 000 hands each | fcpa 3-4 +1892 ± 157, bins 3-4 +2258 ± 161 (raw) |
| `2026-11-19_lbr_chumps_rounds34` | LBR vs the paper's chumps, rounds 3-4 (local) | always call fcpa 48.9 ± 1.0 BB/hand (paper 49.0) |
| `2026-11-19_lbr_chumps_rounds14` | LBR vs the raising chumps, rounds 1-4 | see summary; the raising chumps don't match the paper |
| `2026-11-24_lbr_fcpa14_100k` | LBR fcpa 1-4 vs LocalSlumbot, 100 000 hands | +1683 ± 211 (raw; Milec 1388 ± 150) |
| `2026-11-24_lbr_chumps_bb` | LBR vs chumps with raises in BB, and a chump uniform over every legal action | uniform (chips) matches the paper's random chump in all 4 cells, e.g. fcpa 3-4 80.2 ± 1.8 BB/hand (paper 80.7) |

The 100k runs and the LocalSlumbot rows of `2026-11-19_lbr_100k` use seeds 2000–2399. They play the same deals, so they compare deal by deal.

## Experiments: safe depth-limited re-solving

These commands are in `scripts/` rather than `scripts/policy_gradient/`.

| Folder | What | Headline |
|---|---|---|
| `2026-11-25_goofspiel3_resolve` | nested Resolve-gadget re-solving on Goofspiel 3 (descending), exact normal-form leaves, from uniform | compound NashConv 1.2e-2 at 10 iterations per solve, 5.0e-10 at 3000 (pure Nash: 0) |
| `2026-11-25_leduc_resolve` | Leduc: round-1 solve with normal-form leaves, Resolve-gadget re-solves of all round-2 states, vs an LP Nash | compound NashConv 0.88 at 10 iterations per solve, 1.7e-4 at 3000; loses 1.2e-6 chips to the reference; no-gadget control 0.10 |
| `2026-11-26_rnr_leduc_chump` | Leduc: depth-limited RNR (round-1 solve + RNR gadget re-solves of round 2) vs always-call chump, p = 0, 0.1, 0.5, 1 | p = 0.1: wins 1.079 (Nash 0.645, BR 1.467) at exploitability 0.010; F within 2.5e-4 of full-game RNR at every p |
| `2026-11-26_rnr_leduc_perturbed` | same vs the LP Nash with half its round-2 folds turned into calls | p = 0.1: wins 0.117 (Nash 0.098, BR 0.560) at exploitability 6.5e-4; F within 1.7e-4 of full-game RNR at every p |
| `2026-11-26_rnr_leduc_public` | Leduc: native public-tree RNR vs the history-game RNR, both models, full-game and depth-limited | 10 iterations: strategies agree to 4.2e-13 (1 seat of variant A explained by rounding amplification); full budget: F agrees to 5.8e-5 (variant B) |
| `2026-11-26_rnr_preflop_chump` | preflop HUNL 10 BB limp game (stake·EV showdowns): depth-limited RNR on the public tree vs always-call chump | p = 0.1: wins 0.579 BB/hand (Nash 0.434, BR 0.722) at exploitability 4.2e-3; F within 2.9e-5 of full-game RNR |
| `2026-11-26_rnr_preflop_perturbed` | same vs the LP Nash with half its folds facing an all-in turned into calls | p = 0.5: wins 0.186 BB/hand (Nash 0.122, BR 0.188) at exploitability 0.018; F within 2.9e-5 of full-game RNR |
| `2026-11-26_rnr_preflop_rows` | **UNSAFE** per-hand RNR re-solving (held hand only, other hands at the LP Nash) in the 10 BB preflop game, measured exactly vs the joint RNR | exploitability 3–17× the joint RNR's (e.g. perturbed p = 0.3: 0.061 vs 0.0093 BB/hand) and lower F at every p |
| `2026-11-27_rnr_unsafe_sweep` | **UNSAFE** per-hand RNR re-solving vs LocalSlumbot, p = 0.05–0.5, 1000 hands each (base-fix's deals) | −1657 to +276 mbb/hand (raw, ±~2000), 4.5–6.4 BB/hand below base-fix on the same deals at every p: variant B's free branch outweighs the model after the flop |
| `2026-11-30_rnr_full_timing` | full-range (safe) RNR re-solving vs LocalSlumbot, p = 0.2: time per hand on CPU, V100, H200, caches off / on (10 hands each) | 27 s/hand on an H200 with caches (V100 66, CPU 374); about 20 s once the preflop cache is warm; leaf tables never reused |
| `2026-11-30_rnr_full_share_h200` | full-range RNR re-solving: 1–8 processes sharing one H200, 16 or 32 CPUs (24 hands each) | 8 processes: 853 hands per GPU-hour with 16 CPUs, 1035 with 32, vs 202 for 1 process; CPU-bound beyond 4–6 processes, GPU at most 63% busy |
| `2026-11-30_rnr_warm_leduc` | Leduc: RNR gadget re-solves warm-started from the parent (regret and policy modes, weight 10 / 100) vs cold, p = 0, 0.1, 0.5, both models, 10–3000 iterations | policy warm starts 5–350× closer to full-game RNR at 10 iterations; no consistent gain from 100 on, policy100 10× worse at 1000 (perturbed, p = 0.1); regret mode worse than cold |
| `2026-12-01_slumbot_rollouts_bench` | full-range RNR re-solving: Slumbot (known-branch) leaf rollout throughput vs games per call, V100 vs H200, 16 games per cell | at 4096 games per call: H200 25k games/s preflop, 36k flop; V100 9.7k, 13k (2.6–2.7×); flat above 4096, host-bound; the 65 536 slowdown is padding |
| `2026-12-02_rnr_preflop_alt` | 10 BB preflop RNR walk: gadget alternative values `cbv` vs iteration-averaged cfvs (`avg`) vs the parent's average-profile value (`prof`, and `mix` = CBV for hands of parent reach < 0.01), parents of 30/100/300 iterations, both models, p = 0/0.1/0.5 | `avg` and `mix` match `cbv`: mean F within +1.2e-4 at a 30-iteration parent, 1.1e-6 at 100, 2e-7 at 300; pure `prof` costs up to 1.4e-3 BB/hand of mean F (hands that rarely reach the cut); `avg` exceeds the CBV by up to 4.4e-3 BB per unit of our mass, harmless here |
| `2026-12-02_rnr_full_alt_bench` | full-range RNR vs LocalSlumbot, p = 0.2, H200, 100 hands each: gadget alt as the CBV against our range at the blueprint (`cbv`) vs the previous solve's profile value per card with the opponent's iteration-only average (`prof_cf`) | warmed up, `prof_cf` 0.08 s per postflop solve vs `cbv` mean 0.47 s, median 0.05 s: the CBV's cost is mostly JAX compilation, so the 5.5 s/hand of `2026-11-30_rnr_full_timing` was compile time; solve time per hand 11.9 vs 11.0 s; `prof_cf` 8–13 chips per unit below the CBV |
| `2026-12-03_rnr_padded_cfr_h200` | full-range RNR vs LocalSlumbot, p = 0.2, H200, 100 hands: CFR and CBV on padded trees that compile once per size, vs the same run before | solve time 7.1 s per hand (before 11.9 s): CFR 0.38 s per solve (3.01 s), CBV 0.09 s (1.33 s); 2 compiles each |
| `2026-12-03_rnr_cpp_rollouts_h200` | the same run with the Slumbot leaf rollouts in multithreaded C++, 4096 and 16 384 games per rollout call | solve time 3.6 s per hand, 3.0 s at 16 384 (before 7.1 s); Slumbot rollouts 0.65 s per hand (3.98 s) |
| `2026-12-04_rnr_share_h200` | full-range RNR vs LocalSlumbot, p = 0.2, C++ rollouts: 1, 2 and 4 processes sharing one H200 (100 hands each) | 1277, 1870 and 2376 hands per GPU-hour; 100 000 hands about 39 GPU-hours |
| `2026-12-04_rnr_full100k_p0.2` | full-range (safe) RNR vs LocalSlumbot, p = 0.2, 100 000 hands on base-fix's deals, solves saved | +199 ± 153 mbb/hand (raw), 2495 ± 224 below base-fix (paired by deal); 51 GPU-hours |
| `2026-12-07_rnr_full100k_p1` | full-range RNR vs LocalSlumbot, p = 1 (best response to Slumbot's model by the full-range method), same 100 000 deals, solves saved | +2146 ± 223 mbb/hand (raw); paired by deal 548 ± 255 below base-fix, 1947 ± 225 above p = 0.2 |
| `2026-12-08_dlbr_full_p0.2_10k` | DLBR (base-fix's re-solver with the agent as exact model above 1% of its mass) against the full-range RNR agent at p = 0.2, env match, 10 000 duplicate hands | exploiter +6310 ± 945 mbb/hand (raw; duplicate ± 831), std 48.2 BB/hand |
| `2026-12-09_dlbr_full_p1_10k` | DLBR against the full-range RNR agent at p = 1, same 10 000 duplicate hands as the p = 0.2 DLBR run | exploiter +33 941 ± 2366 mbb/hand (raw), std 120.7 BB/hand; 27 631 ± 2299 more than against p = 0.2 (paired by deal) |
| `2026-12-10_rnr_full100k_p0` | full-range safe re-solving vs LocalSlumbot, p = 0 (no model), same 100 000 deals, solves saved | −723 ± 126 mbb/hand (raw); paired by deal 922 ± 169 below p = 0.2, 2869 ± 235 below p = 1 |
| `2026-12-11_dlbr_full_p0_10k` | DLBR against the full-range agent at p = 0, same 10 000 duplicate hands as the p = 0.2 and p = 1 DLBR runs | exploiter +3603 ± 835 mbb/hand (raw); paired by deal 2707 ± 1011 less than against p = 0.2 |
| `2026-12-11_rnr_full100k_p0.5` | full-range RNR vs LocalSlumbot, p = 0.5, same 100 000 deals, solves saved | +386 ± 162 mbb/hand (raw); paired by deal 187 ± 174 above p = 0.2, 1760 ± 234 below p = 1 |
| `2026-12-13_dlbr_full_p0.5_10k` | DLBR against the full-range RNR agent at p = 0.5, same 10 000 duplicate hands as the other DLBR runs | exploiter +7450 ± 972 mbb/hand (raw); paired by deal 1140 ± 1020 more than against p = 0.2, 3847 ± 1030 more than against p = 0 |
| `2026-12-16_rnr_leduc_alt` | Leduc copy of the HUNL re-solver (leaves before the card, 4 biased blueprints): gadget alternative values from the blueprint (`bp`, used so far) vs the previous solve (`prev`) vs the smaller per hand (`min`), 10 blueprints, p = 0/0.2/0.5, HUNL-sized leaf noise, solves reused or at every decision | exact exploitability at p = 0: `bp` 0.708, `prev` 0.700, `min` 0.597 chips/hand; `bp` offers the opponent too much in every case; `min` lowest mean in all 16 settings, but picked after seeing the data |

## Seeds

`seeds` and `hands_per_seed` mean one run per seed, each playing that many hands. A seed does not fix one deal for all its hands:

- **Deals:** each hand's deck, and LocalSlumbot's hidden translation type `u`, come from their own generator, `np.random.default_rng([seed, deal_index, stream])` (`RandomOpponent.deal_rng`). So a deal depends only on (seed, hand number), not on how earlier hands went. Different agents on the same seeds play the same deals, which is why runs on seeds 2000–2399 compare deal by deal.
- **`--duplicate`:** hands `2k` and `2k + 1` share deal `k` (`deal_index = hand // 2`), with seats and hole cards swapped. So 250 hands per seed are 125 distinct deals, each played from both seats.
- **Other randomness:** our agent's (rollouts, sampling its strategy) and the opponent's moves come from generators seeded once per run (the agent from the seed, the opponent from seed + 1). They advance from hand to hand and are reproducible for a given seed.
- **slumbot.com** (`2026-11-09_resolve_slumbotcom_1000`): the server deals the cards, so the seed fixes only our agent's randomness.

## Not covered yet

- Earlier experiments in other notes files (`slumbot_eval_qmmd_560k.md`, `Slumbot_handicapped.md`), e.g. the blueprint against Slumbot.
- The blueprint-opponent re-solving runs (`checkpoints/qmmd_hunl_560k/resolving/`).
- Analyses that are not runs: the model calibration and the translation recount.
