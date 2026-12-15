# Full-range RNR vs LocalSlumbot, p = 1, 100 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-07: full-range RNR, 100 000 hands at p = 1 (job 12158530)".

**Result: +2146 ± 223 mbb/hand (raw), 548 ± 255 below base-fix and 1947 ± 225 above p = 0.2 on the same deals.**

| Raw winnings (mbb/hand, ±95%), same 100 000 deals | Estimate | Std (BB/hand) |
|---|---|---|
| full-range RNR, p = 1 | **+2146 ± 223** (duplicate ± 211, 50 000 pairs) | 35.98 |
| As SB / as BB | +2722 ± 279 / +1570 ± 348 | |
| base-fix (`2026-11-19_base_fix_100k`) | +2694 ± 210 (duplicate ± 194) | 33.81 |
| full-range RNR, p = 0.2 (`2026-12-04_rnr_full100k_p0.2`) | +199 ± 153 | 24.63 |
| **p = 1 − base-fix, paired by deal** | **−548 ± 255** | sd 41.21, corr +0.30 |
| As SB / as BB | −487 ± 339 / −610 ± 382 | |
| **p = 1 − p = 0.2, paired by deal** | **+1947 ± 225** | sd 36.34, corr +0.33 |
| As SB / as BB | +2464 ± 292 / +1430 ± 343 | |

- At p = 1 the objective is base-fix's: the best response to Slumbot's exact model. The −548 is therefore the cost of the full-range method itself. It solves all hands jointly, values leaves by bucket-pair tables (8 buckets, 16 games per cell against Slumbot), and pays tree chips at terminals. Base-fix solves only the held hand, values each leaf by 128 rollouts per continuation from its belief, and pays Slumbot's real chips.
- The weight p accounts for the rest of the p = 0.2 run's gap to base-fix: −2495 = −548 (method) − 1947 (p = 0.2 instead of 1).
- p = 1 and base-fix played the same action string in 11.8% of hands; p = 1 and p = 0.2 in 22.3%.
- The two seats of a duplicate pair correlate at −0.11 (base-fix −0.14).
- No AIVAT: the reader of the saved full-range solves is not written yet.

## Runtime

- **Total:** 14 h 43 min wall time (2026-12-07 11:34 to 2026-12-08 02:17), 21.4 GPU-hours. No task ran from 13:28 to 19:04 (queue).
- **Hardware:** the job asked for H200s, but the cluster ran only tasks 0–6 on one (h03). Tasks 7–19 ran on A100s (g07, g08, g12). The results are not affected, only the speed.
- **Per task (5000 hands, 4 processes on one GPU):**

| GPU | Tasks | Time per task | Hands per GPU-hour |
|---|---|---|---|
| H200 (h03) | 7 | 34–39 min | 8260 |
| A100 (g07, g08) | 7 | 56–64 min | 5000 |
| A100 (g12, 3 of our tasks at a time) | 6 | 1:37–1:44 | 2950 |
| all | 20 | | 4680 (p = 0.2: 1970, all on H200) |

- **Solve time per hand and process** (new solves; 49% of solves came from the preflop cache; H200 and A100 mixed):

| Part | p = 1 (s/hand) | p = 0.2 (s/hand, H200) |
|---|---|---|
| Slumbot's reach in the subgame | 1.69 | 2.35 |
| free-opponent leaf rollouts | 0.00 | 2.52 |
| leaf rollouts against Slumbot | 0.77 | 0.79 |
| CFR | 0.31 | 1.04 |
| setup + alternative values | 0.15 | 0.38 |
| **total** | **2.91** | **7.07** |

- Mean time per new solve: flop 3.25 s (57 939 solves), turn 2.57 s (28 817), river 2.16 s (13 646).
- Peak RSS 13.8–14.8 GiB per task (24 GB requested). Output 12 GB, of which 11.1 GiB saved solves; cache 33 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED, no requeues; all 400 seeds hold exactly 250 hands, 100 000 in total, the same deals, seats and Slumbot translation types as base-fix (0 mismatches).
- **Lost hands:** 1, included (−109 BB): seed 2122, hand 4 (`cb300c/b300b1500b5100b10500c/b100c/kk`). After the flop raise war the tree's pot was twice the real one, so Slumbot's 1 BB turn bet was read as all-in. The tree hand then ended while the real one went on, and the agent checked the river. Base-fix lost 4 hands (−309 BB) to such divergences.
- **Play:** 0 desyncs, string mismatches, zero-probability Slumbot steps, model refusals, model desyncs, lost real strings or calls without a solve, in 301 938 Slumbot steps. LocalSlumbot refused 0 moves. Bets exact 90.2% (mean over seeds), largest gap 0.49 pot.
- **Rollout refusals:** 136, in 20 of 400 seeds (at most 8 in one seed), in the C++ leaf rollouts against Slumbot. Not investigated. They affect leaf values, not the hands played.
- **Solves:** 197 072 (1.97 per hand) at 230 533 decisions; 0 model failures; no alternative values (p = 1).
- **Saved solves:** 95 054 files for the 95 055 hands with a solve; the lost hand has none. The 4945 hands without a solve had no decision of ours.
