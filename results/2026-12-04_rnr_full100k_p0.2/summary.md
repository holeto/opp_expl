# Full-range RNR vs LocalSlumbot, p = 0.2, 100 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-04: full-range RNR, 100 000 hands at p = 0.2 (job 12149445)".

**Result: +199 ± 153 mbb/hand (raw), 2495 ± 224 below base-fix on the same deals.**

| Raw winnings (mbb/hand, ±95%), same 100 000 deals | Estimate | Std (BB/hand) |
|---|---|---|
| full-range RNR, p = 0.2 | **+199 ± 153** (duplicate ± 137, 50 000 pairs) | 24.63 |
| As SB / as BB | +258 ± 175 / +140 ± 250 | |
| base-fix (`2026-11-19_base_fix_100k`) | +2694 ± 210 (duplicate ± 194) | 33.81 |
| **p = 0.2 − base-fix, paired by deal** | **−2495 ± 224** | sd 36.09, corr +0.27 |
| As SB / as BB | −2951 ± 293 / −2040 ± 338 | |

- The two seats of a duplicate pair correlate at −0.21 (base-fix −0.14), so the duplicate interval is 10% narrower than the plain one.
- The two agents played the same action string in 9.2% of hands.
- The difference mixes two things: the weight p, and the full-range method itself. Base-fix solves only the held hand, values each leaf by 128 rollouts per continuation from its belief, and pays Slumbot's real chips at terminals. The full-range solve covers all hands jointly, with bucket-pair leaf tables (8 buckets, 16 games per cell against Slumbot) and tree chips at the terminals of the branch against the model. The p = 1 run on the same deals (`2026-12-07_rnr_full100k_p1`) separates the two: at p = 1 the objective is base-fix's, the best response to the model. It finds −548 ± 255 from the method and −1947 ± 225 from p = 0.2.
- No AIVAT: the reader of the saved full-range solves is not written yet.

## Runtime

- **Total:** 16 h 5 min wall time (2026-12-04 11:40 to 2026-12-05 03:45), 51.4 H200 GPU-hours, of which 0.6 in requeued attempts. 1–6 tasks ran at a time.
- **Throughput:** 1970 hands per GPU-hour over the completed attempts. The sharing benchmark (`2026-12-04_rnr_share_h200`) predicted 2376, so the run cost 51 GPU-hours instead of the estimated 39.
- **Per task (5000 hands, 4 processes on one H200):** 2:12–2:20 for the 12 tasks with at most 4 of our tasks on their node (2218 hands per GPU-hour). Tasks 11–18 ran on h01 while it held 5–6 of our tasks and took 2:27–3:14; tasks 13–18 took 3:00–3:14 (1601 hands per GPU-hour). Their results are not affected, only their speed.
- **Solve time per hand and process** (new solves; 44% of solves came from the preflop cache):

| Part | s/hand |
|---|---|
| Slumbot's reach in the subgame | 2.35 |
| free-opponent leaf rollouts | 2.52 |
| leaf rollouts against Slumbot | 0.79 |
| CFR | 1.04 |
| setup + alternative values | 0.38 |
| **total** | **7.07** |

- Mean time per new solve: flop 6.87 s (62 580 solves), turn 5.13 s (37 687), river 3.64 s (23 402).
- Peak RSS 17.0–17.3 GiB per task (32 GB requested). Output 57 GB, of which 55.1 GiB saved solves; cache 42 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED; all 400 seeds hold exactly 250 hands, 100 000 in total, the same deals, seats and Slumbot translation types as base-fix (0 mismatches).
- **Requeues:** tasks 3 (twice), 4, 7 and 8 were requeued by SLURM after 1.5–16 min; the cause was not recorded. Their unfinished seeds were moved aside (20 partial logs, 1145 hands, not pooled) and replayed from hand 0. In the replays 80.7% of hands have the same action string as the first attempt: GPU CFR is not bit-reproducible.
- **Play:** 0 lost hands (base-fix 4), desyncs, string mismatches, zero-probability Slumbot steps, model refusals, model desyncs, lost real strings or calls without a solve, in 286 154 Slumbot steps; LocalSlumbot refused 0 moves. Bets exact 92.8% (mean over seeds), largest gap 0.49 pot.
- **Rollout refusals:** 157, in 24 of 400 seeds (at most 8 in one seed), in the C++ leaf rollouts against Slumbot. Not investigated; they affect leaf values, not the hands played.
- **Solves:** 219 165 (2.19 per hand) at 258 137 decisions; 0 model failures; alt was the CBV in 169 165 solves and closed (no opponent action yet) in 50 000.
- **Saved solves:** one file for each of the 95 055 hands with a solve. The 4945 hands without one had no decision of ours.
