# DLBR against the full-range agent, p = 0, 10 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-11: DLBR against the full-range agent at p = 0 (job 12184643)".

**Result: the exploiter wins +3603 ± 835 mbb/hand (raw; duplicate +3653 ± 742), 2707 ± 1011 less than against the p = 0.2 agent on the same deals.**

The setup is that of the p = 0.2 and p = 1 DLBR runs, with the p = 0 agent of `2026-12-10_rnr_full100k_p0`. The agent has no model of its opponent.

| The exploiter's raw winnings (mbb/hand, ±95%), same 10 000 deals | Estimate | Std (BB/hand) | p = 0 minus it, paired by deal |
|---|---|---|---|
| **against p = 0** | **+3603 ± 835** (duplicate +3653 ± 742) | 42.58 | |
| exploiter as SB / as BB | +4470 ± 1270 / +2722 ± 1079 | 46.01 / 38.77 | |
| against p = 0.2 (`2026-12-08_dlbr_full_p0.2_10k`) | +6310 ± 945 | 48.19 | −2707 ± 1011 |
| against p = 1 (`2026-12-09_dlbr_full_p1_10k`) | +33 941 ± 2366 | 120.73 | −30 338 ± 2325 |

- **Distance to Nash:** the p = 0 agent loses an estimated 3.6 BB/hand to this exploiter, a lower bound on its exploitability. For scale, folding every hand loses 0.75 BB/hand. This supports the conjecture of `2026-12-10_rnr_full100k_p0` that the agent is not close to Nash. The exact distance stays unknown, since DLBR is not an exact best response.
- **Scope:** the bound is for the agent with one fixed rollout seed, in the blueprint's abstraction. The exploiter knows the strategy that seed produces, rollout noise included.
- **Cause:** not tested (blueprint, bucketed leaf values and their rollout noise, depth limit).

## Variance

| First n hands of every seed | Hands | Estimate |
|---|---|---|
| 10 | 800 | +6600 ± 3258 |
| 26 | 2080 | +4832 ± 1950 |
| 50 | 4000 | +4403 ± 1340 |
| 76 | 6080 | +3935 ± 1054 |
| 100 | 8000 | +3679 ± 933 |
| 125 | 10 000 | +3603 ± 835 |

- The median |payoff| is 2 BB, the 90th percentile 30 BB; 380 hands (3.8%) were full 200 BB stacks. The top 1% of hands carry 13% of the summed |payoff|.
- At this std, ±500 mbb/hand needs about 28 000 hands, and ±200 about 174 000.

## Runtime

- **Total:** 22 h wall time (2026-12-11 20:49 to 2026-12-12 18:49, with queueing and requeues), 25.6 H200 GPU-hours, of which 1.5 in requeued attempts.
- **Per task (500 hands, 4 processes on one H200):** 1:09–1:19. 416 hands per GPU-hour, 33.6 s per hand and process.
- **Solve time per hand:** exploiter 31.8 s (1.66 solves); agent 15.7 s (22.7 solves: 1.88 played, 7.7 from the preflop cache), of which CFR 9.06 s and free leaf rollouts 4.98 s. The agent's solves inside the exploiter's model calls count in both.
- Peak RSS 9.3–11.3 GiB per task (24 GB requested). Logs 37 MB, agent cache 119 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED; all 80 seeds hold exactly 125 hands and end with `done`; 0 Traceback or Error lines.
- **Requeues:** SLURM requeued tasks 7–10 once; the cause was not recorded. Their 595 partial hands are not pooled, and the seeds were replayed from hand 0.
- **Pairing:** cards, boards and seats equal to both other DLBR runs in all 10 000 hands.
- **Model exactness:** 44 agent nodes per hand were played as the blueprint, the largest with 1.00% of the agent's mass.
- No AIVAT.
