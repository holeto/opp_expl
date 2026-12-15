# DLBR against the full-range RNR agent, p = 0.5, 10 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-13: DLBR against the full-range RNR agent at p = 0.5 (jobs 12193367, 12195410)".

**Result: the exploiter wins +7450 ± 972 mbb/hand (raw; duplicate +7511 ± 850), 1140 ± 1020 more than against p = 0.2 on the same deals.**

The setup is that of the p = 0, 0.2 and 1 DLBR runs, with the agent of `2026-12-11_rnr_full100k_p0.5`.

| p | The exploiter's raw winnings (mbb/hand, ±95%), same 10 000 deals | Std (BB/hand) | p = 0.5 minus it, paired by deal |
|---|---|---|---|
| 0 | +3603 ± 835 | 42.58 | +3847 ± 1030 |
| 0.2 | +6310 ± 945 | 48.19 | +1140 ± 1020 |
| **0.5** | **+7450 ± 972** | 49.62 | |
| 1 | +33 941 ± 2366 | 120.73 | −26 491 ± 2294 |

- Exploiter as SB +8648 ± 1542, as BB +6234 ± 1178.
- Each estimate is a lower bound on that agent's exploitability, for one fixed rollout seed in the blueprint's abstraction.
- 521 hands (5.2%) were full 200 BB stacks; the median |payoff| is 5 BB. At this std, ±500 mbb/hand needs about 38 000 hands.
- The agent's Slumbot model gave probability 0 to an exploiter step on the played line in 32% of hands (4736 steps; p = 0.2: 34%, p = 1: 24%).

## Runtime

- **Total:** 14 h 29 min wall time (2026-12-13 22:18 to 2026-12-14 12:47, with the gap before the rerun), 27.3 A100 GPU-hours. 367 hands per GPU-hour, 36.8 s per hand and process.
- **Solve time per hand:** exploiter 33.8 s (1.97 solves); agent 17.0 s (19.2 solves: 2.09 played, 9.5 from the preflop cache). The agent's solves inside the exploiter's model calls count in both.
- Peak RSS at most 14.0 GiB per task (24 GB requested). Logs 50 MB, agent cache 111 MB.

## Checks

- **Crashed seeds, rerun:** 21 of 80 seeds crashed before their first hand in job 12193367, although SLURM reported its tasks as completed. 20 found no GPU on node g08 (`CUDA_ERROR_NO_DEVICE`). Seed 3006 did not find a file of the shared solve cache, probably while another process replaced it. Job 12195410 played the 21 seeds with the same code and settings.
- **Seeds:** all 80 hold exactly 125 hands and end with `done`; 0 Traceback or Error lines in the pooled logs.
- **Pairing:** cards, boards and seats equal to the three other DLBR runs in all 10 000 hands.
- **Model exactness:** 99 agent nodes per hand were played as the blueprint, the largest with 1.00% of the agent's mass.
- No AIVAT.
