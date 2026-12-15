# DLBR against the full-range RNR agent, p = 0.2, 10 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-08: DLBR against the full-range RNR agent at p = 0.2 (job 12159531)".

**Result: the exploiter wins +6310 ± 945 mbb/hand (raw; duplicate +6324 ± 831), a lower bound of about 6.3 BB/hand on the agent's exploitability.**

The match is played in the blueprint's abstraction, not against Slumbot. The agent is the p = 0.2 agent of `2026-12-04_rnr_full100k_p0.2`, with one fixed rollout seed. The exploiter is base-fix's re-solver with the agent as its model. The model is exact except at deep agent nodes the agent reaches with under 1% of its range, where it is the blueprint.

| The exploiter's raw winnings (mbb/hand, ±95%) | Estimate | Std (BB/hand) |
|---|---|---|
| all 10 000 hands | **+6310 ± 945** | 48.19 |
| duplicate (4960 pairs) | +6324 ± 831 | seat corr −0.24 |
| exploiter as SB | +7599 ± 1497 | 54.22 |
| exploiter as BB | +5001 ± 1145 | 41.13 |

## Variance

| First n hands of every seed | Hands | Estimate |
|---|---|---|
| 10 | 800 | +6974 ± 3343 |
| 26 | 2080 | +6508 ± 2093 |
| 50 | 4000 | +6719 ± 1505 |
| 76 | 6080 | +6193 ± 1209 |
| 100 | 8000 | +6102 ± 1074 |
| 125 | 10 000 | +6310 ± 945 |

- The std, 48.2 BB/hand, is 1.4–2 times that of the Slumbot runs (base-fix 33.8, p = 0.2 24.6). The exploiter plays big pots: the median |payoff| is 4 BB, the 90th percentile 48 BB, and 480 hands (4.8%) were full 200 BB stacks.
- The top 1% of hands carry 10% of the summed |payoff|.
- The duplicate estimate is 12% narrower than the plain one: the two seats of a deal correlate at −0.24.
- At this std, ±1000 mbb/hand needs about 8900 hands, ±500 about 36 000, and ±200 about 223 000.

## The agent's model of Slumbot

The agent believes it plays Slumbot. In 3376 of the 10 000 hands (34%) the exploiter took at least one step on the played line to which Slumbot's model gives probability 0 for every hand; there were 5208 such steps in all. The agent then counts that action as uniform, as against Slumbot, where this never happened (0 model failures in 100 000 hands). Over all the agent's solves, hypothetical ones included, the failures sum to 234 399. Part of the exploitation may come from these spots; the run does not separate it.

## Runtime

- **Total:** 5 h 43 min wall time (2026-12-08 00:56 to 06:39, after 9.5 h in the queue), 27.7 GPU-hours.
- **Hardware:** the job asked for H200s, but the cluster ran all 20 tasks on A100s (g03, g06, g07, g08, g09, g11, g12). The results are not affected.
- **Per task (500 hands, 4 processes on one A100):** 1:15–1:30. 361 hands per GPU-hour, 38.3 s per hand and process.
- **Solve time per hand:**

| Part | s/hand |
|---|---|
| exploiter solves (1.92 per hand) | 35.3 |
| agent solves (19.1 per hand: 2.07 played, 8.7 from the preflop cache) | 18.0 |
| of which free-opponent leaf rollouts | 6.52 |
| of which CFR | 8.12 |
| of which Slumbot's reach / Slumbot leaf rollouts / alt | 1.13 / 0.90 / 0.56 |

- The agent's solves made inside the exploiter's model calls count in both rows, so the rows add up to more than the wall time.
- Agent solves by street: preflop 87 443, flop 76 127, turn 22 045, river 5876. Per hand: median 16, 99th percentile 90, max 162.
- For comparison, the agent alone against Slumbot made 2.19 solves per hand.
- Peak RSS 12.5–13.9 GiB per task (24 GB requested). Logs 52 MB, agent cache 119 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED, no requeues; all 80 seeds hold exactly 125 hands and end with `done`; 0 Traceback or Error lines.
- **Model exactness:** the agent nodes played as the blueprint (94 per hand) all had less than 1% of the agent's mass (largest 0.0100). Summed over each hand's lines and exploiter solves, their mass is 0.080 per hand on average (at most 0.803). The sum counts a line once per exploiter solve that sees it, so it overstates the mass.
- **Before the run:** a local CPU check (p = 0, reduced settings, 4 hands) found the agent's 13 real decisions bit-identical to a plain `FullRNRResolver`. A cluster smoke test (job 12159148, 40 hands) had 0 errors. Neither is pooled.
- **Not checked:** the exploiter's solve gap was not summarised. No AIVAT.
