# DLBR against the full-range RNR agent, p = 1, 10 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-09: DLBR against the full-range RNR agent at p = 1 (job 12173301)".

**Result: the exploiter wins +33 941 ± 2366 mbb/hand (raw; duplicate ± 1946), 27 631 ± 2299 more than against the p = 0.2 agent on the same deals.**

The setup is that of `2026-12-08_dlbr_full_p0.2_10k`, with the p = 1 agent of `2026-12-07_rnr_full100k_p1`, the best response to Slumbot's model. The seeds are the same, so the deals, seats and uniforms match the p = 0.2 run (0 mismatches in 10 000 hands).

| The exploiter's raw winnings (mbb/hand, ±95%) | Estimate | Std (BB/hand) |
|---|---|---|
| against p = 1 | **+33 941 ± 2366** (duplicate ± 1946, 4960 pairs, seat corr −0.33) | 120.73 |
| exploiter as SB / as BB | +28 267 ± 3284 / +39 707 ± 3403 | 118.95 / 122.26 |
| against p = 0.2 (`2026-12-08_dlbr_full_p0.2_10k`) | +6310 ± 945 | 48.19 |
| **p = 1 − p = 0.2, paired by deal** | **+27 631 ± 2299** | sd 117.30, corr +0.27 |
| exploiter as SB / as BB | +20 668 ± 3184 / +34 706 ± 3307 | |

- **Exploitability and winnings:** the p = 1 agent loses at least about 34 BB/hand to a best response. The p = 0.2 agent loses at least about 6.3. Against Slumbot, p = 0.2 wins 1.95 BB/hand less than p = 1 (+199 vs +2146 mbb/hand on the same 100 000 deals).
- **Same lines:** the two agents played the same action history against the exploiter in 0.7% of hands.

## Variance

| First n hands of every seed | Hands | Estimate |
|---|---|---|
| 10 | 800 | +33 061 ± 8566 |
| 26 | 2080 | +33 157 ± 5221 |
| 50 | 4000 | +33 035 ± 3727 |
| 76 | 6080 | +33 701 ± 3025 |
| 100 | 8000 | +33 290 ± 2646 |
| 125 | 10 000 | +33 941 ± 2366 |

- **Spread:** the std, 120.7 BB/hand, is 2.5 times the p = 0.2 run's. The median |payoff| is 45 BB, and 3469 hands (35%) were full 200 BB stacks. The top 1% of hands carry 2% of the summed |payoff|.
- **Duplicate deals:** the duplicate estimate is 18% narrower than the plain one (seat correlation −0.33).
- **Hands needed:** at this std, ±1000 mbb/hand needs about 56 000 hands, and ±500 about 224 000.

## The agent's model of Slumbot

In 2384 of the 10 000 hands (24%) the exploiter took at least one step on the played line to which Slumbot's model gives probability 0 for every hand; there were 4116 such steps in all (p = 0.2: 34% of hands). The agent then counts that action as uniform. Over all the agent's solves, hypothetical ones included, the failures sum to 574 584.

## Runtime

- **Total:** 13 h 6 min wall time (2026-12-09 21:40 to 2026-12-10 10:46), 10.3 GPU-hours. One task ran at a time.
- **Hardware:** all 20 tasks ran on H200s (h01, h02, h03).
- **Per task (500 hands, 4 processes on one H200):** 29–32 min. 973 hands per GPU-hour, 14.4 s per hand and process. The p = 0.2 DLBR run made 361 hands per GPU-hour on A100s.
- **Solve time per hand:**

| Part | p = 1 (s/hand, H200) | p = 0.2 (s/hand, A100) |
|---|---|---|
| exploiter solves | 14.0 (1.62 per hand) | 35.3 (1.92 per hand) |
| agent solves | 2.2 (33.5 per hand: 1.88 played, 29.9 from the preflop cache) | 18.0 (19.1 per hand) |
| of which CFR | 1.51 | 8.12 |
| of which free-opponent leaf rollouts | 0.00 | 6.52 |

- **Agent solves by street:** preflop 299 710, flop 31 690, turn 3258, river 710. Per hand: median 39, 99th percentile 78, max 89. Most agent solves are preflop and come from the cache.
- **Memory and output:** peak RSS 8.2–9.0 GiB per task (24 GB requested). Logs 52 MB, agent cache 141 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED, no requeues; all 80 seeds hold exactly 125 hands and end with `done`; 0 Traceback or Error lines.
- **Pairing:** cards, boards and seats equal to the p = 0.2 run in all 10 000 hands.
- **Model exactness:** 9 agent nodes per hand were played as the blueprint (p = 0.2: 94), each with less than 1% of the agent's mass (largest 0.0099). Summed over lines and exploiter solves, their mass is 0.001 per hand on average (at most 0.419).
- **Before the run:** a cluster smoke test (job 12173290, 40 hands) had 0 errors; not pooled.
- No AIVAT.
