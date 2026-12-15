# Full-range RNR vs LocalSlumbot, p = 0.5, 100 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-11: full-range RNR, 100 000 hands at p = 0.5 (jobs 12184666, 12189471)".

**Result: +386 ± 162 mbb/hand (raw; duplicate ± 147), only 187 ± 174 above p = 0.2 on the same deals.**

All rows play the same 100 000 deals:

| p | Raw winnings (mbb/hand, ±95%) | Std (BB/hand) | p = 0.5 minus it, paired by deal |
|---|---|---|---|
| 0 | −723 ± 126 | 20.27 | +1110 ± 174 |
| 0.2 | +199 ± 153 | 24.63 | +187 ± 174 |
| **0.5** | **+386 ± 162** | 26.11 | |
| 1 | +2146 ± 223 | 35.98 | −1760 ± 234 |
| base-fix | +2694 ± 210 | 33.81 | −2308 ± 226 |

- As SB +619 ± 192, as BB +153 ± 261.
- **Winnings against p:** they rise by 922 from p = 0 to 0.2, by 187 from 0.2 to 0.5 and by 1760 from 0.5 to 1. The middle step is barely significant. A straight line from p = 0.2 to 1 would give about +930 at p = 0.5.
- p = 0.5 played the same action string as p = 0.2 in 23.0% of hands, as p = 0 in 13.8%, as p = 1 in 13.4% and as base-fix in 10.6%.
- Exploitability at p = 0.5 was not measured. No AIVAT.

## Runtime

- **Total:** 34 h 50 min wall time (2026-12-11 22:49 to 2026-12-13 09:38, with queueing), 55.5 GPU-hours: 14.7 on H200 (tasks 0–17) and 40.8 on A100 (tasks 18–49). The array was limited to one H200 task at a time (not by us), so the rest was moved to A100s.
- **Throughput:** 2540 hands per GPU-hour on H200, 1570 on A100.
- **Solve time per hand and process** (new solves, both GPU types): 7.54 s (free leaf rollouts 3.52, CFR 1.41, Slumbot's reach 1.24, leaf rollouts against Slumbot 0.84, setup 0.40, alt 0.13).
- Peak RSS at most 17.3 GiB per task (24 GB requested). Output 50 GB, of which 49.1 GiB saved solves; cache 39 MB.

## Checks

- **Tasks:** all 400 seeds hold exactly 250 hands, with the same deals, seats and Slumbot translation types as the other runs (0 mismatches).
- **Partial logs:** 275 hands of two requeued tasks (cause not recorded) and one cancelled task are not pooled; their seeds were replayed from hand 0.
- **Lost hands:** 2, included (0 BB in total).
- **Play:** 0 desyncs, string mismatches, model refusals or model failures in 304 183 Slumbot steps; LocalSlumbot refused 0 moves. Bets exact 88.0% (mean over seeds), largest gap 0.49 pot.
- **Rollout refusals:** 204, in 29 of 400 seeds (at most 16 in one seed), in the C++ leaf rollouts against Slumbot. Not investigated; they affect leaf values, not the hands played.
- **Saved solves:** 95 053 files for the 95 055 hands with a solve; two hands have none, the same number as the lost hands.
