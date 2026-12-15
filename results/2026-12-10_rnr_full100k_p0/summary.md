# Full-range safe re-solving vs LocalSlumbot, p = 0, 100 000 hands

Details: `notes/safe_resolving.md`, section "2026-12-10: full-range RNR, 100 000 hands at p = 0 (job 12177634)".

**Result: −723 ± 126 mbb/hand (raw). Without the model, the agent loses to Slumbot.**

| Raw winnings (mbb/hand, ±95%), same 100 000 deals | Estimate | Std (BB/hand) | p = 0 minus it, paired by deal |
|---|---|---|---|
| **full-range, p = 0** | **−723 ± 126** (duplicate ± 114, 50 000 pairs) | 20.27 | |
| As SB / as BB | −570 ± 187 / −876 ± 168 | | |
| full-range, p = 0.2 (`2026-12-04_rnr_full100k_p0.2`) | +199 ± 153 | 24.63 | −922 ± 169 |
| full-range, p = 1 (`2026-12-07_rnr_full100k_p1`) | +2146 ± 223 | 35.98 | −2869 ± 235 |
| base-fix (`2026-11-19_base_fix_100k`) | +2694 ± 210 | 33.81 | −3418 ± 224 |

- An equilibrium strategy would not lose on average over the two seats, so the p = 0 agent is not an exact Nash strategy.
- **Conjecture (unverified):** it is not close to Nash either. This run does not measure the distance: the 0.72 BB/hand lost to Slumbot is only an estimated lower bound on its exploitability. DLBR against it (`2026-12-11_dlbr_full_p0_10k`) has since supported this, with a higher lower bound of 3.60 ± 0.84 BB/hand; the exact distance stays unknown. Possible causes, also untested: blueprint, bucketed leaf values, bet abstraction, depth limit.
- p = 0 played the same action string as p = 0.2 in 13.3% of hands, as base-fix in 7.4%, and as p = 1 in 6.6%.
- No AIVAT.

## Runtime

- **Total:** 17 h 43 min wall time (2026-12-10 21:37 to 2026-12-11 15:20, with queueing and requeues), 24.5 H200 GPU-hours, of which 1.9 in requeued attempts.
- **Per task (5000 hands, 4 processes on one H200):** 1:09–1:13 for the 15 tasks that were not requeued. 4080 hands per GPU-hour over all attempts.
- **Solve time per hand and process** (new solves): 3.21 s (free leaf rollouts 2.00, CFR 0.84, setup 0.27, alt 0.08, other 0.02), against 7.07 s at p = 0.2 and 2.91 s at p = 1 (partly on A100s).
- Mean time per new solve: flop 5.40 s (36 470 solves), turn 3.69 s (23 636), river 2.39 s (15 773).
- Peak RSS 9.4–9.6 GiB per task (24 GB requested). Output 31 GB, of which 29.3 GiB saved solves; cache 40 MB.

## Checks

- **Tasks:** 20 of 20 COMPLETED; all 400 seeds hold exactly 250 hands, with the same deals, seats and Slumbot translation types as the three other runs (0 mismatches).
- **Requeues:** SLURM requeued tasks 7–11 at 23:09 on 2026-12-10 and tasks 8, 10 and 11 again at 09:42 on 2026-12-11; the cause was not recorded. Their unfinished seeds were moved aside (31 partial logs, 3694 hands, not pooled) and replayed from hand 0. 87.1% of the replayed hands have the same action string as the first attempt.
- **Play:** 0 lost hands, desyncs, string mismatches, refusals or model failures in 181 156 Slumbot steps. Bets exact 87.2% (mean over seeds), largest gap 0.49 pot.
- **Solves:** 171 080 (1.71 per hand) at 190 375 decisions, 95 179 from the preflop cache. Alt was the CBV in 121 080 solves and closed (no opponent action yet) in 50 000.
- **Saved solves:** one file for each of the 95 055 hands with a solve.
