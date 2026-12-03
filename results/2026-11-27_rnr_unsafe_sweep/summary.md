# UNSAFE per-hand RNR re-solving against LocalSlumbot: sweep over p (1000 hands each)

Details: `notes/hunl_unsafe_rnr.md`, section "2026-11-27: the p sweep against LocalSlumbot". Why this agent is unsafe: same note, top.

**Result: at every p the agent gives up base-fix's whole edge and wins nothing measurable.** It wins between −1.7 and +0.3 BB/hand (no p differs from 0 or from another p). On the same deals, that is 4.5–6.4 BB/hand below base-fix, significant at every p. Its play hardly changes with p. The free branch dominates after the flop, at every p up to 0.5. Variant B lets every opponent hand enter the free branch with reach 1, while Slumbot's range narrows to about 9% of hands by the river. So p cannot be chosen from this sweep; the weighting has to change first.

## Winnings (mbb/hand, raw, ±95%; same 1000 deals for every row)

| Agent | Winnings | Duplicate (500 pairs) | Std (BB/hand) | As SB / as BB | Minus base-fix, paired |
|---|---|---|---|---|---|
| base-fix (p = 1) | **+4784 ± 2308** | +4784 ± 2262 | 37.23 | +7749 / +1819 | |
| p = 0.05 | −910 ± 2021 | −910 ± 1816 | 32.61 | −1272 / −547 | **−5694 ± 2742** |
| p = 0.1 | −664 ± 1977 | −664 ± 1721 | 31.89 | −616 / −713 | **−5448 ± 2764** |
| p = 0.2 | +276 ± 1932 | +276 ± 1643 | 31.17 | +286 / +265 | **−4508 ± 2613** |
| p = 0.3 | −998 ± 2065 | −998 ± 1810 | 33.32 | +132 / −2129 | **−5782 ± 2661** |
| p = 0.4 | −1657 ± 2029 | −1657 ± 1815 | 32.74 | −549 / −2765 | **−6441 ± 2559** |
| p = 0.5 | −1142 ± 1916 | −1142 ± 1704 | 30.91 | −242 / −2041 | **−5926 ± 2527** |

- Paired by deal: sd of the difference 40.8–44.6 BB, correlation +0.17 to +0.31.
- For scale: base-fix on all 100 000 deals won +2694 ± 210. These 1000 deals were kind to it (+4784 ± 2308). The blueprint alone lost about 1.9–3.1 BB/hand on slumbot.com in small samples (`notes/slumbot_eval_qmmd_560k.md`).

## Why: the free branch outweighs the model after the flop

Medians over all solves; from the saved solves (`pool_output.txt`, section 5).

| | preflop | flop | turn | river |
|---|---|---|---|---|
| Slumbot's range mass / live opponent hands | 0.92 | 0.49 | 0.20 | 0.09 |
| known : free weight, p = 0.05 | 0.049 | 0.026 | 0.010 | 0.004 |
| known : free weight, p = 0.5 | 0.92 | 0.49 | 0.20 | 0.09 |
| known : (free × FOLLOW mass), p = 0.05 | 17.8 | 14.0 | 3.9 | 0.3 |
| known : (free × FOLLOW mass), p = 0.5 | 23.6 | 16.9 | 5.4 | 1.4 |

- The known weight is p times Slumbot's belief mass. The free weight is 1 − p times every live opponent hand at reach 1 (variant B).
- The free opponent follows into the subgame with only a few % of its mass (the gadget's TERMINATE takes the rest). Even so, its weight relative to the model grows about 15× from preflop to river.
- Section 3 of `pool_output.txt`: TERMINATE fraction 0.95–0.99 preflop, 0.84–0.90 on the river; restricted NashConv per unit 1e-4 preflop to 3e-2 on the river.

## What changes in play (re-solved decisions; played minus blueprint probability)

| | base-fix | p = 0.05 | p = 0.5 |
|---|---|---|---|
| all: total variation / Δfold / Δraise | 0.52 / −0.13 / +0.19 | 0.39 / −0.10 / +0.07 | 0.41 / −0.11 / +0.09 |
| preflop facing a bet: Δfold / Δraise | −0.24 / +0.19 | −0.22 / +0.18 | −0.23 / +0.20 |
| flop, no bet: Δraise | +0.13 | +0.04 | +0.06 |
| turn, no bet: Δraise | +0.19 | −0.10 | −0.08 |
| river, no bet: Δraise | +0.22 | −0.22 | −0.22 |
| river facing a bet: Δfold / Δraise | −0.23 / +0.46 | +0.14 / −0.04 | +0.06 / −0.08 |

- Preflop, all RNR agents exploit like base-fix (folding less, raising more), regardless of p.
- On the turn and river they bet less often than the blueprint, and fold more to river bets. Base-fix does the opposite. The profile is nearly the same at every p, which matches the branch weights above.
- Classes: fold, check/call, raise (all bets and all-ins); facing an all-in, ALL_IN counts as a call. The blueprint is evaluated for our hand with its cards in sorted order, as the fixed rows assume.

## Checks

- **Tasks:** 150/150 COMPLETED, each in 2:00–3:16 (4 h limit). No play failure or traceback in any task log. Every log holds its 40 hands (6000), and there are 0 unparsable lines.
- **Health:** 0 lost hands, desyncs, string mismatches or model refusals; 0 rollout refusals or desyncs.
- **Deals:** hole cards, Slumbot's cards and the translation type equal base-fix's on all 6000 hands.
- **p = 1 identity:** before the sweep, job 12107011 played 6 hands with `--rnr-p 1` and the same hands with base-fix's resolver under the same seeds. All 20 decisions were identical.
- **Not measured:** the agent's exploitability (needs the sampled LBR). The 10 BB preflop measurement of the same construction (`2026-11-26_rnr_preflop_rows`) found 3–17× the joint RNR's exploitability.
- **Time:** 222–236 s per hand in solves, against 24 s for base-fix.
