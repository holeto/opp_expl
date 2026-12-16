# Alternative values of the HUNL re-solver, on a Leduc copy of its pipeline

Details: `notes/subgame_cfv_options.md`, section "2026-12-16: alternative values from the previous solve, on Leduc".

**Result: taking the alternative values from our previous solve (`prev`) removes the violation of DeepStack's condition, but does not lower exploitability reliably. The smaller of the two values per hand (`min`) has the lowest mean in all 16 settings.**
- **The blueprint values (`bp`), used in all HUNL runs so far, offer the opponent too much.** In every case they make 17–74% of its last decisions before a round-2 root worth more than they were.
- **The violation can undo the point of re-solving.** With `bp`, re-solving ended more exploitable than playing the first solve to the end in 15 of the 150 cases (blueprint × setting). With `prev` and `min` it never did.
- **`prev` alone is not a reliable improvement.** With solves reused, as in HUNL now, its mean is about equal to `bp`'s at p = 0 and higher at p = 0.2 and 0.5. With a solve at every decision its mean is lower than `bp`'s at every p.
- **Re-solving at every decision hurts with `bp`** (higher mean in all 7 pairs of settings) and helps slightly with `prev` (lower in all 7).
- **`min` was chosen after seeing `bp` and `prev` on these same blueprints**, and no single strategy of ours need achieve its values. Its advantage is not an independent test.

Exact exploitability of our strategy in chips per hand, summed over our two seats, mean over 10 blueprints. 500 iterations, depth 4. `once` plays the first solve of the hand to the end. Noise 0.4 and 1.1 correspond roughly to HUNL's preflop leaves at 64 and 8 games per cell; those rows average 5 noise seeds. Lowest in bold.

| Noise | p | Solves | once | bp | prev | min |
|---|---|---|---|---|---|---|
| 0 | 0 | reused | 1.336 | 0.708 | 0.700 | **0.597** |
| | | every decision | 1.336 | 0.880 | 0.685 | **0.618** |
| | 0.2 | reused | 1.511 | 0.834 | 1.050 | **0.778** |
| | | every decision | 1.511 | 1.046 | 1.008 | **0.756** |
| | 0.5 | reused | 1.612 | 0.931 | 1.208 | **0.896** |
| | | every decision | 1.612 | 1.283 | 1.154 | **0.876** |
| 0.4 | 0 | reused | 1.578 | 0.974 | 0.899 | **0.780** |
| | | every decision | 1.578 | 1.131 | 0.872 | **0.781** |
| | 0.2 | reused | 1.584 | 1.067 | 1.099 | **0.906** |
| | | every decision | 1.584 | 1.281 | 1.060 | **0.910** |
| 1.1 | 0 | reused | 2.091 | 1.222 | 1.250 | **1.091** |
| | | every decision | 2.091 | 1.337 | 1.212 | **1.039** |
| | 0.2 | reused | 2.032 | 1.272 | 1.345 | **1.164** |
| | | every decision | 2.032 | 1.402 | 1.307 | **1.138** |

The blueprints' own exploitability is 1.387 on average.

## Per blueprint, p = 0, no noise, solves reused

| Blueprint | Blueprint alone | once | bp | prev | prev_tight | min |
|---|---|---|---|---|---|---|
| nash | 0.000 | 0.124 | 0.052 | 0.063 | 0.063 | **0.046** |
| nash:0.1 | 0.646 | 0.666 | **0.214** | 0.333 | 0.312 | 0.246 |
| nash:0.3 | 1.871 | 1.675 | 0.843 | 0.715 | 0.654 | **0.597** |
| nash:0.5 | 2.879 | 2.267 | 1.280 | 1.041 | 1.126 | **0.889** |
| cfr:3 | 3.632 | 4.316 | **1.855** | 2.356 | 2.291 | 2.103 |
| cfr:5 | 2.901 | 2.464 | 1.297 | 1.409 | 1.386 | **1.168** |
| cfr:10 | 1.558 | 0.856 | 1.167 | 0.568 | **0.567** | 0.611 |
| cfr:20 | 0.334 | 0.793 | 0.252 | 0.367 | 0.400 | **0.208** |
| cfr:50 | 0.046 | 0.096 | 0.068 | 0.074 | 0.069 | **0.056** |
| cfr:200 | 0.004 | 0.104 | 0.054 | 0.072 | 0.080 | **0.049** |

- **`prev` beats `bp` on 3 of the 10 blueprints here.** In 9 of 10, the better one follows which is less exploitable, `once` or the blueprint: `prev` if it is `once`, `bp` if it is the blueprint. cfr:5 is the exception. A likely reading: `bp` pulls the re-solve towards the blueprint, which helps when the blueprint is better than our own solve.
- The other settings per blueprint are in `pool_output.txt`.

## Value against the modelled opponent

Mean value against the always-call model, chips per hand summed over the seats, no noise: p = 0.2: bp +2.316, prev +2.399, min +2.236; p = 0.5: bp +2.584, prev +2.682, min +2.572. So `min` gives up some of the win.

The RNR objective, p·(value against the model) − (1 − p)·exploitability, weighs the two. `min` is highest in all 16 settings, e.g. at p = 0.2 with solves reused: bp −0.204, prev −0.360, min −0.176.

The value against the model is the same with solves reused and at every decision. That is expected: a model that never raises never gives us a second decision in a round.

## Robustness

- **5000 iterations** (5 blueprints, p = 0): bp 0.689, prev 0.578, min 0.520. cfr:10 with `bp` still ends worse than `once` (1.207 against 0.853), so it is not a convergence effect.
- **Depth 2** (the same 5): bp 0.835, prev 0.658, min 0.638.
- `prev_tight` is within 0.005 of `prev` in every mean.

## Runtime

- One local run, 2026-12-16 17:40:41 to 18:06:35, 25 min 54 s, 8 sweeps one after another. 12th Gen Intel i5-12450H, WSL2, JAX on CPU.
- About 1 s per row (one blueprint, p and value, both seats: 50 solves of 500 iterations, or 98 with a solve at every decision). The times of the three values are not comparable: the first row of a tree shape includes its compilation.

## Checks

- All 8 sweeps exited 0: 515 rows, none missing.
- In every sweep, values and exploitability of random strategies agree with the public-tree tools of `rnr_leduc_public.py` to 4.4e-16.
- `prev` and `min` have 0% violated decisions and no excess value in every row. For round 2 this is by construction: it is solved to the end of the game.
- An earlier run of the sweeps on the same day kept only averages. This run repeats its exploitabilities.

Not tested: hand buckets, sampled leaf values (the noise is a stand-in with a rough HUNL scale), and which of these blueprints HUNL's resembles. The noise seeds are averaged without an error estimate.
