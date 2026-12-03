# Slumbot (known-branch) rollout throughput of full-range RNR re-solving: V100 vs H200

Details: `notes/safe_resolving.md`, section "2026-12-01: Slumbot rollout throughput, V100 vs H200".

**Result: at the default 4096 games per call, the H200 plays about 25 000 Slumbot rollout games per second preflop and 36 000 on the flop. The V100 plays about 9 700 and 13 000, so the H200 is 2.6–2.7× faster.** Above 4096 games per call the rate per game no longer rises on either device. Larger calls only add padding: the last call of each continuation is filled up to a full chunk, and a state has too few rows to fill a large call. The H200's free rollouts are 17× the V100's (`2026-11-30_rnr_full_timing`), but here the gap is under 3×, because this loop runs on the host.

Same states on both devices: the root preflop solve (439 leaves, 1921–1984 cells with Slumbot reach) and one flop solve (33 leaves, 385–448 cells), 16 games per cell, our 4 continuations. Each setting was run twice, and the table shows the second (warm) run.

## Games per second (warm run)

"All" counts every game played, padding included. "Real" counts only games of real rows. The row count is known only to a range, so real games/s is a range too.

| Device | State | Games per call | All games/s | Real games/s | Time in `act_batch` |
|---|---|---|---|---|---|
| V100 | preflop | 1 024 | 9 446 | 9 146–9 446 | 33% |
| | | **4 096** | **9 686** | **9 085–9 383** | 31% |
| | | 16 384 | 10 391 | 9 747–10 066 | 38% |
| | | 65 536 | 10 324 | 4 842–5 001 | 35% |
| | flop | 1 024 | 12 596 | 10 825–12 596 | 26% |
| | | **4 096** | **13 469** | **10 128–11 785** | 25% |
| | | 16 384 | 13 030 | 4 899–5 701 | 30% |
| | | 65 536 | 13 218 | 1 242–1 446 | 36% |
| H200 | preflop | 1 024 | 22 029 | 21 329–22 029 | 35% |
| | | **4 096** | **25 173** | **23 612–24 386** | 36% |
| | | 16 384 | 25 372 | 23 799–24 579 | 50% |
| | | 65 536 | 25 493 | 11 956–12 348 | 40% |
| | flop | 1 024 | 28 336 | 24 351–28 336 | 20% |
| | | **4 096** | **36 017** | **27 083–31 515** | 22% |
| | | 16 384 | 31 436 | 11 819–13 753 | 29% |
| | | 65 536 | 31 754 | 2 985–3 473 | 40% |

- **The rate is limited by the host.** Only 20–50% of the time is spent inside Slumbot's C library (`act_batch`). The rest is the Python loop: per-game string and chip-tracker bookkeeping, plus one jitted observe and one apply call per env step. More games per call do not raise the rate beyond 4096 on either device.
- **Padding explains the slowdown at 65 536 games per call** seen in `2026-11-30_rnr_full_timing`. The per-game rate stays flat, but at 65 536 about half the preflop games and 89–91% of the flop games are padding. The default of 4096 is the best setting on the flop. Preflop, 16 384 is 7% faster on the V100 and the same on the H200.
- **Slumbot's files read cold make the first run much slower.** The first preflop run at 1024 games per call spent 26.8 s (V100) and 18.7 s (H200) inside `act_batch`, against 4.5 s and 2.0 s warm. That made it 2.7× (V100) and 3.9× (H200) slower overall. The flop state's files were already warm, because the agent had just solved that state. In play every postflop solve is on a new board, so its rollouts may pay this cold cost. That could explain why the timing runs' flop solves spent 6.0 s on known leaves on the H200, against 0.9 s here. This is a hypothesis and has not been tested.
- **Agrees with the earlier profile** (job 12129522, H200, 256 games per cell, 8192 games per call): 27 700 games/s preflop and 37 000 on the flop.

## Runtime

Wall time: 5 min 45 s on the V100 (`gpufast`, 4 CPUs), 3 min 0 s on the H200 (`h200fast`, 8 CPUs). The CPU counts match the `rnr_full_timing` jobs for each device.

## Checks

- Both jobs COMPLETED, with all 16 runs each (2 states × 4 settings × 2 repeats).
- Preflop repeats agree within 1.4%, apart from the cold first run. The flop runs take only 1–2.5 s and agree within 7%, except at 1024 games per call on the H200 (16%).
- For each setting, both devices made the same number of Slumbot actions to within 0.01% (1.8–2.6 per game) and served the same 55–68% of them from the per-chunk cache, so they played essentially the same games. The small differences fit the GPU nondeterminism seen in `2026-11-30_rnr_full_timing`.
- Not measured: the effect of the CPU count, a cold postflop board, and states other than these two.
