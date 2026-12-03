# Full-range RNR re-solving: several processes sharing one H200

Details: `notes/safe_resolving.md`, section "2026-11-30: full-range RNR re-solving in HUNL, timing", last part.

**Result: eight processes on one H200 play 4–5× as many hands per GPU-hour as one.** That is 853 hands per GPU-hour with 16 CPUs and 1035 with 32, against 202 for a single process. Beyond 4 processes the CPUs become the limit, not the GPU:
- with 16 CPUs (one GPU's share of an H200 node), going from 6 to 8 processes adds only 10%;
- the GPU is never more than 63% busy, and uses at most 13.6 of its 143 GB.

## Throughput (24 hands per process; caches on)

| Job | CPUs | Processes | Wall time | Hands | Hands per GPU-hour | Per process, s/hand in solves | Per GPU, s/hand | Mean GPU use | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| 12123989 | 16 | 1 | 7.1 min | 24 | 202 | 17.6 | 17.6 | 10% | 1.7 GB |
| 12123989 | 16 | 2 | 7.3 min | 48 | 394 | 17.9 | 9.0 | 25% | 3.4 GB |
| 12123989 | 16 | 4 | 9.4 min | 96 | 612 | 20.8 | 5.2 | 41% | 6.8 GB |
| 12124121 | 16 | 4 | 9.9 min | 96 | 582 | 22.3 | 5.6 | 40% | 6.8 GB |
| 12124121 | 16 | 6 | 11.2 min | 144 | 775 | 25.6 | 4.3 | 51% | 10.2 GB |
| 12124121 | 16 | 8 | 13.5 min | 192 | **853** | 30.6 | 3.8 | 60% | 13.6 GB |
| 12124122 | 32 | 8 | 11.1 min | 192 | **1035** | 23.5 | 2.9 | 63% | 13.6 GB |

- Hands per GPU-hour come from the phase's wall time and include process start-up. "Per GPU, s/hand" is the time in solves per process divided by N.
- Process k plays seed 3000 + k, so phases with different N play different hand mixes. Seed 3000 runs in every phase. Its time in solves per hand: 17.6 (N = 1), 17.8 (2), 23.2 and 24.4 (4), 33.3 (8, 16 CPUs), 27.4 (8, 32 CPUs).
- **The N = 4 phase was repeated** on another node as a control: 612 (h03) and 582 (h01) hands per GPU-hour.
- **The CPUs limit N = 8 at 16 CPUs.** Doubling the CPUs at N = 8 raises throughput by 21% (853 → 1035). CFR and the alternative values gain most (seed 3000: 5.0 → 3.5 s and 4.3 → 3.0 s per postflop solve), and the free rollouts hardly change. For seed 3000, a fresh flop solve takes 12.4 s alone, 22.7 s at N = 8 with 16 CPUs, and 19.7 s with 32.
- **Per H200 node** (124 CPUs, 8 GPUs), 16 CPUs per GPU is better: 8 GPUs × 853 = 6800 hands per hour, against 3 GPUs × 1035 = 3100 at 32 CPUs per GPU. Per CPU-hour, 16 CPUs at N = 8 plays 53 hands and 32 CPUs plays 32.

## Checks

- **Jobs:** all three COMPLETED, every process exited 0, and every log holds its 24 hands (33 processes, 792 hands).
- **Health:** 0 lost hands, desyncs, string mismatches or model refusals in every process. Seed 3004 had 4 rollout refusals in each of its three runs; the other processes had none.
- **Preflop:** every preflop solve but one per N = 8 phase came from the cache, so these are steady-state times.
- **Play** differs slightly between runs of the same seed, because GPU play is not deterministic (`2026-11-30_rnr_full_timing`). For seed 3000 the counts of turn and river solves vary by up to 3.
- **Host memory:** peak RSS of the job's batch step (`sacct`, MaxRSS) was 14.0 GiB for the job with up to 4 processes, 28.4 GiB with 8 processes on 16 CPUs and 29.9 GiB on 32 CPUs: about 3.5–3.7 GiB per process. One process alone (H200 timing run 12122570) peaked at 6.4 GiB. The requests (96 and 128 GB) were guesses, 3–4× too large.
