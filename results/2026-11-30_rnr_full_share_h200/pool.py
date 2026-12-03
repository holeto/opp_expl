"""Throughput of N full-range RNR processes sharing one H200 (job rnr_full_share_h200).

Run from the project root on the cluster with the job log as argument:
  uv run --no-sync python - <job log> [<output dir>] < results/2026-11-30_rnr_full_share_h200/pool.py

Per phase N: wall time, hands played, hands per GPU-hour, and per process the time
per hand in solves, in postflop solves (never cached) and the fresh preflop solves;
then the mean GPU utilisation and peak GPU memory from nvidia-smi. The steady-state cost
per hand is the postflop time per process divided by N. Then, per process, the fresh solves
by street and the mean parts of a postflop solve, to compare seed 3000 across phases.
Its output is pool_output.txt.
"""
import json
import re
import sys

import numpy as np

log = open(sys.argv[1]).read()
# The output directory (rnr_full_share[_TAG]) is the optional second argument.
D = (sys.argv[2] if len(sys.argv) > 2 else "checkpoints/qmmd_hunl_560k/local/rnr_full_share").rstrip("/") + "/"
start = {int(n): int(t) for n, t in re.findall(r"phase N=(\d+) start: (\d+)", log)}
end = {int(n): (int(t), f) for n, t, f in re.findall(r"phase N=(\d+) end: (\d+) .* failed=(\d)", log)}
PHASES = sorted(start)
for N in PHASES:
  if N not in end:
    print(f"N={N}: not finished")
    continue
  wall = end[N][0] - start[N]
  hands, post, total, fresh_pre = 0, [], [], 0
  for k in range(N):
    try:
      recs = [json.loads(l) for l in open(f"{D}n{N}_s{3000 + k}.jsonl")]
    except FileNotFoundError:
      print(f"  N={N} seed {3000 + k}: missing")
      continue
    solves = [s for r in recs for s in r["resolving"]["solves"]]
    hands += len(recs)
    total.append(sum(s["t_total"] for s in solves) / len(recs))
    post.append(sum(s["t_total"] for s in solves if s["street"] > 0) / len(recs))
    fresh_pre += sum(s["street"] == 0 and not s.get("cached") for s in solves)
  try:
    smi = [l.split(",") for l in open(f"{D}n{N}_gpu.csv")]
    util = [float(x[1].split()[0]) for x in smi]
    mem = max(float(x[2].split()[0]) for x in smi)
    gpu = f"GPU utilisation mean {np.mean(util):.0f}% over {len(util)} samples, peak memory {mem:.0f} MiB"
  except (FileNotFoundError, IndexError, ValueError):
    gpu = "no GPU samples"
  print(f"N={N}: wall {wall / 60:.1f} min, {hands} hands, {hands / wall * 3600:.0f} hands per "
        f"GPU-hour (failed={end[N][1]}); per process: solves {np.mean(total):.1f} s/hand, "
        f"postflop {np.mean(post):.1f} s/hand -> {np.mean(post) / N:.1f} s/hand per GPU; "
        f"{fresh_pre} fresh preflop solves; {gpu}")

# Per process: fresh postflop solves by street and the parts of a postflop solve.
for N in sorted(end):
  for k in range(N):
    recs = [json.loads(l) for l in open(f"{D}n{N}_s{3000+k}.jsonl")]
    sol = [s for r in recs for s in r["resolving"]["solves"]]
    by = {st: [s["t_total"] for s in sol if s["street"] == st and not s.get("cached")] for st in (3, 4, 5)}
    print(N, 3000 + k, f"{sum(s['t_total'] for s in sol)/len(recs):.1f} s/hand",
          " ".join(f"st{st}: n={len(v)} mean={np.mean(v) if v else 0:.1f}" for st, v in by.items()),
          "cfr", f"{np.mean([s.get('t_cfr',0) for s in sol if s['street']>0]):.1f}",
          "known", f"{np.mean([s.get('t_known_leaves',0) for s in sol if s['street']>0]):.1f}",
          "free", f"{np.mean([s.get('t_free_leaves',0) for s in sol if s['street']>0]):.1f}",
          "alt", f"{np.mean([s.get('t_alt',0) for s in sol if s['street']>0]):.1f}")
