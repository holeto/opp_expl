"""Full-range RNR vs LocalSlumbot: 1, 2 and 4 processes sharing one H200.

Run on the cluster from the project root:
  uv run --no-sync python - < results/2026-12-04_rnr_share_h200/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full_share100/n<N>_s<seed>.jsonl and
n<N>_gpu.csv. Prints per N the solve time per hand (per process and per GPU), also
without the first 10 hands of each process, which compile, the time by part,
seed 2000 alone (the only seed in every phase), the GPU use, the problem counts
and the pooled winnings. Its output is pool_output.txt.
"""
import glob
import json
import re

import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/rnr_full_share100"
PARTS = ("t_setup", "t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt", "t_cfr")

for N in (1, 2, 4):
  runs = {f: [json.loads(x) for x in open(f)] for f in sorted(glob.glob(f"{D}/n{N}_s*.jsonl"))}
  t = np.array([[sum(s["t_total"] for s in h["resolving"]["solves"]) for h in hs]
                for hs in runs.values()])
  warm = t[:, 10:]
  print(f"######## N = {N}: {t.size} hands")
  print(f"  solve s/hand per process {t.mean():.2f}, per GPU {t.mean() / N:.2f}; after the first 10 "
        f"hands {warm.mean():.2f}, per GPU {warm.mean() / N:.2f} "
        f"(+- {1.96 * warm.std(ddof=1) / warm.size ** 0.5 / N:.2f})")
  print("  per process by seed:", ", ".join(f"{x:.2f}" for x in warm.mean(1)))
  fresh = [s for hs in runs.values() for h in hs[10:] for s in h["resolving"]["solves"]
           if not s.get("cached")]
  print(f"  {len(fresh)} fresh solves after the first 10 hands, seconds per hand: " + ", ".join(
    f"{p[2:]} {sum(s.get(p, 0.0) for s in fresh) / warm.size:.2f}" for p in PARTS))
  print(f"  fresh preflop solves: {sum(s['street'] == 0 for hs in runs.values() for h in hs for s in h['resolving']['solves'] if not s.get('cached'))}")
  gpu = [re.findall(r", (\d+) %, (\d+) MiB", x) for x in open(f"{D}/n{N}_gpu.csv")]
  use = np.array([[int(a) for a in g[0]] for g in gpu if g])
  print(f"  GPU use mean {use[:, 0].mean():.0f}%, peak memory {use[:, 1].max() / 1024:.1f} GiB")
  w = np.array([h["winnings"] for hs in runs.values() for h in hs], float) * 10
  p = w.reshape(-1, 2).mean(1)
  print(f"  winnings {p.mean():.0f} +- {1.96 * p.std(ddof=1) / len(p) ** 0.5:.0f} mbb/hand (duplicate)")
  print(f"  lost {sum(h['resolving']['lost'] for hs in runs.values() for h in hs)}, rollout refusals "
        f"{sum(len(h['resolving'].get('rollout_refusals', [])) for hs in runs.values() for h in hs)}")
