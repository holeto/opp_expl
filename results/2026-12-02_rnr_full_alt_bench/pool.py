"""Timing of the gadget's alternative values in full-range RNR vs LocalSlumbot: cbv vs prof_cf.

Run on the cluster from the project root:
  uv run --no-sync python - < results/2026-12-02_rnr_full_alt_bench/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full_alt/h200_alt{cbv,prof_cf}_n100.jsonl
(play_slumbot.py --full-rnr-p 0.2 --full-alt ..., 100 duplicate hands of seed 2000)
and prints, per run: the solves by street (count, solve-cache hits, which alt was
used), mean seconds per non-cached solve and part (leaves, alt, CFR, total), the
summed solve time per hand, and alt_mean (our-mass-weighted mean alt, chips per
unit) by street; then alt_mean of the two runs on the same (hand, history,
board), where both re-solved there; and the time per fresh postflop solve over
the run (hands 0-9, 10-49, 50-99), next to the first 10 hands of
rnr_full_timing/h200_cacheon_g4096.jsonl (same seed and settings, alt = cbv),
whose actions the cbv run must repeat.
Its output is pool_output.txt.
"""
import json
from collections import defaultdict

import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/rnr_full_alt"
RUNS = ("cbv", "prof_cf")
STREET = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
PARTS = ("t_free_leaves", "t_known_leaves", "t_alt", "t_alt_rollouts", "t_alt_contract",
         "t_cfr", "t_total")

alt_at = {}
for run in RUNS:
  hands = [json.loads(line) for line in open(f"{D}/h200_alt{run}_n100.jsonl")]
  solves = [(h["hand"], s) for h in hands for s in h["resolving"]["solves"]]
  print(f"\n######## alt = {run}: {len(hands)} hands, {len(solves)} solves")
  print(f"  {'street':>8} {'solves':>6} {'cached':>6} {'alt used':>28} "
        + " ".join(f"{p[2:]:>13}" for p in PARTS))
  by = defaultdict(list)
  for _, s in solves:
    by[STREET[s["street"]]].append(s)
  for st in ("preflop", "flop", "turn", "river"):
    ss = by.get(st, [])
    if not ss:
      continue
    fresh = [s for s in ss if not s.get("cached")]
    used = defaultdict(int)
    for s in fresh:
      used[s.get("alt_used")] += 1
    u = ", ".join(f"{k} {v}" for k, v in sorted(used.items()))
    mean = lambda p: np.mean([s.get(p, 0.0) for s in fresh]) if fresh else float("nan")
    print(f"  {st:>8} {len(ss):>6} {len(ss) - len(fresh):>6} {u:>28} "
          + " ".join(f"{mean(p):>13.2f}" for p in PARTS))
  per_hand = [sum(s["t_total"] for s in h["resolving"]["solves"]) for h in hands]
  post = [sum(s["t_total"] for s in h["resolving"]["solves"] if s["street"] > 0) for h in hands]
  alt_t = [sum(s.get("t_alt", 0.0) for s in h["resolving"]["solves"] if not s.get("cached"))
           for h in hands]
  print(f"  per hand: solve time {np.mean(per_hand):.1f} s (postflop {np.mean(post):.1f} s, "
        f"alt {np.mean(alt_t):.2f} s); hands 50-99: {np.mean(per_hand[50:]):.1f} s "
        f"(postflop {np.mean(post[50:]):.1f}, alt {np.mean(alt_t[50:]):.2f})")
  print(f"  alt_mean (chips/unit) by street, fresh solves with a gadget:")
  for st in ("preflop", "flop", "turn", "river"):
    v = [s["alt_mean"] for s in by.get(st, []) if not s.get("cached")
         and s.get("alt_mean") is not None]
    if v:
      print(f"    {st:>8}: n {len(v):>3}, mean {np.mean(v):+8.2f}, median {np.median(v):+8.2f}, "
            f"min {np.min(v):+8.2f}, max {np.max(v):+8.2f}")
  for hand, s in solves:
    if s.get("alt_mean") is not None and not s.get("cached"):
      alt_at[run, hand, tuple(s["history"]), s["street"]] = (s["alt_mean"], s.get("alt_used"))

print("\n######## same state in both runs (hand, history, street), fresh solves")
pairs = defaultdict(list)
for (run, hand, hist, st), v in alt_at.items():
  if run == "prof_cf" and ("cbv", hand, hist, st) in alt_at:
    c = alt_at["cbv", hand, hist, st]
    pairs[STREET[st], v[1]].append((c[0], v[0]))
for (st, used), ps in sorted(pairs.items()):
  ps = np.array(ps)
  d = ps[:, 1] - ps[:, 0]
  print(f"  {st:>8} prof_cf run used {used:>7}: n {len(ps):>3}, cbv {ps[:, 0].mean():+8.2f}, "
        f"prof_cf {ps[:, 1].mean():+8.2f}, difference mean {d.mean():+8.2f} median "
        f"{np.median(d):+8.2f}")

print("\n######## time per fresh postflop solve over the run (s): mean, median, max")
old = [json.loads(line) for line in open(
  "checkpoints/qmmd_hunl_560k/local/rnr_full_timing/h200_cacheon_g4096.jsonl")]
runs = {r: [json.loads(line) for line in open(f"{D}/h200_alt{r}_n100.jsonl")] for r in RUNS}


def post(hs, key):
  return [s.get(key, 0.0) for h in hs for s in h["resolving"]["solves"]
          if s["street"] > 0 and not s.get("cached")]


rows = [("2026-11-30 timing run, 10 hands", old)]
for r in RUNS:
  rows += [(f"{r} hands {a}-{b - 1}", runs[r][a:b]) for a, b in ((0, 10), (10, 50), (50, 100))]
for name, hs in rows:
  a, c, t = post(hs, "t_alt"), post(hs, "t_cfr"), post(hs, "t_total")
  print(f"  {name:>32}: solves {len(a):>3}; alt {np.mean(a):5.2f} {np.median(a):5.2f} "
        f"{np.max(a):5.2f}; cfr {np.mean(c):5.2f} {np.median(c):5.2f} {np.max(c):5.2f}; "
        f"total {np.mean(t):5.2f}")
same = [o["action"] == n["action"] for o, n in zip(old, runs["cbv"][:10])]
print(f"  cbv hands 0-9 repeat the timing run's actions: {sum(same)}/{len(same)}")
