"""Full-range RNR vs LocalSlumbot before and after the C++ loop of the Slumbot rollouts.

Run on the cluster from the project root:
  uv run --no-sync python - < results/2026-12-03_rnr_cpp_rollouts_h200/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full_alt/h200_altcbv_{padded,cpp,cpp_gpc16k,cpp_repeat}_n100.jsonl
(same seed and settings; cpp_gpc16k with 16384 games per rollout call instead of
4096, cpp_repeat runs cpp's code and settings again). Prints the time per fresh solve and per hand by part, the first solves
against the rest, how far the play agrees, whether the preflop leaf tables and
solves are equal between runs, the winnings, the compile times and the problem
counts. Its output is pool_output.txt.
"""
import json
import pickle
import re
from collections import Counter

import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/rnr_full_alt"
TAGS = {r: f"h200_altcbv_{r}_n100" for r in ("padded", "cpp", "cpp_gpc16k", "cpp_repeat")}
STREET = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
PARTS = ("t_setup", "t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt", "t_cfr", "t_total")
runs = {r: [json.loads(x) for x in open(f"{D}/{t}.jsonl")] for r, t in TAGS.items()}
fresh = {r: [(h["hand"], s) for h in hs for s in h["resolving"]["solves"] if not s.get("cached")]
         for r, hs in runs.items()}


def row(name, ss):
  if ss:
    print(f"  {name:>22} n {len(ss):>3} " + " ".join(
      f"{p[2:]} {np.mean([s.get(p, 0.0) for s in ss]):6.2f}" for p in PARTS))


print("######## mean seconds per fresh solve")
for r in runs:
  print(r)
  row("all", [s for _, s in fresh[r]])
  for k, name in STREET.items():
    row(name, [s for _, s in fresh[r] if s["street"] == k])
  for a, b in ((0, 10), (10, 50), (50, 100)):
    row(f"postflop, hands {a}-{b - 1}", [s for h, s in fresh[r] if a <= h < b and s["street"] > 0])

print("\n######## summed solve time per hand (s)")
for r, hs in runs.items():
  t = np.array([sum(s["t_total"] for s in h["resolving"]["solves"]) for h in hs])
  part = {p: sum(s.get(p, 0.0) for _, s in fresh[r]) / len(hs) for p in PARTS}
  print(f"  {r:>10}: {t.mean():.2f}, hands 10-99 {t[10:].mean():.2f}, hands 50-99 {t[50:].mean():.2f}; "
        "by part: " + ", ".join(f"{p[2:]} {v:.2f}" for p, v in part.items() if p != "t_total"))

print("\n######## known-leaf seconds per fresh postflop solve: median / mean / max")
for r in runs:
  v = [s["t_known_leaves"] for _, s in fresh[r] if s["street"] > 0]
  print(f"  {r:>10}: {np.median(v):.2f} / {np.mean(v):.2f} / {np.max(v):.2f}")

PAIRS = (("padded", "cpp"), ("padded", "cpp_gpc16k"), ("cpp", "cpp_repeat"),
         ("padded", "cpp_repeat"))
print("\n######## play of two runs")
for ref, r in PAIRS:
  same = [a["action"] == b["action"] for a, b in zip(runs[ref], runs[r])]
  print(f"  {ref} and {r}: identical actions in {sum(same)} of {len(same)} hands, first difference at hand "
        f"{same.index(False) if not all(same) else None}")

print("\n######## preflop leaf tables and the SB's opening solve of two runs")
CACHE = "checkpoints/qmmd_hunl_560k/rnr_full_cache/alt_%s/%s.pkl"


def load(r, name):
  with open(CACHE % (TAGS[r], name), "rb") as f:
    return pickle.load(f)


for ref, r in PAIRS:
  for kind in ("free", "known"):
    a, b = load(ref, f"leaves_{kind}"), load(r, f"leaves_{kind}")
    assert a.keys() == b.keys()
    d = np.concatenate([np.abs(np.asarray(a[k]) - np.asarray(b[k])).ravel() for k in a])
    # Tiny differences are float rounding of a cell's mean, not another game.
    print(f"  {ref} and {r}, {kind}: of {d.size} cells {(d > 0).sum()} differ, {(d > 1e-3).sum()} by more than "
          f"0.001 chips (max {d.max():.2f})")
  a, b = (load(x, "solve_s0__1580606521")["rows"] for x in (ref, r))
  d = np.concatenate([np.abs(np.asarray(a[k]) - np.asarray(b[k])).ravel() for k in a])
  print(f"  {ref} and {r}, our strategy in the opening solve: mean |difference| {d.mean():.1e}, max {d.max():.3f}")

print("\n######## winnings, mbb/hand (50 duplicate pairs) +- 95%")
for r, hs in runs.items():
  w = np.array([h["winnings"] for h in hs], float) * 10          # chips of a 100-chip big blind
  p = w.reshape(-1, 2).mean(1)
  print(f"  {r}: {p.mean():.0f} +- {1.96 * p.std(ddof=1) / len(p) ** 0.5:.0f}")

print("\n######## compiles")
for r, t in TAGS.items():
  c, s = Counter(), Counter()
  for line in open(f"{D}/{t}.compiles.log"):
    m = re.search(r"compilation of (?:jit\()?([^)\s]+)\)? in ([\d.]+) sec", line)
    c[m.group(1)] += 1
    s[m.group(1)] += float(m.group(2))
  top = ", ".join(f"{k} {c[k]} ({v:.1f} s)" for k, v in s.most_common(7))
  print(f"  {r}: {sum(c.values())} compiles, {sum(s.values()):.1f} s; {top}")

print("\n######## problems")
for r, hs in runs.items():
  print(f"  {r}: {len(hs)} hands, lost {sum(h['resolving']['lost'] for h in hs)}, rollout refusals "
        f"{sum(len(h['resolving'].get('rollout_refusals', [])) for h in hs)}")
