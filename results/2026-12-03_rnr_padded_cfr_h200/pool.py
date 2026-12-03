"""Full-range RNR vs LocalSlumbot before and after the padded, compile-once CFR and CBV.

Run on the cluster from the project root:
  uv run --no-sync python - < results/2026-12-03_rnr_padded_cfr_h200/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full_alt/h200_altcbv{,_padded}_n100.jsonl
(same seed and settings, the second with oppex.cfr.padded) and the padded run's
compile log. Prints the time per fresh solve by part (all hands, by street, by
stretch of the run), the solves both runs made on the same hand, history and
street, the summed solve time per hand, the padded size of every solve with its
CFR and CBV time, and the compiled functions. Its output is pool_output.txt.
"""
import json
import re
from collections import Counter, defaultdict

import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/rnr_full_alt"
TAGS = {"old": "h200_altcbv_n100", "padded": "h200_altcbv_padded_n100"}
STREET = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
PARTS = ("t_setup", "t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt", "t_cfr", "t_total")
runs = {r: [json.loads(x) for x in open(f"{D}/{t}.jsonl")] for r, t in TAGS.items()}
fresh = {r: [(h["hand"], s) for h in hs for s in h["resolving"]["solves"] if not s.get("cached")]
         for r, hs in runs.items()}


def row(name, ss):
  if ss:
    print(f"  {name:>24} n {len(ss):>3} " + " ".join(
      f"{p[2:]} {np.mean([s.get(p, 0.0) for s in ss]):6.2f}" for p in PARTS))


print("######## mean seconds per fresh solve")
for r in runs:
  print(r)
  row("all", [s for _, s in fresh[r]])
  for k, name in STREET.items():
    row(name, [s for _, s in fresh[r] if s["street"] == k])
  for a, b in ((0, 10), (10, 50), (50, 100)):
    row(f"postflop, hands {a}-{b - 1}", [s for h, s in fresh[r] if a <= h < b and s["street"] > 0])

print("\n######## median / max seconds per fresh postflop solve")
for r in runs:
  for p in ("t_alt", "t_cfr"):
    for a, b in ((0, 10), (10, 100)):
      v = [s[p] for h, s in fresh[r] if s["street"] > 0 and a <= h < b]
      print(f"  {r:>6} {p} hands {a}-{b - 1}: median {np.median(v):.2f} max {np.max(v):.2f}")

print("\n######## summed solve time per hand (s)")
for r, hs in runs.items():
  t = np.array([sum(s["t_total"] for s in h["resolving"]["solves"]) for h in hs])
  part = {p: sum(s.get(p, 0.0) for _, s in fresh[r]) / len(hs) for p in PARTS}
  print(f"  {r:>6}: {t.mean():.2f}, hands 50-99 {t[50:].mean():.2f}; by part: "
        + ", ".join(f"{p[2:]} {v:.2f}" for p, v in part.items() if p != "t_total"))

print("\n######## same hand, history and street in both runs")
at = {r: {(h, tuple(s["history"]), s["street"]): s for h, s in fresh[r]} for r in runs}
both = [k for k in at["old"] if k in at["padded"]]
for p in ("t_alt", "t_cfr", "t_total"):
  o, n = (np.array([at[r][k][p] for k in both]) for r in ("old", "padded"))
  print(f"  {p}: n {len(both)}, old {o.mean():.2f}, padded {n.mean():.2f}")
d = [abs(at["old"][k]["alt_mean"] - at["padded"][k]["alt_mean"]) for k in both
     if at["old"][k].get("alt_mean") is not None and k[2] > 0]
print(f"  alt_mean difference, postflop, chips per unit: n {len(d)}, mean |d| {np.mean(d):.4f}, max {np.max(d):.4f}")
same = [a["action"] == b["action"] for a, b in zip(runs["old"], runs["padded"])]
print(f"  hands with identical actions: {sum(same)} of {len(same)}; first difference at hand "
      f"{same.index(False) if not all(same) else None}")

print("\n######## CFR and CBV time by tree size (padded run, after hand 0)")
by = defaultdict(list)
for h, s in fresh["padded"]:
  if h:
    by["<= 85 nodes" if s["nodes"] <= 85 else "> 85 nodes"].append((s["t_cfr"], s["t_alt"]))
for k, v in sorted(by.items()):
  c, a = np.array(v).T
  print(f"  {k}: n {len(v)}, cfr median {np.median(c):.2f} max {c.max():.2f}; alt median {np.median(a):.2f} max {a.max():.2f}")

print("\n######## compiles in the padded run")
c, t = Counter(), Counter()
for line in open(f"{D}/{TAGS['padded']}.compiles.log"):
  m = re.search(r"compilation of (?:jit\()?([^)\s]+)\)? in ([\d.]+) sec", line)
  c[m.group(1)] += 1
  t[m.group(1)] += float(m.group(2))
print(f"  {sum(c.values())} compiles, {sum(t.values()):.1f} s")
for k, n in sorted(c.items(), key=lambda kv: -t[kv[0]])[:12]:
  print(f"  {k}: {n} compiles, {t[k]:.1f} s")
for r, hs in runs.items():
  w = np.array([h["winnings"] if "winnings" in h else np.nan for h in hs], float)
  print(f"  {r}: winnings mean {np.nanmean(w):.0f} chips per hand")
