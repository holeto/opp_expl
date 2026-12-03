"""Timing of full-range RNR re-solving: CPU vs V100 vs H200, caches off vs on (jobs 12122333-12122336,
12122570, 12122595).

Run from the project root on the cluster:
  uv run --no-sync python - < results/2026-11-30_rnr_full_timing/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full_timing/{cpu,gpu}_cache{off,on}.jsonl (gpu is the
V100) and h200_cacheon_g{4096,65536}.jsonl (the same 10 hands of seed 2000 each) and prints, per
configuration: seconds per hand in solves, solves and cached solves, the postflop solve time per
hand (the time per hand once the preflop cache is warm), and by street the mean time per part of a
fresh solve (leaf rollouts free / known, alt, CFR); then how closely the runs' play agrees,
against the CPU and the V100 runs without caches. Its output is pool_output.txt.
"""
import json
import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/rnr_full_timing/"
CONF = ("cpu_cacheoff", "cpu_cacheon", "gpu_cacheoff", "gpu_cacheon", "h200_cacheon_g4096",
        "h200_cacheon_g65536")
STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
runs = {}
for c in CONF:
  try:
    runs[c] = [json.loads(l) for l in open(D + c + ".jsonl")]
  except FileNotFoundError:
    print(f"{c}: missing")
for c, recs in runs.items():
  solves = [s for r in recs for s in r["resolving"]["solves"]]
  per_hand = [sum(s["t_total"] for s in r["resolving"]["solves"]) for r in recs]
  print(f"{c}: {len(recs)} hands, {len(solves)} solves ({sum(s.get('cached', False) for s in solves)}"
        f" from the solve cache), {np.mean(per_hand):.0f} s per hand in solves "
        f"(total {sum(per_hand) / 60:.0f} min)")
  # Postflop solves are never cached, so this is the time per hand once every preflop solve is.
  post = sum(s["t_total"] for s in solves if s["street"] > 0) / len(recs)
  print(f"  postflop solves: {post:.0f} s per hand")
  for st, name in STREETS.items():
    ss = [s for s in solves if s["street"] == st]
    fresh = [s for s in ss if not s.get("cached")]
    if not ss:
      continue
    m = lambda k: np.mean([s.get(k, 0.0) for s in fresh]) if fresh else float("nan")
    hits = sum(s.get("leaf_hits", 0) for s in fresh)
    new = sum(s.get("leaf_free_new", 0) + s.get("leaf_known_new", 0) for s in fresh)
    print(f"  {name:>7}: {len(ss)} solves, {len(ss) - len(fresh)} cached; fresh: {m('t_total'):6.1f} s ="
          f" free leaves {m('t_free_leaves'):6.1f} + known leaves {m('t_known_leaves'):5.1f} + alt "
          f"{m('t_alt'):4.1f} + CFR {m('t_cfr'):5.1f}; leaf tables reused {hits} of {hits + new}")
# Same play? Our decision probabilities, decision by decision, against each reference run.
def compare(ref):
  base = runs.get(ref)
  for c, recs in runs.items():
    if base is None or c == ref:
      continue
    d = []
    for a, b in zip(base, recs):
      sa = [s for s in a["resolving"]["steps"] if s.get("probs") and s["actor"] == a["seat"]]
      sb = [s for s in b["resolving"]["steps"] if s.get("probs") and s["actor"] == b["seat"]]
      d += [max(abs(x - y) for x, y in zip(p["probs"], q["probs"])) for p, q in zip(sa, sb)
            if p["history"] == q["history"]]
    print(f"{c} vs {ref}: {len(d)} shared decisions, largest |Δp| {max(d) if d else 0:.1e}, "
          f"median {np.median(d) if d else 0:.1e}, identical {sum(x == 0 for x in d)}")


compare("cpu_cacheoff")
compare("gpu_cacheoff")
