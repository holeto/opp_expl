"""Pool the DLBR run against the full-range RNR agent at p = 0.5 (jobs 12193367, 12195410), 10 000 hands.

Run from the project root on the cluster, with the project env:
  uv run --no-sync python - < results/2026-12-13_dlbr_full_p0.5_10k/pool.py

Reads checkpoints/qmmd_hunl_560k/local/dlbr_full_p0.5/s<seed>.{jsonl,err} (seeds 3000-3079,
125 hands each; hands 2k and 2k + 1 share deal k with the seats swapped). Payoffs are the
exploiter's. The p = 0, 0.2 and 1 runs (dlbr_full_p<p>/) play the same deals,
seats and uniforms (cards and seats checked). Prints:
  1. the exploiter's winnings in mbb/hand ± 95%, duplicate estimate, SB/BB split;
     1b. the differences to the p = 0, 0.2 and 1 runs, paired by deal;
  2. variance: the estimate after the first n hands of every seed, the spread of payoffs,
     and the hands needed for a given interval;
  3. the play logs: completed seeds, errors;
  4. the agent's solves (played, hypothetical, cached, by street) and their time, the
     exploiter's solve time;
  5. the agent's model of Slumbot: steps it gives probability 0 for every hand, in all
     solves and on the lines actually played;
  6. the agent's mass replaced by the blueprint (deep nodes below min_mass).
"""
import collections, glob, json, math, re

import numpy as np

RUN = "checkpoints/qmmd_hunl_560k/local/dlbr_full_p0.5/"
OTHERS = {p: f"checkpoints/qmmd_hunl_560k/local/dlbr_full_p{p}/" for p in ("0", "0.2", "1")}
SEEDS = range(3000, 3080)
HANDS = 125
STREETS = {"0": "preflop", "3": "flop", "4": "turn", "5": "river"}
WARN = re.compile(r"probability 0 to atom (\d+) after \[([\d, ]*)\]")


def ci(x):
  x = np.asarray(x, float)
  return x.mean(), 1.96 * x.std(ddof=1) / math.sqrt(len(x)), x.std(ddof=1)


# ── 1. Winnings ──────────────────────────────────────────────────────────────

recs = {}
for seed in SEEDS:
  for line in open(f"{RUN}s{seed}.jsonl"):
    r = json.loads(line)
    recs[seed, r["hand"]] = r
short = [s for s in SEEDS if sum(1 for k in recs if k[0] == s) != HANDS]
print(f"hands: {len(recs)} (seeds short of {HANDS}: {short or 'none'})")

w = {k: r["mbb"] for k, r in recs.items()}
m, h, s = ci(list(w.values()))
pairs = collections.defaultdict(list)
for k, r in recs.items():
  pairs[k[0], r["pair"]].append(w[k])
full = np.array([v for v in pairs.values() if len(v) == 2])
pm, ph, _ = ci(full.mean(1))
print("\n1. the exploiter's winnings (mbb/hand, raw, ±95%)")
print(f"  n={len(w)}  {m:+6.0f} ± {h:4.0f} (std {s / 1000:5.2f} BB/hand) | duplicate "
      f"{len(full)} pairs {pm:+6.0f} ± {ph:4.0f}, seat corr "
      f"{np.corrcoef(full[:, 0], full[:, 1])[0, 1]:+.2f}")
for seat, name in ((0, "SB"), (1, "BB")):
  m1, h1, s1 = ci([w[k] for k, r in recs.items() if r["seat"] == seat])
  print(f"  exploiter as {name}: {m1:+6.0f} ± {h1:4.0f} (std {s1 / 1000:5.2f})")

# ── 1b. Against the p = 0, 0.2 and 1 agents ────────────────────────────────

# Same seeds, so the same deals, seats and uniforms: pairing removes deal noise.
for p, path in OTHERS.items():
  other = {}
  for seed in SEEDS:
    for line in open(f"{path}s{seed}.jsonl"):
      r = json.loads(line)
      other[seed, r["hand"]] = r
  ks = sorted(recs)
  mism = sum(any(recs[k][f] != other[k][f] for f in ("agent_cards", "exploiter_cards", "board",
                                                      "seat")) for k in ks)
  d = [w[k] - other[k]["mbb"] for k in ks]
  m2, h2, s2 = ci(d)
  mo, ho, _ = ci([other[k]["mbb"] for k in ks])
  corr = np.corrcoef([w[k] for k in ks], [other[k]["mbb"] for k in ks])[0, 1]
  print(f"\n1b. p = 0.5 minus p = {p} (the exploiter's winnings), paired by deal")
  print(f"  cards, boards or seats differing: {mism} of {len(ks)}")
  print(f"  p = {p}: {mo:+6.0f} ± {ho:4.0f}")
  print(f"  difference: {m2:+6.0f} ± {h2:4.0f}  sd {s2 / 1000:5.2f} BB  corr {corr:+.2f}")
  for seat, name in ((0, "SB"), (1, "BB")):
    m3, h3, _ = ci([w[k] - other[k]["mbb"] for k in ks if recs[k]["seat"] == seat])
    print(f"  exploiter as {name}: {m3:+6.0f} ± {h3:4.0f}")
  same = sum(recs[k]["history"] == other[k]["history"] for k in ks)
  print(f"  identical action histories: {same} of {len(ks)} ({100 * same / len(ks):.1f}%)")

# ── 2. Variance ──────────────────────────────────────────────────────────────

print("\n2. variance")
for n in (10, 26, 50, 76, 100, 125):
  v = [w[k] for k in w if k[1] < n]
  print(f"  first {n:3d} hands of every seed: {len(v):5d} hands  {ci(v)[0]:+6.0f} ± {ci(v)[1]:4.0f}")
a = np.abs(np.array(list(w.values()))) / 1000
q = np.percentile(a, [50, 90, 99])
print(f"  |payoff| (BB): median {q[0]:.1f}, 90% {q[1]:.1f}, 99% {q[2]:.1f}, max {a.max():.0f}; "
      f"full stacks (200 BB) {np.sum(a >= 199.99)} hands")
top = np.sort(a)[::-1]
print(f"  top 1% of hands carry {top[: len(a) // 100].sum() / top.sum():.0%} of sum |payoff|")
for half in (1000, 500, 200):
  print(f"  hands for ± {half} mbb/hand at this std: {(1.96 * s / half) ** 2:,.0f}")

# ── 3. Play logs ─────────────────────────────────────────────────────────────

print("\n3. play logs")
done = errors = 0
for seed in SEEDS:
  text = open(f"{RUN}s{seed}.err").read()
  done += text.rstrip().endswith("done")
  errors += len(re.findall(r"Traceback|Error", text))
print(f"  seeds ending with 'done': {done} of {len(SEEDS)}; Traceback/Error lines: {errors}")
print(f"  requeued partial logs: {len(glob.glob(f'{RUN}s*.jsonl.requeue*'))}")

# ── 4. Solves ────────────────────────────────────────────────────────────────

print("\n4. solves (per hand)")
ag = [r["agent"] for r in recs.values()]
n = len(recs)
print(f"  agent: {sum(x['solves'] for x in ag) / n:.1f} solves, {sum(x['real_solves'] for x in ag) / n:.2f}"
      f" played, {sum(x['cached_solves'] for x in ag) / n:.1f} from the preflop cache")
by = collections.Counter()
for x in ag:
  by.update({STREETS[k]: v for k, v in x["by_street"].items()})
print("  agent solves by street (total): " + ", ".join(f"{k} {by[k]}" for k in STREETS.values()))
parts = ("t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt", "t_cfr", "t_total")
print("  agent solve time (s/hand, new solves): " +
      ", ".join(f"{k[2:]} {sum(x['t'][k] for x in ag) / n:.2f}" for k in parts))
ex = [sum(e["t_total"] for e in r["exploiter_solves"]) for r in recs.values()]
ne = sum(len(r["exploiter_solves"]) for r in recs.values())
print(f"  exploiter: {ne / n:.2f} solves, {np.mean(ex):.1f} s; wall time per hand "
      f"{np.mean([r['seconds'] for r in recs.values()]):.1f} s (the agent's solves made inside "
      f"the exploiter's model calls are in both)")
heavy = sorted(x["solves"] for x in ag)
print(f"  agent solves per hand: median {heavy[n // 2]}, 99% {heavy[int(0.99 * n)]}, max {heavy[-1]}")

# ── 5. The agent's model failures ────────────────────────────────────────────

# A play log lists the warnings of a hand before that hand's summary line. A
# warning is on the played line if its history plus the atom is a prefix of
# the hand's history.
print("\n5. the agent's model of Slumbot gives probability 0 to an observed step")
total = sum(x["model_failures"] for x in ag)
hands_hit, steps_hit = 0, 0
for seed in SEEDS:
  warn = set()
  for line in open(f"{RUN}s{seed}.err"):
    mt = WARN.search(line)
    if mt:
      hist = tuple(int(c) for c in mt.group(2).split(",") if c.strip())
      warn.add(hist + (int(mt.group(1)),))
    hm = re.match(r"hand\s+(\d+) exploiter", line)
    if hm:
      played = tuple(recs[seed, int(hm.group(1))]["history"])
      hit = [x for x in warn if played[: len(x)] == x]
      hands_hit += bool(hit)
      steps_hit += len(hit)
      warn = set()
print(f"  summed over the agent's solves: {total} (each solve counts the failures on its path)")
print(f"  on the played line: {steps_hit} distinct steps in {hands_hit} of {n} hands")

# ── 6. Blueprint replacement ─────────────────────────────────────────────────

print("\n6. deep agent nodes below min_mass (0.01), played as the blueprint")
ap = [r["approx"] for r in recs.values()]
print(f"  {np.mean([x['nodes'] for x in ap]):.0f} nodes per hand; largest agent mass at such a "
      f"node {max(x['max_mass'] for x in ap):.4f}; per hand, the masses at the first such node of "
      f"each line, summed over lines and exploiter solves (may exceed 1): mean "
      f"{np.mean([x['mass'] for x in ap]):.3f}, max {max(x['mass'] for x in ap):.3f}")
