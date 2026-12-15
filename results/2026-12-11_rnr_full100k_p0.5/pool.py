"""Pool the 100 000-hand full-range RNR run at p = 0.5 (jobs 12184666, 12189471) and compare it with base-fix, p = 0, 0.2 and 1.

Run from the project root on the cluster, with the project env:
  uv run --no-sync python - < results/2026-12-11_rnr_full100k_p0.5/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_full100k_p0.5_f8k16/s<seed>.{jsonl,err,solves}
(seeds 2000-2399, 250 duplicate hands each), base-fix's variants100k_base_fix_s<seed>.jsonl
and the p = 0, 0.2 and 1 runs' rnr_full100k_p<p>_f8k16/s<seed>.jsonl, which play the same deals
(checked). Prints:
  1. winnings in mbb/hand ± 95% (raw), duplicate estimate, SB/BB split, lost hands;
  2. the difference to base-fix, paired by deal; 2b. the same against p = 0, 0.2 and 1;
  3. the per-seed check lines of the play logs, summed;
  4. solves: count, cache use, time per hand by part;
  5. saved solves: one file per hand with a solve;
  6. the partial logs of requeued tasks (excluded), and whether their hands replay identically.
"""
import collections, glob, json, math, os, re

import numpy as np

D = "checkpoints/qmmd_hunl_560k/local/"
RUN = D + "rnr_full100k_p0.5_f8k16/"
OTHERS = {"0": D + "rnr_full100k_p0_f8k16/", "0.2": D + "rnr_full100k_p0.2_f8k16/", "1": D + "rnr_full100k_p1_f8k16/"}
SEEDS = range(2000, 2400)
HANDS = 250
STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


def load(path):
  out = {}
  for line in open(path):
    r = json.loads(line)
    if r["hand"] < HANDS:
      out[r["hand"]] = r
  return out


def ci(x):
  x = np.asarray(x, float)
  return x.mean(), 1.96 * x.std(ddof=1) / math.sqrt(len(x)), x.std(ddof=1)


def mbb(r):
  # slumbot.com chips: 100 per big blind.
  return r["winnings"] * 10.0


def report(name, recs):
  w = {k: mbb(r) for k, r in recs.items()}
  m, h, s = ci(list(w.values()))
  pairs = collections.defaultdict(list)
  for k, r in recs.items():
    pairs[(k[0], r["pair"])].append(w[k])
  full = [v for v in pairs.values() if len(v) == 2]
  pm, ph, _ = ci([np.mean(v) for v in full])
  a = np.array(full)
  sb = [w[k] for k, r in recs.items() if r["seat"] == 0]
  bb = [w[k] for k, r in recs.items() if r["seat"] == 1]
  lost = [k for k, r in recs.items() if r.get("tree_lost") or r.get("resolving", {}).get("lost")]
  print(f"{name:>9}: n={len(w)}  {m:+6.0f} ± {h:4.0f} (std {s / 1000:5.2f} BB/hand) | duplicate "
        f"{len(full)} pairs {pm:+6.0f} ± {ph:4.0f}, seat corr {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f}"
        f" | SB {ci(sb)[0]:+6.0f} ± {ci(sb)[1]:4.0f}  BB {ci(bb)[0]:+6.0f} ± {ci(bb)[1]:4.0f} | "
        f"lost {len(lost)}, {sum(w[k] for k in lost) / 1000:+.0f} BB in total")
  return w


# ── 1-2. Winnings ────────────────────────────────────────────────────────────

run, base = {}, {}
for seed in SEEDS:
  for h, r in load(f"{RUN}s{seed}.jsonl").items():
    run[seed, h] = r
  for h, r in load(f"{D}variants100k_base_fix_s{seed}.jsonl").items():
    base[seed, h] = r
missing = [s for s in SEEDS if sum(1 for k in run if k[0] == s) != HANDS]
print(f"hands: {len(run)} (seeds short of {HANDS}: {missing or 'none'}); base-fix {len(base)}")
mismatch = sum(any(run[k][f] != base[k][f] for f in ("hole_cards", "bot_hole_cards", "u", "seat"))
               for k in run)
print(f"deals, seats or Slumbot types differing from base-fix: {mismatch} of {len(run)}")

print("\n1. winnings (mbb/hand, raw, ±95%)")
w = report("p = 0.5", run)
wb = report("base-fix", base)

print("\n2. p = 0.5 minus base-fix, paired by deal")
ks = sorted(set(w) & set(wb))
m, h, s = ci([w[k] - wb[k] for k in ks])
corr = np.corrcoef([w[k] for k in ks], [wb[k] for k in ks])[0, 1]
print(f"  per hand: n={len(ks)} {m:+6.0f} ± {h:4.0f}  sd {s / 1000:5.2f} BB  corr {corr:+.2f}")
dp = collections.defaultdict(list)
for k in ks:
  dp[k[0], run[k]["pair"]].append(w[k] - wb[k])
m, h, _ = ci([np.mean(v) for v in dp.values() if len(v) == 2])
print(f"  per duplicate pair: {m:+6.0f} ± {h:4.0f}")
for seat, name in ((0, "SB"), (1, "BB")):
  m, h, _ = ci([w[k] - wb[k] for k in ks if run[k]["seat"] == seat])
  print(f"  as {name}: {m:+6.0f} ± {h:4.0f}")
same = sum(run[k]["action"] == base[k]["action"] for k in ks)
print(f"  identical action strings: {same} of {len(ks)} ({100 * same / len(ks):.1f}%)")

# ── 2b. Against p = 0, 0.2 and 1 ────────────────────────────────────────────

# The other runs play the same deals; pairing by deal isolates the effect of p.
for p, path in OTHERS.items():
  oth = {}
  for seed in SEEDS:
    for h, r in load(f"{path}s{seed}.jsonl").items():
      oth[seed, h] = r
  w2 = {k: mbb(r) for k, r in oth.items()}
  mism = sum(any(run[k][f] != oth[k][f] for f in ("hole_cards", "bot_hole_cards", "u", "seat"))
             for k in run)
  print(f"\n2b. p = 0.5 minus p = {p}, paired by deal ({mism} deals differ)")
  ks2 = sorted(set(w) & set(w2))
  m, h, s = ci([w[k] - w2[k] for k in ks2])
  corr = np.corrcoef([w[k] for k in ks2], [w2[k] for k in ks2])[0, 1]
  print(f"  per hand: n={len(ks2)} {m:+6.0f} ± {h:4.0f}  sd {s / 1000:5.2f} BB  corr {corr:+.2f}")
  for seat, name in ((0, "SB"), (1, "BB")):
    m, h, _ = ci([w[k] - w2[k] for k in ks2 if run[k]["seat"] == seat])
    print(f"  as {name}: {m:+6.0f} ± {h:4.0f}")
  same = sum(run[k]["action"] == oth[k]["action"] for k in ks2)
  print(f"  identical action strings: {same} of {len(ks2)} ({100 * same / len(ks2):.1f}%)")

# ── 3. Check lines of the play logs ──────────────────────────────────────────

print("\n3. per-seed check lines, summed")
names = ["hands", "lost", "desyncs", "string mismatches", "Slumbot steps", "zero-probability",
         "bets exact %", "max gap", "called without solving", "model refusals", "model desyncs",
         "real string lost", "rollout refusals", "rollout desyncs"]
tot, gaps, exact, local = np.zeros(len(names)), [], [], [0, 0]
for seed in SEEDS:
  text = open(f"{RUN}s{seed}.err").read()
  line = [l for l in text.splitlines() if re.match(r"\d+ hands, \d+ lost", l)][-1]
  n = [float(x) for x in re.findall(r"\d+\.?\d*", re.sub(r"\[.*?\]", "", line))]
  tot += n
  gaps.append(n[7])
  exact.append((n[6], n[4]))
  lm = re.findall(r"local Slumbot: (\d+) moves, (\d+) refused", text)[-1]
  local[0] += int(lm[0])
  local[1] += int(lm[1])
for k, v in zip(names, tot):
  if k not in ("bets exact %", "max gap"):
    print(f"  {k}: {v:.0f}")
print(f"  bets exact: {np.mean([e for e, _ in exact]):.1f}% (mean over seeds), largest gap "
      f"{max(gaps):.2f} pot")
print(f"  local Slumbot: {local[0]} moves, {local[1]} refused")
ref = []
for seed in SEEDS:
  line = [l for l in open(f"{RUN}s{seed}.err").read().splitlines()
          if re.match(r"\d+ hands, \d+ lost", l)][-1]
  r = int(re.search(r"rollouts (\d+) refusals", line).group(1))
  if r:
    ref.append((seed, r))
print(f"  seeds with rollout refusals: {len(ref)}, largest (seed, count) "
      f"{max(ref, key=lambda x: x[1]) if ref else None}")

# ── 4. Solves ────────────────────────────────────────────────────────────────

print("\n4. solves")
solves = [s for r in run.values() for s in r["resolving"]["solves"]]
dec = sum(r["resolving"]["decisions"] for r in run.values())
new = [s for s in solves if not s["cached"]]
print(f"  decisions {dec}, solves {len(solves)} ({len(solves) / len(run):.2f} per hand), "
      f"from the preflop solve cache {len(solves) - len(new)}")
parts = ("t_setup", "t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt", "t_cfr")
per = {k: sum(s.get(k) or 0.0 for s in new) / len(run) for k in parts}
print("  solve time per hand and process (s), new solves: " +
      ", ".join(f"{k[2:]} {v:.2f}" for k, v in per.items()) + f"; total {sum(per.values()):.2f}")
for st, name in STREETS.items():
  ss = [s for s in new if s["street"] == st]
  if ss:
    hits = sum(s["leaf_hits"] for s in ss)
    leaves = sum(s["leaves"] for s in ss)
    print(f"  {name:>7}: {len(ss):6d} new solves, mean {np.mean([s['t_total'] for s in ss]):.2f} s,"
          f" {np.mean([s['nodes'] for s in ss]):.0f} nodes, {np.mean([s['leaves'] for s in ss]):.0f}"
          f" leaves, leaf-table cache hits {hits / max(2 * leaves, 1):.1%}")
alt = collections.Counter(s["alt_used"] for s in solves)
fail = sum(len(s["model_failures"]) for s in solves)
print(f"  alt used: {dict(alt)}; model failures: {fail}")

# ── 5. Saved solves ──────────────────────────────────────────────────────────

with_solve = sum(1 for r in run.values() if r["resolving"]["solves"])
files = sum(len(glob.glob(f"{RUN}s{seed}.solves/hand_*.npz")) for seed in SEEDS)
size = sum(os.path.getsize(f) for seed in SEEDS for f in glob.glob(f"{RUN}s{seed}.solves/*.npz"))
print(f"\n5. saved solves: {files} files for {with_solve} hands with a solve "
      f"({len(run) - with_solve} hands without one), {size / 2**30:.1f} GiB")

# ── 6. Requeued partial logs ─────────────────────────────────────────────────

print("\n6. partial logs of requeued tasks (not pooled)")
rep, same, n = 0, 0, 0
for path in sorted(glob.glob(f"{RUN}s*.jsonl.requeue*")):
  seed = int(re.search(r"s(\d+)\.jsonl", path).group(1))
  part = load(path)
  rep += len(part)
  for h, r in part.items():
    n += 1
    same += r["action"] == run[seed, h]["action"]
print(f"  {len(glob.glob(f'{RUN}s*.jsonl.requeue*'))} partial logs, {rep} hands, replayed in "
      f"the pooled logs; identical action strings {same} of {n} ({100 * same / max(n, 1):.1f}%)")
