"""Pool the UNSAFE per-hand RNR sweep (job 12107398) and compare it with base-fix on the same deals.

Run from the project root on the cluster, with the project env:
  uv run --no-sync python - < results/2026-11-27_rnr_unsafe_sweep/pool.py

Reads checkpoints/qmmd_hunl_560k/local/rnr_sweep/p<p>_s<seed>.jsonl (40 hands per seed, seeds
2000-2024) and base-fix's variants100k_base_fix_s<seed>.jsonl, hands 0-39 of the same seeds,
which are the same deals and Slumbot translation types (checked). Prints, per p:
  1. winnings in mbb/hand ± 95% (raw), duplicate estimate, SB/BB split;
  2. the difference to base-fix, paired by deal;
  3. solve diagnostics (time per hand, the free branch's row share, gate, NashConv);
  4. the frequency check: at our re-solved decisions, the played probabilities minus the
     blueprint's for our hand (cards in sorted order, as the fixed rows assume), per action
     class (fold, check/call, raise) by street and by whether we face a bet.
"""
import collections, glob, json, math
import jax
import jax.numpy as jnp
import numpy as np

from oppex.policy import policy_probs
from oppex.policy_gradient.blueprint import Blueprint
from oppex.policy_gradient.slumbot.play import card_index
from oppex.policy_gradient.tree_policy import pad_paths, replay

D = "checkpoints/qmmd_hunl_560k/local/"
PS = ("0.05", "0.1", "0.2", "0.3", "0.4", "0.5")
SEEDS = range(2000, 2025)
HANDS = 40
STREETS = ("preflop", "flop", "turn", "river")


def load(pattern):
  out, bad = {}, 0
  for seed in SEEDS:
    for line in open(pattern.format(seed=seed)):
      try:
        r = json.loads(line)
      except json.JSONDecodeError:
        bad += 1
        continue
      if r["hand"] < HANDS:
        out[(seed, r["hand"])] = r
  return out, bad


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
  lost = sum(bool(r.get("tree_lost") or r["resolving"].get("lost")) for r in recs.values())
  print(f"{name:>14}: n={len(w)}  {m:+6.0f} ± {h:4.0f} (std {s / 1000:5.2f} BB/h) | dup "
        f"{len(full)} pairs {pm:+6.0f} ± {ph:4.0f} corr {np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f} | "
        f"SB {ci(sb)[0]:+6.0f} ± {ci(sb)[1]:4.0f}  BB {ci(bb)[0]:+6.0f} ± {ci(bb)[1]:4.0f} | "
        f"lost {lost}")
  return w


# ── Winnings ─────────────────────────────────────────────────────────────────

base, bad = load(D + "variants100k_base_fix_s{seed}.jsonl")
runs = {}
for p in PS:
  runs[p], b = load(D + "rnr_sweep/p" + p + "_s{seed}.jsonl")
  bad += b
print(f"unparsable lines: {bad}")
mismatch = sum(any(runs[p][k][f] != base[k][f] for f in ("hole_cards", "bot_hole_cards", "u"))
               for p in PS for k in runs[p])
print(f"deals or Slumbot types differing from base-fix: {mismatch} of {sum(map(len, runs.values()))}")

print("\n1. winnings (mbb/hand, raw, ±95%)")
wb = report("base-fix", base)
ws = {p: report(f"p = {p}", runs[p]) for p in PS}

print("\n2. minus base-fix, paired by deal")
for p in PS:
  ks = sorted(set(ws[p]) & set(wb))
  d = [ws[p][k] - wb[k] for k in ks]
  m, h, s = ci(d)
  corr = np.corrcoef([ws[p][k] for k in ks], [wb[k] for k in ks])[0, 1]
  print(f"  p = {p:>4}: n={len(ks)} {m:+6.0f} ± {h:4.0f}  sd {s / 1000:5.2f} BB  corr {corr:+.2f}")

# ── Solve diagnostics ────────────────────────────────────────────────────────

print("\n3. solves: seconds per hand; by street: solves, free row share, TERMINATE fraction, "
      "restricted NashConv per unit")
for p in PS:
  solves = [s for r in runs[p].values() for s in r["resolving"]["solves"]]
  secs = np.mean([sum(s["t_total"] for s in r["resolving"]["solves"]) for r in runs[p].values()])
  line = f"  p = {p:>4}: {secs:5.0f} s/hand, {len(solves)} solves |"
  for st, b in zip(STREETS, (0, 3, 4, 5)):
    ss = [s for s in solves if s["street"] == b]
    m = lambda k: np.mean([s[k] for s in ss])
    line += (f" {st} {len(ss)}: {m('row_share'):.3f} {m('terminate_frac'):.2f} "
             f"{m('nashconv'):.1e} |")
  print(line)
secs = np.mean([sum(s["t_total"] for s in r["resolving"]["solves"]) for r in base.values()])
print(f"  base-fix: {secs:5.0f} s/hand")

# ── Frequency check ──────────────────────────────────────────────────────────

bp = Blueprint("checkpoints/qmmd_hunl_560k", None, "params")
env = bp.env
STACK = float(env.rules.starting_stack)
key = jax.random.PRNGKey(0)
infoset_b = jax.vmap(env.information_set, in_axes=(0, 0, None))
legal_b = jax.vmap(env.legal_actions)


@jax.jit
def bp_probs(hole, board, paths, seat):
  s0 = env.init_state(key)
  s = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (hole.shape[0],) + x.shape), s0)
  s = replay(env, s._replace(hole_cards=hole, board=board), paths)
  return policy_probs(bp.eval_fn(bp.params, infoset_b(s, seat, key)), legal_b(s, seat)), \
    s.cur_player == seat


def decisions(recs):
  # Our decisions played from a solve: (street, facing a bet, played probs, hole, board, path, seat).
  out = []
  for r in recs.values():
    seat = r["seat"]
    ours = sorted(card_index(c) for c in r["hole_cards"])
    theirs = [card_index(c) for c in r["bot_hole_cards"]]
    for st in r["resolving"]["steps"]:
      if st["actor"] != seat or st.get("solve") is None:
        continue
      board = list(st["board"])
      used = set(ours) | set(theirs) | set(board)
      full = board + [c for c in range(52) if c not in used][: 5 - len(board)]
      hole = [ours, theirs] if seat == 0 else [theirs, ours]
      c = st["committed"]
      out.append((st["street"], c[1 - seat] > c[seat], max(c) >= STACK, np.array(st["probs"]),
                  hole, full, tuple(st["history"]), seat))
  return out


def classes(probs, allin):
  # (fold, check/call, raise); facing an all-in ALL_IN is a call (a struck duplicate).
  f, c, r = probs[:, 0], probs[:, 1], probs[:, 2:].sum(-1)
  return np.stack([f, np.where(allin, c + r, c), np.where(allin, 0.0, r)], -1)


def frequency(name, recs):
  dec = decisions(recs)
  played, blue, ok_all = [], [], True
  for lo in range(0, len(dec), 512):
    chunk = dec[lo: lo + 512]
    n = len(chunk)
    pad = chunk + [chunk[-1]] * (512 - n)
    paths = pad_paths([d[6] for d in pad], 8)
    pr, ok = bp_probs(jnp.asarray([d[4] for d in pad], jnp.int32),
                      jnp.asarray([d[5] for d in pad], jnp.int32), jnp.asarray(paths),
                      jnp.asarray([d[7] for d in pad], jnp.int32))
    ok_all &= bool(np.asarray(ok)[:n].all())
    blue.append(np.asarray(pr, np.float64)[:n])
  blue = np.concatenate(blue)
  play = np.stack([d[3] for d in dec])
  allin = np.array([d[2] for d in dec])
  dc = classes(play, allin) - classes(blue, allin)
  tv = 0.5 * np.abs(classes(play, allin) - classes(blue, allin)).sum(-1)
  street = np.array([d[0] for d in dec])
  facing = np.array([d[1] for d in dec])
  line = f"  {name:>9}: {len(dec):5d} decisions (replay ok {ok_all}) | all: TV {tv.mean():.3f} " \
         f"dF {dc[:, 0].mean():+.3f} dC {dc[:, 1].mean():+.3f} dR {dc[:, 2].mean():+.3f}"
  print(line)
  for s, st in enumerate(STREETS):
    for fb in (False, True):
      m = (street == s) & (facing == fb)
      if m.sum() < 20:
        continue
      print(f"      {st:>7} {'facing a bet' if fb else 'no bet     '} n={m.sum():5d}: TV "
            f"{tv[m].mean():.3f}  dF {dc[m, 0].mean():+.3f}  dC {dc[m, 1].mean():+.3f}  "
            f"dR {dc[m, 2].mean():+.3f}")


print("\n4. played minus blueprint probabilities at our re-solved decisions "
      "(fold dF, check/call dC, raise dR; TV = total variation over the three)")
frequency("base-fix", base)
for p in PS:
  frequency(f"p = {p}", runs[p])

# ── Branch weights ───────────────────────────────────────────────────────────

print("\n5. known vs free branch weight in our row's objective, from the saved solves (medians): "
      "Slumbot's range mass z over the live opponent hands; p z / ((1 - p) |live|) (variant B gives "
      "every live free hand reach 1); and the same with the free side times the gate's FOLLOW mass")
for p in PS:
  rows = collections.defaultdict(list)
  for f in sorted(glob.glob(D + f"rnr_sweep/p{p}_s20*.solves/*.npz")):
    with np.load(f) as z:
      for i in range(int(z["n"])):
        if f"s{i}_free_gate" not in z:
          continue
        live = z[f"s{i}_free_mass"] > 0
        follow = z[f"s{i}_free_gate"][:, 0].astype(float)[live]
        zk, q = float(z[f"s{i}_z"]), 1.0 - float(p)
        rows[len(z[f"s{i}_board"])].append(
          (zk / live.sum(), float(p) * zk / (q * live.sum()), float(p) * zk / max(q * follow.sum(), 1e-9),
           follow.mean()))
  line = f"  p = {p:>4}:"
  for st, b in zip(STREETS, (0, 3, 4, 5)):
    a = np.array(rows[b])
    line += (f" {st} z {np.median(a[:, 0]):.2f}, known/free {np.median(a[:, 1]):.3f}, "
             f"/follow {np.median(a[:, 2]):.1f} |")
  print(line)
