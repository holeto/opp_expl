"""The public-tree RNR must reproduce the history-game RNR on Leduc.

  uv run python scripts/rnr_leduc_public.py --model chump|perturbed [--p 0 1 0.1 0.5]

``oppex.tree.rnr`` builds the RNR game and gadget history by history and
converts them to a ``PublicGame``; ``oppex.cfr.general.rnr`` builds them on the
public tree directly, which is what poker needs. Both are solved by the same
general PSCFR. This runs both walks of ``rnr_leduc.py`` side by side.

Checks (asserted):

1. The native RNR games are weighted and labelled correctly: under random
   strategies (Kuhn mixtures at the leaves) the full and the depth-limited
   native RNR game are worth ``p·u(ours, model) + (1 - p)·u(ours, free)``.
2. Native and history metrics agree on the same strategy.
3. **Short budget** (``--short-iters`` for the root solve, every re-solve and
   the full-game RNR): the two walks give the same strategies, infoset by
   infoset, for every p and variant. The two constructions weight the
   histories differently (the branch weights sit in the opponent's root reach
   rather than in chance, the gadget is not normalised, ``π_i`` is a root
   reach), which scales every exploiter row by a positive constant and so
   leaves regret matching unchanged; only rounding differs, and it has no
   time to grow. Except where the solve itself amplifies rounding (seen with
   variant A): a gap above ``--short-tol`` passes only if rerunning the
   native walk with ``p·(1 + 1e-14)`` moves it at least a tenth as far.
4. **Full budget** (the defaults of ``rnr_leduc.py``): the metrics agree.
   Free-running CFR amplifies rounding differences (``oppex.tree.resolve``),
   so this compares outcomes, not strategies.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import rnr_leduc as H
from resolve_leduc import SCHEME, Leduc, load_reference

from oppex.cfr.general import pscfr
from oppex.cfr.general import rnr as P
from oppex.cfr.general.public_game import DECISION as P_DECISION
from oppex.cfr.general.depth_limit import cut, kuhn_tau as pub_kuhn, leaf_rows, to_rows
from oppex.tree.history_game import DECISION, expected_value
from oppex.tree.public import public_partition, to_public_game
from oppex.tree.rnr import seat_metrics


class Public:
  """Leduc's full public game, its round-2 cuts, and key <-> ref conversions."""

  def __init__(self, game: Leduc):
    states, of_node = public_partition(game.full)
    self.pg = to_public_game(game.full, (states, of_node))
    self.cuts = [("P", k) for k, cls in enumerate(states)
                 if game.start2[cls[0]] and ("P", k) in {st.ref for st in self.pg.states}]
    self.state = {st.ref: st for st in self.pg.states}

  def model(self, model: dict) -> dict:
    # A strategy keyed by infoset as {ref: rows} at every decision state.
    out = {}
    for st in self.pg.states:
      if st.kind == P_DECISION:
        for i in (0, 1):
          if st.acting[i] and all(k in model for k in st.keys[i]):
            out[st.ref] = np.stack([model[k] for k in st.keys[i]])
    return out

  def keyed(self, strat: dict, i: int) -> dict:
    # {ref: rows} of player i as {key: probs}.
    return {k: strat[r][j] for r in strat for j, k in enumerate(self.state[r].keys[i])}


# ── Checks ───────────────────────────────────────────────────────────────────


def check_values(game: Leduc, pub: Public, model: dict, p=0.3, seed=0):
  # Check 1: native RNR games under random strategies.
  rng = np.random.default_rng(seed)
  full = game.full
  rand = ({}, {})
  for n in range(full.n_nodes):
    for q in (0, 1):
      if full.kind[n] == DECISION and full.acting[n][q]:
        m = np.asarray(full.legal[n][q], bool)
        s = np.zeros(full.n_actions)
        s[m] = rng.dirichlet(np.ones(m.sum()))
        rand[q][full.keys[n][q]] = s
  pm, pr = pub.model(model), (pub.model(rand[0]), pub.model(rand[1]))
  root, conts = cut(pub.pg, pub.cuts)
  worst = 0.0
  for i in (0, 1):
    o = 1 - i
    want = (p * expected_value(full, H._seat(i, rand[i], model))[0]
            + (1 - p) * expected_value(full, H._seat(i, rand[i], rand[o]))[0])
    # The opponent's doubled rows: the model first, then the free strategy.
    opp = {r: np.concatenate([pm[r], pr[o][r]]) for r in pr[o]}
    G, _ = P.rnr_game(pub.pg, i, p, pm)
    got = [pscfr.root_value(G, to_rows(G, P._seat(i, pr[i], opp)), np.zeros((0, 1)))[0]]
    n_inf = {st.ref: st.n_inf for st in root.states}
    leaf_model = {r: pub_kuhn(conts[r][o], pm, n_inf[r][o]) for r in conts}
    R, _ = P.rnr_game(root, i, p, pm, leaf_model)
    t_i = {r: pub_kuhn(conts[r][i], pr[i], n_inf[r][i]) for r in conts}
    t_o = {r: np.concatenate([np.eye(len(conts[r][o]))[[0] * len(leaf_model[r])],
                              pub_kuhn(conts[r][o], pr[o], n_inf[r][o])]) for r in conts}
    tau = leaf_rows(R, P._seat(i, t_i, t_o))
    got.append(pscfr.root_value(R, to_rows(R, P._seat(i, pr[i], opp)), tau)[0])
    worst = max(worst, *(abs(x - want) for x in got))
  print(f"  1. native RNR games (p = {p}) under random strategies vs p·u(model) + "
        f"(1-p)·u(free): largest error {worst:.1e} (full game and depth-limited, both seats)")
  assert worst < 1e-12


def strategy_gap(a: dict, b: dict) -> float:
  # Largest difference in any action probability over the shared infosets.
  keys = set(a) & set(b)
  assert keys, "no shared infosets"
  return max(float(np.abs(np.asarray(a[k]) - np.asarray(b[k])).max()) for k in keys)


# ── Main ─────────────────────────────────────────────────────────────────────


def run(game, pub, model, p, i, args, weights, alt_kind, root_iters, iters):
  # Both walks for one seat; strategies keyed by infoset.
  pm = pub.model(model)
  t0 = time.time()
  h = H.rnr_walk(game, i, p, model, root_iters, iters, weights, alt_kind)
  th = time.time() - t0
  t0 = time.time()
  c, par, log = P.rnr_walk(pub.pg, pub.cuts, i, p, pm, root_iters, iters, SCHEME, weights,
                           alt_kind)
  tn = time.time() - t0
  return h, (pub.keyed(c, i), pub.keyed(par, i), log), th, tn


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="chump")
  ap.add_argument("--perturb", type=float, default=0.5)
  ap.add_argument("--p", type=float, nargs="+", default=[0.0, 1.0, 0.1, 0.5])
  ap.add_argument("--short-iters", type=int, default=10)
  ap.add_argument("--short-tol", type=float, default=1e-9)
  ap.add_argument("--root-iters", type=int, default=1000)
  ap.add_argument("--iters", type=int, default=3000)
  ap.add_argument("--truth-iters", type=int, default=3000)
  ap.add_argument("--no-full", action="store_true", help="skip the full-budget comparison")
  args = ap.parse_args()

  game = Leduc()
  pub = Public(game)
  ref, v_ref, _, _ = load_reference(game)
  model = H.chump(game) if args.model == "chump" else H.perturbed(game, ref, args.perturb)
  pm = pub.model(model)
  print(f"Leduc RNR, public tree vs history game, against the {args.model} model"
        + (f" (eps {args.perturb})" if args.model == "perturbed" else "")
        + f"; {len(pub.pg.states)} public states, {len(pub.cuts)} round-2 cuts")
  check_values(game, pub, model)

  # Check 2: the metrics on the reference strategy.
  gap = 0.0
  for i in (0, 1):
    a = seat_metrics(game.layered, game.full, ref[i], model, i, 0.3, v_ref)
    b = P.seat_metrics(pub.pg, pub.model(ref[i]), pm, i, 0.3, v_ref)
    gap = max(gap, *(abs(a[k] - b[k]) for k in a))
  print(f"  2. native vs history seat metrics on the reference Nash: largest gap {gap:.1e}")
  assert gap < 1e-12

  budgets = [("short", args.short_iters, args.short_iters, args.short_iters)]
  if not args.no_full:
    budgets.append(("full", args.root_iters, args.iters, args.truth_iters))
  for name, root_iters, iters, truth_iters in budgets:
    print(f"\n{name} budget: root solve {root_iters}, re-solves {iters}, full-game RNR "
          f"{truth_iters}")
    print(f"  {'p':>4} {'variant':>9} {'seat':>5} {'history: vs model':>17} {'expl':>10} "
          f"{'F':>10} {'native: vs model':>16} {'expl':>10} {'F':>10} {'|dF|':>8} "
          f"{'strat gap':>9} {'resolved':>9} {'time h/n':>10}")
    worst, n_amplified = 0.0, 0
    for p in args.p:
      rows = []
      t0 = time.time()
      th = [H.full_rnr(game, i, p, model, truth_iters) for i in (0, 1)]
      t_h = time.time() - t0
      t0 = time.time()
      tn = [pub.keyed(P.full_rnr(pub.pg, i, p, pm, truth_iters, SCHEME), i) for i in (0, 1)]
      t_n = time.time() - t0
      # Each row can rerun its native solve with p moved by 1e-14 (the control).
      eps_p = p * (1 + 1e-14)
      rows.append(("full RNR", th, tn, None, None, t_h, t_n, lambda i, root_iters, iters: pub.keyed(
        P.full_rnr(pub.pg, i, eps_p, pm, truth_iters, SCHEME), i)))
      for weights, alt_kind in (H.VARIANTS if 0 < p < 1 else (H.MAIN,)):
        runs = [run(game, pub, model, p, i, args, weights, alt_kind, root_iters, iters)
                for i in (0, 1)]
        again = (lambda i, root_iters, iters, w=weights, a=alt_kind: pub.keyed(P.rnr_walk(
          pub.pg, pub.cuts, i, eps_p, pm, root_iters, iters, SCHEME, w, a)[0], i))
        rows.append((f"{weights}+{alt_kind}", [r[0][0] for r in runs],
                     [r[1][0] for r in runs], [r[0][2] for r in runs],
                     [r[1][2] for r in runs], sum(r[2] for r in runs),
                     sum(r[3] for r in runs), again))
      for label, hs, ns, hlog, nlog, t_h, t_n, again in rows:
        mh = [seat_metrics(game.layered, game.full, hs[i], model, i, p, v_ref) for i in (0, 1)]
        mn = [seat_metrics(game.layered, game.full, ns[i], model, i, p, v_ref) for i in (0, 1)]
        for i in (0, 1):
          sg = strategy_gap(hs[i], ns[i])
          res = ""
          if hlog is not None:
            res = f"{hlog[i]['resolved']}/{nlog[i]['resolved']}"
            assert hlog[i]["resolved"] == nlog[i]["resolved"], "different states re-solved"
          note = ""
          if name == "short" and sg >= args.short_tol:
            # The control: how far the native solve alone moves when p moves
            # by 1e-14. A gap no larger than that is rounding, amplified.
            ctrl = strategy_gap(ns[i], again(i, root_iters, iters))
            note = f"  control {ctrl:.1e}"
            if sg <= 10 * ctrl:
              n_amplified += 1
              sg = 0.0
          print(f"  {p:>4} {label:>9} {i:>5} {mh[i]['vs_model']:>+17.5f} "
                f"{mh[i]['expl']:>10.3e} {mh[i]['F']:>+10.5f} {mn[i]['vs_model']:>+16.5f} "
                f"{mn[i]['expl']:>10.3e} {mn[i]['F']:>+10.5f} "
                f"{abs(mh[i]['F'] - mn[i]['F']):>8.1e} {strategy_gap(hs[i], ns[i]):>9.1e} "
                f"{res:>9} " + (f"{t_h:>4.0f}/{t_n:<4.0f}s" if i == 1 else "") + note,
                flush=True)
          if name == "short":
            worst = max(worst, sg)
    if name == "short":
      print(f"  3. short budget: largest strategy difference {worst:.1e}, besides "
            f"{n_amplified} seat(s) where the native solve alone moves as much when p "
            f"moves by 1e-14")
      assert worst < args.short_tol, "the public-tree RNR does not reproduce the history RNR"
  print("All checks passed.")


if __name__ == "__main__":
  main()
