"""Depth-limited RNR with safe re-solving in the preflop HUNL game, against a fixed model.

  uv run python scripts/rnr_preflop.py --model chump|perturbed [--bb 10] [--p 0 1 0.1 0.5]

**The game** is the limp tree of ``solve_pushfold.py --limp`` (no bet bins):
the SB folds, limps or shoves; after a limp the BB checks (a checkdown,
valued as a showdown for the pot) or shoves; an all-in is called or folded.
Showdowns pay ``stake · EV`` with the cached Monte Carlo equity matrix, so the
game is exact given that matrix, and its value and a Nash equilibrium come
from the sequence-form LP.

**RNR on the public tree** (``oppex.cfr.general.rnr``, validated against the
history-game RNR on Leduc by ``rnr_leduc_public.py``). The root solve stops
after the SB's first action, with normal-form leaves: no card is dealt below,
so each player's continuations are the pure strategies of the rest of the
hand and the depth-limited game is exact. The limp and shove subgames are
then re-solved to the end of the hand in the RNR gadget (variant B and CBVs
by default, as in ``rnr_leduc.py``). A subgame where the exploiter does not act
(the shove subgame when the exploiter is the SB) is not re-solved.

**Metrics** in BB per hand, per seat and their mean: value against the model,
exploitability of our strategy alone (the seat's LP value minus our
worst-case value), and ``F = p·vs_model + (1 - p)·worst``. The ground truth is
the full-game RNR solved without a depth limit. One PSCFR iteration costs
about 150 ms here (two traversals over 1326 × 2652 matrices), so the default
budgets are a third of ``rnr_leduc.py``'s.

**Checks** (asserted):

1. Frozen model rows stay bit-identical through every solve.
2. The RNR games are weighted correctly: under random strategies (Kuhn
   mixtures at the leaves) the full and the depth-limited RNR game are worth
   ``p·u(ours, model) + (1 - p)·u(ours, free)`` in the full game.
3. ``p = 0``: the compound is near a Nash equilibrium (our strategy's
   exploitability per seat below ``--nash-tol``).
4. ``p = 1``: our value against the model equals the exact best response's,
   for the compound and for the full-game RNR.
5. Variant B with CBVs does not lower the objective, up to ``--monotone-tol``.
"""

from __future__ import annotations

import argparse
import time

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from oppex.cfr import equity, seqform, solver, tree  # noqa: E402
from oppex.cfr.cards import N_DEALS, N_HANDS  # noqa: E402
from oppex.cfr.general import pscfr  # noqa: E402
from oppex.cfr.general import rnr as P  # noqa: E402
from oppex.cfr.general.depth_limit import cut, kuhn_tau, leaf_rows, to_rows  # noqa: E402
from oppex.cfr.general.from_poker import from_poker  # noqa: E402
from oppex.envs import betting  # noqa: E402
from oppex.envs.betting import CALL, FOLD  # noqa: E402

SCHEME = dict(alternating=True, discount=solver.DCFR)
MAIN = ("B", "cbv")
VARIANTS = (("B", "cbv"), ("B", "avg"), ("A", "cbv"))
BIG_BLIND = 2.0


class Preflop:
  """The limp tree as a ``PublicGame``, its depth-1 cuts and its LP equilibrium."""

  def __init__(self, bb: float, boards: int):
    self.stack = bb * BIG_BLIND
    ev = np.asarray(equity.preflop_ev_matrix(n_boards=boards, progress=False), np.float64)
    rules = betting.make_rules(self.stack, 1.0, BIG_BLIND, 2.0, 0)
    self.tree = tree.build_preflop_tree(rules, allow_limp=True)
    self.pg = from_poker(self.tree, ev, dtype=np.float64)
    # Depth limit after the SB's first action.
    self.cuts = [("D", ch[1]) for ch in self.tree.nodes[0].child if ch and ch[0] == "D"]
    # Chips per deal summed over deals -> BB per hand.
    self.scale = 1.0 / (N_DEALS * BIG_BLIND)

    t0 = time.time()
    v, r0, r1, sf = seqform.solve(self.tree, ev, N_HANDS, method="highs-ipm")
    self.lp_time = time.time() - t0
    self.v0 = v / BIG_BLIND
    self.nash = {("D", n): s for p, r in ((0, r0), (1, r1))
                 for n, s in seqform.behaviour_strategy(self.tree, sf, r, p).items()}

  def seat_states(self, p: int) -> list:
    return [("D", n) for n, nd in enumerate(self.tree.nodes) if nd.player == p]

  def facing_allin(self, ref) -> bool:
    nd = self.tree.nodes[ref[1]]
    return float(nd.betting.committed[1 - nd.player]) >= self.stack


# ── Opponent models ──────────────────────────────────────────────────────────


def chump(game: Preflop) -> dict:
  """Always call: limp as the SB, check as the BB after a limp, call every shove."""
  return {("D", n): np.tile(np.eye(game.tree.n_actions)[CALL], (N_HANDS, 1))
          for n in range(len(game.tree.nodes))}


def perturbed(game: Preflop, eps: float) -> dict:
  """The LP Nash, with ``eps`` of its folds facing an all-in turned into calls."""
  out = {}
  for ref, s in game.nash.items():
    s = np.array(s, float)
    if game.facing_allin(ref):
      s[:, CALL] += eps * s[:, FOLD]
      s[:, FOLD] *= 1.0 - eps
    out[ref] = s
  return out


# ── Checks ───────────────────────────────────────────────────────────────────


def check_values(game: Preflop, model: dict, p=0.3, seed=0):
  # Check 2: the RNR games under random strategies, against the full game.
  rng = np.random.default_rng(seed)
  full, A = game.pg, game.tree.n_actions
  rand = ({}, {})
  for n, nd in enumerate(game.tree.nodes):
    m = np.asarray(nd.legal, bool)
    s = np.zeros((N_HANDS, A))
    s[:, m] = rng.dirichlet(np.ones(m.sum()), N_HANDS)
    rand[nd.player][("D", n)] = s
  root, conts = cut(full, game.cuts)
  z = np.zeros((0, 1))
  worst = 0.0
  for i in (0, 1):
    o = 1 - i
    u = lambda opp: pscfr.root_value(full, to_rows(full, P._seat(i, rand[i], opp)), z)[0]
    want = p * u(model) + (1 - p) * u(rand[o])
    opp = {r: np.concatenate([model[r], rand[o][r]]) for r in rand[o]}
    G, _ = P.rnr_game(full, i, p, model)
    got = [pscfr.root_value(G, to_rows(G, P._seat(i, rand[i], opp)), z)[0]]
    leaf_model = {r: kuhn_tau(conts[r][o], model, N_HANDS) for r in conts}
    R, _ = P.rnr_game(root, i, p, model, leaf_model)
    t_i = {r: kuhn_tau(conts[r][i], rand[i], N_HANDS) for r in conts}
    t_o = {r: np.concatenate([np.eye(len(conts[r][o]))[[0] * N_HANDS],
                              kuhn_tau(conts[r][o], rand[o], N_HANDS)]) for r in conts}
    got.append(pscfr.root_value(R, to_rows(R, P._seat(i, rand[i], opp)),
                                leaf_rows(R, P._seat(i, t_i, t_o)))[0])
    worst = max(worst, *(abs(x - want) / abs(want) for x in got))
  print(f"  2. RNR games (p = {p}) under random strategies vs p·u(model) + (1-p)·u(free): "
        f"largest relative error {worst:.1e} (full game and depth-limited, both seats)")
  assert worst < 1e-12


def metrics(game, strat_by_seat, model, p):
  # Per-seat metrics and their mean, in BB per hand.
  per = [P.seat_metrics(game.pg, strat_by_seat[i], model, i, p, game.v0, game.scale)
         for i in (0, 1)]
  return per, {k: 0.5 * (per[0][k] + per[1][k]) for k in per[0]}


def fmt(m):
  return (f"{m['vs_model']:>+10.5f} {m['worst']:>+10.5f} {m['expl']:>10.3e} "
          f"{m['F']:>+10.5f}")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="chump")
  ap.add_argument("--perturb", type=float, default=0.5)
  ap.add_argument("--bb", type=float, default=10.0)
  ap.add_argument("--boards", type=int, default=200_000)
  ap.add_argument("--p", type=float, nargs="+", default=[0.0, 1.0, 0.1, 0.5])
  ap.add_argument("--root-iters", type=int, default=300)
  ap.add_argument("--iters", type=int, default=1000)
  ap.add_argument("--truth-iters", type=int, default=1000)
  ap.add_argument("--br-tol", type=float, default=1e-4)
  ap.add_argument("--nash-tol", type=float, default=1e-3)
  ap.add_argument("--monotone-tol", type=float, default=1e-3)
  args = ap.parse_args()

  game = Preflop(args.bb, args.boards)
  model = chump(game) if args.model == "chump" else perturbed(game, args.perturb)
  print(f"Preflop HUNL ({args.bb:g} BB limp tree, MC equity {args.boards:,} boards) RNR "
        f"against the {args.model} model"
        + (f" (eps {args.perturb})" if args.model == "perturbed" else "")
        + f"; LP game value to the SB {game.v0:+.6f} BB ({game.lp_time:.0f}s)")
  per, mean = metrics(game, (game.nash, game.nash), model, 0.0)
  print(f"  model: best response wins {per[0]['br_vs_model']:+.5f} (SB), "
        f"{per[1]['br_vs_model']:+.5f} (BB), mean {mean['br_vs_model']:+.5f} BB/hand; "
        f"the LP Nash wins {mean['vs_model']:+.5f}; LP Nash exploitability "
        f"{per[0]['expl']:.1e} / {per[1]['expl']:.1e}")
  print("  1. frozen model rows: asserted bit-identical inside every solve")
  check_values(game, model)

  print(f"\nRNR walk: root solve {args.root_iters} iterations, re-solves {args.iters}, "
        f"full-game RNR {args.truth_iters}; alternating DCFR, PSCFR; BB per hand")
  print(f"  {'p':>4} {'variant':>9} {'seat':>5} {'vs model':>10} {'worst':>10} "
        f"{'expl':>10} {'F':>10} {'F - F_par':>10} {'F_true - F':>10} {'resolved':>8} "
        f"{'max exceed':>10} {'time':>6}")
  for p in args.p:
    t0 = time.time()
    truth = [P.full_rnr(game.pg, i, p, model, args.truth_iters, SCHEME) for i in (0, 1)]
    t_per, t_mean = metrics(game, truth, model, p)
    t_truth = time.time() - t0
    for seat, m in (("SB", t_per[0]), ("BB", t_per[1]), ("mean", t_mean)):
      print(f"  {p:>4} {'full RNR':>9} {seat:>5} {fmt(m)} {'':>10} {'':>10} {'':>8} {'':>10} "
            + (f"{t_truth:>5.0f}s" if seat == "mean" else ""), flush=True)
    for weights, alt_kind in (VARIANTS if 0 < p < 1 else (MAIN,)):
      t0 = time.time()
      runs = [P.rnr_walk(game.pg, game.cuts, i, p, model, args.root_iters, args.iters, SCHEME,
                         weights, alt_kind) for i in (0, 1)]
      c_per, c_mean = metrics(game, [r[0] for r in runs], model, p)
      p_per, p_mean = metrics(game, [r[1] for r in runs], model, p)
      dt = time.time() - t0
      name = f"{weights}+{alt_kind}"
      for seat, m, mp, mt, log in (("SB", c_per[0], p_per[0], t_per[0], runs[0][2]),
                                   ("BB", c_per[1], p_per[1], t_per[1], runs[1][2]),
                                   ("mean", c_mean, p_mean, t_mean, None)):
        # Exceedances are per unit of opponent mass, so also BB per hand.
        extra = (f"{log['resolved']:>3}/{log['resolved'] + log['skipped']:<4} "
                 f"{max(log['exceed'], default=float('nan')) / BIG_BLIND:>+10.2e}" if log
                 else f"{'':>8} {'':>10}")
        print(f"  {p:>4} {name:>9} {seat:>5} {fmt(m)} {m['F'] - mp['F']:>+10.2e} "
              f"{mt['F'] - m['F']:>+10.2e} {extra} "
              + (f"{dt:>5.0f}s" if seat == "mean" else ""), flush=True)

      if (weights, alt_kind) == MAIN:
        # Check 5: variant B with CBVs does not lower the objective.
        for i in (0, 1):
          assert c_per[i]["F"] >= p_per[i]["F"] - args.monotone_tol, \
            f"re-solving lowered F in seat {i}"
      if p == 0:
        # Check 3: the Nash component.
        e = [m["expl"] for m in c_per]
        print(f"       3. p = 0: exploitability of the compound {e[0]:.2e} (SB) / "
              f"{e[1]:.2e} (BB); full-game solve {t_per[0]['expl']:.2e} / "
              f"{t_per[1]['expl']:.2e}")
        assert max(e) < args.nash_tol
      if p == 1:
        # Check 4: the best response to the model.
        gaps = [abs(m["vs_model"] - m["br_vs_model"]) for m in (*c_per, *t_per)]
        print(f"       4. p = 1: |value - best-response value| against the model: compound "
              f"{gaps[0]:.1e} / {gaps[1]:.1e}, full RNR {gaps[2]:.1e} / {gaps[3]:.1e} "
              f"(SB / BB)")
        assert max(gaps) < args.br_tol
  print("All checks passed.")


if __name__ == "__main__":
  main()
