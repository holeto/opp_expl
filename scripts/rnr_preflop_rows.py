"""Per-hand (unsafe) RNR re-solving in the 10 BB preflop game, where it can be measured.

  uv run python scripts/rnr_preflop_rows.py --model chump|perturbed [--p 0.1 0.3 0.5]

The HUNL sweep re-solves only the hand we hold, with our other hands fixed at
the blueprint (``oppex.cfr.rnr_row_cfr``, ``notes/hunl_unsafe_rnr.md``). Its
exploitability cannot be measured in HUNL. Here, in the limp game of
``rnr_preflop.py`` (exact, no leaves), every hand can be re-solved and the
compound evaluated exactly. Each solve is rooted at the start of the hand,
with the Resolve gate in front of the free opponent and CBV alternative values
against the parent.

1. **Against the joint RNR** (``oppex.cfr.general.rnr``): with the fixed rows
   at the joint RNR solution σ* and alt = CBV vs σ*, replacing a single row by
   its re-solve must not lower F beyond solve error (σ* maximises F). Checked
   on a sample of hands per seat.
2. **How unsafe option 2 is**: every hand re-solved on its own, the fixed rows
   at the LP Nash (the blueprint's stand-in). The compound's value against the
   model, exploitability and F, next to the joint RNR's at the same p.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rnr_preflop import SCHEME, Preflop, chump, metrics, perturbed  # noqa: E402

from oppex.cfr import equity  # noqa: E402
from oppex.cfr import rnr_row_cfr as R  # noqa: E402
from oppex.cfr.cards import MASK_NP, N_HANDS  # noqa: E402
from oppex.cfr.general import rnr as P  # noqa: E402
from oppex.cfr.tree import FOLD_T, SHOWDOWN_T  # noqa: E402


# ── Row games on the preflop tree ────────────────────────────────────────────


class Rows:
  """Everything a row solve in seat ``i`` shares across our hands."""

  def __init__(self, game: Preflop, ev: np.ndarray, i: int, model: dict, parent: dict):
    self.game, self.ev, self.i = game, ev, i
    tree = game.tree
    self.tree = tree
    n_term = len(tree.terminals)
    # Our reach (parent) and the model's per hand at every terminal.
    w = np.ones((len(tree.nodes), N_HANDS))
    rk = np.ones((len(tree.nodes), N_HANDS))
    self.w_term = np.zeros((n_term, N_HANDS))
    self.rk_term = np.zeros((n_term, N_HANDS))
    for n, nd in enumerate(tree.nodes):
      for a, ch in enumerate(nd.child):
        if ch is None:
          continue
        mine = nd.player == i
        wa = w[n] * (parent[("D", n)][:, a] if mine else 1.0)
        ra = rk[n] * (1.0 if mine else model[("D", n)][:, a])
        if ch[0] == "D":
          w[ch[1]], rk[ch[1]] = wa, ra
        else:
          self.w_term[ch[1]], self.rk_term[ch[1]] = wa, ra
    # Chips to us per (our hand, their hand) at each terminal, folded with
    # card removal: a fold pays a constant, a showdown stake · EV.
    to_us = 1.0 if i == 0 else -1.0
    self.kind = [t.kind for t in tree.terminals]
    self.const = np.array([to_us * t.const for t in tree.terminals])
    self.stake = np.array([t.stake for t in tree.terminals])
    # B_z with every row at the parent; a row's solve takes its own share out.
    self.B_all = np.stack([self._against(z, self.w_term[z]) for z in range(n_term)])
    self.parent = parent

  def _against(self, z: int, w: np.ndarray) -> np.ndarray:
    # Σ_h0 w(h0) payoff(z, h0, h) per opponent hand h.
    if self.kind[z] == FOLD_T:
      return self.const[z] * (MASK_NP @ w)
    if self.kind[z] == SHOWDOWN_T:
      return self.stake[z] * (w @ self.ev)
    return np.zeros(N_HANDS)

  def row_payoff(self, h: int) -> np.ndarray:
    # A_z(h') for our hand h, (n_term, H).
    e = np.zeros(N_HANDS)
    e[h] = 1.0
    return np.stack([self._against(z, e) for z in range(len(self.kind))])

  def row_game(self, h: int, p: float, alt=None) -> R.RowGame:
    """The re-solve of our hand ``h``; ``alt`` defaults to the CBV vs the parent."""
    A = self.row_payoff(h)
    B = self.B_all - self.w_term[:, h: h + 1] * A
    term_k = (self.rk_term * A).sum(-1)
    H = N_HANDS
    g = R.RowGame(self.tree, self.i, p, term_k, np.zeros((0, 1)), A, B,
                  np.zeros((0, 1, 1, 1)), np.zeros((0, 1, 1)), np.zeros(H, np.int64), np.ones(H),
                  np.zeros((0, H)), 1.0, np.zeros(H), MASK_NP.sum(0).astype(np.float64))
    if alt is None:
      sig = self.row_sigma(self.parent, h)
      _, follow = R.opp_best_response(g, sig, np.zeros((0, 1)))
      alt = -follow / g.mass
    return g._replace(alt=alt)

  def row_sigma(self, strat: dict, h: int) -> np.ndarray:
    # Hand h's rows of a {ref: (H, A)} strategy as the solver's (n_nodes, A).
    A = self.tree.n_actions
    out = np.full((len(self.tree.nodes), A), 1.0 / A)
    for n, nd in enumerate(self.tree.nodes):
      if nd.player == self.i:
        out[n] = strat[("D", n)][h]
    return out


def resolve_rows(rows: Rows, p: float, hands, iters: int) -> dict:
  # Re-solves each hand in `hands` on its own; returns the parent with those
  # rows replaced.
  out = {k: np.array(v) for k, v in rows.parent.items()}
  for h in hands:
    sol = R.solve(rows.row_game(int(h), p), iters)
    for n, nd in enumerate(rows.tree.nodes):
      if nd.player == rows.i:
        out[("D", n)][h] = sol.sigma[n]
  return out


def own_rows(strat: dict, tree, i: int) -> dict:
  return {("D", n): strat[("D", n)] for n, nd in enumerate(tree.nodes) if nd.player == i}


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="perturbed")
  ap.add_argument("--perturb", type=float, default=0.5)
  ap.add_argument("--bb", type=float, default=10.0)
  ap.add_argument("--boards", type=int, default=200_000)
  ap.add_argument("--p", type=float, nargs="+", default=[0.1, 0.3, 0.5])
  ap.add_argument("--iters", type=int, default=300, help="DCFR iterations per row solve")
  ap.add_argument("--truth-iters", type=int, default=1000, help="joint RNR iterations")
  ap.add_argument("--sample", type=int, default=40, help="hands per seat for check 1")
  ap.add_argument("--check1-tol", type=float, default=1e-3)
  args = ap.parse_args()

  game = Preflop(args.bb, args.boards)
  ev = np.asarray(equity.preflop_ev_matrix(n_boards=args.boards, progress=False), np.float64)
  model = chump(game) if args.model == "chump" else perturbed(game, args.perturb)
  per, mean = metrics(game, (game.nash, game.nash), model, 0.0)
  print(f"Per-hand (UNSAFE) RNR re-solving, {args.bb:g} BB limp game, {args.model} model; "
        f"{args.iters} DCFR iterations per row; BB per hand. Model: best response wins "
        f"{mean['br_vs_model']:+.5f}, the LP Nash {mean['vs_model']:+.5f}")
  rng = np.random.default_rng(0)
  print(f"  {'p':>4} {'strategy':>22} {'seat':>5} {'vs model':>10} {'worst':>10} "
        f"{'expl':>10} {'F':>10} {'time':>6}")
  for p in args.p:
    t0 = time.time()
    joint = [own_rows(P.full_rnr(game.pg, i, p, model, args.truth_iters, SCHEME), game.tree, i)
             for i in (0, 1)]
    j_per, j_mean = metrics(game, joint, model, p)
    rows_line(p, "joint RNR (safe)", j_per, j_mean, time.time() - t0)

    # Check 1: single rows re-solved against the joint RNR as the parent.
    t0 = time.time()
    worst_drop = 0.0
    for i in (0, 1):
      rows = Rows(game, ev, i, model, {**joint[i], **own_rows(game.nash, game.tree, 1 - i)})
      for h in rng.choice(N_HANDS, args.sample, replace=False):
        one = resolve_rows(rows, p, [h], args.iters)
        f = P.seat_metrics(game.pg, own_rows(one, game.tree, i), model, i, p, game.v0,
                           game.scale)["F"]
        worst_drop = max(worst_drop, j_per[i]["F"] - f)
    print(f"       1. one row re-solved against the joint RNR: largest drop in F "
          f"{worst_drop:+.2e} BB over {2 * args.sample} rows ({time.time() - t0:.0f}s)")
    assert worst_drop < args.check1_tol, "a row re-solve lowered F against the joint RNR"

    # Every hand re-solved on its own from the LP Nash.
    t0 = time.time()
    comp = []
    for i in (0, 1):
      rows = Rows(game, ev, i, model, game.nash)
      comp.append(own_rows(resolve_rows(rows, p, range(N_HANDS), args.iters), game.tree, i))
    c_per, c_mean = metrics(game, comp, model, p)
    rows_line(p, "per-hand from Nash", c_per, c_mean, time.time() - t0)


def rows_line(p, name, per, mean, dt):
  for seat, m in (("SB", per[0]), ("BB", per[1]), ("mean", mean)):
    print(f"  {p:>4} {name:>22} {seat:>5} {m['vs_model']:>+10.5f} {m['worst']:>+10.5f} "
          f"{m['expl']:>10.3e} {m['F']:>+10.5f} "
          + (f"{dt:>5.0f}s" if seat == "mean" else ""), flush=True)


if __name__ == "__main__":
  main()
