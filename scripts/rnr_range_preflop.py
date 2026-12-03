"""The full-range RNR re-solver (``oppex.cfr.rnr_range_cfr``) against the joint RNR, 10 BB preflop.

  uv run python scripts/rnr_range_preflop.py --model chump|perturbed [--p 0 0.1 0.5 1]

The limp game of ``rnr_preflop.py`` has no leaves, so without a gadget the
range solver's root solve is the full-game RNR, which ``oppex.cfr.general.rnr``
(validated against the history-game RNR on Leduc) also computes. Both are
solved for the same number of iterations and compared on the value against the
model, the exploitability of our strategy alone and F, per seat.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rnr_preflop import SCHEME, Preflop, chump, metrics, perturbed  # noqa: E402

from oppex.cfr import equity  # noqa: E402
from oppex.cfr import rnr_range_cfr as RR  # noqa: E402
from oppex.cfr.cards import N_HANDS  # noqa: E402
from oppex.cfr.general import rnr as P  # noqa: E402


def range_rnr(game, ev, i, p, model, iters):
  tree = game.tree
  A = tree.n_actions
  sig_k = np.full((len(tree.nodes), N_HANDS, A), 1.0 / A)
  for n, nd in enumerate(tree.nodes):
    if nd.player != i:
      sig_k[n] = model[("D", n)]
  ones = jnp.ones(N_HANDS)
  g = RR.RangeGame(jnp.asarray(p), jnp.asarray(ev), ones, jnp.asarray(sig_k), ones,
                   jnp.full(N_HANDS, -jnp.inf), jnp.zeros((0, 1, 1, N_HANDS, N_HANDS)),
                   jnp.zeros((0, 1, 1, N_HANDS, N_HANDS)))
  sol = RR.solve(tree, i, g, iters, 1)
  return {("D", n): sol.sigma[n] for n, nd in enumerate(tree.nodes) if nd.player == i}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="perturbed")
  ap.add_argument("--p", type=float, nargs="+", default=[0.0, 0.1, 0.5, 1.0])
  ap.add_argument("--iters", type=int, default=1000)
  ap.add_argument("--tol", type=float, default=2e-3, help="largest allowed |ΔF| in BB per hand")
  args = ap.parse_args()
  game = Preflop(10.0, 200_000)
  ev = np.asarray(equity.preflop_ev_matrix(n_boards=200_000, progress=False), np.float64)
  model = chump(game) if args.model == "chump" else perturbed(game, 0.5)
  print(f"full-range RNR solver vs the joint RNR, 10 BB limp game, {args.model} model, "
        f"{args.iters} iterations each; BB per hand")
  worst = 0.0
  for p in args.p:
    t0 = time.time()
    joint = [P.full_rnr(game.pg, i, p, model, args.iters, SCHEME) for i in (0, 1)]
    t1 = time.time()
    rng = [range_rnr(game, ev, i, p, model, args.iters) for i in (0, 1)]
    t2 = time.time()
    jp, jm = metrics(game, joint, model, p)
    rp, rm = metrics(game, rng, model, p)
    for name, per, m, dt in (("joint", jp, jm, t1 - t0), ("range", rp, rm, t2 - t1)):
      print(f"  p {p:<4} {name:>5}: vs model {m['vs_model']:+.5f} expl {m['expl']:.3e} "
            f"F {m['F']:+.5f} (SB {per[0]['F']:+.5f}, BB {per[1]['F']:+.5f}) {dt:5.0f}s")
    worst = max(worst, *(abs(jp[i]["F"] - rp[i]["F"]) for i in (0, 1)))
  print(f"largest |ΔF| per seat: {worst:.2e} BB")
  assert worst < args.tol


if __name__ == "__main__":
  main()
