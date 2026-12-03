"""Alternative values for the RNR gadget, 10 BB preflop: CBV vs averaged cfvs vs profile value.

  uv run python scripts/rnr_preflop_alt.py --model chump|perturbed [--p 0 0.1 0.5]
      [--root-iters 30 100 300] [--alts cbv avg prof mix]

The depth-limited RNR walk of ``rnr_preflop.py`` (root solve cut after the
SB's first action, exact normal-form leaves, variant-B re-solves of the limp
and shove subgames), run once per alternative value
(``notes/subgame_cfv_options.md``):

* ``cbv``: the free opponent's best-response value against the parent;
* ``avg``: its iteration-averaged leaf cfvs from the root solve;
* ``prof``: its value under the parent's average profile below the cut (our
  and its average continuations), what HUNL would compute per card;
* ``mix``: ``prof``, but the CBV for the hands the free opponent's parent
  strategy brings to the cut with reach below 0.01 (HUNL gets both from the
  same rollouts).

The parent is solved for each of ``--root-iters`` to see how the values behave
when it is far from converged. Besides the walk's metrics (F, F − F_parent,
F_full − F, exploitability) it prints, per re-solved subgame, how far ``avg``
and ``prof`` lie above or below the CBV and the bound's cost term
``(1 − p) · Σ_j m(j) · (cbv(j) − alt(j))`` in BB per hand, also for the hands
the free opponent's parent strategy almost never brings to the cut.

Check (asserted): ``prof ≤ cbv`` for every opponent hand.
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
from rnr_preflop import BIG_BLIND, SCHEME, Preflop, chump, fmt, metrics, perturbed  # noqa: E402

from oppex.cfr.general import rnr as P  # noqa: E402

# Free-opponent parent reach below which a hand counts as rarely reaching the cut.
RARE = 1e-2


def alt_report(game, log, p, seat):
  # One line per re-solved subgame with a free branch: gaps to the CBV per
  # unit (BB) and cost terms (BB per hand). Returns the largest prof - cbv.
  worst = -np.inf
  for a in log["alts"]:
    m, cbv = a["mass"], a["cbv"]
    on = m > 0
    rare = on & (a["reach"] < RARE)
    cost = lambda alt, sel: (1.0 - p) * game.scale * float(m[sel] @ (cbv - alt)[sel])
    excess = (1.0 - p) * game.scale * float(m[on] @ np.maximum(a["avg"] - cbv, 0.0)[on])
    worst = max(worst, float(np.max((a["prof"] - cbv)[on]) / max(np.max(np.abs(cbv)), 1.0)))
    print(f"       {seat} {str(a['ref']):>10}: max(avg - cbv) {np.max((a['avg'] - cbv)[on]) / BIG_BLIND:+.2e}"
          f"  max(prof - cbv) {np.max((a['prof'] - cbv)[on]) / BIG_BLIND:+.2e} BB/unit;"
          f"  cost avg {cost(a['avg'], on):.3e} (excess {excess:.1e})"
          f"  prof {cost(a['prof'], on):.3e} (rare hands {rare.sum()}: {cost(a['prof'], rare):.3e})"
          f"  mix {cost(a['mix'], on):.3e}"
          f" BB/hand", flush=True)
  return worst


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="perturbed")
  ap.add_argument("--perturb", type=float, default=0.5)
  ap.add_argument("--bb", type=float, default=10.0)
  ap.add_argument("--boards", type=int, default=200_000)
  ap.add_argument("--p", type=float, nargs="+", default=[0.0, 0.1, 0.5])
  ap.add_argument("--root-iters", type=int, nargs="+", default=[30, 100, 300])
  ap.add_argument("--iters", type=int, default=1000)
  ap.add_argument("--truth-iters", type=int, default=1000)
  ap.add_argument("--alts", nargs="+", default=["cbv", "avg", "prof", "mix"],
                  choices=["cbv", "avg", "prof", "mix"])
  ap.add_argument("--prof-tol", type=float, default=1e-9,
                  help="largest allowed (prof - cbv) / max|cbv|")
  args = ap.parse_args()

  game = Preflop(args.bb, args.boards)
  model = chump(game) if args.model == "chump" else perturbed(game, args.perturb)
  print(f"Alternative values, 10 BB limp game RNR vs the {args.model} model; root solve "
        f"{args.root_iters} iterations, re-solves {args.iters}, full-game RNR "
        f"{args.truth_iters}; variant B; BB per hand", flush=True)
  print(f"  {'p':>4} {'root':>5} {'alt':>9} {'seat':>5} {'vs model':>10} {'worst':>10} "
        f"{'expl':>10} {'F':>10} {'F - F_par':>10} {'F_full - F':>10} {'time':>6}")
  worst_prof = -np.inf
  for p in args.p:
    t0 = time.time()
    truth = [P.full_rnr(game.pg, i, p, model, args.truth_iters, SCHEME) for i in (0, 1)]
    t_per, t_mean = metrics(game, truth, model, p)
    for seat, m in (("SB", t_per[0]), ("BB", t_per[1]), ("mean", t_mean)):
      print(f"  {p:>4} {'':>5} {'full RNR':>9} {seat:>5} {fmt(m)} {'':>10} {'':>10} "
            + (f"{time.time() - t0:>5.0f}s" if seat == "mean" else ""), flush=True)
    memo = {}
    for root_iters in args.root_iters:
      for k, alt in enumerate(args.alts):
        t0 = time.time()
        runs = [P.rnr_walk(game.pg, game.cuts, i, p, model, root_iters, args.iters, SCHEME,
                           "B", alt, memo=memo, rare=RARE) for i in (0, 1)]
        c_per, c_mean = metrics(game, [r[0] for r in runs], model, p)
        p_per, p_mean = metrics(game, [r[1] for r in runs], model, p)
        dt = time.time() - t0
        for seat, m, mp, mt in (("SB", c_per[0], p_per[0], t_per[0]),
                                ("BB", c_per[1], p_per[1], t_per[1]),
                                ("mean", c_mean, p_mean, t_mean)):
          print(f"  {p:>4} {root_iters:>5} {alt:>9} {seat:>5} {fmt(m)} {m['F'] - mp['F']:>+10.2e} "
                f"{mt['F'] - m['F']:>+10.2e} " + (f"{dt:>5.0f}s" if seat == "mean" else ""),
                flush=True)
        if k == 0 and p < 1:
          # The values depend only on the root solve, so report them once.
          print(f"       parent (root {root_iters}): F {fmt(p_mean)}")
          for i, seat in ((0, "SB"), (1, "BB")):
            worst_prof = max(worst_prof, alt_report(game, runs[i][2], p, seat))
  print(f"largest (prof - cbv) / max|cbv|: {worst_prof:.1e}")
  assert worst_prof <= args.prof_tol, "prof exceeds the CBV"
  print("All checks passed.")


if __name__ == "__main__":
  main()
