"""Warm-started re-solves in the depth-limited RNR walk on Leduc (public tree).

  uv run python scripts/rnr_warm_leduc.py --model chump|perturbed [--p 0 0.1 0.5]

Each round-2 re-solve of ``oppex.cfr.general.rnr.rnr_walk`` (variant B, CBV
alternative values) starts either from zero tables (cold) or from the parent's
strategy (``pscfr.warm_tables``): ``regret`` mode, Brown & Sandholm's
instantaneous regrets times W, or ``policy`` mode, regrets proportional to the
parent so CFR first plays it. For each re-solve budget the script reports, per
seat and their mean, the RNR objective F, the exploitability of our strategy
alone, F − F_parent and F_full − F against the full-game RNR. Warm starting
helps if it reaches a given F with fewer iterations, and must not end worse
at the largest budgets. The root solve is the same in every run (memoised).
"""

from __future__ import annotations

import argparse
import time

import rnr_leduc as H
from resolve_leduc import SCHEME, Leduc, load_reference
from rnr_leduc_public import Public

from oppex.cfr.general import rnr as P

WARMS = (("cold", 0, None), ("regret10", 10, "regret"), ("policy10", 10, "policy"),
         ("policy100", 100, "policy"))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="perturbed")
  ap.add_argument("--perturb", type=float, default=0.5)
  ap.add_argument("--p", type=float, nargs="+", default=[0.0, 0.1, 0.5])
  ap.add_argument("--iters", type=int, nargs="+", default=[10, 30, 100, 300, 1000, 3000])
  ap.add_argument("--root-iters", type=int, default=1000)
  ap.add_argument("--truth-iters", type=int, default=3000)
  args = ap.parse_args()
  game = Leduc()
  pub = Public(game)
  ref, v_ref, _, _ = load_reference(game)
  model = H.chump(game) if args.model == "chump" else H.perturbed(game, ref, args.perturb)
  pm = pub.model(model)
  print(f"Leduc RNR walk (B+cbv), warm-started re-solves, {args.model} model; root solve "
        f"{args.root_iters}, full-game RNR {args.truth_iters} iterations", flush=True)
  print(f"  {'p':>4} {'iters':>5} {'start':>9} {'seat':>4} {'F':>10} {'expl':>10} "
        f"{'F-F_par':>10} {'F_full-F':>10} {'time':>6}", flush=True)
  memo = {}
  for p in args.p:
    truth = [P.seat_metrics(pub.pg, P.full_rnr(pub.pg, i, p, pm, args.truth_iters, SCHEME), pm,
                            i, p, v_ref) for i in (0, 1)]
    for iters in args.iters:
      for name, w, mode in WARMS:
        t0 = time.time()
        per = []
        for i in (0, 1):
          comp, par, _ = P.rnr_walk(pub.pg, pub.cuts, i, p, pm, args.root_iters, iters, SCHEME,
                                    warm=w, memo=memo, warm_mode=mode or "policy")
          m = P.seat_metrics(pub.pg, comp, pm, i, p, v_ref)
          mp = P.seat_metrics(pub.pg, par, pm, i, p, v_ref)
          per.append((m["F"], m["expl"], m["F"] - mp["F"], truth[i]["F"] - m["F"]))
        dt = time.time() - t0
        for seat, row in ((0, per[0]), (1, per[1]),
                          ("mean", tuple(0.5 * (a + b) for a, b in zip(*per)))):
          print(f"  {p:>4} {iters:>5} {name:>9} {seat:>4} {row[0]:>+10.5f} {row[1]:>10.3e} "
                f"{row[2]:>+10.2e} {row[3]:>+10.2e} " + (f"{dt:>5.0f}s" if seat == "mean" else ""),
                flush=True)
  print("done")


if __name__ == "__main__":
  main()
