"""What does leaf-rollout noise cost the full re-solve in value?

  uv run python scripts/policy_gradient/rnr_full_value.py RUN_DIR --seed S --hands N --out V.jsonl \\
      [--ref f8k16s0] [--eval f1024k1024s2] [--candidates f8k16s0 f8k16s1 ...]

Plays hands against LocalSlumbot with the ``--ref`` setting (specs as in
``rnr_full_check.py``: ``f<free>k<known>s<seed>[b<buckets>][i<iterations>]``).
At every solve it plays, an evaluation game of the same state is built with the
``--eval`` setting: many rollouts and a seed no candidate uses, so its leaf
tables are independent of every candidate's. Each candidate setting solves the
state with its own tables (never played), and its strategy is scored in the
evaluation game by ``FullRNRResolver.objective``: the RNR objective
``F = p · (value against the model) + (1 − p) · (value against a free opponent
best-responding behind the gadget)``. The evaluation game is also solved
itself, which gives the best ``F`` found there; a candidate's loss is that best
minus its own ``F``.

The best is in-sample (solved on the tables it is scored on), so every loss
includes the evaluation tables' own noise, and the losses of the 1024-game
candidates measure that floor. A setting costs value if its loss is clearly
above that floor. Values are in big blinds per unit of the hand pairs' weight
at the solved state. One JSONL line per (solve, candidate); the preflop solves
of every setting are cached under ``--cache-root``.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from oppex.cfr import equity
from oppex.cfr import rnr_range_cfr as RR
from oppex.policy_gradient.rnr_full import T, FullRNRResolver
from oppex.policy_gradient.slumbot.local import LocalSlumbot
from oppex.policy_gradient.slumbot.play import play_hand
from oppex.policy_gradient.slumbot.rnr_full_agent import SlumbotFullRNRAgent
from oppex.policy_gradient.slumbot.rollouts import SlumbotRollouts
from rnr_full_check import parse_spec

CANDIDATES = ["f8k16s0", "f8k16s1", "f64k64s0", "f256k16s0", "f256k256s0", "f1024k16s0",
              "f1024k1024s0", "f1024k1024s1"]


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--seed", type=int, required=True, help="deal seed (play_slumbot's --seed)")
  ap.add_argument("--hands", type=int, default=2)
  ap.add_argument("--p", type=float, default=0.2)
  ap.add_argument("--ref", default="f8k16s0", help="the played setting")
  ap.add_argument("--eval", default="f1024k1024s2", help="the evaluation game's setting")
  ap.add_argument("--candidates", nargs="+", default=CANDIDATES)
  ap.add_argument("--games-per-call", type=int, default=4096)
  ap.add_argument("--cache-root", required=True, help="one preflop cache per setting below it")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()
  if args.eval in args.candidates:
    ap.error("the evaluation setting must not be a candidate: its tables would not be independent")

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  gpc = args.games_per_call
  rk = parse_spec(args.ref)
  agent = SlumbotFullRNRAgent(args.run_dir, None, "params", ev, p=args.p,
                              n_buckets=rk["n_buckets"], free_games=rk["free_games"],
                              known_games=rk["known_games"], iters=rk["iters"],
                              seed=rk["seed"], depth=4, call_streets=0, games_per_call=gpc,
                              cache_dir=os.path.join(args.cache_root, args.ref))
  ref = agent.resolver

  # Every other setting shares the agent's Slumbot model (so the same real
  # strings) and has its own known-branch rollouts and caches.
  def resolver(spec):
    kw = parse_spec(spec)
    g = kw["known_games"]
    rollouts = SlumbotRollouts(agent, agent.model, n_games=g, chunk=max(32, gpc // g),
                               real_chips=True)
    return FullRNRResolver(agent, ev, args.p, model=agent.model, rollouts=rollouts,
                           depth=ref.depth, games_per_call=gpc,
                           cache_dir=os.path.join(args.cache_root, spec), **kw)

  evaluator = resolver(args.eval)
  cands = {spec: (ref if spec == args.ref else resolver(spec)) for spec in args.candidates}
  others = [evaluator] + [c for c in cands.values() if c is not ref]

  out = open(args.out, "a")
  where = {"hand": -1}
  ref_solve, ref_new_hand = ref.solve, ref.new_hand

  def sync(r):
    # A resolver on the reference's state: seat, cards, our earlier rows.
    r.seat, r.cards, r.rows, r._E = ref.seat, ref.cards, dict(ref.rows), ref._E

  def solve(history, board):
    sol = ref_solve(history, board)
    history_t = tuple(int(a) for a in history)
    board_l = [int(c) for c in board]
    sync(evaluator)
    t0 = time.time()
    g = evaluator.build_game(history_t, board_l)
    best = RR.solve(g["tree"], ref.seat, g["game"], evaluator.iters, T)
    rows = {n.path: best.sigma[i] for i, n in enumerate(g["tree"].nodes)
            if n.player == ref.seat}
    top = evaluator.objective(g, rows, best.tau[ref.seat])
    t_eval = time.time() - t0
    base = {"seed": args.seed, "hand": where["hand"], "seat": ref.seat,
            "history": list(history_t), "board": board_l, "street": len(board_l),
            "eval": args.eval, "best_F_bb": top["F_bb"], "best_known_bb": top["known_bb"],
            "best_free_bb": top["free_bb"], "t_eval": t_eval}
    for spec, c in cands.items():
      t1 = time.time()
      if c is ref:
        cs = sol
      else:
        sync(c)
        cs = c.solve(history_t, board_l)
      o = evaluator.objective(g, cs["rows"], cs["tau"])
      rec = dict(base, candidate=spec, cached=bool(cs["stats"].get("cached")),
                 t=time.time() - t1, loss_bb=top["F_bb"] - o["F_bb"],
                 **{f"{k}": v for k, v in o.items()})
      out.write(json.dumps(rec) + "\n")
      out.flush()
      print(f"hand {where['hand']} street {len(board_l)} {history_t} {spec}: F {o['F_bb']:+.4f}, "
            f"loss {rec['loss_bb']:.4f} BB (known {o['known_bb']:+.4f}, free {o['free_bb']:+.4f}; "
            f"{rec['t']:.0f} s)", flush=True)
    return sol

  def new_hand(seat, hole):
    ref_new_hand(seat, hole)
    for r in others:
      r.new_hand(seat, hole)

  ref.solve, ref.new_hand = solve, new_hand

  client = LocalSlumbot(seed=args.seed + 1, duplicate=True)
  rng = np.random.default_rng(args.seed)
  for h in range(args.hands):
    where["hand"] = h
    hand = play_hand(client, agent, rng)
    print(f"hand {h}: {hand['action']} {hand['winnings']:+d}", flush=True)
  out.close()


if __name__ == "__main__":
  main()
