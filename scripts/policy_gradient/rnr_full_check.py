"""Are the full re-solve's settings accurate enough? Sensitivity of its solves.

  uv run python scripts/policy_gradient/rnr_full_check.py RUN_DIR --seed S --hands N --out C.jsonl \
      [--ref f8k16s0] [--variants f8k16s1 f16k32s0 f8k16s0b16 f8k16s0i1000] [--save-rows DIR]

Plays hands against LocalSlumbot with the reference full-range RNR re-solver
(``rnr_full.py``, p = 0.2, depth 4). At every solve it plays, the same state
(seat, history, board, our earlier rows, Slumbot's real strings) is also solved
by variant resolvers, which are never played. A setting is a spec
``f<free games>k<known games>s<rollout seed>[b<buckets>][i<iterations>]``
(defaults 8 buckets, 500 iterations). The reference default ``f8k16s0`` is the
setting of the cancelled 100k run; the default variants are

* ``f8k16s1``: the reference with rollout seed 1, the rollout-noise baseline
  (on a GPU it also carries the nondeterminism of GPU reductions);
* ``f16k32s0``: 2x games per cell;
* ``f8k16s0b16``: 16 buckets instead of 8;
* ``f8k16s0i1000``: 1000 DCFR iterations.

For each variant and solve, one JSONL line compares our strategy at the
decision being made: the total variation at our hand, the range-weighted mean
total variation over our hands (weights: our reach at the decision, live hands
only), and the total variation of the range's action frequencies. A setting
matters if its variant moves our strategy clearly more than another seed does.
With ``--save-rows``, every solve also writes the full-range rows of the
reference and of each variant at the decision, with the weights, to one
``.npz``, so that any two settings can be compared after the run. Every setting
has its own preflop solve cache under ``--cache-root``, shared between runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

from oppex.cfr import equity
from oppex.cfr.cards import HAND_INDEX
from oppex.policy_gradient.resolving import compatible
from oppex.policy_gradient.rnr_full import FullRNRResolver
from oppex.policy_gradient.slumbot.local import LocalSlumbot
from oppex.policy_gradient.slumbot.play import play_hand
from oppex.policy_gradient.slumbot.rnr_full_agent import SlumbotFullRNRAgent
from oppex.policy_gradient.slumbot.rollouts import SlumbotRollouts

_SPEC = re.compile(r"f(\d+)k(\d+)s(\d+)(?:b(\d+))?(?:i(\d+))?$")


def parse_spec(spec: str) -> dict:
  """Resolver settings of ``f<free>k<known>s<seed>[b<buckets>][i<iterations>]``."""
  m = _SPEC.match(spec)
  if not m:
    raise ValueError(f"bad setting {spec!r}")
  f, k, sd, b, it = m.groups()
  return dict(free_games=int(f), known_games=int(k), seed=int(sd),
              n_buckets=int(b or 8), iters=int(it or 500))


def _tv(a, b) -> np.ndarray:
  return 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum(-1)


def compare(ref_rows, var_rows, weights, ours: int) -> dict:
  """Our strategy at one decision under two settings: total variations."""
  tv = _tv(ref_rows, var_rows)
  w = weights / weights.sum()
  return {"tv_ours": float(tv[ours]), "tv_range": float(w @ tv),
          "tv_freq": float(_tv(w @ ref_rows, w @ var_rows))}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--seed", type=int, required=True, help="deal seed (play_slumbot's --seed)")
  ap.add_argument("--hands", type=int, default=10)
  ap.add_argument("--p", type=float, default=0.2)
  ap.add_argument("--ref", default="f8k16s0", help="the played setting")
  ap.add_argument("--variants", nargs="+",
                  default=["f8k16s1", "f16k32s0", "f8k16s0b16", "f8k16s0i1000"])
  ap.add_argument("--save-rows", help="directory for one .npz of full-range rows per solve")
  ap.add_argument("--games-per-call", type=int, default=4096)
  ap.add_argument("--cache-root", required=True, help="one preflop cache per resolver below it")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  gpc = args.games_per_call
  rk = parse_spec(args.ref)
  agent = SlumbotFullRNRAgent(args.run_dir, None, "params", ev, p=args.p,
                              n_buckets=rk["n_buckets"], free_games=rk["free_games"],
                              known_games=rk["known_games"], iters=rk["iters"],
                              seed=rk["seed"], depth=4, call_streets=0,
                              games_per_call=gpc,
                              cache_dir=os.path.join(args.cache_root, args.ref))
  ref = agent.resolver
  if args.save_rows:
    os.makedirs(args.save_rows, exist_ok=True)

  # The variants share the agent's Slumbot model, so they see the same real
  # strings; each has its own known-branch rollouts and caches.
  variants = {}
  for name in args.variants:
    kw = parse_spec(name)
    g = kw["known_games"]
    rollouts = SlumbotRollouts(agent, agent.model, n_games=g, chunk=max(32, gpc // g),
                               real_chips=True)
    variants[name] = FullRNRResolver(agent, ev, args.p, model=agent.model, rollouts=rollouts,
                                     depth=ref.depth, games_per_call=gpc,
                                     cache_dir=os.path.join(args.cache_root, name), **kw)

  out = open(args.out, "a")
  where = {"hand": -1}

  # Every played solve: the variants solve the same state, which is
  # copied from the reference (our earlier rows, the board's matrices).
  ref_solve, ref_new_hand = ref.solve, ref.new_hand

  def solve(history, board):
    sol = ref_solve(history, board)
    history_t = tuple(int(a) for a in history)
    board_l = [int(c) for c in board]
    r = ref._r_ours(history_t, board_l) * compatible([], board_l)
    ours = int(HAND_INDEX[ref.cards[0], ref.cards[1]])
    base = {"seed": args.seed, "hand": where["hand"], "seat": ref.seat,
            "history": list(history_t), "board": board_l, "street": len(board_l),
            "ref_cached": bool(sol["stats"].get("cached")),
            "ref_t": sol["stats"]["t_total"], "ref_probs_ours": sol["rows"][history_t][ours].tolist()}
    saved = {args.ref: np.asarray(sol["rows"][history_t], np.float32)}
    for name, v in variants.items():
      v.seat, v.cards, v.rows, v._E = ref.seat, ref.cards, dict(ref.rows), ref._E
      t0 = time.time()
      vs = v.solve(history_t, board_l)
      saved[name] = np.asarray(vs["rows"][history_t], np.float32)
      rec = dict(base, variant=name, cached=bool(vs["stats"].get("cached")),
                 t=time.time() - t0, probs_ours=vs["rows"][history_t][ours].tolist(),
                 **compare(sol["rows"][history_t], vs["rows"][history_t], r, ours))
      out.write(json.dumps(rec) + "\n")
      out.flush()
      print(f"hand {where['hand']} street {len(board_l)} {history_t} {name}: "
            f"tv ours {rec['tv_ours']:.3f}, range {rec['tv_range']:.3f}, "
            f"freq {rec['tv_freq']:.3f} ({rec['t']:.0f} s)", flush=True)
    if args.save_rows:
      where["solve"] = where.get("solve", -1) + 1
      path = os.path.join(args.save_rows, f"s{args.seed}_h{where['hand']:03d}_"
                                          f"n{where['solve']:03d}.npz")
      np.savez_compressed(path, weights=r, ours=ours, seat=ref.seat,
                          history=np.array(history_t, np.int32),
                          board=np.array(board_l, np.int32),
                          names=np.array(list(saved)), rows=np.stack(list(saved.values())))
    return sol

  def new_hand(seat, hole):
    ref_new_hand(seat, hole)
    for v in variants.values():
      v.new_hand(seat, hole)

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
