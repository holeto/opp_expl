"""How fast are the full re-solve's Slumbot (known-branch) rollouts?

  uv run python scripts/policy_gradient/profile_slumbot_rollouts.py RUN_DIR --seed S \\
      [--states 8] [--games 16] [--chunks 256] [--repeats 2] [--save TABLES.npz]
  uv run python scripts/policy_gradient/profile_slumbot_rollouts.py --compare A.npz B.npz ...

Plays hands against LocalSlumbot with the cheap full re-solver (8 free / 16
known games). At each of its first ``--states`` solves, the known leaf tables of
that state are built again with ``--games`` games per cell, ``--repeats`` times
per ``--chunks`` value (rows per rollout call), without the free-branch rollouts.
The first repeat may read Slumbot's files cold.

``--save`` keeps the tables. ``--compare`` then checks that runs of different
code or threads built the same ones, which they should bit for bit. Other
chunks may differ in a few cells on a GPU, where the batch size changes the
network's rounding and so, rarely, an action.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from oppex.cfr import equity
from oppex.cfr.subgame import build_subgame, replay_betting
from oppex.policy_gradient.resolving import compatible, subgame_reach
from oppex.policy_gradient.rnr_full import FullRNRResolver
from oppex.policy_gradient.slumbot.local import LocalSlumbot
from oppex.policy_gradient.slumbot.play import play_hand
from oppex.policy_gradient.slumbot.rnr_full_agent import SlumbotFullRNRAgent
from oppex.policy_gradient.slumbot.rollouts import SlumbotRollouts

_STREET = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


class _NoFreeRollouts:
  # Stands in for FreeLeafRollouts: zero values, no games.
  def values(self, tree, q_rows, our_cards, board, our_seat, seed, t_pairs, **_):
    return np.zeros((len(q_rows), len(t_pairs))), 0.0


def time_state(agent, ev, ref, history, board, args, tables) -> None:
  # Builds the known leaf tables of one state per chunk size and prints their
  # times. `tables` collects them by state and chunk.
  tree = build_subgame(ref.rules, replay_betting(ref.rules, history)[-1][0], history, ref.depth)
  if not tree.leaves:
    return
  print(f"\n=== {_STREET[len(board)]} {history} board {board} seat {ref.seat}, "
        f"{len(tree.leaves)} leaves, {args.games} games per cell", flush=True)
  for chunk in args.chunks:
    rollouts = SlumbotRollouts(agent, agent.model, n_games=args.games, chunk=chunk,
                               real_chips=True)
    prof = FullRNRResolver(agent, ev, ref.p, model=agent.model, rollouts=rollouts,
                           n_buckets=ref.K, free_games=8, known_games=args.games, depth=ref.depth,
                           leaf_cache=False, solve_cache=False, cache_dir=None)
    prof.free = _NoFreeRollouts()
    prof.seat, prof.cards, prof.rows, prof._E = ref.seat, ref.cards, dict(ref.rows), ref._E
    bucket = prof._buckets(board, prof._E_matrix(board))
    r_k, _ = prof.model.belief(prof.rules, history, [], board, prof.seat)
    _, r_term_k, _ = subgame_reach(tree, r_k, prof.model, [], board, prof.seat)
    # Compile the rollout functions for this chunk shape outside the timing.
    live = compatible([], board)
    rollouts.values_pairs(tree, [(0, live / live.sum(), live / live.sum())], board, prof.seat, [0],
                          [0])
    for rep in range(args.repeats):
      st0 = {k: v for k, v in rollouts.stats.items() if not isinstance(v, list)}
      _, known, info = prof._leaf_tables(tree, board, bucket, r_term_k, prof._real_key(history))
      st = {k: rollouts.stats[k] - v for k, v in st0.items()}
      t = info["t_known_leaves"]
      print(f"chunk {chunk} run {rep}: {t:.2f} s, {st['games'] / max(t, 1e-9):,.0f} games/s; "
            f"Slumbot's side {st['seconds_slumbot']:.2f} s; {st}", flush=True)
      key = f"{_STREET[len(board)]} {history} {board} seat {ref.seat}"
      tables[f"{key} | chunk {chunk} run {rep}"] = np.asarray(known)


def compare(paths) -> None:
  # Every table of a state against the first file's first table of that state.
  first, worst, n, only = {}, 0.0, 0, set()
  for i, path in enumerate(paths):
    with np.load(path) as f:
      states = {k.split(" | ")[0] for k in f.files}
      only |= states ^ set(first) if i else set()
      for k in f.files:
        base = first.setdefault(k.split(" | ")[0], f[k])
        gap = float(np.abs(f[k] - base).max())
        worst, n = max(worst, gap), n + 1
        if gap > 0:
          print(f"{path}: {k}: largest difference {gap:.3e}, {(f[k] != base).mean():.2%} of cells")
  print(f"{n} tables of {len(first)} states, largest difference {worst:.3e}; states missing from "
        f"a file: {len(only)}")
  sys.exit(worst > 0 or bool(only))


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir", nargs="?")
  ap.add_argument("--seed", type=int, default=2000)
  ap.add_argument("--states", type=int, default=8, help="solves to time")
  ap.add_argument("--games", type=int, default=16)
  ap.add_argument("--chunks", type=int, nargs="+", default=[256])
  ap.add_argument("--repeats", type=int, default=2)
  ap.add_argument("--cache-dir", help="the cheap agent's preflop solve cache")
  ap.add_argument("--save", help="write the tables to this .npz")
  ap.add_argument("--compare", nargs="+", metavar="NPZ", help="only compare saved tables")
  args = ap.parse_args()
  if args.compare:
    compare(args.compare)

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  agent = SlumbotFullRNRAgent(args.run_dir, None, "params", ev, p=0.2, n_buckets=8,
                              free_games=8, known_games=16, iters=500, seed=0, depth=4,
                              call_streets=0, cache_dir=args.cache_dir)
  ref = agent.resolver
  ref_solve = ref.solve
  tables, seen = {}, set()

  def solve(history, board):
    sol = ref_solve(history, board)
    key = (tuple(int(a) for a in history), tuple(int(c) for c in board))
    if key not in seen and len(seen) < args.states:
      seen.add(key)
      time_state(agent, ev, ref, key[0], list(key[1]), args, tables)
    return sol

  ref.solve = solve
  client = LocalSlumbot(seed=args.seed + 1, duplicate=True)
  rng = np.random.default_rng(args.seed)
  t0 = time.time()
  while len(seen) < args.states:
    print(f"hand: {play_hand(client, agent, rng)['action']}", flush=True)
  if args.save:
    np.savez(args.save, **tables)
  print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
  main()
