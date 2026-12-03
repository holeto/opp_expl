"""Where does the time of the full re-solve's Slumbot (known-branch) rollouts go?

  uv run python scripts/policy_gradient/profile_slumbot_rollouts.py RUN_DIR --seed S \\
      [--games 256] [--chunks 32] [--out PREFIX] [--bench [--repeats 2]]

Plays hands against LocalSlumbot with the cheap full re-solver (8 free / 16
known games) until it has made a preflop and a postflop solve. At the first of
each, the known leaf tables of the same state are built again with ``--games``
games per cell, per ``--chunks`` value (rows per rollout call), five times:
the old loop (``SlumbotRollouts.legacy``: a tracker copy per action, no cache
of Slumbot's answers) and the new one alternately, then the new one under
cProfile. Each run prints its time, games per second, the share of Slumbot's
answers served by the cache, the time inside Slumbot's C library
(``act_batch``) and in the rest of the loop, and how far its table is from the
first old one (it should be 0). cProfile inflates the cost of many small Python
calls, so its split is read against the plain runs. The profiles are written to
``PREFIX_<street>_c<chunk>.pstats``.

``--bench`` measures throughput only: the new loop ``--repeats`` times per
chunk, with neither the old loop nor cProfile, and without the free-branch
rollouts, which ``_leaf_tables`` would otherwise also run (they are timed by
``bench_free_rollouts.py``). The first repeat may read Slumbot's files cold.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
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


class _NoFreeRollouts:
  # Stands in for FreeLeafRollouts in --bench: zero values, no games.
  def values(self, tree, q_rows, our_cards, board, our_seat, seed, t_pairs, **_):
    return np.zeros((len(q_rows), len(t_pairs))), 0.0


def profile_state(agent, ev, ref, history, board, games, chunk, prefix, bench=False,
                  repeats=2) -> None:
  # Builds the known leaf tables of one state with `games` per cell and
  # `chunk` rows per call, under cProfile, and prints the split. With
  # `bench`, only times the new loop `repeats` times.
  rollouts = SlumbotRollouts(agent, agent.model, n_games=games, chunk=chunk, real_chips=True)
  prof = FullRNRResolver(agent, ev, ref.p, model=agent.model, rollouts=rollouts,
                         n_buckets=ref.K, free_games=8, known_games=games, depth=ref.depth,
                         leaf_cache=False, solve_cache=False, cache_dir=None)
  if bench:
    prof.free = _NoFreeRollouts()
  prof.seat, prof.cards, prof.rows, prof._E = ref.seat, ref.cards, dict(ref.rows), ref._E
  tree = build_subgame(prof.rules, replay_betting(prof.rules, history)[-1][0], history,
                       prof.depth)
  E = prof._E_matrix(board)
  bucket = prof._buckets(board, E)
  r_k, _ = prof.model.belief(prof.rules, history, [], board, prof.seat)
  _, r_term_k, _ = subgame_reach(tree, r_k, prof.model, [], board, prof.seat)
  real = prof._real_key(history)

  if not tree.leaves:
    print(f"{history}: no leaves, nothing to profile", flush=True)
    return
  # Compile the rollout functions for this chunk shape outside the timing.
  live = compatible([], board)
  q = live / live.sum()
  rollouts.values_pairs(tree, [(0, q, q)], board, prof.seat, [0], [0])
  street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(board)]
  print(f"\n=== {street} {history}, {len(tree.leaves)} leaves, {games} games per cell, "
        f"chunk {chunk} rows ({chunk * games} games per call)", flush=True)
  # Old and new code (SlumbotRollouts.legacy) alternate, so that neither
  # always finds Slumbot's files cached by the other; the last run is the new
  # code under cProfile. Every run must give the same table.
  pr = cProfile.Profile()
  tables = {}
  runs = (((False, False),) * repeats if bench else
          ((True, False), (False, False), (True, False), (False, False), (False, True)))
  for legacy, profiled in runs:
    rollouts.legacy = legacy
    for k in rollouts.stats:
      rollouts.stats[k] = [] if isinstance(rollouts.stats[k], list) else 0 * rollouts.stats[k]
    t0 = time.time()
    if profiled:
      pr.enable()
    _, known, stats = prof._leaf_tables(tree, board, bucket, r_term_k, real)
    if profiled:
      pr.disable()
    wall = time.time() - t0
    st = rollouts.stats
    tk = stats["t_known_leaves"]
    name = "old" if legacy else "new"
    gap = ""
    known = np.asarray(known)
    if "old" in tables:
      diff = np.abs(known - tables["old"])
      gap = (f"; vs the first old table: largest difference {diff.max():.2e}, "
             f"{(diff > 0).mean():.2%} of cells differ")
    tables.setdefault(name, known)
    print(f"{name}{' (cProfile)' if profiled else ''}: known rollouts {tk:.1f} s, wall {wall:.1f} s; "
          f"{st['games']} games = {st['games'] / tk:,.0f} games/s; Slumbot actions "
          f"{st['slumbot_actions']} ({st['slumbot_actions'] / max(st['games'], 1):.2f} per game), "
          f"{st['slumbot_cached']} from the cache ({st['slumbot_cached'] / max(st['slumbot_actions'], 1):.0%}); "
          f"inside act_batch {st['seconds_slumbot']:.1f} s = {st['seconds_slumbot'] / tk:.0%}; "
          f"rest of the loop {st['seconds_total'] - st['seconds_slumbot']:.1f} s{gap}", flush=True)
  if bench:
    return
  path = f"{prefix}_{street}_c{chunk}.pstats"
  pr.dump_stats(path)
  for key in ("tottime", "cumulative"):
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats(key).print_stats(25)
    print(f"--- top 25 by {key}\n" + buf.getvalue().split("\n", 6)[-1], flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--seed", type=int, default=2000)
  ap.add_argument("--games", type=int, default=256)
  ap.add_argument("--chunks", type=int, nargs="+", default=[32])
  ap.add_argument("--max-hands", type=int, default=8)
  ap.add_argument("--cache-dir", help="the cheap agent's preflop solve cache")
  ap.add_argument("--out", default="profile_slumbot", help="prefix of the .pstats files")
  ap.add_argument("--bench", action="store_true",
                  help="throughput only: the new loop, no old loop, cProfile or free rollouts")
  ap.add_argument("--repeats", type=int, default=2, help="with --bench: timed runs per chunk")
  args = ap.parse_args()

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  agent = SlumbotFullRNRAgent(args.run_dir, None, "params", ev, p=0.2, n_buckets=8,
                              free_games=8, known_games=16, iters=500, seed=0, depth=4,
                              call_streets=0, cache_dir=args.cache_dir)
  ref = agent.resolver
  done = set()
  ref_solve = ref.solve

  # Profile at the first preflop and the first postflop solve the agent makes.
  def solve(history, board):
    sol = ref_solve(history, board)
    kind = "preflop" if not board else "postflop"
    if kind not in done:
      done.add(kind)
      h, b = tuple(int(a) for a in history), [int(c) for c in board]
      for chunk in args.chunks:
        profile_state(agent, ev, ref, h, b, args.games, chunk, args.out, args.bench,
                      args.repeats)
    return sol

  ref.solve = solve
  client = LocalSlumbot(seed=args.seed + 1, duplicate=True)
  rng = np.random.default_rng(args.seed)
  for h in range(args.max_hands):
    hand = play_hand(client, agent, rng)
    print(f"hand {h}: {hand['action']}", flush=True)
    if len(done) == 2:
      break
  os.sys.stdout.flush()


if __name__ == "__main__":
  main()
