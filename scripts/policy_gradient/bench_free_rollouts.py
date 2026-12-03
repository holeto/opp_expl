"""Throughput of the full re-solve's free-branch leaf rollouts against batch size.

  uv run python scripts/policy_gradient/bench_free_rollouts.py RUN_DIR [--calls 4096 32768 ...]

Rolls out the preflop root subgame's leaves (439 leaves × 64 bucket pairs × 16
continuation pairs × ``--games`` games, ``rnr_full.FullRNRResolver``'s rows) once
per batch size and prints games per second, on whatever device JAX uses.
"""

from __future__ import annotations

import argparse
import time

import jax
import numpy as np

from oppex.cfr import equity
from oppex.cfr.subgame import build_subgame, replay_betting
from oppex.policy_gradient.blueprint import Blueprint
from oppex.policy_gradient.leaf_values import bucket_hands
from oppex.policy_gradient.resolving import FreeLeafRollouts


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--calls", type=int, nargs="+", default=[4096, 16384, 65536])
  ap.add_argument("--games", type=int, default=8)
  ap.add_argument("--leaves", type=int, default=439, help="how many of the root's leaves")
  args = ap.parse_args()
  print(f"device: {jax.devices()[0]}", flush=True)
  bp = Blueprint(args.run_dir, None, "params")
  ev = np.asarray(equity.preflop_ev_matrix(n_boards=200_000, progress=False))
  b, K = bucket_hands(ev, 8), 8
  inb = np.stack([(b == k) * 1.0 for k in range(K)])
  tree = build_subgame(bp.env.rules, replay_betting(bp.env.rules, ())[-1][0], (), 4)
  L = min(args.leaves, len(tree.leaves))
  rows = [(i, inb[b1] / inb[b1].sum()) for i in range(L) for b0 in range(K) for b1 in range(K)]
  w = [inb[b0] / inb[b0].sum() for i in range(L) for b0 in range(K) for b1 in range(K)]
  seeds = list(range(len(rows)))
  pairs = [(a, c) for a in range(4) for c in range(4)]
  for gpc in args.calls:
    f = FreeLeafRollouts(bp, args.games, chunk=max(32, gpc // args.games))
    # Compile on a small slice first.
    f.values(tree, rows[: f.chunk], [], [], 0, 0, pairs[:1], w_rows=w[: f.chunk],
             row_seeds=seeds[: f.chunk])
    t0 = time.time()
    f.values(tree, rows, [], [], 0, 0, pairs, w_rows=w, row_seeds=seeds)
    dt = time.time() - t0
    n = len(rows) * len(pairs) * args.games
    print(f"games per call {gpc:7d}: {n} games in {dt:6.1f} s = {n / dt:9.0f} games/s", flush=True)


if __name__ == "__main__":
  main()
