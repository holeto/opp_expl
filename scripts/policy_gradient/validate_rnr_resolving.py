"""Checks of the UNSAFE per-hand RNR re-solver (``rnr_resolving.py``).

  uv run python scripts/policy_gradient/validate_rnr_resolving.py free
  uv run python scripts/policy_gradient/validate_rnr_resolving.py compare LOG_A LOG_B

``free`` (local, the blueprint as the known model): on a river subgame with
no leaves,

1. the free branch's value under random strategies (our row, the opponent per
   hand, the gate), summed directly over every pair of hands with showdowns
   ranked by ``hand_rank7``, equals the solver's contraction;
2. the restricted game's NashConv falls toward 0 with more iterations.

``compare``: two ``play_slumbot.py`` logs of the same seed and hands must
play identically, decision by decision (probabilities and atoms). Used for
p = 1, which must be base-fix bit for bit: ``--rnr-p 1`` against
``--seed-rule state`` without it.

The exact exploitability of per-hand re-solving is measured in the 10 BB
preflop game by ``scripts/rnr_preflop_rows.py``.
"""

from __future__ import annotations

import argparse
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from oppex.cfr import equity
from oppex.cfr import rnr_row_cfr as R
from oppex.cfr.cards import HAND_CARDS, MASK_NP, N_HANDS
from oppex.cfr.tree import FOLD_T, SHOWDOWN_T
from oppex.envs.hunl_holdem import hand_rank7
from oppex.policy_gradient.blueprint import Blueprint
from oppex.policy_gradient.rnr_resolving import RNRResolver


def _walk(tree, seat, sigma, sigma_o):
  # Our row's reach (n_term,) and the opponent's per hand (n_term, H) at
  # every terminal, walked from the root.
  n_term, H = len(tree.terminals), sigma_o.shape[1]
  ours, theirs = np.zeros(n_term), np.zeros((n_term, H))
  stack = [(tree.root, 1.0, np.ones(H))]
  while stack:
    i, a_r, o_r = stack.pop()
    nd = tree.nodes[i]
    for a, ch in enumerate(nd.child):
      if ch is None:
        continue
      na, no = (a_r * sigma[i, a], o_r) if nd.player == seat else (a_r, o_r * sigma_o[i, :, a])
      if ch[0] == "D":
        stack.append((ch[1], na, no))
      else:
        ours[ch[1]], theirs[ch[1]] = na, no
  return ours, theirs


def check_free(args):
  bp = Blueprint(args.run_dir, None, "params")
  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  r = RNRResolver(bp, ev, p=args.p, seed=0, iters=args.iters)
  # Check, check on every street to the river; the BB acts first there.
  seat, cards, board, history = 1, (12, 25), [0, 13, 26, 40, 51], (1, 1, 1, 1, 1, 1)
  r.new_hand(seat, cards)
  sol = r.solve(history, board, depth=None)
  g, info = r.last_row_game, r.last_info
  tree = g.tree
  assert not tree.leaves, "the river subgame should have no leaves"
  print(f"river subgame: {len(tree.nodes)} nodes, {len(tree.terminals)} terminals; "
        f"rho {info['rho']:.3g}; solve stats: "
        + ", ".join(f"{k} {sol.stats[k]:.3g}" for k in ("row_share", "terminate_frac", "G",
                                                       "G_blueprint_row", "nashconv",
                                                       "t_free_total")))

  # Check 1: random strategies, every pair of hands summed directly.
  rng = np.random.default_rng(0)
  A_n = tree.n_actions
  legal = np.array([nd.legal for nd in tree.nodes])
  sigma = np.where(legal, rng.random((len(tree.nodes), A_n)), 0.0)
  sigma /= sigma.sum(-1, keepdims=True)
  sigma_o = np.where(legal[:, None, :], rng.random((len(tree.nodes), N_HANDS, A_n)), 0.0)
  sigma_o /= sigma_o.sum(-1, keepdims=True)
  gate = rng.random((N_HANDS, 2))
  gate /= gate.sum(-1, keepdims=True)
  ours, theirs = _walk(tree, seat, sigma, sigma_o)
  seven = np.concatenate([HAND_CARDS, np.tile(board, (N_HANDS, 1))], 1)
  rank = np.asarray(jax.vmap(hand_rank7)(jnp.asarray(seven, jnp.int32)), np.int64)
  live = ~np.isin(HAND_CARDS, board).any(1)
  ok = live[:, None] & live[None, :] & (MASK_NP > 0)
  sign = np.where(ok, np.sign(rank[:, None] - rank[None, :]), 0.0)
  W = info["w_fix"].copy()
  W[:, info["h_star"]] += g.rho * ours
  to_us = 1.0 if seat == 0 else -1.0
  total = 0.0
  for z, t in enumerate(tree.terminals):
    pay = (to_us * t.const * ok if t.kind == FOLD_T
           else t.stake * sign if t.kind == SHOWDOWN_T else 0.0 * sign)
    total += float(((W[z] @ pay) * theirs[z] * gate[:, 0]).sum())
  total -= float((gate[:, 1] * g.alt * g.mass).sum())
  st = R._struct(g)
  v, _, _ = R.opp_values(g, st, sigma, np.zeros((0, 4)), sigma_o, np.zeros((0, N_HANDS, 4)))
  got = float((gate[:, 0] * v[tree.root] - gate[:, 1] * g.alt * g.mass).sum())
  err = abs(got - total) / abs(total)
  print(f"  1. free value under random strategies: direct {total:+.6e}, solver {got:+.6e}, "
        f"relative error {err:.1e}")
  assert err < 1e-9

  # Check 2: NashConv of the restricted game against iterations.
  norm = args.p * g.rho * sol.z + (1 - args.p) * float(g.mass.sum())
  out = []
  for it in (30, 100, 300, 1000):
    out.append(R.nashconv(g, R.solve(g, it)) / norm)
  print("  2. restricted NashConv per unit at 30/100/300/1000 iterations: "
        + " / ".join(f"{x:.2e}" for x in out))
  assert out[-1] < out[0] and out[-1] < 1e-2


def compare(args):
  def decisions(path):
    out = []
    for line in open(path):
      rec = json.loads(line)
      steps = rec.get("resolving", {}).get("steps", [])
      out.append([(s["history"], s["atom"], s.get("probs")) for s in steps
                  if s["actor"] == rec.get("seat", s["actor"]) and s.get("probs") is not None]
                 + [("winnings", rec["winnings"], None)])
    return out
  a, b = decisions(args.logs[0]), decisions(args.logs[1])
  n_dec = sum(len(x) - 1 for x in a)
  bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
  print(f"{len(a)} / {len(b)} hands, {n_dec} decisions of ours; hands that differ: {len(bad)}")
  for i, x, y in bad[:3]:
    print(f"  hand {i}: {x[:3]} vs {y[:3]}")
  assert len(a) == len(b) and not bad


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("what", choices=("free", "compare"))
  ap.add_argument("logs", nargs="*")
  ap.add_argument("--run-dir", default="checkpoints/qmmd_hunl_560k")
  ap.add_argument("--p", type=float, default=0.3)
  ap.add_argument("--iters", type=int, default=500)
  args = ap.parse_args()
  {"free": check_free, "compare": compare}[args.what](args)
  print("All checks passed.")


if __name__ == "__main__":
  sys.exit(main())
