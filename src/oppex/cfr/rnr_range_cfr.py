"""Full-range RNR re-solving of a poker public subgame (the safe, joint re-solve).

Unlike ``rnr_row_cfr`` (one hand of ours, UNSAFE), every hand of ours is
solved jointly, as in ``oppex.cfr.general.rnr``, but on the level-batched
poker traversal of ``solver._traverse``, so it scales to HUNL subgames.

The objective is the RNR gadget of ``notes/rnr_resolve_derivation.md``
(variant B): ``p · (value against the known model) + (1 − p) · (Resolve gadget
against a free opponent)``. Each iteration runs two traversals with the same
strategy of ours:

* **known:** the opponent plays the fixed model ``sigma_k`` from its root
  reach ``r_k`` (its belief: model reach times compatibility), and leaves pay
  our continuations against the model (``known_leaves``, one model column);
* **free:** the opponent plays its own regret-matched strategy from the gate's
  FOLLOW probability, and leaves pay continuation pairs (``free_leaves``).

Our regrets take ``p`` times the known cfvs plus ``1 − p`` times the free ones;
the opponent's and the gate's come from the free traversal only. The gate
offers each opponent hand TERMINATE for ``alt(h) · (MASK @ r_ours)(h)``, its
per-unit alternative value times our root mass against it. With
``alt = -inf`` a hand cannot terminate, which at the root of the game is the
full-game RNR. Our root reach ``r_ours`` is the parent's range. Updates are
simultaneous DCFR through ``solver._accumulate``; ``alternating=True`` updates
one player at a time, as the Leduc experiments do.

The tree is padded and passed in as arrays (``padded.py``), and all iterations
run in one compiled loop, so a solve compiles only when its padded sizes are
new. ``opponent_values`` computes the CBVs on the same arrays.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .cards import MASK
from .leaves import BucketedValues, leaf_action_cfv
from .padded import (HUNL_SIZES, PaddedTree, our_values, pad_tree, padded_sizes, reaches,
                     terminal_values, values_up)
from .solver import (DCFR, Discount, _accumulate, _accumulate_average, _normalise,
                     regret_matching_plus)


class RangeTables(NamedTuple):
  regret: jax.Array        # (N, H, A), both players' rows, padded level-major order
  ssum: jax.Array
  leaf_regret: jax.Array   # (2, n_leaves, H, T), us first
  leaf_ssum: jax.Array
  gate_regret: jax.Array   # (H, 2): FOLLOW, TERMINATE
  gate_ssum: jax.Array
  # The free opponent's current leaf mixtures summed with the averaging
  # weights alone, without its own reach (``tau_cf``): its continuation where
  # its reach-weighted average is stale (notes/subgame_cfv_options.md).
  leaf_cf_sum: jax.Array   # (n_leaves, H, T)


class RangeGame(NamedTuple):
  """Everything a full-range RNR re-solve needs besides the tree and our seat."""

  p: jax.Array             # () weight of the known model
  ev: jax.Array            # (H, H) showdown matrix of the subgame's board, mask-folded
  r_ours: jax.Array        # (H,) our root reach (the parent's range)
  sigma_k: jax.Array       # (n_nodes, H, A) the model at the opponent's nodes
  r_k: jax.Array           # (H,) the model's root reach (belief)
  alt: jax.Array           # (H,) the opponent's per-unit alternative values
  free_leaves: object      # (n_leaves, T, T, ·) values, chips to seat 0
  known_leaves: object     # (n_leaves, T, 1, ·) if we are seat 0, (n_leaves, 1, T, ·) if seat 1
  mask: jax.Array = MASK   # (H, H) card removal


class RangeSolution(NamedTuple):
  sigma: np.ndarray        # (n_nodes, H, A) average strategy of both players
  tau: np.ndarray          # (2, n_leaves, H, T) average continuation strategies
  gate: np.ndarray         # (H, 2) the opponent's average gate
  tau_cf: np.ndarray       # (n_leaves, H, T) the free opponent's iteration-only average


# ── The compiled solve ───────────────────────────────────────────────────────


def _mix(sigma, lo, hi, ch):
  # A player's value at its own nodes: its strategy over the children.
  return (ch * jnp.swapaxes(sigma[lo:hi], 1, 2)).sum(1)


def _legal(tree: PaddedTree, game: RangeGame, n_t):
  # Legal masks of the leaf rows (2 · leaves, T) and of the gate (H, 2).
  L, T = game.free_leaves.shape[0], game.free_leaves.shape[1]
  leaf = jnp.broadcast_to((jnp.arange(T) < n_t[:, None])[:, None], (2, L, T))
  on = jnp.isfinite(game.alt)
  return leaf.reshape(2 * L, T), jnp.stack([jnp.ones_like(on), on], -1)


def _rows(fn, x, legal):
  # fn on leaf tables (2, L, H, T), or gate tables (H, 2), with a mask per row.
  if x.ndim == 2:
    return fn(x[:, None], legal)[:, 0]
  return fn(x.reshape((-1,) + x.shape[2:]), legal).reshape(x.shape)


def _iteration(tree, game, n_t, t: RangeTables, it, turn, discount) -> RangeTables:
  # One traversal. Writes back player ``turn``'s rows, or everyone's if None.
  leaf_legal, gate_legal = _legal(tree, game, n_t)
  sigma = regret_matching_plus(t.regret, tree.legal)
  tau = _rows(regret_matching_plus, t.leaf_regret, leaf_legal)
  gate = _rows(regret_matching_plus, t.gate_regret, gate_legal)
  mask, ev, p = game.mask, game.ev, game.p

  # Down: our reach is the same in both branches, the opponent's is not.
  n0, *r0 = reaches(tree, sigma, game.r_ours, 0)
  n1, *r1 = reaches(tree, sigma, gate[:, 0], 1)
  _, *rk = reaches(tree, game.sigma_k, game.r_k, 1)

  # Up: both players' values in the free branch, only ours in the known one.
  q0 = leaf_action_cfv(game.free_leaves, r1[2], tau[1], 0)
  q1 = leaf_action_cfv(game.free_leaves, r0[2], tau[0], 1)
  qk = leaf_action_cfv(game.known_leaves, rk[2], jnp.ones(rk[2].shape + (1,), ev.dtype), 0)
  term = lambda r, q, i: jnp.concatenate([terminal_values(tree, mask, ev, *r[:2], i),
                                          (q * tau[i]).sum(-1)])
  mine = lambda ch, lo, hi: _mix(sigma, lo, hi, ch)
  v0, ch0 = values_up(tree, term(r1, q0, 0), 0, mine)
  v1, ch1 = values_up(tree, term(r0, q1, 1), 1, mine)
  vk, chk = values_up(tree, term(rk, qk, 0), 0, mine)

  # Our regrets mix the branches, the opponent's are free only.
  us = (tree.player == 0)[:, None, None]
  delta = jnp.where(us, p * (chk - vk[..., None]) + (1.0 - p) * (ch0 - v0[..., None]),
                    ch1 - v1[..., None])
  delta = jnp.where(tree.legal[:, None], delta, 0.0)
  reach = jnp.where(us, n0[..., None], n1[..., None])
  q = jnp.stack([p * qk + (1.0 - p) * q0, q1])
  leaf_delta = jnp.where(leaf_legal.reshape(2, -1, 1, q.shape[-1]),
                         q - (q * tau).sum(-1, keepdims=True), 0.0)
  # The gate: FOLLOW is worth the opponent's root cfv, TERMINATE alt · mass.
  stop = jnp.where(gate_legal[:, 1], game.alt, 0.0) * (game.r_ours @ mask.T)
  vals = jnp.stack([v1[0], stop], -1)
  gate_delta = jnp.where(gate_legal, vals - (gate * vals).sum(-1, keepdims=True), 0.0)

  x = it.astype(ev.dtype)
  xa, xb = x ** discount.alpha, x ** discount.beta
  coef = (xa / (xa + 1.0), xb / (xb + 1.0), (x / (x + 1.0)) ** discount.gamma)
  add = lambda r, d, s, c: _accumulate(r, d, s, c, 1.0, False, discount, coef)
  new = RangeTables(
    *add(t.regret, delta, t.ssum, reach * sigma),
    *add(t.leaf_regret, leaf_delta, t.leaf_ssum, jnp.stack([r0[2], r1[2]])[..., None] * tau),
    *add(t.gate_regret, gate_delta, t.gate_ssum, gate),
    _accumulate_average(t.leaf_cf_sum, tau[1], 1.0, discount, coef))
  if turn is None:
    return new
  node = (tree.player == turn)[:, None, None]
  leaf = (jnp.arange(2) == turn)[:, None, None, None]
  return RangeTables(*(jnp.where(w, a, b) for w, a, b in zip(
    (node, node, leaf, leaf, turn == 1, turn == 1, turn == 1), new, t)))


@partial(jax.jit, static_argnames=("alternating", "discount"))
def _solve(tree: PaddedTree, game: RangeGame, n_t, iters, first, alternating, discount):
  # The averages after ``iters`` iterations from zero tables. ``first`` is the
  # player who updates first when alternating.
  H, T, L = game.r_ours.shape[0], game.free_leaves.shape[1], game.free_leaves.shape[0]
  N, A = tree.legal.shape
  z = lambda *s: jnp.zeros(s, game.ev.dtype)
  t = RangeTables(z(N, H, A), z(N, H, A), z(2, L, H, T), z(2, L, H, T), z(H, 2), z(H, 2),
                  z(L, H, T))

  def body(k, t):
    if not alternating:
      return _iteration(tree, game, n_t, t, k + 1, None, discount)
    t = _iteration(tree, game, n_t, t, k + 1, first, discount)
    return _iteration(tree, game, n_t, t, k + 1, 1 - first, discount)

  t = jax.lax.fori_loop(0, iters, body, t)
  leaf_legal, gate_legal = _legal(tree, game, n_t)
  return (_normalise(t.ssum, tree.legal), _rows(_normalise, t.leaf_ssum, leaf_legal),
          _rows(_normalise, t.gate_ssum, gate_legal),
          _normalise(t.leaf_cf_sum, leaf_legal[L:]))


# ── Entry points ─────────────────────────────────────────────────────────────


def _sizes(tree, leaves):
  # Dense leaf values hold a hand-pair matrix per leaf, too large to pad by much.
  return padded_sizes(tree, HUNL_SIZES if isinstance(leaves, BucketedValues) else ())


def solve(tree, seat: int, game: RangeGame, iters: int, n_t, *, alternating=False,
          discount: Discount = DCFR) -> RangeSolution:
  """``iters`` DCFR iterations from zero tables; the averages, in ``tree``'s order.

  ``n_t`` is the number of continuations at the leaves, or one per seat.
  """
  dtype = np.dtype(game.ev.dtype)
  size = _sizes(tree, game.free_leaves)
  pt, slots = pad_tree(tree, seat, size, dtype)
  sigma_k = np.zeros((pt.legal.shape[0],) + game.sigma_k.shape[1:], dtype)
  sigma_k[slots] = np.asarray(game.sigma_k)
  game = game._replace(sigma_k=sigma_k,
                       free_leaves=our_values(game.free_leaves, seat, size.leaves),
                       known_leaves=our_values(game.known_leaves, seat, size.leaves))
  n_t = np.broadcast_to(np.asarray(n_t, np.int32), (2,))
  order = [seat, 1 - seat]
  sigma, tau, gate, tau_cf = (np.asarray(x) for x in _solve(
    pt, game, n_t[order], np.int32(iters), np.int32(seat), alternating, discount))
  n = len(tree.leaves)
  return RangeSolution(sigma[slots], tau[order][:, :n], gate, tau_cf[:n])


@jax.jit
def _opponent_values(tree: PaddedTree, sigma, tau, r_ours, ev, leaves, mask):
  _, *r0 = reaches(tree, sigma, r_ours, 0)
  q = leaf_action_cfv(leaves, r0[2], tau, 1).max(-1)
  terminals = jnp.concatenate([terminal_values(tree, mask, ev, *r0[:2], 1), q])
  best = lambda ch, lo, hi: jnp.where(tree.legal[lo:hi, :, None], ch, -jnp.inf).max(1)
  return values_up(tree, terminals, 1, best)[0][0]


def opponent_values(tree, seat: int, sigma, tau, r_ours, ev, leaves, mask=MASK) -> np.ndarray:
  """The opponent's best-response cfv per hand at the root, against our strategy.

  ``sigma`` ``(n_nodes, H, A)`` is ours at our nodes, ``tau`` ``(n_leaves, H, T)``
  our continuations, ``r_ours`` our root range and ``leaves`` the free leaf
  values. Equals ``exploit.best_response(per_hand=True)`` from the same ranges.
  """
  dtype = np.dtype(ev.dtype)
  size = _sizes(tree, leaves)
  pt, slots = pad_tree(tree, seat, size, dtype)
  s = np.zeros((pt.legal.shape[0],) + sigma.shape[1:], dtype)
  s[slots] = np.asarray(sigma)
  c = np.zeros((size.leaves,) + tau.shape[1:], dtype)
  c[: tau.shape[0]] = np.asarray(tau)
  return np.asarray(_opponent_values(pt, s, c, np.asarray(r_ours, dtype), ev,
                                     our_values(leaves, seat, size.leaves), mask))
