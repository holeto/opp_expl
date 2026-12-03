"""Betting trees as padded arrays, so that one compiled solver serves many trees.

``solver._traverse`` bakes the tree into the compiled function: every new tree,
even one that differs only in its pot size, compiles again. Re-solving builds a
new subgame at almost every decision, so there compilation dominated the solve.
Here the tree is an *input*. Its gathers and payoffs are arrays, padded to one of
a few ``Sizes``, and only a new size compiles.

Two conventions keep the input small:

* **We are player 0.** ``pad_tree`` relabels the players and ``our_values`` the
  leaf payoffs, so both seats share one compiled function. This needs a
  symmetric card-removal matrix and an antisymmetric showdown matrix, which
  every poker game has.
* **Player 2 is nobody.** Padding nodes and chance nodes belong to it: no reach
  changes there and values just sum. Chance probabilities are folded into the
  payoffs, as everywhere in public-state CFR.

Padding reads and writes a zero row, so it changes no value.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .leaves import BucketedValues
from .tree import FOLD_T, MATRIX_T, build_layout

NOBODY = 2


class Sizes(NamedTuple):
  """Capacities of a padded tree."""

  levels: tuple[int, ...]   # decision nodes per depth
  folds: int
  shows: int
  leaves: int


# The depth-4 subgames of HUNL re-solving with four bet bins, smallest first: small
# trees, and the largest possible one. A node has at most one fold and one
# showdown, so their capacities are the node counts (notes/tree_padding.md).
HUNL_SIZES = (Sizes((1, 6, 25, 53), 85, 85, 128),
              Sizes((1, 6, 25, 100), 132, 132, 440))


class PaddedTree(NamedTuple):
  """A tree in level-major order; every field is an array, so nothing is static.

  An *edge* of a level is ``position * n_actions + atom``. ``down[d]`` gathers
  level ``d + 1`` from level ``d``'s edges and ``up[d]`` the edges' values from
  ``[level d + 1; folds; showdowns; leaves; zero row]``. The terminals gather
  their reach from the edges of all levels in a row. The index one past the
  last edge is a zero row.
  """

  player: jax.Array      # (N,) 0 = us, 1 = the opponent, 2 = nobody
  legal: jax.Array       # (N, A)
  down: tuple[jax.Array, ...]
  up: tuple[jax.Array, ...]
  fold_edge: jax.Array   # (F,)
  show_edge: jax.Array   # (S,)
  leaf_edge: jax.Array   # (L,)
  const: jax.Array       # (F,) chips to us
  stake: jax.Array       # (S,)


def tree_sizes(tree) -> Sizes:
  """The exact sizes of ``tree``."""
  L = build_layout(tree)
  fold, leaf = int((L.kind == FOLD_T).sum()), int((L.kind == MATRIX_T).sum())
  return Sizes(tuple(b - a for a, b in L.level), fold, L.n_terminals - fold - leaf, leaf)


def padded_sizes(tree, choices: tuple[Sizes, ...] = HUNL_SIZES) -> Sizes:
  """The first of ``choices`` that holds ``tree``, else its sizes rounded up."""
  s = tree_sizes(tree)
  for c in choices:
    if (len(s.levels) <= len(c.levels) and all(a <= b for a, b in zip(s.levels, c.levels))
        and all(a <= b for a, b in zip(s[1:], c[1:]))):
      return c
  up = lambda n: 0 if n == 0 else 1 << (n - 1).bit_length()
  return Sizes(tuple(up(n) for n in s.levels), *(up(n) for n in s[1:]))


def pad_tree(tree, seat: int, sizes: Sizes, dtype=np.float32):
  """``tree`` padded to ``sizes`` for a player in ``seat``.

  Returns ``(PaddedTree, slots)``; ``slots[i]`` is the padded row of the tree's
  node ``i``.
  """
  L, A, caps = build_layout(tree), tree.n_actions, sizes.levels
  start = np.concatenate([[0], np.cumsum(caps)]).astype(int)
  N, n_edges = int(start[-1]), int(start[-1]) * A
  slots = np.empty(L.n_nodes, np.int32)
  # Nobody's rows stay all legal, which keeps regret matching there finite.
  player, legal = np.full(N, NOBODY, np.int32), np.ones((N, A), bool)
  for d, (lo, hi) in enumerate(L.level):
    slots[L.order[lo:hi]] = start[d] + np.arange(hi - lo)
  for i, nd in enumerate(tree.nodes):
    if nd.player != NOBODY:
      player[slots[i]] = nd.player ^ seat
      legal[slots[i]] = nd.legal

  # Each terminal's row in [folds; showdowns; leaves]. Leaves keep the tree's
  # leaf order, which the leaf values are in.
  row = np.empty(L.n_terminals, np.int32)
  fold = np.flatnonzero(L.kind == FOLD_T)
  leaf = np.flatnonzero(L.kind == MATRIX_T)
  show = np.flatnonzero((L.kind != FOLD_T) & (L.kind != MATRIX_T))
  row[fold] = np.arange(fold.size)
  row[show] = sizes.folds + np.arange(show.size)
  row[leaf] = sizes.folds + sizes.shows + L.leaf_of[leaf]
  n_rows = sizes.folds + sizes.shows + sizes.leaves
  edge = np.full(n_rows, n_edges, np.int32)

  down, up, seen = [], [], 0
  for d, cap in enumerate(caps):
    nxt = caps[d + 1] if d + 1 < len(caps) else 0
    dn, src = np.full(nxt, cap * A, np.int32), np.full(cap * A, nxt + n_rows, np.int32)
    if d < len(L.level):
      nodes, terms = L.down_node[d], L.down_term[d]
      dn[: nodes.size] = nodes
      src[nodes] = np.arange(nodes.size)
      rows = row[seen: seen + terms.size]
      src[terms] = nxt + rows
      edge[rows] = start[d] * A + terms
      seen += terms.size
    down.append(dn)
    up.append(src)

  const, stake = np.zeros(sizes.folds, dtype), np.zeros(sizes.shows, dtype)
  const[: fold.size] = L.const[fold] * (1 if seat == 0 else -1)
  stake[: show.size] = L.stake[show]
  f, s = sizes.folds, sizes.folds + sizes.shows
  return PaddedTree(player, legal, tuple(down[:-1]), tuple(up), edge[:f], edge[f:s], edge[s:],
                    const, stake), slots


def our_values(values, seat: int, n_leaves: int):
  """Leaf values (chips to seat 0) as chips to us, us first, padded to ``n_leaves``."""
  v = np.asarray(values.vb if isinstance(values, BucketedValues) else values)
  if seat == 1:
    v = -v.transpose(0, 2, 1, 4, 3)
  out = np.zeros((n_leaves,) + v.shape[1:], v.dtype)
  out[: v.shape[0]] = v
  return BucketedValues(out, values.bucket) if isinstance(values, BucketedValues) else out


# ── Traversal ────────────────────────────────────────────────────────────────


def _levels(tree: PaddedTree):
  # (first row, end) of every level.
  A, lo, out = tree.legal.shape[1], 0, []
  for u in tree.up:
    out.append((lo, lo + u.shape[0] // A))
    lo = out[-1][1]
  return out


def _owned(tree: PaddedTree, lo: int, hi: int, i: int):
  return (tree.player[lo:hi] == i)[:, None, None]


def reaches(tree: PaddedTree, sigma, root, i: int):
  """Player ``i``'s own reach: ``(nodes, folds, showdowns, leaves)``, each ``(·, H)``."""
  zero = jnp.zeros((1, root.shape[0]), root.dtype)
  r, nodes, edges = root[None], [], []
  for d, (lo, hi) in enumerate(_levels(tree)):
    nodes.append(r)
    w = jnp.swapaxes(sigma[lo:hi], 1, 2)
    e = jnp.where(_owned(tree, lo, hi, i), r[:, None] * w, r[:, None])
    edges.append(e.reshape(-1, root.shape[0]))
    if d < len(tree.down):
      r = jnp.concatenate([edges[-1], zero])[tree.down[d]]
  e = jnp.concatenate(edges + [zero])
  return jnp.concatenate(nodes), e[tree.fold_edge], e[tree.show_edge], e[tree.leaf_edge]


def terminal_values(tree: PaddedTree, mask, ev, folds, shows, i: int):
  """Counterfactual values of player ``i`` at the folds and showdowns.

  ``folds`` and ``shows`` are the opponent's reaches there. As in
  ``solver.terminal_cfv``, card removal enters here and nowhere else.
  """
  sign = 1.0 if i == 0 else -1.0
  return jnp.concatenate([sign * tree.const[:, None] * (folds @ mask.T),
                          tree.stake[:, None] * (shows @ ev.T)])


def values_up(tree: PaddedTree, terminals, i: int, choose):
  """Player ``i``'s cfvs up the tree from ``[folds; showdowns; leaves]``.

  ``choose(children, lo, hi)`` values player ``i``'s own nodes from their
  ``(nodes, A, H)`` children; elsewhere the children just sum. Returns the node
  values ``(N, H)`` and the children ``(N, H, A)``.
  """
  H, A = terminals.shape[1], tree.legal.shape[1]
  below = jnp.concatenate([terminals, jnp.zeros((1, H), terminals.dtype)])
  v, values, children = jnp.zeros((0, H), terminals.dtype), [], []
  for (lo, hi), src in zip(reversed(_levels(tree)), reversed(tree.up)):
    ch = jnp.concatenate([v, below])[src].reshape(hi - lo, A, H)
    v = jnp.where(_owned(tree, lo, hi, i)[:, 0], choose(ch, lo, hi), ch.sum(1))
    values.append(v)
    children.append(jnp.swapaxes(ch, 1, 2))
  return jnp.concatenate(values[::-1]), jnp.concatenate(children[::-1])
