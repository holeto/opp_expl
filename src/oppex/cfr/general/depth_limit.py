"""Depth-limited games and subgames of a ``PublicGame``, with exact leaves.

The history-game tools (``oppex.tree.subgame``) enumerate every deal, which
poker's 1326 hands per player make impractical. These work on the public tree
directly, for cuts below which **nobody receives private information**: each
infoset under a cut is then fixed by its player's infoset at the cut and the
public state, so a reduced pure strategy below the cut is one action per own
public state, the same for every infoset. Preflop poker after the deal and
Leduc's second round are such cuts.

The normal-form leaf offers both players every such pure strategy, which makes
the depth-limited game equivalent to the full one. Its value for a pure pair
is the sum of the terminal matrices the pair reaches, each restricted to the
histories consistent with the pair's actions and gathered back onto the
infosets at the cut. Its ``W`` is the cut state's incidence ``C``.

Every derived game's states keep the ``ref`` of the state they were copied
from, which must be unique (``from_poker`` and ``to_public_game`` make them
so). Strategies are dicts ``{ref: (n_i, A)}`` per player, so they move between
the full game, its depth-limited root and its subgames.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from .pscfr import layout
from .public_game import DECISION, LEAF, TERMINAL, PublicGame, PublicState


# ── Pure strategies below a cut ──────────────────────────────────────────────


def _kept(st: PublicState, maps, actions, A: int):
  # Per player, (mask of the child's infosets consistent with the acting
  # player's action, their parent infosets).
  out = []
  for i, m in enumerate(maps):
    if st.acting[i]:
      out.append(((m % A) == actions[i], m // A))
    else:
      out.append((np.ones(m.size, bool), m))
  return out


def _check_state(game: PublicGame, s: int) -> None:
  # Asserts that no private information arrives at s's children: one pure
  # strategy per action needs the same legal set for every infoset, and a
  # parent (infoset, action) may lead to at most one infoset of a child.
  st, A = game.states[s], game.n_actions
  for i in (0, 1):
    if st.acting[i]:
      assert (st.legal[i] == st.legal[i][0]).all(), f"legality differs by infoset at {s}"
  for c, m0, m1 in st.children:
    for i, m in enumerate((m0, m1)):
      if st.acting[i] or game.states[c].kind == DECISION:
        assert np.unique(m).size == m.size, f"private information below {s}"


def _pure(game: PublicGame, s: int, i: int) -> list[dict]:
  # Reduced pure strategies of player i below s, as {state: action}; a
  # state is in the dict only if i's own earlier actions lead to it.
  st, A = game.states[s], game.n_actions
  if st.kind == TERMINAL:
    return [{}]
  assert st.kind == DECISION, "no leaves below a cut"
  _check_state(game, s)
  if st.acting[i]:
    out = []
    for a in np.flatnonzero(st.legal[i][0]):
      kids = [c for c, *m in st.children if ((m[i] % A) == a).any()]
      for combo in itertools.product(*(_pure(game, c, i) for c in kids)):
        out.append(_merge({s: int(a)}, combo))
    return out
  # Another player's (or chance's) move: i plans for every child at once.
  return [_merge({}, combo)
          for combo in itertools.product(*(_pure(game, c, i) for c, _, _ in st.children))]


def _merge(base: dict, parts) -> dict:
  out = dict(base)
  for t in parts:
    out.update(t)
  return out


def _pure_value(game: PublicGame, s: int, t0: dict, t1: dict) -> np.ndarray:
  # (n0, n1) chips to player 0 below s when the pure pair (t0, t1) is played.
  st = game.states[s]
  if st.kind == TERMINAL:
    return st.U
  out = None
  acts = (t0.get(s), t1.get(s))
  for c, m0, m1 in st.children:
    (k0, p0), (k1, p1) = _kept(st, (m0, m1), acts, game.n_actions)
    if not (k0.any() and k1.any()):
      continue
    v = _pure_value(game, c, t0, t1)
    out = np.zeros(st.n_inf, v.dtype) if out is None else out
    np.add.at(out, (p0[k0][:, None], p1[k1][None, :]), v[np.ix_(k0, k1)])
  return out


def _below(game: PublicGame, s: int) -> list[int]:
  # s and every state under it, in game order.
  out, stack = [], [s]
  while stack:
    x = stack.pop()
    out.append(x)
    stack.extend(c for c, _, _ in game.states[x].children)
  return sorted(out)


# ── Cuts and subgames ────────────────────────────────────────────────────────


def cut(game: PublicGame, cuts) -> tuple[PublicGame, dict]:
  """``game`` with each state ref in ``cuts`` replaced by a normal-form leaf.

  Returns the depth-limited game and ``{ref of cut: (pure strategies of
  player 0, of player 1)}``, each pure strategy a dict ``{ref: action}``.
  """
  at = {st.ref: s for s, st in enumerate(game.states)}
  cut_ids = {at[r] for r in cuts}
  drop = {x for s in cut_ids for x in _below(game, s) if x != s}
  keep = [s for s in range(len(game.states)) if s not in drop]
  new = {s: k for k, s in enumerate(keep)}
  states, conts = [], {}
  for s in keep:
    st = game.states[s]
    if s in cut_ids:
      assert st.C is not None, f"state {st.ref} has no incidence C"
      pure = [_pure(game, s, i) for i in (0, 1)]
      V = np.stack([np.stack([_pure_value(game, s, a, b) for b in pure[1]])
                    for a in pure[0]])
      tl = tuple(np.ones((st.n_inf[i], len(pure[i])), bool) for i in (0, 1))
      states.append(PublicState(LEAF, st.n_inf, V=V, W=np.asarray(st.C, V.dtype),
                                t_legal=tl, keys=st.keys, ref=st.ref))
      by_ref = lambda t: {game.states[x].ref: a for x, a in t.items()}
      conts[st.ref] = tuple([by_ref(t) for t in pure[i]] for i in (0, 1))
    else:
      states.append(dataclasses.replace(
        st, children=[(new[c], m0, m1) for c, m0, m1 in st.children]))
  out = PublicGame(states, game.n_actions, game.root_reach)
  out.check()
  return out, conts


def subgame(game: PublicGame, ref, root_reach) -> PublicGame:
  """The states below state ``ref`` (inclusive) as a game started from ``root_reach``."""
  s = next(k for k, st in enumerate(game.states) if st.ref == ref)
  keep = _below(game, s)
  new = {x: k for k, x in enumerate(keep)}
  states = [dataclasses.replace(game.states[x], children=[
    (new[c], m0, m1) for c, m0, m1 in game.states[x].children]) for x in keep]
  out = PublicGame(states, game.n_actions, tuple(np.asarray(r) for r in root_reach))
  out.check()
  return out


# ── Strategies ───────────────────────────────────────────────────────────────


def kuhn_tau(pure: list[dict], strategy: dict, n: int) -> np.ndarray:
  """The mixture over ``pure`` realisation-equivalent to ``strategy``, ``(n, T)``.

  ``τ(t | j) = Π_{s in t} σ(s)[j, t(s)]`` (Kuhn's theorem for reduced pure
  strategies). ``strategy`` is ``{ref: (n, A)}`` and ``n`` the player's
  infoset count at the cut, given because a player who never acts below the
  cut has one empty pure strategy and nothing to read it from.
  """
  tau = np.ones((n, len(pure)))
  for k, t in enumerate(pure):
    for s, a in t.items():
      tau[:, k] *= strategy[s][:, a]
  return tau


def behaviour_from_tau(pure: list[dict], tau: np.ndarray, A: int) -> dict:
  """The behaviour strategy ``{ref: (n, A)}`` that a mixture ``tau`` over ``pure`` plays.

  At each state, the action frequencies of the pure strategies that reach it,
  weighted by ``tau``; uniform over all actions where none has weight, as in
  ``oppex.tree.subgame.behaviour_from_tau``.
  """
  out = {}
  for s in {x for t in pure for x in t}:
    num = np.zeros((tau.shape[0], A))
    for k, t in enumerate(pure):
      if s in t:
        num[:, t[s]] += tau[:, k]
    tot = num.sum(-1, keepdims=True)
    out[s] = np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), 1.0 / A)
  return out


def to_rows(game: PublicGame, prof) -> np.ndarray:
  """``sigma`` in the table rows of ``game`` from ``(dict0, dict1)`` keyed by ref.

  Rows a dict does not cover play uniformly over their legal actions.
  """
  lay = layout(game)
  sigma = lay.legal / np.maximum(lay.legal.sum(-1, keepdims=True), 1)
  for (s, i), lo in lay.rows.items():
    st = game.states[s]
    if st.ref in prof[i]:
      sigma[lo: lo + st.n_inf[i]] = prof[i][st.ref]
  return sigma


def leaf_rows(game: PublicGame, taus) -> np.ndarray:
  """Leaf continuation rows from ``(dict0, dict1)`` keyed by the leaf's ref."""
  lay = layout(game)
  tau = np.zeros(lay.t_legal.shape)
  for (s, i), lo in lay.leaf_rows.items():
    t = taus[i][game.states[s].ref]
    tau[lo: lo + t.shape[0], : t.shape[1]] = t
  return tau


def read_rows(game: PublicGame, arr: np.ndarray, i: int, leaves=False) -> dict:
  """Player ``i``'s rows of ``arr`` per state, ``{ref: rows}``.

  ``arr`` is in decision rows (``sigma``, regrets) or, with ``leaves``, in
  leaf rows (``tau``, averaged leaf cfvs).
  """
  lay = layout(game)
  rows = lay.leaf_rows if leaves else lay.rows
  return {game.states[s].ref: arr[lo: lo + game.states[s].n_inf[i]].copy()
          for (s, p), lo in rows.items() if p == i}
