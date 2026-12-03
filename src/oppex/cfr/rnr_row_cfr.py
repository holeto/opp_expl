"""Per-hand RNR re-solving: one free row of ours against a free opponent range.

**UNSAFE by construction** (``notes/hunl_unsafe_rnr.md``). Only the hand we
hold is re-solved; every other hand of ours stays at a fixed parent strategy
(the blueprint). The free opponent best-responds to that whole range, but in
play every hand is re-solved on its own, so the per-hand gadget guarantees do
not combine. The joint (safe) construction is ``oppex.cfr.general.rnr``.

The re-solve of our row at a public state maximises

  p · known(σ) + (1 − p) · gadget(σ),

where ``known`` is the base-fix single-hand game against the fixed model
(contracted to ``term_k`` and ``leaf_k``, as in ``infoset_cfr``) and
``gadget`` is the Resolve gadget against a free opponent. Our root reach
multiplies both branches and drops out of our own regrets. In the free branch
the opponent has one infoset per hand ``h`` at every node and a gate at the
root: FOLLOW into the subgame, or TERMINATE for ``alt(h) · mass(h)``. Our side
there is the row ``h*`` (root reach ``rho``, free) plus the fixed rows, which
enter only through per-terminal vectors over ``h`` that already hold their
reach (``B``) and through the fixed rows' leaf values.

**Leaf values are per opponent-hand bucket** (``K`` buckets): hand ``h`` of
bucket ``b(h)`` is worth ``cr(h) · Vr[l, t0, t1, b(h)]`` against our row and
``mf(l, h) · Vf[l, t1, b(h)]`` against the fixed rows (``mf`` their exact mass
against ``h``). Contractions over hands then go through the buckets.

**One CFR step per player per iteration, simultaneous, DCFR.** Our step is
``infoset_cfr.update`` on the single-hand game whose values are
``p · known + (1 − p) · e``, with ``e`` the free branch contracted against the
opponent's current reach. The opponent's step, and ``e``, are one jitted JAX
call per iteration (float32); its cfvs ``Q(n, h)`` are in our chips with our
reach inside, as in public-state CFR, and their regrets negate them. At
``p = 1`` there is no free branch and ``solve`` is ``infoset_cfr.solve``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import infoset_cfr
from .solver import DCFR, Discount
from .tree import PublicTree


class RowGame(NamedTuple):
  """A per-hand RNR re-solve; ``H`` opponent hands, ``K`` buckets, ``T0``/``T1`` continuations.

  ``A`` and ``B`` are 0 at leaf positions; leaves use the bucket values.
  """

  tree: PublicTree
  player: int              # our seat
  p: float                 # weight of the known model
  term_k: np.ndarray       # (n_term,) known branch, chips to us, contracted
  leaf_k: np.ndarray       # (n_leaves, T0)
  A: np.ndarray            # (n_term, H) our row vs each opponent hand, card removal folded in
  B: np.ndarray            # (n_term, H) fixed rows, their reach included
  Vr: np.ndarray           # (n_leaves, T0, T1, K) our row against a hand of each bucket
  Vf: np.ndarray           # (n_leaves, T1, K) fixed rows, per unit of their mass
  bucket: np.ndarray       # (H,) bucket of each opponent hand, -1 if none
  cr: np.ndarray           # (H,) card removal of our row against each hand
  mf: np.ndarray           # (n_leaves, H) the fixed rows' mass against each hand at each leaf
  rho: float               # our row's root reach
  alt: np.ndarray          # (H,) the opponent's per-unit alternative value
  mass: np.ndarray         # (H,) our root mass against each opponent hand


def dense_leaves(game: RowGame) -> tuple[np.ndarray, np.ndarray]:
  """``(leaf_r (n_leaves, T0, T1, H), leaf_f (n_leaves, T1, H))``, per hand."""
  b = np.maximum(game.bucket, 0)
  on = game.bucket >= 0
  leaf_r = game.Vr[..., b] * (game.cr * on)
  leaf_f = game.Vf[..., b] * (game.mf * on)[:, None, :]
  return leaf_r, leaf_f


class _Struct(NamedTuple):
  lay: infoset_cfr._Layout
  term_parent: np.ndarray  # (n_term,)
  term_atom: np.ndarray
  opp: np.ndarray          # (n_nodes,) bool, the opponent's nodes
  leaves: np.ndarray       # terminal ids of the leaves
  root: int


def _struct(game: RowGame) -> _Struct:
  tree = game.tree
  lay = infoset_cfr._layout(infoset_cfr.InfosetGame(tree, game.player, game.term_k,
                                                    game.leaf_k))
  n_term = len(tree.terminals)
  tp, ta = np.zeros(n_term, np.int64), np.zeros(n_term, np.int64)
  for i, nd in enumerate(tree.nodes):
    for a, ch in enumerate(nd.child):
      if ch is not None and ch[0] == "T":
        tp[ch[1]], ta[ch[1]] = i, a
  return _Struct(lay, tp, ta, ~lay.mine, np.array(tree.leaves, np.int64), int(lay.levels[0][0]))


# ── Reference values (numpy, float64) ────────────────────────────────────────


def _opp_reach(st: _Struct, sigma_o, gate) -> tuple[np.ndarray, np.ndarray]:
  # The opponent's reach per hand at every node (n, H) and terminal (n_term, H):
  # the gate's FOLLOW probability times their own probabilities.
  lay = st.lay
  n, H = sigma_o.shape[:2]
  r = np.zeros((n, H))
  r[st.root] = gate[:, 0]
  for lvl in lay.levels[1:]:
    p, a = lay.parent[lvl], lay.parent_atom[lvl]
    r[lvl] = r[p] * np.where(st.opp[p][:, None], sigma_o[p, :, a], 1.0)
  tp, ta = st.term_parent, st.term_atom
  return r, r[tp] * np.where(st.opp[tp][:, None], sigma_o[tp, :, ta], 1.0)


def _own_reach_term(st: _Struct, sigma) -> np.ndarray:
  # Our row's reach inside the subgame at every terminal.
  reach = infoset_cfr._own_reach(st.lay, sigma)
  tp, ta = st.term_parent, st.term_atom
  return reach[tp] * np.where(st.lay.mine[tp], sigma[tp, ta], 1.0)


def contracted(game: RowGame, st: _Struct, sigma_o, tau_o, gate) -> infoset_cfr.InfosetGame:
  """The single-hand game our row faces: ``p · known + (1 − p) · free``.

  The free branch is contracted against the opponent's reach and leaf
  mixture, so it is one number per terminal and per (leaf, t0).
  """
  _, r_term = _opp_reach(st, sigma_o, gate)
  e_term = (r_term * game.A).sum(-1)
  leaf_r, _ = dense_leaves(game)
  e_leaf = np.einsum("lh,lht,lsth->ls", r_term[st.leaves], tau_o, leaf_r)
  q = 1.0 - game.p
  return infoset_cfr.InfosetGame(game.tree, game.player, game.p * game.term_k + q * e_term,
                                 game.p * game.leaf_k + q * e_leaf)


def _leaf_q(game: RowGame, st: _Struct, sigma, tau) -> np.ndarray:
  # (n_leaves, H, T1) value to us of each opponent continuation against our
  # whole range (row and fixed rows), our reach included.
  leaf_r, leaf_f = dense_leaves(game)
  own = game.rho * _own_reach_term(st, sigma)[st.leaves]
  return own[:, None, None] * np.einsum("ls,lsth->lht", tau, leaf_r) + leaf_f.transpose(0, 2, 1)


def opp_values(game: RowGame, st: _Struct, sigma, tau, sigma_o, tau_o):
  """Bottom-up per-hand values in our chips against our current strategy.

  Returns ``(node values (n, H), child values per edge (n, H, A), leaf q
  (n_leaves, H, T1))``. Our reach is inside, so our nodes sum their children
  and the opponent's weight them by ``sigma_o``.
  """
  lay = st.lay
  n, H = sigma_o.shape[:2]
  n_term = len(game.tree.terminals)
  term = game.rho * _own_reach_term(st, sigma)[:, None] * game.A + game.B
  lq = _leaf_q(game, st, sigma, tau)
  if len(st.leaves):
    term[st.leaves] = (lq * tau_o).sum(-1)
  vals = np.zeros((n + n_term + 1, H))
  vals[n: n + n_term] = term
  for lvl in reversed(lay.levels):
    ch = vals[lay.src[lvl]].transpose(0, 2, 1)
    legal = lay.legal[lvl][:, None, :]
    w = np.where(st.opp[lvl][:, None, None], sigma_o[lvl], 1.0)
    vals[lvl] = np.where(legal, w * ch, 0.0).sum(-1)
  return vals[:n], vals[lay.src].transpose(0, 2, 1), lq


# ── The jitted opponent step ─────────────────────────────────────────────────


def _rm(regret, legal):
  # Regret matching over the last axis; uniform over legal where nothing is positive.
  pos = jnp.where(legal, jnp.maximum(regret, 0.0), 0.0)
  den = pos.sum(-1, keepdims=True)
  uni = legal / legal.sum(-1, keepdims=True)
  return jnp.where(den > 0, pos / jnp.where(den > 0, den, 1.0), uni)


def _make_step(game: RowGame, st: _Struct):
  # One jitted call per iteration: the free branch contracted for our step
  # (e_term, e_leaf) at the opponent's current strategy, and the opponent's
  # DCFR update at our current strategy.
  lay = st.lay
  n, n_act = lay.src.shape
  n_term = len(game.tree.terminals)
  H = game.A.shape[1]
  K = game.Vr.shape[-1] if game.Vr.ndim == 4 else 1
  f = jnp.float32
  levels = [np.asarray(lv) for lv in lay.levels]
  src, parent, patom = lay.src, lay.parent, lay.parent_atom
  tp, ta, leaves, root = st.term_parent, st.term_atom, st.leaves, st.root
  legal = jnp.asarray(lay.legal)[:, None, :]
  opp, mine = jnp.asarray(st.opp), jnp.asarray(lay.mine)
  A, B = jnp.asarray(game.A, f), jnp.asarray(game.B, f)
  Vr, Vf = jnp.asarray(game.Vr, f), jnp.asarray(game.Vf, f)
  on = game.bucket >= 0
  b = jnp.asarray(np.maximum(game.bucket, 0))
  Bm = jnp.asarray(np.eye(K)[np.maximum(game.bucket, 0)] * on[:, None], f)   # (H, K)
  cr = jnp.asarray(game.cr * on, f)
  mf = jnp.asarray(game.mf * on, f)
  alt_mass = jnp.asarray(game.alt * game.mass, f)
  rho = f(game.rho)

  def reach_o(sigma_o, gate):
    r = jnp.zeros((n, H), f).at[root].set(gate[:, 0])
    for lv in levels[1:]:
      p, a = parent[lv], patom[lv]
      r = r.at[lv].set(r[p] * jnp.where(opp[p][:, None], sigma_o[p, :, a], 1.0))
    return r, r[tp] * jnp.where(opp[tp][:, None], sigma_o[tp, :, ta], 1.0)

  def reach_ours(sigma):
    r = jnp.ones(n, f)
    for lv in levels[1:]:
      p, a = parent[lv], patom[lv]
      r = r.at[lv].set(r[p] * jnp.where(mine[p], sigma[p, a], 1.0))
    return r[tp] * jnp.where(mine[tp], sigma[tp, ta], 1.0)

  @jax.jit
  def step(sigma, tau, tabs, coef):
    regret, ssum, lregret, lssum, gregret, gssum = tabs
    pos_d, neg_d, avg_d = coef
    sigma_o = _rm(regret, legal)
    tau_o = _rm(lregret, jnp.ones((1, 1, lregret.shape[-1]), bool))
    gate = _rm(gregret, jnp.ones((1, 2), bool))
    r, r_term = reach_o(sigma_o, gate)

    # Our row's game: e = Σ_h r(z, h) A(z, h), and at leaves through the buckets.
    e_term = (r_term * A).sum(-1)
    r_leaf = r_term[leaves]
    S = jnp.einsum("lh,lht,hk->ltk", r_leaf * cr, tau_o, Bm)
    e_leaf = jnp.einsum("lstk,ltk->ls", Vr, S)

    # The opponent's cfvs in our chips, our reach inside.
    own = reach_ours(sigma)
    term = rho * own[:, None] * A + B
    m1 = jnp.einsum("ls,lstk->ltk", tau, Vr)                       # (L, T1, K)
    lq = (rho * own[leaves][:, None, None] * m1[:, :, b] * cr
          + Vf[:, :, b] * mf[:, None, :]).transpose(0, 2, 1)      # (L, H, T1)
    term = term.at[leaves].set((lq * tau_o).sum(-1))
    vals = jnp.zeros((n + n_term + 1, H), f).at[n: n + n_term].set(term)
    for lv in reversed(levels):
      ch = vals[src[lv]].transpose(0, 2, 1)
      w = jnp.where(opp[lv][:, None, None], sigma_o[lv], 1.0)
      vals = vals.at[lv].set(jnp.where(legal[lv], w * ch, 0.0).sum(-1))
    v = vals[:n]
    ch = vals[src].transpose(0, 2, 1)

    # DCFR on the opponent's tables; their chips are minus ours.
    def acc(reg, delta, s, contrib):
      reg = reg + delta
      return jnp.where(reg > 0, reg * pos_d, reg * neg_d), (s + contrib) * avg_d
    is_opp = opp[:, None, None] & legal
    regret, ssum = acc(regret, jnp.where(is_opp, v[:, :, None] - ch, 0.0), ssum,
                       jnp.where(opp[:, None, None], r[:, :, None] * sigma_o, 0.0))
    leaf_v = (lq * tau_o).sum(-1, keepdims=True)
    lregret, lssum = acc(lregret, leaf_v - lq, lssum, r_leaf[:, :, None] * tau_o)
    gvals = jnp.stack([-v[root], alt_mass], -1)
    gregret, gssum = acc(gregret, gvals - (gate * gvals).sum(-1, keepdims=True), gssum, gate)
    return e_term, e_leaf, (regret, ssum, lregret, lssum, gregret, gssum)

  return step


def _avg(ssum, legal):
  s = np.where(legal, ssum, 0.0)
  tot = s.sum(-1, keepdims=True)
  uniform = legal / np.maximum(legal.sum(-1, keepdims=True), 1)
  return np.where(tot > 0, s / np.where(tot > 0, tot, 1.0), uniform)


class RowSolution(NamedTuple):
  sigma: np.ndarray        # (n_nodes, A) our average, our nodes meaningful
  tau: np.ndarray          # (n_leaves, T0)
  sigma_o: np.ndarray      # (n_nodes, H, A) the opponent's average
  tau_o: np.ndarray        # (n_leaves, H, T1)
  gate: np.ndarray         # (H, 2)


def solve(game: RowGame, iters: int = 500, *, discount: Discount = DCFR) -> RowSolution:
  """Simultaneous DCFR for our row and the free opponent; their averages."""
  st = _struct(game)
  lay = st.lay
  n, n_act = lay.src.shape
  H = game.A.shape[1]
  n_leaves, n_t0 = np.asarray(game.leaf_k).shape
  n_t1 = game.Vf.shape[1] if n_leaves else 1
  known = infoset_cfr.InfosetGame(game.tree, game.player, game.term_k, game.leaf_k)
  if game.p >= 1.0:
    sigma, tau = infoset_cfr.solve(known, iters, discount=discount)
    uni = _avg(np.zeros((n, H, n_act)), np.broadcast_to(lay.legal[:, None, :], (n, H, n_act)))
    return RowSolution(sigma, tau, uni, np.full((n_leaves, H, n_t1), 1.0 / n_t1),
                       np.tile([1.0, 0.0], (H, 1)))
  step = _make_step(game, st)
  tables = infoset_cfr.init_tables(lay, n_leaves, n_t0)
  z = lambda *s: jnp.zeros(s, jnp.float32)
  tabs = (z(n, H, n_act), z(n, H, n_act), z(n_leaves, H, n_t1), z(n_leaves, H, n_t1),
          z(H, 2), z(H, 2))
  q = 1.0 - game.p
  for it in range(1, iters + 1):
    sigma, tau = infoset_cfr.current(lay, tables)
    _, coef = infoset_cfr.discount_coef(it, False, discount)
    e_term, e_leaf, tabs = step(jnp.asarray(sigma, jnp.float32), jnp.asarray(tau, jnp.float32),
                                tabs, tuple(jnp.float32(c) for c in coef))
    ours = infoset_cfr.InfosetGame(
      game.tree, game.player, game.p * game.term_k + q * np.asarray(e_term, np.float64),
      game.p * game.leaf_k + q * np.asarray(e_leaf, np.float64))
    tables = infoset_cfr.update(ours, lay, tables, sigma, tau, it, discount=discount)
  sigma, tau = infoset_cfr.averages(lay, tables)
  ssum, lssum, gssum = (np.asarray(tabs[k], np.float64) for k in (1, 3, 5))
  legal_b = np.broadcast_to(lay.legal[:, None, :], ssum.shape)
  return RowSolution(sigma, tau, _avg(ssum, legal_b), _avg(lssum, np.ones(lssum.shape, bool)),
                     _avg(gssum, np.ones((H, 2), bool)))


# ── Evaluation ───────────────────────────────────────────────────────────────


def _known(game: RowGame, sigma, tau) -> float:
  return infoset_cfr.policy_value(
    infoset_cfr.InfosetGame(game.tree, game.player, game.term_k, game.leaf_k), sigma, tau)


def opp_best_response(game: RowGame, sigma, tau) -> tuple[np.ndarray, np.ndarray]:
  """The opponent's best response against our whole range, per hand.

  Returns ``(value to us per hand at the root, gate included (H,), value to
  us per hand if they FOLLOW (H,))``: backward induction, the opponent taking
  the smallest value to us at their nodes and leaves.
  """
  st = _struct(game)
  lay = st.lay
  n = len(game.tree.nodes)
  n_term = len(game.tree.terminals)
  H = game.A.shape[1]
  term = game.rho * _own_reach_term(st, sigma)[:, None] * game.A + game.B
  if len(st.leaves):
    term[st.leaves] = _leaf_q(game, st, sigma, tau).min(-1)
  vals = np.zeros((n + n_term + 1, H))
  vals[n: n + n_term] = term
  for lvl in reversed(lay.levels):
    ch = vals[lay.src[lvl]].transpose(0, 2, 1)
    legal = lay.legal[lvl][:, None, :]
    mine = np.where(legal, ch, 0.0).sum(-1)
    theirs = np.where(legal, ch, np.inf).min(-1)
    vals[lvl] = np.where(st.opp[lvl][:, None], theirs, mine)
  follow = vals[st.root]
  return np.minimum(follow, -game.alt * game.mass), follow


def worst_case(game: RowGame, sigma, tau) -> float:
  """The gadget objective of our row, in our chips, the free branch over our whole range.

  ``rho · p · known + (1 − p) · Σ_h min(BR value of h, −alt(h) mass(h))``: what
  re-solving maximises (the known branch scaled by our row's root reach, as
  the free branch's row terms are).
  """
  worst, _ = opp_best_response(game, sigma, tau)
  return game.rho * game.p * _known(game, sigma, tau) + (1.0 - game.p) * float(worst.sum())


def nashconv(game: RowGame, sol: RowSolution) -> float:
  """Restricted-game NashConv of the averages, in the units of ``worst_case``.

  Our row's best response against the opponent's average minus our average
  against the opponent's best response. The payoff is ``rho · (p · known +
  (1 − p) · row's free value) + (1 − p) · (fixed rows' free value − TERMINATE
  payments)``; the last part does not depend on our row.
  """
  st = _struct(game)
  ours = contracted(game, st, sol.sigma_o, sol.tau_o, sol.gate)
  br_row = infoset_cfr.best_response(ours)[0]
  fixed, _, _ = opp_values(game._replace(rho=0.0), st, sol.sigma, sol.tau, sol.sigma_o,
                           sol.tau_o)
  rest = float((sol.gate[:, 0] * fixed[st.root] - sol.gate[:, 1] * game.alt * game.mass).sum())
  return game.rho * br_row + (1.0 - game.p) * rest - worst_case(game, sol.sigma, sol.tau)
