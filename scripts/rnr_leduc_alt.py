"""Alternative values of the HUNL re-solver, on a Leduc copy of its pipeline.

  uv run python scripts/rnr_leduc_alt.py [--p 0 0.2] [--iters 500] [--depth 4]

Which value should the gadget offer each opponent hand when we re-solve? Until
2026-12-16 ``rnr_full`` offered its best-response value against our range
playing the *blueprint* (``bp``). Nothing ties that to our previous solve, so it
can exceed what the opponent had before, which breaks DeepStack's condition
that the values be no larger than what it could get by deviating. The
alternative (``prev``) is its best-response value against what our previous
solve plays in the new subgame (``rnr_range_cfr.continued_strategy``).

The other Leduc walks cut after the public card, have exact leaves and take alt
from the parent, so they do not test this. This one copies HUNL's pipeline:

* a solve is rooted at our first decision of a round, ``--depth`` plies deep,
  and reused while it covers our decision (``--every``: a solve at each one);
* the leaves lie **before** the public card. There both players pick one of four
  biased blueprints (Pluribus' ×5 on fold, call or raise) for the rest of the
  hand. Their values are exact here, sampled in HUNL;
* our range comes from what we played, the opponent enters with reach 1;
* our first decision in seat 1 has no previous solve. ``prev`` then offers each
  opponent hand its value at the start of the hand, from one solve of seat 1
  rooted there.

Every public state is solved, so the strategy's exploitability is exact. For
each re-solve of round 2 the script also measures DeepStack's two conditions:

* **EXP**, the sum over opponent hands of our mass times the excess of alt over
  the hand's value against our previous strategy: the bound on the
  exploitability a re-solve adds (Lemma 3);
* **offered**: the opponent's best-response value in the whole game if every
  round-2 root paid alt, minus its value against our previous strategy; and the
  share of its last decisions before a root that the offers make worth more.
"""

from __future__ import annotations

import argparse
import time
from functools import lru_cache

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import rnr_leduc as H  # noqa: E402
from resolve_leduc import SCHEME, Leduc, load_reference  # noqa: E402
from rnr_leduc_public import Public  # noqa: E402

from oppex.cfr import rnr_range_cfr as RR  # noqa: E402
from oppex.cfr.general import pscfr  # noqa: E402
from oppex.cfr.general import rnr as P  # noqa: E402
from oppex.cfr.general.depth_limit import read_rows  # noqa: E402
from oppex.cfr.tree import (FOLD_T, MATRIX_T, SHOWDOWN_T, DecisionNode, PreflopTree,  # noqa: E402
                            TerminalNode)
from oppex.envs.leduc_holdem import CALL, FOLD, RAISE  # noqa: E402

R, A, T = 3, 3, 4
DEALS = 120.0
# Continuations: the blueprint, and five times its folds, calls or raises.
MULT = np.ones((T, A))
MULT[1, FOLD] = MULT[2, CALL] = MULT[3, RAISE] = 5.0


# ── The game, by betting line ────────────────────────────────────────────────


def _deals() -> np.ndarray:
  # (3, 3, 3): ordered deals of 6 cards by (public, seat 0's, seat 1's) rank.
  out = np.zeros((R, R, R))
  for c, h, j in np.ndindex(R, R, R):
    out[c, h, j] = 2 * (2 - (j == h)) * max(2 - (c == h) - (c == j), 0)
  return out


W = _deals()
STRENGTH = np.array([[3 + h if h == c else h for h in range(R)] for c in range(R)])
SIGN = np.sign(STRENGTH[:, :, None] - STRENGTH[:, None, :]).astype(float)
CARD = W / W.sum(0)                           # P(public | both hands)


def mask(c: int) -> np.ndarray:
  return W.sum(0) if c < 0 else W[c]


class Bet:
  """The betting after a line of actions, which is the same for every deal."""

  def __init__(self, hist):
    self.pot, self.round, self.cur, self.call = [1.0, 1.0], 0, 0, 0.0
    self.raises = self.acts = 0
    self.folded, self.over, self.closed = None, False, False
    for a in hist:
      self.closed = False
      size = 2.0 if self.round == 0 else 4.0
      if a != FOLD:
        self.pot[self.cur] += self.call + (size if a == RAISE else 0.0)
      if a == FOLD:
        self.folded, self.over = self.cur, True
      elif a == CALL and (self.call > 0 or self.acts >= 1):
        self.closed, self.over = True, self.round == 1
        self.round, self.cur, self.call, self.raises, self.acts = self.round + 1, 0, 0.0, 0, 0
      else:
        self.call = size if a == RAISE else 0.0
        self.raises += a == RAISE
        self.acts += 1
        self.cur = 1 - self.cur

  def fold_value(self) -> float:
    # Chips to seat 0 after a fold.
    return -self.pot[0] if self.folded == 0 else self.pot[1]


bet = lru_cache(None)(lambda hist: Bet(hist))


class Game:
  """Leduc as tables ``{(line, public rank or -1): (3, A)}`` keyed as we play."""

  def __init__(self):
    self.leduc = game = Leduc()
    self.pub = pub = Public(game)
    self.ref, self.v0, _, _ = load_reference(game)
    at = {}
    self.legal_of, self.where = {}, {}
    for st in pub.pg.states:
      if st.kind == pscfr.DECISION:
        for q in (0, 1):
          if st.acting[q]:
            for j, k in enumerate(st.keys[q]):
              at[k] = (st.ref, j, st.legal[q][j])
    full = game.full
    for n in range(full.n_nodes):
      for q in (0, 1):
        if full.kind[n] == H.DECISION and full.acting[n][q]:
          seat, rank, c, hist = game.describe(n, q)
          ref, j, legal = at[full.keys[n][q]]
          assert bet(hist).cur == seat
          self.where[hist, c, rank] = (ref, j)
          self.legal_of[hist, c] = np.asarray(legal, bool)

  def table(self, by_ref: dict) -> dict:
    """``{ref: rows}`` of both seats as a table; lines it lacks are left out."""
    out = {}
    for (hist, c, rank), (ref, j) in self.where.items():
      if ref in by_ref:
        out.setdefault((hist, c), np.zeros((R, A)))[rank] = by_ref[ref][j]
    return out

  def by_ref(self, table: dict, seat: int) -> dict:
    out = {}
    for (hist, c, rank), (ref, j) in self.where.items():
      if bet(hist).cur == seat:
        rows = out.setdefault(ref, {})
        rows[j] = table[hist, c][rank]
    return {ref: np.stack([rows[j] for j in range(len(rows))]) for ref, rows in out.items()}


def biased(bp: dict) -> list[dict]:
  """The blueprint and its three biased versions."""
  out = []
  for m in MULT:
    t = {k: v * m for k, v in bp.items()}
    out.append({k: v / v.sum(-1, keepdims=True) for k, v in t.items()})
  return out


def value(hist, c, s0, s1, memo=None) -> np.ndarray:
  """``(3, 3)`` chips to seat 0 per pair of hands when both play on from here."""
  memo = {} if memo is None else memo
  if (hist, c) in memo:
    return memo[hist, c]
  b = bet(hist)
  if b.folded is not None:
    out = np.full((R, R), b.fold_value())
  elif b.over:
    out = SIGN[c] * b.pot[0]
  elif b.round == 1 and c < 0:
    out = sum(CARD[k] * value(hist, k, s0, s1, memo) for k in range(R))
  else:
    s = (s0, s1)[b.cur][hist, c]
    out = np.zeros((R, R))
    for a in np.flatnonzero(s.any(0)):
      v = value(hist + (int(a),), c, s0, s1, memo)
      out += (s[:, a][:, None] if b.cur == 0 else s[:, a][None]) * v
  memo[hist, c] = out
  return out


def best_value(g: Game, hist, c, ours: dict, seat: int, r, stop=None, seen=None) -> np.ndarray:
  """``(3,)`` cfv of the opponent's best response to ``ours`` from here.

  ``r`` is our reach per hand. ``stop(hist, c)`` may return the cfv of a public
  state to be used instead of playing on. ``seen`` collects the value of every
  opponent decision.
  """
  sign = -1.0 if seat == 0 else 1.0
  face = lambda M: r @ M if seat == 0 else M @ r
  b = bet(hist)
  if b.folded is not None:
    return sign * b.fold_value() * face(mask(c))
  if b.over:
    return sign * b.pot[0] * face(W[c] * SIGN[c])
  if b.round == 1 and c < 0:
    return sum(best_value(g, hist, k, ours, seat, r, stop, seen) for k in range(R))
  got = stop(hist, c) if stop else None
  if got is not None:
    return got
  acts = np.flatnonzero(g.legal_of[hist, c])
  if b.cur == seat:
    s = ours[hist, c]
    return sum(best_value(g, hist + (int(a),), c, ours, seat, r * s[:, a], stop, seen)
               for a in acts)
  v = np.max([best_value(g, hist + (int(a),), c, ours, seat, r, stop, seen) for a in acts], 0)
  if seen is not None:
    seen[hist, c] = v
  return v


def subgame(g: Game, hist, c: int, depth: int | None) -> tuple[PreflopTree, np.ndarray]:
  """The betting tree below a line, cut at the round's end and after ``depth`` plies."""
  nodes, terms = [], []

  def visit(h, d):
    at, b = len(nodes), bet(h)
    nodes.append(None)
    legal, kids = g.legal_of[h, c], []
    for a in range(A):
      if not legal[a]:
        kids.append(None)
        continue
      x = h + (a,)
      n = bet(x)
      if n.folded is not None:
        terms.append(TerminalNode(FOLD_T, n.fold_value(), 0.0, None, x))
      elif n.over:
        terms.append(TerminalNode(SHOWDOWN_T, 0.0, n.pot[0], None, x))
      elif n.closed or (depth is not None and d + 1 >= depth):
        terms.append(TerminalNode(MATRIX_T, 0.0, 0.0, None, x))
      else:
        kids.append(visit(x, d + 1))
        continue
      kids.append(("T", len(terms) - 1))
    nodes[at] = DecisionNode(b.cur, tuple(bool(x) for x in legal), tuple(kids), None, h,
                             tuple(range(A)))
    return ("D", at)

  visit(hist, 0)
  ev = np.zeros((R, R)) if c < 0 else W[c] * SIGN[c]
  return PreflopTree(None, tuple(nodes), tuple(terms), A, 0), ev


# ── Our agent ────────────────────────────────────────────────────────────────


class Agent:
  """Full-range RNR re-solving of one seat, as ``rnr_full.FullRNRResolver`` does it.

  ``alt``: "bp" or "prev" (see the module docstring), or "prev_tight": as
  "prev", but our first decision in seat 1 also offers the value against the
  previous solve (the one from the start of the hand) at that decision, not at
  the hand's start; or "min": the smaller of "bp" and "prev" per hand, which no
  single strategy of ours need achieve.
  """

  def __init__(self, g: Game, seat: int, bp: dict, model: dict, p: float, alt: str, iters: int,
               depth: int, every: bool = False, noise: float = 0.0, seed: int = 0):
    self.g, self.seat, self.bp, self.model = g, seat, bp, model
    self.p, self.alt, self.iters, self.depth, self.every = p, alt, iters, depth, every
    self.conts = biased(bp)
    self.noise, self.seed = noise, seed
    self.n_solves = 0
    self._memo, self._tables = {}, {}

  # ── One solve ──────────────────────────────────────────────────────────────

  def _leaves(self, tree, c):
    # (free, known) leaf values, both folded with the deal counts.
    L, i = len(tree.leaves), self.seat
    key = (tree.nodes[tree.root].path, c, L)
    if key in self._tables:
      return self._tables[key]
    free = np.zeros((L, T, T, R, R))
    known = np.zeros((L, T, 1, R, R) if i == 0 else (L, 1, T, R, R))
    for k, j in enumerate(tree.leaves):
      path = tree.terminals[j].path
      pair = lambda a, b, s0, s1: mask(c) * value(path, c, s0, s1,
                                                  self._memo.setdefault((a, b), {}))
      for a in range(T):
        for b in range(T):
          free[k, a, b] = pair(a, b, self.conts[a], self.conts[b])
        if i == 0:
          known[k, a, 0] = pair(a, "m", self.conts[a], self.model)
        else:
          known[k, 0, a] = pair("m", a, self.model, self.conts[a])
    if self.noise:
      # As rollouts: independent errors per leaf and cell, the same whenever a
      # leaf is used, in proportion to how much the leaf's cells differ.
      for k, j in enumerate(tree.leaves):
        path = tree.terminals[j].path
        rng = np.random.default_rng([self.seed, i, c + 1, *path])
        for tab in (free, known):
          v = tab[k] / np.where(mask(c) > 0, mask(c), 1.0)
          tab[k] += mask(c) * rng.normal(0.0, self.noise * v.std(), v.shape)
    self._tables[key] = jnp.asarray(free), jnp.asarray(known)
    return self._tables[key]

  def continued(self, tree, c, sol):
    """Our previous solve's strategy in ``tree`` (``RR.continued_strategy``)."""
    bias = {k: np.stack([s[n.path, c] for s in self.conts], 1)
            for k, n in enumerate(tree.nodes) if n.player == self.seat}
    root = tree.nodes[tree.root].path
    under = [x for x in sol["tau"] if root[: len(x)] == x]
    post = None
    if under and sol["c"] == c or sol["c"] < 0 <= c:
      # Our actions since the leaf would be a later solve's, so there are none.
      assert len(under) == 1 and all(bet(root[:k]).cur != self.seat
                                     for k in range(len(under[0]), len(root)))
      post = sol["tau"][under[0]]
    return RR.continued_strategy(tree, self.seat, bias, T, post, sol["rows"], sol["tau"])

  def _opponent_values(self, tree, ev, c, sigma, tau, r, free):
    # The opponent's best-response value per unit of our mass.
    v = RR.opponent_values(tree, self.seat, sigma, tau, r, jnp.asarray(ev), free,
                           jnp.asarray(mask(c)))
    m = mask(c) @ r
    return np.where(m > 0, v / np.where(m > 0, m, 1.0), 0.0)

  def _start(self):
    # The solve from the start of the hand (seat 1's first decision has none
    # before it), and each opponent hand's value there.
    if not hasattr(self, "_start_sol"):
      sol = self._start_sol = self.solve((), -1, np.ones(R), None)
      tree, ev = subgame(self.g, (), -1, self.depth)
      sigma, tau = self.continued(tree, -1, sol)
      self._start_alt = self._opponent_values(tree, ev, -1, sigma, tau, np.ones(R),
                                              self._leaves(tree, -1)[0])
    return self._start_sol, self._start_alt

  def alt_values(self, hist, c, r, prev, tree, ev, free):
    """``(3,)`` the value offered to each opponent hand, per unit; -inf: no gadget."""
    if all(bet(hist[:k]).cur == self.seat for k in range(len(hist))):
      return np.full(R, -np.inf)
    if self.alt == "min":
      both = []
      for self.alt in ("bp", "prev"):
        both.append(self.alt_values(hist, c, r, prev, tree, ev, free))
      self.alt = "min"
      return np.minimum(*both)
    if self.alt == "bp":
      n, L = len(tree.nodes), len(tree.leaves)
      sigma, tau = np.full((n, R, A), 1.0 / A), np.zeros((L, R, T))
      for k, nd in enumerate(tree.nodes):
        if nd.player == self.seat:
          sigma[k] = self.bp[nd.path, c]
      tau[..., 0] = 1.0
    elif prev is None and self.alt == "prev":
      return self._start()[1]
    else:
      sigma, tau = self.continued(tree, c, prev or self._start()[0])
    return self._opponent_values(tree, ev, c, sigma, tau, r, free)

  def solve(self, hist, c, r, prev) -> dict:
    self.n_solves += 1
    i, o = self.seat, 1 - self.seat
    tree, ev = subgame(self.g, hist, c, self.depth)
    free, known = self._leaves(tree, c)
    alt = self.alt_values(hist, c, r, prev, tree, ev, free)
    r_k = np.ones(R)
    for k in range(len(hist)):
      if bet(hist[:k]).cur == o:
        r_k = r_k * self.model[hist[:k], c if bet(hist[:k]).round else -1][:, hist[k]]
    sigma_k = np.full((len(tree.nodes), R, A), 1.0 / A)
    for k, n in enumerate(tree.nodes):
      if n.player == o:
        sigma_k[k] = self.model[n.path, c]
    f = jnp.asarray
    game = RR.RangeGame(f(self.p, jnp.float64), f(ev), f(r), f(sigma_k), f(r_k), f(alt), free,
                        known, mask=f(mask(c)))
    sol = RR.solve(tree, i, game, self.iters, T)
    return dict(c=c, root=hist, alt=alt,
                rows={n.path: sol.sigma[k] for k, n in enumerate(tree.nodes) if n.player == i},
                tau={tree.terminals[j].path: sol.tau[i, k] for k, j in enumerate(tree.leaves)})

  # ── The whole strategy ─────────────────────────────────────────────────────

  def play_on(self, hist, c, sol, out):
    """Adds to ``out`` what ``sol`` plays from here to the end of the hand."""
    b = bet(hist)
    if b.over:
      return
    if b.round == 1 and c < 0:
      for k in range(R):
        self.play_on(hist, k, sol, out)
      return
    tree, _ = subgame(self.g, hist, c, None)
    sigma, tau = self.continued(tree, c, sol)
    for k, n in enumerate(tree.nodes):
      if n.player == self.seat:
        out[n.path, c] = sigma[k]
    for k, j in enumerate(tree.leaves):
      path = tree.terminals[j].path
      self.play_on(path, c, dict(sol, tau={path: tau[k]}), out)

  def strategy(self) -> dict:
    """Solves wherever the agent could have to.

    Returns a dict: ``play`` (the agent's strategy), ``once`` (the first solve
    of the hand played to the end, never re-solved), ``prev`` (round 1 as
    played, round 2 as the solves of round 1 would play it) and ``offers``
    ``{round-2 root: (alt, our range)}``.
    """
    play, prev, offers = {}, {}, {}

    def walk(hist, c, r, sol):
      b = bet(hist)
      if b.over:
        return
      if b.round == 1 and c < 0:
        for k in range(R):
          walk(hist, k, r, sol)
        return
      acts = np.flatnonzero(self.g.legal_of[hist, c])
      if b.cur == self.seat:
        new_round = sol is not None and sol["c"] != c
        if sol is None or new_round or self.every or hist not in sol["rows"]:
          old, sol = sol, self.solve(hist, c, r, sol)
          if new_round:
            offers[hist, c] = (sol["alt"], r)
            self.play_on(hist, c, old, prev)
        s = play[hist, c] = sol["rows"][hist]
        if c < 0:
          prev[hist, c] = s
        for a in acts:
          walk(hist + (int(a),), c, r * s[:, a], sol)
      else:
        for a in acts:
          walk(hist + (int(a),), c, r, sol)

    walk((), -1, np.ones(R), None)
    once = {}
    self.play_on((), -1, self._start()[0], once)
    return dict(play=play, prev=prev, once=once, offers=offers)


# ── Measures ─────────────────────────────────────────────────────────────────


def exploitability(g: Game, table: dict, seat: int) -> float:
  # Chips per hand the strategy loses to a best response, beyond the game value.
  v = best_value(g, (), -1, table, seat, np.ones(R)).sum() / DEALS
  return v + (g.v0 if seat == 0 else -g.v0)


def conditions(g: Game, s: dict, seat: int) -> dict:
  """DeepStack's conditions on the offers at the round-2 roots, in chips per hand."""
  exp = short = 0.0
  for (hist, c), (alt, r) in s["offers"].items():
    if not np.isfinite(alt).all():
      continue
    gap = alt * (mask(c) @ r) - best_value(g, hist, c, s["prev"], seat, r)
    exp += np.maximum(gap, 0).sum()
    short += np.maximum(-gap, 0).sum()

  def pay(hist, c):
    alt, r = s["offers"].get((hist, c), (None, None))
    return None if alt is None or not np.isfinite(alt).all() else alt * (mask(c) @ r)

  before, after = {}, {}
  v = best_value(g, (), -1, s["prev"], seat, np.ones(R), None, before).sum()
  w = best_value(g, (), -1, s["prev"], seat, np.ones(R), pay, after).sum()
  # The opponent's last decision before a root.
  last = set()
  for hist, c in s["offers"]:
    k = max((k for k in range(len(hist)) if bet(hist[:k]).cur != seat), default=None)
    if k is not None:
      last.add((hist[:k], c if bet(hist[:k]).round else -1))
  up = np.concatenate([after[x] - before[x] for x in last if x in after] or [np.zeros(1)])
  return dict(EXP=exp / DEALS, short=short / DEALS, offered=(w - v) / DEALS,
              violated=float((up > 1e-6).mean()))


# ── Checks and main ──────────────────────────────────────────────────────────


def check(g: Game):
  # This script's game against the public-tree tools, on random strategies.
  rng = np.random.default_rng(0)
  worst = 0.0
  for _ in range(3):
    s = {}
    for k, legal in g.legal_of.items():
      x = rng.dirichlet(np.ones(A), R) * legal
      s[k] = x / x.sum(-1, keepdims=True)
    for i in (0, 1):
      m = P.seat_metrics(g.pub.pg, g.by_ref(s, i), g.by_ref(s, 1 - i), i, 0.0, g.v0)
      worst = max(worst, abs(m["expl"] - exploitability(g, s, i)))
      v = (mask(-1) * value((), -1, s, s)).sum() / DEALS * (1 if i == 0 else -1)
      worst = max(worst, abs(m["vs_model"] - v))
  print(f"check: values and exploitability of random strategies agree with the public tree to "
        f"{worst:.1e}")
  assert worst < 1e-6
  return worst


def blueprints(g: Game, names) -> dict:
  nash = g.table({**g.pub.model(g.ref[0]), **g.pub.model(g.ref[1])})
  nash = {k: np.maximum(v, 0) / np.maximum(v, 0).sum(-1, keepdims=True) for k, v in nash.items()}
  unif = {k: np.tile(v / v.sum(), (R, 1)) for k, v in g.legal_of.items()}
  out = {}
  for name in names:
    kind, _, x = name.partition(":")
    if kind == "nash":
      # The reference Nash mixed with a share x of uniform play.
      e = float(x or 0)
      out[name] = {k: (1 - e) * nash[k] + e * unif[k] for k in nash}
    elif kind == "cfr":
      # The average strategy after x iterations of CFR: a half-trained policy.
      tab = pscfr.solve(g.pub.pg, int(x), **SCHEME)
      sig = pscfr.average_strategy(g.pub.pg, tab)[0]
      out[name] = g.table({**read_rows(g.pub.pg, sig, 0), **read_rows(g.pub.pg, sig, 1)})
    else:
      raise ValueError(name)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--blueprints", nargs="+",
                  default=["nash", "nash:0.1", "nash:0.3", "cfr:3", "cfr:10", "cfr:30"])
  ap.add_argument("--p", type=float, nargs="+", default=[0.0])
  ap.add_argument("--alt", nargs="+", default=["bp", "prev", "prev_tight"])
  ap.add_argument("--iters", type=int, default=500)
  ap.add_argument("--depth", type=int, default=4)
  ap.add_argument("--noise", type=float, default=0.0,
                  help="error of the leaf values, in standard deviations of a leaf's cells "
                       "(HUNL's preflop leaves: 1.1 with 8 games per cell, 0.4 with 64)")
  ap.add_argument("--seeds", type=int, default=1, help="noise seeds to average over")
  ap.add_argument("--every", action="store_true", help="re-solve at every decision of ours")
  args = ap.parse_args()

  g = Game()
  check(g)
  model = g.table(g.pub.model(H.chump(g.leduc)))
  print(f"chips per hand, both seats summed; {args.iters} iterations, depth {args.depth}, "
        f"{'a solve at every decision' if args.every else 'solves reused'}; model: always call")
  print(f"{'blueprint':<10} {'p':>4} {'alt':<11} {'expl':>8} {'expl: bp':>9} {'once':>8} "
        f"{'prev':>8} {'vs model':>9} {'EXP':>8} {'short':>8} {'offered':>8} {'violated':>8} "
        f"{'solves':>6} {'s':>4}")
  for name, bp in blueprints(g, args.blueprints).items():
    bp_expl = sum(exploitability(g, bp, i) for i in (0, 1))
    for p in args.p:
      for alt in args.alt:
        t0, tot, n = time.time(), {}, 0
        for i, seed in np.ndindex(2, args.seeds):
          ag = Agent(g, i, bp, model, p, alt, args.iters, args.depth, args.every, args.noise,
                     seed)
          s = ag.strategy()
          pair = (s["play"], model) if i == 0 else (model, s["play"])
          vs = (mask(-1) * value((), -1, *pair)).sum() / DEALS * (1 if i == 0 else -1)
          m = dict(expl=exploitability(g, s["play"], i), once=exploitability(g, s["once"], i),
                   prev=exploitability(g, s["prev"], i), vs=vs, **conditions(g, s, i))
          tot = {k: tot.get(k, 0.0) + v / args.seeds for k, v in m.items()}
          n += ag.n_solves
        print(f"{name:<10} {p:>4} {alt:<11} {tot['expl']:>8.4f} {bp_expl:>9.4f} "
              f"{tot['once']:>8.4f} {tot['prev']:>8.4f} {tot['vs']:>+9.4f} {tot['EXP']:>8.4f} "
              f"{tot['short']:>8.4f} {tot['offered']:>+8.4f} {tot['violated'] / 2:>8.0%} {n:>6} "
              f"{time.time() - t0:>4.0f}", flush=True)


if __name__ == "__main__":
  main()
