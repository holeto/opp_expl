"""The HUNL range solver (``oppex.cfr.rnr_range_cfr``) on Leduc: same results, how many compiles?

  uv run python scripts/rnr_leduc_range.py --model chump|perturbed   # reproduce the RNR walk
  uv run python scripts/rnr_leduc_range.py --play 200                # count compiles in play

**Reproduction.** The depth-limited RNR walk of ``rnr_leduc_public.py`` (variant
B, CBV alternative values), with every solve and every CBV done by the padded,
compiled solver instead of the numpy PSCFR. After a short budget the strategies
must agree infoset by infoset. At the full budget free-running solves drift
apart in rounding, so the metrics are compared instead, with the ones that
``results/2026-11-26_rnr_leduc_public`` logged. At p = 0 and p = 1 the solver
skips the branch with weight 0; the short-budget walk is also run without
that shortcut, and our strategy must be bit-identical.

**Play.** We play hands against the chump (always check or call) as in HUNL: one
solve at our first decision of each round, with nothing reused between hands.
JAX's compile log says which functions compiled, and in which hand.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections import Counter
from pathlib import Path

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
from oppex.cfr.general.depth_limit import (behaviour_from_tau, cut, kuhn_tau, subgame,  # noqa: E402
                                           to_rows)
from oppex.cfr.general.public_game import DECISION, LEAF, TERMINAL  # noqa: E402
from oppex.cfr.padded import NOBODY  # noqa: E402
from oppex.cfr.tree import (FOLD_T, MATRIX_T, SHOWDOWN_T, DecisionNode, PreflopTree,  # noqa: E402
                            TerminalNode)
from oppex.envs import build_env  # noqa: E402

LOGS = Path(__file__).resolve().parents[1] / "results/2026-11-26_rnr_leduc_public"
N_RANKS = 3


# ── Leduc in the range solver's format ───────────────────────────────────────


class Subgame:
  """A Leduc public game as a betting tree plus its card matrices.

  Hands are ranks, in the order J, Q, K for both players. An action after
  which the public card is dealt leads to a chance node with one child per
  card. ``states[node]`` is the tree node's ``(public state, our ranks of its
  infosets)`` per player.
  """

  def __init__(self, g, rank_of):
    self.g, self.A = g, g.n_actions
    # The game's root state deals the cards; start where the hands are known.
    s = next(k for k, st in enumerate(g.states) if st.n_inf == (N_RANKS, N_RANKS))
    ranks = tuple(np.array([rank_of[k] for k in g.states[s].keys[i]]) for i in (0, 1))
    self.mask = self._by_rank(g.states[s].C, *ranks)
    self.ev = np.zeros_like(self.mask)
    self.nodes, self.terminals, self.states, self.leaves = [], [], {}, []
    self.root_ranks = ranks
    _, root = self._add(s, ranks)
    self.tree = PreflopTree(None, tuple(self.nodes), tuple(self.terminals), self.A, root)
    assert np.array_equal(self.mask, self.mask.T) and np.allclose(self.ev, -self.ev.T, atol=0)

  def _by_rank(self, M, r0, r1):
    out = np.zeros((N_RANKS, N_RANKS))
    np.add.at(out, (r0[:, None], r1[None]), M)
    return out

  def _terminal(self, U):
    # Folds pay const · mask and showdowns stake · ev, in whole chips.
    chips = np.divide(U, self.mask, out=np.zeros_like(U), where=self.mask > 0)
    const = np.round(chips[0, 1])
    if const and np.allclose(U, const * self.mask, rtol=1e-12):
      node = TerminalNode(FOLD_T, float(const), 0.0, None, ())
    else:
      stake = float(np.round(np.abs(chips).max()))
      ev = U / stake
      assert not self.ev.any() or np.allclose(ev, self.ev, rtol=1e-12)
      self.ev = ev
      node = TerminalNode(SHOWDOWN_T, 0.0, stake, None, ())
    self.terminals.append(node)
    return ("T", len(self.terminals) - 1)

  def _add(self, s, ranks):
    # Adds public state s; returns its ("D" | "T", index).
    st = self.g.states[s]
    if st.kind == LEAF:
      self.leaves.append((st.ref, ranks))
      self.terminals.append(TerminalNode(MATRIX_T, 0.0, 0.0, None, ()))
      return ("T", len(self.terminals) - 1)
    i = 0 if st.acting[0] else 1
    at = len(self.nodes)
    self.nodes.append(None)
    self.states[at] = (st.ref, i, ranks)
    child = []
    for a in range(self.A):
      if not st.legal[i][0, a]:
        child.append(None)
        continue
      U, kids = np.zeros((N_RANKS, N_RANKS)), []
      for c, *m in st.children:
        keep = m[i] % self.A == a
        if not keep.any():
          continue
        r = [ranks[0][m[0]] if i else None, ranks[1][m[1]] if not i else None]
        r[i] = ranks[i][m[i] // self.A]
        if self.g.states[c].kind == TERMINAL:
          u = self.g.states[c].U
          U += self._by_rank(u[keep] if i == 0 else u[:, keep],
                             *(r[j][keep] if j == i else r[j] for j in (0, 1)))
        else:
          assert keep.all()
          kids.append((c, tuple(r)))
      if not kids:
        child.append(self._terminal(U))
      elif len(kids) == 1:
        child.append(self._add(*kids[0]))
      else:
        # The public card: a chance node whose atoms are the cards.
        k = len(self.nodes)
        self.nodes.append(None)
        ch = [self._add(*kid) for kid in kids]
        ch += [None] * (self.A - len(ch))
        self.nodes[k] = DecisionNode(NOBODY, tuple(c is not None for c in ch), tuple(ch), None,
                                     (), ())
        child.append(("D", k))
    self.nodes[at] = DecisionNode(i, tuple(bool(x) for x in st.legal[i][0]), tuple(child), None,
                                  (), ())
    return ("D", at)

  def rows(self, strat: dict, i: int) -> np.ndarray:
    """``{ref: rows}`` of player ``i`` as ``(n_nodes, 3, A)``; zero elsewhere."""
    out = np.zeros((len(self.nodes), N_RANKS, self.A))
    for n, (ref, player, ranks) in self.states.items():
      if player == i:
        out[n][ranks[i]] = strat[ref]
    return out

  def read(self, sigma, i: int) -> dict:
    """The inverse of ``rows`` for a solution's ``sigma``."""
    return {ref: sigma[n][ranks[i]] for n, (ref, player, ranks) in self.states.items()
            if player == i}


class Solver:
  """The depth-limited RNR of one seat, solved by the padded range solver."""

  def __init__(self, game: Leduc, pub: Public, model: dict, i: int, p: float, root_iters: int,
               iters: int, scheme: dict, dtype=jnp.float64, shortcut: bool = True):
    self.pub, self.full, self.i, self.o, self.p = pub, pub.pg, i, 1 - i, p
    self.pm, self.root_iters, self.iters, self.dtype = pub.model(model), root_iters, iters, dtype
    self.scheme = dict(scheme, shortcut=shortcut)
    full = game.full
    self.rank_of = {full.keys[n][q]: game.describe(n, q)[1] for n in range(full.n_nodes)
                    if full.kind[n] == H.DECISION for q in (0, 1)}
    root, self.conts = cut(self.full, pub.cuts)
    self.root = Subgame(root, self.rank_of)
    self._root_leaves(root)
    self.at = {st.ref: s for s, st in enumerate(self.full.states)}
    self.subs = {}

  def _arr(self, x):
    return jnp.asarray(np.asarray(x, self.dtype))

  def _root_leaves(self, root):
    # Leaf values by rank, continuations padded to the wider player, and the
    # model's column: its Kuhn mixture over the continuations.
    T = max(len(c) for pair in self.conts.values() for c in pair)
    L = len(self.root.leaves)
    V = {st.ref: st.V for st in root.states if st.kind == LEAF}
    free = np.zeros((L, T, T, N_RANKS, N_RANKS))
    known = np.zeros((L, T, 1, N_RANKS, N_RANKS) if self.i == 0 else (L, 1, T, N_RANKS, N_RANKS))
    for j, (ref, ranks) in enumerate(self.root.leaves):
      o0, o1 = (np.argsort(r) for r in ranks)
      v = V[ref][:, :, o0][..., o1]
      n0, n1 = v.shape[:2]
      free[j, :n0, :n1] = v
      tau = kuhn_tau(self.conts[ref][self.o], self.pm, N_RANKS)[(o0, o1)[self.o]]
      if self.o == 1:
        known[j, :n0, 0] = np.einsum("abjk,kb->ajk", v, tau)
      else:
        known[j, 0, :n1] = np.einsum("abjk,ja->bjk", v, tau)
    self.leaf_values = (self._arr(free), self._arr(known))
    self.n_t = tuple(len(next(iter(self.conts.values()))[q]) for q in (0, 1))

  def _solve(self, sub: Subgame, iters, r_ours, r_k, alt, leaves, n_t):
    game = RR.RangeGame(self._arr(self.p), self._arr(sub.ev), self._arr(r_ours),
                        sub.rows(self.pm, self.o).astype(self.dtype), self._arr(r_k),
                        self._arr(alt), *leaves, mask=self._arr(sub.mask))
    return RR.solve(sub.tree, self.i, game, iters, n_t, **self.scheme)

  def solve_root(self) -> dict:
    """The parent: our round 1 and the behaviour our leaf mixtures play below it."""
    ones = np.ones(N_RANKS)
    sol = self._solve(self.root, self.root_iters, ones, ones, np.full(N_RANKS, -np.inf),
                      self.leaf_values, self.n_t)
    parent = self.root.read(sol.sigma, self.i)
    for j, (ref, ranks) in enumerate(self.root.leaves):
      pure = self.conts[ref][self.i]
      tau = sol.tau[self.i, j][ranks[self.i]][:, : len(pure)]
      parent.update(behaviour_from_tau(pure, tau, self.full.n_actions))
    return parent

  def reaches(self, parent: dict) -> list:
    sigma = to_rows(self.full, P._seat(self.i, parent, self.pm))
    return pscfr.traverse(self.full, sigma, np.zeros((0, 1))).reach

  def resolve(self, ref, parent: dict, reach) -> dict | None:
    """Our re-solved rows below the round-2 state ``ref``; None if nothing to solve."""
    s, i, o, p = self.at[ref], self.i, self.o, self.p
    pi, r_k = reach[s][i], reach[s][o]
    C = self.full.states[s].C
    if ref not in self.subs:
      g = subgame(self.full, ref, (np.ones(N_RANKS), np.ones(N_RANKS)))
      own = any(st.kind == DECISION and st.acting[i] for st in g.states)
      self.subs[ref] = (g, Subgame(g, self.rank_of) if own else None)
    g, sub = self.subs[ref]
    # As in ``rnr_walk``: the opponent's weight against each of our infosets.
    w = p * r_k + (1.0 - p)
    weight = C @ w if i == 0 else w @ C
    if sub is None or pi @ weight <= 0:
      return None
    by_rank = lambda x, q: x[np.argsort(sub.root_ranks[q])]
    r_ours = by_rank(pi, i)
    none = self._arr(np.zeros((0, 1, 1, N_RANKS, N_RANKS)))
    mass = sub.mask @ r_ours
    val = RR.opponent_values(sub.tree, i, sub.rows(parent, i), np.zeros((0, N_RANKS, 1)), r_ours,
                             self._arr(sub.ev), none, self._arr(sub.mask))
    alt = np.where(mass > 0, val / np.where(mass > 0, mass, 1.0), 0.0)
    sol = self._solve(sub, self.iters, r_ours, by_rank(r_k, o), alt, (none, none), 1)
    # Infosets with no weight in either branch keep the parent.
    keep = np.zeros(N_RANKS, bool)
    keep[sub.root_ranks[i]] = (pi > 0) & (weight > 0)
    return {r: np.where(keep[rk[i]][:, None], v, parent[r])
            for (r, v), rk in zip(sub.read(sol.sigma, i).items(),
                                  [x[2] for x in sub.states.values() if x[1] == i])}

  def walk(self) -> dict:
    parent = self.solve_root()
    reach, out = self.reaches(parent), dict(parent)
    for ref in self.pub.cuts:
      out.update(self.resolve(ref, parent, reach) or {})
    return out


# ── Reproduction ─────────────────────────────────────────────────────────────


def logged(model: str) -> dict:
  """``{(p, seat): (vs_model, expl, F)}`` of the native B+cbv walk in the earlier full run."""
  out, full = {}, False
  for line in (LOGS / f"run_{model}.log").read_text().splitlines():
    full |= line.startswith("full budget")
    x = line.split()
    if full and len(x) > 8 and x[1] == "B+cbv":
      out[float(x[0]), int(x[2])] = tuple(float(v) for v in x[6:9])
  return out


def reproduce(args):
  game = Leduc()
  pub = Public(game)
  ref, v_ref, _, _ = load_reference(game)
  model = H.chump(game) if args.model == "chump" else H.perturbed(game, ref, 0.5)
  # The reference Nash is an LP solution with probabilities down to -1.4e-10.
  # PSCFR clips them when it freezes the model, so clip them for both.
  model = {k: np.maximum(v, 0.0) / np.maximum(v, 0.0).sum() for k, v in model.items()}
  pm = pub.model(model)
  dtype = jnp.float32 if args.float32 else jnp.float64
  make = lambda i, p, a, b, cut=True: Solver(game, pub, model, i, p, a, b, SCHEME, dtype, cut)

  n = args.short_iters
  print(f"Leduc RNR walk (B+cbv), {args.model} model, {np.dtype(dtype).name}: range solver vs "
        f"PSCFR\nshort budget, {n} iterations per solve")
  worst = 0.0
  for p in args.p:
    for i in (0, 1):
      old = P.rnr_walk(pub.pg, pub.cuts, i, p, pm, n, n, SCHEME)[0]
      new = make(i, p, n, n).walk()
      assert set(old) == set(new)
      F = lambda s: P.seat_metrics(pub.pg, s, pm, i, p, v_ref)["F"]
      F_old, gap, tied = F(old), 0.0, 0
      for r in old:
        for j, d in enumerate(np.abs(old[r] - new[r]).max(-1)):
          # Rounding picks the mix where actions tie exactly: the other row
          # must then be worth the same.
          if d >= 1e-9:
            row = old[r].copy()
            row[j] = new[r][j]
            if abs(F({**old, r: row}) - F_old) < 1e-12:
              tied += 1
              continue
          gap = max(gap, float(d))
      worst = max(worst, gap)
      same = ""
      if p in (0.0, 1.0):
        both = make(i, p, n, n, False).walk()
        exact = all(np.array_equal(both[r], new[r]) for r in new)
        same = f"; shortcut vs both branches: {'bit-identical' if exact else 'DIFFERENT'}"
        assert exact, "the p = 0 / 1 shortcut changes our strategy"
      print(f"  p {p:<4} seat {i}: largest strategy difference {gap:.1e}, |dF| "
            f"{abs(F(new) - F_old):.1e}" + (f", besides {tied} tied infoset(s)" if tied else "")
            + same, flush=True)
  if not args.float32:
    assert worst < 1e-9, "the range solver does not reproduce the PSCFR walk"
  if args.no_full:
    return

  print(f"full budget, {args.root_iters} / {args.iters} iterations; logged = the earlier run")
  print(f"  {'p':>4} {'seat':>4} {'vs model':>9} {'logged':>9} {'expl':>10} {'logged':>10} "
        f"{'F':>9} {'logged':>9} {'|dF|':>8} {'time':>6}")
  want, worst = logged(args.model), 0.0
  for p in args.p:
    for i in (0, 1):
      t0 = time.time()
      m = P.seat_metrics(pub.pg, make(i, p, args.root_iters, args.iters).walk(), pm, i, p, v_ref)
      v, e, F = want[p, i]
      worst = max(worst, abs(m["F"] - F))
      print(f"  {p:>4} {i:>4} {m['vs_model']:>+9.5f} {v:>+9.5f} {m['expl']:>10.3e} {e:>10.3e} "
            f"{m['F']:>+9.5f} {F:>+9.5f} {abs(m['F'] - F):>8.1e} {time.time() - t0:>5.0f}s",
            flush=True)
  print(f"largest |dF| {worst:.1e}")


# ── Play ─────────────────────────────────────────────────────────────────────


class Compiles(logging.Handler):
  """Counts the functions JAX compiles, by name."""

  def __init__(self):
    super().__init__()
    self.names = []
    jax.config.update("jax_log_compiles", True)
    log = logging.getLogger("jax")
    log.addHandler(self)
    log.propagate = False

  def emit(self, record):
    m = re.match(r"Finished XLA compilation of (?:jit\()?([^)\s]+)", record.getMessage())
    if m:
      self.names.append(m.group(1))


def play(args):
  game = Leduc()
  pub = Public(game)
  # (seat, own rank, public rank, actions) -> (public state, infoset).
  where, at = {}, {}
  for st in pub.pg.states:
    for q in (0, 1):
      for j, k in enumerate(st.keys[q]):
        if st.kind == DECISION and st.acting[q]:
          at[k] = (st.ref, j)
  full = game.full
  for n in range(full.n_nodes):
    for q in (0, 1):
      if full.kind[n] == H.DECISION and full.acting[n][q]:
        where[game.describe(n, q)] = at[full.keys[n][q]]
  solvers = [Solver(game, pub, H.chump(game), i, args.p[0], args.root_iters, args.iters, SCHEME)
             for i in (0, 1)]
  env = build_env({"name": "leduc"})
  deal, act = jax.jit(env.init_state), jax.jit(env.apply_action)
  cut_at = {}   # round-2 public state -> the cut above it
  below = {st.ref: [c for c, _, _ in st.children] for st in pub.pg.states}
  for ref in pub.cuts:
    stack = [ref]
    while stack:
      r = stack.pop()
      cut_at[r] = ref
      stack += [pub.pg.states[c].ref for c in below[r]]

  log = Compiles()
  rng, key = np.random.default_rng(args.seed), jax.random.PRNGKey(args.seed)
  won, solves, by_hand = [], Counter(), []
  t0 = time.time()
  for h in range(args.play):
    before = len(log.names)
    seat, sv = h % 2, solvers[h % 2]
    state, strat, reach = deal(jax.random.fold_in(key, h)), None, None
    resolved = False
    while not bool(state.done):
      a = H.CALL
      if int(state.cur_player) == seat:
        hist = tuple(int(x) for x in np.asarray(state.action_history)[: int(state.step)])
        ref, j = where[seat, int(state.private_cards[seat]), int(state.public_card), hist]
        if strat is None:
          strat = sv.solve_root()
          solves["round 1"] += 1
        if int(state.round_idx) == 1 and not resolved:
          reach = sv.reaches(strat)
          new = sv.resolve(cut_at[ref], strat, reach)
          resolved = True
          if new is not None:
            solves["round 2"] += 1
            strat = {**strat, **new}
        pr = np.asarray(strat[ref][j], np.float64)
        a = int(rng.choice(pr.size, p=pr / pr.sum()))
      state, rewards, _, _ = act(state, jnp.full(2, a, jnp.int32))
    won.append(float(rewards[seat]))
    by_hand.append(log.names[before:])
  dt = time.time() - t0

  total = Counter(log.names)
  print(f"{args.play} hands against the chump, p = {args.p[0]}, {args.root_iters} / {args.iters} "
        f"iterations, {dt:.0f} s ({1e3 * dt / args.play:.0f} ms per hand)")
  print(f"won {np.mean(won):+.3f} ± {1.96 * np.std(won) / len(won) ** 0.5:.3f} chips per hand")
  print(f"solves: {dict(solves)}, {sum(solves.values())} in total")
  for name, fns in (("CFR", ["_solve"]), ("CBV", ["_opponent_values"]),
                    ("game (deal, apply_action)", ["init_state", "apply_action"])):
    hands = [h for h, ns in enumerate(by_hand) for n in ns if n in fns]
    print(f"compiles of {name}: {sum(total[f] for f in fns)}, in hands {hands}")
  other = {k: v for k, v in total.items()
           if k not in ("_solve", "_opponent_values", "init_state", "apply_action")}
  print(f"other compiles: {sum(other.values())} {other}")
  last = max((h for h, ns in enumerate(by_hand) if ns), default=-1)
  print(f"last hand in which anything compiled: {last}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", choices=["chump", "perturbed"], default="chump")
  ap.add_argument("--p", type=float, nargs="+", default=None)
  ap.add_argument("--short-iters", type=int, default=10)
  ap.add_argument("--root-iters", type=int, default=1000)
  ap.add_argument("--iters", type=int, default=3000)
  ap.add_argument("--float32", action="store_true", help="solve in HUNL's precision")
  ap.add_argument("--no-full", action="store_true")
  ap.add_argument("--play", type=int, default=0, help="hands to play against the chump")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()
  args.p = args.p or ([0.1] if args.play else [0.0, 0.1, 0.5, 1.0])
  (play if args.play else reproduce)(args)


if __name__ == "__main__":
  main()
