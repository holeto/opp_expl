"""Local best response against an agent whose range is known only by sampling.

LBR (``slumbot/lbr.py``) needs the probability of the opponent's action for
every hand it could hold. The UNSAFE per-hand RNR agent (``rnr_resolving.py``)
re-solves only the hand it holds, so a hand's strategy exists only after a
solve with that hand. ``ParticleRange`` estimates the range with K sampled
agent hands (particles): each is re-solved exactly as the agent would solve
it, and weighted by the probability of the actions the agent actually took.
This is possible because the agent's play is a fixed function of (seat,
hand, history, board) (``seed_rule="state"``). The sampled range makes LBR
play worse than with the exact one, so it lowers LBR's lower bound further;
``scripts/policy_gradient/lbr_vs_agent.py`` measures that against the
blueprint, whose exact range is available.

**Oracles** give an agent's probabilities for one hand. ``RNROracle``
reproduces ``Resolver.probs`` for a per-hand state ``AgentState``: the current
solution's table ``{history: probs}`` is played where it covers the history,
otherwise a new solve is rooted there. Preflop tables depend only on (seat,
hand, history) and are cached on disk across hands and tasks.
``BlueprintOracle`` reads the network.

**Hypothetical queries.** LBR asks for the fold probability after each of
its candidate bets before it chooses. Those queries run on forks of the
particles' states; once LBR has acted, the fork of the chosen bet is kept (the
agent would make exactly that solve) and the others are dropped, so the
queries never change the strategy evaluated.
"""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field

import numpy as np

from ..cfr.cards import HAND_CARDS, HAND_INDEX, N_HANDS
from ..cfr.subgame import replay_betting
from .resolving import OpponentModel, _fold, compatible

_VISIBLE = (0, 3, 4, 5)


# ── Oracles ──────────────────────────────────────────────────────────────────


@dataclass
class AgentState:
  """One hand of the agent: what its play so far depends on."""

  seat: int
  cards: tuple
  table: dict | None = None             # the current solution's {history: probs}
  played: dict = field(default_factory=dict)

  def fork(self) -> AgentState:
    return AgentState(self.seat, self.cards, self.table, dict(self.played))


class RNROracle:
  """The (UNSAFE) per-hand RNR agent as a function of (state, history, board).

  ``resolver`` is a ``RNRResolver`` with ``seed_rule="state"`` and one fixed
  seed; its per-hand attributes are swapped in for each solve, so its jitted
  parts are built once and the board's sign matrix is shared by every hand.
  ``cache_dir`` holds preflop tables, one file per (seat, hand).
  """

  def __init__(self, resolver, cache_dir: str | None = None) -> None:
    self.r = resolver
    self.n_actions = resolver.bp.env.num_actions
    self.cache_dir = cache_dir
    if cache_dir:
      os.makedirs(cache_dir, exist_ok=True)
    self._cache: dict = {}
    self.stats = {"solves": 0, "cache_hits": 0, "seconds": 0.0}
    self.solve_log: list = []

  def new_state(self, seat: int, cards) -> AgentState:
    return AgentState(int(seat), tuple(sorted(int(c) for c in cards)))

  def new_hand(self) -> None:
    # The board's sign matrices are only reused within a hand.
    self.r._E = {}

  def _file(self, seat, cards) -> str | None:
    if not self.cache_dir:
      return None
    return os.path.join(self.cache_dir, f"seat{seat}_{cards[0]}-{cards[1]}.pkl")

  def _cached(self, seat, cards) -> dict:
    key = (seat, cards)
    if key not in self._cache:
      path, tables = self._file(seat, cards), {}
      if path and os.path.exists(path):
        with open(path, "rb") as f:
          tables = pickle.load(f)
      self._cache[key] = tables
    return self._cache[key]

  def _store(self, seat, cards, history, table) -> None:
    tables = self._cached(seat, cards)
    path = self._file(seat, cards)
    if path:
      # Another task may have added tables since we read the file.
      if os.path.exists(path):
        with open(path, "rb") as f:
          tables.update(pickle.load(f))
      tables[history] = table
      tmp = f"{path}.{os.getpid()}.tmp"
      with open(tmp, "wb") as f:
        pickle.dump(tables, f)
      os.replace(tmp, path)
    else:
      tables[history] = table

  def _solve(self, st: AgentState, history: tuple, board: list) -> dict:
    # The table of the solve the agent makes at `history`.
    if not board:
      table = self._cached(st.seat, st.cards).get(history)
      if table is not None:
        self.stats["cache_hits"] += 1
        return table
    r = self.r
    r.seat, r.cards, r.played = st.seat, st.cards, st.played
    r.solution, r.solves, r.log = None, [], []
    t0 = time.time()
    sol = r.solve(history, board)
    self.stats["solves"] += 1
    self.stats["seconds"] += time.time() - t0
    self.solve_log.append({k: sol.stats[k] for k in ("street", "leaves", "t_total")})
    table = {}
    for h, i in sol.node_of.items():
      p = np.asarray(sol.sigma[i], np.float64)[: self.n_actions]
      table[h] = p / p.sum()
    if not board:
      self._store(st.seat, st.cards, history, table)
    return table

  def probs(self, st: AgentState, history, board) -> np.ndarray:
    """The agent's env-atom probabilities after ``history``, as ``Resolver.probs`` gives them."""
    history = tuple(int(a) for a in history)
    if st.table is None or history not in st.table:
      st.table = self._solve(st, history, [int(c) for c in board])
    p = st.table[history]
    st.played[history] = p
    return p

  def batch(self, states: list, history, board) -> np.ndarray:
    return np.stack([self.probs(st, history, board) for st in states]) if states \
      else np.zeros((0, self.n_actions))


class BlueprintOracle:
  """The blueprint's probabilities for any of the agent's hands (cards sorted)."""

  def __init__(self, bp) -> None:
    self.model = OpponentModel(bp)
    self.n_actions = bp.env.num_actions
    self.stats = {"solves": 0, "cache_hits": 0, "seconds": 0.0}
    self.solve_log: list = []

  def new_state(self, seat: int, cards) -> AgentState:
    return AgentState(int(seat), tuple(sorted(int(c) for c in cards)))

  def new_hand(self) -> None:
    pass

  def all_hands(self, seat, history, board) -> np.ndarray:
    # (H, A) at the agent's decision after `history`: the opponent model
    # asked for the other seat, placeholder cards for the opponent.
    placeholder = [c for c in range(52) if c not in set(board)][:2]
    return self.model.probs([tuple(history)], placeholder, list(board), 1 - seat)[0]

  def probs(self, st: AgentState, history, board) -> np.ndarray:
    return self.all_hands(st.seat, history, board)[HAND_INDEX[st.cards[0], st.cards[1]]]

  def batch(self, states: list, history, board) -> np.ndarray:
    if not states:
      return np.zeros((0, self.n_actions))
    p = self.all_hands(states[0].seat, history, board)
    return p[[HAND_INDEX[s.cards[0], s.cards[1]] for s in states]]


# ── The particle range ───────────────────────────────────────────────────────


class ParticleRange:
  """LBR's opponent model from sampled agent hands (``belief`` and ``probs``).

  ``n_particles=None`` takes every hand that misses LBR's cards, once: the
  exact range, for checking the plumbing.
  """

  def __init__(self, oracle, rules, n_particles: int | None = 32, eps: float = 1e-3) -> None:
    self.oracle, self.rules = oracle, rules
    self.n, self.eps = n_particles, eps

  def new_hand(self, lbr_cards, agent_seat: int, rng: np.random.Generator) -> None:
    ok = np.flatnonzero(compatible(lbr_cards, []) > 0)
    hands = ok if self.n is None else rng.choice(ok, self.n, replace=True)
    self.hands = np.asarray(hands)
    self.states = [self.oracle.new_state(agent_seat, HAND_CARDS[h]) for h in self.hands]
    self.w = np.ones(len(self.hands))
    self.forks: dict = {}
    self.diag: list = []

  def _live(self) -> np.ndarray:
    return np.flatnonzero(self.w > self.eps * max(self.w.max(), 1e-300))

  def _board(self, board) -> None:
    # A board card a particle holds rules it out.
    if board:
      clash = np.isin(HAND_CARDS[self.hands], list(board)).any(1)
      self.w[clash] = 0.0

  def observe(self, history, atom: int, board) -> None:
    """The agent played ``atom`` after ``history``: reweight by each particle's probability."""
    self._board(board)
    live = self._live()
    # The node's alias, to count the action with any duplicate the tree struck.
    alias = replay_betting(self.rules, tuple(history) + (int(atom),))[len(history)][1]
    p = self.oracle.batch([self.states[k] for k in live], history, board)
    self.w[live] *= _fold(p, alias)[:, alias[int(atom)]]
    dead = np.setdiff1d(np.arange(len(self.w)), self._live())
    self.w[dead] = 0.0

  def lbr_acted(self, history, atom: int) -> None:
    """LBR played ``atom``: keep the forks of that bet, if it was queried."""
    path = tuple(int(a) for a in history) + (int(atom),)
    for k, st in self.forks.get(path, {}).items():
      self.states[k] = st
    self.forks = {}

  # ── The model interface of _LBR ──────────────────────────────────────────

  def belief(self, rules, history, our_cards, board, our_seat):
    """The agent's range at the end of ``history`` (LBR's cards and the board removed)."""
    self._board(board)
    r = np.zeros(N_HANDS)
    np.add.at(r, self.hands, self.w)
    r *= compatible(our_cards, board)
    w = self.w[self._live()]
    self.diag.append({"history": [int(a) for a in history], "live": int(len(w)),
                      "ess": float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300))})
    return r, []

  def probs(self, paths, our_cards, board, our_seat) -> np.ndarray:
    """``(len(paths), N_HANDS, A)`` at the agent's decision after each path, from forks.

    Hands without a live particle get uniform rows; their range weight is 0.
    """
    live = self._live()
    A = self.oracle.n_actions
    out = np.full((len(paths), N_HANDS, A), 1.0 / A)
    for q, path in enumerate(paths):
      path = tuple(int(a) for a in path)
      forks = {k: self.states[k].fork() for k in live}
      p = self.oracle.batch([forks[k] for k in live], path, board)
      # Several particles can hold one hand; they share its strategy.
      out[q, self.hands[live]] = p
      self.forks[path] = forks
    return out
