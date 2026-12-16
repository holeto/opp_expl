"""The full-range RNR agent as an exactly known opponent, for a best response against it.

A depth-limited best response (DLBR: ``resolving.Resolver`` with an opponent
model) needs the agent's action probabilities for every hand it could hold, at
every agent decision of the exploiter's subgame. The full-range agent
(``rnr_full.FullRNRResolver``) gives them directly: each of its solves holds
its strategy for all 1326 hands. Its range is the product of the rows it
played, so no sampling is needed (unlike ``particle_lbr`` for the UNSAFE
per-hand agent).

**The agent's decision rule, replayed on hypothetical paths.** At its decision
``n`` the agent plays the rows of the solution in force if they cover ``n``,
and otherwise re-solves rooted at ``n``. Which solution is in force depends
only on the path, so ``FullRNROracle.rows_at`` walks the path from the start of
the hand and solves wherever the agent would. Solves are memoised by history
for the hand: the solve the exploiter's model used is the one the agent then
plays, so the model is the agent's play exactly, also on the GPU, where two
runs of a solve are not bit-identical. A solve depends on the path through
our range, the history, the board and, unless ``alt_kind="cbv"``, our previous
solve. The range comes from ``agent.rows``, which the walk fills along each
path in the form ``FullRNRResolver.probs`` gives it; the previous solve is the
one in force before the node, which the walk passes on.

**Deep nodes.** The exploiter's depth-4 subgame contains agent decisions two
moves below its own (raise, re-raise, re-raise). When the solve in force does
not cover one, the agent would re-solve there, and there can be dozens of
such raise-war nodes. ``AgentModel`` solves such a node exactly only if the
agent reaches it with at least ``min_mass`` of its range under the
exploiter's belief, which is known before solving (the agent's own
probabilities on the way). Below that it plays the blueprint there and below,
the same stand-in as the exploiter's leaf rollouts; the error is at most that
mass times the stakes. The agent's first response to each exploiter action
has its full mass, so it is always exact.
"""

from __future__ import annotations

import time

import numpy as np

from ..cfr.cards import HAND_INDEX, N_HANDS
from ..cfr.subgame import replay_betting
from .resolving import OpponentModel, _fold, compatible


class FullRNROracle:
  """One hand of the full-range RNR agent, queried on any path of the hand.

  ``agent`` is a ``FullRNRResolver``. ``play_probs`` is what the agent plays at
  a real decision; ``rows_at`` its strategy for every hand at any decision,
  real or hypothetical, solving where the agent would.
  """

  def __init__(self, agent) -> None:
    self.agent = agent
    self.rules = agent.rules
    self.n_actions = agent.bp.env.num_actions
    self.stats = {"solves": 0, "cached_solves": 0, "seconds": 0.0}
    self.new_hand(0, (0, 1))

  def new_hand(self, seat: int, cards) -> None:
    self.agent.new_hand(seat, tuple(sorted(int(c) for c in cards)))
    if self.agent.model is not None:
      self.agent.model.new_hand()
    self.seat = int(seat)
    self._solves: dict = {}      # history -> solve rooted there
    self._rows: dict = {}        # history -> (H, A) rows the agent plays there
    self._in_force: dict = {}    # history -> the solve whose rows it plays
    self.solve_log: dict = {}    # history -> stats of the solve rooted there

  def _street(self, history) -> int:
    return int(replay_betting(self.rules, history)[-1][0].street)

  def solve_at(self, history, board, parent=None):
    # The agent's solve rooted at `history`, memoised for the hand. `parent` is
    # the solve in force before it, which the path determines.
    if history not in self._solves:
      t0 = time.time()
      sol = self.agent.solve(history, board, parent)
      self.stats["seconds"] += time.time() - t0
      self.stats["solves"] += 1
      self.stats["cached_solves"] += bool(sol["stats"].get("cached"))
      self._solves[history] = sol
      self.solve_log[history] = dict(sol["stats"], real=False)
    return self._solves[history]

  def _set_rows(self, history, sol) -> np.ndarray:
    # The rows the agent plays at `history`, as FullRNRResolver.probs keeps
    # them, so that later solves see the same range as in play.
    rows = np.asarray(sol["rows"][history], np.float64)[:, : self.n_actions]
    rows = rows / np.maximum(rows.sum(-1, keepdims=True), 1e-300)
    self._rows[history] = rows
    self.agent.rows[history] = rows
    return rows

  def agent_nodes(self, history) -> list:
    """Prefixes of ``history`` (``history`` included) at which the agent acts."""
    states = replay_betting(self.rules, history)
    return [tuple(history[:j]) for j, (bs, _) in enumerate(states)
            if not bool(bs.done) and int(bs.cur_player) == self.seat]

  def rows_at(self, history, board) -> np.ndarray:
    """``(H, A)`` the agent's strategy at its decision ``history``, every hand."""
    history = tuple(int(a) for a in history)
    if history in self._rows:
      return self._rows[history]
    street = self._street(history)
    # The solve in force after each of the agent's decisions on the path.
    sol = None
    for node in self.agent_nodes(history):
      if node in self._rows:
        sol = self._in_force[node]
        continue
      if sol is None or node not in sol["rows"]:
        if self._street(node) != street:
          raise AssertionError(f"no solve in force at the past decision {node}")
        sol = self.solve_at(node, board, sol)
      self._set_rows(node, sol)
      self._in_force[node] = sol
    return self._rows[history]

  def play_probs(self, history, board) -> np.ndarray:
    """The agent's env-atom probabilities at its real decision ``history``."""
    history = tuple(int(a) for a in history)
    rows = self.rows_at(history, board)
    # A solve rooted here is one the agent makes in play.
    if self._in_force[history] is self._solves.get(history):
      self.solve_log[history]["real"] = True
    p = rows[HAND_INDEX[self.agent.cards[0], self.agent.cards[1]]]
    return p / p.sum()


class AgentModel:
  """The agent as the exploiter's opponent model (``probs``, ``belief``).

  ``probs`` is exact wherever the agent reaches a node with at least
  ``min_mass`` of its range under the exploiter's last ``belief``, and the
  blueprint below such a node otherwise. ``approx`` collects, per exploiter
  solve, the number of approximated nodes and the agent's mass at the first
  approximated node of each line (``roots``), which bounds the mass of every
  node below it.
  """

  def __init__(self, oracle: FullRNROracle, bp, min_mass: float = 0.01) -> None:
    self.oracle, self.min_mass = oracle, float(min_mass)
    self.blueprint = OpponentModel(bp)
    self.rules = oracle.rules
    self._root = None
    self.approx: list = []

  def belief(self, rules, history, our_cards, board, our_seat) -> tuple[np.ndarray, list]:
    """``r_o(h)``: compatibility times the agent's played rows along ``history``."""
    history = tuple(int(a) for a in history)
    states = replay_betting(rules, history)
    r = compatible(our_cards, board)
    for j, (bs, alias) in enumerate(states[:-1]):
      if int(bs.cur_player) != our_seat:
        p = self.oracle.rows_at(history[:j], board)
        r = r * _fold(p, alias)[:, alias[int(history[j])]]
    if r.sum() <= 0:
      raise AssertionError(f"the agent cannot have reached {history}")
    self._root, self._belief = history, r
    self.approx.append({"history": list(history), "nodes": 0, "roots": {}})
    return r, []

  def probs(self, paths, our_cards, board, our_seat) -> np.ndarray:
    """``(len(paths), H, A)`` the agent's env-atom probabilities after each path."""
    out = np.zeros((len(paths), N_HANDS, self.oracle.n_actions))
    z = self._belief.sum()
    approx = self.approx[-1]
    blue = {}
    for k, path in enumerate(paths):
      path = tuple(int(a) for a in path)
      if path[: len(self._root)] != self._root:
        raise AssertionError(f"{path} is not below the solve's root {self._root}")
      # Walk the agent's decisions below the root: exact while the agent's
      # mass stays above min_mass, the blueprint from the first one below.
      states = replay_betting(self.rules, path)
      r, exact = self._belief, True
      for j in range(len(self._root), len(path) + 1):
        bs, alias = states[j]
        if bool(bs.done) or int(bs.cur_player) == our_seat:
          continue
        node = path[:j]
        mass = float(r.sum() / z)
        if mass < self.min_mass:
          exact = False
          approx["nodes"] += 1
          approx["roots"][node] = mass
          break
        p = self.oracle.rows_at(node, board)
        if j < len(path):
          r = r * _fold(p, alias)[:, alias[int(path[j])]]
      if exact:
        out[k] = self.oracle.rows_at(path, board)
      else:
        blue[k] = path
    if blue:
      p = self.blueprint.probs(list(blue.values()), our_cards, board, our_seat)
      for q, k in enumerate(blue):
        out[k] = p[q]
    return out
