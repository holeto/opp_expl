"""Leaf rollouts against Slumbot, its moves taken from the C++ library.

``SlumbotRollouts`` has the interface of ``resolving.LeafRollouts``
(``values``), so a ``Resolver`` given it and a ``SlumbotModel`` re-solves
against Slumbot. The deal is ``LeafRollouts``'s: the opponent's hand ``h``
from the leaf's reach, the unknown board cards from the rest of the deck, the
same common random numbers.

**Slumbot's translation type is drawn from its posterior.** At a leaf, Slumbot
has already acted, and its actions say something about ``u``. Given the
sampled ``h``, a world ``w`` of the leaf history (``model.py``) is drawn with
probability ∝ ``|w| L_w(h)``, then ``u`` uniformly inside it. The posterior is
flat inside a world, and our bets after the leaf add translations that split
the world further; a uniform ``u`` inside it resolves them with the right
probabilities. The game then continues from the world's exact slumbot.com
string, so Slumbot sees the chips it bet itself.

**The loop is half JAX, half C++.** Each env step evaluates our seat (the
blueprint biased by ``t``) for every game in one jitted call. The C++ library
(``native.NativeRollouts``, all CPUs) then asks Slumbot where it is to act and
keeps every game's action string and chips, and another jitted call applies the
atoms. The library maps tokens and atoms as the model's ``our_token`` and
``slumbot_atom`` do, so rollouts and beliefs read the env the same way.

**What a game pays.** Slumbot's bets are rounded to our bins in the env, so
the env's chips are not the chips of the hand. By default a game pays the env's
payoff, which is right when the env is the game being played
(``resolve_vs_slumbot.py``). With ``real_chips`` it pays what the hand pays on
slumbot.com, from Slumbot's chip tracker (divided by the scale): the fold or
showdown there, when Slumbot's string ends. A game stops at that point even if
the env hand would go on, which it does when Slumbot's whole stack is in but
the rounded env stacks are not (*all-in drift*). If the env hand ends first,
the showdown is scored on the chips of the string so far. The blueprint in our
seat still sees the env's rounded state.
"""

from __future__ import annotations

import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...cfr.cards import HAND_CARDS
from ...envs import betting
from ...envs.hunl_holdem import hand_rank7
from ...policy import policy_probs, sample_atom
from ..blueprint import PLURIBUS_FACTOR, bias_multipliers, transform_policy
from ..resolving import LeafRollouts, _fill_board, make_deal, make_pair_deal
from ..tree_policy import pad_paths, where_b
from . import native
from .model import SlumbotModel, _measure


def _points(ivs, frac: np.ndarray) -> np.ndarray:
  # The points at the fractions `frac` of the measure of the intervals `ivs`.
  # In float64 and clamped into their interval: a float32 `frac` (a JAX uniform)
  # made this arithmetic float32, whose rounding put the point just outside,
  # in a cell where Slumbot's past actions are off its tree.
  target, acc = np.asarray(frac, np.float64) * _measure(ivs), 0.0
  out = np.full(target.shape, np.nextafter(ivs[-1][1], ivs[-1][0]))
  todo = np.ones(target.shape, bool)
  for lo, hi in ivs:
    here = todo & (acc + (hi - lo) > target)
    out[here] = np.minimum(np.maximum(lo + (target[here] - acc), lo), np.nextafter(hi, lo))
    todo &= ~here
    acc += hi - lo
  return out


def _sample_first_axis(wts: np.ndarray, u: np.ndarray) -> np.ndarray:
  # policy.sample_atom along axis 0 in float64: for each column of the
  # unnormalised (K, G) weights, the row drawn by its uniform. A row of
  # weight 0 is never drawn, even when u is exactly 0.
  cum = np.cumsum(wts, 0)
  k = (cum <= u * cum[-1]).sum(0)
  last = len(wts) - 1 - np.argmax(wts[::-1] > 0, 0)
  return np.minimum(k, last)


class _Deal(NamedTuple):
  # A chunk's dealt games, which every continuation replays.
  s: object            # env states at the leaf
  h: np.ndarray        # (B,) Slumbot's hand
  ours: np.ndarray     # (B, 2) our cards
  game_keys: object
  live: np.ndarray     # (B,) False for padding and for leaves no world reaches
  u: np.ndarray        # (B,) Slumbot's translation type
  strings: list        # Slumbot's action strings of the worlds ...
  world: np.ndarray    # ... and the world of each game


class SlumbotRollouts(LeafRollouts):
  """Rollouts valuing ``chunk`` leaves × ``n_games`` per call against Slumbot."""

  def __init__(self, bp, model: SlumbotModel, n_games: int = 128, chunk: int = 32,
               factor: float = PLURIBUS_FACTOR, real_chips: bool = False) -> None:
    self.bp, self.model, self.n_games, self.chunk = bp, model, n_games, chunk
    self.factor, self.real_chips = factor, real_chips
    self.games = native.NativeRollouts(model.lib)
    env = bp.env
    rules = env.rules
    mult = bias_multipliers(env.num_actions, factor)
    deal = make_deal(env, chunk, n_games)
    game = jnp.tile(jnp.arange(n_games), chunk)
    obs_key = jax.random.PRNGKey(0)
    L = env.max_length
    n_act = env.num_actions
    infoset_b = jax.vmap(env.information_set, in_axes=(0, 0, None))
    legal_b = jax.vmap(env.legal_actions)
    apply_b = jax.vmap(env.apply_action)

    @jax.jit
    def start(key, paths, q, ours, board, n_known, our_seat):
      # The deal, plus per-game uniforms for the actions (as in play_out), the
      # world and the translation type inside it.
      s, h, keys = deal(key, paths, q, ours, board, n_known, our_seat)
      fold = lambda i: jax.vmap(lambda k: jax.random.fold_in(k, i))(keys)[game]
      uni = lambda i: jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, i)))(keys)[game]
      return s, h, fold(2), uni(3), uni(4)

    @jax.jit
    def observe(s, game_keys, t):
      # For the player to act in each game: our biased-blueprint atom (used
      # only where that is us), env legality, every atom's street total and
      # the step's uniform.
      cur = s.cur_player
      live = ~s.done & (s.step < L)
      legal = legal_b(s, cur)
      probs = policy_probs(bp.eval_fn(bp.params, infoset_b(s, cur, obs_key)), legal)
      probs = transform_policy(probs, legal, t, mult)
      u = jax.vmap(lambda k, i: jax.random.uniform(jax.random.fold_in(k, i)))(game_keys, s.step)
      atom = sample_atom(probs, u)
      bs = jax.vmap(env._to_betting)(s)
      added = jax.vmap(lambda b: jax.vmap(lambda a: betting.chips_added(rules, b, a))(
        jnp.arange(n_act)))(bs)
      own = jnp.take_along_axis(bs.committed_street, cur[:, None], -1)
      totals = own + added
      return cur, live, atom, legal, totals, bs.committed_street.max(-1), u

    @jax.jit
    def apply(s, pay, atoms, live):
      new_s, rewards, _, _ = apply_b(s, jnp.stack([atoms, atoms], -1).astype(jnp.int32))
      return where_b(live, new_s, s), pay + jnp.where(live, rewards[:, 0], 0.0)

    @jax.jit
    def showdown_sign(ours, opp_cards, boards):
      # +1 if our hand wins each game's showdown, -1 if it loses, 0 on a tie.
      rank = jax.vmap(lambda hole, b: hand_rank7(jnp.concatenate([hole, b])))
      ours_b = jnp.broadcast_to(ours, opp_cards.shape)
      return jnp.sign(rank(ours_b, boards) - rank(opp_cards, boards))

    pair_deal = make_pair_deal(env, chunk, n_games, row_keys=True)

    @jax.jit
    def start_pair(keys, paths, q, w, board, n_known, our_seat):
      # As `start`, with our hand drawn from w and one key per row (values_pairs).
      s, h, ours, keys_g = pair_deal(keys, paths, q, w, board, n_known, our_seat)
      fold = lambda i: jax.vmap(lambda k: jax.random.fold_in(k, i))(keys_g)
      uni = lambda i: jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, i)))(keys_g)
      return s, h, ours, fold(2), uni(3), uni(4)

    self._start, self._observe, self._apply = start, observe, apply
    self._start_pair = start_pair
    self._showdown_sign = showdown_sign
    # When a list, each chunk appends (leaf paths, h, Slumbot's first atom per
    # game or -1), for validation.
    self.record = None
    # When a list, each chunk appends (env pay, real pay, scored from real
    # chips, env and real chips agree at a shared end), for validation.
    self.record_pay = None
    # When a list, every refusal appends how its game got there, for diagnosis.
    self.refusal_log = None
    # refused: (string, status) of the first refusals, for diagnosis.
    # string_ended: games stopped because Slumbot's string ended while the env
    # hand went on; env_ended: env hands that ended before Slumbot's string.
    self.stats = {"games": 0, "slumbot_actions": 0, "refusals": 0, "refused": [], "desync": 0,
                  "dead_leaves": 0, "string_ended": 0, "env_ended": 0,
                  "raise_clamped": 0, "seconds_slumbot": 0.0, "seconds_total": 0.0,
                  "slumbot_cached": 0}

  def resized(self, n_games: int, chunk: int) -> SlumbotRollouts:
    """These rollouts with ``n_games`` per leaf and ``chunk`` leaves per call.

    They take a board longer than the leaf's street, as AIVAT's boards valued
    by rollouts need: the deal fixes the extra cards, Slumbot's moves read
    each game's full board, and the model cuts the board to the street of
    every query, so the leaf's worlds do not depend on the extra cards. The
    model is shared, so its caches serve both.
    """
    return SlumbotRollouts(self.bp, self.model, n_games, chunk, self.factor, self.real_chips)

  def _deal(self, start, ours, our_seat, leaf_paths, board, n_rows: int) -> _Deal:
    # Draws Slumbot's world and translation type in every game from the
    # posterior over the leaf's worlds given its hand, and hands the games to
    # the library. Rows past n_rows are padding and are not played. Neither are
    # leaves behind an atom Slumbot never plays, which no world reaches (AIVAT
    # asks for such leaves, with weight 0). Both are worth 0.
    s, h, game_keys, u_world, u_type = start
    h, u_world, u_type, boards = map(np.asarray, jax.device_get((h, u_world, u_type, s.board)))
    seat, n, fixed = int(our_seat), self.n_games, self.model.u is not None
    bkey = tuple(int(c) for c in board)
    world, u, worlds = np.full(len(h), -1), np.zeros(len(h)), []
    rows_of: dict = {}
    for c, path in enumerate(leaf_paths[:n_rows]):
      rows_of.setdefault(tuple(int(a) for a in path), []).append(c)
    for path, rows in rows_of.items():
      ws = self.model._walk(path, bkey, seat)
      if not ws:
        self.stats["dead_leaves"] += len(rows)
        continue
      g = (np.array(rows)[:, None] * n + np.arange(n)).ravel()
      mass = np.array([1.0 if fixed else _measure(w.ivs) for w in ws])
      wts = mass[:, None] * np.stack([w.lik[h[g]] for w in ws])
      # A hand no world explains has reach 0, so it is never dealt; guard anyway.
      wts[:, wts.sum(0) <= 0] = mass[:, None]
      k = _sample_first_axis(wts, u_world[g])
      world[g] = len(worlds) + k
      for i, w in enumerate(ws):
        mine = g[k == i]
        u[mine] = self.model.u if fixed else _points(w.ivs, u_type[mine])
      worlds += [(w.actions, w.game) for w in ws]
    cards = HAND_CARDS[h]
    ours = np.broadcast_to(np.asarray(ours), cards.shape)
    sign = np.zeros(len(h))
    if self.real_chips:
      sign = np.asarray(self._showdown_sign(jnp.asarray(ours, jnp.int32),
                                            jnp.asarray(cards, jnp.int32), s.board))
    self.games.deal(seat, self.model.scale, self.real_chips, worlds, world, boards, cards, u, sign)
    return _Deal(s, h, ours, game_keys, world >= 0, u, [a for a, _ in worlds], world)

  def _chunk(self, key, paths, q, ours, full, n_known, our_seat, t, leaf_paths, board):
    t0 = time.time()
    deal = self._deal(self._start(key, paths, q, ours, full, n_known, our_seat), ours, our_seat,
                      leaf_paths, board, self.chunk)
    return self._play(deal, int(our_seat), t, leaf_paths, t0)

  def values_pairs(self, tree, rows, board, our_seat, row_seeds, t_list):
    """Mean chips to us per (row, our continuation), both hands drawn per row.

    ``rows`` is ``[(leaf position, q, w)]``: Slumbot's hand from ``q``, ours
    from ``w`` among the hands missing it (``make_pair_deal``). For the
    full-range re-solve's leaves against the model (``rnr_full.py``). Every row
    has its own seed (``row_seeds``), shared by its continuations, so a row's
    values depend only on the row. Returns ``(len(rows), len(t_list))`` and the
    truncated fraction.
    """
    leaves = list(tree.leaves)
    out = np.zeros((len(rows), len(t_list)))
    if not rows:
      return out, 0.0
    leaf_paths = [tree.terminals[leaves[i]].path for i, _, _ in rows]
    paths = pad_paths(leaf_paths, 8)
    q = np.stack([r[1] for r in rows]).astype(np.float32)
    w = np.stack([r[2] for r in rows]).astype(np.float32)
    full = jnp.asarray(_fill_board([], board))
    trunc = []
    for lo in range(0, len(rows), self.chunk):
      t0 = time.time()
      n = min(self.chunk, len(rows) - lo)
      idx = np.r_[np.arange(lo, lo + n), np.full(self.chunk - n, lo)]
      seeds = np.asarray(row_seeds, np.int64)[idx] % 2**31
      keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(seeds, jnp.int32))
      s, h, ours, *rest = self._start_pair(
        keys, jnp.asarray(paths[idx]), jnp.asarray(q[idx]), jnp.asarray(w[idx]), full,
        jnp.int32(len(board)), jnp.int32(our_seat))
      chunk_paths = [leaf_paths[i] for i in idx]
      deal = self._deal((s, h, *rest), HAND_CARDS[np.asarray(ours)], our_seat, chunk_paths, board,
                        n)
      # The continuations replay the same deals, translation types and uniforms.
      for k, tt in enumerate(t_list):
        mean, tr = self._play(deal, our_seat, jnp.int32(tt), chunk_paths, t0)
        out[lo: lo + n, k] = mean[:n]
        trunc.append(tr)
        t0 = time.time()
    return out, float(np.mean(trunc))

  def _play(self, deal: _Deal, seat: int, t, leaf_paths, t0):
    # Plays the dealt games to the end with our continuation t. Returns the
    # mean chips to us per row and the fraction of games cut off unfinished.
    s, pay = deal.s, jnp.zeros(len(deal.h))
    before = self.games.counts.copy()
    first = np.full(len(deal.h), -1)
    t_slumbot = 0.0
    self.games.start()
    while True:
      cur, live, atoms, legal, totals, smax, u_step = jax.device_get(
        self._observe(s, deal.game_keys, t))
      t1 = time.time()
      atoms, live, status = self.games.step(cur, live, legal, totals, smax, u_step, atoms)
      t_slumbot += time.time() - t1
      if not live.any():
        break
      if self.record is not None:
        first = np.where(live & (cur != seat) & (first < 0), atoms, first)
      for g in np.flatnonzero(status):
        self._log_refusal(deal, s, int(g), int(status[g]), seat, int(t), leaf_paths)
      s, pay = self._apply(s, pay, jnp.asarray(atoms), jnp.asarray(live))

    env = self.bp.env
    pay, env_done, committed = jax.device_get((pay, s.done, s.committed))
    pay = np.asarray(pay, np.float64) * env.starting_stack * (1.0 if seat == 0 else -1.0)
    real, flags, real_committed = self.games.result(env_done)
    scored, env_first = flags & native.GAME_SCORED > 0, flags & native.GAME_ENV_FIRST > 0
    if self.real_chips:
      scale = self.model.scale
      if self.record_pay is not None:
        agree = (deal.live & (flags & native.GAME_OVER > 0) & env_done
                 & (real_committed == committed.astype(int) * scale).all(1))
        self.record_pay.append((pay.copy(), real / scale, scored, agree))
      pay = np.where(scored & (flags & native.GAME_BROKEN == 0), real / scale, pay)
    if self.record is not None:
      self.record.append((list(leaf_paths), deal.h, first))

    st, d = self.stats, self.games.counts - before
    for key, v in zip(("slumbot_actions", "slumbot_cached", "refusals", "raise_clamped", "desync"),
                      d):
      st[key] += int(v)
    st["games"] += int(deal.live.sum())
    st["env_ended"] += int(env_first.sum())
    st["string_ended"] += int((scored & ~env_first & ~env_done).sum())
    st["seconds_slumbot"] += t_slumbot
    st["seconds_total"] += time.time() - t0
    trunc = (~env_done & ~scored)[deal.live]
    return pay.reshape(self.chunk, self.n_games).mean(1), float(trunc.mean()) if trunc.size else 0.0

  def _log_refusal(self, deal: _Deal, s, g: int, status: int, seat: int, t: int, leaf_paths):
    # s: the env states the refused query was asked in.
    string, committed = self.games.refusal(g)
    if len(self.stats["refused"]) < 20:
      self.stats["refused"].append((string, status))
    if self.refusal_log is None:
      return
    leaf_string, step = deal.strings[deal.world[g]], int(s.step[g])
    self.refusal_log.append({
      "status": native.STATUS_NAMES.get(status, status), "string": string,
      "leaf_string": leaf_string, "rollout_tokens": string[len(leaf_string):],
      "leaf_path": [int(a) for a in leaf_paths[g // self.n_games]],
      "env_history": [int(a) for a in s.action_history[g][:step]],
      "env_committed": [float(c) for c in s.committed[g]], "real_committed": committed,
      "board": [int(c) for c in s.board[g]],
      "slumbot_cards": [int(c) for c in HAND_CARDS[deal.h[g]]],
      "our_cards": [int(c) for c in deal.ours[g]], "our_seat": seat, "u": float(deal.u[g]),
      "continuation": t, "game": int(g % self.n_games)})
