"""Full-range (joint, safe) RNR re-solving in HUNL against Slumbot's model.

Every solve covers **all** of our hands (``oppex.cfr.rnr_range_cfr``): ``p`` times
the game against Slumbot's exact model (``SlumbotModel``, its belief and
per-hand probabilities) plus ``1 − p`` times the Resolve gadget against a free
opponent (variant B, ``notes/rnr_resolve_derivation.md``). It replaces the
UNSAFE per-hand agent (``rnr_resolving.py``), whose solves fixed our other hands.

**Leaves** are bucket-pair tables (``leaves.BucketedValues``) with buckets that
depend only on (hand, board) (``notes/bucketing.md``): K equal-count quantiles
of equity against a random hand (``leaf_values.bucket_hands`` preflop, the row
sums of ``equity.board_sign_matrix`` after). Both hands are drawn uniformly in
their buckets, except Slumbot's, drawn by its reach at the leaf, which is a
function of the leaf's history and the real strings, not of the solve:

* free: both seats play the blueprint biased by their continuation, all 4×4
  pairs, ``free_games`` per (leaf, bucket pair, continuation pair);
* known: our continuation against Slumbot (``SlumbotRollouts.values_pairs``,
  real chips), ``known_games`` per (leaf, bucket pair, continuation).

**Caching.** A leaf table is a function of (kind, leaf history, board, real
strings), and rollout keys are fixed by the resolver's seed, so cached and
fresh tables are identical: tables are kept for the hand (overlapping
subgames share leaves) and preflop ones on disk. A preflop solve depends only on
(seat, history, real strings), because our range and the alternative values
there are themselves functions of the public history, so the whole solve is
cached on disk and reused in every later hand.

**p = 0 and p = 1** build only the branch with weight > 0: at p = 0 no model
belief, model reach or known leaf tables; at p = 1 no free leaf tables and no
alternative values (the gate is closed). The solver skips the other traversal
(``rnr_range_cfr``), and our strategy is the same as with both branches built.

**Simplifications of this first version** (for the speed measurements):
- **alt** (``alt_kind="cbv"``, the default) is the opponent's per-unit best
  response against our range playing the blueprint (continuation 0 at leaves)
  in the new subgame, not against our previous solve. ``alt_kind="prof_cf"``
  instead values the previous solve's average profile below the leaf that the
  new root lies under, per card (``_prof_cf``,
  ``notes/subgame_cfv_options.md``): our average continuation against the free
  opponent's iteration-only average one, conditioned per opponent hand on its
  actions since the leaf, from one rollout batch at the new root. It is the
  value of one opponent strategy against what we played, so it cannot exceed
  the CBV against it, up to rollout noise. Where there is no previous solve
  (our first solve of the hand) it falls back to the CBV against the
  blueprint.
  ``alt_kind="cbv_prev"`` is the CBV against what our previous solve plays in
  the new subgame (``rnr_range_cfr.continued_strategy``): its rows where it
  covers a node, else its mix of biased blueprints below the leaf we reached.
  It meets DeepStack's two conditions: we can achieve it by playing on, and
  it gives the opponent no more than it had (the CBV at the blueprint meets
  only the first). Our first decision in seat 1 has no previous solve; the
  opponent is offered each hand's value at the start of the hand, from one
  solve of seat 1 rooted there. ``alt_kind="cbv_min"`` takes the smaller of
  ``cbv`` and ``cbv_prev`` per hand, which no single strategy of ours need
  achieve. Leduc comparison: ``scripts/rnr_leduc_alt.py``.
- **Terminals of the known branch pay tree chips**, not Slumbot's real chips
  (the leaves do pay real chips).
- **No AIVAT yet.** With ``SlumbotResolvingAgent.solves_dir`` set
  (``play_slumbot.py --save-solves``), the played solves are saved per hand,
  restricted to our hand and Slumbot's (``offline_aivat.save_hand_solves``), so
  that AIVAT can be computed after play.
"""

from __future__ import annotations

import errno
import os
import pickle
import socket
import time
import zlib
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from ..cfr import rnr_range_cfr as RR
from ..cfr.cards import HAND_INDEX, MASK_NP, N_HANDS
from ..cfr.equity import board_sign_matrix
from ..cfr.exploit import best_response
from ..cfr.leaves import BucketedValues, Leaves
from ..cfr.solver import _traverse
from ..cfr.subgame import build_subgame, replay_betting
from .blueprint import N_TRANSFORMS, PLURIBUS_FACTOR, bias_multipliers
from .leaf_values import bucket_hands
from .resolving import FreeLeafRollouts, OpponentModel, _fold, compatible, subgame_reach


# ── Shared cache files ───────────────────────────────────────────────────────


def _read_cache(path, tries: int = 5):
  # The pickled object at `path`, or None if there is none. Other processes
  # replace these files, and on a network file system a file being replaced can
  # be missing for a moment, so a file that vanishes before it is read is tried
  # again.
  for _ in range(tries):
    if not os.path.exists(path):
      return None
    try:
      with open(path, "rb") as f:
        return pickle.load(f)
    except OSError as e:
      if e.errno not in (errno.ENOENT, errno.ESTALE):
        raise
      time.sleep(0.2)
  return None


def _write_cache(path, obj) -> None:
  # Written aside and moved, so no reader sees a partial file. The host is in
  # the name because processes on two nodes can have the same pid.
  tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
  with open(tmp, "wb") as f:
    pickle.dump(obj, f)
  os.replace(tmp, path)

T = N_TRANSFORMS


def _seed(*parts) -> int:
  return int(np.random.SeedSequence([int(x) % 2**63 for x in parts]).generate_state(1)[0] >> 1)


def board_buckets(E: np.ndarray, board, k: int) -> np.ndarray:
  """``(N_HANDS,)`` buckets by equity against a random hand on ``board``.

  Equal-count quantiles of the row sums of ``E`` over the hands that miss the
  board (``notes/bucketing.md``); hands holding a board card get bucket 0, and
  have no reach anyway.
  """
  live = compatible([], board) > 0
  score = E.sum(1)
  idx = np.flatnonzero(live)
  order = idx[np.argsort(score[idx], kind="stable")]
  out = np.zeros(N_HANDS, np.int32)
  out[order] = (np.arange(len(order)) * k) // max(len(order), 1)
  return out


# The gadget's alternative values (see the module docstring).
ALT_KINDS = ("cbv", "prof_cf", "cbv_prev", "cbv_min")


class FullRNRResolver:
  """Re-solving player for one seat: ``probs(history, board, n_actions)`` as ``Resolver``."""

  def __init__(self, bp, ev, p: float, model=None, rollouts=None, n_buckets: int = 8,
               free_games: int = 8, known_games: int = 16, iters: int = 500,
               depth: int | None = 4, seed: int = 0, factor: float = PLURIBUS_FACTOR,
               cache_dir: str | None = None, solve_cache: bool = True,
               leaf_cache: bool = True, games_per_call: int = 16384, alt_kind: str = "cbv",
               **_ignored) -> None:
    """``games_per_call`` sizes the rollouts' batches (the known ones take
    ``games_per_call // known_games`` rows). On an H200, 16384 is faster than
    4096 for both kinds (``results/2026-12-03_rnr_cpp_rollouts_h200``). The size
    changes the network's rounding and so, rarely, an action."""
    self.bp, self.ev = bp, np.asarray(ev, np.float64)
    self.rules = bp.env.rules
    self.p, self.K, self.iters, self.depth, self.seed = float(p), int(n_buckets), iters, depth, seed
    self.model, self.rollouts = model, rollouts
    self.known_games = known_games
    if alt_kind not in ALT_KINDS:
      raise ValueError(f"unknown alt_kind {alt_kind!r}")
    self.alt_kind = alt_kind
    self._mult = np.asarray(bias_multipliers(bp.env.num_actions, factor), np.float64)
    self.free = FreeLeafRollouts(bp, free_games, chunk=max(32, games_per_call // free_games),
                                 factor=factor)
    self.bp_model = OpponentModel(bp)
    self.solve_cache, self.leaf_cache = solve_cache, leaf_cache
    self.cache_dir = cache_dir
    if cache_dir:
      os.makedirs(cache_dir, exist_ok=True)
    self._disk_leaves: dict = {}
    self._pre_buckets = bucket_hands(self.ev, self.K).astype(np.int32)
    # The opponent's values at the start of the hand when we sit in seat 1.
    # Computed before any hand: the model would condition on its real actions.
    self._start_alt = None
    if alt_kind in ("cbv_prev", "cbv_min") and self.p < 1.0:
      self.new_hand(1, (0, 1))
      self._start_alt = self._start_values()
    self.new_hand(0, (0, 1))

  def new_hand(self, seat: int, hole) -> None:
    self.seat, self.cards = int(seat), tuple(int(c) for c in hole)
    self.solution = None
    self.rows: dict = {}        # history -> (H, A) our full-range strategy played there
    self._E: dict = {}
    self._mem_leaves: dict = {}
    # The solves played in this hand, saved after it with --save-solves.
    self.solves: list = []
    self.log: list = []

  # ── Pieces ───────────────────────────────────────────────────────────────

  def _real_key(self, history) -> tuple:
    # The real strings the model conditions on, for the part of `history` they cover.
    m = self.model
    # No model at p = 0, and no real strings outside play against Slumbot.
    if m is None or not hasattr(m, "_real_path"):
      return ()
    n = min(len(m._real_path), len(history))
    return tuple(m._real_strings[:n]) if tuple(m._real_path[:n]) == tuple(history[:n]) else ()

  def _E_matrix(self, board) -> np.ndarray:
    key = tuple(board)
    if key not in self._E:
      self._E[key] = self.ev if not key else board_sign_matrix(list(key))
    return self._E[key]

  def _buckets(self, board, E) -> np.ndarray:
    return self._pre_buckets if not board else board_buckets(E, board, self.K)

  def _r_ours(self, history, board) -> np.ndarray:
    # Our range at the end of `history`: our played full-range strategies.
    states = replay_betting(self.rules, history)
    r = compatible([], board)
    for j, (bs, alias) in enumerate(states[:-1]):
      if int(bs.cur_player) == self.seat and tuple(history[:j]) in self.rows:
        r = r * self.rows[tuple(history[:j])][:, alias[int(history[j])]]
    return r

  def _bp_ours(self, tree, board) -> np.ndarray:
    # (n_nodes, H, A) the blueprint at our nodes for every hand (alt's parent).
    nodes = [i for i, n in enumerate(tree.nodes) if n.player == self.seat]
    sig = np.full((len(tree.nodes), N_HANDS, tree.n_actions), 1.0 / tree.n_actions)
    if nodes:
      placeholder = [c for c in range(52) if c not in set(board)][:2]
      p = self.bp_model.probs([tree.nodes[i].path for i in nodes], placeholder, board,
                              1 - self.seat)
      for q, i in enumerate(nodes):
        sig[i] = _fold(p[q], tree.nodes[i].alias)
    return sig

  def _biased_ours(self, tree, board) -> dict:
    # {our node: (H, T, A)} the biased blueprints there, biased as the leaf
    # rollouts bias them: on the env's atoms, before duplicates are merged.
    nodes = [i for i, n in enumerate(tree.nodes) if n.player == self.seat]
    if not nodes:
      return {}
    placeholder = [c for c in range(52) if c not in set(board)][:2]
    p = self.bp_model.probs([tree.nodes[i].path for i in nodes], placeholder, board,
                            1 - self.seat)
    out = {}
    for q, i in enumerate(nodes):
      b = p[q][:, None] * self._mult[None]
      out[i] = _fold(b / np.maximum(b.sum(-1, keepdims=True), 1e-300), tree.nodes[i].alias)
    return out

  def _continued(self, tree, history, board, par) -> tuple:
    # (sigma, tau): what the previous solve `par` plays in `tree`, rooted at
    # `history`. `par`'s paths are rewritten to start with `history`, which may
    # hold a struck duplicate where the tree has its survivor.
    n0, states = len(par["history"]), replay_betting(self.rules, history)
    since = tuple(states[j][1][int(history[j])] for j in range(n0, len(history)))
    below = lambda path: tuple(history) + path[n0 + len(since):]
    covered = lambda path: path[n0: n0 + len(since)] == since
    rows = {below(x): v for x, v in par["rows"].items() if covered(x)}
    post, taus = None, {}
    for x, tau in zip(par["leaf_paths"], par["tau"]):
      if covered(x) and len(x) > n0 + len(since):
        taus[below(x)] = tau
      elif x[n0:] == since[: len(x) - n0]:
        # The root lies under this leaf. We have not acted since: our next
        # decision there is the one being solved.
        assert all(int(states[j][0].cur_player) != self.seat for j in range(len(x), len(history)))
        post = tau
    return RR.continued_strategy(tree, self.seat, self._biased_ours(tree, board), T, post, rows,
                                 taus)

  def _start_values(self) -> np.ndarray:
    # (H,) per unit: the opponent's best response, from the start of the hand,
    # to our solve rooted there (seat 1).
    sol = self.solve((), [])
    tree = build_subgame(self.rules, replay_betting(self.rules, ())[-1][0], (), self.depth)
    E, r = self._E_matrix([]), compatible([], [])
    bucket = self._buckets([], E)
    free, _, _ = self._leaf_tables(tree, [], bucket, None, (), ("free",))
    sigma, tau = self._continued(tree, (), [], sol)
    return self._per_unit(tree, sigma, tau, r, E,
                          BucketedValues(jnp.asarray(free), jnp.asarray(bucket)))

  def _per_unit(self, tree, sigma, tau, r_ours, E, fv) -> np.ndarray:
    # (H,) the opponent's best-response value per unit of our mass.
    cbv = RR.opponent_values(tree, self.seat, sigma, np.asarray(tau, np.float32), r_ours,
                             jnp.asarray(E, jnp.float32), fv)
    mass = MASK_NP @ r_ours
    return np.where(mass > 0, cbv / np.where(mass > 0, mass, 1.0), 0.0)

  def _leaf_file(self, kind) -> str | None:
    return os.path.join(self.cache_dir, f"leaves_{kind}.pkl") if self.cache_dir else None

  def _disk(self, kind) -> dict:
    if kind not in self._disk_leaves:
      path = self._leaf_file(kind)
      self._disk_leaves[kind] = (_read_cache(path) if path else None) or {}
    return self._disk_leaves[kind]

  def _save_disk(self, kind) -> None:
    path = self._leaf_file(kind)
    if not path:
      return
    d = self._disk(kind)
    d.update({k: v for k, v in (_read_cache(path) or {}).items() if k not in d})
    _write_cache(path, d)

  def _leaf_tables(self, tree, board, bucket, r_term_k, real, kinds=("free", "known")) -> tuple:
    # Free (L, T, T, K, K) and known tables, chips to seat 0, with cache stats.
    # A kind not in ``kinds`` is left at zero and neither read from nor
    # written to the cache.
    leaves = list(tree.leaves)
    K, seat = self.K, self.seat
    free = np.zeros((len(leaves), T, T, K, K), np.float32)
    known = np.zeros((len(leaves), T, K, K), np.float32)    # (our t, our bucket, theirs)
    live = compatible([], board)
    inb = np.stack([(bucket == k) * live for k in range(K)]).astype(np.float64)
    todo_f, todo_k, hits = [], [], 0
    for i, j in enumerate(leaves):
      path = tuple(int(a) for a in tree.terminals[j].path)
      kf = ("free", seat, path, tuple(board))
      kk = ("known", seat, path, tuple(board), real)
      for key, arr, todo in ((kf, free, todo_f), (kk, known, todo_k)):
        if key[0] not in kinds:
          continue
        store = self._disk(key[0]) if not board else self._mem_leaves
        if self.leaf_cache and key in store:
          arr[i] = store[key]
          hits += 1
        else:
          todo.append((i, key))
    stats = {"leaf_hits": hits, "leaf_free_new": len(todo_f), "leaf_known_new": len(todo_k)}

    # Free: both hands uniform in their buckets, all continuation pairs.
    t0 = time.time()
    if todo_f:
      rows = [(i, inb[b1] / inb[b1].sum()) for i, _ in todo_f for b0 in range(K)
              for b1 in range(K)]
      wrows = [inb[b0] / inb[b0].sum() for i, _ in todo_f for b0 in range(K) for b1 in range(K)]
      pairs = [(a, b) for a in range(T) for b in range(T)]
      # One seed per row, from its identity, so a cell's runouts are its own
      # (independent of the other cells) and a cached table equals a fresh one.
      seeds = [_seed(self.seed, 11, zlib.crc32(repr((key, b0, b1)).encode()))
               for _, key in todo_f for b0 in range(K) for b1 in range(K)]
      v, _ = self.free.values(tree, rows, [], board, seat, 0, pairs, w_rows=wrows,
                              row_seeds=seeds)
      v = v.reshape(len(todo_f), K, K, T, T)               # (leaf, our b, their b, our t, their t)
      for n, (i, key) in enumerate(todo_f):
        tab = v[n].transpose(2, 3, 0, 1)                  # (our t, their t, our b, their b)
        if seat == 1:
          tab = -tab.transpose(1, 0, 3, 2)
        free[i] = tab
        (self._disk("free") if not board else self._mem_leaves)[key] = tab
    t1 = time.time()

    # Known: our continuation against Slumbot, its hand by its reach in the bucket.
    if todo_k:
      rows, keep, seeds = [], [], []
      for i, key in todo_k:
        rk = r_term_k[leaves[i]] * live
        for b0 in range(K):
          for b1 in range(K):
            q = rk * inb[b1]
            if q.sum() > 0:
              rows.append((i, q / q.sum(), inb[b0] / inb[b0].sum()))
              keep.append((i, b0, b1))
              seeds.append(_seed(self.seed, 12, zlib.crc32(repr((key, b0, b1)).encode())))
      v, _ = self.rollouts.values_pairs(tree, rows, board, seat, seeds, list(range(T)))
      tabs = {i: np.zeros((T, K, K), np.float32) for i, _ in todo_k}
      for (i, b0, b1), row in zip(keep, v):
        tabs[i][:, b0, b1] = row
      for i, key in todo_k:
        known[i] = tabs[i]
        (self._disk("known") if not board else self._mem_leaves)[key] = tabs[i]
    t2 = time.time()
    if not board and self.leaf_cache:
      for kind, todo in (("free", todo_f), ("known", todo_k)):
        if todo:
          self._save_disk(kind)
    stats.update(t_free_leaves=t1 - t0, t_known_leaves=t2 - t1)

    # BucketedValues axes: (leaf, t seat 0, t seat 1, bucket seat 0, bucket seat 1).
    if seat == 0:
      kv = known[:, :, None]                             # our t is seat 0's
    else:
      kv = -known.transpose(0, 1, 3, 2)[:, None]          # Slumbot is seat 0, one column
    return free, kv, stats

  def _prof_cf(self, par, history, board, bucket, r_ours, stats) -> np.ndarray | None:
    # The free opponent's per-unit value at the new root under the previous
    # solve's average profile below the leaf that the root lies under: we play
    # our average continuation there, each opponent hand j its iteration-only
    # average one (tau_cf), reweighted by the probability of its actions since
    # the leaf under each continuation. The values per (continuation pair,
    # bucket pair) come from one rollout batch at the root, with the real
    # board, so they are per card. Returns (H,) chips per unit of our mass,
    # or None when there is no such parent leaf (our first solve of the hand,
    # a cached solve without tau_cf, or our own action since the leaf).
    if par is None or "tau_cf" not in par:
      return None
    hits = [k for k, pth in enumerate(par["leaf_paths"])
            if len(pth) <= len(history) and tuple(history[: len(pth)]) == tuple(pth)]
    if len(hits) != 1:
      return None
    leaf = hits[0]
    start = len(par["leaf_paths"][leaf])
    states = replay_betting(self.rules, history)
    if any(int(states[j][0].cur_player) == self.seat for j in range(start, len(history))):
      return None
    t0 = time.time()
    K, seat = self.K, self.seat

    # The opponent's continuation per hand, given its actions since the leaf.
    post = np.asarray(par["tau_cf"][leaf], np.float64)          # (H, T)
    steps = list(range(start, len(history)))
    if steps:
      placeholder = [c for c in range(52) if c not in set(board)][:2]
      p = self.bp_model.probs([tuple(history[:j]) for j in steps], placeholder, board, seat)
      lik = np.ones_like(post)
      for q, j in enumerate(steps):
        alias = states[j][1]
        biased = p[q][:, None, :] * self._mult[None]            # (H, T, A)
        biased = biased / np.maximum(biased.sum(-1, keepdims=True), 1e-300)
        lik *= _fold(biased, alias)[..., alias[int(history[j])]]
      w = post * lik
      # A hand no continuation plays this way keeps its unconditioned mixture:
      # any opponent strategy gives a value at most the CBV.
      tot = w.sum(1, keepdims=True)
      post = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), post)

    # Rollouts at the root: (our t, their t, our bucket, their bucket), chips to us.
    live = compatible([], board)
    inb = np.stack([(bucket == k) * live for k in range(K)]).astype(np.float64)
    root = SimpleNamespace(leaves=[0], terminals=[SimpleNamespace(path=tuple(history))])
    rows = [(0, inb[b1] / inb[b1].sum()) for b0 in range(K) for b1 in range(K)]
    wrows = [inb[b0] / inb[b0].sum() for b0 in range(K) for b1 in range(K)]
    pairs = [(a, b) for a in range(T) for b in range(T)]
    key = ("prof_cf", seat, tuple(history), tuple(board))
    seeds = [_seed(self.seed, 13, zlib.crc32(repr((key, b0, b1)).encode()))
             for b0 in range(K) for b1 in range(K)]
    v, _ = self.free.values(root, rows, [], board, seat, 0, pairs, w_rows=wrows,
                            row_seeds=seeds)
    V = v.reshape(K, K, T, T).transpose(2, 3, 0, 1)
    t1 = time.time()

    # Contract: S[a, k, j] is our mass in bucket k playing a, against hand j.
    X = r_ours[:, None] * np.asarray(par["tau"][leaf], np.float64)   # (H, T)
    S = np.stack([(inb[k] > 0)[None] * X.T for k in range(K)], 1) @ MASK_NP   # (T, K, H)
    ours = np.stack([np.einsum("akj,akj->j", S, V[:, b][:, :, bucket]) for b in range(T)], 1)
    mass = MASK_NP @ r_ours
    val = -(post * ours).sum(1)
    stats.update(t_alt_rollouts=t1 - t0, t_alt_contract=time.time() - t1,
                 alt_games=len(rows) * len(pairs) * self.free.n_games)
    return np.where(mass > 0, val / np.where(mass > 0, mass, 1.0), 0.0) * live

  # ── The solve ────────────────────────────────────────────────────────────

  def _solve_key(self, history, board) -> str | None:
    if board or not self.solve_cache or not self.cache_dir:
      return None
    real = self._real_key(history)
    # crc32, not hash(): Python's string hashes differ between processes.
    name = f"solve_s{self.seat}_{'-'.join(map(str, history))}_{zlib.crc32(repr(real).encode())}.pkl"
    if self.alt_kind != "cbv":
      name = f"{self.alt_kind}_{name}"
    return os.path.join(self.cache_dir, name)

  def build_game(self, history, board, parent=None) -> dict:
    """The RNR game of one solve with this resolver's leaf tables, not solved.

    ``parent`` is our previous solve of the hand (the dict ``solve`` returned),
    which every ``alt_kind`` but "cbv" values; None means ``self.solution``.
    Returns a dict: ``tree``, ``game`` (``RangeGame``), ``bucket``, ``known``
    (our known-branch table, (leaf, our t, our bucket, theirs)), ``alt``,
    ``model_failures`` and the timings. ``solve`` solves it; ``objective``
    scores any strategy of ours in it.
    """
    t0 = time.time()
    history, board = tuple(int(a) for a in history), [int(c) for c in board]
    root = replay_betting(self.rules, history)[-1][0]
    tree = build_subgame(self.rules, root, history, self.depth)
    E = self._E_matrix(board)
    bucket = self._buckets(board, E)
    t1 = time.time()
    r_ours = self._r_ours(history, board)
    real = self._real_key(history)
    # A branch with weight 0 is not built: the solver never reads it.
    kinds = tuple(k for k, on in (("free", self.p < 1.0), ("known", self.p > 0.0)) if on)
    sig_k = np.zeros((len(tree.nodes), N_HANDS, tree.n_actions))
    r_k, r_term_k, failed = np.zeros(N_HANDS), None, []
    if "known" in kinds:
      r_k, failed = self.model.belief(self.rules, history, [], board, self.seat)
      _, r_term_k, pi_k = subgame_reach(tree, r_k, self.model, [], board, self.seat)
      sig_k[:] = 1.0 / tree.n_actions
      for i, pi in pi_k.items():
        sig_k[i] = pi
    t2 = time.time()
    free, known, stats = self._leaf_tables(tree, board, bucket, r_term_k, real, kinds)
    t3 = time.time()
    b = jnp.asarray(bucket)
    fv = BucketedValues(jnp.asarray(free), b)
    kv = BucketedValues(jnp.asarray(known), b)
    # alt: none at the start of the hand, else the opponent's per-unit best
    # response against our range playing the blueprint.
    o = 1 - self.seat
    parent = self.solution if parent is None else parent
    states = replay_betting(self.rules, history)
    opp_acted = any(int(bs.cur_player) == o for bs, _ in states[:-1])
    alt, alt_used = None, "none"
    if not opp_acted or "free" not in kinds:
      alt = np.full(N_HANDS, -np.inf)
    elif self.alt_kind == "prof_cf":
      alt = self._prof_cf(parent, history, board, bucket, r_ours, stats)
      alt_used = "prof_cf" if alt is not None else alt_used
    elif self.alt_kind != "cbv":
      alt_used = self.alt_kind
      if parent is not None:
        alt = self._per_unit(tree, *self._continued(tree, history, board, parent), r_ours, E, fv)
      elif any(int(bs.cur_player) == self.seat for bs, _ in states[:-1]):
        raise ValueError(f"{self.alt_kind} needs the previous solve at {history}")
      else:
        alt, alt_used = self._start_alt, f"{alt_used}_start"
    prev = alt
    if alt is None or self.alt_kind == "cbv_min" and np.isfinite(alt).any():
      tau = np.zeros((len(tree.leaves), N_HANDS, T), np.float32)
      tau[..., 0] = 1.0
      alt = self._per_unit(tree, self._bp_ours(tree, board), tau, r_ours, E, fv)
      if prev is None:
        alt_used = "cbv"
      else:
        alt = np.minimum(alt, prev)
        stats["alt_prev_lower"] = float((prev <= alt)[compatible([], board) > 0].mean())
    t4 = time.time()
    mass = MASK_NP @ r_ours
    on = np.isfinite(alt) & (mass > 0)
    stats["alt_used"] = alt_used
    # Our-mass-weighted mean of alt in chips per unit, comparable across alt kinds.
    stats["alt_mean"] = float(mass[on] @ alt[on] / mass[on].sum()) if on.any() else None
    game = RR.RangeGame(jnp.asarray(self.p, jnp.float32), jnp.asarray(E, jnp.float32),
                        jnp.asarray(r_ours, jnp.float32), jnp.asarray(sig_k, jnp.float32),
                        jnp.asarray(r_k, jnp.float32), jnp.asarray(alt, jnp.float32), fv, kv)
    # Our known-branch table in our orientation (leaf, our t, our bucket, theirs).
    known_ours = np.asarray(known[:, :, 0] if self.seat == 0
                            else -np.asarray(known[:, 0]).transpose(0, 1, 3, 2), np.float32)
    stats.update(history=list(history), street=len(board), nodes=len(tree.nodes),
                 leaves=len(tree.leaves), model_failures=failed, cached=False,
                 t_setup=t1 - t0, t_known_reach=t2 - t1, t_leaves=t3 - t2, t_alt=t4 - t3,
                 rnr_p=self.p)
    return {"tree": tree, "game": game, "bucket": bucket, "known": known_ours, "alt": alt,
            "history": history, "board": board, "stats": stats, "t0": t0}

  def solve(self, history, board, parent=None) -> dict:
    """Our strategy at ``history``; ``parent`` as in ``build_game``."""
    t0 = time.time()
    history, board = tuple(int(a) for a in history), [int(c) for c in board]
    path = self._solve_key(history, board)
    sol = _read_cache(path) if path else None
    if sol is not None:
      # The file name has no p: a cache copied from a run with another p
      # must not be replayed.
      if sol["stats"].get("rnr_p", self.p) != self.p:
        raise ValueError(f"{path} was solved with p = {sol['stats']['rnr_p']}, not {self.p}")
      sol["stats"] = dict(sol["stats"], cached=True, t_total=time.time() - t0)
      return sol
    g = self.build_game(history, board, parent)
    tree, stats = g["tree"], g["stats"]
    t4 = time.time()
    rs = RR.solve(tree, self.seat, g["game"], self.iters, T)
    t5 = time.time()
    ours = {n.path: rs.sigma[i] for i, n in enumerate(tree.nodes) if n.player == self.seat}
    stats.update(t_cfr=t5 - t4, t_total=t5 - t0)
    # Everything a later AIVAT needs besides what it can recompute (the model,
    # payoffs, rollouts for Slumbot's hand), for every hand of ours, because a
    # cached preflop solve is replayed for any hand.
    sol = {"rows": ours, "stats": stats, "history": list(history), "board": list(board),
           "leaf_paths": [tuple(int(a) for a in tree.terminals[j].path) for j in tree.leaves],
           "tau": np.asarray(rs.tau[self.seat], np.float32), "known": g["known"],
           "bucket": np.asarray(g["bucket"], np.int16), "gate": np.asarray(rs.gate, np.float32),
           "alt": np.asarray(g["alt"], np.float32),
           "tau_cf": np.asarray(rs.tau_cf, np.float32)}
    if path:
      _write_cache(path, sol)
    return sol

  def objective(self, g: dict, rows: dict, tau) -> dict:
    """The RNR objective of a strategy of ours in the game ``g`` of ``build_game``.

    ``rows`` maps each of our nodes' paths to its ``(H, A)`` strategy and ``tau``
    is our ``(n_leaves, H, T)`` continuation, as a solve of the same state
    returns them (possibly by another resolver: the tree depends only on the
    state). Value against the model: the model at the opponent's nodes from its
    belief. Value against the free opponent: its per-hand best response, which
    takes TERMINATE where alt pays more. Returns both, and
    ``F = p · known + (1 − p) · free``, in chips and per unit of the hand pairs'
    weight in big blinds.
    """
    tree, game, seat = g["tree"], g["game"], self.seat
    o = 1 - seat
    n, H, A, L = len(tree.nodes), N_HANDS, tree.n_actions, len(tree.leaves)
    sigma = np.full((n, H, A), 1.0 / A, np.float32)
    for i, nd in enumerate(tree.nodes):
      if nd.player == seat:
        sigma[i] = rows[nd.path]
    # The opponent's continuation does not enter: one model column in the
    # known table, and the best response picks its own.
    tau2 = np.zeros((2, L, H, T), np.float32)
    tau2[seat] = np.asarray(tau, np.float32)
    tau2[o, ..., 0] = 1.0
    tau2 = jnp.asarray(tau2)
    r_ours, ones = np.asarray(game.r_ours, np.float64), np.ones(H)

    # Against the model (not built at p = 0).
    v_known = w_known = None
    if self.p > 0.0:
      v_known, w_known = self._objective_known(tree, game, sigma, tau2)

    # Against the free opponent behind the gadget (not built at p = 1).
    v_free = None
    mass = MASK_NP @ r_ours
    w_free = float(mass.sum())
    term = cbv = np.zeros(0)
    if self.p < 1.0:
      rr = (r_ours, ones) if seat == 0 else (ones, r_ours)
      cbv = np.asarray(best_response(tree, jnp.asarray(sigma), o, game.ev, H,
                                     leaf_values=game.free_leaves if L else None,
                                     leaf_tau=tau2 if L else None, per_hand=True,
                                     root_reach=tuple(jnp.asarray(r, jnp.float32) for r in rr))[0],
                       np.float64)
      alt = np.asarray(game.alt, np.float64)
      term = np.where(np.isfinite(alt), alt * mass, -np.inf)
      v_free = -float(np.maximum(cbv, term).sum())

    p, bb = self.p, float(self.rules.big_blind)
    F = (p * v_known if p > 0 else 0.0) + ((1 - p) * v_free if p < 1 else 0.0)
    wF = (p * w_known if p > 0 else 0.0) + ((1 - p) * w_free if p < 1 else 0.0)
    per_bb = lambda v, w: None if v is None else v / w / bb
    return {"F": F, "known": v_known, "free": v_free, "F_bb": F / wF / bb,
            "known_bb": per_bb(v_known, w_known), "free_bb": per_bb(v_free, w_free),
            "terminate": float((term > cbv).mean()) if cbv.size else None}

  def _objective_known(self, tree, game, sigma, tau2) -> tuple:
    # Our value against the model and the hand pairs' weight, in chips.
    seat = self.seat
    players = np.array([nd.player for nd in tree.nodes])
    r_ours, r_k = np.asarray(game.r_ours, np.float64), np.asarray(game.r_k, np.float64)
    L = len(tree.leaves)
    sig_k = jnp.where(jnp.asarray(players != seat)[:, None, None], game.sigma_k,
                      jnp.asarray(sigma))
    roots = (game.r_ours, game.r_k) if seat == 0 else (game.r_k, game.r_ours)
    tk = _traverse(tree, sig_k, game.ev, *roots, Leaves(game.known_leaves, tau2) if L else None)
    cfv = np.asarray((tk.cfv0 if seat == 0 else tk.cfv1)[tree.root], np.float64)
    return float(r_ours @ cfv), float(r_ours @ (MASK_NP @ r_k))

  def probs(self, history, board, n_actions: int) -> tuple[np.ndarray, bool]:
    """Our env-atom probabilities after ``history``, and whether we re-solved."""
    history = tuple(int(a) for a in history)
    sol = self.solution
    resolved = sol is None or history not in sol["rows"]
    if resolved:
      sol = self.solution = self.solve(history, board)
      self.log.append(sol["stats"])
      self.solves.append(sol)
    rows = np.asarray(sol["rows"][history], np.float64)[:, :n_actions]
    rows = rows / np.maximum(rows.sum(-1, keepdims=True), 1e-300)
    self.rows[history] = rows
    p = rows[HAND_INDEX[self.cards[0], self.cards[1]]]
    return p / p.sum(), resolved
