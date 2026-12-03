"""Preflop all-in equity: the only place the board enters public-state CFR.

Preflop the board is neither public nor dealt, so it is not part of the tree. It
appears exclusively at showdown terminals, folded into an expectation over every
runout:

    EV[a, b] = E_B[ sign(rank7(a ∪ B) - rank7(b ∪ B)) ],  B ⊆ deck \\ (a ∪ b), |B| = 5

Stored as **net EV** (``win% - lose%``, ties contributing 0) rather than equity,
because net EV *is* the payoff per unit stake: a showdown for ``S`` chips pays
``S * EV[a, b]`` to player 0 directly, with no conversion at the use site. Two
properties follow and both are load-bearing. It is antisymmetric
(``EV.T == -EV``), which is a free exactness check and lets the solver's terminal
operator collapse to two matrix-vector products. And it is stored **already
multiplied by the card-removal mask**, so a showdown terminal cannot silently
forget removal.

*These are expectations, not outcomes — entries are nowhere near ±1.* The ±1
"row hand beats column hand" matrix is ``sgn`` inside ``_accumulate``, and it is
defined only for one **specific** board; ``EV`` is the mean of 1.7M such matrices.
Preflop no board exists yet, so ±1 would mean winning on every single runout:
across all 1.6M valid pairs the largest is KdKs vs Kh2d at 0.8998, and none exceed
0.95. Decode with ``equity = (EV+1)/2`` — AA vs KK is +0.62 (81%), AA vs 72o is
+0.78 (89%), AKs vs QQ is -0.07 (46%).

**Cost is per board, not per pair.** The naive reading — enumerate runouts for
each of the ~1.6M hand pairs — is ~2.8e12 evaluations and hopeless. Instead each
board is dealt once, all 1326 hands are ranked against it in one vmapped call,
and the pairwise comparison is accumulated for the pairs that board is valid for.
That makes exhaustive enumeration of all C(52,5) = 2,598,960 boards merely slow
rather than impossible, and exact beats sampled: no estimator error to reason
about, plus a perfect self-check (every disjoint pair must see exactly
C(48,5) = 1,712,304 boards).

Monte Carlo shares one board sample across all pairs, so a board touching either
hand is invalid *for that pair*. Dividing by a global board count is therefore
biased; the ``C`` accumulator counts valid boards per pair, which is what makes
the estimator unbiased.

**Optimisations that measured slower, so the obvious ones stay tried.** The inner
loop is memory-bandwidth bound — two ``(1326,1326)`` int32 accumulators read and
written per board, ~28 MB of traffic — while hand evaluation is only 21% of the
cost. Against the current 4.5-5.4 ms/board:

* *Upper triangle only* (``EV`` is antisymmetric, so half the entries are
  redundant): **8.17 ms**, 1.8x slower. Halving the traffic does not pay for
  gathering 878,475 index pairs. Storage would drop 7.03 MB to 3.5 MB, on a file
  read once.
* *int16 accumulators* (half the traffic again): 7.07 ms, slower — poor
  vectorisation at that width.
* *Batching boards before reducing*: 8.17 ms at B=8, 31.18 ms at B=16 — it
  materialises the ``(B,1326,1326)`` intermediate that ``lax.scan`` exists to avoid.
* *Dropping ``C``* (constant in exact mode): 4.81 ms, ~10% — real but it costs the
  unbiased MC estimator, so it is not worth the branch.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..envs.hunl_holdem import hand_rank7
from .cards import HAND_CARDS, MASK, MASK_NP, N_HANDS

N_BOARDS_EXACT = 2_598_960   # C(52, 5)
N_BOARDS_PER_PAIR = 1_712_304  # C(48, 5)

_HAND_CARDS_J = jnp.asarray(HAND_CARDS)


# ── Core accumulation ────────────────────────────────────────────────────────


@jax.jit
def _accumulate(carry, boards):
  """Fold a chunk of boards into the (S, C) accumulators.

  ``lax.scan`` keeps the ``(B, 1326, 1326)`` pairwise intermediate from ever
  being materialised — only one ``(1326, 1326)`` comparison exists at a time.
  """

  def one(carry, board):
    s, c = carry
    ranks = jax.vmap(
      lambda h: hand_rank7(jnp.concatenate([h, board]))
    )(_HAND_CARDS_J)                                              # (1326,) int32
    # A hand is unusable against a board that contains either of its cards. Such
    # hands still produce a finite (meaningless) score, so the mask, not the
    # evaluator, is what keeps them out. Made since
    # the sampling can produce repeated hands
    #[1326]
    valid = ~(_HAND_CARDS_J[:, :, None] == board[None, None, :]).any(axis=(1, 2))
    #[1326, 1326]
    vv = valid[:, None] & valid[None, :]
    sgn = jnp.sign(ranks[:, None] - ranks[None, :]).astype(jnp.int32)
    #S counts the total boards where
    # row hand won against the collumn hand, 
    # while c counts the total number of valid
    # boards seen by the row hand/collumn hand pair.
    return (s + jnp.where(vv, sgn, 0), c + vv.astype(jnp.int32)), None

  (s, c), _ = jax.lax.scan(one, carry, boards)
  return s, c


def _mc_boards(rng, n):
  """``n`` uniform 5-card boards. Overlap with a hand is handled by the mask."""
  return np.argsort(rng.random((n, 52)), axis=1)[:, :5].astype(np.int32)


# ── Public entry point ───────────────────────────────────────────────────────


def preflop_ev_matrix(
  *,
  n_boards: int | None = 100_000,
  seed: int = 0,
  exact: bool = False,
  chunk: int = 256,
  cache_dir: Path | None = None,
  progress: bool = True,
  use_cache: bool = True,
  checkpoint_every: int = 20_000,
) -> jax.Array:
  """(1326, 1326) float32 net-EV matrix, antisymmetric and mask-folded.
  An expected value matrix for each hand pair, for each 
  potential follow up board. 

  ``exact=True`` enumerates every board (~4h; no estimator error); otherwise
  ``n_boards`` are sampled. Results are cached to ``.npy`` beside a JSON sidecar
  recording the hand-index convention — a cache built under a different
  convention is refused rather than silently misinterpreted.

  Long runs checkpoint the raw accumulators every ``checkpoint_every`` boards and
  resume from them, so an interrupted build costs minutes rather than restarting.
  Board generation is deterministic in both modes, so resuming just means
  skipping the boards already folded in.
  """
  path, meta_path = _cache_paths(n_boards, seed, exact, cache_dir)
  if use_cache and path.exists():
    cached = _load_cache(path, meta_path)
    if cached is not None:
      return jnp.asarray(cached)

  total = N_BOARDS_EXACT if exact else int(n_boards)
  ckpt_path = path.with_suffix(".ckpt.npz")
  s, c, done = _load_checkpoint(ckpt_path, progress)
  if done >= total:
    done, s, c = 0, None, None       # a checkpoint for a longer run is not reusable
  if s is None:
    s = jnp.zeros((N_HANDS, N_HANDS), jnp.int32)
    c = jnp.zeros((N_HANDS, N_HANDS), jnp.int32)

  chunks = _board_chunks(exact, total, seed, chunk, skip=done)


  t0, start, since_ckpt = time.time(), done, 0
  for block in chunks:
    s, c = _accumulate((s, c), jnp.asarray(block))
    done += len(block)
    since_ckpt += len(block)
    if since_ckpt >= checkpoint_every and done < total:
      _save_checkpoint(ckpt_path, s, c, done)
      since_ckpt = 0
    if progress and (done % (chunk * 40) < chunk or done >= total):
      el = time.time() - t0
      eta = el / max(done - start, 1) * (total - done)
      print(f"  {done:>9,}/{total:,} boards  {el / 60:6.1f} min elapsed  "
            f"{eta / 60:6.1f} min left", flush=True)

  c_np, s_np = np.asarray(c), np.asarray(s)
  ev = np.zeros((N_HANDS, N_HANDS), np.float32)
  np.divide(s_np, c_np, out=ev, where=c_np > 0)
  #The final matrix was also computed
  # for two hands that can never occur together
  # Mask it out.
  ev *= MASK_NP

  _validate(ev, c_np, exact)
  if use_cache:
    _save_cache(path, meta_path, ev, n_boards, seed, exact)
    ckpt_path.unlink(missing_ok=True)
  return jnp.asarray(ev)


def _board_chunks(exact, total, seed, chunk, skip=0):
  """Deterministic board stream, resuming past the first ``skip`` boards."""
  if exact:
    it = itertools.combinations(range(52), 5)
    if skip:
      next(itertools.islice(it, skip, skip), None)
    while True:
      block = list(itertools.islice(it, chunk))
      if not block:
        return
      yield np.asarray(block, dtype=np.int32)
  else:
    rng = np.random.default_rng(seed)
    if skip:                      # advance the stream, cheap next to the equity work
      for i in range(0, skip, chunk):
        _mc_boards(rng, min(chunk, skip - i))
    for i in range(skip, total, chunk):
      yield _mc_boards(rng, min(chunk, total - i))


def _load_checkpoint(ckpt_path, progress):
  if not ckpt_path.exists():
    return None, None, 0
  try:
    z = np.load(ckpt_path)
    done = int(z["done"])
    if progress:
      print(f"  resuming from checkpoint at {done:,} boards", flush=True)
    return jnp.asarray(z["s"]), jnp.asarray(z["c"]), done
  except Exception as e:                              # corrupt/partial write
    print(f"  ignoring unreadable checkpoint {ckpt_path.name}: {e}")
    return None, None, 0


def _save_checkpoint(ckpt_path, s, c, done):
  tmp = ckpt_path.with_suffix(".tmp.npz")
  np.savez(tmp, s=np.asarray(s), c=np.asarray(c), done=done)
  tmp.replace(ckpt_path)          # atomic: never leave a half-written checkpoint


# ── One hand against every hand, on a known board ────────────────────────────


@jax.jit
def _sign_sums(ours, boards, valid, hands):
  # Sum of sign(ours vs h) and the number of valid runouts, per hand h, over
  # the complete boards `boards` (n_chunks, chunk, 5); `valid` masks padding.
  # A runout counts for h when it shares no card with h; collisions with our
  # cards are excluded by the caller.
  rank = jax.vmap(hand_rank7)

  def per_board(board, live):
    r_us = hand_rank7(jnp.concatenate([ours, board]))
    seven = jnp.concatenate([hands, jnp.broadcast_to(board, (hands.shape[0], 5))], 1)
    ok = live & ~(hands[:, :, None] == board[None, None, :]).any((1, 2))
    sgn = jnp.sign(r_us - rank(seven)).astype(jnp.float32)
    return jnp.where(ok, sgn, 0.0), ok.astype(jnp.float32)

  def per_chunk(carry, xs):
    sgn, ok = jax.vmap(per_board)(*xs)
    return (carry[0] + sgn.sum(0), carry[1] + ok.sum(0)), None

  zero = jnp.zeros(hands.shape[0], jnp.float32)
  (tot, cnt), _ = jax.lax.scan(per_chunk, (zero, zero), (boards, valid))
  return tot, cnt


def sign_vs_range(our_cards, board) -> np.ndarray:
  """``(N_HANDS,)`` expected showdown sign of our hand against every hand.

  ``board`` holds the 3, 4 or 5 known cards; every completion of it from the
  rest of the deck is enumerated (1081 on the flop, 46 on the turn). Like
  ``EV`` it is net EV per unit stake, and it is 0 for hands sharing a card
  with ours or the board, so card removal is folded in.
  """
  ours = [int(c) for c in our_cards]
  board = [int(c) for c in board]
  if len(board) not in (3, 4, 5):
    raise ValueError(f"a postflop board has 3-5 cards; got {board}")
  known = set(ours) | set(board)
  deck = [c for c in range(52) if c not in known]
  runs = np.array(list(itertools.combinations(deck, 5 - len(board))), np.int32)
  runs = runs.reshape(len(runs), 5 - len(board))
  boards = np.concatenate([np.tile(np.asarray(board, np.int32), (len(runs), 1)), runs], 1)
  # Chunks of boards are vmapped and the chunks scanned; padding is masked.
  chunk = min(32, len(boards))
  n_chunks = -(-len(boards) // chunk)
  valid = np.arange(n_chunks * chunk) < len(boards)
  boards = np.concatenate([boards, np.repeat(boards[:1], n_chunks * chunk - len(boards), 0)])
  tot, cnt = _sign_sums(jnp.asarray(ours, jnp.int32),
                        jnp.asarray(boards.reshape(n_chunks, chunk, 5)),
                        jnp.asarray(valid.reshape(n_chunks, chunk)), jnp.asarray(HAND_CARDS))
  tot, cnt = np.asarray(tot, np.float64), np.asarray(cnt, np.float64)
  clash = np.isin(HAND_CARDS, list(known)).any(1)
  return np.where(clash | (cnt == 0), 0.0, tot / np.maximum(cnt, 1.0))


@jax.jit
def _pair_sign_sums(boards, valid, hands):
  # Σ over the complete boards (n_chunks, chunk, 5) of sign(rank h0 − rank h)
  # for every hand pair, counting a board only for hands that miss it.
  rank = jax.vmap(hand_rank7)

  def per_board(board, live):
    seven = jnp.concatenate([hands, jnp.broadcast_to(board, (hands.shape[0], 5))], 1)
    ok = live & ~(hands[:, :, None] == board[None, None, :]).any((1, 2))
    r = rank(seven)
    sgn = jnp.sign(r[:, None] - r[None, :]).astype(jnp.float32)
    return jnp.where(ok[:, None] & ok[None, :], sgn, 0.0)

  def per_chunk(carry, xs):
    return carry + jax.vmap(per_board)(*xs).sum(0), None

  zero = jnp.zeros((hands.shape[0], hands.shape[0]), jnp.float32)
  tot, _ = jax.lax.scan(per_chunk, zero, (boards, valid))
  return tot


def board_sign_matrix(board) -> np.ndarray:
  """``(N_HANDS, N_HANDS)`` expected showdown sign of hand ``a`` against hand ``b``.

  The range-against-range counterpart of ``sign_vs_range``: every completion
  of the 3, 4 or 5 known ``board`` cards is enumerated (1176 on the flop, 48 on
  the turn) and each pair averaged over the completions that miss both hands.
  Card removal is folded in like ``EV``: 0 where the hands share a card or
  either holds a board card. Row ``a`` equals ``sign_vs_range(a, board)``.
  About 1176 × 1326² comparisons on a flop, so callers cache it per board.
  """
  board = [int(c) for c in board]
  if len(board) not in (3, 4, 5):
    raise ValueError(f"a postflop board has 3-5 cards; got {board}")
  deck = [c for c in range(52) if c not in set(board)]
  k = 5 - len(board)
  runs = list(itertools.combinations(deck, k))
  runs = np.array(runs, np.int32).reshape(len(runs), k)
  boards = np.concatenate([np.tile(np.asarray(board, np.int32), (len(runs), 1)), runs], 1)
  chunk = min(16, len(boards))
  n_chunks = -(-len(boards) // chunk)
  valid = np.arange(n_chunks * chunk) < len(boards)
  boards = np.concatenate([boards, np.repeat(boards[:1], n_chunks * chunk - len(boards), 0)])
  tot = np.asarray(_pair_sign_sums(jnp.asarray(boards.reshape(n_chunks, chunk, 5)),
                                   jnp.asarray(valid.reshape(n_chunks, chunk)),
                                   _HAND_CARDS_J), np.float64)
  # A pair of disjoint hands off the board misses C(len(deck) - 4, k) completions.
  n_pair = float(len(list(itertools.combinations(range(len(deck) - 4), k))))
  live = ~np.isin(HAND_CARDS, board).any(1)
  ok = live[:, None] & live[None, :] & (MASK_NP > 0)
  return np.where(ok, tot / n_pair, 0.0)


# ── Validation ───────────────────────────────────────────────────────────────


def _validate(ev, counts, exact):
  asym = np.abs(ev + ev.T).max()
  assert asym == 0.0, f"EV must be antisymmetric, max |EV + EV.T| = {asym}"
  assert np.abs(ev[~MASK_NP.astype(bool)]).max(initial=0.0) == 0.0, (
    "overlapping hand pairs must have zero EV"
  )
  if exact:
    disjoint = MASK_NP.astype(bool)
    bad = np.unique(counts[disjoint])
    assert bad.tolist() == [N_BOARDS_PER_PAIR], (
      f"every disjoint pair must see exactly {N_BOARDS_PER_PAIR:,} boards, got {bad}"
    )


# ── Cache ────────────────────────────────────────────────────────────────────


def _convention_hash() -> str:
  """Fingerprint of the hand-index convention this matrix is expressed in."""
  return hashlib.sha256(HAND_CARDS.tobytes()).hexdigest()[:16]


def _cache_paths(n_boards, seed, exact, cache_dir):
  base = Path(cache_dir) if cache_dir else Path(
    os.environ.get("OPPEX_CACHE", Path.home() / ".cache" / "oppex")
  )
  base.mkdir(parents=True, exist_ok=True)
  name = "preflop_ev_exact" if exact else f"preflop_ev_mc_n{int(n_boards)}_s{seed}"
  return base / f"{name}.npy", base / f"{name}.json"


def _load_cache(path, meta_path):
  if not meta_path.exists():
    return None
  meta = json.loads(meta_path.read_text())
  if meta.get("convention") != _convention_hash():
    print(f"  ignoring {path.name}: built under a different hand-index convention")
    return None
  return np.load(path)


def _save_cache(path, meta_path, ev, n_boards, seed, exact):
  np.save(path, ev)
  meta_path.write_text(json.dumps({
    "convention": _convention_hash(),
    "n_boards": N_BOARDS_EXACT if exact else int(n_boards),
    "seed": seed,
    "exact": exact,
    "jax_version": jax.__version__,
  }, indent=2))


# ── Reference path (slow, for spot-checking) ─────────────────────────────────


def exact_pair_ev(hand_a: tuple[int, int], hand_b: tuple[int, int]) -> float:
  """Net EV for one specific matchup by exhaustive enumeration of its runouts.

  Independent of the matrix builder — used to prove that pipeline correct. Note
  the result is *suit-specific*: comparing it to a published class average (which
  averages over suit combinations) looks like a 2-3% discrepancy when nothing is
  wrong.
  """
  used = set(hand_a) | set(hand_b)
  deck = np.array([c for c in range(52) if c not in used], dtype=np.int32)
  boards = np.asarray(list(itertools.combinations(deck, 5)), dtype=np.int32)

  @jax.jit
  def go(boards):
    ra = jax.vmap(lambda b: hand_rank7(jnp.concatenate([jnp.asarray(hand_a), b])))(boards)
    rb = jax.vmap(lambda b: hand_rank7(jnp.concatenate([jnp.asarray(hand_b), b])))(boards)
    return jnp.sign(ra - rb).astype(jnp.float32).mean()

  return float(go(jnp.asarray(boards)))
