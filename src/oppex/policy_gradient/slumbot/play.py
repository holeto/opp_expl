"""Play a trained QMMD HUNL checkpoint against Slumbot over its HTTP API.

  uv run python scripts/policy_gradient/play_slumbot.py checkpoints/qmmd_hunl_560k --hands 10
  uv run python scripts/policy_gradient/play_slumbot.py checkpoints/qmmd_hunl_560k --opponent random --hands 1000
  SLUMBOT_DIR=... uv run python scripts/policy_gradient/play_slumbot.py RUN_DIR --resolve --model slumbot --opponent local
  uv run python scripts/policy_gradient/analyze_slumbot.py checkpoints/qmmd_hunl_560k/slumbot/<log>.jsonl

The scripts are thin wrappers around ``main`` here and in ``analyze.py``.

Every hand is appended to a JSONL log (default ``<run_dir>/slumbot/``) with
every decision of ours (probabilities, chosen atom, chips sent) and every
Slumbot action (its pot fraction and how it was translated).

**Scale.** Slumbot plays 50/100 with 20 000-chip stacks; the training env is
1/2 with 400. Both are 200 BB, and every quantity crossing between the two
games is a pot fraction, so no chip rescaling is ever needed.

**Two games in parallel.** ``RealGame`` tracks the real hand in Slumbot's
chips; a ``HunlState`` (the *tree* state) tracks the hand as the agent
understands it, i.e. inside its abstraction. The agent only ever sees the tree
state, so its infoset is always one it could have met in training.

  * Slumbot's actions enter the tree after **action translation**. A bet or
    raise of pot fraction ``x`` (raise beyond the call over the pot after the
    call — ``betting.py``'s convention) between two of our sizes ``A ≤ x ≤ B``
    becomes ``A`` with the pseudo-harmonic probability
    ``(B − x)(1 + A) / ((B − A)(1 + x))`` (Ganzfried & Sandholm 2013), otherwise
    ``B``. Our sizes are ``bet_bins`` below the real all-in fraction, plus the
    all-in itself as the top size. A bet below the smallest bin maps to it
    deterministically (never down to a check: we would then face a bet the agent
    believes is not there). Fold, check, call and all-in map to themselves.
  * Our actions are taken in the tree and replayed in the real game as the same
    *pot fraction* of the real pot. Real and tree pots differ after any
    translated Slumbot bet, which is exactly why fractions, not chips, cross
    over. A bet that hits the real stack is recorded in the tree as ALL_IN.

If the two games ever disagree on whose turn it is or on the street (e.g. we
call a Slumbot bet of 90% of the stack that the tree read as an all-in, so the
tree hand is over while the real one goes on), the tree is abandoned for the
rest of the hand and we check/call down. Such hands are flagged ``tree_lost``.

Both crossings are ``TreeAgent`` methods (``slumbot_atom``, ``our_incr``), so
an agent with an exact model of Slumbot can replace them
(``slumbot/agent.py``); ``observe_token`` and ``observe_response`` let it
follow the real string.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from ...envs.betting import ALL_IN, CALL, FOLD, NUM_POINT_ATOMS
from ..blueprint import Blueprint
from .api import BIG_BLIND, SMALL_BLIND, STACK_SIZE, SlumbotClient, SlumbotError

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"  # any fixed bijection works: the deal is suit-symmetric


def card_index(card: str) -> int:
  """'Ac' → rank * 4 + suit, the env's card encoding."""
  return _RANKS.index(card[0]) * 4 + _SUITS.index(card[1])


def tokenize(action: str):
  """Yield ('k'|'c'|'f', None) or ('b', N); street separators are skipped.

  Streets are advanced by ``RealGame`` itself, so '/' carries no information.
  """
  i = 0
  while i < len(action):
    c = action[i]
    i += 1
    if c == "/":
      continue
    if c == "b":
      j = i
      while i < len(action) and action[i].isdigit():
        i += 1
      yield "b", int(action[j:i])
    else:
      yield c, None


# ── Real game (Slumbot chips) ────────────────────────────────────────────────


class RealGame:
  """The real hand in Slumbot's chips, seats indexed as in the env (0 = SB/button).

  Mirrors Slumbot's rules: a bet ``bN`` raises the street total to N, the
  minimum raise increment is the last one (at least one BB).
  """

  def __init__(self) -> None:
    self.committed = [SMALL_BLIND, BIG_BLIND]
    self.street_committed = [SMALL_BLIND, BIG_BLIND]
    self.street = 0
    self.cur = 0
    self.acted = 0
    self.last_raise = BIG_BLIND - SMALL_BLIND
    self.done = False

  def stack(self, p: int) -> int:
    return STACK_SIZE - self.committed[p]

  def pot(self) -> int:
    return sum(self.committed)

  def call_amount(self, p: int) -> int:
    return max(self.street_committed) - self.street_committed[p]

  def min_raise(self) -> int:
    return max(self.last_raise, BIG_BLIND)

  def apply(self, kind: str, to: int | None) -> dict:
    """Apply one token by ``self.cur``; returns what it did (chips, pot fraction)."""
    p = self.cur
    pot, call, stack = self.pot(), self.call_amount(p), self.stack(p)
    rec = {"street": self.street, "pot": pot, "call": call, "stack": stack}
    if kind == "f":
      self.done = True
      return {**rec, "kind": "fold", "add": 0}
    if kind == "k":
      assert call == 0, "check facing a bet"
      add = 0
    elif kind == "c":
      add = min(call, stack)
    else:
      add = to - self.street_committed[p]
      raise_inc = to - max(self.street_committed)
      self.last_raise = raise_inc
      rec["x"] = raise_inc / (pot + call)                  # raise over the pot after calling
      rec["allin_x"] = (stack - call) / (pot + call)
    self.committed[p] += add
    self.street_committed[p] += add
    self.acted += 1
    all_in = min(self.stack(0), self.stack(1)) <= 0
    matched = self.street_committed[0] == self.street_committed[1]
    raised = kind == "b"
    round_over = (matched and self.acted >= 2) or (all_in and not raised)
    if round_over:
      if self.street == 3 or all_in:
        self.done = True
      else:
        self.street += 1
        self.street_committed = [0, 0]
        self.acted = 0
        self.last_raise = 0
        self.cur = 1  # big blind first post-flop
    else:
      self.cur = 1 - p
    kind_name = {"k": "check", "c": "call", "b": "allin" if self.stack(p) == 0 else "bet"}[kind]
    return {**rec, "kind": kind_name, "add": add}


# ── Action translation ───────────────────────────────────────────────────────


def pseudo_harmonic(x: float, a: float, b: float) -> float:
  """P(map x to the smaller size a) for a ≤ x ≤ b (Ganzfried & Sandholm 2013)."""
  return (b - x) * (1 + a) / ((b - a) * (1 + x))


def translate_bet(x: float, allin_x: float, bins: np.ndarray, rng: np.random.Generator) -> dict:
  """Map a real bet of pot fraction ``x`` onto a bet atom or ALL_IN."""
  sizes = [(float(f), NUM_POINT_ATOMS + i) for i, f in enumerate(bins) if f < allin_x - 1e-9]
  sizes.append((allin_x, ALL_IN))
  if x >= allin_x - 1e-9:
    return {"atom": ALL_IN, "rule": "allin"}
  if x <= sizes[0][0] + 1e-9:
    return {"atom": sizes[0][1], "rule": "below_min" if x < sizes[0][0] - 1e-9 else "exact"}
  for (a, atom_a), (b, atom_b) in zip(sizes, sizes[1:]):
    if a <= x <= b:
      if abs(x - b) < 1e-9:
        return {"atom": atom_b, "rule": "exact"}
      p_a = pseudo_harmonic(x, a, b)
      atom = atom_a if rng.random() < p_a else atom_b
      return {"atom": atom, "rule": "harmonic", "A": a, "B": b, "p_A": p_a}
  raise AssertionError("unreachable")


# ── Agent side ───────────────────────────────────────────────────────────────


class TreeAgent(Blueprint):
  """The blueprint plus the tree state of a Slumbot hand."""

  def __init__(self, run_dir: str, checkpoint: str | None, which: str) -> None:
    super().__init__(run_dir, checkpoint, which)
    env = self.env
    if env.starting_stack / env.big_blind != STACK_SIZE / BIG_BLIND:
      raise ValueError("checkpoint was trained at a different stack depth than Slumbot's 200 BB")

  def new_state(self, hole: list[int], seat: int):
    s = self.env.init_state(jax.random.PRNGKey(0))
    other = [c for c in range(52) if c not in hole][:2]  # never observed by our infoset
    cards = [hole, other] if seat == 0 else [other, hole]
    return s._replace(hole_cards=jnp.asarray(cards, jnp.int32))

  def with_board(self, s, board: list[int]):
    if not board:
      return s
    return s._replace(board=s.board.at[: len(board)].set(jnp.asarray(board, jnp.int32)))

  # ── Crossing between the games ───────────────────────────────────────────

  def slumbot_atom(self, rec: dict, before: RealGame, tree, actor: int,
                   rng: np.random.Generator) -> int:
    """The tree atom of Slumbot's action ``rec`` (``RealGame.apply``'s record).

    ``before`` is the real game before the action, ``tree`` the tree state
    (None once lost). Bets are translated pseudo-harmonically.
    """
    if rec["kind"] == "fold":
      return FOLD
    if rec["kind"] in ("check", "call"):
      return CALL
    if rec["kind"] == "allin":
      return ALL_IN
    tr = translate_bet(rec["x"], rec["allin_x"], self.bins, rng)
    rec["translation"] = tr
    return tr["atom"]

  def our_incr(self, game: RealGame, seat: int, atom: int, tree) -> tuple[str, int]:
    """Our tree ``atom`` as (Slumbot incr string, atom played in the tree)."""
    return real_incr(game, seat, atom, self.bins)

  def observe_token(self, token: str, tree, tree_lost: bool) -> None:
    """Called after every real token, with the tree after it."""

  def observe_response(self, r: dict) -> None:
    """Called with every server response, after its tokens were observed."""


def atom_name(atom: int, bins: np.ndarray) -> str:
  if atom >= NUM_POINT_ATOMS:
    return f"bet{bins[atom - NUM_POINT_ATOMS]:g}"
  return {FOLD: "fold", CALL: "call", ALL_IN: "allin"}[atom]


def real_incr(game: RealGame, seat: int, atom: int, bins: np.ndarray) -> tuple[str, int]:
  """Our tree atom → (Slumbot incr string, atom actually played).

  A bet atom is the same pot fraction of the *real* pot, clipped to Slumbot's
  legal raise range; one that reaches the stack is returned as ALL_IN.
  """
  call, stack = game.call_amount(seat), game.stack(seat)
  can_raise = stack > call and game.stack(1 - seat) > 0
  if atom == FOLD:
    return ("f", FOLD) if call > 0 else ("k", CALL)
  if atom == CALL or not can_raise:
    return ("c" if call > 0 else "k"), CALL
  top = max(game.street_committed)
  max_inc = stack - call
  if atom == ALL_IN:
    return f"b{top + max_inc}", ALL_IN
  frac = float(bins[atom - NUM_POINT_ATOMS])
  inc = int(round(frac * (game.pot() + call)))
  inc = min(max(inc, game.min_raise()), max_inc)
  return f"b{top + inc}", (ALL_IN if inc == max_inc else atom)


# ── One hand ─────────────────────────────────────────────────────────────────


def play_hand(client: SlumbotClient, agent: TreeAgent, rng: np.random.Generator) -> dict:
  r = client.new_hand()
  seat = 1 - r["client_pos"]  # client_pos 0 = big blind = env seat 1
  hole = [card_index(c) for c in r["hole_cards"]]
  game = RealGame()
  tree = agent.new_state(hole, seat)
  tree_lost = False
  history = ""
  events = []

  while True:
    # Slumbot's actions since our last one (our own token is already applied).
    action = r.get("action", "")
    assert action.startswith(history), (history, action)
    for kind, to in tokenize(action[len(history):]):
      if game.done:
        break
      actor = game.cur
      assert actor != seat, f"unexpected own action in {action!r}"
      if not tree_lost and (bool(tree.done) or int(tree.cur_player) != actor):
        tree_lost = True
      before = copy.deepcopy(game)
      rec = game.apply(kind, to)
      rec.update(who="slumbot", token=kind + (str(to) if to is not None else ""))
      atom = agent.slumbot_atom(rec, before, None if tree_lost else tree, actor, rng)
      if not tree_lost:
        legal = agent.legal(tree, actor)
        if not legal[atom]:  # e.g. a raise the tree thinks is impossible
          atom = ALL_IN if legal[ALL_IN] else CALL
          rec["tree_adjusted"] = True
        tree = agent.apply(tree, atom)
      agent.observe_token(rec["token"], tree, tree_lost)
      rec["tree_atom"] = atom_name(atom, agent.bins)
      events.append(rec)
    history = action
    agent.observe_response(r)

    if "winnings" in r:
      info = agent.hand_info() if hasattr(agent, "hand_info") else {}
      return {**info,
        "client_pos": r["client_pos"], "seat": seat, "hole_cards": r["hole_cards"],
        "board": r.get("board", []), "bot_hole_cards": r.get("bot_hole_cards"),
        "action": action, "winnings": r["winnings"], "tree_lost": tree_lost,
        "events": events,
      }

    # Our turn.
    assert not game.done and game.cur == seat, (action, game.__dict__)
    board = [card_index(c) for c in r.get("board", [])]
    if not tree_lost and (bool(tree.done) or int(tree.cur_player) != seat
                          or int(tree.street) != game.street):
      tree_lost = True
    rec = {"who": "mmd", "street": game.street, "pot": game.pot(),
           "call": game.call_amount(seat), "stack": game.stack(seat)}
    if tree_lost:
      atom = CALL
      rec["fallback"] = True
    else:
      tree = agent.with_board(tree, board)
      probs, legal = agent.policy(tree, seat)
      atom = int(rng.choice(len(probs), p=probs / probs.sum()))
      rec.update(probs=[round(float(p), 4) for p in probs], legal=legal.tolist(),
                 tree_pot=float(tree.committed.sum()))
    incr, played = agent.our_incr(game, seat, atom, None if tree_lost else tree)
    rec.update(atom=atom_name(atom, agent.bins), played=atom_name(played, agent.bins),
               incr=incr)
    kind = incr[0]
    real_rec = game.apply(kind, int(incr[1:]) if kind == "b" else None)
    rec.update(kind=real_rec["kind"], add=real_rec["add"], x=real_rec.get("x"))
    if not tree_lost:
      tree = agent.apply(tree, played)
    agent.observe_token(incr, tree, tree_lost)
    events.append(rec)
    history += incr
    r = client.act(incr)


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("run_dir")
  ap.add_argument("--checkpoint", help="checkpoint file (default: latest in run_dir)")
  ap.add_argument("--params", choices=("params", "target", "magnet"), default="params")
  ap.add_argument("--exploiter", metavar="NPZ",
                  help="play a fixed-opponent PSCFR solution preflop "
                       "(scripts/solve_fixed_opponent.py) instead of the blueprint")
  ap.add_argument("--resolve", action="store_true",
                  help="re-solve depth-limited subgames against the blueprint as the "
                       "opponent model (policy_gradient/resolving.py)")
  ap.add_argument("--model", choices=("blueprint", "slumbot"), default="blueprint",
                  help="--resolve's opponent model: slumbot is Slumbot's exact model "
                       "(slumbot/agent.py, needs SLUMBOT_DIR)")
  ap.add_argument("--depth", type=int, default=4, help="re-solving depth in plies")
  ap.add_argument("--leaf-games", type=int, default=128, help="rollouts per leaf and t")
  ap.add_argument("--cfr-iters", type=int, default=500)
  ap.add_argument("--opponent", choices=("slumbot", "random", "local", "always_call"),
                  default="slumbot",
                  help="random: a local uniformly random opponent (random_opponent.py); "
                       "local: Slumbot from the C++ library (local.py, needs SLUMBOT_DIR); "
                       "always_call: the always-call chump, for --lbr (lbr.py)")
  ap.add_argument("--lbr", choices=("fc", "fcpa", "bins"),
                  help="play local best response with these bets instead of the blueprint "
                       "(lbr.py): fc none, fcpa the pot bin and all-in, bins every bin and "
                       "all-in; with --call-streets 2 it acts on the turn and river only")
  ap.add_argument("--hands", type=int, default=10)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--min-interval", type=float, default=1.0,
                  help="minimum seconds between API requests (do not go below 0.5)")
  ap.add_argument("--out", help="JSONL log (default: <run_dir>/<opponent>/<params>_<time>.jsonl)")
  ap.add_argument("--save-solves", action="store_true",
                  help="with --model slumbot: save the played subgames next to the log, for "
                       "AIVAT after play (slumbot/offline_aivat.py)")
  ap.add_argument("--leaf-mode", choices=("rollouts", "checkdown"), default="rollouts",
                  help="--resolve's leaf values: rollouts, or a checkdown from every leaf "
                       "(local best response's assumption)")
  ap.add_argument("--trace-refusals", action="store_true",
                  help="with --model slumbot: log how every refused rollout game got there, "
                       "in each hand's record (resolving.rollout_refusals)")
  ap.add_argument("--call-streets", type=int, default=0,
                  help="with --model slumbot or --lbr: check/call every decision on the first N "
                       "streets and decide only from the next one (slumbot/agent.py, lbr.py)")
  ap.add_argument("--rnr-p", type=float, default=None,
                  help="with --resolve --model slumbot: UNSAFE per-hand RNR re-solving, weight p "
                       "on Slumbot's model and 1 - p on a free opponent "
                       "(rnr_resolving.py, notes/hunl_unsafe_rnr.md)")
  ap.add_argument("--seed-rule", choices=("count", "state"), default=None,
                  help="--resolve's rollout seeds: count (base-fix) or state (a hash of seat, hand, "
                       "history and board; the default with --rnr-p)")
  ap.add_argument("--full-rnr-p", type=float, default=None,
                  help="with --resolve --model slumbot: full-range (safe) RNR re-solving, weight p on "
                       "Slumbot's model (rnr_full.py)")
  ap.add_argument("--full-buckets", type=int, default=8,
                  help="with --full-rnr-p: hand buckets of the leaf tables (notes/bucketing.md)")
  ap.add_argument("--full-free-games", type=int, default=8,
                  help="with --full-rnr-p: games per (leaf, bucket pair, continuation pair)")
  ap.add_argument("--full-known-games", type=int, default=16,
                  help="with --full-rnr-p: games against Slumbot per (leaf, bucket pair, continuation)")
  ap.add_argument("--full-cache-dir", default=None,
                  help="with --full-rnr-p: preflop solve and leaf caches, shared across runs")
  ap.add_argument("--full-games-per-call", type=int, default=16384,
                  help="with --full-rnr-p: rollout games per batched call (more on a GPU)")
  ap.add_argument("--full-alt", choices=["cbv", "prof_cf", "cbv_prev", "cbv_min"], default="cbv",
                  help="with --full-rnr-p: the gadget's alternative values: the CBV against our "
                       "range at the blueprint, the previous solve's profile value per card, the "
                       "CBV against our previous solve, or the smaller of the two CBVs "
                       "(rnr_full.py, notes/subgame_cfv_options.md)")
  ap.add_argument("--no-solve-cache", action="store_true", help="with --full-rnr-p")
  ap.add_argument("--no-leaf-cache", action="store_true", help="with --full-rnr-p")
  ap.add_argument("--free-buckets", type=int, default=8,
                  help="with --rnr-p: opponent-hand buckets of the free branch's leaf values")
  ap.add_argument("--free-games", type=int, default=16,
                  help="with --rnr-p: rollouts per (leaf, bucket, continuation pair) in the free "
                       "branch")
  ap.add_argument("--duplicate", action="store_true",
                  help="with --opponent local, random or always_call: hands 2k and 2k+1 replay "
                       "one deal with the seats and cards swapped (policy_gradient/duplicate.py)")
  args = ap.parse_args()
  if args.duplicate and args.opponent == "slumbot":
    ap.error("--duplicate needs a local opponent: slumbot.com deals the cards")
  if args.min_interval < 0.5:
    ap.error("--min-interval below 0.5 s would overload the Slumbot server")

  if args.lbr:
    if args.resolve or args.exploiter:
      ap.error("--lbr replaces --resolve and --exploiter")
    if args.opponent == "random":
      ap.error("--lbr has no model of the random opponent")
    if args.save_solves or args.trace_refusals:
      ap.error("--lbr solves nothing and rolls nothing out")
  elif args.opponent == "always_call":
    ap.error("--opponent always_call is only for --lbr")
  if args.model == "slumbot" and not args.resolve:
    ap.error("--model slumbot needs --resolve")
  if args.save_solves and args.model != "slumbot":
    ap.error("--save-solves needs --model slumbot")
  if args.call_streets and args.model != "slumbot" and not args.lbr:
    ap.error("--call-streets needs --model slumbot or --lbr")
  if args.trace_refusals and args.model != "slumbot":
    ap.error("--trace-refusals needs --model slumbot")
  if args.full_rnr_p is not None and (args.model != "slumbot" or args.rnr_p is not None):
    ap.error("--full-rnr-p needs --resolve --model slumbot and excludes --rnr-p")
  if args.rnr_p is not None and (args.model != "slumbot" or args.leaf_mode != "rollouts"):
    ap.error("--rnr-p needs --resolve --model slumbot --leaf-mode rollouts")
  if args.lbr:
    from ...cfr import equity
    from . import lbr
    ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
    if args.opponent == "always_call":
      agent = lbr.LBRAgent(args.run_dir, args.checkpoint, args.params, ev, None, bets=args.lbr,
                           call_streets=args.call_streets)
      agent.model = lbr.AlwaysCallModel(agent.env.num_actions)
    else:
      agent = lbr.SlumbotLBRAgent(args.run_dir, args.checkpoint, args.params, ev,
                                  bets=args.lbr, call_streets=args.call_streets,
                                  seed=args.seed)
  elif args.resolve:
    from ...cfr import equity
    from ..resolving import ResolvingAgent
    cls = ResolvingAgent
    if args.model == "slumbot":
      from .agent import SlumbotResolvingAgent as cls
    extra = {"call_streets": args.call_streets} if args.model == "slumbot" else {}
    if args.seed_rule is not None:
      extra["seed_rule"] = args.seed_rule
    if args.full_rnr_p is not None:
      from .rnr_full_agent import SlumbotFullRNRAgent as cls
      extra.update(p=args.full_rnr_p, n_buckets=args.full_buckets,
                   free_games=args.full_free_games, known_games=args.full_known_games,
                   cache_dir=args.full_cache_dir, solve_cache=not args.no_solve_cache,
                   leaf_cache=not args.no_leaf_cache, games_per_call=args.full_games_per_call,
                   alt_kind=args.full_alt)
    if args.rnr_p is not None:
      from .rnr_agent import SlumbotRNRAgent as cls
      extra.update(p=args.rnr_p, free_buckets=args.free_buckets, free_games=args.free_games)
      print(f"UNSAFE per-hand RNR re-solving, p = {args.rnr_p} (notes/hunl_unsafe_rnr.md)",
            flush=True)
    agent = cls(args.run_dir, args.checkpoint, args.params,
                equity.preflop_ev_matrix(n_boards=200_000, progress=False),
                depth=args.depth, leaf_games=args.leaf_games, iters=args.cfr_iters,
                seed=args.seed, leaf_mode=args.leaf_mode, **extra)
  elif args.exploiter:
    # Imported here because exploiter imports this module.
    from ..exploiter import ExploiterAgent
    agent = ExploiterAgent(args.run_dir, args.checkpoint, args.params, args.exploiter,
                           seed=args.seed + 2)
  else:
    agent = TreeAgent(args.run_dir, args.checkpoint, args.params)
  tag = (f"lbr_{args.lbr}_c{args.call_streets}_" if args.lbr
         else f"rnr_unsafe_p{args.rnr_p:g}_" if args.rnr_p is not None
         else f"rnr_full_p{args.full_rnr_p:g}_" if args.full_rnr_p is not None
         else "resolve_slumbot_" if args.model == "slumbot" else "resolve_" if args.resolve
         else "exploiter_" if args.exploiter else "")
  out = args.out or os.path.join(
    args.run_dir, args.opponent,
    f"{tag}{args.params}_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl",
  )
  os.makedirs(os.path.dirname(out), exist_ok=True)
  if args.save_solves:
    from .offline_aivat import solves_dir
    agent.solves_dir = solves_dir(out)
    os.makedirs(agent.solves_dir, exist_ok=True)
  if args.trace_refusals:
    agent.rollouts.refusal_log = []
  if args.opponent == "random":
    # Imported here because random_opponent imports this module.
    from .random_opponent import RandomOpponent
    client = RandomOpponent(agent.bins, seed=args.seed + 1, duplicate=args.duplicate)
  elif args.opponent == "local":
    from .local import LocalSlumbot
    client = LocalSlumbot(seed=args.seed + 1, duplicate=args.duplicate)
  elif args.opponent == "always_call":
    from .lbr import AlwaysCallOpponent
    client = AlwaysCallOpponent(seed=args.seed + 1, duplicate=args.duplicate)
  else:
    client = SlumbotClient(min_interval=args.min_interval)
    username = os.environ.get("SLUMBOT_USERNAME")
    password = os.environ.get("SLUMBOT_PASSWORD")
    if username and password:
      client.login(username, password)
  rng = np.random.default_rng(args.seed)
  print(f"{agent.checkpoint} (step {agent.step}, {args.params}) → {out}", flush=True)

  total, t0, results = 0, time.monotonic(), []
  with open(out, "a") as f:
    for h in range(args.hands):
      try:
        hand = play_hand(client, agent, rng)
      except SlumbotError as e:
        print(f"hand {h}: {e}; stopping", flush=True)
        break
      hand.update(hand=h, checkpoint=agent.checkpoint, step=agent.step, params=args.params,
                  opponent=args.opponent)
      if args.duplicate:
        hand["pair"] = h // 2
      if args.opponent == "local":
        # Hidden from the agent; kept for checks after play.
        hand["u"] = client.u
      results.append((h, hand["winnings"]))
      f.write(json.dumps(hand) + "\n")
      f.flush()
      total += hand["winnings"]
      pos = "BB" if hand["client_pos"] == 0 else "SB"
      print(f"hand {h:4d} {pos} {''.join(hand['hole_cards'])} {hand['action']:<40} "
            f"{hand['winnings']:+7d}  total {total:+8d}  "
            f"({1000 * total / BIG_BLIND / (h + 1):+.0f} mbb/hand, "
            f"{time.monotonic() - t0:.0f}s, {client.n_requests} requests)", flush=True)
  if hasattr(agent, "summary"):
    print(agent.summary(), flush=True)
  if args.duplicate:
    from ..duplicate import report_duplicate
    print("duplicate pairs (mbb/hand, ±95%; std in BB/hand):")
    report_duplicate([(h, 1000 * w / BIG_BLIND) for h, w in results], "winnings")
  if args.opponent == "local":
    print(f"local Slumbot: {client.stats['moves']} moves, {len(client.stats['refused'])} "
          f"refused {client.stats['refused'][:3]}", flush=True)


if __name__ == "__main__":
  main()
