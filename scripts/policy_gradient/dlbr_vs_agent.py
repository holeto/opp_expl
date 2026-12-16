"""Depth-limited best response (DLBR) against the full-range RNR agent, in the env.

  SLUMBOT_DIR=... uv run python scripts/policy_gradient/dlbr_vs_agent.py play RUN_DIR --p 0.2 \\
      --hands 250 --seed 3000 --out OUT.jsonl
  uv run python scripts/policy_gradient/dlbr_vs_agent.py check RUN_DIR --p 0 --hands 4 ...

**The agent** is the full-range (safe) RNR re-solver of the Slumbot runs
(``rnr_full.FullRNRResolver``: Slumbot's model with weight p, the Resolve
gadget against a free opponent with weight 1 − p, CBV alternative values),
built as ``SlumbotFullRNRAgent`` builds it, with one fixed seed
(``--agent-seed``) for every task so that every task evaluates the same
strategy. Here it plays the env, so its model never sees Slumbot's real
strings and conditions on the env's atoms alone.

**The exploiter** is base-fix's re-solver (``resolving.Resolver``: depth 4,
single-hand infoset CFR, 500 iterations, 4 biased blueprint continuations at
the leaves, 128 rollouts per leaf and continuation) with the agent as its
exact opponent model (``full_rnr_oracle.AgentModel``). Its leaf rollouts
assume the agent plays the blueprint after a leaf: the agent's real play there
would need a solve per state. Agent decisions inside the exploiter's subgame
are the agent's own solves, made where the agent would make them; deep ones
the agent reaches with less than ``--min-mass`` of its range are the
blueprint (``full_rnr_oracle``). Whatever the exploiter assumes, the hand is
played against the real agent, so the winnings are a lower bound on the
agent's exploitability in the env's abstraction (its bet sizes).

**Deals.** Hand ``i`` deals ``init_state(fold_in(PRNGKey(seed), deal))``; with
``--duplicate`` (default) hands 2k and 2k+1 share deal k with the players'
seats swapped, and both players draw their actions from uniforms shared by
the pair.

**Resuming.** With ``--resume`` a run continues the hands already in ``--out``.
A hand depends on the seed and its index alone, except for the exploiter's
rollout seeds, which count its solves over the whole run; the count is read
off the log, so a resumed run plays the hands an uninterrupted one would.

``check`` (local or cluster) plays a few hands, then replays the agent's
decisions with a plain ``FullRNRResolver`` of the same settings and no
caches: its probabilities must equal what the agent played (bit for bit on a
CPU; on a GPU solves are not bit-reproducible, so the largest difference is
reported).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from oppex.cfr import equity
from oppex.policy_gradient.blueprint import Blueprint
from oppex.policy_gradient.full_rnr_oracle import AgentModel, FullRNROracle
from oppex.policy_gradient.resolving import Resolver, _view
from oppex.policy_gradient.rnr_full import ALT_KINDS, FullRNRResolver


def make_agent(bp, ev, args, cache: bool = True) -> FullRNRResolver:
  # The resolver of SlumbotFullRNRAgent, with a fixed seed. The model and the
  # rollouts against Slumbot are only built when p > 0.
  model = rollouts = None
  if args.p > 0:
    from oppex.policy_gradient.slumbot.model import SlumbotModel
    from oppex.policy_gradient.slumbot.rollouts import SlumbotRollouts
    model = SlumbotModel(bp.env.rules)
    g, gpc = args.full_known_games, args.full_games_per_call
    rollouts = SlumbotRollouts(bp, model, n_games=g, chunk=max(32, gpc // g), real_chips=True)
  return FullRNRResolver(bp, ev, args.p, model=model, rollouts=rollouts,
                         n_buckets=args.full_buckets, free_games=args.full_free_games,
                         known_games=args.full_known_games, iters=args.cfr_iters,
                         depth=args.depth, seed=args.agent_seed,
                         cache_dir=args.full_cache_dir if cache else None,
                         solve_cache=cache, leaf_cache=cache,
                         games_per_call=args.full_games_per_call, alt_kind=args.full_alt)


def make_exploiter(bp, ev, model, args) -> Resolver:
  # Base-fix's resolver against the agent; its leaf rollouts play the agent
  # as the blueprint.
  return Resolver(bp, ev, depth=args.exploiter_depth, leaf_games=args.leaf_games,
                  iters=args.exploiter_iters, seed=args.seed, model=model)


# ── The match ────────────────────────────────────────────────────────────────


def _draw(p, u) -> int:
  # Inverse CDF; side="right" never lands on an atom of probability 0.
  cdf = np.cumsum(p)
  return int(min(np.searchsorted(cdf, u * cdf[-1], side="right"), np.flatnonzero(p > 0)[-1]))


def _settings(args) -> dict:
  # Everything that decides how a hand is played; not how many, nor where the
  # files are.
  return {k: v for k, v in vars(args).items()
          if k not in ("what", "hands", "out", "resume", "full_cache_dir")}


def load_played(path: str, args) -> list[dict]:
  # The hands already in the log at `path`, [] if there are none. A last line
  # cut off by a kill is removed from the file, and its hand is played again.
  # Raises if the log was played with other settings (`<path>.args.json`).
  recs = []
  if os.path.exists(path):
    with open(path) as f:
      lines = f.readlines()
    whole = [x for x in lines if x.endswith("\n")]
    recs = [json.loads(x) for x in whole]
    if [r["hand"] for r in recs] != list(range(len(recs))):
      raise ValueError(f"{path} does not hold hands 0 .. {len(recs) - 1} in order")
    if len(whole) < len(lines):
      with open(path + ".tmp", "w") as f:
        f.writelines(whole)
      os.replace(path + ".tmp", path)

  side = path + ".args.json"
  if recs:
    with open(side) as f:
      old = json.load(f)
    # An option newer than the log was at its default when the log was played.
    if {"full_alt": "cbv", **old} != _settings(args):
      raise ValueError(f"{path} was played with other settings: {old}")
  else:
    with open(side, "w") as f:
      json.dump(_settings(args), f)
  return recs


def play(bp, oracle, model, exploiter, n_hands: int, seed: int, duplicate: bool, log=None,
         agent_log=None, played=()) -> list[dict]:
  """DLBR against the agent; one record per hand, also written to ``log``.

  ``played`` holds the records of the first hands, from a run to be continued;
  they are returned with the new ones.

  ``agent_log`` collects the agent's real decisions (hand, seat, cards,
  history, board, probs).
  """
  env = bp.env
  apply = jax.jit(lambda s, a: env.apply_action(s, jnp.full((2,), a, jnp.int32)))
  recs, t_start = list(played), time.time()
  # The exploiter seeds its rollouts by the number of solves so far.
  exploiter.n_solves = sum(len(r["exploiter_solves"]) for r in recs)
  for i in range(len(recs), n_hands):
    deal = i // 2 if duplicate else i
    s = env.init_state(jax.random.fold_in(jax.random.PRNGKey(seed), deal))
    seat = i % 2
    opp = 1 - seat
    hole = np.asarray(s.hole_cards)
    ex_cards = sorted(int(c) for c in hole[seat])
    ag_cards = sorted(int(c) for c in hole[opp])
    rng = np.random.default_rng([seed, deal])
    u = {opp: rng.random(env.max_length + 1), seat: rng.random(env.max_length + 1)}
    oracle.new_hand(opp, ag_cards)
    exploiter.new_hand(seat, ex_cards)
    model.approx = []
    s0 = dict(oracle.stats)
    t0 = time.time()
    payoff = 0.0
    while not bool(s.done):
      cur = int(s.cur_player)
      history, board = _view(s, cur)
      if cur == seat:
        p, _ = exploiter.probs(history, board, env.num_actions)
      else:
        p = oracle.play_probs(history, board)
        if agent_log is not None:
          agent_log.append((i, opp, tuple(ag_cards), tuple(history), list(board), np.array(p)))
      s, rewards, _, _ = apply(s, _draw(p, u[cur][int(s.step)]))
      payoff += float(np.asarray(rewards)[seat]) * env.starting_stack
    roots = [m for a in model.approx for m in a["roots"].values()]
    agent_solves = list(oracle.solve_log.values())
    rec = {
      "hand": i, "seat": seat, "exploiter_cards": ex_cards, "agent_cards": ag_cards,
      "board": [int(c) for c in np.asarray(s.board)], "history": _view(s, seat)[0],
      "payoff": payoff, "mbb": payoff / env.big_blind * 1000.0,
      "exploiter_solves": [{k: st[k] for k in ("history", "street", "nodes", "leaves", "value",
                                               "gap", "t_total")} for st in exploiter.log],
      "approx": {"exploiter_solves": len(model.approx),
                 "nodes": sum(a["nodes"] for a in model.approx), "lines": len(roots),
                 "max_mass": max(roots, default=0.0), "mass": float(sum(roots))},
      "agent": {"solves": oracle.stats["solves"] - s0["solves"],
                "real_solves": sum(st["real"] for st in agent_solves),
                "cached_solves": oracle.stats["cached_solves"] - s0["cached_solves"],
                "seconds": oracle.stats["seconds"] - s0["seconds"],
                "by_street": {str(b): sum(st["street"] == b for st in agent_solves)
                              for b in (0, 3, 4, 5)},
                "model_failures": sum(len(st.get("model_failures", [])) for st in agent_solves),
                "t": {k: float(sum(st.get(k) or 0.0 for st in agent_solves if not st["cached"]))
                      for k in ("t_known_reach", "t_free_leaves", "t_known_leaves", "t_alt",
                                "t_cfr", "t_total")},
                "list": [{"history": st["history"], "street": st["street"], "real": st["real"],
                          "cached": st["cached"], "t_total": st["t_total"]}
                         for st in agent_solves]},
      "seconds": time.time() - t0,
    }
    if duplicate:
      rec["pair"] = deal
    recs.append(rec)
    if log is not None:
      log.write(json.dumps(rec) + "\n")
      log.flush()
    m = np.array([x["mbb"] for x in recs])
    print(f"hand {i:4d} exploiter seat {seat} {rec['mbb']:+9.0f} mbb | mean {m.mean():+8.0f} ± "
          f"{1.96 * m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else 0:6.0f} | agent solves "
          f"{rec['agent']['solves']} ({rec['agent']['real_solves']} played, "
          f"{rec['agent']['cached_solves']} cached), approx {rec['approx']['nodes']} nodes, "
          f"{rec['seconds']:5.0f} s ({time.time() - t_start:.0f} s total)", flush=True)
  return recs


# ── Check ────────────────────────────────────────────────────────────────────


def check(bp, ev, args):
  # Play without caches, then replay the agent's decisions with a plain resolver.
  oracle = FullRNROracle(make_agent(bp, ev, args, cache=False))
  model = AgentModel(oracle, bp, args.min_mass)
  log = []
  play(bp, oracle, model, make_exploiter(bp, ev, model, args), args.hands, args.seed,
       not args.no_duplicate, agent_log=log)
  plain = make_agent(bp, ev, args, cache=False)
  n, bad, worst, last = 0, 0, 0.0, None
  for i, seat, cards, history, board, p in log:
    if last != i:
      plain.new_hand(seat, cards)
      if plain.model is not None:
        plain.model.new_hand()
      last = i
    q, _ = plain.probs(history, board, len(p))
    n += 1
    bad += int(not np.array_equal(p, q))
    worst = max(worst, float(np.abs(p - q).max()))
  print(f"{n} agent decisions: {bad} differ from a plain FullRNRResolver, largest difference "
        f"{worst:.1e}")
  if jax.default_backend() == "cpu":
    assert bad == 0, "the oracle changes the agent's play"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("what", choices=("play", "check"))
  ap.add_argument("run_dir")
  # The agent (SlumbotFullRNRAgent's defaults and the 100k run's settings).
  ap.add_argument("--p", type=float, default=0.2, help="the agent's weight on Slumbot's model")
  ap.add_argument("--full-buckets", type=int, default=8)
  ap.add_argument("--full-free-games", type=int, default=8)
  ap.add_argument("--full-known-games", type=int, default=16)
  ap.add_argument("--full-games-per-call", type=int, default=16384)
  ap.add_argument("--full-alt", choices=ALT_KINDS, default="cbv",
                  help="the agent's alternative values (rnr_full.py)")
  ap.add_argument("--cfr-iters", type=int, default=500, help="the agent's DCFR iterations")
  ap.add_argument("--depth", type=int, default=4, help="the agent's subgame depth")
  ap.add_argument("--agent-seed", type=int, default=2000,
                  help="the agent's rollout seed, the same for every task")
  ap.add_argument("--full-cache-dir", default=None,
                  help="the agent's preflop solve and leaf cache, shared across tasks")
  # The exploiter (base-fix's resolver).
  ap.add_argument("--exploiter-depth", type=int, default=4)
  ap.add_argument("--exploiter-iters", type=int, default=500)
  ap.add_argument("--leaf-games", type=int, default=128,
                  help="the exploiter's rollouts per leaf and continuation")
  ap.add_argument("--min-mass", type=float, default=0.01,
                  help="agent mass below which a deep uncovered node is the blueprint")
  # The match.
  ap.add_argument("--hands", type=int, default=10)
  ap.add_argument("--seed", type=int, default=3000,
                  help="deals, both players' uniforms and the exploiter's rollouts")
  ap.add_argument("--no-duplicate", action="store_true")
  ap.add_argument("--out", help="JSONL log of play")
  ap.add_argument("--resume", action="store_true", help="continue the hands already in --out")
  args = ap.parse_args()
  if args.resume and not args.out:
    ap.error("--resume needs --out")

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  bp = Blueprint(args.run_dir)
  print(f"DLBR against the full-range RNR agent, p = {args.p}, agent seed {args.agent_seed}, "
        f"min mass {args.min_mass}, backend {jax.default_backend()}", flush=True)
  if args.what == "check":
    check(bp, ev, args)
  else:
    oracle = FullRNROracle(make_agent(bp, ev, args))
    model = AgentModel(oracle, bp, args.min_mass)
    played = load_played(args.out, args) if args.resume else []
    if played:
      print(f"resumed after {len(played)} hands", flush=True)
    out = open(args.out, "a") if args.out else None
    recs = play(bp, oracle, model, make_exploiter(bp, ev, model, args), args.hands, args.seed,
                not args.no_duplicate, log=out, played=played)
    m = np.array([r["mbb"] for r in recs])
    print(f"DLBR against the full-range RNR agent (p = {args.p}): {m.mean():+.0f} ± "
          f"{1.96 * m.std(ddof=1) / np.sqrt(len(m)):.0f} mbb/hand over {len(m)} hands; "
          f"agent {oracle.stats}")
  print("done")


if __name__ == "__main__":
  sys.exit(main())
