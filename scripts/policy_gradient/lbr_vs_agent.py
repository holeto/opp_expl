"""Local best response (fcpa) against the blueprint or the UNSAFE per-hand RNR agent, in the env.

  uv run python scripts/policy_gradient/lbr_vs_agent.py play RUN_DIR --agent blueprint --particles 0 ...
  SLUMBOT_DIR=... uv run python scripts/policy_gradient/lbr_vs_agent.py play RUN_DIR --agent rnr --rnr-p 0.2 ...
  uv run python scripts/policy_gradient/lbr_vs_agent.py validate RUN_DIR
  SLUMBOT_DIR=... uv run python scripts/policy_gradient/lbr_vs_agent.py oracle-check RUN_DIR
  SLUMBOT_DIR=... uv run python scripts/policy_gradient/lbr_vs_agent.py precompute RUN_DIR --from 0 --to 1326

LBR is ``validate_lbr.EnvLBRAgent``: the decision code that played LocalSlumbot,
with the env as the game. Its opponent model is the blueprint's exact range
(``--particles 0``, blueprint only) or a ``particle_lbr.ParticleRange`` of K
sampled agent hands. The agent plays the other seat through the same oracle
the particles use, with its true hand, so its play is what the particles
assume. Seats alternate and, with ``--duplicate``, hands 2k and 2k+1 replay
one deal with the seats swapped and the agent's uniforms shared.

The RNR agent is ``SlumbotRNRAgent``'s resolver (Slumbot's model, rollouts
against Slumbot in real chips, 500 DCFR iterations, depth 4), UNSAFE
(``notes/hunl_unsafe_rnr.md``), with one fixed seed (``--agent-seed``) for
every task, so that every task evaluates the same strategy.

``validate`` (local): with every compatible hand as a particle and the
blueprint as the oracle, LBR's range and fold probabilities must equal the
exact model's. ``oracle-check`` (needs Slumbot): the RNR oracle, with forks,
state swapping and the preflop cache, must play the true hand bit for bit like
a plain ``RNRResolver``, also when the cache is warm.

``precompute`` fills the RNR agent's preflop cache for a block of hands at the
nodes every LBR hand reaches: the agent as SB at the root, and as BB facing
LBR's limp, pot raise or all-in. Without it, every particle would re-solve
those nodes until the cache warmed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lbr import EnvLBRAgent  # noqa: E402

from oppex.cfr import equity  # noqa: E402
from oppex.cfr.cards import HAND_INDEX  # noqa: E402
from oppex.envs.betting import FOLD  # noqa: E402
from oppex.policy_gradient.blueprint import PLURIBUS_FACTOR  # noqa: E402
from oppex.policy_gradient.particle_lbr import BlueprintOracle, ParticleRange, RNROracle  # noqa: E402
from oppex.policy_gradient.resolving import OpponentModel, _view  # noqa: E402


def make_rnr(bp, ev, args):
  # The resolver of SlumbotRNRAgent, with a fixed seed.
  from oppex.policy_gradient.rnr_resolving import RNRResolver
  from oppex.policy_gradient.slumbot.model import SlumbotModel
  from oppex.policy_gradient.slumbot.rollouts import SlumbotRollouts
  model = SlumbotModel(bp.env.rules)
  rollouts = SlumbotRollouts(bp, model, n_games=args.leaf_games, chunk=32,
                             factor=PLURIBUS_FACTOR, real_chips=True)
  return RNRResolver(bp, ev, args.rnr_p, free_buckets=args.free_buckets,
                     free_games=args.free_games, depth=args.depth, iters=args.cfr_iters,
                     seed=args.agent_seed, model=model, rollouts=rollouts,
                     terminal_fn=model.real_terminal_payoffs,
                     leaf_payoff_fn=model.real_checkdown_payoffs)


def cache_tag(args) -> str:
  return (f"rnr_unsafe_p{args.rnr_p:g}_seed{args.agent_seed}_b{args.free_buckets}_g"
          f"{args.free_games}_it{args.cfr_iters}_d{args.depth}_lg{args.leaf_games}")


def make_oracle(lbr, ev, args):
  if args.agent == "blueprint":
    return BlueprintOracle(lbr)
  cache = os.path.join(args.cache_dir, cache_tag(args)) if args.cache_dir else None
  return RNROracle(make_rnr(lbr, ev, args), cache)


# ── The match ────────────────────────────────────────────────────────────────


def play(lbr, oracle, particles, n_hands: int, seed: int, duplicate: bool, log=None,
         compare_exact: bool = False, progress: bool = True, agent_log=None) -> list[dict]:
  """LBR against the agent; one record per hand, also written to ``log``.

  ``particles`` None keeps LBR's own (exact blueprint) model. With
  ``compare_exact``, each LBR decision's range and fold probabilities are
  compared with the blueprint's exact ones (``validate``). ``agent_log``
  collects the agent's decisions (state, history, board, probs).
  """
  env = lbr.env
  apply = jax.jit(lambda s, a: env.apply_action(s, jnp.full((2,), a, jnp.int32)))
  exact = OpponentModel(lbr) if compare_exact else None
  worst = {"range": 0.0, "fold": 0.0}
  recs, t_start = [], time.time()
  for i in range(n_hands):
    deal = i // 2 if duplicate else i
    s = env.init_state(jax.random.fold_in(jax.random.PRNGKey(seed), deal))
    seat = i % 2
    opp = 1 - seat
    hole = np.asarray(s.hole_cards)
    lbr_cards = [int(c) for c in hole[seat]]
    agent_cards = sorted(int(c) for c in hole[opp])
    h_true = int(HAND_INDEX[agent_cards[0], agent_cards[1]])
    u = np.random.default_rng([seed, deal]).random(env.max_length + 1)
    oracle.new_hand()
    agent_state = oracle.new_state(opp, agent_cards)
    if particles is not None:
      particles.new_hand(lbr_cards, opp, np.random.default_rng([seed, deal, 7]))
      lbr.model = particles
    s0_stats = dict(oracle.stats)
    t0 = time.time()
    payoff, decisions = 0.0, []
    while not bool(s.done):
      history, board = _view(s, seat)
      if int(s.cur_player) == seat:
        atom, decided = lbr.decide(s, seat)
        if decided:
          r = lbr.lbr_inputs["range"]
          rec = dict(lbr._lbr_rec, history=history,
                     true_share=float(r[h_true] / r.sum()) if r.sum() > 0 else None)
          if particles is not None and particles.diag:
            rec.update(particles.diag[-1])
          if exact is not None:
            r_ex, _ = exact.belief(env.rules, history, lbr_cards, board, seat)
            worst["range"] = max(worst["range"], float(np.abs(r - r_ex).max()))
            for a, (_, fold) in lbr.lbr_inputs["bets"].items():
              f_ex = exact.probs([tuple(history) + (a,)], lbr_cards, board, seat)[0, :, FOLD]
              m = r_ex > 0
              worst["fold"] = max(worst["fold"], float(np.abs(fold[m] - f_ex[m]).max()))
          decisions.append(rec)
        if particles is not None:
          particles.lbr_acted(history, atom)
      else:
        p = oracle.probs(agent_state, history, board)
        if agent_log is not None:
          agent_log.append((i, agent_state.seat, agent_state.cards, tuple(history), list(board),
                            np.array(p)))
        # Inverse CDF; side="right" never lands on an atom of probability 0.
        cdf = np.cumsum(p)
        atom = int(min(np.searchsorted(cdf, u[int(s.step)] * cdf[-1], side="right"),
                       np.flatnonzero(p > 0)[-1]))
        if particles is not None:
          particles.observe(history, atom, board)
      s, rewards, _, _ = apply(s, atom)
      payoff += float(np.asarray(rewards)[seat]) * env.starting_stack
    rec = {"hand": i, "seat": seat, "lbr_cards": lbr_cards, "agent_cards": agent_cards,
           "board": [int(c) for c in np.asarray(s.board)], "history": _view(s, seat)[0],
           "payoff": payoff, "mbb": payoff / env.big_blind * 1000.0, "lbr": decisions,
           "agent_solves": oracle.stats["solves"] - s0_stats["solves"],
           "agent_cache_hits": oracle.stats["cache_hits"] - s0_stats["cache_hits"],
           "agent_seconds": oracle.stats["seconds"] - s0_stats["seconds"],
           "seconds": time.time() - t0}
    if duplicate:
      rec["pair"] = deal
    recs.append(rec)
    if log is not None:
      log.write(json.dumps(rec) + "\n")
      log.flush()
    if progress:
      m = np.array([x["mbb"] for x in recs])
      print(f"hand {i:4d} LBR seat {seat} {rec['mbb']:+9.0f} mbb | mean {m.mean():+8.0f} ± "
            f"{1.96 * m.std() / np.sqrt(len(m)) if len(m) > 1 else 0:6.0f} | solves "
            f"{rec['agent_solves']} (cache {rec['agent_cache_hits']}), {rec['seconds']:6.0f} s "
            f"({time.time() - t_start:.0f} s total)", flush=True)
  if compare_exact:
    print(f"  largest |Δ| against the exact model: range {worst['range']:.1e}, fold "
          f"{worst['fold']:.1e}")
    assert worst["range"] < 1e-6 and worst["fold"] < 1e-6
  return recs


# ── Checks ───────────────────────────────────────────────────────────────────


def validate(lbr, ev, args):
  # Check 1: every compatible hand as a particle, blueprint oracle.
  oracle = BlueprintOracle(lbr)
  particles = ParticleRange(oracle, lbr.env.rules, n_particles=None, eps=0.0)
  play(lbr, oracle, particles, args.hands, args.seed, True, compare_exact=True)


def oracle_check(lbr, ev, args):
  # Check 2: the RNR oracle (forks, swaps, cache) against a plain resolver.
  args.agent = "rnr"
  with tempfile.TemporaryDirectory(dir=args.tmp_dir) as tmp:
    args.cache_dir = tmp
    logs = []
    for rep in range(2):
      oracle = make_oracle(lbr, ev, args)
      particles = ParticleRange(oracle, lbr.env.rules, n_particles=args.particles)
      log = []
      play(lbr, oracle, particles, args.hands, args.seed, True, agent_log=log)
      print(f"  run {rep}: {oracle.stats}")
      logs.append(log)
  plain = make_rnr(lbr, ev, args)
  n, bad, last = 0, 0, None
  for i, seat, cards, history, board, p in logs[0]:
    if last != i:
      plain.new_hand(seat, cards)
      plain._E = {}
      last = i
    q, _ = plain.probs(history, board, len(p))
    n += 1
    bad += int(not np.array_equal(p, q))
  same = len(logs[0]) == len(logs[1]) and all(
    a[:4] == b[:4] and np.array_equal(a[5], b[5]) for a, b in zip(*logs))
  print(f"  {n} agent decisions: {bad} differ from a plain RNRResolver; warm-cache rerun "
        f"identical: {same}")
  assert bad == 0 and same


def precompute(lbr, ev, args):
  # The agent's preflop solves at the nodes every LBR hand reaches.
  from oppex.cfr.cards import HAND_CARDS
  from oppex.envs.betting import ALL_IN, CALL, NUM_POINT_ATOMS
  args.agent = "rnr"
  oracle = make_oracle(lbr, ev, args)
  pot = NUM_POINT_ATOMS + [float(b) for b in lbr.bins].index(1.0)
  nodes = [(0, ()), (1, (CALL,)), (1, (pot,)), (1, (ALL_IN,))]
  t0 = time.time()
  for h in range(args.lo, args.hi):
    for seat, history in nodes:
      oracle.probs(oracle.new_state(seat, HAND_CARDS[h]), history, [])
    print(f"hand {h}: {oracle.stats['solves']} solves, {oracle.stats['cache_hits']} cached, "
          f"{time.time() - t0:.0f} s", flush=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("what", choices=("play", "validate", "oracle-check", "precompute"))
  ap.add_argument("run_dir")
  ap.add_argument("--agent", choices=("blueprint", "rnr"), default="blueprint")
  ap.add_argument("--rnr-p", type=float, default=0.2)
  ap.add_argument("--free-buckets", type=int, default=8)
  ap.add_argument("--free-games", type=int, default=16)
  ap.add_argument("--cfr-iters", type=int, default=500)
  ap.add_argument("--depth", type=int, default=4)
  ap.add_argument("--leaf-games", type=int, default=128)
  ap.add_argument("--agent-seed", type=int, default=2000,
                  help="the RNR agent's rollout seed, the same for every task")
  ap.add_argument("--particles", type=int, default=32,
                  help="sampled agent hands; 0 = the blueprint's exact range (blueprint only)")
  ap.add_argument("--eps", type=float, default=1e-3,
                  help="particles below eps × the largest weight are dropped")
  ap.add_argument("--hands", type=int, default=10)
  ap.add_argument("--seed", type=int, default=3000, help="deals and the agent's uniforms")
  ap.add_argument("--no-duplicate", action="store_true")
  ap.add_argument("--cache-dir", default="checkpoints/qmmd_hunl_560k/lbr_cache",
                  help="preflop tables of the RNR agent, shared across tasks")
  ap.add_argument("--tmp-dir", default=None, help="oracle-check: where its temporary cache goes")
  ap.add_argument("--out", help="JSONL log of play")
  ap.add_argument("--from", dest="lo", type=int, default=0, help="precompute: first hand index")
  ap.add_argument("--to", dest="hi", type=int, default=1326, help="precompute: end hand index")
  args = ap.parse_args()

  ev = equity.preflop_ev_matrix(n_boards=200_000, progress=False)
  lbr = EnvLBRAgent(args.run_dir, ev, "fcpa", 0)
  if args.what == "validate":
    validate(lbr, ev, args)
  elif args.what == "oracle-check":
    oracle_check(lbr, ev, args)
  elif args.what == "precompute":
    precompute(lbr, ev, args)
  else:
    if args.agent == "rnr":
      if args.particles <= 0:
        raise SystemExit("--agent rnr needs --particles > 0: its exact range is unknown")
      print(f"UNSAFE per-hand RNR agent, p = {args.rnr_p} (notes/hunl_unsafe_rnr.md)", flush=True)
    oracle = make_oracle(lbr, ev, args)
    particles = (None if args.particles <= 0
                 else ParticleRange(oracle, lbr.env.rules, args.particles, args.eps))
    out = open(args.out, "a") if args.out else None
    recs = play(lbr, oracle, particles, args.hands, args.seed, not args.no_duplicate, log=out)
    m = np.array([r["mbb"] for r in recs])
    print(f"LBR fcpa against the {args.agent}"
          + (f" (UNSAFE RNR p = {args.rnr_p})" if args.agent == "rnr" else "")
          + f": {m.mean():+.0f} ± {1.96 * m.std() / np.sqrt(len(m)):.0f} mbb/hand over "
          f"{len(m)} hands; agent solves {oracle.stats}")
  print("done")


if __name__ == "__main__":
  main()
