"""The Slumbot re-solver with full-range (joint, safe) RNR re-solving.

``SlumbotFullRNRAgent`` is ``SlumbotResolvingAgent`` (Slumbot's exact model,
the real game's strings) whose resolver is ``rnr_full.FullRNRResolver``: every
solve covers all of our hands, with weight ``p`` on Slumbot's model and ``1 − p``
on a free opponent behind the Resolve gadget. See ``rnr_full.py`` for the leaf
tables, the caches and the simplifications of this first version.
"""

from __future__ import annotations

from ..rnr_full import FullRNRResolver
from .agent import SlumbotResolvingAgent
from .model import SlumbotModel
from .rollouts import SlumbotRollouts


class SlumbotFullRNRAgent(SlumbotResolvingAgent):
  """``SlumbotResolvingAgent`` with ``FullRNRResolver``."""

  resolver_cls = FullRNRResolver

  def __init__(self, run_dir, checkpoint, which, ev, p: float, n_buckets: int = 8,
               free_games: int = 8, known_games: int = 16, cache_dir: str | None = None,
               solve_cache: bool = True, leaf_cache: bool = True, games_per_call: int = 16384,
               alt_kind: str = "cbv", **kw) -> None:
    # Read by _resolver_kw, which the parent's constructor calls.
    self._full = {"p": float(p), "n_buckets": int(n_buckets), "free_games": int(free_games),
                  "known_games": int(known_games), "cache_dir": cache_dir,
                  "solve_cache": bool(solve_cache), "leaf_cache": bool(leaf_cache),
                  "games_per_call": int(games_per_call), "alt_kind": alt_kind}
    super().__init__(run_dir, checkpoint, which, ev, **kw)

  def _resolver_kw(self, kw: dict) -> dict:
    kw = dict(kw)
    self.model = SlumbotModel(self.env.rules)
    g = self._full["known_games"]
    gpc = self._full["games_per_call"]
    self.rollouts = SlumbotRollouts(self, self.model, n_games=g, chunk=max(32, gpc // g),
                                    real_chips=True)
    for k in ("leaf_games", "chunk_leaves", "leaf_mode", "seed_rule"):
      kw.pop(k, None)
    return {**kw, **self._full, "model": self.model, "rollouts": self.rollouts}

  def hand_info(self) -> dict:
    info = super().hand_info()
    info["full_rnr"] = {k: v for k, v in self._full.items() if k != "cache_dir"}
    return info
