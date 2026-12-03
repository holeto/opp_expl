"""The Slumbot re-solver with per-hand RNR re-solving. **UNSAFE.**

``SlumbotRNRAgent`` is ``SlumbotResolvingAgent`` (base-fix: Slumbot's exact
model, real chips, rollouts against Slumbot) whose resolver also guards
against a free opponent with weight ``1 − p`` (``rnr_resolving.RNRResolver``).
Only the hand we hold is re-solved, with our other hands fixed at the
blueprint, which is why it is unsafe: ``notes/hunl_unsafe_rnr.md``. Every
hand record carries ``rnr: {p, unsafe: true}`` and each solve its
diagnostics.
"""

from __future__ import annotations

from ..rnr_resolving import UNSAFE_NOTE, RNRResolver
from .agent import SlumbotResolvingAgent


class SlumbotRNRAgent(SlumbotResolvingAgent):
  """``SlumbotResolvingAgent`` with ``RNRResolver``; UNSAFE."""

  resolver_cls = RNRResolver

  def __init__(self, run_dir, checkpoint, which, ev, p: float, free_buckets: int = 8,
               free_games: int = 16, **kw) -> None:
    # Read by _resolver_kw, which the parent's constructor calls.
    self._rnr = {"p": float(p), "free_buckets": int(free_buckets),
                 "free_games": int(free_games)}
    super().__init__(run_dir, checkpoint, which, ev, **kw)

  def _resolver_kw(self, kw: dict) -> dict:
    return {**super()._resolver_kw(kw), **self._rnr}

  def hand_info(self) -> dict:
    info = super().hand_info()
    info["rnr"] = {**self._rnr, "unsafe": True, "note": UNSAFE_NOTE}
    return info
