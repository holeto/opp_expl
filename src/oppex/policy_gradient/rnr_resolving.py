"""Per-hand RNR re-solving in HUNL: base-fix plus a free opponent. **UNSAFE.**

Decided 2026-11-26 as a first, cheap RNR for HUNL; why it is unsafe is in
``notes/hunl_unsafe_rnr.md``. In short: only the hand we hold is re-solved,
our other hands stay at the blueprint, and the free opponent best-responds to
that range. In play every hand is re-solved on its own, so the per-hand
gadget guarantees do not combine, and exploitability is not bounded.

``RNRResolver`` re-solves our hand ``h*`` for

  p · (base-fix game against the model) + (1 − p) · (Resolve gadget against a free opponent),

with the solver of ``oppex.cfr.rnr_row_cfr``. The known branch is the base-fix
solve unchanged (``Resolver``'s belief, reach, terminals and leaf rollouts).
The free branch lives on the same subgame tree, in the tree's chips:

* **Our side.** Our row ``h*`` with root reach ``rho``, the product of the
  probabilities we played this hand. Every other hand ``h0`` is a fixed row:
  its root reach is the blueprint's probability of our past actions, inside
  the subgame it plays the blueprint, and at leaves continuation 0 (the
  unbiased blueprint).
* **The opponent** is free per hand, with a gate at the root: FOLLOW, or
  TERMINATE for ``alt(h)`` per unit of our mass. ``alt`` is the opponent's
  best-response value in the subgame against our whole range at the
  blueprint (``h*`` included), the CBV of the blueprint as parent. Using the
  blueprint and not our earlier re-solve of ``h*`` as its parent is one more
  simplification.
* **Showdowns** pay ``stake · E`` with ``E`` the board's expected-sign matrix
  (``EV`` preflop, ``equity.board_sign_matrix`` after), cached per board.
* **Leaves** need values per opponent hand, because the free opponent
  best-responds per hand. Rolling out every opponent hand is far too costly,
  so opponent hands are bucketed (``free_buckets`` quantiles of their equity
  against our blueprint range at the root) and each (leaf, bucket) is rolled
  out ``free_games`` times per continuation pair (``FreeLeafRollouts``): our
  row against bucket hands for all 4×4 pairs, and our fixed rows (drawn from
  their reach) against bucket hands for the opponent's 4 continuations. A
  hand's value is its bucket's, times the exact mass of our fixed rows.
  This is an extra approximation and noisy; the opponent's max over its
  continuations is biased its way, which errs conservative.

Rollout seeds hash the state (``seed_rule="state"``), so our play is a fixed
function of (seat, hand, history, board).
"""

from __future__ import annotations

import time

import numpy as np

from ..cfr import rnr_row_cfr
from ..cfr.cards import HAND_INDEX, MASK_NP, N_HANDS
from ..cfr.equity import board_sign_matrix
from ..cfr.subgame import replay_betting
from ..cfr.tree import FOLD_T, SHOWDOWN_T
from .blueprint import N_TRANSFORMS, PLURIBUS_FACTOR
from .resolving import (
  FreeLeafRollouts, OpponentModel, Resolver, _fold, compatible, terminal_payoffs,
)

UNSAFE_NOTE = "notes/hunl_unsafe_rnr.md"


def _seed(seed: int, tag: int) -> int:
  return int(np.random.SeedSequence([int(seed) % 2**63, tag]).generate_state(1)[0] >> 1)


class RNRResolver(Resolver):
  """A ``Resolver`` whose solves add a free opponent with weight ``1 − p``. UNSAFE."""

  def __init__(self, bp, ev, p: float, free_buckets: int = 8, free_games: int = 16,
               **kw) -> None:
    kw.setdefault("seed_rule", "state")
    if kw.get("leaf_mode", "rollouts") != "rollouts" or kw.get("games_per_hand"):
      raise ValueError("RNR re-solving needs the ordinary leaf rollouts")
    super().__init__(bp, ev, **kw)
    if not 0.0 <= p <= 1.0:
      raise ValueError(f"p must be in [0, 1]; got {p}")
    self.p, self.n_buckets = float(p), int(free_buckets)
    # The blueprint for every hand of ours (our fixed rows).
    self.bp_model = OpponentModel(bp)
    self.free_rollouts = FreeLeafRollouts(bp, free_games,
                                          factor=kw.get("factor", PLURIBUS_FACTOR))

  def new_hand(self, seat: int, hole) -> None:
    super().new_hand(seat, hole)
    # Our played probabilities this hand, by history, for our row's reach.
    self.played: dict[tuple, np.ndarray] = {}
    self._E: dict[tuple, np.ndarray] = {}

  def probs(self, history, board, n_actions: int):
    p, resolved = super().probs(history, board, n_actions)
    self.played[tuple(int(a) for a in history)] = p
    return p, resolved

  # ── Pieces of the free branch ────────────────────────────────────────────

  def _E_matrix(self, board) -> np.ndarray:
    key = tuple(board)
    if key not in self._E:
      self._E[key] = (np.asarray(self.ev, np.float64) if not key
                      else board_sign_matrix(list(key)))
    return self._E[key]

  def _bp_ours(self, paths, board) -> np.ndarray:
    # The blueprint's env-atom probabilities at our decisions after `paths`,
    # for every hand of ours: the opponent model asked for the other seat. The
    # placeholder cards stand for the opponent, whom our infoset does not see.
    placeholder = [c for c in range(52) if c not in set(board)][:2]
    return self.bp_model.probs(paths, placeholder, board, 1 - self.seat)

  def _root_reaches(self, history, board) -> tuple[float, np.ndarray]:
    # (our row's reach, the blueprint's reach of every hand of ours) at the
    # end of `history`.
    states = replay_betting(self.rules, history)
    ours = [j for j, (bs, _) in enumerate(states[:-1]) if int(bs.cur_player) == self.seat]
    rho = 1.0
    w = compatible([], board)
    if ours:
      p = self._bp_ours([tuple(history[:j]) for j in ours], board)
      for q, j in enumerate(ours):
        alias = states[j][1]
        a = alias[int(history[j])]
        w = w * _fold(p[q], alias)[:, a]
        played = self.played.get(tuple(history[:j]))
        rho *= 1.0 if played is None else float(played[a])
    return rho, w

  def _buckets(self, w_root, E, live) -> np.ndarray:
    # Equal-count buckets of the live opponent hands by their equity against
    # our blueprint range at the root; -1 for hands that cannot be held.
    mass = MASK_NP @ w_root
    eq = np.where(mass > 0, (w_root @ E) / np.where(mass > 0, mass, 1.0), 0.0)
    idx = np.flatnonzero(live)
    order = idx[np.argsort(eq[idx], kind="stable")]
    out = np.full(N_HANDS, -1, np.int64)
    out[order] = (np.arange(len(order)) * self.n_buckets) // max(len(order), 1)
    return out

  def _free_game(self, game, history, board, seed):
    # The free branch of the solve rooted after `history`: the RowGame and the
    # pieces the diagnostics need.
    tree, seat = game.tree, self.seat
    h_star = int(HAND_INDEX[self.cards[0], self.cards[1]])
    live = compatible([], board)
    c_ours = compatible(self.cards, board)
    E = self._E_matrix(board)
    rho, w_root = self._root_reaches(history, board)

    # Our fixed rows inside the subgame: the blueprint per hand at our nodes.
    our_nodes = [i for i, n in enumerate(tree.nodes) if n.player == seat]
    p = self._bp_ours([tree.nodes[i].path for i in our_nodes], board)
    pi = {i: _fold(p[q], tree.nodes[i].alias) for q, i in enumerate(our_nodes)}
    w_node = np.zeros((len(tree.nodes), N_HANDS))
    w_term = np.zeros((len(tree.terminals), N_HANDS))
    w_node[tree.root] = w_root
    for i, n in enumerate(tree.nodes):
      for a, ch in enumerate(n.child):
        if ch is None:
          continue
        r = w_node[i] * pi[i][:, a] if i in pi else w_node[i]
        (w_node if ch[0] == "D" else w_term)[ch[1]] = r
    w_fix = w_term.copy()
    w_fix[:, h_star] = 0.0

    # Terminals: our row against each opponent hand, and the fixed rows.
    A = terminal_payoffs(tree, seat, E[h_star]) * c_ours[None, :]
    B = np.zeros_like(A)
    to_us = 1.0 if seat == 0 else -1.0
    folds = [j for j, t in enumerate(tree.terminals) if t.kind == FOLD_T]
    shows = [j for j, t in enumerate(tree.terminals) if t.kind == SHOWDOWN_T]
    if folds:
      const = np.array([to_us * tree.terminals[j].const for j in folds])
      B[folds] = const[:, None] * (w_fix[folds] @ MASK_NP) * live[None, :]
    if shows:
      stake = np.array([tree.terminals[j].stake for j in shows])
      B[shows] = stake[:, None] * (w_fix[shows] @ E)

    # Leaves, by opponent bucket.
    t1 = time.time()
    leaves = list(tree.leaves)
    T = N_TRANSFORMS
    bucket = self._buckets(w_root, E, live > 0)
    K = self.n_buckets
    Vr = np.zeros((len(leaves), T, T, K))
    Vf = np.zeros((len(leaves), T, K))
    mass_l = (w_fix[leaves] @ MASK_NP) * live[None, :] if leaves else np.zeros((0, N_HANDS))
    trunc = []
    if leaves:
      # Rows (leaf, bucket): `rows` for our row, `frows` for the fixed rows.
      rows, frows, wrows, rk, fk = [], [], [], [], []
      for i in range(len(leaves)):
        w_l = w_fix[leaves[i]]
        for k in range(self.n_buckets):
          inb = (bucket == k).astype(np.float64)
          q = inb * c_ours
          if q.sum() > 0:
            rows.append((i, q / q.sum()))
            rk.append(k)
          if inb.sum() > 0 and w_l.sum() > 0:
            frows.append((i, inb / inb.sum()))
            wrows.append(w_l / w_l.sum())
            fk.append(k)
      pairs = [(a, b) for a in range(T) for b in range(T)]
      vr, tr = self.free_rollouts.values(tree, rows, self.cards, board, seat, _seed(seed, 1),
                                         pairs)
      trunc.append(tr)
      fpairs = [(0, b) for b in range(T)]
      vf, tr = self.free_rollouts.values(tree, frows, self.cards, board, seat, _seed(seed, 2),
                                         fpairs, w_rows=wrows)
      trunc.append(tr)
      # A hand takes its bucket's value; ours is masked by card removal
      # (cr), the fixed rows' scaled by their exact mass against it (mf).
      for (i, _), k, v in zip(rows, rk, vr):
        Vr[i, :, :, k] = v.reshape(T, T)
      for (i, _), k, v in zip(frows, fk, vf):
        Vf[i, :, k] = v
    t2 = time.time()

    root_fix = w_root.copy()
    root_fix[h_star] = 0.0
    mass_fix = (root_fix @ MASK_NP) * live
    mass = rho * c_ours + mass_fix
    g = rnr_row_cfr.RowGame(tree, seat, self.p, np.asarray(game.term_value, np.float64),
                            np.asarray(game.leaf_value, np.float64), A, B, Vr, Vf, bucket,
                            c_ours, mass_l, rho, np.zeros(N_HANDS), mass)
    # alt: the opponent's per-unit best response against our range at the
    # blueprint, h* included at its blueprint reach.
    sig_bp = np.full((len(tree.nodes), tree.n_actions), 1.0 / tree.n_actions)
    for i in our_nodes:
      sig_bp[i] = pi[i][h_star]
    tau_bp = np.zeros((len(leaves), T))
    tau_bp[:, 0] = 1.0
    g_bp = g._replace(rho=float(w_root[h_star]), mass=w_root[h_star] * c_ours + mass_fix)
    _, follow = rnr_row_cfr.opp_best_response(g_bp, sig_bp, tau_bp)
    alt = np.where(g_bp.mass > 0, -follow / np.where(g_bp.mass > 0, g_bp.mass, 1.0), 0.0)
    g = g._replace(alt=alt)
    info = dict(h_star=h_star, rho=rho, sig_bp=sig_bp, tau_bp=tau_bp, t_build=t1, t_roll=t2,
                trunc=float(np.mean(trunc)) if trunc else 0.0, g_bp=g_bp, w_fix=w_fix,
                live=live, c_ours=c_ours, bucket=bucket)
    return g, info

  # ── The solve ────────────────────────────────────────────────────────────

  def _solve_game(self, game, history, board, seed, z):
    t0 = time.time()
    tree = game.tree
    if self.p >= 1.0:
      # No free branch: the row solver on dummy free terms, which is base-fix
      # bit for bit (checked by validate_rnr_resolving.py).
      H, L, T = 1, len(tree.leaves), N_TRANSFORMS
      zt = np.zeros((len(tree.terminals), H))
      g = rnr_row_cfr.RowGame(tree, self.seat, 1.0, np.asarray(game.term_value, np.float64),
                              np.asarray(game.leaf_value, np.float64), zt, zt,
                              np.zeros((L, T, T, 1)), np.zeros((L, T, 1)), np.zeros(H, np.int64),
                              np.zeros(H), np.zeros((L, H)), 1.0, np.zeros(H), np.zeros(H))
      sol = rnr_row_cfr.solve(g, self.iters)
      return sol.sigma, sol.tau, {"stats": {"rnr_p": 1.0, "unsafe": True}}
    g, info = self._free_game(game, history, board, seed)
    # Kept for validation (validate_rnr_resolving.py).
    self.last_row_game, self.last_info = g, info
    t1 = time.time()
    sol = rnr_row_cfr.solve(g, self.iters)
    t2 = time.time()
    # Diagnostics, in chips per unit of the solve's total weight.
    norm = self.p * info["rho"] * z + (1.0 - self.p) * float(g.mass.sum())
    worst_new, follow_new = rnr_row_cfr.opp_best_response(g, sol.sigma, sol.tau)
    cbv_new = np.where(g.mass > 0, -follow_new / np.where(g.mass > 0, g.mass, 1.0), 0.0)
    exceed = float(np.max(np.where(g.mass > 0, cbv_new - g.alt, -np.inf)))
    G = rnr_row_cfr.worst_case(g, sol.sigma, sol.tau)
    G_bp = rnr_row_cfr.worst_case(g, info["sig_bp"], info["tau_bp"])
    stats = {
      "rnr_p": self.p, "unsafe": True, "rho": info["rho"],
      # Our row's share of the mass the free opponent faces at the root:
      # how much the inconsistency of fixing the other hands can matter.
      "row_share": float(info["rho"] * compatible(self.cards, board).sum() / g.mass.sum()),
      "terminate_frac": float((sol.gate[:, 1] * g.mass).sum() / g.mass.sum()),
      "G": G / norm, "G_blueprint_row": G_bp / norm, "max_exceed": exceed,
      "nashconv": rnr_row_cfr.nashconv(g, sol) / norm,
      "free_truncated": info["trunc"],
      "t_free_terminals": info["t_build"] - t0, "t_free_leaves": info["t_roll"] - info["t_build"],
      "t_free_cfr": t2 - t1, "t_free_total": time.time() - t0,
    }
    return sol.sigma, sol.tau, {"stats": stats, "gate": sol.gate, "alt": g.alt, "mass": g.mass}
