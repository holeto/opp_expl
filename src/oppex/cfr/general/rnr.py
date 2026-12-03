"""Restricted Nash responses on the public tree, for depth-limited re-solving.

The public-tree counterpart of ``oppex.tree.rnr``, which builds the same games
history by history and so cannot hold poker's 1326 × 1325 deals. The idea and
the guarantees are the same (``notes/rnr_resolve_derivation.md``); only the
representation differs.

**The RNR game** (``rnr_game``). A chance node picks the model (probability
``p``) or a free opponent (``1 - p``) and the exploiter does not see which. On
the public tree that chance node is invisible: every public state stays as it
is, the exploiter's infoset axis too, and only the opponent's axis doubles,
the known copy first. The terminal and leaf matrices are repeated along it,
and the branch weights go into the opponent's root reach, which multiplies
the exploiter's values but none of the opponent's own (counterfactual values
exclude one's own reach). The known rows are frozen at the model
(``pscfr.fix_rows``); their keys become ``(KNOWN, ref, key)``, unique per state
because poker reuses the hand index as key everywhere. At a leaf the model has
one continuation, its own play below, so the known half of ``V`` is a single
column: each exploiter continuation against the model's Kuhn mixture.

**Re-solving** (``rnr_gadget``). The subgame below a public state, doubled the
same way, behind a gate where the opponent acts: known rows may only FOLLOW,
unknown rows choose between FOLLOW and TERMINATE, which pays ``alt`` per unit
through the state's incidence ``C``. The exploiter's root reach is its parent
reach ``π_i``; the opponent's is ``p·π_fix`` on the known half and
``(1 - p)`` (variant B) or ``(1 - p)·π_free`` (variant A) on the unknown
half. The history gadget puts the same weights, times chance and ``π_i``,
into its chance node and normalises them, which scales every exploiter row
by a positive constant and so leaves regret matching unchanged.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import pscfr
from .depth_limit import (behaviour_from_tau, cut, kuhn_tau, read_rows, subgame,
                          to_rows)
from .public_game import DECISION, LEAF, TERMINAL, PublicGame, PublicState

KNOWN = "known"
FOLLOW, TERMINATE = 0, 1


def _seat(i, mine, other):
  # A pair with mine in seat i.
  return (mine, other) if i == 0 else (other, mine)


def _double(game: PublicGame, exploiter: int, halves, leaf_model):
  # The states of game with the opponent's axis repeated once per half
  # (True = known, first). Returns (states, {frozen row: (ref, infoset)}).
  o, A, H = 1 - exploiter, game.n_actions, len(halves)
  states, fixed = [], {}
  for st in game.states:
    no = st.n_inf[o]
    n_inf = list(st.n_inf)
    n_inf[o] = no * H
    keys = list(st.keys)
    keys[o] = [(KNOWN, st.ref, k) if known else k for known in halves for k in st.keys[o]]
    rep = dict(n_inf=tuple(n_inf), keys=tuple(keys))
    if st.legal is not None:
      legal = list(st.legal)
      legal[o] = np.concatenate([st.legal[o]] * H)
      rep["legal"] = tuple(legal)
    width = no * (A if st.kind == DECISION and st.acting[o] else 1)
    children = []
    for c, m0, m1 in st.children:
      m = [m0, m1]
      m[o] = np.concatenate([m[o] + h * width for h in range(H)])
      children.append((c, m[0], m[1]))
    rep["children"] = children
    if st.U is not None:
      rep["U"] = np.concatenate([st.U] * H, axis=o)
    if st.C is not None:
      rep["C"] = np.concatenate([st.C] * H, axis=o)
    if st.kind == LEAF:
      Vs, tls = [], []
      for known in halves:
        if known:
          # The model's continuation: its Kuhn mixture, in slot 0 only.
          tau = leaf_model[st.ref]
          Vk = np.zeros_like(st.V)
          if o == 1:
            Vk[:, 0] = np.einsum("abjk,kb->ajk", st.V[:, : tau.shape[1]], tau)
          else:
            Vk[0] = np.einsum("abjk,ja->bjk", st.V[: tau.shape[1]], tau)
          tl = np.zeros_like(st.t_legal[o])
          tl[:, 0] = True
          Vs.append(Vk)
          tls.append(tl)
        else:
          Vs.append(st.V)
          tls.append(st.t_legal[o])
      t_legal = list(st.t_legal)
      t_legal[o] = np.concatenate(tls)
      rep.update(V=np.concatenate(Vs, axis=2 + o), W=np.concatenate([st.W] * H, axis=o),
                 t_legal=tuple(t_legal))
    if st.kind == DECISION and st.acting[o] and halves[0]:
      for j, k in enumerate(st.keys[o]):
        fixed[(o, (KNOWN, st.ref, k))] = (st.ref, j)
    states.append(dataclasses.replace(st, **rep))
  return states, fixed


def _fill(fixed: dict, model: dict) -> dict:
  # The model's probabilities for every frozen row of the known half.
  return {key: np.asarray(model[ref][j], float) for key, (ref, j) in fixed.items()}


def rnr_game(game: PublicGame, exploiter: int, p: float, model: dict,
             leaf_model=None) -> tuple[PublicGame, dict]:
  """``game`` as an RNR game for ``exploiter``; returns ``(game, fixed rows)``.

  ``model`` is ``{ref: (n_o, A)}`` at the opponent's decision states;
  ``leaf_model`` is ``{leaf ref: (n_o, T_o)}``, the model's Kuhn mixture over
  the leaf's continuations, needed when ``game`` has leaves. With ``p == 0``
  the game is returned unchanged.
  """
  if p == 0:
    return game, {}
  o = 1 - exploiter
  halves = [True] + ([False] if p < 1 else [])
  states, fixed = _double(game, exploiter, halves, leaf_model)
  r_o = game.root_reach[o]
  r_o = np.concatenate([p * r_o] + ([(1.0 - p) * r_o] if p < 1 else []))
  g = PublicGame(states, game.n_actions, _seat(exploiter, game.root_reach[exploiter], r_o))
  g.check()
  return g, _fill(fixed, model)


def rnr_gadget(sub: PublicGame, exploiter: int, w_known, w_unknown, alt, model: dict
               ) -> tuple[PublicGame, dict]:
  """The RNR re-solving game of ``sub``; returns ``(game, fixed rows)``.

  ``sub.root_reach[exploiter]`` is the exploiter's parent reach ``π_i``;
  ``w_known`` and ``w_unknown`` are the opponent's root weights per root
  infoset in the two branches (see the module docstring), and ``alt`` the
  unknown opponent's alternative values per unit. A branch with no weight is
  left out, so without known weight this is the Resolve gadget.
  """
  o, A = 1 - exploiter, sub.n_actions
  root = sub.states[0]
  assert root.C is not None, "the subgame root needs its incidence C"
  halves = ([True] if np.any(w_known > 0) else []) + ([False] if np.any(w_unknown > 0) else [])
  assert halves, "no weight in either branch"
  inner, fixed = _double(sub, exploiter, halves, None)
  n_i, no = root.n_inf[exploiter], root.n_inf[o]
  shift = lambda st: dataclasses.replace(st, children=[(c + 1, m0, m1)
                                                      for c, m0, m1 in st.children])
  states = [None] + [shift(st) for st in inner]

  # The gate: known rows may only FOLLOW, unknown rows may TERMINATE.
  legal_o = np.zeros((no * len(halves), A), bool)
  legal_o[:, FOLLOW] = True
  keys_o = []
  for h, known in enumerate(halves):
    keys_o += [(KNOWN, "gadget", k) if known else ("gadget", k) for k in root.keys[o]]
    if not known:
      legal_o[h * no: (h + 1) * no, TERMINATE] = True
  ids = np.arange(n_i)
  children = [(1,) + _seat(exploiter, ids, np.arange(no * len(halves)) * A + FOLLOW)]
  if not halves[-1]:
    # The unknown half is last.
    off = (len(halves) - 1) * no
    C = root.C
    U = alt[:, None] * C if o == 0 else -C * alt[None, :]
    states.append(PublicState(TERMINAL, root.n_inf, U=U, keys=root.keys,
                              ref=("terminate", root.ref)))
    children.append((len(states) - 1,) + _seat(exploiter, ids,
                                               (off + np.arange(no)) * A + TERMINATE))
  n_inf = _seat(exploiter, n_i, no * len(halves))
  states[0] = PublicState(DECISION, n_inf, _seat(exploiter, False, True),
                          _seat(exploiter, np.zeros((n_i, A), bool), legal_o), children,
                          keys=_seat(exploiter, [("gadget", k) for k in root.keys[exploiter]],
                                     keys_o),
                          ref=("gadget", root.ref))
  w = np.concatenate([w_known if known else w_unknown for known in halves])
  g = PublicGame(states, A, _seat(exploiter, sub.root_reach[exploiter], w))
  g.check()
  return g, _fill(fixed, model)


# ── Values ───────────────────────────────────────────────────────────────────


def opponent_cbv(sub: PublicGame, exploiter: int, ours: dict) -> np.ndarray:
  """The opponent's best-response value per unit at each root infoset of ``sub``.

  Against the exploiter's strategy ``ours`` (``{ref: rows}``), from the
  exploiter's root reach in ``sub``. Against the parent these are the CBVs,
  the alternative values for which the gadget keeps the parent's objective.
  Infosets the exploiter's reach does not touch get 0.
  """
  o = 1 - exploiter
  sigma = to_rows(sub, _seat(exploiter, ours, {}))
  _, val = pscfr.best_response(sub, sigma, np.zeros((0, 1)), o)
  C, r = sub.states[0].C, sub.root_reach[exploiter]
  mass = C.T @ r if o == 1 else C @ r
  return np.where(mass > 0, val[0] / np.where(mass > 0, mass, 1.0), 0.0)


def opponent_profile_value(sub: PublicGame, exploiter: int, ours: dict, theirs: dict) -> np.ndarray:
  """The opponent's value per unit at each root infoset of ``sub`` under a fixed profile.

  ``ours`` and ``theirs`` (``{ref: rows}``) are both players' strategies below
  the root, e.g. the parent's average behaviour on both sides. This is the value
  of one particular opponent strategy against ours, so it never exceeds
  ``opponent_cbv`` against the same ``ours``: as an alternative value it is safe
  at any convergence of the parent (``notes/subgame_cfv_options.md``).
  """
  o = 1 - exploiter
  sigma = to_rows(sub, _seat(exploiter, ours, theirs))
  val = pscfr.traverse(sub, sigma, np.zeros((0, 1))).cfv[0][o]
  C, r = sub.states[0].C, sub.root_reach[exploiter]
  mass = C.T @ r if o == 1 else C @ r
  return np.where(mass > 0, val / np.where(mass > 0, mass, 1.0), 0.0)


def seat_metrics(full: PublicGame, ours: dict, model: dict, i: int, p: float, v0_star: float,
                 scale: float = 1.0) -> dict:
  """How ``ours`` does in seat ``i`` of ``full``, against the model and the worst case.

  As ``oppex.tree.rnr.seat_metrics``: the value against the model, the
  worst-case value, the exploitability of ``ours`` alone (the seat's game
  value minus the worst case), ``F = p·vs_model + (1 - p)·worst`` and the
  best-response value against the model. Values are multiplied by ``scale``
  (poker: ``1 / N_DEALS``, the chance constant ``from_poker`` leaves out).
  """
  o = 1 - i
  sigma, tau = to_rows(full, _seat(i, ours, model)), np.zeros((0, 1))
  vs_model = pscfr.root_value(full, sigma, tau)[i] * scale
  worst = -pscfr.best_response(full, sigma, tau, o)[0] * scale
  br = pscfr.best_response(full, sigma, tau, i)[0] * scale
  v_star = v0_star if i == 0 else -v0_star
  return dict(vs_model=vs_model, worst=worst, expl=v_star - worst,
              F=p * vs_model + (1.0 - p) * worst, br_vs_model=br)


# ── The walk ─────────────────────────────────────────────────────────────────


def _unknown(rows: dict, p: float) -> dict:
  # The free opponent's half of doubled opponent rows.
  if p == 0:
    return rows
  return {r: v[v.shape[0] // 2:] for r, v in rows.items()}


def _root_ancestors(sub: PublicGame, i: int) -> dict:
  # {ref: the root infoset of player i above each of i's infosets there}.
  A = sub.n_actions
  anc = [None] * len(sub.states)
  anc[0] = np.arange(sub.states[0].n_inf[i])
  for s, st in enumerate(sub.states):
    for c, m0, m1 in st.children:
      m = (m0, m1)[i]
      anc[c] = anc[s][m // A if st.acting[i] else m]
  return {st.ref: anc[s] for s, st in enumerate(sub.states)}


def rnr_walk(full: PublicGame, cuts, i: int, p: float, model: dict, root_iters: int,
             iters: int, scheme: dict, weights: str = "B", alt_kind: str = "cbv",
             warm: float = 0.0, memo: dict | None = None, warm_mode: str = "policy",
             rare: float = 1e-2):
  """Depth-limited RNR for seat ``i``: a root solve cut at ``cuts``, then a re-solve of each.

  The root solve's average strategy, with the behaviour its leaf mixtures
  induce below the cuts, is the *parent*. Each cut state's subgame (to the
  end of the game) is re-solved in ``rnr_gadget`` with root weights
  ``weights`` (``"B"`` or ``"A"``) and the free opponent's CBVs against the
  parent (``alt_kind="cbv"``), its averaged leaf values (``"avg"``) or the
  value of the parent's average profile below the cut (``"prof"``) as
  alternative values; ``"mix"`` is ``prof`` with the CBV for the opponent hands
  whose free parent reach at the cut is below ``rare`` (their average
  continuation is nearly undefined). Returns ``(compound, parent, log)``, strategies as
  ``{ref: rows}`` for seat ``i``. ``log["alts"]`` holds, per re-solved
  subgame with a free branch, all three per opponent root infoset, our parent
  mass against each and the free opponent's parent reach there.

  ``warm > 0`` warm-starts each re-solve from the parent (``pscfr.warm_tables``
  with that weight): our parent strategy, the model in the known half, the free
  opponent's parent behaviour (its root-solve leaf mixture) in the unknown half,
  and FOLLOW at the gate (``warm_mode``: see ``warm_tables``). ``memo`` (a dict)
  keeps the root solve across calls
  with the same ``(i, p, root_iters)``.
  """
  o, A = 1 - i, full.n_actions
  root, conts = cut(full, cuts)
  n_inf = {st.ref: st.n_inf for st in root.states}
  leaf_model = {r: kuhn_tau(conts[r][o], model, n_inf[r][o]) for r in conts}
  G, fixed = rnr_game(root, i, p, model, leaf_model)
  # The root solve does not depend on the gadget's weights or alt.
  key = (i, p, root_iters)
  if memo is not None and key in memo:
    tab = memo[key]
  else:
    tab = pscfr.solve(G, root_iters, fixed=fixed, **scheme)
    if memo is not None:
      memo[key] = tab
  sigma, tau = pscfr.average_strategy(G, tab)
  parent = read_rows(G, sigma, i)
  taus = read_rows(G, tau, i, leaves=True)
  for r, (pure0, pure1) in conts.items():
    pure = (pure0, pure1)[i]
    parent.update(behaviour_from_tau(pure, taus[r][:, : len(pure)], A))
  free = avg = None
  free_below = {}
  if p < 1:
    free = _unknown(read_rows(G, sigma, o), p)
    # The free opponent's parent behaviour below the cuts, for warm starts.
    taus_o = _unknown(read_rows(G, tau, o, leaves=True), p)
    for r, (pure0, pure1) in conts.items():
      pure = (pure0, pure1)[o]
      free_below.update(behaviour_from_tau(pure, taus_o[r][:, : len(pure)], A))
    avg = _unknown({r: v[:, None] for r, v in read_rows(
      G, pscfr.average_leaf_cfv(tab), o, leaves=True).items()}, p)
  compound = dict(parent)

  # Reaches at the cuts under the parent, against the model and the free
  # opponent; the root solve fixes them.
  at = {st.ref: s for s, st in enumerate(full.states)}
  r_model = pscfr.traverse(full, to_rows(full, _seat(i, parent, model)), np.zeros((0, 1))).reach
  r_free = None if free is None else pscfr.traverse(
    full, to_rows(full, _seat(i, parent, free)), np.zeros((0, 1))).reach
  log = dict(resolved=0, skipped=0, exceed=[], alts=[])
  for r in cuts:
    s = at[r]
    pi = r_model[s][i]
    no = full.states[s].n_inf[o]
    wk = p * r_model[s][o]
    wu = (1.0 - p) * (np.ones(no) if weights == "B" else
                      (np.zeros(no) if r_free is None else r_free[s][o]))
    C = full.states[s].C
    mass = lambda w: float(pi @ C @ w) if i == 0 else float(w @ C @ pi)
    sub = subgame(full, r, _seat(i, pi, np.ones(no)))
    own = any(st.kind == DECISION and st.acting[i] for st in sub.states)
    if not own or (mass(wk) <= 0 and mass(wu) <= 0):
      log["skipped"] += 1
      continue
    log["resolved"] += 1
    wk = wk if mass(wk) > 0 else np.zeros(no)
    wu = wu if mass(wu) > 0 else np.zeros(no)
    alt = None
    if wu.any():
      alts = dict(cbv=opponent_cbv(sub, i, parent), avg=avg[r][:, 0],
                  prof=opponent_profile_value(sub, i, parent, free_below))
      alts["mix"] = np.where(r_free[s][o] < rare, alts["cbv"], alts["prof"])
      C0 = sub.states[0].C
      log["alts"].append(dict(ref=r, **alts, mass=C0.T @ pi if o == 1 else C0 @ pi,
                              reach=r_free[s][o]))
      alt = alts[alt_kind]
    g, fx = rnr_gadget(sub, i, wk, wu, alt, model)
    init = None
    if warm > 0:
      init = pscfr.warm_tables(g, *_warm_profile(g, i, parent, model, free_below), warm,
                               mode=warm_mode)
    t = pscfr.solve(g, iters, fixed=fx, init=init, **scheme)
    new = read_rows(g, pscfr.average_strategy(g, t)[0], i)
    # Root infosets with no weight in either branch play no part in the
    # re-solve (the history gadget drops them): keep the parent there.
    weight = C @ (wk + wu) if i == 0 else (wk + wu) @ C
    keep = (pi > 0) & (weight > 0)
    anc = _root_ancestors(sub, i)
    new = {r: np.where(keep[anc[r]][:, None], v, parent[r]) for r, v in new.items()}
    if alt is not None:
      # How far the free opponent's CBVs exceed the alternative values: RNR
      # may trade this for gains against the model.
      C0 = sub.states[0].C
      m = C0.T @ pi if o == 1 else C0 @ pi
      log["exceed"].append(float(np.max((opponent_cbv(sub, i, {**parent, **new}) - alt)[m > 0])))
    compound.update(new)
  return compound, parent, log


def _warm_profile(g: PublicGame, i: int, parent: dict, model: dict, free: dict):
  # The parent profile in the rows of a re-solving game g: (sigma, tau).
  o = 1 - i
  opp = {}
  for st in g.states:
    if st.kind != DECISION or not st.acting[o]:
      continue
    n = st.n_inf[o]
    if st.ref[0] == "gadget":
      rows = np.zeros((n, g.n_actions))
      rows[:, FOLLOW] = 1.0
      opp[st.ref] = rows
      continue
    halves = []
    for k in st.keys[o]:
      known = isinstance(k, tuple) and len(k) == 3 and k[0] == KNOWN
      halves.append(known)
    m = model.get(st.ref)
    f = free.get(st.ref)
    nk = int(np.sum(halves))
    parts = []
    if nk:
      parts.append(m if m is not None else np.full((nk, g.n_actions), 1.0 / g.n_actions))
    if n - nk:
      parts.append(f if f is not None else np.full((n - nk, g.n_actions), 1.0 / g.n_actions))
    opp[st.ref] = np.concatenate(parts)
  sigma = to_rows(g, _seat(i, parent, opp))
  lay = pscfr.layout(g)
  tau = lay.t_legal / np.maximum(lay.t_legal.sum(-1, keepdims=True), 1)
  return sigma, tau


def full_rnr(full: PublicGame, i: int, p: float, model: dict, iters: int, scheme: dict) -> dict:
  """Seat ``i``'s strategy in the RNR of ``full``, no depth limit, ``{ref: rows}``."""
  G, fixed = rnr_game(full, i, p, model)
  tab = pscfr.solve(G, iters, fixed=fixed, **scheme)
  return read_rows(G, pscfr.average_strategy(G, tab)[0], i)
