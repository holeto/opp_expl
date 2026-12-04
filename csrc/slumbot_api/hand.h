// The chips of one hand under slumbot.com's rules, and the mapping between its tokens and the
// env's atoms. C++ ports of RealGame (slumbot/play.py) and of our_token and slumbot_atom
// (slumbot/model.py), which the beliefs use: rollouts and beliefs must read a hand the same way.
// Seats are the env's: 0 = small blind / button, 1 = big blind.
#ifndef SLUMBOT_HAND_H_
#define SLUMBOT_HAND_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "slumbot_api.h"

namespace sbapi {

constexpr int kStack = 20000;
constexpr int kBigBlind = 100;
constexpr int kFoldAtom = 0, kCallAtom = 1, kAllInAtom = 2;  // the env's atoms; bets follow

// One token of the action string. kind: SB_FOLD, ...; to: the street total of a bet.
struct Token {
  int kind;
  int to;
};

struct Hand {
  int committed[2];
  int street_committed[2];
  int street, cur, acted, last_raise, done;

  int Stack(int p) const { return kStack - committed[p]; }
  int StreetMax() const { return std::max(street_committed[0], street_committed[1]); }
  int CallAmount(int p) const { return StreetMax() - street_committed[p]; }

  // The player to act plays `t`. Returns false, changing nothing, if it is illegal.
  bool Apply(Token t) {
    int p = cur;
    if (t.kind == SB_FOLD) {
      done = 1;
      return true;
    }
    if (t.kind == SB_CHECK && CallAmount(p) != 0) return false;
    int add = 0;
    if (t.kind == SB_CALL) add = std::min(CallAmount(p), Stack(p));
    if (t.kind == SB_BET) {
      add = t.to - street_committed[p];
      last_raise = t.to - StreetMax();
    }
    committed[p] += add;
    street_committed[p] += add;
    ++acted;
    bool all_in = std::min(Stack(0), Stack(1)) <= 0;
    bool matched = street_committed[0] == street_committed[1];
    if ((matched && acted >= 2) || (all_in && t.kind != SB_BET)) {
      if (street == 3 || all_in) {
        done = 1;
      } else {
        ++street;
        street_committed[0] = street_committed[1] = 0;
        acted = last_raise = 0;
        cur = 1;
      }
    } else {
      cur = 1 - p;
    }
    return true;
  }

  // Chips to `seat` at the end: folder is -1 for a showdown, whose sign is +1 if `seat` wins.
  double Payoff(int folder, int sign, int seat) const {
    if (folder < 0) return static_cast<double>(sign) * std::min(committed[0], committed[1]);
    return folder == seat ? -committed[seat] : committed[1 - seat];
  }
};

// Our atom as a token. total: the atom's street total in env chips, street_max: the highest one
// before it. A raise keeps its total x scale, moved into Slumbot's legal range (*moved).
inline Token OurToken(int atom, double total, double street_max, const Hand &h, int seat,
                      int scale, bool *moved) {
  *moved = false;
  if (atom == kFoldAtom) return {SB_FOLD, 0};
  if (total <= street_max + 1e-9) return {h.CallAmount(seat) > 0 ? SB_CALL : SB_CHECK, 0};
  int all_in = h.street_committed[seat] + h.Stack(seat);
  if (atom == kAllInAtom) return {SB_BET, all_in};
  int n = static_cast<int>(std::nearbyint(total * scale));
  int lo = h.StreetMax() + std::max(h.last_raise, kBigBlind);
  *moved = n < lo;
  return {SB_BET, std::min(std::max(n, lo), all_in)};
}

// The env atom of Slumbot's action: a bet is the legal raise whose street total is nearest, the
// lowest on ties; its all-in stays all-in, or a call when calling already commits the stack.
inline int SlumbotAtom(Token t, const double *totals, const unsigned char *legal, int n_atoms,
                       double street_max, const Hand &h, int seat, int scale) {
  if (t.kind == SB_FOLD) return kFoldAtom;
  if (t.kind != SB_BET) return kCallAtom;
  auto raise_ok = [&](int a) { return legal[a] && totals[a] > street_max + 1e-9; };
  if (t.to >= h.street_committed[seat] + h.Stack(seat)) {
    return raise_ok(kAllInAtom) ? kAllInAtom : kCallAtom;
  }
  double target = static_cast<double>(t.to) / scale;
  double best_d = std::numeric_limits<double>::infinity();
  int best = kCallAtom;
  for (int a = kAllInAtom; a < n_atoms; ++a) {
    if (!raise_ok(a)) continue;
    double d = std::fabs(totals[a] - target);
    if (d < best_d - 1e-9) {
      best = a;
      best_d = d;
    }
  }
  return best;
}

}  // namespace sbapi

#endif
