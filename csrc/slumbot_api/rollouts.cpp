// The host side of leaf rollouts against Slumbot (slumbot/rollouts.py): for every game the action
// string and the chips, Slumbot's moves, and the real payoff. The env and our policy stay in
// JAX, which steps all games together. The games of a step are split over threads.
#include <sched.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hand.h"
#include "slumbot_api.h"

namespace sbapi {

// One Slumbot decision (slumbot_api.cpp). Safe to call from several threads.
int ActOne(void *handle, int position, const std::string &actions, const int *board,
           const int *hand, double u, double r, int *type, int *bet);

namespace {

// ── Threads ──────────────────────────────────────────────────────────────────

int NumThreads() {
  const char *env = getenv("SLUMBOT_THREADS");
  if (env != nullptr && atoi(env) > 0) return atoi(env);
  // The CPUs this process may use, which under SLURM are fewer than the node has.
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return CPU_COUNT(&set);
  return 1;
}

// Persistent workers: a step takes well under a millisecond, too short to start threads for.
class Pool {
 public:
  explicit Pool(int n) {
    for (int i = 1; i < n; ++i) threads_.emplace_back([this] { Work(); });
  }

  // Calls fn(begin, end) over blocks of [0, n), from the workers and the caller.
  void Run(int n, const std::function<void(int, int)> &fn) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      fn_ = &fn;
      n_ = n;
      next_ = 0;
      busy_ = static_cast<int>(threads_.size());
      ++round_;
    }
    start_.notify_all();
    Blocks();
    std::unique_lock<std::mutex> lock(mu_);
    done_.wait(lock, [this] { return busy_ == 0; });
  }

 private:
  static constexpr int kBlock = 32;

  void Blocks() {
    for (int lo; (lo = next_.fetch_add(kBlock)) < n_;) (*fn_)(lo, std::min(lo + kBlock, n_));
  }

  void Work() {
    long seen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mu_);
        start_.wait(lock, [&] { return round_ != seen; });
        seen = round_;
      }
      Blocks();
      std::lock_guard<std::mutex> lock(mu_);
      if (--busy_ == 0) done_.notify_one();
    }
  }

  std::vector<std::thread> threads_;
  std::mutex mu_;
  std::condition_variable start_, done_;
  const std::function<void(int, int)> *fn_ = nullptr;
  std::atomic<int> next_{0};
  int n_ = 0, busy_ = 0;
  long round_ = 0;
};

Pool &ThePool() {
  // Never destroyed: its threads sleep until the process ends.
  static Pool *pool = new Pool(NumThreads());
  return *pool;
}

// ── Games ────────────────────────────────────────────────────────────────────

struct Answer {
  std::string actions;
  double r;
  int type, bet, status;
};

struct Game {
  // The deal, fixed while our continuations replay it.
  int world;  // -1: not played
  int board[5], cards[2], sign;
  double u;
  // Slumbot's answers in this deal. They repeat until our play diverges.
  std::vector<Answer> answers;
  // The current replay.
  std::string actions;
  Hand hand;
  bool scored, broken;
  double pay;
  // The string and chips at the last query Slumbot refused, for diagnosis.
  std::string refused;
  int refused_committed[2];
};

struct Rollouts {
  void *handle;
  int seat = 0, scale = 1;
  bool real_chips = false;
  std::vector<std::string> world_actions;
  std::vector<Hand> world_hands;
  std::vector<Game> games;
};

std::string Text(Token t) {
  switch (t.kind) {
    case SB_FOLD: return "f";
    case SB_CHECK: return "k";
    case SB_CALL: return "c";
    default: return "b" + std::to_string(t.to);
  }
}

// Plays `t` in the string and the chips; false if it is illegal there. With real chips a finished
// hand is scored.
bool Advance(const Rollouts &ro, Game *g, Token t, int player) {
  int street = g->hand.street;
  if (!g->hand.Apply(t)) return false;
  g->actions += Text(t);
  if (!g->hand.done && g->hand.street != street) g->actions += '/';
  if (ro.real_chips && g->hand.done) {
    g->pay = g->hand.Payoff(t.kind == SB_FOLD ? player : -1, g->sign, ro.seat);
    g->scored = true;
  }
  return true;
}

const Answer &Ask(const Rollouts &ro, Game *g, double r, bool *cached) {
  for (const Answer &a : g->answers) {
    if (a.r == r && a.actions == g->actions) {
      *cached = true;
      return a;
    }
  }
  Answer a{g->actions, r, 0, 0, SB_OK};
  // Slumbot's position is its seat seen from slumbot.com (0 = big blind), which is our env seat.
  a.status = ActOne(ro.handle, ro.seat, a.actions, g->board, g->cards, g->u, r, &a.type, &a.bet);
  g->answers.push_back(std::move(a));
  return g->answers.back();
}

}  // namespace
}  // namespace sbapi

using sbapi::Game;
using sbapi::Hand;
using sbapi::Rollouts;
using sbapi::Token;

extern "C" {

void *sb_rollouts_create(void *handle) {
  Rollouts *ro = new Rollouts;
  ro->handle = handle;
  return ro;
}

void sb_rollouts_destroy(void *rollouts) { delete static_cast<Rollouts *>(rollouts); }

int sb_rollouts_deal(void *rollouts, int seat, int scale, int real_chips, int n_worlds,
                     const char *world_actions, const int *world_hands, int n, const int *world,
                     const int *boards, const int *cards, const double *u, const int *sign) {
  if (rollouts == nullptr || n < 0 || (seat != 0 && seat != 1)) return SB_ERR_ARGS;
  Rollouts *ro = static_cast<Rollouts *>(rollouts);
  ro->seat = seat;
  ro->scale = scale;
  ro->real_chips = real_chips != 0;
  ro->world_actions.clear();
  ro->world_hands.clear();
  for (int w = 0; w < n_worlds; ++w) {
    ro->world_actions.emplace_back(world_actions);
    world_actions += ro->world_actions.back().size() + 1;
    const int *x = world_hands + 9 * w;
    ro->world_hands.push_back({{x[0], x[1]}, {x[2], x[3]}, x[4], x[5], x[6], x[7], x[8]});
  }
  ro->games.resize(n);
  for (int i = 0; i < n; ++i) {
    Game &g = ro->games[i];
    if (world[i] >= n_worlds) return SB_ERR_ARGS;
    g.world = world[i];
    std::copy(boards + 5 * i, boards + 5 * i + 5, g.board);
    std::copy(cards + 2 * i, cards + 2 * i + 2, g.cards);
    g.u = u[i];
    g.sign = sign[i];
    g.answers.clear();
  }
  return SB_OK;
}

int sb_rollouts_start(void *rollouts) {
  if (rollouts == nullptr) return SB_ERR_ARGS;
  Rollouts *ro = static_cast<Rollouts *>(rollouts);
  for (Game &g : ro->games) {
    g.scored = g.broken = false;
    g.pay = 0;
    if (g.world < 0) continue;
    g.actions = ro->world_actions[g.world];
    g.hand = ro->world_hands[g.world];
    // A world can already be over at the leaf, when the env's rounded stacks are not.
    if (ro->real_chips && g.hand.done) {
      g.pay = g.hand.Payoff(-1, g.sign, ro->seat);
      g.scored = true;
    }
  }
  return SB_OK;
}

int sb_rollouts_step(void *rollouts, int n_atoms, const int *cur, unsigned char *live,
                     const unsigned char *legal, const double *totals, const double *street_max,
                     const double *r, int *atoms, int *status, long long *counts) {
  if (rollouts == nullptr) return SB_ERR_ARGS;
  Rollouts *ro = static_cast<Rollouts *>(rollouts);
  std::atomic<long long> n_live{0}, asked{0}, cached{0}, refused{0}, clamped{0}, desync{0};
  sbapi::ThePool().Run(static_cast<int>(ro->games.size()), [&](int lo, int hi) {
    long long c[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lo; i < hi; ++i) {
      Game &g = ro->games[i];
      status[i] = SB_OK;
      live[i] = live[i] && g.world >= 0 && !g.scored;
      if (!live[i]) continue;
      ++c[0];
      const double *tot = totals + static_cast<size_t>(n_atoms) * i;
      Token t;
      if (cur[i] != ro->seat) {
        bool hit = false;
        const sbapi::Answer &a = sbapi::Ask(*ro, &g, r[i], &hit);
        ++c[1];
        c[2] += hit;
        status[i] = a.status;
        if (a.status == SB_OK) {
          t = {a.type, a.bet};
          atoms[i] = sbapi::SlumbotAtom(t, tot, legal + static_cast<size_t>(n_atoms) * i, n_atoms,
                                        street_max[i], g.hand, 1 - ro->seat, ro->scale);
        } else {
          // Slumbot cannot answer: check/call, as the model does.
          ++c[3];
          g.refused = g.actions;
          std::copy(g.hand.committed, g.hand.committed + 2, g.refused_committed);
          t = {g.hand.CallAmount(1 - ro->seat) > 0 ? SB_CALL : SB_CHECK, 0};
          atoms[i] = sbapi::kCallAtom;
        }
      } else {
        bool moved;
        t = sbapi::OurToken(atoms[i], tot[atoms[i]], street_max[i], g.hand, ro->seat, ro->scale,
                            &moved);
        c[4] += moved;
      }
      if (!sbapi::Advance(*ro, &g, t, cur[i])) {
        g.broken = true;
        ++c[5];
      }
    }
    n_live += c[0];
    asked += c[1];
    cached += c[2];
    refused += c[3];
    clamped += c[4];
    desync += c[5];
  });
  counts[0] += asked;
  counts[1] += cached;
  counts[2] += refused;
  counts[3] += clamped;
  counts[4] += desync;
  return static_cast<int>(n_live);
}

int sb_rollouts_result(void *rollouts, const unsigned char *env_done, double *pay, int *flags,
                       int *committed) {
  if (rollouts == nullptr) return SB_ERR_ARGS;
  Rollouts *ro = static_cast<Rollouts *>(rollouts);
  for (size_t i = 0; i < ro->games.size(); ++i) {
    Game &g = ro->games[i];
    pay[i] = 0;
    flags[i] = committed[2 * i] = committed[2 * i + 1] = 0;
    if (g.world < 0) continue;
    bool env_first = ro->real_chips && env_done[i] && !g.scored && !g.broken;
    // No fold here, since a fold ends the string too.
    if (env_first) g.pay = g.hand.Payoff(-1, g.sign, ro->seat);
    pay[i] = g.pay;
    flags[i] = (g.scored || env_first ? SB_GAME_SCORED : 0) | (g.broken ? SB_GAME_BROKEN : 0) |
               (g.hand.done ? SB_GAME_OVER : 0) | (env_first ? SB_GAME_ENV_FIRST : 0);
    committed[2 * i] = g.hand.committed[0];
    committed[2 * i + 1] = g.hand.committed[1];
  }
  return SB_OK;
}

int sb_rollouts_refusal(void *rollouts, int game, char *out, int out_len, int *committed) {
  Rollouts *ro = static_cast<Rollouts *>(rollouts);
  if (ro == nullptr || game < 0 || game >= static_cast<int>(ro->games.size())) return SB_ERR_ARGS;
  const Game &g = ro->games[game];
  if (static_cast<int>(g.refused.size()) >= out_len) return SB_ERR_CAPACITY;
  std::copy(g.refused.c_str(), g.refused.c_str() + g.refused.size() + 1, out);
  std::copy(g.refused_committed, g.refused_committed + 2, committed);
  return SB_OK;
}

}  // extern "C"
