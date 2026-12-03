"""Throughput of the full re-solve's Slumbot (known-branch) rollouts, V100 vs H200 (jobs 12129663,
12129664).

Run from the project root on the cluster:
  uv run --no-sync python - < results/2026-12-01_slumbot_rollouts_bench/pool.py

Reads checkpoints/qmmd_hunl_560k/local/bench_slumbot_{gpu,h200}/bench.log (gpu is the V100), the
output of profile_slumbot_rollouts.py --bench. Prints, per device, state and rows per call, both
repeats' games/s and the warm (second) repeat's split into act_batch and the rest of the loop.

The rollouts pad the last call of every continuation to a full chunk, and the logged games count
the padding. From the counts at the four chunk sizes it bounds the number of real rows (cells
with Slumbot reach) and prints the real games per second as well. Its output is pool_output.txt.
"""
import re

D = "checkpoints/qmmd_hunl_560k/local/bench_slumbot_{}/bench.log"
DEVICES = {"gpu": "V100", "h200": "H200"}
GAMES, N_T = 16, 4
HEAD = re.compile(r"^=== (\w+) .*?, (\d+) leaves, (\d+) games per cell, chunk (\d+) rows")
RUN = re.compile(r"^new: known rollouts [\d.]+ s.*?; (\d+) games = ([\d,]+) games/s.*?"
                 r"inside act_batch ([\d.]+) s")


def parse(path):
  # Returns {(street, chunk): [(seconds, games, act_batch seconds), ...]} and the leaves per street.
  # The seconds come from the printed games/s: the printed seconds are rounded to 0.1 s.
  out, leaves, key = {}, {}, None
  for line in open(path):
    m = HEAD.match(line)
    if m:
      key = (m.group(1), int(m.group(4)))
      leaves[m.group(1)] = int(m.group(2))
      out[key] = []
      continue
    m = RUN.match(line)
    if m and key:
      games, rate = int(m.group(1)), float(m.group(2).replace(",", ""))
      out[key].append((games / rate, games, float(m.group(3))))
  return out, leaves


runs = {dev: parse(D.format(dev)) for dev in DEVICES}
# Real rows per street: each chunk size c gives ((calls - 1) c, calls c], calls = games / (4 c 16).
rows = {}
for dev, (res, _) in runs.items():
  for (street, chunk), reps in res.items():
    calls = reps[0][1] // (N_T * chunk * GAMES)
    lo, hi = rows.get(street, (0, 10**9))
    rows[street] = (max(lo, (calls - 1) * chunk + 1), min(hi, calls * chunk))
for street, (lo, hi) in rows.items():
  print(f"{street}: real rows {lo}-{hi}, real games {lo * N_T * GAMES}-{hi * N_T * GAMES}")

for dev, (res, leaves) in runs.items():
  print(f"\n{DEVICES[dev]}")
  for (street, chunk), reps in res.items():
    lo, hi = rows[street]
    rates = ", ".join(f"{g / t:,.0f}" for t, g, _ in reps)
    t, g, act = reps[-1]
    real = f"{lo * N_T * GAMES / t:,.0f}-{hi * N_T * GAMES / t:,.0f}"
    print(f"  {street:>7} ({leaves[street]} leaves), {chunk * GAMES:6d} games per call: "
          f"{rates} games/s (repeats); warm: {t:5.2f} s for {g} games, act_batch {act / t:.0%}; "
          f"real games/s {real}")
