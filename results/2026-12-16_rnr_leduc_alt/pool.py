"""Tables of results/2026-12-16_rnr_leduc_alt from its logs.

Run from the project root: python results/2026-12-16_rnr_leduc_alt/pool.py
Each log is one call of scripts/rnr_leduc_alt.py. A row is one blueprint, p and
alternative value; exploitabilities are exact, in chips per hand, summed over
our two seats (and averaged over the noise seeds where there are any).
"""

from __future__ import annotations

from pathlib import Path

LOGS = Path(__file__).parent / "logs"
COLS = ["expl", "bp_expl", "once", "prev", "vs", "EXP", "short", "offered", "violated"]


def read(name):
  # {p: {alt: {blueprint: row}}} in the log's order.
  out = {}
  for line in (LOGS / f"{name}.txt").read_text().splitlines()[3:]:
    f = line.split()
    row = dict(zip(COLS, [float(x.rstrip("%")) for x in f[3:12]]))
    out.setdefault(float(f[1]), {}).setdefault(f[2], {})[f[0]] = row
  return out


def mean(rows, col="expl"):
  return sum(r[col] for r in rows.values()) / len(rows)


def table(name, p, d):
  alts = list(d)
  print(f"\n## {name}, p = {p:g}: exploitability\n")
  print("| Blueprint | Blueprint alone | First solve played on | " + " | ".join(alts) + " |")
  print("|---" * (3 + len(alts)) + "|")
  for b, r in d["bp"].items():
    low = min(d[a][b]["expl"] for a in alts)
    cells = [f"**{d[a][b]['expl']:.3f}**" if d[a][b]["expl"] == low else f"{d[a][b]['expl']:.3f}"
             for a in alts]
    print(f"| {b} | {r['bp_expl']:.3f} | {r['once']:.3f} | " + " | ".join(cells) + " |")
  print(f"| mean | {mean(d['bp'], 'bp_expl'):.3f} | {mean(d['bp'], 'once'):.3f} | "
        + " | ".join(f"{mean(d[a]):.3f}" for a in alts) + " |")


def facts(name, p, d):
  # The statements of summary.md about one sweep.
  B = list(d["bp"])
  print(f"\n{name}, p = {p:g}:")
  print(f"  prev below bp on {sum(d['prev'][b]['expl'] < d['bp'][b]['expl'] for b in B)} of {len(B)}; "
        + "; ".join(f"{a} lowest on {sum(d[a][b]['expl'] == min(d[x][b]['expl'] for x in d) for b in B)}"
                    for a in d))
  for a in d:
    v = [d[a][b] for b in B]
    worse = [b for b in B if d[a][b]["expl"] > d[a][b]["once"]]
    print(f"  {a:<10} worse than the first solve: {worse or 'never'}; "
          f"violated {min(r['violated'] for r in v):.0f}-{max(r['violated'] for r in v):.0f}%, "
          f"EXP {min(r['EXP'] for r in v):.2f}-{max(r['EXP'] for r in v):.2f}; "
          f"mean value against the model {mean(d[a], 'vs'):+.3f}")


def main():
  names = [f"{n}{e}" for e in ("", "_every") for n in ("main", "noise0.4", "noise1.1")]
  data = {n: read(n) for n in names + ["iters5000", "depth2"]}
  for n, d in data.items():
    for p in d:
      table(n, p, d[p])
  print("\n# Means over the blueprints")
  for n, d in data.items():
    for p in d:
      print(f"{n:<15} p {p:g}: " + "  ".join(f"{a} {mean(d[p][a]):.3f}" for a in d[p]))
  # Summed over the seats the game value cancels, so this is the RNR objective.
  print("\n# Mean RNR objective, p (value against the model) - (1 - p) exploitability")
  for n, d in data.items():
    for p in d:
      print(f"{n:<15} p {p:g}: " + "  ".join(
        f"{a} {p * mean(d[p][a], 'vs') - (1 - p) * mean(d[p][a]):+.3f}" for a in d[p]))
  print("\n# Re-solving at every decision against reusing solves (blueprints where it is worse)")
  for n in ("main", "noise0.4", "noise1.1"):
    for p in data[n]:
      x, y = data[n][p], data[f"{n}_every"][p]
      print(f"{n:<10} p {p:g}: " + "  ".join(
        f"{a} {sum(y[a][b]['expl'] > x[a][b]['expl'] for b in x[a])} of {len(x[a])}" for a in x))
  print("\n# Facts")
  for n, d in data.items():
    for p in d:
      facts(n, p, d[p])


if __name__ == "__main__":
  main()
