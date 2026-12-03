"""Alternative values for the RNR gadget, 10 BB preflop: cbv vs avg vs prof vs mix.

Run from the project root:
  uv run python results/2026-12-02_rnr_preflop_alt/pool.py

Reads logs/<model>_p<p>.log (the output of scripts/rnr_preflop_alt.py, one
process per model and p) and prints:
1. per (model, p, parent budget, alt): F - F_parent and F_full - F (mean over
   seats and worst seat), exploitability, value vs model;
2. per re-solved subgame with a free branch: how far avg and prof lie above
   the CBV (BB per unit of our parent mass m(j)) and the bound's cost terms
   (1 - p) sum_j m(j) (cbv(j) - alt(j)) in BB per hand, prof's part from hands
   with free parent reach < 0.01 and mix's.
Its output is pool_output.txt.
"""
import glob
import os
import re

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
NUM = r"([+-]?[\d.]+(?:e[+-]\d+)?|nan)"
ROW = re.compile(rf"^\s+([\d.]+)\s+(\d+)\s+(cbv|avg|prof|mix)\s+(SB|BB|mean)\s+{NUM}\s+{NUM}\s+"
                 rf"{NUM}\s+{NUM}\s+{NUM}\s+{NUM}")
FULL = re.compile(rf"^\s+([\d.]+)\s+full RNR\s+(SB|BB|mean)\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}")
ALT = re.compile(rf"^\s+(SB|BB)\s+\('D', (\d+)\): max\(avg - cbv\) {NUM}\s+max\(prof - cbv\) "
                 rf"{NUM} BB/unit;\s+cost avg {NUM} \(excess {NUM}\)\s+prof {NUM} \(rare hands "
                 rf"(\d+): {NUM}\)\s+mix {NUM} BB/hand")
SUB = {"1": "limp", "3": "shove"}


def parse(path):
  rows, full, alts, last = {}, {}, [], None
  for line in open(path):
    m = ROW.match(line)
    if m:
      p, root, alt, seat = float(m[1]), int(m[2]), m[3], m[4]
      vs, worst, expl, F, dpar, dfull = map(float, m.groups()[4:])
      rows[p, root, alt, seat] = dict(vs=vs, expl=expl, F=F, dpar=dpar, dfull=dfull)
      last = (p, root)
      continue
    m = FULL.match(line)
    if m:
      full[float(m[1]), m[2]] = dict(vs=float(m[3]), expl=float(m[5]), F=float(m[6]))
      continue
    m = ALT.match(line)
    if m:
      alts.append(dict(p=last[0], root=last[1], seat=m[1], sub=SUB[m[2]],
                       avg_gap=float(m[3]), prof_gap=float(m[4]), cost_avg=float(m[5]),
                       excess=float(m[6]), cost_prof=float(m[7]), rare=int(m[8]),
                       cost_rare=float(m[9]), cost_mix=float(m[10])))
  return rows, full, alts


for model in ("perturbed", "chump"):
  print(f"\n######## {model} model")
  for path in sorted(glob.glob(os.path.join(D, f"{model}_p*.log"))):
    rows, full, alts = parse(path)
    for p in sorted({k[0] for k in rows}):
      f = full[p, "mean"]
      print(f"\np = {p}: full-game RNR F {f['F']:+.5f}, expl {f['expl']:.3e}, vs model "
            f"{f['vs']:+.5f} (mean over seats, BB per hand)")
      print(f"  {'root':>5} {'alt':>5} {'F - F_par':>10} {'worst seat':>10} {'F_full - F':>10} "
            f"{'expl':>10} {'vs model':>9}")
      for root in sorted({k[1] for k in rows if k[0] == p}):
        for alt in ("cbv", "avg", "prof", "mix"):
          if (p, root, alt, "mean") not in rows:
            continue
          m = rows[p, root, alt, "mean"]
          ws = min(rows[p, root, alt, s]["dpar"] for s in ("SB", "BB"))
          print(f"  {root:>5} {alt:>5} {m['dpar']:>+10.2e} {ws:>+10.2e} {m['dfull']:>+10.2e} "
                f"{m['expl']:>10.3e} {m['vs']:>+9.5f}")
      print(f"  values per re-solved subgame (gaps in BB per unit, costs in BB per hand)")
      print(f"  {'root':>5} {'seat':>4} {'sub':>5} {'max avg-cbv':>11} {'max prof-cbv':>12} "
            f"{'cost avg':>9} {'excess':>8} {'cost prof':>9} {'rare':>4} {'of which':>9} "
            f"{'cost mix':>9}")
      for a in alts:
        if a["p"] != p or a["sub"] == "shove" and abs(a["cost_avg"]) < 1e-12 \
            and a["cost_prof"] == 0:
          continue
        print(f"  {a['root']:>5} {a['seat']:>4} {a['sub']:>5} {a['avg_gap']:>+11.2e} "
              f"{a['prof_gap']:>+12.2e} {a['cost_avg']:>9.2e} {a['excess']:>8.1e} "
              f"{a['cost_prof']:>9.2e} {a['rare']:>4} {a['cost_rare']:>9.2e} "
              f"{a['cost_mix']:>9.2e}")
