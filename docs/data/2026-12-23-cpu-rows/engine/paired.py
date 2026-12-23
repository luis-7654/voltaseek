#!/usr/bin/env python3
"""Paired comparison of rounds.csv: each prompt group's pass against the same group and pass of the other arm, geometric mean,
95 % interval from resampling the prompt groups.  Writes nothing; prints one line per comparison."""
import csv, math, pathlib, random, statistics as S

rows = list(csv.DictReader(open(pathlib.Path(__file__).with_name("rounds.csv"))))
V = {(r["arm"], int(r["users"]), r["group"], int(r["pass"])): r for r in rows}


def change(base, arm, users, field, first=1):
    g = {}
    for (a, n, k, p), r in V.items():
        if a == arm and p >= first and users in (0, n) and (base, n, k, p) in V:
            g.setdefault((n, k), []).append(math.log(float(r[field]) / float(V[base, n, k, p][field])))
    ks = sorted(g)
    mean = lambda w: 100 * (math.exp(S.mean(x for k in w for x in g[k])) - 1)
    random.seed(1)
    s = sorted(mean([random.choice(ks) for _ in ks]) for _ in range(4000))
    return f"{mean(ks):+.1f} [{s[100]:+.1f}, {s[3900]:+.1f}]"


for first in (1, 2):
    print("all four passes" if first == 1 else "without the first pass after the restart")
    for base, arm in (("off", "rows"), ("off", "rows+tail"), ("rows", "rows+tail")):
        for users in (1, 2, 3, 0):
            print(f"  {base} -> {arm}, {users or 'all'} users:",
                  ", ".join(f"{f} {change(base, arm, users, f, first)} %" for f in ("ms_round", "lane_ms", "tokens_round", "tokens_s")))
