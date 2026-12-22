#!/usr/bin/env python3
"""Tokens per second of all users together, before and after, from runs.jsonl. Groups with a disk stall are left out."""
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
D = {}
for r in map(json.loads, open(HERE / "runs.jsonl")):
    n = len(r["ids"])
    if r["case"] not in ("p2", "t3"):
        continue
    s, q = [z for z in r["steps"] if z["users"] == n], r["requests"]
    wait = n * sum(x["engram_ms"] * x["rounds"] for x in q) / sum(x["rounds"] for x in q) / 2
    D.setdefault((n, " + ".join(r["ids"])), {}).setdefault(r["arm"].split("-")[0], []).append(
        (sum(z["committed"] for z in s), sum(z["total_ms"] for z in s) / n, sum(z["rounds"] for z in s) / n,
         sum(z["verify_rows"] for z in s), wait > 25))


def ratio(keys, arm, i, j):
    v = [x for k in keys for x in D[k][arm] if not x[4]]
    return sum(x[i] for x in v) / sum(x[j] for x in v)


rows = []
print("| | Before | After | Change |\n|---|---:|---:|---:|")
for n, name in ((2, "Two users"), (3, "Three users")):
    ks = [k for k in D if k[0] == n]
    rate = lambda keys, arm: 1000 * ratio(keys, arm, 0, 1)
    b, a = rate(ks, "before"), rate(ks, "after")
    random.seed(1)
    s = sorted(rate(w, "after") / rate(w, "before") - 1 for w in ([random.choice(ks) for _ in ks] for _ in range(2000)))
    print(f"| **{name}, tokens/s together** | **{b:.1f}** | **{a:.1f}** | **{100 * (a / b - 1):+.1f} %** ({100 * s[50]:+.1f} to {100 * s[1950]:+.1f}) |")
    for what, i, j, d in (("ms per round", 1, 2, 1), ("rows per round", 3, 2, 1), ("tokens per round", 0, 2, 2)):
        x, y = ratio(ks, "before", i, j), ratio(ks, "after", i, j)
        print(f"| {name}, {what} | {x:.{d}f} | {y:.{d}f} | {100 * (y / x - 1):+.1f} % |")
    for k in ks:
        print(f"| {k[1]} | {rate([k], 'before'):.1f} | {rate([k], 'after'):.1f} | {100 * (rate([k], 'after') / rate([k], 'before') - 1):+.1f} % |")
    rows.append([name, round(b, 2), round(a, 2)])
(HERE / "decode.json").write_text(json.dumps({
    "title": "Verify by the drafter's confidence", "kind": "2 × V100",
    "subtitle": "Tokens/s of all users together · 4 groups, 3 passes each · Dec 22", "before": "earlier planner", "after": "by confidence",
    "unit": "", "decimals": 1, "lower_is_better": False, "rows": rows}, indent=1, ensure_ascii=False) + "\n")
