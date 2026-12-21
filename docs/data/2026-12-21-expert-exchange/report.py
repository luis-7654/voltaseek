#!/usr/bin/env python3
"""Recompute the paired tables from runs.jsonl.

A pair is one prompt (or one group of prompts sent together) that ran in both settings. Solo rows use the engine's
per-request counters. Rows with several clients use only the rounds in which all of them were decoding.
"""
import json
import random
from pathlib import Path

ROWS = [json.loads(line) for line in open(Path(__file__).with_name("runs.jsonl"))]


def mean(v):
    return sum(v) / len(v)


def load(window, arms):
    out = {}
    for r in ROWS:
        if r["window"] != window or r["arm"] not in arms:
            continue
        q, n = r["requests"], len(r["ids"])
        rounds = sum(x["rounds"] for x in q)
        lane = sum(x["cpu_lane_ms"] * x["rounds"] for x in q) / rounds
        if n > 1:
            s = [z for z in r.get("steps", []) if z.get("users") == n]
            shared = sum(z["rounds"] for z in s)
            if not shared:
                continue
            ms, tokens, took, lane = sum(z["total_ms"] for z in s) / shared, sum(z["committed"] for z in s), sum(z["total_ms"] for z in s), lane * n
            per_round = tokens / shared
        else:
            ms, tokens, took = sum(x["wall_ms"] * x["rounds"] for x in q) / rounds, sum(x["gen"] for x in q), sum(x["ms"] for x in q)
            per_round = tokens / rounds
        out.setdefault((r["case"], "+".join(r["ids"])), []).append(dict(
            ms=ms, per_round=per_round, rate=1000 * tokens / took, lane=lane,
            cpu=100 * sum(x["cpu_experts"] or 0 for x in q) / max(1, sum(x["experts"] or 0 for x in q)),
            text=tuple(sorted(c["out"] for c in r["clients"])), exact=[c["exact"] for c in r["clients"] if "exact" in c]))
    return out


def interval(v):
    random.seed(1)
    s = sorted(mean([random.choice(v) for _ in v]) for _ in range(4000))
    return s[100], s[3900]


def compare(title, a, b):
    print(f"\n## {title}\n")
    print("| Workload | Pairs | ms/round | Change | Lane ms | CPU experts | Tokens/round | Tokens/s per user | Same text |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in dict.fromkeys(k[0] for k in a):
        ks = [k for k in a if k[0] == case and k in b]
        if not ks:
            continue
        m = lambda d, f: mean([mean([x[f] for x in d[k]]) for k in ks])
        v = [100 * (mean([x["ms"] for x in b[k]]) / mean([x["ms"] for x in a[k]]) - 1) for k in ks]
        lo, hi = interval(v) if len(v) > 3 else (min(v), max(v))
        same = sum({x["text"] for x in a[k]} == {x["text"] for x in b[k]} for k in ks)
        print(f"| {case} | {len(ks)} | {m(a, 'ms'):.1f} → {m(b, 'ms'):.1f} | {mean(v):+.1f} % ({lo:+.1f} to {hi:+.1f}) | {m(a, 'lane'):.1f} → {m(b, 'lane'):.1f} "
              f"| {m(a, 'cpu'):.0f} → {m(b, 'cpu'):.0f} % | {m(a, 'per_round'):.2f} → {m(b, 'per_round'):.2f} | {m(a, 'rate'):.1f} → {m(b, 'rate'):.1f} | {same}/{len(ks)} |")


W = load
compare("Expert exchange (window 86)", W("w86", ["a1"]), W("w86", ["b1", "b2"]))
compare("Expert exchange, complete edits", W("w86", ["a1e"]), W("w86", ["b1e", "b2e"]))
compare("Copying in solo edits, both with exchange", W("w86", ["b1e", "b2e"]), W("w86", ["c1e", "c2e"]))
compare("Both together, complete edits", W("w86", ["a1e"]), W("w86", ["c1e", "c2e"]))
compare("Cold expert pages in the slow memory range (windows 83 and 87)", W("w83", ["va2"]), W("w87", ["nc1", "nc2", "nc3", "nc4"]))
compare("CPU priority with 24 load threads on the host (window 81)", W("w81", ["la1", "la2"]), W("w81", ["lb1", "lb2"]))
compare("Scheduler slice 0.1 ms under load, both with priority (window 82)", W("w82", ["sa1", "sa2"]), W("w82", ["sb1", "sb2"]))
compare("GPU 0 waits in hardware (window 88)", W("w88", ["ha1", "ha2", "ha3"]), W("w88", ["hb1", "hb2", "hb3"]))
print("\nFinal check in window 88:", {c: round(mean([x["rate"] for k, v in W("w88", ["fin", "fine"]).items() if k[0] == c for x in v]), 1) for c in ("code4", "think4", "pair", "trio", "edit")})
