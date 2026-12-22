#!/usr/bin/env python3
"""Print the tables of the README from arms.jsonl (scored settings), runs.jsonl (decode runs) and tasks.jsonl."""
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).parent


def read(name):
    f = HERE / name
    return [json.loads(line) for line in open(f)] if f.exists() else []


def mean(v):
    return sum(v) / len(v)


def arms(window):
    print(f"\n## Window {window[1:]}, scored settings\n")
    print("| Setting | KL | ± | Median | Same top token | ms/window | CPU lane ms | Picks on the CPU | Left out |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted((r for r in read("arms.jsonl") if r["window"] == window and "excluded" not in r), key=lambda r: r["kl"]):
        print(f"| {r['arm'][3:]} | {r['kl']:.3f} | {r['kl_se']:.3f} | {r['kl_p50']:.4f} | {r['top1']:.1f} % | {r['window_ms']:.1f} "
              f"| {r['lane_ms']:.1f} | {r['cpu_pct']:.1f} % | {r['skipped_pct']:.1f} % |")


def load(window, arm):
    """Runs of one setting by prompt: ms, tokens/s and tokens per round of every pass."""
    out = {}
    for r in read("runs.jsonl"):
        if r["window"] != window or r["arm"].rsplit("-", 1)[0] != arm:
            continue
        q, n = r["requests"], len(r["ids"])
        rounds = sum(x["rounds"] for x in q)
        if n > 1:
            s = [z for z in r.get("steps", []) if z.get("users") == n]
            shared = sum(z["rounds"] for z in s)
            if not shared:
                continue
            ms, tokens, took, per = sum(z["total_ms"] for z in s) / shared, sum(z["committed"] for z in s), sum(z["total_ms"] for z in s), shared
        else:
            ms, tokens, took, per = sum(x["wall_ms"] * x["rounds"] for x in q) / rounds, sum(x["gen"] for x in q), sum(x["ms"] for x in q), rounds
        out.setdefault((r["case"], "+".join(r["ids"])), []).append((ms, 1000 * tokens / took, tokens / per))
    return out


def decode(window, base, arm):
    a, b = load(window, base), load(window, arm)
    print(f"\n## Window {window[1:]}, {base} against {arm}\n")
    print("| Workload | Prompts | ms/round | Change | Tokens/round | Tokens/s per user |")
    print("|---|---:|---:|---:|---:|---:|")
    for case in dict.fromkeys(k[0] for k in a):
        ks = [k for k in a if k[0] == case and k in b]
        if not ks:
            continue
        # (the middle pass of each prompt: single stalls of the Engram disk do not decide)
        m = lambda d, i: mean([statistics.median(x[i] for x in d[k]) for k in ks])
        v = [100 * (statistics.median(x[0] for x in b[k]) / statistics.median(x[0] for x in a[k]) - 1) for k in ks]
        random.seed(1)
        s = sorted(mean([random.choice(v) for _ in v]) for _ in range(4000))
        lo, hi = (s[100], s[3900]) if len(v) > 3 else (min(v), max(v))
        print(f"| {case} | {len(ks)} | {m(a, 0):.1f} → {m(b, 0):.1f} | {mean(v):+.1f} % ({lo:+.1f} to {hi:+.1f}) | {m(a, 2):.2f} → {m(b, 2):.2f} | {m(a, 1):.1f} → {m(b, 1):.1f} |")


for w in ("w91", "w92", "w93", "w94", "w95", "w96"):
    if any(r["window"] == w for r in read("arms.jsonl")):
        arms(w)
for w, pairs in {"w93": [("heute", "auto60")], "w94": [("heute", "auto60"), ("heute", "p25auto")], "w95": [("heute", "auto60"), ("heute", "p25auto")],
                 "w96": [("auto60", "three"), ("auto60-nofly", "three-nofly")], "w97": [("heute", "neu")], "w98": [("heute", "jz")]}.items():
    for p in pairs:
        if any(r["window"] == w for r in read("runs.jsonl")):
            decode(w, *p)
print("\n## Tasks with a checkable answer\n")
for key in dict.fromkeys((r["window"], r["label"], r["set"]) for r in read("tasks.jsonl")):
    q = [r for r in read("tasks.jsonl") if (r["window"], r["label"], r["set"]) == key]
    print(f"- window {key[0][1:]}, {key[1]}, set {key[2]}: {sum(r['correct'] for r in q)} of {len(q)}, {mean([r['tokens'] for r in q]):.0f} tokens each")
