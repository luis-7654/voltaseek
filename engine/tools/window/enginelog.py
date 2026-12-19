#!/usr/bin/env python3
"""enginelog.py - parse the engine's per-request lines (same regex as /root/ds4-bench/bench_engine.py) and summarize.

  maya ds4 serve: request N: prompt P tokens = R reused + X read in T ms (..), G generated in U ms (S tok/s,
                  K conversations running; drafts A of B kept, ...)
K counts the OTHER conversations still running when this request finished (0 = alone).
Usage:  python3 enginelog.py ENGINE.log [--json]     (CR-separated logs are fine)"""
import json
import re
import statistics
import sys

REQ = re.compile(r"request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated "
                 r"in (\d+) ms \(([\d.]+) tok/s, (\d+) conversations running(?:; drafts (\d+) of (\d+) kept)?")


def lines(path):
    with open(path, errors="replace", newline="") as f:
        for chunk in f:
            for l in chunk.replace("\r", "\n").split("\n"):
                if l:
                    yield l


def parse_requests(path):
    out = []
    for l in lines(path):
        m = REQ.search(l)
        if not m:
            continue
        q = dict(rid=int(m[1]), prompt=int(m[2]), reused=int(m[3]), read=int(m[4]), read_ms=int(m[5]),
                 gen=int(m[6]), gen_ms=int(m[7]), tps=float(m[8]), running=int(m[9]))
        if m[10] is not None:
            q.update(kept=int(m[10]), offered=int(m[11]))
        out.append(q)
    return out


def summary(reqs):
    med = lambda xs: round(statistics.median(xs), 2) if xs else None
    dec = [q for q in reqs if q["gen"] > 1]
    by = {}
    for q in dec:
        by.setdefault(q["running"] + 1, []).append(q["tps"])
    return dict(requests=len(reqs),
                prefill_tok_s=round(sum(q["read"] for q in reqs) / max(1e-9, sum(q["read_ms"] for q in reqs) / 1e3), 1),
                read_tokens=sum(q["read"] for q in reqs), reused_tokens=sum(q["reused"] for q in reqs),
                decode_tps_med=med([q["tps"] for q in dec]),
                decode_tps_weighted=round(sum(q["gen"] for q in dec) / max(1e-9, sum(q["gen_ms"] for q in dec) / 1e3), 2),
                tps_by_conversations={str(k): dict(n=len(v), tps_med=med(v)) for k, v in sorted(by.items())})


if __name__ == "__main__":
    reqs = parse_requests(sys.argv[1])
    s = summary(reqs)
    print(json.dumps(s, indent=None if "--json" not in sys.argv else 1))
