"""GPU 0 against GPU 1 in `ds4: gpu_trace` lines: what the same attention kernels take on each, per half layer.

usage: rank_gap.py FILE... [--json]     FILE: an engine log or a runs.jsonl of a trace window
Both GPUs run the same attention kernels on equal shares, so a gap that does not grow with the rows is not computing time.
Only split steps with a complete attention split count; the marks take two for a triple's two-run half, which has none.
"""
import collections, json, statistics as S, sys

HALVES = 80
PARTS = ("proj_qakv", "proj_qb", "out_oa", "out_ob", "attn_win", "attn_hc")

def lines(path):
    raw = open(path, errors="replace").read()
    if path.endswith(".jsonl"):
        for l in raw.split("\n"):
            if "gpu_trace step=" not in l: continue
            todo = [json.loads(l)]
            while todo:
                x = todo.pop()
                if isinstance(x, str): yield from (y for y in x.split("\n") if "gpu_trace step=" in y)
                elif isinstance(x, dict): todo += list(x.values())
                elif isinstance(x, list): todo += x
    else:
        yield from (y for y in raw.replace("\r", "\n").split("\n") if "gpu_trace step=" in y)

def parse(line):
    f = dict(x.split("=", 1) for x in line.split("ds4: gpu_trace ", 1)[1].split() if "=" in x)
    if "+" not in f.get("rows", ""): return None
    r = dict(mode=f["mode"], rows=sum(map(int, f["rows"].split("+"))), a={}, b={})
    for k in ("attn", "route", "experts", "wait", "tp"):
        v = [float(c) for c in f[k].split("/")]; r["a"][k], r["b"][k] = v[2], v[3]
    for k in PARTS:
        if k in f: v = [float(c) for c in f[k].split(":")]; r["a"][k], r["b"][k] = v[2], v[3]
    return r

def table(paths):
    g = collections.defaultdict(list)
    for p in paths:
        for l in lines(p):
            try: r = parse(l)
            except (KeyError, ValueError, IndexError): continue
            if r: g[r["mode"]].append(r)
    out = {}
    for mode, v in g.items():
        if len(v) < 5: continue
        t = {}
        for k in ("attn", "route", "experts", "wait", "tp") + PARTS:
            w = [x for x in v if k in x["a"]]
            if len(w) >= 5: t[k] = [round(S.median(x[s][k] for x in w), 2) for s in "ab"]
        out[mode] = dict(steps=len(v), rows=round(S.fmean(x["rows"] for x in v), 1), ms=t)
    return out

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--json"]
    t = table(args)
    if "--json" in sys.argv: print(json.dumps(t)); sys.exit()
    for mode, v in sorted(t.items(), key=lambda x: -x[1]["steps"]):
        print(f"{mode}: {v['steps']} steps of {v['rows']} rows on average, median ms a step on GPU 0 / GPU 1, gap a half layer")
        for k, (a, b) in v["ms"].items(): print(f"   {k:10} {a:6.2f} / {b:6.2f}   {1000 * (a - b) / HALVES:+6.0f} us")
