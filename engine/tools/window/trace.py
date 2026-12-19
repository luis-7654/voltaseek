#!/usr/bin/env python3
"""trace.py - parse `ds4: gpu_trace` lines of the engine log; per-section statistics and A/B comparison.

Line format (ds4_step_trace.cuh, report()):
  ds4: gpu_trace step=S n=N rows=a+b layers=L mode=capture|replay|eager head_rank=H sync_ms=T align_us=U
      peer_overlap_ms=P  <section>=sync/pct/rank0_full/rank1_full[/us_per_half] ...   (11 sections, sync sums to T)
      [attn_<part>=sync:pct:rank0:rank1:us_half ...  (9 parts, sum to attn)
       proj_qakv/proj_qb/out_oa/out_ob=...  (Q6_K details inside attn_proj / attn_out, NOT additive)]
      or ' attn_split=discarded'
Sections: embed attn route experts wait combine tp residual head gap outside.  'sync' = the section's share of the
head rank's synchronized step time (ms); rank0/rank1 = each rank's full stream time in that section.

  summarize LOG... [--group rows+mode|mode|rows] [--skip K] [--json F] [--md F]
      mean / median / p10 / p90 (sync ms) per section and part, per group; rank0/rank1 means
  compare --a LOG... --b LOG... [--label-a A --label-b B] [--boot 4000] [--json F] [--md F]
      per common group and section: mean A, mean B, B-A, % and the 95 % bootstrap CI of B-A (difference of means,
      independent resampling, fixed seed); '*' marks CIs that exclude 0.
"""
import argparse
import json
import random
import re
import statistics
import sys

SECTIONS = ["embed", "attn", "route", "experts", "wait", "combine", "tp", "residual", "head", "gap", "outside"]
PARTS = ["attn_hc", "attn_proj", "attn_engram", "attn_win", "attn_idx", "attn_topk", "attn_sparse", "attn_out",
         "attn_rest"]
DETAILS = ["proj_qakv", "proj_qb", "out_oa", "out_ob"]
TAG = "ds4: gpu_trace step="


def parse_line(line):
    body = line.split("ds4: gpu_trace ", 1)[1].split()
    f = dict(x.split("=", 1) for x in body if "=" in x)
    rec = dict(step=int(f["step"]), rows=f["rows"], mode=f["mode"], layers=int(f.get("layers", 0)),
               head_rank=int(f.get("head_rank", 0)), sync_ms=float(f["sync_ms"]),
               align_us=float(f.get("align_us", "nan")), peer_overlap_ms=float(f.get("peer_overlap_ms", "nan")),
               sec={}, r0={}, r1={}, part={}, pr0={}, pr1={}, split=None)
    for k in SECTIONS:
        if k in f:
            v = [float(c) for c in f[k].split("/")]
            rec["sec"][k], rec["r0"][k], rec["r1"][k] = v[0], v[2], v[3]
    if f.get("attn_split") == "discarded":
        rec["split"] = "discarded"
    else:
        have = [k for k in PARTS + DETAILS if k in f]
        for k in have:
            v = [float(c) for c in f[k].split(":")]
            rec["part"][k], rec["pr0"][k], rec["pr1"][k] = v[0], v[2], v[3]
        rec["split"] = "ok" if len(have) == len(PARTS + DETAILS) else ("none" if not have else "partial")
    return rec


def read_logs(paths, skip=0):
    recs, bad = [], 0
    for p in paths:
        n = 0
        with open(p, errors="replace", newline="") as fh:
            for chunk in fh:
                for line in chunk.replace("\r", "\n").split("\n"):
                    if TAG not in line:
                        continue
                    try:
                        rec = parse_line(line)
                    except (KeyError, ValueError, IndexError):
                        bad += 1
                        continue
                    n += 1
                    if n <= skip:
                        continue
                    rec["file"] = p
                    s = sum(rec["sec"].values())
                    rec["sum_ok"] = len(rec["sec"]) == len(SECTIONS) and abs(s - rec["sync_ms"]) <= 0.005 * len(SECTIONS)
                    if rec["split"] == "ok":
                        rec["parts_ok"] = abs(sum(rec["part"][k] for k in PARTS) - rec["sec"].get("attn", 0)) <= 0.01
                    recs.append(rec)
    return recs, bad


def gkey(rec, group):
    return {"rows+mode": f"rows={rec['rows']} {rec['mode']}", "mode": rec["mode"], "rows": f"rows={rec['rows']}",
            "all": "all"}[group]


def groups(recs, group):
    g = {}
    for x in recs:
        g.setdefault(gkey(x, group), []).append(x)
    return dict(sorted(g.items()))


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stat(xs):
    if not xs:
        return None
    return dict(mean=round(statistics.fmean(xs), 4), median=round(statistics.median(xs), 4),
                p10=round(q(xs, .1), 4), p90=round(q(xs, .9), 4),
                sd=round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0)


def series(rs, name):
    """Values of one quantity per record: 'sync_ms', a section, or a part/detail (records with a full split only)."""
    if name == "sync_ms":
        return [x["sync_ms"] for x in rs]
    if name in SECTIONS:
        return [x["sec"][name] for x in rs if name in x["sec"]]
    return [x["part"][name] for x in rs if x["split"] == "ok" and name in x["part"]]


def summarize(recs, group):
    out = {}
    for k, rs in groups(recs, group).items():
        split = [x for x in rs if x["split"] == "ok"]
        e = dict(n=len(rs), n_split=len(split), sum_mismatch=sum(1 for x in rs if not x["sum_ok"]),
                 parts_mismatch=sum(1 for x in split if not x.get("parts_ok", True)),
                 steps=[rs[0]["step"], rs[-1]["step"]], sync_ms=stat(series(rs, "sync_ms")), sections={}, parts={})
        for s in SECTIONS:
            st = stat(series(rs, s))
            if st:
                st["rank0_mean"] = round(statistics.fmean(x["r0"][s] for x in rs if s in x["r0"]), 4)
                st["rank1_mean"] = round(statistics.fmean(x["r1"][s] for x in rs if s in x["r1"]), 4)
                e["sections"][s] = st
        for p in PARTS + DETAILS:
            st = stat(series(split, p))
            if st:
                st["rank0_mean"] = round(statistics.fmean(x["pr0"][p] for x in split), 4)
                st["rank1_mean"] = round(statistics.fmean(x["pr1"][p] for x in split), 4)
                e["parts"][p] = st
        out[k] = e
    return out


def boot_ci(a, b, n=4000, seed=7):
    rnd = random.Random(seed)
    la, lb = len(a), len(b)
    d = []
    for _ in range(n):
        ma = sum(a[rnd.randrange(la)] for _ in range(la)) / la
        mb = sum(b[rnd.randrange(lb)] for _ in range(lb)) / lb
        d.append(mb - ma)
    d.sort()
    return d[int(0.025 * n)], d[min(n - 1, int(0.975 * n))]


def compare(ra, rb, group, boot):
    ga, gb = groups(ra, group), groups(rb, group)
    out = {}
    for k in sorted(set(ga) & set(gb)):
        e = dict(n_a=len(ga[k]), n_b=len(gb[k]), rows=[])
        for name in ["sync_ms"] + SECTIONS + PARTS + DETAILS:
            a, b = series(ga[k], name), series(gb[k], name)
            if len(a) < 2 or len(b) < 2:
                continue
            ma, mb = statistics.fmean(a), statistics.fmean(b)
            lo, hi = boot_ci(a, b, boot)
            e["rows"].append(dict(name=name, n_a=len(a), n_b=len(b), mean_a=round(ma, 4), mean_b=round(mb, 4),
                                  diff=round(mb - ma, 4), pct=round(100 * (mb - ma) / ma, 2) if ma else None,
                                  ci_lo=round(lo, 4), ci_hi=round(hi, 4), sig=lo > 0 or hi < 0))
        out[k] = e
    only = dict(a=sorted(set(ga) - set(gb)), b=sorted(set(gb) - set(ga)))
    return out, only


def md_summary(s):
    L = []
    for k, e in s.items():
        L.append(f"### {k}  (n={e['n']}, mit Attention-Teilen {e['n_split']}, Summenfehler {e['sum_mismatch']})\n")
        L.append("| Abschnitt | Mittel ms | Median ms | p10 | p90 | Anteil | Rank0 ms | Rank1 ms |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        tot = e["sync_ms"]["mean"]
        L.append(f"| **sync_ms** | {tot:.3f} | {e['sync_ms']['median']:.3f} | {e['sync_ms']['p10']:.3f} | "
                 f"{e['sync_ms']['p90']:.3f} | 100 % | | |")
        for name, st in list(e["sections"].items()) + list(e["parts"].items()):
            lab = name if name in SECTIONS else ("  ↳ " + name if name in PARTS else "    · " + name)
            L.append(f"| {lab} | {st['mean']:.3f} | {st['median']:.3f} | {st['p10']:.3f} | {st['p90']:.3f} | "
                     f"{100 * st['mean'] / tot:.1f} % | {st['rank0_mean']:.3f} | {st['rank1_mean']:.3f} |")
        L.append("")
    return "\n".join(L)


def md_compare(c, la, lb):
    L = []
    for k, e in c.items():
        L.append(f"### {k}  ({la}: n={e['n_a']}, {lb}: n={e['n_b']})\n")
        L.append(f"| Abschnitt | {la} ms | {lb} ms | Δ ms | Δ % | 95 %-KI Δ | |")
        L.append("|---|---:|---:|---:|---:|---|---|")
        for x in e["rows"]:
            L.append(f"| {x['name']} | {x['mean_a']:.3f} | {x['mean_b']:.3f} | {x['diff']:+.3f} | "
                     f"{'' if x['pct'] is None else format(x['pct'], '+.1f')} | [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}] | "
                     f"{'*' if x['sig'] else ''} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("logs", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("--a", nargs="+", required=True)
    c.add_argument("--b", nargs="+", required=True)
    c.add_argument("--label-a", default="A")
    c.add_argument("--label-b", default="B")
    c.add_argument("--boot", type=int, default=4000)
    for p in (s, c):
        p.add_argument("--group", default="rows+mode", choices=["rows+mode", "mode", "rows", "all"])
        p.add_argument("--skip", type=int, default=0, help="drop the first K trace lines of each file (warm-up)")
        p.add_argument("--mode", default=None, help="keep only this mode (capture|replay|eager)")
        p.add_argument("--json", default=None)
        p.add_argument("--md", default=None)
    a = ap.parse_args()
    filt = (lambda rs: [x for x in rs if x["mode"] == a.mode]) if a.mode else (lambda rs: rs)
    if a.cmd == "summarize":
        recs, bad = read_logs(a.logs, a.skip)
        recs = filt(recs)
        if not recs:
            sys.exit("keine gpu_trace-Zeilen")
        out = summarize(recs, a.group)
        doc = dict(tool="trace", kind="summary", files=a.logs, group=a.group, unparsable=bad, groups=out)
        md = md_summary(out)
    else:
        ra, ba = read_logs(a.a, a.skip)
        rb, bb = read_logs(a.b, a.skip)
        ra, rb = filt(ra), filt(rb)
        cmp_, only = compare(ra, rb, a.group, a.boot)
        doc = dict(tool="trace", kind="compare", label_a=a.label_a, label_b=a.label_b, files_a=a.a, files_b=a.b,
                   group=a.group, only=only, groups=cmp_, summary_a=summarize(ra, a.group),
                   summary_b=summarize(rb, a.group))
        md = md_compare(cmp_, a.label_a, a.label_b)
        if only["a"] or only["b"]:
            md += f"\nNur in {a.label_a}: {only['a']}; nur in {a.label_b}: {only['b']}\n"
    print(md)
    if a.json:
        json.dump(doc, open(a.json, "w"), indent=1)
    if a.md:
        open(a.md, "w").write(md + "\n")


if __name__ == "__main__":
    main()
