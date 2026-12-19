#!/usr/bin/env python3
"""charts.py - PNG charts for the claude24 run (matplotlib, German labels).

  timeline CSV... --out F.png [--by label|client|task] [--last-min M]
        decode tok/s and TTFT of every call over time (agentrun/multiload --csv), one point a call, rolling median
  steps TRACE.json --out F.png [--parts] [--stat mean|median]
        stacked bars of the ms per decode step by section (trace.py summarize/compare JSON), one bar per group
        (compare: A and B side by side per group); --parts stacks the attention sub-parts instead
  slots ML.json... --out F.png
        clients vs throughput: aggregate decode tok/s, aggregate output tok/s, per-client median tok/s, and
        TTFT p50/p90 (multiload JSONs, one per client count)
Runs in python:3.14-slim with matplotlib on PYTHONPATH (run_charts.sh)."""
import argparse
import csv
import json
import os
import statistics
import sys
from datetime import datetime

_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".pylib")   # (python -I ignores PYTHONPATH)
if os.path.isdir(_lib):
    sys.path.insert(0, _lib)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference categorical palette (light), fixed order - validated for adjacent pairs (dataviz skill)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#9c9c9c"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#cccccc",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "text.color": TEXT,
        "lines.linewidth": 2, "figure.facecolor": "white", "axes.facecolor": "white"})


def rolling_median(xs, ys, w):
    out = []
    for i in range(len(xs)):
        win = [y for x, y in zip(xs, ys) if xs[i] - w <= x <= xs[i] and y is not None]
        out.append(statistics.median(win) if win else None)
    return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ timeline
def timeline(a):
    rows = []
    for p in a.csv:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    rows = [r for r in rows if num(r.get("ts"))]
    if not rows:
        sys.exit("keine Zeilen")
    rows.sort(key=lambda r: float(r["ts"]))
    t0 = float(rows[0]["ts"])
    if a.last_min:
        cut = float(rows[-1]["ts"]) - 60 * a.last_min
        rows = [r for r in rows if float(r["ts"]) >= cut]
        t0 = float(rows[0]["ts"])
    keys = list(dict.fromkeys(r[a.by] for r in rows))
    if len(keys) > 8:
        top = keys[:7]
        for r in rows:
            if r[a.by] not in top:
                r[a.by] = "Sonstige"
        keys = top + ["Sonstige"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for ax, field, lab in ((axes[0], "tps", "Decode tok/s (je Aufruf)"), (axes[1], "ttft", "TTFT (s)")):
        for i, k in enumerate(keys):
            rs = [r for r in rows if r[a.by] == k and num(r.get(field)) is not None]
            if not rs:
                continue
            xs = [(float(r["ts"]) - t0) / 60 for r in rs]
            ys = [num(r[field]) for r in rs]
            c = PAL[i] if k != "Sonstige" else GREY
            ax.scatter(xs, ys, s=16, color=c, alpha=0.45, linewidths=0, label=None)
            med = rolling_median(xs, ys, a.window)
            ax.plot(xs, med, color=c, label=f"{a.by} {k}" if a.by != "label" else k)
        ax.set_ylabel(lab)
        ax.set_ylim(bottom=0)
        if field == "ttft" and a.ttft_log:
            ax.set_yscale("log")
    axes[1].set_xlabel("Zeit seit Start (min)")
    day = datetime.fromtimestamp(t0).strftime("%d.%m.%Y %H:%M")
    axes[0].set_title(a.title or f"Decode-Tempo und TTFT über die Zeit (Start {day}, Linie: gleitender Median "
                                 f"{a.window:g} min)", loc="left")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


# ------------------------------------------------------------------ steps
MAIN = ["attn", "experts", "route", "combine", "tp", "wait"]
MAIN_OTHER = ["embed", "residual", "head", "gap", "outside"]
PARTS = ["attn_proj", "attn_sparse", "attn_idx", "attn_topk", "attn_out", "attn_win"]
PARTS_OTHER = ["attn_hc", "attn_engram", "attn_rest"]
NAMES = dict(attn="Attention", experts="Experten (VRAM)", route="Routing", combine="Combine", tp="TP-Allreduce",
             wait="Warten (CPU-Lane)", attn_proj="Q/KV-Projektion", attn_sparse="Sparse-Attention",
             attn_idx="Indexer", attn_topk="Top-k", attn_out="Output-Projektion", attn_win="Fenster-Attention")


def stacks(groups, parts, stat):
    keys, other = (PARTS, PARTS_OTHER) if parts else (MAIN, MAIN_OTHER)
    out = {}
    for g, e in groups.items():
        src = e["parts"] if parts else e["sections"]
        if not src:
            continue
        vals = {k: (src[k][stat] if k in src else 0.0) for k in keys}
        vals["Sonstige"] = sum(src[k][stat] for k in other if k in src)
        out[g] = vals
    return keys + ["Sonstige"], out


def steps(a):
    d = json.load(open(a.json))
    bars = []   # (label, values)
    if d.get("kind") == "compare":
        for g in d["groups"]:
            for lab, s in ((d["label_a"], d["summary_a"]), (d["label_b"], d["summary_b"])):
                keys, st = stacks({g: s[g]}, a.parts, a.stat)
                if g in st:
                    bars.append((f"{g}\n{lab}", st[g]))
    else:
        keys, st = stacks(d["groups"], a.parts, a.stat)
        bars = list(st.items())
    keys = (PARTS if a.parts else MAIN) + ["Sonstige"]
    if not bars:
        sys.exit("keine Daten (für --parts: Zeilen mit Attention-Teilen nötig)")
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(bars) + 3.5), 5.2))
    xs = range(len(bars))
    bottom = [0.0] * len(bars)
    for i, k in enumerate(keys):
        v = [b[1][k] for b in bars]
        c = GREY if k == "Sonstige" else PAL[i]
        ax.bar(xs, v, bottom=bottom, color=c, width=0.62, edgecolor="white", linewidth=2,
               label=NAMES.get(k, k))
        bottom = [x + y for x, y in zip(bottom, v)]
    for x, t in zip(xs, bottom):
        ax.text(x, t, f"{t:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([b[0].replace("rows=", "Zeilen ") for b in bars], fontsize=8.5)
    what = "Attention-Teile" if a.parts else "Abschnitte"
    ax.set_ylabel(f"ms pro Decode-Schritt ({'Mittel' if a.stat == 'mean' else 'Median'}, Head-Rank sync)")
    ax.set_title(a.title or f"Decode-Schritt nach {what}", loc="left")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


# ------------------------------------------------------------------ slots
def slots(a):
    pts = []
    for p in a.json:
        d = json.load(open(p))
        s = d["summary"]
        e = d.get("engine") or {}
        pts.append(dict(n=s["clients"], label=d.get("label"), agg_dec=s.get("agg_decode_tok_s"),
                        agg_out=s.get("agg_out_tok_s"), per=s.get("tps_med"), p50=s.get("ttft_p50"),
                        p90=s.get("ttft_p90"), later50=s.get("ttft_later_p50"), eng=e.get("engine_tps_med")))
    pts.sort(key=lambda x: x["n"])
    ns = [p["n"] for p in pts]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, (k, lab) in enumerate((("agg_dec", "Summe Decode tok/s (während Decode)"),
                                  ("agg_out", "Ausgabe-tok/s gesamt (über Laufzeit)"),
                                  ("per", "Median tok/s je Client"))):
        ys = [p[k] for p in pts]
        if any(y is not None for y in ys):
            ax1.plot(ns, ys, marker="o", markersize=7, color=PAL[i], label=lab)
            for x, y in zip(ns, ys):
                if y is not None:
                    ax1.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center",
                                 fontsize=8.5, color=TEXT)
    ax1.set_xlabel("Gleichzeitige Clients (Slots)")
    ax1.set_ylabel("tok/s")
    ax1.set_ylim(bottom=0)
    ax1.set_xticks(ns)
    ax1.set_title("Durchsatz nach Slots", loc="left")
    ax1.legend(loc="lower right")
    for i, (k, lab) in enumerate((("p50", "TTFT p50"), ("p90", "TTFT p90"), ("later50", "TTFT p50 Folgeturns"))):
        ys = [p[k] for p in pts]
        if any(y is not None for y in ys):
            ax2.plot(ns, ys, marker="o", markersize=7, color=PAL[i + 3], label=lab)
    ax2.set_xlabel("Gleichzeitige Clients (Slots)")
    ax2.set_ylabel("TTFT (s)")
    ax2.set_ylim(bottom=0)
    ax2.set_xticks(ns)
    ax2.set_title("Time to First Token nach Slots", loc="left")
    ax2.legend(loc="upper left")
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


def main():
    style()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("timeline")
    t.add_argument("csv", nargs="+")
    t.add_argument("--by", default="label", choices=["label", "client", "task"])
    t.add_argument("--window", type=float, default=2.0, help="rolling median window (min)")
    t.add_argument("--last-min", type=float, default=None)
    t.add_argument("--ttft-log", action="store_true")
    s = sub.add_parser("steps")
    s.add_argument("json")
    s.add_argument("--parts", action="store_true")
    s.add_argument("--stat", default="mean", choices=["mean", "median"])
    l_ = sub.add_parser("slots")
    l_.add_argument("json", nargs="+")
    for p in (t, s, l_):
        p.add_argument("--out", required=True)
        p.add_argument("--title", default=None)
    a = ap.parse_args()
    dict(timeline=timeline, steps=steps, slots=slots)[a.cmd](a)


if __name__ == "__main__":
    main()
