#!/usr/bin/env python3
"""Mittel der Attention-Unterabschnitte aus `ds4: gpu_trace`-Zeilen.

Aufruf: gpu_trace_attn.py ENGINE.log [...] [--rows] [--json]

Je Modus (capture/replay/eager), mit --rows zusätzlich je Zeilenaufteilung,
Mittel je Abschnitt in ms pro Schritt: Sync-Anteil (Head-Rank), Anteil an
attn, volle Stream-Zeit Rank 0 und Rank 1, µs je Halbblock. Die Teile
attn_* summieren sich zu attn; proj_*/out_* sind Q6_K-Details innerhalb von
attn_proj bzw. attn_out und werden nicht addiert.
"""
import collections
import json
import sys

PARTS = ["attn_hc", "attn_proj", "attn_engram", "attn_win", "attn_idx",
         "attn_topk", "attn_sparse", "attn_out", "attn_rest"]
DETAILS = ["proj_qakv", "proj_qb", "out_oa", "out_ob"]
SECTIONS = 11  # embed .. outside, '/'-Felder der Basiszeile


def parse(line):
    body = line.split("ds4: gpu_trace ", 1)[1].split()
    f = dict(x.split("=", 1) for x in body if "=" in x)
    base = {k: [float(c) for c in v.split("/")] for k, v in f.items() if "/" in v}
    sub = {k: [float(c) for c in v.split(":")] for k, v in f.items() if ":" in v}
    if len(base) != SECTIONS or abs(sum(v[0] for v in base.values()) - float(f["sync_ms"])) > 0.005:
        raise ValueError("Basiszeile unvollständig")
    return f, base, sub


def main(argv):
    files = [a for a in argv if not a.startswith("--")]
    by_rows = "--rows" in argv
    groups = collections.defaultdict(list)
    discarded = collections.Counter()
    for path in files:
        for line in open(path, errors="replace"):
            if "ds4: gpu_trace " not in line:
                continue
            f, base, sub = parse(line)
            key = (f["mode"], f["rows"]) if by_rows else (f["mode"],)
            if not all(k in sub for k in PARTS + DETAILS):
                discarded[key] += 1
                continue
            total = sum(sub[k][0] for k in PARTS)
            if abs(total - base["attn"][0]) > 0.005:
                raise SystemExit(f"Teile {total:.4f} != attn {base['attn'][0]:.4f}: {line.strip()}")
            groups[key].append((base, sub))
    if not groups:
        raise SystemExit("Keine Zeilen mit Attention-Teilen" +
                         (f" ({sum(discarded.values())} verworfen)" if discarded else ""))
    out = {}
    for key in sorted(groups):
        rows = groups[key]
        n = len(rows)
        mean = lambda k, c: sum(s[k][c] for _, s in rows) / n
        attn = sum(b["attn"][0] for b, _ in rows) / n
        sync = sum(sum(v[0] for v in b.values()) for b, _ in rows) / n
        res = {"n": n, "discarded": discarded[key], "sync_ms": round(sync, 4), "attn_ms": round(attn, 4),
               "parts": {}}
        for k in PARTS + DETAILS:
            res["parts"][k] = {"ms": round(mean(k, 0), 4),
                               "pct_attn": round(100 * mean(k, 0) / attn, 2) if attn else 0.0,
                               "rank0_ms": round(mean(k, 2), 4), "rank1_ms": round(mean(k, 3), 4),
                               "us_half": round(mean(k, 4), 2)}
        out[" ".join(key)] = res
    for key in sorted(set(discarded) - set(groups)):
        out[" ".join(key)] = {"n": 0, "discarded": discarded[key]}
    if "--json" in argv:
        json.dump(out, sys.stdout, indent=1)
        print()
        return
    for name, res in out.items():
        if not res["n"]:
            print(f"{name}: nur verworfene Teilzeilen ({res['discarded']})")
            continue
        print(f"{name}: {res['n']} Proben, verworfen {res['discarded']}, Sync {res['sync_ms']} ms, "
              f"attn {res['attn_ms']} ms")
        print(f"  {'Abschnitt':12} {'Sync ms':>9} {'% attn':>7} {'Rank0 ms':>9} {'Rank1 ms':>9} {'µs/Halb':>8}")
        for k in PARTS + DETAILS:
            p = res["parts"][k]
            if k == DETAILS[0]:
                print("  davon Q6_K (nicht addieren):")
            print(f"  {k:12} {p['ms']:9.4f} {p['pct_attn']:7.2f} {p['rank0_ms']:9.4f} "
                  f"{p['rank1_ms']:9.4f} {p['us_half']:8.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
