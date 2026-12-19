#!/usr/bin/env python3
# Auswertung der Batching-Arme: python3 -I m3_eval.py <results-dir> <label> [<label> ...]
import json, os, re, sys

d = sys.argv[1]
for lab in sys.argv[2:]:
    j = os.path.join(d, f"{lab}-n2-ml.json")
    e = os.path.join(d, f"{lab}-n2-ml-engine.log")
    if not os.path.exists(j):
        print(lab, "fehlt"); continue
    s = json.load(open(j))["summary"]
    txt = open(e, errors="replace").read().replace("\r", "\n")
    dc = [l for l in txt.splitlines() if "ms a round by its rows" in l]
    pair = {}
    if dc:
        m = re.search(r"2 at once (.*)$", dc[-1])
        if m:
            for part in m.group(1).split("|"):
                for r, ms, n in re.findall(r"(\d+):([\d.]+)\((\d+)\)", part):
                    pair.setdefault(int(r), []).append((float(ms), int(n)))
    tot = sum(n for v in pair.values() for _, n in v)
    wavg = sum(ms * n for v in pair.values() for ms, n in v) / tot if tot else 0
    rows = sum(r * n for r, v in pair.items() for _, n in v) / tot if tot else 0
    an = re.findall(r"anatomy rid=\d+ rounds=(\d+) wall_ms=([\d.]+).*; (\d+) running\)", txt)
    an1 = [(int(a), float(b)) for a, b, c in an if c != "0"]
    awall = sum(a * b for a, b in an1) / sum(a for a, _ in an1) if an1 else 0
    mul = re.findall(r"ds4: multi rid=\d+ graph_skips=(\d+) graph_captures=(\d+) pipe3=(\d+)", txt)
    sk = sum(int(a) for a, _, _ in mul)
    sp = re.findall(r"split rid=\d+ shifted=\d+ captures=(\d+) hits=(\d+) pair_hits=(\d+)", txt)
    cap = sum(int(a) for a, _, _ in sp); hits = sum(int(b) for _, b, _ in sp); ph = sum(int(c) for _, _, c in sp)
    disarm = "disarmed" in txt
    by2 = s.get("by_k", {}).get("2", {})
    print(f"{lab}: pair_round_wavg={wavg:.1f}ms rows={rows:.1f} n={tot} | anat_wall(running)={awall:.1f}ms | "
          f"agg_decode={s['agg_decode_tok_s']} both={by2.get('agg_tps_est')}({by2.get('calls')}) out={s['out_tokens']} "
          f"makespan={s['makespan_s']} | split cap={cap} hits={hits} pair_hits={ph} multi_skips={sk} disarmed={disarm}")
    print("   2 at once:", " ".join(f"{r}:{'/'.join(f'{ms:.0f}({n})' for ms, n in v)}" for r, v in sorted(pair.items())))
