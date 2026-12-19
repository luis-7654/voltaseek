#!/usr/bin/env python3
"""roundstat.py - the headline number of every voltaseek measurement: milliseconds per decode round.

tok/s swings by about +-20 % between runs of the same build because the draft acceptance moves (0.53-0.83 seen on
19 Dec 2026); the time per round is the engine's own work and is what a change to the engine moves. So every report
shows ms per round first (median, p90, 95 % interval), per request kind (thinking / other), and tok/s only next to
the tokens per round and the draft acceptance that produced it.

Input: the per-request engine summary the bench writes (<label>-engine.json, keys "aggregate" and "requests").
Each request carries "rounds", "round_ms" and per kind {"rounds", "ms", "offered", "accepted"}.

  roundstat.py A-engine.json [B-engine.json ...]     one block per file
  roundstat.py --ab A-engine.json B-engine.json      plus B vs A in ms and %, and whether the 95 % intervals overlap
  roundstat.py --json ...                            machine-readable

The 95 % interval is a bootstrap over requests (2000 resamples, fixed seed) of the round-weighted mean, so it shows
how much the number would move with another mix of the same prompts. A change counts as real only when it is
outside the other run's interval AND repeats in the second A/B pair of an ABAB window (docs/WINDOW.md).
"""
import json
import random
import sys

KINDS = ("thinking", "other")


def wquant(pairs, q):
    """Weighted quantile of (value, weight) pairs."""
    pairs = sorted(p for p in pairs if p[1] > 0)
    tot = sum(w for _, w in pairs)
    if not tot:
        return None
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= q * tot:
            return v
    return pairs[-1][0]


def kind_rows(req, kind):
    k = req.get(kind) or {}
    r, ms = k.get("rounds") or 0, k.get("ms") or 0.0
    if r <= 0:
        return None
    return dict(rounds=r, ms_round=ms / r, ms=ms, offered=k.get("offered") or 0, accepted=k.get("accepted") or 0)


def stats(path, boot=2000, seed=4242):
    d = json.load(open(path))
    reqs = d.get("requests") or []
    agg = d.get("aggregate") or {}
    out = dict(file=path, requests=len(reqs), lane_ms_median=agg.get("cpu_lane_ms_median"),
               draft_ms_median=agg.get("draft_ms_median"), prefill_tok_s=agg.get("prefill_tok_s"))
    rnd = random.Random(seed)
    for kind in KINDS:
        rows = [x for x in (kind_rows(q, kind) for q in reqs) if x]
        if not rows:
            out[kind] = None
            continue
        rounds = sum(x["rounds"] for x in rows)
        ms = sum(x["ms"] for x in rows)
        acc = sum(x["accepted"] for x in rows)
        off = sum(x["offered"] for x in rows)
        means = []
        for _ in range(boot):
            s = [rows[rnd.randrange(len(rows))] for _ in rows]
            means.append(sum(x["ms"] for x in s) / sum(x["rounds"] for x in s))
        means.sort()
        tok_round = (rounds + acc) / rounds
        out[kind] = dict(n_req=len(rows), rounds=rounds,
                         ms_round_mean=round(ms / rounds, 2),
                         ms_round_median=round(wquant([(x["ms_round"], x["rounds"]) for x in rows], 0.5), 2),
                         ms_round_p90=round(wquant([(x["ms_round"], x["rounds"]) for x in rows], 0.9), 2),
                         ci95=[round(means[int(0.025 * boot)], 2), round(means[int(0.975 * boot) - 1], 2)],
                         tok_round=round(tok_round, 3),
                         acceptance=round(acc / off, 3) if off else None,
                         tok_s=round(1000.0 * tok_round / (ms / rounds), 2))
    return out


def line(s):
    parts = []
    for kind in KINDS:
        k = s.get(kind)
        if not k:
            continue
        parts.append(f"{kind}: {k['ms_round_median']} ms/Runde (p90 {k['ms_round_p90']}, Mittel {k['ms_round_mean']}, "
                     f"95 % {k['ci95'][0]}-{k['ci95'][1]}, {k['rounds']} Runden) | {k['tok_s']} tok/s bei "
                     f"{k['tok_round']} Tok/Runde, Annahme {k['acceptance']}")
    parts.append(f"Lane {s['lane_ms_median']} ms, Draft {s['draft_ms_median']} ms, Prefill {s['prefill_tok_s']} tok/s")
    return "\n  ".join([s["file"]] + parts)


def ab(a, b):
    res = []
    for kind in KINDS:
        x, y = a.get(kind), b.get(kind)
        if not x or not y:
            continue
        d = y["ms_round_mean"] - x["ms_round_mean"]
        sep = y["ci95"][1] < x["ci95"][0] or y["ci95"][0] > x["ci95"][1]
        verdict = ("schneller" if d < 0 else "langsamer") if sep else "Rauschen (Intervalle überlappen)"
        res.append(f"{kind}: {x['ms_round_mean']} -> {y['ms_round_mean']} ms/Runde ({d:+.2f} ms, "
                   f"{100 * d / x['ms_round_mean']:+.1f} %): {verdict}; Tok/Runde {x['tok_round']} -> {y['tok_round']}")
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ss = [stats(p) for p in args]
    if "--json" in sys.argv:
        print(json.dumps(ss, indent=1))
    else:
        for s in ss:
            print(line(s))
        if "--ab" in sys.argv and len(ss) == 2:
            print("\n".join(ab(ss[0], ss[1])))
