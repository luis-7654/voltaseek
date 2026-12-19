#!/usr/bin/env python3
"""tools/ds4_lane_census.py - read a DS4_LANE_CENSUS file (src/ds4/ds4_lane_census.hpp) and report where the decode
CPU lane's time goes: by expert format, how concentrated the heat is, which experts the recode cache would pay off for
per GB of RAM, how well the current recode budget is spent, and how much RAM cold copies hold.

The lane is bound by unpacking (IQ1_S ~15-18 GB/s a socket, not DDR4's ~55), so the model is time = bytes read /
(sockets x a format's GB/s a socket), an expert's matrices read once a call whatever its token count.  The default
GB/s are offline numbers (2x Xeon E5-2699 v3, 18 threads a socket, 1-2 tokens), each in its own format's bytes -
by them a recode pays off far less than the engine's Broadwell notes on the recode cache say (iq1x 1.6x the bytes at
~1.8x the GB/s; q4x 2x the bytes at ~1.6x), so calibrate them on the box before acting on the numbers:
    numactl -N0 -m0 ds4_iq1_fast_test --bench --threads 14     (iq1_s, iq1x)
    numactl -N0 -m0 ds4_iq2_rows_test --bench --threads 14     (iq2_xxs, iq2_xs, iq2_s, q4x, q4x16)
and pass them as --bw iq1_s=15.2,iq1x=27.0,...

    python3 tools/ds4_lane_census.py census.csv [--bw fmt=GBps,...] [--sockets 2] [--budgets 0.5,1,2,3,5] [--json]

--export-profile <out.txt> also writes the anonymised lane profile ds4_lane_bench --replay reads ("# ds4 lane profile v1":
per layer the formats, lane calls, the histograms of experts a call, tokens an expert and reuse distance, and the heat
as the experts' call counts, sorted - no expert ids, no tokens, no prompts).  A v2 census (DS4_LANE_CENSUS_GROUPS=1)
gives the histograms as counted; a v1 census only totals, from which they are estimated (the layer is marked est=1).
--synthetic --seed N --layers L [--experts E] writes a deterministic plausible profile instead (no census; CI's).

The profile's lines (whitespace separated; a layer is its L line and the lines after it, up to the next L):
    # ds4 lane profile v1                       first line; '#' lines elsewhere are comments
    S <source> <steps> <experts>                source: census_v1 | census_v2 | synthetic; steps: the busiest layer's lane
                                                calls; experts: routed experts a layer
    L <il> <gu_type> <dn_type> <calls> <est> <gu_kind> <dn_kind> <gu_raw> <dn_raw> <gu_rc> <dn_rc>
                                                a layer: the types (lower case), its lane calls, est=1 when the
                                                histograms are estimated, the recode cache's kinds (0: none; 1 q4x,
                                                2 iq1x, 3 q4x16 from IQ2_XS, 4 q4x16 from IQ2_S, 5 iq1_lut) and an
                                                expert's raw / recoded bytes (both roles, all NUMA parts)
    K <c1> .. <c16> <c17plus>                   lane calls by the number of experts (entries) in the call
    G <n1> .. <n16> <n17plus>                   entries by tokens an expert
    R <d1> <d2_4> <d5_16> <d17plus> <first>     entries by lane calls since the same expert's previous entry
    H <c> <c> ..                                the experts' call counts, descending, those above 0 (the heat)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

GB = 1024 ** 3
DEFAULT_BW = {   # GB/s a socket (see the docstring)
    "iq1_s": 17.0, "iq2_xxs": 28.0, "iq2_xs": 30.0, "iq2_s": 36.0,
    "iq1x": 30.0, "q4x": 44.0, "q4x16": 45.0,
}
KIND = {0: None, 1: "q4x", 2: "iq1x", 3: "q4x16", 4: "q4x16", 5: "iq1_lut"}


@dataclass
class Layer:
    il: int
    gu_type: str
    dn_type: str
    gu_kind: int
    dn_kind: int
    gu_raw: int
    dn_raw: int
    gu_rc: int
    dn_rc: int
    lane_calls: int


@dataclass
class Expert:
    il: int
    e: int
    in_ram: bool
    rc_gu: bool
    rc_dn: bool
    prof: int
    calls: int
    rows: int
    rc_gu_calls: int
    rc_dn_calls: int
    extra: dict = field(default_factory=dict)


def parse(path: str, groups: dict | None = None) -> tuple[dict[int, Layer], list[Expert]]:
    """groups (v2 files): filled as {'G' | 'C' | 'R': {il: [counts]}}"""
    layers: dict[int, Layer] = {}
    experts: list[Expert] = []
    with open(path) as f:
        head = f.readline().strip()
        if head not in ("# ds4 lane census v1", "# ds4 lane census v2"):
            raise SystemExit(f"{path}: not a ds4 lane census v1 / v2 file")
        version = int(head[-1])
        for n, line in enumerate(f, 2):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split(",")
            if p[0] == "L" and len(p) == 11:
                layers[int(p[1])] = Layer(int(p[1]), p[2].lower(), p[3].lower(), int(p[4]), int(p[5]),
                                          *map(int, p[6:11]))
            elif p[0] == "E" and len(p) == 11:
                v = list(map(int, p[1:]))
                experts.append(Expert(v[0], v[1], bool(v[2]), bool(v[3]), bool(v[4]), *v[5:]))
            elif version == 2 and p[0] in ("G", "C", "R") and len(p) == {"G": 19, "C": 19, "R": 7}[p[0]]:
                if groups is not None:
                    groups.setdefault(p[0], {})[int(p[1])] = list(map(int, p[2:]))
            else:
                raise SystemExit(f"{path}:{n}: unexpected record: {line}")
    return layers, experts


def ms(nbytes: float, fmt: str, bw: dict[str, float], sockets: int) -> float:
    if fmt not in bw:
        raise SystemExit(f"no GB/s for format {fmt!r}: pass --bw {fmt}=<GB/s a socket>")
    return nbytes / (sockets * bw[fmt] * 1e9) * 1e3


def analyse(layers: dict[int, Layer], experts: list[Expert], bw: dict[str, float], sockets: int,
            budgets: list[float]) -> dict:
    steps = max((l.lane_calls for l in layers.values()), default=0)
    if steps == 0:
        raise SystemExit("the census has no lane calls yet (decode with DS4_LANE_CENSUS set, then read it)")
    out: dict = {"steps": steps, "sockets": sockets, "bw": bw}

    # time and bytes by format, each role as it was served (raw or recoded)
    fmt: dict[str, dict[str, float]] = {}

    def add(name: str, calls: float, nbytes: int) -> None:
        d = fmt.setdefault(name, {"calls": 0.0, "gb": 0.0, "ms": 0.0})
        d["calls"] += calls / steps
        d["gb"] += calls * nbytes / steps / GB
        d["ms"] += calls * ms(nbytes, name, bw, sockets) / steps

    for x in experts:
        l = layers.get(x.il)
        if l is None or x.calls == 0:
            continue
        gk, dk = KIND[l.gu_kind], KIND[l.dn_kind]
        add(l.gu_type, x.calls - x.rc_gu_calls, l.gu_raw)
        if x.rc_gu_calls:
            add(gk, x.rc_gu_calls, l.gu_rc)
        add(l.dn_type, x.calls - x.rc_dn_calls, l.dn_raw)
        if x.rc_dn_calls:
            add(dk, x.rc_dn_calls, l.dn_rc)
    lane_ms = sum(d["ms"] for d in fmt.values())
    out["lane_ms_per_step"] = lane_ms
    out["formats"] = {k: dict(v, share=v["ms"] / lane_ms if lane_ms else 0.0)
                      for k, v in sorted(fmt.items(), key=lambda kv: -kv[1]["ms"])}

    # heat: how few experts carry the lane's calls
    hot = sorted((x for x in experts if x.calls), key=lambda x: -x.calls)
    total = sum(x.calls for x in hot)
    cover = {}
    for q in (0.5, 0.8, 0.95):
        acc = 0
        for i, x in enumerate(hot, 1):
            acc += x.calls
            if acc >= q * total:
                cover[f"{int(q * 100)}%"] = i
                break
    out["heat"] = {"experts_called": len(hot), "calls_per_step": total / steps, "experts_to_cover_calls": cover}

    # recode value: ms a step saved per GB of RAM, for each role not yet recoded (candidates) and each recoded (held)
    cand, held = [], []
    for x in experts:
        l = layers.get(x.il)
        if l is None:
            continue
        for role, kind, raw, rc, has, rc_calls, typ in (
                ("gu", l.gu_kind, l.gu_raw, l.gu_rc, x.rc_gu, x.rc_gu_calls, l.gu_type),
                ("dn", l.dn_kind, l.dn_raw, l.dn_rc, x.rc_dn, x.rc_dn_calls, l.dn_type)):
            if not kind or not rc:
                continue
            save_call = ms(raw, typ, bw, sockets) - ms(rc, KIND[kind], bw, sockets)
            if has:
                v = rc_calls / steps * save_call
                held.append({"il": x.il, "e": x.e, "role": role, "kind": KIND[kind], "gb": rc / GB,
                             "ms_per_step": v, "ms_per_gb": v / (rc / GB)})
            elif x.calls:
                v = x.calls / steps * save_call
                cand.append({"il": x.il, "e": x.e, "role": role, "from": typ, "kind": KIND[kind], "gb": rc / GB,
                             "ms_per_step": v, "ms_per_gb": v / (rc / GB)})
    losing = [c for c in cand if c["ms_per_step"] <= 0.0]   # (with these GB/s the recode is no faster)
    cand = sorted((c for c in cand if c["ms_per_step"] > 0.0), key=lambda c: -c["ms_per_gb"])
    held.sort(key=lambda c: c["ms_per_gb"])
    curve, gb, saved, i = [], 0.0, 0.0, 0
    for b in budgets:
        while i < len(cand) and gb + cand[i]["gb"] <= b:
            gb += cand[i]["gb"]
            saved += cand[i]["ms_per_step"]
            i += 1
        curve.append({"budget_gb": b, "used_gb": gb, "roles": i, "ms_per_step_saved": saved})
    out["recode_more"] = {"curve": curve, "top": cand[:20], "roles_that_would_not_pay": len(losing)}
    held_gb = sum(h["gb"] for h in held)
    out["recode_held"] = {"roles": len(held), "gb": held_gb,
                          "ms_per_step_saved": sum(h["ms_per_step"] for h in held),
                          "unused_gb": sum(h["gb"] for h in held if h["ms_per_step"] == 0.0),
                          "losing_gb": sum(h["gb"] for h in held if h["ms_per_step"] < 0.0),
                          "worst": held[:20]}

    # cold RAM copies: what placement could give back for recodes (an expert's raw bytes, both roles)
    cold = [x for x in experts if x.in_ram and x.calls <= 0.001 * steps]
    cold_gb = sum((layers[x.il].gu_raw + layers[x.il].dn_raw) / GB for x in cold if x.il in layers)
    out["cold_ram_copies"] = {"experts": len(cold), "gb": cold_gb, "threshold_calls_per_step": 0.001}
    return out


def report(r: dict) -> str:
    s = [f"lane census: {r['steps']} decode steps (the busiest layer's lane calls), {r['sockets']} sockets",
         f"modelled lane time: {r['lane_ms_per_step']:.2f} ms a step (bytes / GB/s; compare the anatomy line)", "",
         "by format (as served)      calls/step   GB/step   ms/step   share"]
    for k, v in r["formats"].items():
        s.append(f"  {k:<24} {v['calls']:10.1f} {v['gb']:9.3f} {v['ms']:9.2f} {v['share'] * 100:6.1f} %")
    h = r["heat"]
    s += ["", f"heat: {h['experts_called']} experts called, {h['calls_per_step']:.1f} expert calls a step; "
          + ", ".join(f"{k} of calls in the hottest {v}" for k, v in h["experts_to_cover_calls"].items())]
    s += ["", "recoding more (best ms a step per GB first):"]
    for c in r["recode_more"]["curve"]:
        s.append(f"  budget {c['budget_gb']:5.2f} GB: {c['roles']:5d} roles, {c['used_gb']:5.2f} GB, "
                 f"saves {c['ms_per_step_saved']:.2f} ms a step")
    if r["recode_more"]["roles_that_would_not_pay"]:
        s.append(f"  ({r['recode_more']['roles_that_would_not_pay']} called roles would not get faster recoded "
                 f"at these GB/s)")
    for c in r["recode_more"]["top"][:10]:
        s.append(f"    L{c['il']:<3} e{c['e']:<4} {c['role']} {c['from']}->{c['kind']:<6} {c['gb'] * 1024:6.1f} MB "
                 f"saves {c['ms_per_step']:.3f} ms/step, {c['ms_per_gb']:.2f} ms/step/GB")
    hd = r["recode_held"]
    s += ["", f"recode cache now: {hd['roles']} roles, {hd['gb']:.2f} GB, saves {hd['ms_per_step_saved']:.2f} ms a "
          f"step; {hd['unused_gb']:.2f} GB never served a call, {hd['losing_gb']:.2f} GB slower than the raw rows"]
    for c in hd["worst"][:5]:
        s.append(f"    least worth it: L{c['il']} e{c['e']} {c['role']} {c['kind']} {c['ms_per_gb']:.3f} ms/step/GB")
    cr = r["cold_ram_copies"]
    s += ["", f"cold RAM copies (<= {cr['threshold_calls_per_step']} calls a step): {cr['experts']} experts, "
          f"{cr['gb']:.2f} GB (what placement could trade for recodes)"]
    return "\n".join(s)


PROFILE_HEAD = "# ds4 lane profile v1"


def two_point(mean: float, cap: int) -> list[int]:
    """weights over the 17 buckets (1..16, 17plus) on floor / ceil(mean), their mean the given one (the v1 census's
    totals only)"""
    mean = max(1.0, min(float(cap), mean))
    lo = int(mean)
    w = [0.0] * 17
    hi_w = mean - lo
    w[min(lo, 17) - 1] += 1.0 - hi_w
    if hi_w > 0:
        w[min(lo + 1, 17) - 1] += hi_w
    return w


def apportion(weights: list[float], total: int) -> list[int]:
    """integers summing to total, in proportion to weights (largest remainder; ties to the lower index)"""
    s = sum(weights)
    if total <= 0 or s <= 0:
        return [0] * len(weights)
    q = [w / s * total for w in weights]
    out = [int(x) for x in q]
    order = sorted(range(len(q)), key=lambda i: (-(q[i] - out[i]), i))
    for i in order[: total - sum(out)]:
        out[i] += 1
    return out


def reuse_estimate(heat: list[int], calls: int, entries: int) -> list[float]:
    """d1, d2_4, d5_16, d17plus, first from the experts' call counts alone: expert x called with probability p = c / calls
    a lane call, its distances geometric (the first entry of each expert is 'first')"""
    w = [0.0] * 5
    for c in heat:
        p = min(1.0, c / max(1, calls))
        w[4] += 1.0
        rest = max(0.0, c - 1.0)
        cdf = lambda x: 1.0 - (1.0 - p) ** x   # noqa: E731  (P(distance <= x))
        w[0] += rest * cdf(1)
        w[1] += rest * (cdf(4) - cdf(1))
        w[2] += rest * (cdf(16) - cdf(4))
        w[3] += rest * (1.0 - cdf(16))
    return w


def census_profile(layers: dict[int, Layer], experts: list[Expert], groups: dict, version: int) -> dict:
    steps = max((l.lane_calls for l in layers.values()), default=0)
    n_exp = max((x.e for x in experts), default=-1) + 1
    out = {"source": f"census_v{version}", "steps": steps, "experts": n_exp, "layers": []}
    for il in sorted(layers):
        l = layers[il]
        heat = sorted((x.calls for x in experts if x.il == il and x.calls > 0), reverse=True)
        entries, rows = sum(heat), sum(x.rows for x in experts if x.il == il)
        if l.lane_calls <= 0 or entries <= 0:
            continue
        est = int("G" not in groups or il not in groups.get("G", {}))
        if est:
            k = apportion(two_point(entries / l.lane_calls, 17), l.lane_calls)
            g = apportion(two_point(rows / entries, 17), entries)
            r = apportion(reuse_estimate(heat, l.lane_calls, entries), entries)
        else:
            k, g, r = groups["C"][il], groups["G"][il], groups["R"][il]
        out["layers"].append({"il": il, "gu": l.gu_type, "dn": l.dn_type, "calls": l.lane_calls, "est": est,
                              "gu_kind": l.gu_kind, "dn_kind": l.dn_kind, "gu_raw": l.gu_raw, "dn_raw": l.dn_raw,
                              "gu_rc": l.gu_rc, "dn_rc": l.dn_rc, "K": k, "G": g, "R": r, "H": heat})
    return out


class Rng:
    """xorshift64* with a fixed seed expansion (splitmix64): the same numbers on every Python"""
    M = (1 << 64) - 1

    def __init__(self, seed: int):
        z = (seed * 0x9E3779B97F4A7C15 + 0x1234567) & self.M
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.M
        self.s = (z ^ (z >> 31)) or 1

    def u(self) -> float:
        s = self.s
        s ^= s >> 12
        s ^= (s << 25) & self.M
        s ^= s >> 27
        self.s = s
        return (((s * 0x2545F4914F6CDD1D) & self.M) >> 11) / float(1 << 53)


# bytes of an expert's two gate / up matrices and its down matrix (5120 x 2304, as DeepSeek-V4.1-Flash), per type
_TYPE_BLOCK = {"iq1_s": 50, "iq2_xxs": 66, "iq2_xs": 74, "iq2_s": 82}
_DN_KIND = {"iq2_xxs": 1, "iq2_xs": 3, "iq2_s": 4}   # (Q4xLayer's: q4x, q4x16 from IQ2_XS, q4x16 from IQ2_S)


def synthetic_profile(seed: int, n_layers: int, n_exp: int = 256) -> dict:
    """A plausible profile: gate / up IQ1_S, down IQ2_XXS / IQ2_XS / IQ2_S mixed over the layers, mostly 1-4 tokens an
    expert with a tail to 16 (odd sizes too), 2-4 experts a call, Zipf-like heat"""
    rng = Rng(seed)
    E, FF, steps = 5120, 2304, 1000
    out = {"source": "synthetic", "steps": steps, "experts": n_exp, "layers": []}
    for il in range(n_layers):
        dn = ("iq2_xxs", "iq2_xs", "iq2_s")[(il + int(rng.u() * 3)) % 3] if il else "iq2_xxs"
        jit = lambda: 0.75 + 0.5 * rng.u()   # noqa: E731
        kw = [w * jit() for w in (0.05, 0.30, 0.34, 0.20, 0.08, 0.03)] + [0.0] * 11
        k = apportion(kw, steps)
        entries = sum((i + 1) * c for i, c in enumerate(k))
        gw = [0.40 * jit(), 0.26 * jit(), 0.14 * jit(), 0.09 * jit()] + [0.05 * 0.6 ** i * jit() for i in range(12)]
        gw += [0.003 * jit()]   # 17plus
        gw[7] *= 1.6   # (a bump at 8: the 8-token verify entries) and odd sizes
        g = apportion(gw, entries)
        r = apportion([0.05 * jit(), 0.20 * jit(), 0.30 * jit(), 0.35 * jit(), 0.0], entries)
        zs = 0.9 + 0.2 * rng.u()
        hw = [1.0 / (i + 1) ** zs for i in range(n_exp)]
        heat = [c for c in apportion(hw, entries) if c > 0]
        r[4] = len(heat)   # (first: one a called expert, out of the entries)
        r[3] = max(0, r[3] - len(heat))
        blk = lambda t: _TYPE_BLOCK[t]   # noqa: E731
        gu_raw = 2 * FF * (E // 256) * blk("iq1_s")
        dn_raw = E * (FF // 256) * blk(dn)
        out["layers"].append({"il": il, "gu": "iq1_s", "dn": dn, "calls": steps, "est": 0, "gu_kind": 2,
                              "dn_kind": _DN_KIND[dn], "gu_raw": gu_raw, "dn_raw": dn_raw,
                              "gu_rc": 2 * FF * (E // 256) * 80, "dn_rc": 2 * dn_raw, "K": k, "G": g, "R": r,
                              "H": heat})
    return out


def write_profile(path: str, prof: dict) -> None:
    lines = [PROFILE_HEAD, "# anonymised: counts only (no expert ids, tokens or prompts); see tools/ds4_lane_census.py",
             f"S {prof['source']} {prof['steps']} {prof['experts']}"]
    for l in prof["layers"]:
        lines.append(f"L {l['il']} {l['gu']} {l['dn']} {l['calls']} {l['est']} {l['gu_kind']} {l['dn_kind']} "
                     f"{l['gu_raw']} {l['dn_raw']} {l['gu_rc']} {l['dn_rc']}")
        for key in ("K", "G", "R", "H"):
            lines.append(key + " " + " ".join(map(str, l[key])))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def read_profile(path: str) -> dict:
    """(the tests': what C++ reads) the profile back as write_profile's dict"""
    prof: dict = {"layers": []}
    with open(path) as f:
        if f.readline().strip() != PROFILE_HEAD:
            raise SystemExit(f"{path}: not a ds4 lane profile v1 file")
        for line in f:
            p = line.split()
            if not p or p[0] == "#":
                continue
            if p[0] == "S":
                prof.update(source=p[1], steps=int(p[2]), experts=int(p[3]))
            elif p[0] == "L":
                prof["layers"].append({"il": int(p[1]), "gu": p[2], "dn": p[3], "calls": int(p[4]), "est": int(p[5]),
                                       "gu_kind": int(p[6]), "dn_kind": int(p[7]), "gu_raw": int(p[8]),
                                       "dn_raw": int(p[9]), "gu_rc": int(p[10]), "dn_rc": int(p[11])})
            elif p[0] in ("K", "G", "R", "H"):
                prof["layers"][-1][p[0]] = list(map(int, p[1:]))
            else:
                raise SystemExit(f"{path}: unexpected line: {line.strip()}")
    return prof


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("census", nargs="?")
    ap.add_argument("--bw", default="", help="fmt=GB/s a socket, comma separated (overrides the defaults)")
    ap.add_argument("--sockets", type=int, default=2)
    ap.add_argument("--budgets", default="0.5,1,2,3,5", help="extra recode GB to price")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--export-profile", metavar="OUT", help="also write the anonymised lane profile (ds4_lane_bench --replay)")
    ap.add_argument("--synthetic", action="store_true", help="write a deterministic synthetic profile to OUT (no census)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--experts", type=int, default=256, help="(--synthetic) routed experts a layer")
    a = ap.parse_args(argv)
    if a.synthetic:
        if not a.export_profile:
            ap.error("--synthetic needs --export-profile OUT")
        write_profile(a.export_profile, synthetic_profile(a.seed, max(1, a.layers), max(2, a.experts)))
        return 0
    if not a.census:
        ap.error("a census file (or --synthetic)")
    bw = dict(DEFAULT_BW)
    for kv in filter(None, a.bw.split(",")):
        k, v = kv.split("=")
        bw[k.strip().lower()] = float(v)
    groups: dict = {}
    layers, experts = parse(a.census, groups)
    if a.export_profile:
        with open(a.census) as f:
            ver = int(f.readline().strip()[-1])
        write_profile(a.export_profile, census_profile(layers, experts, groups, ver))
    r = analyse(layers, experts, bw, max(1, a.sockets), [float(b) for b in a.budgets.split(",")])
    print(json.dumps(r, indent=1) if a.json else report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
