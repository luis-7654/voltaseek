"""Recompute the short V100 screen from the synthetic counters alone."""
import argparse
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    runs = {}
    for r in map(json.loads, path.read_text().splitlines()):
        assert r["label"] not in runs
        runs[r["label"]] = r
    return runs


def triple(run):
    # The same wall time occurs once per slot, and includes every shared stall.
    s = sorted((x for x in run["steps"] if x["users"] == 3), key=lambda x: x["slot"])
    if not s:
        return None
    assert [x["slot"] for x in s] == [0, 1, 2]
    assert len({(x["rounds"], x["total_ms"]) for x in s}) == 1
    rounds, ms = int(s[0]["rounds"]), s[0]["total_ms"]
    assert rounds > 0 and ms > 0
    rates = [x["committed"] * 1000 / ms for x in s]
    # The slot monitor emits token counts per complete five-second window.
    # A missing window is different from one where an active slot made no progress.
    windows = [w for w in run["windows"] if set(w) == {"s0", "s1", "s2"}]
    floors = [min(w.values()) / 5 for w in windows]
    return dict(rounds=rounds, ms=ms / rounds, tps=rates, floor=min(rates),
                output=mean(x["committed"] for x in s) / rounds,
                accepted=mean(x["accepted"] for x in s) / rounds,
                verified=mean(x["verify_rows"] for x in s) / rounds,
                predicted=int(sum(x["predicted"] for x in s)),
                offered=int(sum(x["offered"] for x in s)),
                windows=len(floors), ge40=sum(f >= 40 for f in floors),
                ge50=sum(f >= 50 for f in floors), window_floors=floors)


def signature(r):
    clients = sorted(r["clients"], key=lambda c: c["client"])
    return [(c["client"], c["output"], c.get("lp"), c.get("count")) for c in clients]


def solo_rate(run):
    request, = run["requests"]
    return 1000 * request["gen"] / request["ms"]


def charts(records):
    def write(name, title, subtitle, before, after, rows):
        data = dict(title=title, kind="2 × V100", subtitle=subtitle, before=before, after=after,
                    unit=" tok/s", decimals=2, lower_is_better=False, rows=rows)
        (HERE / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    cases = [("Triple head", "head"), ("NUMA HQ", "numa"), ("Q6_K triplet", "q6"),
             ("IQ1x direct", "iq-direct"), ("IQ1x pair", "iq-pair"), ("Control again", "after")]
    first = triple(records["run-before"])["floor"]
    write("triple", "Slowest of three active slots",
          "Shared reasoning rounds only · one run per row · final control reused prompts",
          "first control", "indicated run",
          [[name, first, triple(records["run-" + key])["floor"]] for name, key in cases])
    cases = [("Edit · branch", "edit", "branch"), ("Edit · copy", "edit", "copy"),
             ("Code · graph", "solo", "graph"), ("Code · width", "solo", "width"),
             ("Reasoning · QCAL", "think", "qcal")]
    write("solo", "Single request decode",
          "One short run per case · partial edit · branch and QCAL effects unconfirmed",
          "workload control", "one switch on",
          [[name, solo_rate(records["off-" + ref]), solo_rate(records["check-" + key])]
           for name, ref, key in cases])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charts", action="store_true", help="regenerate both chart inputs")
    args = parser.parse_args()
    records = read(HERE / "runs.jsonl")
    if args.charts:
        charts(records)
    print("Shared rounds only. Order of rates is slot 0, 1, 2.")
    for name, run in records.items():
        if not name.startswith("run-"):
            continue
        row = triple(run)
        row.update(max_ttft_ms=max(c["ttft_ms"] for c in run["clients"]),
                   max_gap_ms=max(c["gap_max_ms"] for c in run["clients"]),
                   request_tps=sorted(1000 * r["gen"] / r["ms"] for r in run["requests"]),
                   same_text=signature(run) == signature(records["run-before"]))
        print(name, json.dumps(row))
    controls = {"off-code": "old-code", "check-branch": "off-edit", "check-copy": "off-edit",
                "check-graph": "off-solo", "check-width": "off-solo"}
    for name, run in records.items():
        if not any("lp" in c for c in run["clients"]) or name in ("old-code", "off-edit", "off-solo"):
            continue
        ref = controls.get(name, "off-code")
        print(name, "output and top five match", ref, signature(run) == signature(records[ref]))
    print("Solo. Request rate uses generated tokens and decode duration.")
    for name, run in records.items():
        if len(run["requests"]) != 1:
            continue
        request, = run["requests"]
        rounds = request["anatomy"]["rounds"]
        if not rounds or not request["ms"]:
            print(name, "missing elapsed time or rounds")
            continue
        print(name, dict(ms=request["ms"] / rounds, accepted=request["kept"] / rounds,
                         output=request["gen"] / rounds, tps=solo_rate(run), reused=request["reused"],
                         plans=run["plans"], branches=run["branches"], qcal=run["qcal"]))


if __name__ == "__main__":
    main()
