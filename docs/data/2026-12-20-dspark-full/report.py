"""Recompute the aggregate table from sanitized full-block bridge probes."""
import json
from pathlib import Path
from statistics import median

def summary(items):
    requests = [r for d in items for r in d["requests"]]
    n = len(items[0]["clients"])
    assert all(len(d["requests"]) == n == len(d["clients"]) for d in items)
    steps = [s for d in items for s in d["steps"] if s["users"] == n]
    # The parallel timer covers one shared round. Keep per-slot durations
    # in the denominator of per-slot throughput, never sum the slot means.
    if n > 1:
        assert len(steps) == n * len(items)
        units = [(s["rounds"], s["total_ms"], s["committed"], s["accepted"], s["offered"]) for s in steps]
    else:
        # First token is chosen at the end of prefill. EOS and length
        # truncation make the reconstruction approximate.
        units = [(r["gen"] - r["kept"], r["ms"], r["gen"], r["kept"], r["offered"]) for r in requests]
    rounds, ms, tokens, accepted, offered = map(sum, zip(*units))
    windows = [[x / 5 for x in w.values()] for d in items for w in d["windows"] if len(w) == n]
    if n > 1:
        assert all(len(w) == n for w in windows)
    vals = [x for w in windows for x in w]
    stats = dict(users=n, runs=len(items), round_ms=ms / rounds, yield_per_slot=tokens / rounds,
                 acceptance=accepted / offered if offered else 0, step_tps=tokens * 1000 / ms,
                 ttft_ms=median(x["ttft_ms"] for d in items for x in d["clients"]),
                 windows=len(windows), goal=sum(min(w) >= 40 for w in windows))
    if vals:
        stats.update(simultaneous=sum(vals) / len(windows), slot_mean=sum(vals) / len(vals),
                     slot_min=min(vals), slot_max=max(vals))
    return {k:round(v, 4) for k,v in stats.items()}

def main():
    data = [json.loads(s) for s in Path(__file__).with_name("runs.jsonl").read_text().splitlines()]
    runs = {d["label"]: d for d in data}
    assert len(runs) == len(data)
    for task in ("solo", "pair", "triple"):
        for arm in ("a", "b"):
            selected = [runs[f"{arm}{rep}-{task}"] for rep in (1, 2)]
            for d in selected:
                print(d["label"], json.dumps(summary([d])))
            print(arm, task, json.dumps(summary(selected)))
    for label in ("adopted-code", "adopted-think"):
        if label in runs:
            print(label, json.dumps(summary([runs[label]])))
    for a, b in (("old", "off"), ("off", "full")):
        for task in ("solo", "pair", "triple"):
            if f"{a}-{task}" not in runs:
                continue
            def values(name, key):
                return [x[key] for x in runs[f"{name}-{task}"]["clients"]]
            print(task, a, b, {k:values(a, k) == values(b, k) for k in ("output", "lp", "count")})

if __name__ == "__main__":
    main()
