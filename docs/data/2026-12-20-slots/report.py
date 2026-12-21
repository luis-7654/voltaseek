"""Reproduce the slot comparisons from the sanitized bridge records."""
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "engine/tools/window"))
from roundstat import stats

GROUPS = {
    "py-standard": ["py-a1-0", "py-a1-1", "py-a2-0", "py-a2-1"],
    "py-overlap": ["py-b1-0", "py-b1-1", "py-b2-0", "py-b2-1"],
    "solo-A": ["solo-a1", "solo-a2"],
    "solo-B": ["solo-b1", "solo-b2"],
    "pair-A": ["pair-a1", "pair-a2"],
    "pair-B": ["pair-b1", "pair-b2"],
    "three-A": ["triple-a1", "triple-a2"],
    "three-B": ["triple-b1", "triple-b2"],
    "iq-on": ["iq-a1", "iq-a2"],
    "iq-off": ["iq-b1", "iq-b2"],
    "iq-code-on": ["iq-code-a1", "iq-code-a2"],
    "iq-code-off": ["iq-code-b1", "iq-code-b2"],
}


def summarize(cases):
    n = len(cases[0]["clients"])
    requests = [r for case in cases for r in case["requests"]]
    clients = [c for case in cases for c in case["clients"]]
    assert all(len(case["clients"]) == len(case["requests"]) == n for case in cases)
    # Estimate one base token per round. Engine anatomy uses shared counters.
    rows = [{"other": dict(rounds=r["gen"] - r["kept"], ms=r["ms"],
                           accepted=r["kept"], offered=r["offered"])} for r in requests]
    assert all(r["other"]["rounds"] > 0 for r in rows)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "engine.json"
        path.write_text(json.dumps(dict(requests=rows, aggregate={})))
        result = stats(str(path))["other"]
    result["ttft_median_ms"] = statistics.median(c["ttft_ms"] for c in clients)
    result["ttft_sum_ms"] = sum(c["ttft_ms"] for c in clients)
    result["request_tps"] = [[r["tps"] for r in case["requests"]] for case in cases]
    if all(r.get("anatomy") for r in requests):
        for key in ["cpu_lane_ms", "draft_ms"]:
            result["shared_" + key] = round(statistics.mean(r["anatomy"][key] for r in requests), 2)
    if all("split" in case for case in cases):
        result["split"] = {key: sum(case["split"][key] for case in cases)
                           for key in ("captures", "hits", "evictions", "fallbacks")}
    windows = [w for case in cases for w in case["windows"] if len(w) == n]
    if windows:
        result.update(windows=len(windows), all_ge_40=sum(min(w.values()) >= 200 for w in windows),
                      all_ge_50=sum(min(w.values()) >= 250 for w in windows),
                      total_tps=round(statistics.mean(sum(w.values()) / 5 for w in windows), 2))
        for key in sorted(windows[0]):
            values = sorted(w[key] / 5 for w in windows)
            result[key] = dict(min=values[0], p10=values[math.ceil(.1 * len(values)) - 1],
                               mean=round(statistics.mean(values), 2))
    return result


def main():
    records = [json.loads(line) for line in (HERE / "runs.jsonl").read_text().splitlines()]
    runs = {run["label"]: run for run in records}
    assert len(records) == len(runs)
    report = {}
    for key, run in runs.items():
        if "warm" in key or "check" in key or key == "solo-new":
            continue
        if "follow" in key or "pf" in key:
            r, = run["requests"]
            read = r["prompt"] - r["reused"]
            report[key] = dict(read=read, reused=r["reused"], tps=round(1000 * read / r["read_ms"], 2),
                               ttft_ms=run["clients"][0]["ttft_ms"])
        else:
            report[key] = summarize([run])
    for key, labels in GROUPS.items():
        if all(label in runs for label in labels):
            report[key] = summarize([runs[label] for label in labels])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
