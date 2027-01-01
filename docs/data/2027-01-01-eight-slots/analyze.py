"""Summarize paired synthetic bridge counters. No prompt or response text."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys


def summarize(row):
    requests = row["requests"]
    n = len(requests)
    assert n == len(row["ids"]) == len(row["clients"])
    rates = [1000 * r["gen"] / r["ms"] for r in requests]
    steps = [s for s in row["steps"] if s["users"] == n]
    slots = {s["slot"] for s in steps}
    result = dict(arm=row["label"], case=row["ids"][0], users=n,
                  prompt=sum(r["prompt"] for r in requests),
                  reused=sum(r["reused"] for r in requests),
                  output=sum(r["gen"] for r in requests),
                  median_ttft_ms=median(c["ttft_ms"] for c in row["clients"]),
                  gap_max_ms=max(c["gap_max"] for c in row["clients"]),
                  request_mean_tps=mean(rates), request_min_tps=min(rates),
                  full_slots=len(slots))
    rounds = sum(r["rounds"] for r in requests)
    for k in ("wall_ms", "cpu_lane_ms", "draft_ms"):
        result["request_" + k] = sum(r["rounds"] * r[k] for r in requests) / rounds
    if n > 1 and len(slots) == n:
        per_slot = []
        for slot in slots:
            group = [s for s in steps if s["slot"] == slot]
            def total(key):
                return sum(s[key] for s in group)
            count = total("rounds")
            per_slot.append([1000 * total("committed") / total("total_ms"), count,
                             total("total_ms") / count, total("committed") / count,
                             total("accepted") / count, total("verify_rows") / count])
        result["full_min_tps"] = min(x[0] for x in per_slot)
        for k, values in zip(("full_tps", "full_rounds", "ms_per_round",
                              "output_per_round", "accepted_per_round", "rows_per_round"),
                             zip(*per_slot)):
            result[k] = mean(values)
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in result.items()}


def report(folder):
    data = [json.loads(line) for line in (folder / "counters.jsonl").read_text().splitlines()]
    stats = [summarize(r) for r in data if r["label"].endswith("-load")]
    with (folder / "groups.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for s in stats for k in s)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    confirmation = [summarize(r) for r in data if r["label"] == "B-live"]
    with (folder / "confirmation.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for s in confirmation for k in s)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(confirmation)
    rows = []
    for case in ("code0", "think0"):
        by_arm = []
        for arm in ("A-load", "B-load"):
            groups = [s for s in stats if s["users"] == 8 and s["case"] == case and s["arm"] == arm]
            assert len(groups) == 2 and all(r["full_slots"] == 8 for r in groups)
            by_arm.append(mean(r["full_tps"] for r in groups))
        rows.append(["Code" if case == "code0" else "Reasoning", *by_arm])
    spec = dict(title="Eight simultaneous users", kind="Bridge test",
                subtitle="2 × V100 at 150 W · output tokens/s per user during full overlap",
                before="Wave 20", after="Wave 21", unit="", decimals=1,
                lower_is_better=False, rows=rows)
    (folder / "comparison.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False)+"\n")
    print(rows)


if __name__ == "__main__":
    report(Path(__file__).parent)
