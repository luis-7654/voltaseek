"""Reproduce the CPU preparation medians, retaining the two paired phases."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def load(path):
    with path.open(newline="") as src:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(src)]
    assert len(rows) == 72
    for turns in (20, 60, 100):
        subset = [r for r in rows if r["turns"] == turns]
        assert len({r["tokens"] for r in subset}) == 1
        for block in range(6):
            batch = [r for r in subset if r["block"] == block]
            assert [r["position"] for r in batch] == list(range(4))
            assert [r["reuse"] for r in batch] == ([1, 0, 0, 1] if block % 2 else [0, 1, 1, 0])
    return rows


def report(rows):
    for size in sorted({r["tokens"] for r in rows}):
        totals = []
        for reuse in (0, 1):
            sample = [r for r in rows if r["tokens"] == size and r["reuse"] == reuse]
            count = median(r["count_ns"] for r in sample) / 1e6
            start = median(r["run_ns"] for r in sample) / 1e6
            total = median(r["count_ns"] + r["run_ns"] for r in sample) / 1e6
            totals.append(total)
            print(f"{size:6d} reuse={reuse} n={len(sample)}  count {count:6.1f}  "
                  f"start {start:6.1f}  combined {total:6.1f} ms")
        print(f"  saved {totals[0] - totals[1]:.1f} ms ({100 * (1 - totals[1] / totals[0]):.1f}%)")


if __name__ == "__main__":
    combined = []
    for name in ("run1.csv", "run2.csv"):
        print(name)
        rows = load(HERE / name)
        report(rows)
        combined.extend(rows)
    print("Pooled")
    report(combined)
