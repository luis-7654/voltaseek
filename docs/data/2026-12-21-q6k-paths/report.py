"""Reproduce the isolated V100 Q6_K_R timings. Run with Python 3."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PROJECTIONS = ("qa_kv", "qb", "oa", "ob")
ROWS = dict(qa_kv=1280, qb=16384, oa=1024, ob=5120, engram=4096)
SPLITS = {"solo": (3, 3), "pair": (6, 6), "triple 6+10": (6, 10),
          "triple 5+11": (5, 11), "expand": (0,)}


def read(path):
    samples = defaultdict(list)
    with path.open(newline="") as file:
        reader = csv.reader(file)
        if next(reader, []) != "shape,rows0,B,launch,round,position,candidate,us".split(","):
            raise ValueError(f"{path}: unexpected header")
        for shape, rows in ROWS.items():
            for width in range(17):
                launch = "graph" if width == 3 else "stream"
                for rep in range(4):
                    for pos, arm in enumerate((0, 1, 1, 0)):
                        row = next(reader, [])
                        expected = [shape, str(rows), str(width), launch, str(rep), str(pos), str(arm)]
                        if row[:-1] != expected:
                            raise ValueError(f"{path}:{reader.line_num}: expected {expected}")
                        us = float(row[-1])
                        if not math.isfinite(us) or us <= 0:
                            raise ValueError(f"{path}:{reader.line_num}: invalid time")
                        samples[shape, width, arm].append(us)
        if next(reader, None) is not None:
            raise ValueError(f"{path}: unexpected extra data")
    return samples


def times(runs, widths, shapes):
    return [sum(median(t for run in runs for t in run[shape, width, arm])
                for width in widths for shape in shapes) for arm in (0, 1)]


def saving(a, b):
    return 100 * (1 - b / a)


def show(label, runs, widths, shapes=PROJECTIONS):
    a, b = times(runs, widths, shapes)
    per_run = [saving(*times([run], widths, shapes)) for run in runs]
    print(f"{label:16} {a:8.2f} {b:8.2f} {saving(a, b):7.2f}%  "
          f"{min(per_run):6.2f}% to {max(per_run):6.2f}%")


if __name__ == "__main__":
    runs = [read(ROOT / f"ci{i:02}.csv") for i in range(1, 4)]
    print("case              old(us)  new(us)   saved    per-run range")
    for case, widths in SPLITS.items():
        show(case, runs, widths)
    for width in range(17):
        print()
        for shape in ROWS:
            show(f"{shape} B={width}", runs, [width], [shape])
