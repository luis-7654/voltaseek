"""Check ABBA or BAAB completeness and hash parity for a CSV or a new replay directory."""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def replays(folder):
    for path in sorted(folder.glob("*.jsonl")):
        if path.stem.endswith("-check"):
            continue
        events = [json.loads(line) for line in path.read_text().splitlines()]
        cfg, = [e for e in events if e["event"] == "config"]
        for e in events:
            if e["event"] == "segment":
                yield dict(run=path.stem, index=e["idx"], seed=cfg["seed"], steps=cfg["steps"],
                           sequence=cfg["seqhash"], total_ms=e["total_ms"], output=e["hash"])


def report(rows):
    runs = defaultdict(dict)
    hashes = defaultdict(set)
    for row in rows:
        group, index, arm = row["run"].rsplit("-", 2)
        seed, steps = int(row["seed"]), int(row["steps"])
        proc, seg = int(index), int(row["index"])
        if not (1 <= proc <= 4 and 0 <= seg <= 3 and arm in ("A", "B")):
            raise ValueError(f"Bad process or segment in {row}")
        if (proc, seg) in runs[group] or float(row["total_ms"]) <= 0 or steps <= 0:
            raise ValueError(f"Duplicate segment or invalid timing in {row}")
        runs[group][proc, seg] = (seed, steps, arm, float(row["total_ms"]) / steps)
        hashes[seed, steps].add((row["sequence"], row["output"]))
    if not runs or any(len(h) != 1 for h in hashes.values()):
        raise ValueError(f"Missing data or inconsistent input/output hashes {hashes}")
    for group, parts in sorted(runs.items()):
        if len(parts) != 16 or len({v[:2] for v in parts.values()}) != 1:
            raise ValueError(f"Incomplete or inconsistent comparison {group}")
        order = "".join(parts[i, 0][2] for i in range(1, 5))
        if order not in ("ABBA", "BAAB") or any(v[2] != order[i-1] for (i, _), v in parts.items()):
            raise ValueError(f"Inconsistent arm order in {group}")
        a, b = [statistics.median(v[3] for v in parts.values() if v[2] == arm) for arm in "AB"]
        print(f"{group:16s}  {a:7.2f}  {b:7.2f} ms/step  {100 * (b/a - 1):+6.2f}%")


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("segments.csv")
    if source.is_dir():
        report(replays(source))
    else:
        with source.open(newline="") as stream:
            report(csv.DictReader(stream))
