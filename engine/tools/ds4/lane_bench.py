#!/usr/bin/env python3
"""Drive one --lane-bench process from a script or interactive stdin."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def emit(**event):
    print(json.dumps(event, separators=(",", ":")), flush=True)


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("benchmark engine exited before completing the command")
    return line.rstrip()


def drive(proc, prompts, commands):
    ready = receive(proc)
    if not ready.startswith("READY "):
        raise RuntimeError("missing READY from --lane-bench")
    emit(event="ready", **fields(ready))
    reference = {}
    failed = False
    for line in commands:
        line = line.strip()
        if line == "QUIT":
            break
        if not line or line.startswith("#"):
            continue
        try:
            verb, index, length, confidence, modes = line.split()
            index, length = int(index), int(length)
            modes = [int(x) for x in modes.split(",")]
            if verb not in ("SOLO", "PAIR") or not 1 <= index <= len(prompts):
                raise ValueError("invalid test or prompt")
        except ValueError as exc:
            emit(event="error", reason=str(exc))
            failed = True
            continue
        key = (verb, index, length)
        for mode in modes:
            proc.stdin.write(f"{verb} {mode} {length} {confidence} {prompts[index - 1]}\n")
            proc.stdin.flush()
            ids, details, metrics = [], [], {}
            while True:
                result = receive(proc)
                if result.startswith("ERROR "):
                    emit(event="error", reason=result)
                    failed = True
                    break
                if result.startswith("IDS "):
                    ids.append(result)
                elif result.startswith("SOLO "):
                    metrics = fields(result)
                elif result.startswith("DONE "):
                    if len(ids) != (2 if verb == "PAIR" else 1) or (verb == "SOLO" and not metrics):
                        raise RuntimeError("incomplete engine result")
                    same = reference.setdefault(key, ids) == ids
                    counters = fields(result)
                    if int(counters["min_rows"]) != mode:
                        raise RuntimeError("wrong planner mode")
                    splits = int(counters["solo_splits"]) + int(counters["pair_splits"])
                    failed |= not same or (mode == 0 and splits != 0)
                    emit(event=verb, prompt_id=index, limit=length, confidence=confidence,
                         same=same, details=details, **counters, **metrics)
                    break
                else:
                    details.append(result)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="one CSV of token IDs per line")
    parser.add_argument("engine", nargs=argparse.REMAINDER, help="engine invocation including --lane-bench")
    args = parser.parse_args()
    prompts = args.prompts.read_text().splitlines()
    if not args.engine or not prompts:
        parser.error("prompts and engine command required")
    with subprocess.Popen(args.engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            status = drive(proc, prompts, sys.stdin)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        finally:
            proc.stdin.close()
        return proc.wait() or status


if __name__ == "__main__":
    sys.exit(main())
