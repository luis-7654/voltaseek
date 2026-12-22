#!/usr/bin/env python3
"""What verifying by confidence could bring for two and three users. A simulation, not a measurement.

Round time is base + row_ms * rows, as fitted on Dec 22 (two users 97 ms at 9.8 rows, three 126 ms at 13.8). A proposal
is accepted with its own chance: mostly near certain, sometimes a real toss-up, so that the mean matches the measured
tokens per round with FLy (0.765 for reasoning, 0.9 for code). The drafter's confidence is that chance with noise of
1.5 on the logit. Today's planner is taken as four proposals a user, close to the 3.6 to 4 it picked.
"""
import json
import math
import random
from pathlib import Path

HIGH, LOW = 0.96, 0.42


def chance(mean):
    sure = random.random() < (mean - LOW) / (HIGH - LOW)
    return min(0.995, max(0.03, random.gauss(HIGH if sure else LOW, 0.04 if sure else 0.16)))


def rate(users, base, row, need=None, fixed=4, noise=1.5, rounds=60000):
    tokens = ms = 0
    for _ in range(rounds):
        rows = 0
        for mean in users:
            a = [chance(mean) for _ in range(5)]
            k = fixed
            if need is not None:
                k, reach = 0, 1.0
                for x in a:
                    c = 1 / (1 + math.exp(-(math.log(x / (1 - x)) + random.gauss(0, noise))))
                    reach *= c
                    if reach < need:
                        break
                    k += 1
                k = max(1, k)
            rows += k + 1
            tokens += 1
            for x in a[:k]:
                if random.random() >= x:
                    break
                tokens += 1
        ms += base + row * min(16, rows)
    return 1000 * tokens / ms


random.seed(7)
out = []
for name, users, base, row in (("Three users, reasoning", [0.765] * 3, 36, 6.6), ("Three users, one writes code", [0.9, 0.765, 0.765], 36, 6.6),
                               ("Two users, reasoning", [0.765] * 2, 34, 6.4), ("Two users, code", [0.9] * 2, 34, 6.4)):
    before = rate(users, base, row)
    need = 0.4
    for _ in range(4):   # the threshold the engine settles at: tokens per ms times the ms of a row
        need = rate(users, base, row, need, rounds=15000) * row / 1000
    after = rate(users, base, row, need)
    out.append([name, round(before, 2), round(after, 2)])
    print(f"{name}: {before:.1f} -> {after:.1f} tokens/s ({100 * (after / before - 1):+.1f} %), threshold {need:.2f}")
(Path(__file__).parent / "sim.json").write_text(json.dumps({
    "title": "Verify by the drafter's confidence", "kind": "Simulation",
    "subtitle": "Tokens/s of all users together · model fitted on Dec 22 · not measured yet",
    "before": "today's planner", "after": "by confidence", "unit": "", "decimals": 1, "lower_is_better": False, "rows": out}, indent=1) + "\n")
