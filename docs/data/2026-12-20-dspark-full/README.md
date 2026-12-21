# Full DSpark blocks on two and three slots, 20 December 2026

[Sanitized runs](runs.jsonl) · [Probe](../../../engine/tools/window/probe_slots.py) · [Recompute](report.py)

## Setup

Production build `660e176` (PR #61), three 262144-token slots, drained window 21:38-21:48 UTC.
The bridge streamed synthetic requests on loopback. Code arms use temperature 0 and seed 4242,
thinking arms temperature 1.0, seeds 4242+i and `reasoning_effort=high`. Arms: `a` = `MAYA_DS4_DSPARK_FULL=0`
(adaptive scheduler), `b` = `=1` (full block for every request), ABAB in one process, FLy window on.
Records hold counts and fingerprints only, no prompts, completions or credentials.
Run `python3 -B docs/data/2026-12-20-dspark-full/report.py` from the repository root.

## Result

With the switch off, the new build reproduces the previous build (`93cb04c`): identical text and top-five
logprob fingerprints for solo and pair, and identical output between switch off and on at temperature 0 for
one, two and three requests (96 tokens each).

Round-weighted, two repeats per arm:

| Case | Arm | ms/round | tokens/round | acceptance | tok/s per slot |
|---|---|---:|---:|---:|---:|
| Solo code, 224 tokens | a (off) | 68.4 | 3.64 | 80.5 % | 53.2 |
| Solo code | b (full) | 72.9 | 4.39 | 69.2 % | **60.2** |
| Two thinking, 256 tokens | a | 82.8 | 2.15 | 57.4 % | 26.0 |
| Two thinking | b | 119.1 | 2.87 | 39.1 % | 24.1 |
| Three thinking, 288 tokens | a | 98.3 | 1.96 | 61.8 % | 20.0 |
| Three thinking | b | 158.4 | 2.92 | 41.1 % | 18.4 |

Full blocks raise tokens per round by 33-49 %, but one shared round gets 44-61 % longer, so with two or three
thinking requests the rate per slot drops by 7-8 %. Solo code gains 13 %. Both repeats agree in direction.
No arm reached 40 tok/s for any slot in a complete five-second interval. Samples are short (at most 288
tokens per slot) and the engine's draft acceptance moves between repeats, so these are not production percentiles.
