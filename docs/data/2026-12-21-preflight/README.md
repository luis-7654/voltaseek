# CPU preparation of DeepSeek tool turns, 21 December 2026

[First run](run1.csv) · [Second run](run2.csv) · [Generator](../../../engine/tools/ds4/bench_preflight.py) · [Report](report.py)

The bridge counts a request before admission and prepares it again at generation.
We timed both calls in an isolated CPU container with the 1214 tokenizer, a mock
engine, a one-CPU quota and no network or GPU. Both arms use the usual prompt
memo. The candidate enables `MAYA_DS4_PREFLIGHT_REUSE=1`. Each phase includes
JSON parsing, Anthropic conversion, loop guards and `Service.prepare`.
These times exclude HTTP, admission, model prefill and generation.

Each process warmed both arms for each history length, then ran six blocks
alternating ABBA and BAAB. A is the control. Every block has a new synthetic
tool result suffix and 24 tool schemas. The benchmark compares IDs, limits,
thinking and request options across both phases and both arms. It also checks
that a snapshot was published and consumed on the candidate. Both runs passed.

| Input tokens | Count + start off | Count + start on | Time saved | Start alone off → on |
|---:|---:|---:|---:|---:|
| 24,407 | 48.5 ms | 40.3 ms | 17.0% | 24.1 → 14.5 ms |
| 61,767 | 90.8 ms | 62.2 ms | 31.5% | 45.7 → 20.5 ms |
| 99,127 | 156.5 ms | 98.2 ms | 37.3% | 75.7 → 33.0 ms |

Pooled medians of 24 pairs per arm and length. Combined time is the median
of each pair's sum. The host was shared and the first run overlapped a CPU
build. Absolute latency varied considerably. The 99,127-token savings were
107.4 ms in run 1 and 52.3 ms in run 2. Percentages use unrounded times.
No production latency or tokens-per-second improvement has been measured here.

From the repository root, using the server's Python environment for the generator:

```sh
python3 engine/tools/ds4/bench_preflight.py /path/to/1214/tokenizer > /tmp/preflight.csv
python3 -B docs/data/2026-12-21-preflight/report.py
```
