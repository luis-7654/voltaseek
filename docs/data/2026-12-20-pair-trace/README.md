# GPU time of a step with two conversations, production box, Dec 20, 2026

Production process (`main-9442c12`, `TLLX_LIVE_multi_graphs=0`, tail split on), real traffic from two concurrent agent
users, `TLLX_LIVE_gpu_trace=16` and `TLLX_LIVE_host_timing=50` active 13:57–14:17 UTC, then set back to 0.

- `gpu_trace_lines.txt`: every `ds4: gpu_trace` and `ds4: host_timing` line of the window (105 `mode=pair-eager`
  samples, ~770 solo samples in `capture` / `pipefill`).
- `summary.txt`: output of [`eval_pair_trace.py`](eval_pair_trace.py): mean full stream time per section, by mode and
  rows (10 = 10 or more), rank 0 and rank 1. The full stream time (third and fourth number of a field) includes launch
  gaps; the first number covers only the host sync and is small for eager pairs, whose host posts most of the step.

## Rank 0 (the lane member, critical path), ms a step

| Rows | Pair eager | Solo pipefill | attn | experts | route | combine | tp | wait |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 71.6 | 81.7 | 34.9 | 14.1 | 8.1 | 6.2 | 4.5 | 1.5 |
| 6 | 79.8 | 83.3 | 37.4 | 16.8 | 8.6 | 6.4 | 5.2 | 2.6 |
| 8 | 90.2 | 91.0 | 40.0 | 19.5 | 9.3 | 7.0 | 5.9 | 5.4 |
| 10+ | 108.0 | 129.5 | 44.8 | 26.0 | 10.0 | 8.3 | 7.9 | 7.0 |

(Solo at 4 rows includes Engram stalls of up to 13 ms.)

## Reading

- A paired step costs what a solo step of the same width costs; a pair simply carries both conversations' rows
  (6–8 rows instead of 3–4). Draft yield per conversation is the same as solo (2.71 against 2.77 tokens a step,
  engine log).
- The GPUs set the step: the host posts an eager paired step in ~47 ms (`host_timing` post) against 80–108 ms of GPU
  stream time, so graphs for pairs or host-thread placement have little to gain.
- Attention is ~45 % of rank 0: Q6_K input projections ~10 ms and output projections ~9–10 ms, sparse ~5–6, Engram ~4.
- Rank 1 waits 22–33 ms a step in the all-reduce for rank 0, which carries the CPU-lane combine (6.4 against 1.1 ms),
  the lane wait and longer route/attention. PRs #53 (`TLLX_LIVE_lane_combine_side`) and #54 (`TLLX_LIVE_tp_balance`)
  target that part bit-identically; moving the lane sum itself to rank 1 would change the FP32 order.
- `live_tune.env` is re-read only when a request starts with no other request running: with two busy users the trace
  lines took effect 43 minutes after they were written.
