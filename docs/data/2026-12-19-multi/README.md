# Two conversations per step: graphs against eager · 19 Dec 2026

Production box, two concurrent agent-bench loops (`bench.sh sweep "2" --mode agentbench`, 12 turns each, ~2,650 new
prompt tokens and ≤ 1,500 output tokens a turn, temperature 0, seed 1234), live switches between blocks in one
process. [`eval.txt`](eval.txt) is the output of [`eval_multi.py`](eval_multi.py) over the engine-log cuts;
[`summaries.json`](summaries.json) holds the clients' summaries. The raw logs stay on the box
(`/root/claude24/bench/results/w11-…` and `w14-…`).

## Window 14 (23:24–23:37 UTC, image `main-91da5ec`, ABAB + D)

| Arm | Switch | Paired round, weighted | Rows | Decode over the run (clients) |
|---|---|---:|---:|---:|
| A1 | `TLLX_LIVE_multi_graphs=1` (as before) | 110.1 ms | 11.6 | 26.1 tok/s |
| B1 | `TLLX_LIVE_multi_graphs=0` | **89.3 ms** | 9.1 | **33.7** |
| B2 | `TLLX_LIVE_multi_graphs=0` | **94.3 ms** | 9.9 | **28.9** |
| A2 | `TLLX_LIVE_multi_graphs=1` | 108.1 ms | 11.7 | 27.6 |
| D | `TLLX_LIVE_multi_unsplit=1` | 99.0 ms | 8.1 | 28.7 |

By rows (DraftCost "2 at once", ms a paired round):

| Rows | A (graphs) | B (eager pairs) | D (unsplit) |
|---:|---:|---:|---:|
| 8 | 171–185 | 82–90 | 100–103 |
| 10 | 149–155 | 94–95 | 114–117 |
| 11 | 160–178 | 99–103 | 120 |
| 12 | **98–109** | 100–113 | 128–129 |
| 14 | 156–196 | 112–118 | 147–162 |
| 16 | – | 117–126 | 152–157 |

- Eager pairs (B) beat graphs (A) at every width but one; A's 12-row shape (6 + 6) replays at 98–100 ms, which is why
  DraftCost drifts to 12 rows under A. B: −16 % per paired round (109 → 92 ms pooled), +16 % decode over the run.
- Unsplit pairs (D) lose to the pipelined eager pairs at every width: the pipeline stays.
- Splits: A captured 166–258 graphs per block, B 35–51 (solo windows only), with 574–666 multi windows skipped.

## Window 11 (23:52–23:58 Berlin, production `main-dbe462b`, no restart)

`TLLX_LIVE_graph_wins=24` ran a capture out of memory on GPU1 (806 / 210 MB free before) and disarmed all graphs for
the rest of the process. The accidental all-eager block matches B: paired round 120.6 → 97.2 ms, decode over the
run 27.3 → 34.7 tok/s. Keep `graph_wins` at 8.

## Reading the numbers

The agent bench is dominated by prompt reads. "Decode over the run" is the clients' `agg_decode_tok_s` and includes
stretches where one client decodes while the other reads. The engine's own per-request median (`engine_tps_by_running`)
counts waiting for the other's prompt pieces unevenly and is not used here.
