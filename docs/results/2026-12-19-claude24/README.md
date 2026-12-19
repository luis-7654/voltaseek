# Test window 1 of the 24-hour run · 19 December 2026

**Two kernels adopted, three rejected, one without effect. Output bit-identical in every probe.** Since 15:40 UTC
production runs `TLLX_LIVE_index_tile128=1` (indexer −0.19 ms a step) and `TLLX_LIVE_n8_hc=1` (combine −0.27 ms a
step) on the binary `cl1-de13c3b521e8`. Configuration: [PRODUCTION.md](../../PRODUCTION.md).

[GPU trace per run](gpu_trace_summary.csv) · [benchmark per run](bench_summary.csv) · [window log](w1-261219-1422.log) ·
[Q6_K microbenchmark](q6k0.csv) · [sparse attention v2 microbenchmark](v2.txt) · [trace summariser](tracesum.py)

## What ran

14:21–15:27 UTC, the engine fenced (no other traffic), on the production box (2 × V100 16 GB, HBM 1053 MHz, 250 W,
CPU governor `schedutil`). At 14:30 UTC the container moved from the trace-draft image to
`tllx-ds4-bridge:cl1-de13c3b521e8` (sha256 `de13c3b5…`, build `ee53614-sf3`); after a warm-up every candidate was a
live-tune switch in that one process, so placement and restart noise stay out of the comparisons.

Per candidate: a parity probe (greedy, four prompts, 667 tokens, FLy off), then A1 B1 A2 B2 with the short suite of
`agent_bench.py` (temperature 0, seed 1000, one repeat) and the GPU step trace on (`TLLX_LIVE_gpu_trace`, CUDA events;
it lowers tok/s, so the arms' absolute speeds are below untraced runs). The decision uses the trace: the mean of the
replayed steps' section times (sync window of the head rank), B − A averaged over the two pairs. Client tok/s moved by
up to ±20 % between two runs of the same arm (FLy picks differ between runs, see below), so they did not decide.

## Results

| Candidate (live switch) | GPU section, B − A (ms a step) | Step (sync window) | Parity | Decision |
|---|---|---|---|---|
| `q6k_fast` (PR #27 Q6_K warp GEMV) | attention +3.61 (projections +1.41, output +1.34) | **+5.86** | identical | **rejected** |
| `index_tile128` (1CatRT 128-key tiles in the indexer) | indexer **−0.19** | −2.04 | identical | **adopted** |
| `moe_skinny` | experts +0.35 (within noise) | +0.93 | identical | no effect |
| `n8_sign` (Night8 byte signs, IQ experts) | experts **+1.26** (integrator's figure: +1.1) | +3.31 | identical | **rejected** |
| `n8_pair` (Night8 pairs) | experts −0.16 (within noise) | −1.15 | identical | no effect |
| `n8_hc` (Night8 HC combine) | combine **−0.28** (integrator: −0.27) | −0.34 | identical | **adopted** |

The step column is noisy (±2 ms between two A runs); only the section that the kernel changes is read as its effect.
Values: replayed steps of [gpu_trace_summary.csv](gpu_trace_summary.csv), (B1 + B2 − A1 − A2) / 2.

**Prefill: `DS4_FLOW_CPU_MAX_ROWS` 14000 (production) against 2048, agent suite (12 turns), rejected.** Median TTFT
3.62 / 3.65 s → 4.40 / 4.42 s (**+21 %**), prompt reads 699 / 694 → 583 / 591 tok/s (−16 %). Production keeps 14000.

**Parity.** Nine comparisons of the greedy probe (live `MAYA_DS4_FLY_WINDOW=0` during the probes): the old image with
itself, the new binary with itself, the new binary with every switch off against the old image, and each of the six
candidates against the new binary. Every one: `667/667` tokens common, `max|Δlogprob| 0.0000`.

**Before / after the binary change** (one run each of the full suite, temperature 0, no trace; not the method of the
README's speed table, which uses three repeats): thinking 36.4 → 45.4 tok/s, code 53.1 → 61.3 tok/s, round 84.2 →
83.3 ms, CPU lane 38.3 → 38.9 ms, prompt reads 393 → 870 tok/s, agent TTFT median 6.48 → 3.68 s (`old` and `base` in
[bench_summary.csv](bench_summary.csv)). The old image ran in its long-running process, the new binary after a restart
and one warm-up run (`warm`), so the pair mixes the binary change with a new expert placement; it is not an A/B.

## Microbenchmarks (GPU 0, while production ran, < 500 MB VRAM)

- **Q6_K repack** (`DS4_Q6K_REPACK`, candidate for window 2): every output bit-identical to the existing GEMV. At
  B = 3 rows the four measured decode shapes take 11.16 ms a step with the existing kernels and 8.12 ms with the
  repacked layout (R = 1 row a warp, the tail-free form for `qb`): **−27 %**. PR #27's warp kernel is slower from B = 2
  on (+32 % at B = 3), which matches its rejection above. The Engram shape was skipped (not enough free VRAM).
  [q6k0.csv](q6k0.csv) (`ms_per_step_graph` = time × launches a step).
- **Decode sparse attention v2** (`TLLX_LIVE_sparse_v2`, candidate): **2.8–3.8× faster per call** (T = 1–8 queries,
  hot and cold cache), outputs within 3.6e-6 relative of the existing kernel (the existing kernel is itself 1.0–1.6e-6
  from an FP64 reference); not bit-identical (another summation order), so it needs a quality check before adoption.
  [v2.txt](v2.txt).
- **RAM bandwidth per socket** (a small STREAM-like reader, threads pinned to one socket): 31–37 GB/s read. Reading the
  CPU lane's expert copies in chunks, about 30 % of the chunks came in at only 17–24 GB/s.

## Why the same greedy request can give different answers

Root cause: **FLy** (`MAYA_DS4_FLY_WINDOW=1`, approximate speculative verification), which is active at temperature 0.
It keeps a draft that is not the argmax when the next draft matches and `p(draft) ≥ 0.02 · p(max)`. Which drafts a round
offers depends on measured round times (DraftCost, the lookup policy), so two runs of the same request pick
differently from the first such token on. In five repeated runs 2.4 % of tokens were non-argmax picks, all within FLy's
bound (ln 50 = 3.91 nats; largest observed 3.83). The logits themselves were bit-identical over the common prefix,
including a run that overlapped another conversation's decode. Switching FLy off live (`MAYA_DS4_FLY_WINDOW=0`) makes a
request repeat its tokens; fixing the draft windows too (`DS4_DSPARK_CUM_LIVE=0.35`, no lookup trust) makes its speed
repeat as well. Placement-dependent routing (`DS4_ROUTE_PRIOR`, `MAYA_DS4_RAM_SKIP_W`, the prompt path's prior and
top-k) is deterministic while placement is static, but changes the output across restarts. The parity probes above run
with FLy off for this reason.

## Raw files

- `w1-261219-1422.log`: the window script's log (UTC times; one line with the billing database's state removed).
- `bench_summary.csv`: per run the client side (`agent_bench.py`) and the engine's aggregate (`round_ms_median`,
  `cpu_lane_ms_median`, `prefill_tok_s`, tok/s and ms a round for thinking and other output).
- `gpu_trace_summary.csv`: per run and mode the mean section times; made with `tracesum.py` from the engine logs'
  `ds4: gpu_trace` lines.
- `q6k0.csv`, `v2.txt`: the two microbenchmarks' output as written.
