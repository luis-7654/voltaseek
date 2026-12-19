# w9host – where the decode round's host time goes, and three switches against it

Worker w9host, claude24 run, 19.12.2026. Base: `/cl3-src`, which is the source of the production binary. Tree in `ds4-ref-build`:
`/w9host-src`, build `/w9host-build`. Patch: `w9host.patch` (`-p1` against `/cl3-src`, only `src/ds4/ds4_model.cu`).
Every switch is off by default. With all switches off, the code path is the old one: the timers are not taken, and
the extra branches read `false`.

## 1. Where the ~17 ms of `layers_ms` go

`layers_ms` (S `anatomy`, M `forward()`: `st.layer_ms`) is the host wall time of `forward_par` per round. With
`DS4_LANE_PIPE=1 MAYA_DS4_LANE_PIPE_GRAPHS=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8`, a split window runs like this:

1. `prepare_lane_graphs` (main thread, then both TP workers). On a **bucket hit** (replay), each rank first runs
   `cudaStreamSynchronize` and then, for **all 2 × 40 posts**, does the fill (`layer()` in `kFill`: the host traversal
   with launches suppressed and journaled), checks it, and re-feeds it through `graphs_refill` →
   `cudaGraphExecKernelNodeSetParams` for every dyn or changed node. On a **miss** (capture), each rank does all
   80 stream captures, `graphs_match`, 80 × `cudaGraphInstantiate`, and 80 × `cudaGraphUpload` plus a sync.
   **No GPU work is queued during this phase, so both GPUs are idle.**
2. `run_dev` → `run_lane_pipe` on both workers: embed, then per post `tap` + `cudaGraphLaunch`, and per finish the
   eager `win_combine`, `window_allreduce` and `hc_post`, then the head. The GPU starts at the first enqueue.

The GPU step trace answers how much of `layers_ms` the GPU really idles. Its events are aligned to the host
clock (`Rank::read`, anchor after the sync). So `gpu_before_sync = (t_last − t_0) − sync_ms` is the time the GPU
already ran inside `layers_ms`, counted from the first enqueue of `run_lane_pipe`. Script `tracegap.py` and logs in
`traces/` come from the w2 window 19.12 16:33, files `trace-base`, `sv2-a1` and `sv2-b1`, 265 traced windows.

| rows | windows (capture/replay) | sync (≈head) ms | GPU already running before the head wait, ms | gap inside the run, ms |
|---|---|---|---|---|
| 3 | 15/67 | 48.5/50.7 | 14.0/13.7 | 0.6 |
| 4 | 5/40 | 53.4/53.0 | 14.3/14.6 | 0.6 |
| 5 | 13/58 | 59.4/60.1 | 15.7/14.7 | 0.6 |
| 6 | 13/20 | 63.2/66.5 | 15.5/15.7 | 0.6 |
| 16 | 4/17 | 115/113 | 26.1/24.1 | 0.7 |

What this shows:

- **About 14–16 ms of the ~17 ms is not GPU idle time.** It is the run phase. The host enqueues while the GPU
  already works, and "before" grows with GPU work (14 ms at 3 rows, 25 ms at 16 rows). The host is paced by the
  GPU, because the launch queue is full. The trace's `gap` (the GPU idle between a finish and the next post) is
  only 0.6 ms per window, so the run phase does not starve the GPU.
- **The real GPU idle per round = `layers_ms − before`.** That is the prepare phase plus the plan, about
  **3–8 ms/round**:
  - Production bench without trace (`w2-…-w4-b1`, rid 116–120): `layers_ms` 14.2–19.7, so about 3–5 ms idle.
  - Traced runs: `layers_ms` 21–25, so about 6–10 ms. Traced windows carry their own key, which means more
    captures among only 8 buckets.
- **Captures are frequent: 17–27 of 82–95 traced windows (20–28 %)**. The split key contains T, the cut, the
  conversation slot, spec, `live_tune_gen`, and the compressor completions of *every* layer on both sides. The
  ratio-4 phase (position mod 4) alone gives up to 4 keys per width, so a few active widths and conversations
  produce more than 8 keys, and the LRU churns. A capture window does 80 captures, 80 instantiates and 80
  uploads per rank before the first launch. A replay window does 80 fills and re-feeds per rank.
- Comparison of benchmark logs (`/root/ds4-bench/results/*engine.log`, anatomy, weighted over rounds; not the
  same code, so an indication only): 18 runs with `GRAPHS_WINS=20` (before split graphs) show `layers_ms`
  11.4–14.3; 18 runs with `=8` (split graphs, 19.12) show 16.6–34.7. `GRAPHS_WINS` was lowered from 20 to 8 when
  split graphs arrived (`graphsfix18/NOTES.md`) because every split bucket holds 160 execs and VRAM is tight
  (0.7/1.2 GB free).
- Threads (`/proc/<pid>/task/*`, read only). Lane threads are pinned to 0–12, 14–26, 28–33 and 42–47. The cores
  0–5 and 14–19 carry lane work on both hyperthreads. A further 14 pinned threads sit on 6–12 and 20–26. The 59
  unpinned threads (serve thread, both TP workers, CUDA) land on 34–40 and 48–54, which are the **SMT siblings of
  lane cores**. No `cudaSetDeviceFlags` is set, so the runtime spins (contexts ≤ CPUs). The serve thread therefore
  spins through the whole head wait (~53–65 ms/round), and the workers spin whenever the launch queue is full.

What I could not measure without a GPU: the split between replay prepare and capture prepare, and the SetParams
count per window. The new timer line (switch C) reports exactly these.

Estimate (to be confirmed by switch C): replay prepare P_r ≈ 1–3 ms, capture prepare P_c ≈ 8–20 ms, capture rate c
≈ 0.2. Then idle ≈ c·P_c + (1−c)·P_r ≈ 3–6 ms per round. This fits `layers − before`.

## 2. What changed (all in `ds4_model.cu`)

**A. `TLLX_LIVE_lane_pipefill=1` (start value `DS4_LANE_PIPEFILL=1`): pipelined fill and re-feed of split graphs.**
On a bucket hit, `prepare_lane_graphs` no longer fills and re-feeds anything. Each rank, inside its own
`run_lane_pipe`, first drains its stream (as `lane_graph_member` did) and then handles each post in order:

1. Fill: `layer()` in `kFill`, with the run's own `LaneRows` view and the current `d.ar_seq`.
2. The same checks: `ar_seq + 1`, the journal is not bad or empty, `wait_val`/`wait_ptr`, `launch_errors`.
3. `graphs_refill(m, m.jr, true)`.
4. Only then `cudaGraphLaunch` for that post.

The GPU starts after **one** post's fill instead of after 80 per rank. The remaining fills run in the slack of the
host, which waits on the full launch queue anyway.

- Same journal, same SetParams, same graphs, same eager combines and collectives, same stream order. This makes it
  bit-identical by construction.
- `pf_schedule_test.cpp` shows that every post sees the same collective generation as `ds4_lane_pipe::prepare`
  assigns: 16,896 schedules, 1–64 layers, every refusal point.
- If a fill or re-feed is refused (`lane_pf_post` → false), the rank restores `ar_seq`, `pf_tok`, `q_fin*` and
  `h/h2`. It then runs that post and all its later posts **eager** (`layer()`), exactly like the old eager split.
  The other rank continues with graphs, because the ranks only meet through the same host-mapped collectives.
  The bucket is marked `stale`, and `drop_graph` drops it in the next `prepare_lane_graphs`, after the window has
  synced. Counters: `lane_graph_invalidations` and `lane_graph_fallbacks` each +1, `lane_recaps` +1. The recap
  budget gate stays in place.
- `lane_refuse` (`--lane-pipe-check`, pass 3) now refuses mid-window: rank 1 at layer nl/2, side B. It tests the
  mixed graph/eager path for bit-equality, and the check's pass-3 expectation (invalidation + fallback) still holds.
- Captures (misses) stay exactly as before: everything up front, including upload.
- `gpu_trace` mode for these windows: `pipefill`.

**B. `TLLX_LIVE_graph_wins=N` (8–64, 0 = `MAYA_DS4_GRAPHS_WINS`): bucket count, live.** Fewer captures cost VRAM:
~160 execs per split bucket. The pool grows up to N. A smaller N does not shrink it, it only stops growth (LRU
continues). A `live_tune` change raises `live_tune_gen` and thereby re-keys all buckets anyway.

**C. `TLLX_LIVE_host_timing=N`: every N windows, one line `ds4: host_timing …`.** It is sorted by kind:

- `split`, with `cap`/`rep`/`pf`/`pf_fail`, `fb` and `evict`.
- `full`: a graph per member, T = 1.
- `eager`.
- `buckets=used/max`.
- `layers_ms` in total and per kind, `prep_cap`, `prep_rep`, `run`.
- Per rank `m0`/`m1`:
  - `first`: time from window start until the rank's first enqueue, **= GPU idle**.
  - `sync`, `fill`, `refill`, `set` (SetParams per window), `ent` (journal entries).
  - `cap` (capture traversal, match and instantiate, per capture window) and `upl` (upload and sync).
  - `launch` (time in `cudaGraphLaunch`) and `post` (`run_lane_pipe` in total).
- `free_mb` per GPU.

Cost when on: a few `now_ms()` per post, plus `cudaMemGetInfo` once per N windows. Off: one bool per post.

**D. `TLLX_LIVE_head_poll_us=N` (1–2000, 0 off): head wait with poll and sleep instead of a spinning
`cudaStreamSynchronize`.** It applies in `forward()` and `step_runs()`. It frees the logical CPU next to a lane core
for ~55 ms per round. It finishes at most N µs plus timer slack (~60 µs) later. This is a speculative lever,
lossless, and has to be measured by A/B (look at lane `cpu_lane_ms`, the trace's `wait`, and wall).

Not done (follow-ups):

- Recapture into the evicted bucket via `cudaGraphExecUpdate`. It needs no new VRAM and is cheaper than
  instantiate and upload, but node handles for the later SetParams are not documented after an update.
- Make the ratio-4 phase dynamic, so that fewer keys exist.
- Pin the TP workers and the serve thread. Without the timer data it is unclear whether this helps, because the
  free CPUs are all lane siblings.

## 3. Expected gain (as of now an estimate)

- A: GPU idle per replay window drops from P_r to roughly one fill (≈ P_r/80). Gain ≈ (1−c)·P_r ≈ **1–2.5 ms/round**
  (≈ 1.5–3 % at ~80 ms).
- B: each avoided capture saves P_c − P_r. At 16 instead of 8 buckets, if the capture rate falls from ~0.2 to
  ~0.05: ≈ **1–3 ms/round**. This is limited by VRAM: measure `free_mb` from the timer line, ≥ 300 MB reserve on CUDA1.
- A+B together: roughly **2–5 ms/round, 3–6 % decode**. The 17 ms from the brief are not reachable this way,
  because ~14 ms of them already overlap with GPU work.
- D: unknown, 0 to ~2 ms. It only matters if the lane wait (`wait` in the trace, 2–7 ms at 3–6 rows) shortens.

## 4. Test plan for the GPU window (integrator)

Prerequisite: image with `/w9host-build/maya-ds4` (sha256 below). Everything off, so it is the same as `cl3`.

0. **Parity offline (if the window allows a stop of production).** Run the engine's own bit-exact test:
   `MAYA_DS4_LANE_PIPE=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8 MAYA_DS4_LANE_PIPE_GRAPHS=1 DS4_COPY_IDLE=0 MAYA_DS4_FLY_WINDOW=0`,
   with `--lane-pipe-check` (as in `docs/BENCHMARKS.md` l. 724ff), once with `DS4_LANE_PIPEFILL=0` and once with
   `=1`. Expected for each: `lane pipe check: N cases, … bit-identical`. With `=1` there is also one deliberate
   mid-window refusal (pass 3) and its re-capture (pass 4).
1. **Baseline with timers** (live, no restart): set `TLLX_LIVE_host_timing=50`, warm up, run `bench short,long,agent 1`.
   Log: `grep 'host_timing' engine.log`. This yields P_r (`prep_rep`), P_c (`prep_cap`), capture rate, `set`, `ent`,
   `first`, and `free_mb`. Optionally add `TLLX_LIVE_gpu_trace=8` for "before" and mode=pipefill.
2. **Parity, live:** `MAYA_DS4_FLY_WINDOW=0`, `parity off` vs `TLLX_LIVE_lane_pipefill=1` → `pcmp` must be bit-equal (like w1.sh).
3. **ABAB pipefill:** `lt TLLX_LIVE_host_timing=50 TLLX_LIVE_lane_pipefill=0|1`, `bench short 1` ×2 each. Expected
   in B: `m0 first` drops from ≈ `prep_rep` to < 0.3 ms, `pf=rep`, `pf_fail=0`, anatomy `layers_ms` −1…3, `wall` −1…3.
   Also watch for stalls (no anatomy progress > 30 s, see risks) → abort, switch back to 0.
4. **Buckets:** `TLLX_LIVE_graph_wins=12`, then `16` (with `host_timing`), and watch `free_mb`: abort if CUDA1 <
   300 MB. Expected: `cap/split` clearly below 0.2, `layers_ms` falls by the capture share.
5. **head_poll:** ABAB `TLLX_LIVE_head_poll_us=0|100` (with pipefill on). Decision on `wall`/tok/s, `cpu_lane_ms`, and the trace's `wait`.
6. Adopt only if parity is bit-equal, `pf_fail=0` (or rare and cleanly eager), and there is no stall.

## 5. Risks

- **SetParams while the device is running (A).** Before, all re-feeds happened while both GPUs were idle. Now a
  rank re-feeds exec i while its stream runs exec i−1 and spin kernels wait for the other rank. The CUDA docs say:
  *"Already enqueued or running launches … are not affected"*, and an exec is never re-fed while it is itself
  running (each exec once per window; the stream is drained at the start). If the driver blocked inside
  `cudaGraphExecKernelNodeSetParams` until the device is idle, that would be a deadlock across the
  collectives: rank X waits for its GPU, its GPU waits for rank Y, and so on. I consider this unlikely, but it is
  not tested on a GPU. Test 3 with stall monitoring covers it, and the switch can be undone live (next request).
  The watchdog only triggers after 600 s.
- A refused fill now leads to a mixed window (graphs on one rank, eager on the other). It is bit-identical by
  design (the same eager path as before). Verify with the check's pass 3.
- A real error in the eager fallback of a pipefill window ends the process with exit 3 (`lane_active` is set, as
  for graph replays). Before, a fill error would have become an error of the eager split window.
- B costs VRAM per bucket. Measure with `free_mb`.
- D can delay the head end by up to N µs plus ~60 µs per round.

## 6. Build and tests

- Build 19.12. ~18:46–19:08 CET, after the lock had disappeared: `nice -n 19 build.sh SRC=/w9host-src OUT=/w9host-build J=4`,
  EXIT=0. **sha256 `4ec5baaf1df56407ce6c1bf81906efcf0705ef1d5ee03bfd17ac62871c2f3107`** `/w9host-build/maya-ds4`.
  There are no new warnings in my code (the format warnings at l. 28520/28611/28669 already existed). Log tail in
  `build.txt`, full log in the container at `/tmp/w9host-build-build.log`.
- Patch check: `/cl3-src/src` + `patch -p1 < w9host.patch` gives byte for byte `/w9host-src/src/ds4/ds4_model.cu`.
- CPU test: `test/pf_schedule_test.cpp` against the engine header `ds4_lane_pipe.hpp`, output in
  `test/pf_schedule_test.out` (16,896 schedules OK).
- Evidence: `traces/*.log` (copies of the w2 engine logs), `tracegap.py`, `threads1.txt` (thread affinity of production, read only).
