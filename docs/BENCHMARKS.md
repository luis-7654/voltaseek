# Benchmarks

**Dec 18** · [Warm results, fixed traces and greedy diagnostics](results/2026-12-18/README.md) · [CPU baseline by format](CPU-WORK.md) · [Adaptive switch guide](#adaptive-tp2-experiments)

## Dec 17 production baseline (routing level L1)

| Metric | Value | Source |
|---|---|---|
| Decode thinking / code / edit (engine) | 46.3 / 56.3 / 77.4 tok/s | fixed benchmark, fenced window |
| Decode in agent traffic | 42–45 tok/s | load generator + production logs |
| Step | ~62–70 ms, ~2.7 tokens | per-request anatomy line |
| CPU lane per step | ~21–25 ms (production), 36.5 ms (benchmark) | anatomy |
| Share of expert calls on the CPU | 10–11 % | anatomy |
| Two users | ~55 tok/s total in paired steps | two-client run |
| Prefill, agent turn (cache hit, ~2.6K new) | 718–726 tok/s, TTFT median 3.5 s | agent bench |
| Short turns (71 / 131 / 212 new tokens) | 0.79 / 1.09 / 1.54 s | small-turn bench |
| Cold, 20K | ~690 tok/s (28.7 s for 19,902 tokens) | |
| Long read, 183K | ~1,000 tok/s | production log |
| Right after a boot | prefill ~40 % slower until hot experts are back in VRAM | |

## Profiles

- **Decode:** GPU0 (leader) 55 ms per window, of which ~27 ms waiting for the CPU lane; GPU1 done after 27 ms, then ~28 ms at the all-reduce.
- **CPU lane:** 1.34 ms per call, 95 % inside the thread pool; gate/up 62 %, down 34 %, quantisation < 0.5 %, waits ~3.5 %.
- **Prefill** (1–3K turns): ~60 % GPU expert compute, ~25 % attention, ~6 % routing; copy waits 0.4–0.85 s per turn; the CPU computes 9–12K thin picks in parallel in 1.5–2.3 s.
- **Two users** (310 s run): 28 % both answering, 15 % solo decode, 56 % prefill and other, 1 % idle.

## Method

- Measure only in a fenced window (no other traffic).
- After every warm start, run one warm-up pass first.
- Decode is noisy: control, candidate twice, control; decide against both controls. Prefill noise is ~1 %.
- Server-side "generated in" includes time waiting for another conversation's prefill, and the anatomy line counts multi-step drafts per step. Neither is a pure decode number.

## Offline CPU-lane bench (no GPU)

From the repository root on x86-64 Linux with AVX2, point `MAYA_GGML_DIR` at a local llama.cpp checkout
(`LLAMA_CPP_COMMIT` in `engine/setup.py`). The tests use synthetic weights and need no model or CUDA toolkit.

```bash
cmake -S engine -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON \
  -DMAYA_PORTABLE=ON -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build/cpu --target ds4_cpu_tests -j 8
ctest --test-dir build/cpu -j 4 --output-on-failure -R ds4_
build/cpu/ds4_lane_bench --check --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
build/cpu/ds4_lane_bench --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
```

`--check` compares the selected formats with a double-precision reference. CI timings are informational.
For a per-socket measurement on the Broadwell box, prefix the timing command with `numactl -N0 -m0`
and append `--threads 14`. Follow the warm-up and control order above.

## TP2 decode pipeline

Off by default. Measured on the box on Dec 17, 2026 with the resident bench (one loaded model, warm, runs
interleaved with and without the switch, median of four each after warm-up, greedy, `MAYA_DS4_FLY_WINDOW=0`):

| Case | `DS4_LANE_PIPE` off | on (`min_rows` 2) |
|---|---:|---:|
| Two conversations, shared drafting, total | 60.1 tok/s | **76.3 tok/s (+27 %)** |
| One user, Python task | 47.4 | 49.9 (+5 %) |
| One user, technical explanation | 38.8 | 38.4 (±0) |
| One user, synthetic prompt | 54.3 | 63.8 (+17 %) |

In production (from 21:26 UTC, two real coding agents, engine log): two answers decoding side by side for
~200 s held **35.0 + 33.6 = 68.6 tok/s total** (7,689 and 6,652 tokens); per-round wall time in those runs
49–55 ms, CPU share of expert calls ~10 %. Single answers right after the boot (expert cache still cold)
37–66 tok/s.

Outputs were token-identical in all 58 runs. Draft acceptance was identical between modes.
These measurements used eager split windows and predate the graph experiment (#12). `min_rows` 3–5 gave similar results to 2, 6 was worse.

In a historical
sample of 384 nonempty CPU lane requests, 2,807 picks formed 2,026 entries
(up to eight rows per entry). Those counters lack the row membership needed
to predict the extra work of a split.

- `DS4_LANE_PIPE=stats` keeps the original schedule. For eligible windows it
  reports cumulative counts every 1,024 mailbox requests and on clean exit.
  Use the last report. `shared / distinct` measures cross-half expert reuse
  within each layer request, pooled across requests. `split_entries / entries`
  estimates entry inflation after CPU filtering and the eight-row cap. Neither
  ratio measures time. No token IDs, activations or expert IDs are logged.
- `DS4_LANE_PIPE=1` splits a verify window after half its rows (rounded up),
  or at the boundary between two conversations. Each rank posts A and B in
  order, then joins A before starting the next layer of A, and likewise for B.
  The final two combines drain before the head. This keeps K/V writes causal,
  uses the original CPU sum before the TP reduction and reuses window buffers.
  Single-row and prompt windows stay on the original path.
- Applies to CUDA GGUF, one TP2 group, up to two runs. Split windows run eagerly
  unless the separate graph experiment below is enabled. Helper GPUs, remote parts, lane parity, late CPU addition,
  adaptive disk skipping, ablation, stage profiling and certain debug checks
  or dumps bypass the prototype. Confirm the first-window activation message
  in each process. The setting is read at startup, with the `MAYA_` prefix
  taking precedence. The layer-split option `MAYA_DS4_PIPE` is separate.

On isolated hardware with the same pack and placement options for all runs,
use text token IDs with at least 17 free context positions. Vary prompt lengths
around ring wrap and compression boundaries. Set an external timeout for every
run. The first command disables expert swaps and graphs, restores the same slot
before each trial and compares drafter taps (if loaded) and all float logits
at widths 2–16, including an ordinary step after forced rejections and full acceptance. It fails on fallback.
The multi check compares solo and paired logits, then greedy draft outcomes
when DSpark is available. With the switch set to 1 it requires every ordinary
paired step to use the pipeline.

```bash
common=(--pack "$PACK" --gpus 0,1 --tp 2 --ids "@$IDS" --profile-readonly)
timeout -k 30s 30m maya-ds4 "${common[@]}" --lane-pipe-check
DS4_LANE_PIPE=1 timeout -k 30s 30m maya-ds4 "${common[@]}" \
  --no-expert-cache --parallel 2 --multi-check --dspark on --n 128
```

Collect sharing separately on representative traffic in a benchmark instance.
For timings use warmed control/candidate/candidate/control runs, fixed prompts
and seeds, and the same routing and cache settings. Record accepted tokens,
wall time per round, CPU lane time and throughput separately for solo and pairs.
Compare against eager and normal graph-enabled controls. A hang, a different
logit, missing coverage or a throughput regression blocks adoption.

### Split CUDA graphs on two V100s

Issue [#12](https://github.com/luis-7654/voltaseek/issues/12) is experimental.
Set `MAYA_DS4_LANE_PIPE_GRAPHS=1` (fallback `DS4_LANE_PIPE_GRAPHS=1`) in
addition to the pipeline and CUDA graphs. Only a literal `1` opts in.
Unset it or set it to `0` to keep split windows eager. The ordinary graph
path remains available. Fixed-placement parity passed on both V100s. A repeatable isolated solo speedup remains open.

Each member stream captures the attention, routing, mailbox publication
and GPU experts for one half of one layer. Before submitting either rank,
the engine prepares **all** posts for both ranks. A cache hit recomputes
the current positions, collective generations, routing pointers and mailbox
slots. Replay uses the original A/B order. Taps, waits for CPU replies,
combines, the MoE reductions, residuals and the head stay eager. A refusal
before dispatch drops the whole batch and runs the same split eagerly with
the reserved sequences. A submission error after dispatch can strand a peer
at a collective, so the engine exits with status 3 without retrying.

Split and ordinary windows share the `MAYA_DS4_GRAPHS_WINS` limit. A split
bucket includes the cut, width, slot binding, ordered conversation IDs,
single/multi and speculative modes, live tuning generation, and each
layer's compressor completions on **each** side and mailbox presence.
Keep spare VRAM for graph instantiation. Both halves must start at position
64 or later. Use `DS4_COPY_IDLE=0` and leave direct peer decode, early
routing copies, synchronous decode and PCIe window streaming off. A
refused refill invalidates the bucket. Three failed captures or repeated
invalidations beyond the graph recap limit disable split graphs for the
model. Use `MAYA_DS4_GRAPHS_DEBUG=1` only for diagnosis.

#### GPU verification

On isolated hardware, use a text prompt of at least 69 tokens in `$IDS`
(the second prompt loses five tokens), DSpark weights and a fixed placement.
Run with no competing GPU jobs. Give each command an external time limit.
Repeat around ring boundaries and on a long prompt that activates the sparse
indexer. Keep the same reserve, profile, route settings and CPU affinity.

```bash
export MAYA_DS4_LANE_PIPE=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8
export DS4_COPY_IDLE=0 MAYA_DS4_FLY_WINDOW=0
common=(--pack "$PACK" --gpus 0,1 --tp 2 --dspark on --profile-readonly --no-expert-cache)
for replay in 0 1; do
  export MAYA_DS4_LANE_PIPE_GRAPHS=$replay
  timeout -k 30s 30m maya-ds4 "${common[@]}" --ids "@$IDS" --lane-pipe-check || exit 1
  timeout -k 30s 30m maya-ds4 "${common[@]}" --ids "@$IDS" --parallel 2 --multi-check --n 128 || exit 1
done
```

With the experiment on, `--lane-pipe-check` compares the unsplit eager
reference against the first split run and an actual replay on every case.
It also forces one refusal on rank 1 after refill at width 16, checks the
eager result and requires recapture followed by reuse. With adaptive cuts disabled expect 57 cases,
590 unique logit rows, one deliberate invalidation and one fallback.
`--multi-check` requires ordinary paired replays and, with DSpark,
speculative paired replays. With at least 25 output tokens and DSpark it
also varies the cut at fixed width four, reverses slot order and forces
rejections. Require 48 matching rows and asymmetric hits in both orders,
bitwise equal ordinary logits and equal tokens in all exact passes. Repeat with eight buckets to exercise eviction and
run a long mixed-width soak. Any unexpected fallback, hang, missing coverage
or output drift needs investigation before interpreting throughput.

### Resident TP2 benchmark

Use the test CLI on isolated GPUs. The model loads once, with a read-only
profile and fixed expert placement. The prompt state resets on each request.
The recode cache and CUDA graph caches persist. This measures a warm engine
without prefix reuse. It does not expose a server or change the serving CLI.

Prepare a text file with one comma-separated list of token IDs per line,
including the model's prompt delimiters. From the repository root:

```bash
timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
  maya-ds4 --pack "$PACK" --gpus 0,1 --tp 2 --parallel 2 --dspark on --lane-bench
```

At the prompt, or via stdin, send one command per line:

```text
SOLO 1 192 0.30 0,2
SOLO 1 192 0.30 0,2,2,0,2,0,0,2
SOLO 1 192 0.30 3,4,5
SOLO 1 192 -1 0
PAIR 1 64 0 0,2
PAIR 1 64 0 0,2,2,0
QUIT
```

Columns are test, one-based prompt line, output limit, draft confidence and
a list of minimum window widths. Zero disables the pipeline. Widths 2–16
split eligible windows at or above that size. Discard the first run of each
configuration for warm-up. SOLO uses greedy decoding, stops on EOS (ID 1),
and times decode after the first token. Confidence -1 disables drafts, 0
verifies all drafts. PAIR uses the existing multi-check with two slots, the
second prompt shortened by five IDs when possible, and requires confidence
zero. It retains full reference logits, so it is limited to 128 tokens.
Use --parallel 1 at startup to measure a dedicated single slot. Changing the
slot allocation requires reloading the same executable.

The driver emits JSON lines. Compare generated counts, rounds, accepted and
offered drafts, and actual splits before comparing rates. An enabled mode may
have zero eligible windows. The driver compares all greedy output IDs with
the first result for the same test, prompt and length, omits the IDs from
JSON, and exits nonzero on mismatch or a protocol error. PAIR also checks
solo/paired logits and reports aggregate rates in details. Use trusted local
input only. The raw engine protocol is `SOLO|PAIR min_rows tokens confidence ids`
(one width per line), with READY at startup, IDS and DONE per successful run,
ERROR on invalid input, and QUIT or EOF to unload.

#### Measuring split reuse

Run after the exact checks above. Use prompts that exercise drafting and
reach both halves past position 64. Plain widths retain their usual meaning.
The driver accepts `2e` to force eager splitting without flushing caches
(raw protocol suffix ` eager`) and `2g` to require an actual replay on the
graph-enabled engine. A PAIR requires a two-conversation hit. Use the same
engine for every width in a block. Discard each warm-up line before
aggregating the following balanced runs. Repeat for several prompt lines.

```bash
export MAYA_DS4_LANE_PIPE_GRAPHS=1
for fly in 0 1; do
  MAYA_DS4_FLY_WINDOW=$fly timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
    maya-ds4 "${common[@]}" --parallel 2 --lane-bench >"split-$fly.jsonl" <<'EOF' || exit 1
SOLO 1 192 0.30 0,2e,2g
SOLO 1 192 0.30 0,2e,2g,2g,2e,0,2g,2e,0,0,2e,2g
PAIR 1 128 0 0,2e,2g
PAIR 1 128 0 0,2e,2g,2g,2e,0,2g,2e,0,0,2e,2g
QUIT
EOF
done
```

Compare `0` with `2g` for the whole pipeline and `2e` with `2g` for the
incremental graph effect. Check `same` and `covered` on every line. Inspect
`captures`, `replays`, `pair_replays` (a subset), `invalidations`, `evictions`,
`fallbacks` and `graph_launches`. These count split windows except for
evicted buckets and individual launches (four per layer per graph window).
A cold capture alone does not count as a replay. PAIR includes the solo
reference and both draft schedules. Report rates by schedule alongside
draft counts, hit rate and peak VRAM. FLy can change answers, so keep its
results separate. For FLy PAIR the raw protocol also returns six `FLY_IDS`
lines. The driver checks the two slots of each draft schedule across modes
in memory and omits the IDs from JSON. Ordinary paired logits are still
checked against solo logits. Use FLy off for the exact acceptance gate.

## AVX2 gate/up LUT and IQ2 down

Both experiments default to off. A `MAYA_DS4_...` environment variable takes
precedence over the matching `DS4_...` variable. The two switches are independent.

* [#10](https://github.com/luis-7654/voltaseek/issues/10) uses
  `MAYA_DS4_IQ1_LUT=1` at load to replace the iq1x gate/up recode with
  `iq1_lut` for hot IQ1_S experts. Enable the existing cache with
  `MAYA_DS4_Q4X_GB` and a mode allowing iq1x. The same NUMA slabs, heat
  ordering and admission limits apply. Each 16-row tile costs 74 bytes per
  256 weights per row (50 raw, 80 iq1x), rounded up to whole tiles per
  matrix and NUMA part. The cache holds one recode per role. At dispatch,
  the LUT uses AVX2 shuffles of exact two-activation sums, shared by gate
  and up. Cold experts, calls above 16 tokens and a disabled LUT on this
  layout use raw IQ1_S. The down recode is unchanged.
* [#11](https://github.com/luis-7654/voltaseek/issues/11) uses
  `MAYA_DS4_IQ2_FAST=1` for raw IQ2_XXS, IQ2_XS and IQ2_S down rows with
  1–16 tokens. It packs Q8_K by chunk, reuses decoded signs and scales
  across up to four tokens per pass and keeps one integer sum per token.
  It adds no stored weight copies. Existing q4x and q4x16 hits keep their
  kernels. Both experiments require first-use bit checks against ggml.
* Set `MAYA_DS4_IQ2_SELECTIVE=1` at process startup to restrict IQ2_FAST to
  IQ2_XXS with 1, 2, 4 or 8 tokens per expert and IQ2_XS with 2–4 tokens.
  IQ2_S and other widths keep the old path. This opt-in Broadwell policy
  leaves IQ2_FAST off until explicitly enabled. Without the restriction
  IQ2_FAST retains its original coverage. Cached down rows are unchanged.
  Dispatch and fast-row accounting use the same eligibility check.
* In serve mode, set either switch in the `DS4_LIVE_TUNE` file for the next
  request boundary. The prefixed key wins within the file. Removing a key
  on reload restores its environment value. Switching the LUT on needs the
  LUT layout allocated at startup. Changing the cache layout requires a reload.

### CPU-only checks and timing

Use the CPU build directory or unpack the CI artifact `ds4-cpu-benches`.
The two row tests compare every token count from 1 through 16 against
ggml-cpu by byte comparison. The LUT test includes partial tiles and the
gate/up epilogue. The lane check compares complete expert outputs bit for bit with a raw
control, then checks them against a double reference. The explicit `iq1_lut` format always selects that recode in
the synthetic benchmark. The `_down` formats pair IQ1_S gate/up with the
named IQ2 down format. The original `iq2_xxs` and `iq2_s` entries use IQ3 down.

```bash
set -e
export MAYA_FORCE_AVX2=1 DS4_IQ_AVX2=1 DS4_IQ512=0
./ds4_iq1_fast_test
for fast in 0 1; do
  MAYA_DS4_IQ2_FAST=$fast ./ds4_iq2_rows_test
  MAYA_DS4_IQ2_FAST=$fast ./ds4_lane_bench --threads 2 --check --experts 8 \
    --formats iq1_s,iq1_lut,iq2_xxs_down,iq2_xs_down,iq2_s_down
done
for on in 0 1 1 0; do
  echo "candidate=$on"
  MAYA_DS4_IQ1_LUT=$on numactl -N0 -m0 ./ds4_iq1_fast_test --bench --threads 14
  MAYA_DS4_IQ2_FAST=$on numactl -N0 -m0 ./ds4_iq2_rows_test --bench --threads 14
done
```

Compare median ns/block separately for each token count. Use IQ1 width
5120 and IQ2 shape 5120×2304. The IQ1 test always prints raw and iq1x and
adds LUT timing when enabled. The single-matrix microbenchmark charges
table construction once per matrix. The real gate/up job shares it across both.
Repeat the four-run sequence before drawing conclusions.

### Resident A/B

After offline checks, use an isolated benchmark window. Start the driver
from the repository root with a fixed pack, profile and prompt file as above.
Use a cache budget that fits the test machine. This example restricts
recoding to IQ1 and requests preload from the existing profile, keeping
IQ2 down raw. Check that the log reports preloaded experts and LUT layers.

```bash
MAYA_DS4_Q4X_GB=2 MAYA_DS4_Q4X_MODE=iq1x MAYA_DS4_Q4X_PRELOAD=100 \
MAYA_DS4_Q4X_HITS=65535 MAYA_DS4_IQ1_LUT=1 MAYA_DS4_IQ2_FAST=0 \
timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
  maya-ds4 --pack "$PACK" --gpus 0,1 --tp 2 --parallel 2 --dspark on --lane-bench
```

`CPU <iq1_lut> <iq2_fast>` changes both flags between completed commands
and acknowledges them before any further measurement. The driver stops
on a rejected mode. Warm each mode once, discard those results, then
measure control, candidate twice, control. For IQ1 alone send the following.

```text
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 1 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 1 0
SOLO 1 192 0.30 0,0
PAIR 1 64 0 0,0
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
```

Repeat with `CPU 0 1` and then `CPU 1 1` replacing both candidate commands.
End with `QUIT`. Repeat on several prompts with the planner held fixed.
Require identical IDs, matching draft counts and passing pair logits.
Check `lut_rows` and `fast_rows` in the JSON results for nonzero exposure
to each enabled kernel. These count decode expert-token rows using the
first NUMA part's placement at dispatch. A zero count gives no evidence
for that kernel. The resident IQ1 control reads raw IQ1_S. Compare iq1x
separately with the offline test or a second load with the LUT unset.
Use measured `--bw iq1_lut=...` for a lane census containing cache kind 5.

## Lane census (where the CPU lane's time goes)

`DS4_LANE_CENSUS=<file>` (off by default) counts, per layer and expert, the decode lane's calls, rows and how many of them the recode cache served. The engine writes the file every `DS4_LANE_CENSUS_SEC` seconds (60) and at exit. `python3 engine/tools/ds4_lane_census.py <file> --bw iq1_s=…,iq1x=…` turns it into lane time by format, heat concentration, the ms per step that more recode budget would save (best value per GB first), how well the current recode budget is spent, and how much RAM cold copies hold. Calibrate `--bw` (GB/s per socket, in each format's own bytes) on the box with `ds4_iq1_fast_test --bench` and `ds4_iq2_rows_test --bench`.

### DeepSeek answer boundaries (#1392)

Set `MAYA_DS4_RECLOSE_STRICT=1` (fallback `DS4_RECLOSE_STRICT=1`) for
thinking requests that can wait for complete answer segments. The default
keeps the upstream 400-character streaming window. Strict mode holds the
current segment up to the request's generation limit, forwarding keepalives.
A second end-of-thinking token reclassifies the held segment as reasoning.
A distinct opening token at a clean content boundary preserves preceding
answer text. Tool events release the buffer. This changes neither sampling
nor the number of generated tokens.

Measure time to first **visible answer** separately from first engine token.
The trade-off is delayed output and memory proportional to buffered events.
A stray second close can hide genuine answer text. Commentary without any
control token cannot be distinguished from intended prose. Run
`python -m unittest serve.test_ds4_reclose` from `engine/` with server
dependencies installed. Unset the switch to restore normal streaming.

## Adaptive TP2 experiments

All new policies are opt-in. Start with fixed placement and the split GPU
verification above. Keep `MAYA_DS4_FLY_WINDOW=0`, `DS4_COPY_IDLE=0`, and
budget for ordinary and split graphs together. Eight buckets are a starting
point only. Monitor both devices and stop on memory pressure.

```bash
export MAYA_DS4_LANE_PIPE=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8
export MAYA_DS4_LANE_PIPE_GRAPHS=1 DS4_COPY_IDLE=0 MAYA_DS4_FLY_WINDOW=0
common=(--pack "$PACK" --gpus 0,1 --tp 2 --dspark on --profile-readonly)
MAYA_DS4_LANE_BALANCE=1 MAYA_DS4_LANE_GRAPH_HOT=1 \
  timeout -k 30s 60m maya-ds4 "${common[@]}" --no-expert-cache --ids "@$IDS" --lane-pipe-check
timeout -k 30s 30m maya-ds4 "${common[@]}" --no-expert-cache --ids "@$IDS" --parallel 2 --multi-check --n 128
```

The expanded check forces all three cuts for each width from 4 to 16,
exercises compact refill, and bypasses adaptive admission to require real
replays. Use at least 69 prompt tokens. Check rejected drafts, logits,
continuation, the single deliberate refusal and recovery before timing.
These CLI checks do not exercise live swaps or request feedback.

For an isolated `--serve --parallel 2` instance, enable one policy at a time.
Use a private `DS4_LIVE_TUNE` file for changes between requests. A changed
generation invalidates split keys and resets cut costs. Warm each arm again.

* **Session placement** requires loading with expert cache enabled (omit
  `--no-expert-cache`), `MAYA_DS4_LANE_SESSION=1`,
  `MAYA_DS4_SESSION_SWAP=1` and `MAYA_DS4_SESSION_SWAP_PREFILL=1`.
  Run a correctness pass with `DS4_CHECK_SWAPS=1` and then unset it completely
  for timings. Require actual swaps and `post_swap` hits. Compare fixed-seed
  outputs with a frozen control. Check for changed expert bytes and stale
  routing after moves. Live `MAYA_DS4_LANE_MIGRATE=0` drains and freezes
  placement. Earlier moves and heat survive. Reload the original profile
  with fixed placement for a clean baseline.
* **Split** with `MAYA_DS4_LANE_BALANCE=1` times the full solo window,
  including the CPU join. It probes midpoint and adjacent cuts for 18 windows
  per width and context band (below 8k, 8k to 32k, 32k and up), then probes
  once per 32. Switching needs a 4% estimated gain. Pairs keep their boundary.
* **Graphs** with `MAYA_DS4_LANE_GRAPH_HOT=1` share one refill journal per
  rank and retain at most four split buckets within the global limit. The
  first two visits to a shape run eagerly. Recapture after eviction needs
  eight visits since the last attempt. Every 16th visit runs eagerly.
  After four hits and three eager samples, replay must beat eager by 1%
  or wait for a probe. Capture time still counts towards request throughput.
  Inspect `ds4: split` for shifts, hits, captures, skips, evictions, invalidations
  and fallbacks. Overlapping requests share some counters.
* **Drafts** with `MAYA_DS4_DRAFT_FEEDBACK=1` learn from verified DSpark
  prefixes separately per request and engine-reported phase. Every eight
  rounds set a cap of 2 below 55% acceptance, 5 below 75%, otherwise 10.
  Probe the normal horizon after each 16 rounds. Confidence and cost controls
  can still shorten it. Check `ds4: draft feedback` and measure accepted
  tokens per verification as well as end-to-end throughput.

For the precision experiment, use the matching original Flash DSpark GGUF
with MXFP4 routed experts. Keep the existing dense tensors and trunk. Use
a fresh output directory and separate caches for each layout.

```bash
python3 engine/tools/ds4/drafter_overlay.py "$PACK" "$GGUF" "$OUT" --blocks 0
maya-ds4 --pack "$OUT" --pack-info
```

Omit `--blocks 0` for all three blocks. Both source files must stay mounted.
Pack inspection checks metadata only. Verify residency, both GPU memory
margins and actual acceptance before making any performance claim. Keep
the original pack for rollback. Compare warm ABBA runs after at least
65 seconds per arm, using identical token traces at 8k, 32k and 64k,
solo and paired, separating thinking, coding and lookup-heavy traffic.
Keep cold-start figures separate. Unset the experimental switches and
restore the original pack and placement to return to the control.

## Offline loop reproduction

From the repository root, with Python and Jinja2 installed, run the following.

```sh
cd engine
python -m unittest serve.test_loop_guard serve.test_deepseek_tool_block serve.test_ds41_conformance serve.test_ds4_reclose
python tools/ds4/replay_loops.py
c++ -std=c++20 -O2 -Isrc/ds4 -Iinclude tools/ds4/replay_fly.cpp src/spec/suffix_drafter.cpp -o /tmp/replay_fly
/tmp/replay_fly
```

The Python replay feeds scripted DSML through the DeepSeek template, server and Anthropic adapter. No shell commands run. Each digit counts the repeated call returned on one turn. Other calls must survive. `MAYA_LOOP_GUARD_PARALLEL=1` is simulated alongside the legacy behavior with thinking both on and off. A changed result resets that key's count. The guard cannot see an external state change before it receives a new result. A new substantive user message resets the history. Identical calls can still pass in the same batch before the threshold.

The C++ replay uses the real suffix drafter and FLy helpers, with a synthetic verifier that picks an exit at each cycle boundary. It commits the bonus pick too. It tests periods 3–128 at widths 7 and 15 and caps each run at 12 copies. The target-repeats control deliberately picks the loop itself. `MAYA_DS4_FLY_NO_REPEAT=1` must preserve the target decision in both cases. Long gaps test a copied continuation beyond 16K. The replay models individual windows, without the GPU, scheduling policy or learned logits. Counts are regression fixtures, not a production loop rate.

For model validation compare exact verification, FLy alone, protected FLy, then protected FLy with the parallel guard. Hold prompts, seeds, sampler settings and hardware constant. Measure repeated commands, valid progress, latency and warmed decode throughput separately. Include long sessions since checking the full token prefix can add CPU time. Both protections default off.

## Persistent shared starts (experimental, off by default)

Use a private slot volume and a single writer. Treat the files like conversation
slots. A model slot contains recoverable token IDs and KV state. The separate
learning database stores only SHA-256 fingerprints and layout masks. Users
sharing a cache may infer a hit from timing. Use separate volumes and engine
processes across trust boundaries.

Enable these settings in both the server and engine environment before startup.

- `MAYA_DS4_STATIC_FIRST=1` moves session metadata behind system text and tools.
  `MAYA_DS4_PREFIX_TIERS=1` separates the core, installation (secondary system
  messages and MCP tools), stable user-role reminders and session. A shared
  start must reach the server minimum of 1024 tokens and the engine's
  `MAYA_DS4_PREFIX_MIN`. Tiering replaces the shared-only mode's 4096 floor.
- Set `MAYA_DS4_PREFIX_LEARNING_DIR` to a private 0700 directory on persistent
  storage. On a new conversation the server compares structured metadata with
  the same template seen earlier. Changed fields move to the session section.
  The initial layout is pinned by input fingerprint. Each table holds up to
  16384 entries. Eviction or unavailable storage can cost reuse. Free prose and
  arbitrary instructions are not candidates for learned reordering.
- Set `MAYA_DS4_RESTORE_POINTS=4`, `MAYA_DS4_SLOT_KEEP=1`,
  `MAYA_DS4_SLOT_DIR` to a private volume and `MAYA_DS4_PREFIX_KEEP=32`.
  `MAYA_DS4_PREFIX_GB` bounds the RAM payload (default 2 GiB).
  Set `MAYA_DS4_PREFIX_EPOCH` to an immutable model, tokenizer and build
  revision. Rotate it when weights or computation change, including in-place
  replacements with identical file sizes. The engine also checks its slot
  identity and build ID. Files in `shared-prefix-v1` are written via rename
  and restored at startup. An unreadable file produces a miss.
- To disable, unset the static, tier, learning and epoch settings and restart.
  Existing slot files remain intact. Disable automatic seed requests when
  measuring recovery from disk.

Run `python -m unittest serve.test_prefix_tiers serve.test_ds4_restore_points`
from engine/. Compile tests/test_prefix_disk.cpp with C++17 and -Isrc/ds4,
then run the executable with `save` and `load` in the same **empty temporary**
directory. This exercises the container format with synthetic slots.

For GPU validation capture TTFT from submission to first generated token for
a cold start, a different user with changed tools and a second directory.
Restart without prewarming and repeat. Check the reuse count against the exact
common token prefix. Compare greedy output and logprobs with cold reads of
the identical rendered prompt, solo and paired. Separately test instruction
following and tool use because static-first changes prompt ordering. No
latency or output parity guarantee follows from the CPU tests.

### Reminder learning

With tiering enabled, a historical time in a long user-role reminder does
not exclude the document from the first checkpoint. Leading session labels
and short dated metadata still follow the checkpoint. The server compares
hashes of leading blocks within each template and moves changed values to
the session. Exact input pins keep follow-ups stable. The server never
substitutes text from another request. A spare checkpoint for large prompts
can preserve the first 1024 tokens across version differences. When both
deeper checkpoints are needed they take priority. A new document must be
read once. Verify the second request with a different directory and question.
