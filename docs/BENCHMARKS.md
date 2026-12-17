# Benchmarks

Production build as of Dec 17, 2026 (routing level L1).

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

Experimental, off by default. No measured throughput gain yet. In a historical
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
- Applies to CUDA GGUF, one TP2 group, up to two runs. Split windows bypass
  graph replay. Helper GPUs, remote parts, lane parity, late CPU addition,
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
