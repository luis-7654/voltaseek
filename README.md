<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="voltaseek" src="assets/logo-light.svg" width="420">
</picture>

**DeepSeek-V4.1-Flash — a ~750B-parameter MoE — running at interactive speed on ~$1.5k of used 2016-era server hardware.**

Two Tesla V100 16 GB · two Xeon E5-2680 v4 (Broadwell) · 160 GB DDR4 · one HPE DL380 Gen9

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2026-12-21-q6k-production/speed-dark.svg">
  <img alt="December 21 production measurements for Q6_K_R, with both switches off and on. See the table below." src="docs/data/2026-12-21-q6k-production/speed-light.svg" width="780">
</picture>

[Dec 17 baseline](assets/speed-light.svg) · [Dec 18 measurements and CSVs](docs/results/2026-12-18/README.md) · [Dec 21 raw data and method](docs/data/2026-12-21-q6k-production/)

## Current speed vs. goal

**Dec 21, 08:10 UTC.** Production runs [8a9a6fc](docs/PRODUCTION.md) with both Q6_K_R switches enabled.
The [warm A/B](docs/data/2026-12-21-q6k-production/) kept full DSpark blocks throughout.
Rates below compare both paths off and on in one process. Two short runs per
setting give a sample of the workload. The multi-user rate covers shared rounds.

| Workload | ms/round off → on | Tokens/round off → on | Tokens/s off → on | Goal |
|---|---:|---:|---:|---:|
| Solo Python | 78.3 → 70.1 | 4.39 → 4.39 | 56.1 → 62.7 | 75–90 |
| Two reasoning clients, per client | 122.3 → 116.3 | 3.01 → 3.01 | 24.6 → 25.8 | 40–50 |
| Three reasoning clients, per client | 163.4 → 164.6 | 2.82 → 2.79 | 17.3 → 16.9 | 40–50 |
| New solo prompt, read rate | — | — | 983 → 1,144 | ≥1,000 on warm agent turns |

Three-client round times moved in opposite directions between repeats. No
full five-second interval reached 40 tok/s on every active slot. The first
cold read skewed the solo prefill comparison. With decode held on, toggling
only prefill gave 1,112 → 1,101 tok/s on new 2,510-token prompts. The warm
agent-turn target still needs a comparable test.

**Dec 20, 21:48 UTC.** Production ran [660e176](docs/PRODUCTION.md) with full DSpark blocks for every request
(`MAYA_DS4_DSPARK_FULL=1`, live switch). The [window](docs/data/2026-12-20-dspark-full/README.md) measured
solo code **60.2 tok/s** (+13 % against the adaptive scheduler), two thinking agents 24.1 tok/s each
(−7.5 %, 119 vs 83 ms per round) and three thinking agents 18.4 tok/s each (−8 %, 158 vs 98 ms).
The wider block lifts tokens per round by 33–49 % but lengthens the shared round by 44–61 %.
No slot reached 40 tok/s in a complete five-second interval.

**Dec 20, 21:00 UTC.** Before that, production ran [93cb04c](docs/PRODUCTION.md) with three 262144-token slots.
The [new measurements](docs/data/2026-12-20-slots/README.md) use synthetic Python tasks on the internal
bridge. The simultaneous rate includes only complete five-second intervals with all three streams active.

| Workload | Measured | Goal | Sample |
|---|---:|---:|---|
| Solo Python, production settings | **59.9 tok/s** | 75–90 tok/s | 4 × 320 tokens, 64.56 ms/round, 3.87 tokens/round |
| Three Python tasks, simultaneous total | **84.7 tok/s** | 120–150 tok/s | 3 × 512 tokens, 143.52 ms/round, 4.16 tokens/round |
| Slowest five-second slot rate, same run | **23.2 tok/s** | 40–50 tok/s each | All three reached 40 in 0 of 3 intervals |
| Three mixed tasks, diagnostic with FLy off | 67.6 tok/s total | 120–150 tok/s | 2 runs, 4 complete intervals |

The last warm agent benchmark on Dec 19 used a different mix, greedy decoding and
three repeats. It measured 43.5 tok/s thinking, 60.0 on code answers, 105 on edits,
86 ms per round, 40 ms CPU lane and 859 tok/s prefill (goal ≥1,000).
The [Dec 17 resident two-user benchmark](docs/BENCHMARKS.md#tp2-decode-pipeline)
reached 76.3 tok/s. Adding the two production request averages from that day
overstated the duration of their overlap.

**Since Dec 19, 10:20 UTC** production also carries a GPU step trace and a live draft switch (both off). The trace shows
where a step goes: attention 44 %, VRAM experts 21 %, routing/combine/TP 27 %, waiting for the CPU lane under 4 %. The
lane is no longer the bottleneck; next are faster V100 kernels for attention, MoE and the all-reduce
([details](docs/BENCHMARKS.md#production-ab-on-the-broadwell-box-dec-19-2026)).

**On Dec 19 at 17:23 UTC** production ran `cl3-9b37ff057a4a`, built from `main`'s engine tree: the bit-exact
Q6_K repack and a fixed prompt ring (`DS4_Q6K_REPACK=1`, `DS4_RING_MB=26,392`), live since 15:40 / 17:25 UTC the
indexer's 128-key tiles, the Night8 HC combine, the one-row-per-warp Q6_K GEMV (all bit-identical) and sparse attention
v2 (FP32 reorder, not bit-identical). GPU step 65.3 → 59.8 ms, attention 32.2 → 25.2 ms. **The headline measure is now
ms per decode round** (tok/s moves ±20 % with the draft acceptance alone): thinking 79.2 → 77.1 ms mean per round at
3.0 tokens per round. How changes are measured and rolled out: [WINDOW.md](docs/WINDOW.md) ·
[window results](docs/results/2026-12-19-claude24/README.md) · [exact production configuration and build](docs/PRODUCTION.md).

**Dec 21, isolated V100 test.** These earlier [kernel measurements](docs/data/2026-12-21-q6k-paths/) cover individual operations on one card.

| Work sampled on one GPU | Less time in the tested kernels |
|---|---:|
| Decode projections, solo 3+3 / pair 6+6 / balanced triple 6+10 | 8.81% / 27.95% / 20.72% |
| Prefill, unpacking weights to FP16 only | 53.58% |

**Where help counts now** · faster V100 (sm_70) kernels for attention, VRAM experts and the all-reduce ([Phase 4](docs/ROADMAP.md#phase-4-gpu-side-and-drafting-current-priority-since-dec-19)). The CPU-lane project ([#13](https://github.com/luis-7654/voltaseek/issues/13)) is parked: since the decode pipeline the lane is no longer on the critical path.

The model is ~140 GB at ~1.7 bits/weight (unsloth `UD-IQ1_M`). Only 32 GB fit in VRAM, so most experts live in system RAM and are computed by a **CPU expert lane** on two 2016 Xeons, while the GPUs run attention, the shared expert and the hottest ~10 % of routed experts. Since Dec 17 a decode pipeline overlaps the two: the lane runs while the GPUs work, so the GPU side sets the step today. Everything else in this repo is about making that split fast: kernels, placement, overlap, speculative decoding, caching for agent workloads, and correctness under three concurrent users.

voltaseek is a fork of [Project Maya](https://github.com/mw00/project-maya) (v1.2.17) specialised for one model on one kind of box. It serves real traffic: Claude Code, agents, long contexts, up to three users at once.

## Where the time goes

**Dec 19 GPU step trace on production, 6 warm replays.** A decode step takes 84 ms and yields 3.77 tokens.
The host waits 61 ms of it for the GPUs, 17 ms go to dispatch, 4 ms to the drafter. Of the GPUs' 58 ms sync time:

| Section | ms a step | Share |
|---|---|---|
| Attention (projections, indexer, top-k, sparse attention) | 25.7 | 44 % |
| Experts in VRAM | 12.2 | 21 % |
| Routing + combine + TP all-reduce + residual | 16.9 | 29 % |
| **Waiting for the CPU lane** | **2.1** | **3.6 %** |
| Head, gaps | 1.3 | 2 % |

The CPU lane still needs ~36 ms a step, but the pipeline hides it behind the GPU work. The lever is the GPU side
(Phase 4). Once it drops under ~40 ms, the lane sets the step again.
[Data](docs/data/2026-12-19-gpu-trace/README.md) · [roadmap](docs/ROADMAP.md).

**Before the pipeline (Dec 17, historical).** The chart below is the state that the lane work of Dec 17–19 was based on.
It no longer describes production.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/decode-step-dark.svg">
  <img alt="One decode step before the decode pipeline: 28 ms GPU work, 27 ms GPUs idle waiting for the CPU lane, 4.5 ms drafter, 2.5 ms other; target 36 ms" src="assets/decode-step-light.svg">
</picture>

Back then a decode step produced ~2.7 tokens and the GPUs sat idle for almost half of every step, waiting for the CPU lane, which computes only ~11 % of the expert calls but on 2016-era cores. That was the main lever until the pipeline went live the same evening. The lane is bound by unpacking the 1–2-bit IQ weights (~17 GB/s per socket), not by DDR4 (~55 GB/s), so faster kernels and cheaper-to-decode formats for hot experts are where the time is. The engine already overlaps GPU and CPU inside each layer, but the GPU has too little of its own work there to hide the lane; beyond a shorter lane, the TP2 pipeline overlaps work on two halves of each step. See [the split graph design](docs/ARCHITECTURE.md#split-windows-and-graphs).

## How far this hardware can go

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ceiling-dark.svg">
  <img alt="Single-user decode: 43 tok/s in the Dec 17 baseline, 53 with a shorter CPU lane, 69 with GPU and CPU pipelined over two halves of each step, 87 with a leaner GPU path, 100 with better drafting, physical limit 190 (unreachable)" src="assets/ceiling-light.svg">
</picture>

This projection is from Dec 17 and assumed the lane would be shortened first. The pipeline came first and moved the bottleneck to the GPUs, so the GPU-side stages now come before the lane (see the [roadmap](docs/ROADMAP.md#decode-where-the-speed-has-to-come-from)). The full derivation (HBM at 1,078 GB/s per GPU after a memory overclock, ~55 GB/s per NUMA node, PCIe x8/x16 latencies, 80 all-reduces per step) is in [docs/CEILING.md](docs/CEILING.md).

## What is in here

| | |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the engine runs the model: TP2 across two V100s, CPU expert lane, VRAM expert cache, YOCO prefill, DSpark drafting, restore points, two-user scheduling |
| [docs/HARDWARE.md](docs/HARDWARE.md) | The box: NUMA, PCIe topology, HBM overclock, memory layout |
| [docs/CEILING.md](docs/CEILING.md) | What the hardware can do in theory and in practice |
| [docs/V100-GUIDE.md](docs/V100-GUIDE.md) | What the GV100 does with this workload: architecture, roofline at 877/1053 MHz, per-section optimisation guide with estimates, how to measure on V100 |
| [docs/2026-12-19-attention-v100.md](docs/2026-12-19-attention-v100.md) | Decode attention on V100 (Dec 19): kernels, data traffic, roofline and three test proposals |
| [docs/BUGS.md](docs/BUGS.md) | Correctness bugs found on the way (including ones that affect upstream) |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Targets for production traffic and the plan to reach them |
| [docs/HISTORY.md](docs/HISTORY.md) | Optimisation history, what worked and what didn't |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Numbers, profiles and how they were measured |
| [engine/](engine) | The engine (`engine/src/ds4`) and server (`engine/serve`) |

## Contributing

Open tasks with their issue, whether they need the GPU box, and who has them: [docs/ROADMAP.md#open-tasks](docs/ROADMAP.md#open-tasks). CPU-lane work is testable without GPUs (label `cpu-only`); the maintainer times it on the real box. Rules: [CONTRIBUTING.md](CONTRIBUTING.md).

## Build

```bash
cd engine
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF \
      -DMAYA_GGML_DIR=/path/to/llama.cpp   # commit pinned in engine/setup.py (LLAMA_CPP_COMMIT)
cmake --build build --target maya-ds4
```

Volta (sm_70) needs CUDA 12.x. CI builds `maya-ds4` for sm_70 on every push ([.github/workflows/build.yml](.github/workflows/build.yml)). Running it needs the model files and the packing steps from Project Maya ([engine/docs/maya/README.md](engine/docs/maya/README.md)).

## Status

Production (Dec 20) uses fixed placement, XS2, IQ1x, selective IQ2, the TP2 pipeline, eight shared CUDA graph buckets, persistent shared starts with learned reminders and `iq1_pf` for one-token IQ1_S rows. Main includes additional default-off experiments. Session migration and restore consistency need [further investigation](docs/BUGS.md#greedy-divergence).

## License

MIT, as Project Maya ([LICENSE](LICENSE)). The DeepSeek weights have their own license ([engine/LICENSE.deepseek-v41](engine/LICENSE.deepseek-v41)).
