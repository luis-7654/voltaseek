# How fast can this hardware go?

> **Status (Jan 2, 2027 · Voltaseek Final):** This page preserves the original Dec 17 back-of-the-envelope analysis that set the initial 75–90 tok/s (stretch 100 tok/s) goal. With TP2 pipelining, SASS-tuned SM70 kernels, Broadwell AVX2 recoding ([PR #100](https://github.com/luis-7654/voltaseek/pull/100)), dynamic CUDA VMM KV↔expert lending ([PR #101](https://github.com/luis-7654/voltaseek/pull/101)), and L1 routing, live production reached **47.5 ms/round and 102.7 tok/s** solo code (**~135 tok/s** aggregate across 5 × 512K slots; see [Voltaseek Final benchmarks](data/2027-01-02-voltaseek-final/)).

> **Correction (Dec 19, 2026).** This page describes the state before the decode pipeline (Dec 17). The pipeline went
> live that evening and hides the CPU lane behind the GPU work. A GPU step trace on production (Dec 19) shows the GPUs
> waiting for the lane only 2–4 ms of an 84 ms step; attention (44 %), VRAM experts (21 %) and routing/combine/TP
> (29 %) set the step. The statement "the CPU lane is the bottleneck today" below is outdated. The current order of
> the stages is in the [roadmap](ROADMAP.md#decode-where-the-speed-has-to-come-from).

Back-of-the-envelope limits for single-user decode, from live engine counters and datasheets. These are calculations, not measurements (Dec 17, 2026).

## Dec 17 baseline per decode step

| Quantity | Value |
|---|---|
| Step time | ~62–70 ms |
| Tokens per step | ~2.7 (≈ 43 tok/s × 0.0626 s) |
| Routed expert calls per step | ~1,044, of which ~118 (11 %) on the CPU |
| CPU lane per step | ~21–25 ms |
| GPU0 | ~28 ms compute, **~27 ms waiting for the CPU lane** |
| GPU1 | ~27 ms compute, **~28 ms waiting at the all-reduce** |
| Drafter | ~4–5 ms |

## Lower bounds of the parts, per step

| Part | Calculation | Lower bound |
|---|---|---|
| GPU memory | per GPU ~4.4 GB dense weights + ~3 GB expert halves at 1,078 GB/s (HBM at 1053 MHz) | ~7 ms |
| CPU memory | ~100 distinct RAM experts × 8.6 MB = 0.86 GB, 0.43 GB per socket from local RAM at ~55 GB/s (68 theoretical) | ~8 ms (6.3 theoretical) |
| CPU compute | IQ1_S unpack + dot runs at ~15–18 GB/s of weights per socket on AVX2 (measured offline, #4): 0.43 GB per socket ≈ **~25 ms** | **this is the bottleneck today** |
| CPU↔GPU transfers | ~90 KB each way per layer, 40 layers, PCIe latency ~10–30 µs | ~2 ms |
| All-reduces | 80 per step, ~90 KB each, latency-bound | ~1–2 ms |
| Drafter, sampling, host | | ~2–3 ms |

Today the CPU lane is **bound by IQ unpacking, not by memory**: IQ1_S decodes at ~15–18 GB/s per socket while DDR4 delivers ~55. That matches the ~21–25 ms of lane time per step. The headroom (~3×) needs cheaper-to-decode representations (e.g. `iq1x` ~30 GB/s, `q4x` ~42–50 GB/s) or faster IQ kernels, and recoding costs RAM, which is nearly full.

## Why the physical limit is out of reach

Pure physics gives max(GPU ~7, CPU ~7) + transfers ~3 + rest ~2 ≈ **14 ms per step, ~190 tok/s**. It is not reachable:
1. **No kernel hits 100 % bandwidth.** At ~4 rows per step V100 kernels are latency-bound (50–70 % of HBM in practice), DDR4 gives 75–85 % in practice, and IQ unpacking plus per-layer thread barriers cost more.
2. **The 40 layers are strictly sequential.** Each layer runs routing → CPU input → CPU compute → result back → all-reduce. Within one stream of tokens, the GPU and the CPU lane can only overlap inside a layer, and there the GPU has little of its own expert work to hide the lane behind (see below). Splitting a step into two halves (pipelining) is the way around this, at the cost of a much more complex decode loop.
3. **Fixed latency:** more than 160 synchronisation points per step cost ~3–5 ms regardless of size.
4. **Serial parts:** drafter → verify → sampling depend on each other.

## What already overlaps

The engine already overlaps inside a layer: the GPU publishes the layer's routing, the CPU lane starts, and meanwhile the GPU computes gate/up of its own VRAM experts. It waits for the CPU only right before the expert sum (`src/ds4/ds4_model.cu`, decode path and PCIe lane). Moving the GPU experts' down projection before the wait as well was measured upstream as "no faster". The GPUs still wait ~27 ms per step because the lane needs ~0.55 ms per layer and the GPU's own expert work in that layer is a small fraction of that. An earlier version of this page counted "overlap inside each layer" as a separate step worth ~+6 tok/s. That was wrong: it is already in the engine.

## The steps up (at 2.7 tokens per step)

| Stage | Step time | tok/s |
|---|---|---|
| Today: GPU ~28 + waiting for the lane ~27 + drafter ~4.5 + rest ~2.5 | ~62 ms | ~43 |
| Shorter CPU lane, ~23 → ~12 ms (faster IQ1 kernels incl. a LUT kernel, faster IQ2 down, NUMA-local workers); the wait shrinks one to one | ~51 ms | ~53 |
| Pipelining: two halves per step, the CPU computes one half's experts while the GPU runs the other half; step ≈ GPU ~28 + bubbles ~4 + drafter + rest | ~39 ms | ~69 |
| + GPU work per step ~28 → ~20 ms (fusions, fewer syncs) | ~31 ms | ~87 |
| + better drafting (3.3 instead of 2.7 tokens per step) | ~31 ms | ~100+ |
| Physics (unreachable) | ~14 ms | ~190 |

**Target: 75–90 tok/s for one user, 100 as a stretch.** Split windows can unpack an expert twice. The [Dec 18 measurements](results/2026-12-18/README.md) still fall short of the projected solo rate. First measurement of the [implementation](BENCHMARKS.md#tp2-decode-pipeline) (Dec 17): +27 % for two conversations, +0–17 % for one user, with split windows still running without CUDA graphs.

## Two users

A second conversation adds rows and distinct experts per step on both the CPU and the GPUs. Dense weights are read once per step for both, so total throughput rises as long as the CPU lane keeps up. Today: 55 tok/s total instead of 2 × 42. Two conversations are the natural case for pipelining (each one is a half), so once the lane is shorter and pipelined, 2 × 45 looks plausible (estimate).

## Prefill

On agent turns (cache hit, ~2.6K new tokens) prefill is bound by GPU expert compute (~60 %) and attention (~25 %), not by PCIe (0.4–0.85 s of copy waits per turn). Layers 0–19 split the FFN 3:6 between the GPUs, so GPU1 carries two thirds. Levers: balance, fewer FP16 reconstructions of attention/indexer weights, expert kernels by group size, correct YOCO. A proper ceiling needs a per-GPU, per-layer profile (next test window).
