# Architecture

How `maya-ds4` runs DeepSeek-V4.1-Flash on two Tesla V100-PCIE-16GB GPUs and two Broadwell Xeons, and what Voltaseek adds on top of Project Maya. Source paths below are relative to `engine/`.

## Overview

```
Clients (coding agents, chat)
   │  Anthropic /v1/messages · OpenAI /v1/chat/completions
   ▼
Server (Python, serve/)
   - DeepSeek prompt format (ds41_encoding.py), incremental tokenisation (ds_prompt_memo.py)
   - cache-stable prompt normalisation, restore-point hints, reuse check + event log
   - memoized loop guard (MAYA_LOOP_GUARD_MEMO=1, handles tool content_blocks & reminders)
   │  line protocol (GEN / T / DONE …)
   ▼
Engine maya-ds4 (C++/CUDA, src/ds4/)
   - scheduler: 5 concurrent slots × 524,288 context, piecewise interleaved prefill
   - model: 40 layers asymmetric TP2 over GPU0+GPU1 + split-step pipelined CPU lane
   - CUDA VMM demand-paged KV pool + dynamic KV↔expert VRAM lending (ds4_vmm_kv.hpp)
   - DSpark 2-bit drafter + per-slot suffix lookup, exact/FLy verify, sampling
   - 60 GiB NVMe slot cache, async Engram SSD reader + 1 GiB flat cache, live-tune file
```

## Tensor Parallelism & Pipelining

**Asymmetric TP2.** Every main layer is split across both V100s. Expert FFN columns split in blocks of 256 (`DS4_TP_SHARES`): layers 0–19 at 3:6 (GPU0:GPU1), layers 20–39 at 6:3, with drafter blocks placed whole on one GPU (`DS4_DRAFT_SEED_GPU1=1`). Each layer executes two peer all-reduces over host-mapped memory (`ar2_kernel`, FP16 wire via `DS4_AR2_DECODE=2`, folded into `hc_post`) because dual-socket Broadwell refuses PCIe P2P (`TNS`).

**Cross-layer split-step pipelining (`src/ds4/ds4_lane_pipe.hpp`).** Decode steps split into two halves (`A` and `B`) so the CPU lane computes half `A`'s RAM experts concurrently while the GPUs run half `B`'s attention and VRAM experts. Before pipelining, GPU0 waited ~27 ms/step for the CPU lane; after pipelining, exposed GPU wait collapsed to ~2–4 ms ([CEILING.md](CEILING.md)).

## VRAM Management: Fixed Experts, Session Swap & Dynamic VMM Lending

Of ~15,500 routed expert halves per GPU (~140 GB total model), Voltaseek maximizes VRAM hit rates (~89–91% of decode picks in warm traffic) through three layers:

1. **Fixed hot experts (`1,770 / 1,773` per GPU):** Selected by a cost-weighted knapsack profile, with +24 permanent slots reclaimed in Voltaseek Final via `DS4_DRAFT_SEED_GPU1=1`, `DS4_VRAM_SCRATCH=3`, and `DS4_VRAM_ARENA=3`.
2. **Dynamic KV↔expert VMM lending (`src/ds4/ds4_vmm_kv.hpp`, `TLLX_LIVE_vram_vmm_lend=1`):** Each slot's KV buffers reserve contiguous virtual addresses (`cuMemAddressReserve`) backed lazily by a shared `1,536 MiB/GPU` pool of 2 MiB physical pages (`DS4_PAGED_KV_MB=1536`, ~1.27M active tokens). `VmmLendPlanner` monotonically packs **+279 extra hot experts** into idle KV physical pages and immediately pops from the tail via `VmmKvPool::trim()` whenever growing contexts need pages (verified 0 OOM at 105K context).
3. **Live session swapping (`DS4_SESSION_SWAP=1`, `vram_rank=1`, `vram_heat=1`):** Continuously promotes hot conversation experts into VRAM between rounds.
4. **Routing prior (lossy, level "L1"):** `DS4_ROUTE_PRIOR=0.40` slightly favors VRAM-resident experts and `MAYA_DS4_RAM_SKIP_W=0.22` skips very low-weight RAM picks, tempered by three recovery switches (`skip_join=1`, `skip_size=1`, `skip_auto=60`). Measured against exact routing: **KL `0.082` nats/token**, **91.1%** top-1 agreement, and **24/24** / **8/8** on checkable quality suites ([Dec 22 study](data/2026-12-22-routing-loss/), [Dec 26 study](data/2026-12-26-production/#quality)).

## Volta (`sm_70`) GPU Kernels

Hot CUDA kernels are hand-tuned from `cuobjdump`/`nvdisasm` SASS analysis for GV100's 80 SMs, single warp-issue slot per scheduler, FP16 `mma.sync.m8n8k4` Tensor Cores, and `IDP.4A` DP4A pipe (see [V100-GUIDE.md](V100-GUIDE.md)):
- **Repacked `Q6_K_R` (`src/ds4/ds4_q6k_repack.cuh`):** Warp-interleaved planes read weights in 4 coalesced `__ldcs` loads (streaming past L1 so activations stay L1-resident) and 18 integer ops instead of 18 scalar loads and ~80 ops, plus specialized `TAIL` kernels for `K=1280`.
- **Planar VRAM MoE (`src/ds4/ds4_iq_planes.cuh`):** Coalesced `IQ1_S`/`IQ2_*` weight planes with shared-memory LUT replication (bank-conflict-free lookups) and precomputed activation sub-block sums (`gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`).
- **Sparse Attention v2 (`src/ds4/ds4_sparse_v2.cuh`, `sparse_v2=5`):** Single-pass FP16-WMMA Flash-Decoding directly over compressed FP4 KV and FP8 sliding-window ring rows (`direct_ring=1`), fused `finish_vec`, paired splits, and a dedicated `S=1` ring-SWA fast path (`F53`), alongside a DP4A compressed-key indexer with query-quant reuse and coalesced block-max.

## Broadwell AVX2 CPU Lane

All non-VRAM experts live as NUMA row-split copies in a persistent **~122 GB tmpfs** (half on Socket 0, half on Socket 1) served by **38 workers pinned 1:1** to local cores (`cpu_numa_fast=1`, `lane_smt=1`, `lane_steal_fix=1`).
- **Gain-planned in-memory recoding (`src/ds4/ds4_recode_plan.hpp`, `MAYA_DS4_Q4X_GB=11`):** Pre-recodes the highest-value `(layer, expert, gate+up vs. down)` matrices into AVX2-friendly `q3x_iq1x` formats ranked by measured Broadwell `ns_saved / byte` (`q4x-gain-broadwell.csv`).
- **Broadwell AVX2 kernels (`src/ds4/ds4_iq_cpu.cpp`, PR #100):** Compact **74-B `BlockIq1x`** (2-bit ternary fed directly to `vpsignb`, bit-exact to `ggml_vec_dot_iq1_s_q8_K`), `q3x` `lut1` across `NT=1..8`, 2-row fused `gate+up`/`down`, pure-FP broadcasts for `NT<=2`, zero-repack epoch cache, lock-free `Pool`, and bit-exact AVX2 SwiGLU (`lane_swiglu_avx2=1`, 0 deviations across 203M floats).

## Prompt Path (Prefill) & Engram I/O

- **3-tier hybrid prefill:** Prompts read in chunks up to 8,704 rows (`DS4_PREFILL_ONLINE=1`). VRAM experts run directly on GPU; heavy RAM experts stream over PCIe into ring slots with ahead-of-time prefetch (`flow_spec`) and switch to cuBLAS FP16 GEMMs at ≥64 rows (`DS4_FAT_ROWS`); thin RAM experts (≤10 rows, `DS4_FLOW_CPU_MAX_TOKS`) run concurrently on the CPU lane with sparse row transfers (`DS4_W4_SUM_ROWS=1`) and bit-exact VRAM compute-ahead (`DS4_VA_MB`).
- **YOCO (`MAYA_DS4_YOCO_TP`):** On long prompts, layers 20–39 compute only the last ~128 rows in full (~3× speedup, reaching **2,035 tok/s** at 13.3K and **2,211 tok/s** at 105K cold prefill).
- **Engram async I/O (`src/ds4/ds4_engram_io.hpp`):** The ~161 GB `Q6_K` n-gram tables live on SSD. Because lookups depend only on token IDs, background reader threads prefetch rows per draft stage behind earlier layers, fronted by a 1 GiB flat open-addressed RAM cache (`DS4_ENGRAM_CACHE_MB=1024`, ~99.5% hit rate, `engram_cut=0`/`row=1`/`first=1`/`pp_cache=1`).

## Speculative Decoding & Concurrency

- **2-bit DSpark drafter (`dspark-xs2`) + persistent `draft_preconf_cache`:** Proposes multi-token blocks verified across all active slots in one pass (`verify_multi=1`, `verify_head=1`, `DS4_VERIFY_MULTI_QCAL=1`).
- **Per-slot prompt suffix lookup (`DS4_LOOKUP_THINK=1`, `verify_suffix=1`):** Reuses n-grams from the conversation's own history during both code edits and reasoning.
- **Verification (`src/ds4/ds4_fly.hpp`):** Exact rejection sampling by default; production enables structure-protected `FLy` lookahead (`MAYA_DS4_FLY_WINDOW=1`, `DS4_FLY_PROTECT`), never substituting control, `<think>`, or DSML tool tags.
- **Five concurrent slots (`--parallel 5`):** Active conversations share decode steps, while incoming prompts are read piecewise (`MAYA_DS4_READ_SHARE`) so ongoing streams keep generating between chunks.

## Caching, Reuse & Live Tuning

- **Slot persistence:** Live state stays in paged VRAM; saved conversations spill to host RAM and a **60 GiB NVMe slot cache** (`MAYA_DS4_SLOT_DIR=/nvme-slots`, `MAYA_DS4_SLOT_GB=60`). Slot identity includes shard metadata and prefix epoch (`F60` fix), while excluding `max_context` so slot-limit changes preserve cached sessions.
- **Restore points & incremental memo:** Checkpoints (`ck[0]`, `ck[1]`, `ck[2]`) plus server-suggested `shared`/`marks`/`tail` restore points (`DS4_RESTORE_NEAR=4096`, `DS4_LADDER=8192`) avoid full re-reads; `ds_prompt_memo.py` tokenizes incrementally (193K tokens: 164 → 11 ms) and normalizes billing/effort headers for cache stability.
- **Live tuning (`DS4_LIVE_TUNE`):** Re-read every turn (~2 s); switches in `src/ds4/w15/` can be toggled live without restarting. Optional physical KV page maps and per-slot progress can be exported to tmpfs via `DS4_FLOW_DIR` ([PR #99](https://github.com/luis-7654/voltaseek/pull/99)).
