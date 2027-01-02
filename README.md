<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="voltaseek" width="310">
</picture>

**DeepSeek V4.1 Flash on two 16 GB Tesla V100s**

A [Project Maya](https://github.com/mw00/project-maya) fork tuned for Volta GPUs (`sm_70`) and dual Broadwell Xeons.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Production setup](docs/PRODUCTION.md) · [Hardware](docs/HARDWARE.md) · [Build](#build)

</div>

## Maya vs. Voltaseek

Same [HPE ProLiant DL380 Gen9](docs/HARDWARE.md) (`2× Tesla V100-PCIE-16GB`, `2× Xeon E5-2680 v4`, 160 GB DDR4-2133), same DeepSeek V4.1 Flash 1214 quantization (`UD-IQ1_M` / `UD-IQ1_M-abliterated`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2027-01-02-voltaseek-final/maya-dark.svg">
  <img src="docs/data/2027-01-02-voltaseek-final/maya-light.svg" width="680" alt="Maya 1.2.17 and Voltaseek Final in tokens per second. Single-user code decode measured 20.4–22.7 and 102.7. Cold prefill measured 171 and 2,035.">
</picture>

[Maya 1.2.17 · Dec 15](docs/HISTORY.md#dec-15-getting-it-running) · [Voltaseek Final · Jan 2, 2027](docs/data/2027-01-02-voltaseek-final/)

> The Dec 15 Maya baseline already included early local Broadwell CPU tweaks and ran a serial GPU split with a BF16 drafter on ~3.7K cold prompts. Voltaseek Final runs TP2, cross-layer pipelining, 2-bit DSpark, L1 VRAM-biased routing (`KL 0.082`), Broadwell AVX2 recoding, and dynamic VMM KV↔expert lending on 13.3K cold prompts (`2,211 tok/s` at 105K).

## Current production speed · January 2, 2027

**Voltaseek Final (`final-0415ae99ba67`, [PR #100](https://github.com/luis-7654/voltaseek/pull/100) + [PR #101](https://github.com/luis-7654/voltaseek/pull/101), `cff3d68`) is live** with **5 slots × 524,288 context**, 38 pinned Broadwell CPU workers, two V100s at 250 W each (1,053 MHz HBM2), `UD-IQ1_M-abliterated` weights, `DS4_PAGED_KV_MB=1536`, 60 GiB NVMe prompt cache, `MAYA_DS4_Q4X_GB=11` (`q3x_iq1x` with compact 74-B `BlockIq1x`), `DS4_PREFILL_ONLINE=1`, **1,770/1,773 fixed VRAM experts** (+24 via `DS4_DRAFT_SEED_GPU1=1`, `DS4_VRAM_SCRATCH=3`, `DS4_VRAM_ARENA=3`), and **+279 dynamic VRAM experts** via the lossless CUDA VMM KV↔expert lending pool (`TLLX_LIVE_vram_vmm_lend=1`, zero-OOM live reclaim verified at 105K context).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2027-01-02-voltaseek-final/comparison-dark.png">
  <img src="docs/data/2027-01-02-voltaseek-final/comparison-light.png" width="680" alt="Voltaseek Final vs. previous production A0 on 5x512K: solo code 77.0 to 102.7 tok/s (+33.4%), solo reasoning 59.9 to 67.8 (+13.2%), two users 43.5 to 49.9 each (+14.7%), three users 31.1 to 39.0 each (+25.4%), four users 28.0 to 31.2 each (+11.4%), five users 23.2 to 26.9 each (+15.9%), 105K code 85.2 to 98.1 (+15.1%), 105K reasoning 47.5 to 60.6 (+27.6%).">
</picture>

Measured in the same drained `5 × 512K` [benchmark window](docs/data/2027-01-02-voltaseek-final/) against the warm live production baseline (`A0`, `flow-2766eba3c8e9` on the same abliterated weights):

### Decode (5 slots × 512K, warm)

| Workload | Previous prod (`A0`) | Voltaseek Final (`L3`/`L4b`) | Gain | Notes |
|---|---:|---:|---:|---|
| Solo · code | 77.0 tok/s | **102.7 tok/s** | **+33.4%** | `64.3 → 47.5 ms/R` (`103.6` with higher recode) |
| Solo · reasoning | 59.9 tok/s | **67.8 tok/s** | **+13.2%** | `57.3 → 48.4 ms/R`; `vmm_lend=0` drift check reverted to `56.5 ms/R` |
| Two users, each | 43.5 tok/s | **49.9 tok/s** | **+14.7%** | ~100 tok/s aggregate, `47.9 ms/R`, `9.5%` CPU experts |
| Three users, each | 31.1 tok/s | **39.0 tok/s** | **+25.4%** | ~117 tok/s aggregate, `63.3 ms/R` |
| Four users, each | 28.0 tok/s | **31.2 tok/s** | **+11.4%** | ~125 tok/s aggregate, `112.8 ms/R` |
| Five users, each | 23.2 tok/s | **26.9 tok/s** | **+15.9%** | ~135 tok/s aggregate, `135.3 ms/R` |
| 105K context · code decode | 85.2 tok/s | **98.1 tok/s** | **+15.1%** | `62.2 ms/R`, live VMM KV reclaim verified (0 OOM) |
| 105K context · reasoning decode | 47.5 tok/s | **60.6 tok/s** | **+27.6%** | `70.9 → 58.7 ms/R`, 234–255 extra VRAM experts stay live at 105K |

### Prefill & quality

| Metric | Previous prod (`A0`) | Voltaseek Final | Notes |
|---|---:|---:|---|
| Cold prefill · 13.3K tokens (`lang`) | 1,927 tok/s | **2,035 tok/s** | `6.89 s → 6.52 s` mean (`B0`) |
| Cold prefill · 105K tokens (`kalt100`) | 2,199 tok/s | **2,211 tok/s** | `47.4 s`, live VMM KV reclaim, 0 OOM (`L3`) |
| Warm 105K prefix reuse (33 new tokens) | `864 ms` TTFT | **`734 ms` TTFT** | `406 ms` engine read (`L3`) |
| Checkable quality suite (8 tasks, 3 clients) | 7/8 (1 truncated) | **8/8 (0 truncated)** | `89.2 tok/s` aggregate (`B0`) |
| Routing divergence vs. exact routing | `KL 0.082` | **`KL 0.082`** | `91.1%` top-1 match (L1 unchanged; [Dec 26 study](docs/data/2026-12-26-production/#quality)) |

Experimental features that regressed real workloads or energy efficiency (`MAYA_DS4_Q4X_INPLACE` disk-backed prefill drop, `MAYA_DS4_DECODE_FIRST` +49% total server time, `lane_l3_pf`, `index_tp2` at 105K, `vram_room=2` on 4U–5U) were measured honestly and left disabled in production.

## Milestone progression

All measurements on the same dual-V100 / dual-Broadwell server. Early windows differed in slot layout, power cap, and prompt sets; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/HISTORY.md](docs/HISTORY.md) for full counters and methodology.

| Milestone | Layout / Power | Solo code | Solo reasoning | 2 users (each) | Full-slot (each) | Cold 13.3K prefill | Data |
|---|---|---:|---:|---:|---:|---:|---|
| Maya 1.2.17 (`opt3`, Dec 15) | Serial split, 250 W | 20.4–22.7 | — | — | — | 171 *(3.7K)* | [History](docs/HISTORY.md#dec-15-getting-it-running) |
| Wave 5 (Dec 23) | 3 × 262K, 250 W | 83.5 | 57.0 | 44.5 | 31.7 *(3U)* | 1,762 | [Wave 5](docs/data/2026-12-23-wave5/) |
| Wave 14 (Dec 26) | 3 × 262K, 250 W | 96.9 | 69.4 | 46.0 | 36.6 *(3U)* | 2,004 | [Dec 26](docs/data/2026-12-26-production/) |
| Wave 21 tuned (Jan 1) | 8 × 262K, 150 W | 111.6 | 73.3 | — | 20.3 *(8U)* | — | [8×262K](docs/data/2027-01-01-eight-slots-tuned/) |
| Five slots + NVMe (Jan 1, cold) | 5 × 512K, 250 W | 78.8 | 60.1 | — | 27.5 *(5U)* | — | [5×512K](docs/data/2027-01-01-five-slots-512k/) |
| **Voltaseek Final (Jan 2, warm)** | **5 × 512K, 250 W** | **102.7** | **67.8** | **49.9** | **26.9 *(5U)*** | **2,035** | [Final](docs/data/2027-01-02-voltaseek-final/) |

## How it works

The quantized DeepSeek-V4.1-Flash weights occupy ~140 GB (plus ~161 GB of Engram n-gram tables on SSD) on a machine with 32 GB total VRAM and 160 GB DDR4-2133:

- **Asymmetric TP2 + split-step pipelining:** Every layer splits tensor-parallel across both V100s with kernel-initiated zero-copy FP16 all-reduces over host memory (no PCIe P2P). Decode steps split into two halves so the CPU lane computes one half's RAM experts while the GPUs run the other half's attention and VRAM experts.
- **Dynamic CUDA VMM KV↔expert lending:** Paged KV (`DS4_PAGED_KV_MB=1536`) backs contiguous virtual pointers with 2 MiB physical pages. Unused KV pages are lent dynamically to hold **+279 extra hot experts** in VRAM (`TLLX_LIVE_vram_vmm_lend=1`) and reclaimed instantaneously as contexts grow to 512K.
- **Broadwell AVX2 CPU lane + gain-planned recoding:** All RAM experts live NUMA-split across both sockets in a persistent tmpfs. An 11 GiB RAM pool pre-recodes the highest-value matrices into compact AVX2-native formats (`q3x_iq1x` with 74-B `BlockIq1x`) ranked by measured Broadwell `ns_saved / byte`.
- **Volta (`sm_70`) SASS-tuned CUDA kernels:** Warp-interleaved repacked `Q6_K_R`, planar bank-conflict-free `IQ1`/`IQ2` VRAM MoE kernels, and single-pass FP16-WMMA Flash-Decoding sparse attention (`sparse_v2=5`) with direct FP8 ring reads.
- **Speculative decoding + hybrid prefill:** A 2-bit `dspark-xs2` drafter plus per-slot suffix lookup verifies multiple tokens per round across all active slots. Long prompts use YOCO (`MAYA_DS4_YOCO_TP`), 3-tier VRAM/PCIe/CPU expert dispatch, async off-critical-path Engram I/O with a 1 GiB flat cache, incremental tokenization, and a 60 GiB NVMe slot cache.
- **Measured L1 routing:** Slight VRAM routing bias (`DS4_ROUTE_PRIOR=0.40`) and guarded light-RAM-expert skipping (`MAYA_DS4_RAM_SKIP_W=0.22` with `skip_join`/`skip_size`/`skip_auto`) plus structure-protected `FLy` verification cut CPU expert share from ~72% to ~10–15% at `KL 0.082`.

The [Python server](engine/serve/) exposes OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`. The [inference engine](engine/src/ds4/) runs in C++ and CUDA.

## Build

Use CUDA 12.9, GCC 13, CMake, and Ninja. Set `MAYA_GGML_DIR` to a `llama.cpp` checkout at the revision pinned in [`engine/setup.py`](engine/setup.py) (`LLAMA_CPP_COMMIT`).

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DMAYA_PORTABLE=ON -DMAYA_BUILD_TESTS=OFF \
  -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build --target maya-ds4 -j4
```

To serve the model, prepare the [GGUF pack](engine/tools/ds4/pack_gguf.py) and [DSpark drafter](engine/tools/ds4/drafter_from_gguf.py). The [production recipe](docs/PRODUCTION.md#building-the-binary) adds `-march=broadwell -mtune=broadwell` for the target host and documents the CI build checks.

This fork targets `maya-ds4`. Upstream launchers for retired GLM/Qwen, Inkling, Hy4, and MiniMax models remain in `engine/` only for reference; use the explicit `maya-ds4` build above.

## Documentation

- [docs/PRODUCTION.md](docs/PRODUCTION.md) — Current live `final-0415ae99ba67` deployment, env/live-tune flags, build recipe
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Complete benchmark archive and measurement reports
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Engine, TP2 pipeline, VMM pool, CPU lane, prefill, and server design
- [docs/HARDWARE.md](docs/HARDWARE.md) — DL380 Gen9 topology, dual-V100 / dual-Broadwell specs, memory layout
- [docs/HISTORY.md](docs/HISTORY.md) — Chronological engineering and rollout log (Dec 2026 – Jan 2027)
- [docs/ROADMAP.md](docs/ROADMAP.md) — Targets, completed milestones, and open work
- [docs/BUGS.md](docs/BUGS.md) — Correctness, stability, and cache bugs found and fixed
- [docs/WINDOW.md](docs/WINDOW.md) — Production measurement window & rollout protocol
- [docs/V100-GUIDE.md](docs/V100-GUIDE.md) — Volta (`sm_70`) microarchitecture, SASS, and roofline guide
- [docs/OFFENE-FUNDE.md](docs/OFFENE-FUNDE.md) — 21-audit SM70/CUBIN/concurrency forensics (`F01–F76`) and resolution status

---

[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Notices](NOTICE) · [Model license](engine/LICENSE.deepseek-v41) · [Engine licenses](engine/LICENSES.md)
