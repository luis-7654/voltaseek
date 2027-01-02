<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="voltaseek" width="310">
</picture>

**DeepSeek V4.1 Flash on two 16 GB Tesla V100s**

A [Project Maya](https://github.com/mw00/project-maya) fork tuned for Volta GPUs and Broadwell Xeons.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Build](#build) · [Production setup](docs/PRODUCTION.md)

</div>

## Current speed vs. goal · January 2, 2027

**Voltaseek Final (`final-0415ae99ba67`, PR #100 + PR #101, `cff3d68`) is live**
with five slots × 524,288 context, 38 pinned CPU workers, two V100s at 250 W
each, `UD-IQ1_M-abliterated` weights, `DS4_PAGED_KV_MB=1536`, `MAYA_DS4_Q4X_GB=11`
(`q3x_iq1x` with compact 74-B `BlockIq1x`), `DS4_PREFILL_ONLINE=1`, **+24 fixed
VRAM experts** (`1,770/1,773` via `DS4_DRAFT_SEED_GPU1=1` + `DS4_VRAM_SCRATCH=3`
+ `DS4_VRAM_ARENA=3`), and **+279 dynamic VRAM experts** via the lossless VMM
KV↔expert lending pool (`TLLX_LIVE_vram_vmm_lend=1`, zero-OOM live reclaim at
105K context). The [final benchmark window](docs/data/2027-01-02-voltaseek-final/)
compared against the warm live production baseline (`flow-2766eba3c8e9` on the
same abliterated weights) in the same drained window:

| Output tokens/s per user (5 slots × 512K) | Previous Prod (`A0` warm) | Voltaseek Final (`L3`/`L4b` warm) | Gain | Notes |
|---|---:|---:|---:|---|
| Solo · code | 77.0 | **102.7** | **+33.4%** | `64.3 → 47.5 ms/R` (`103.6` in C1) |
| Solo · reasoning | 59.9 | **67.8** | **+13.2%** | `57.3 → 48.4 ms/R`; `vmm_lend=0` drift check reverted to `56.5 ms/R` |
| Two users, each | 43.5 | **49.9** | **+14.7%** | ~100 tok/s aggregate, `9.5%` CPU experts |
| Three users, each | 31.1 | **39.0** | **+25.4%** | ~117 tok/s aggregate, `63.3 ms/R` (50/50 CPU/GPU sweet spot) |
| Four users, each | 28.0 | **31.2** | **+11.4%** | ~125 tok/s aggregate, `112.8 ms/R` |
| Five users, each | 23.2 | **26.9** | **+15.9%** | ~135 tok/s aggregate, `135.3 ms/R` (`126.7 ms/R` with higher recode) |
| 105K context · code decode | 85.2 | **98.1** | **+15.1%** | Live VMM KV reclaim verified (0 OOM) |
| 105K context · reasoning decode | 47.5 | **60.6** | **+27.6%** | `70.9 → 58.7 ms/R`, 234–255 extra VRAM experts remain live at 105K |

Checkable quality tasks scored **8/8** (0 truncated, `B0`; previous prod `A0`
scored 7/8 with 1 truncation). Experimental features that showed regressions or
poor energy trade-offs (`MAYA_DS4_Q4X_INPLACE` disk-backed prefill penalty,
`MAYA_DS4_DECODE_FIRST` +49% total server time, `lane_l3_pf`, `index_tp2` at
105K, `vram_room=2` on 4U–5U) were measured honestly and left disabled in
production.

### Wave 21 tuned (eight slots) · January 1, 2027

**Wave 21 (tuned) is live** with eight slots, 38 CPU workers, two V100s at 150 W
each, `DS4_PAGED_KV_MB=1024`, `DS4_ENGRAM_CACHE_MB=1024`, `q3x_iq1x` gain-planned
recoding (`q4x-gain-broadwell.csv`), and seven verified bit-exact live switches
(`q3xgpu`). The [tuning deployment check](docs/data/2027-01-01-eight-slots-tuned/)
used synthetic requests through the local bridge on the production machine.

| Output tokens/s per user | Wave 20 | Wave 21 untuned (`before-live`) | Wave 21 tuned (confirmation) | Wave 21 tuned (all 4 runs) | Goal |
|---|---:|---:|---:|---:|---:|
| Eight users · code | 17.41 | 16.75 | **20.25** | **21.07** | 32 |
| Eight users · reasoning | 11.53 | 12.21 | **13.12** | **13.21** | 32 |
| Solo · code | 66.23 | 85.45 | **111.56** | **103.16** | 100 |
| Solo · reasoning | 61.80 | 60.11 | **73.25** | **74.00** | 100 |

Eight-user rates count only rounds with all eight slots decoding. Confirmation
averages two groups per workload; the "all 4 runs" column adds the two mirrored
ABAB passes of the winning `q3xgpu` bundle (and three solo runs per category).
Compared to the same-window untuned Wave 21 baseline, full-occupancy round time
fell from 285.5 to **231.6 ms** on code (−18.9%) and from 248.5 to **234.4 ms**
on reasoning (−5.7%). In confirmation, the slowest individual slot reached
15.65 tok/s for code and 10.43 for reasoning; one reasoning stream still paused
for 8.53 s. Both eight-user averages remain below the 32 tok/s goal.

[Fixed-routing parity checks](docs/data/2027-01-01-eight-slots-tuned/parity.csv)
matched **8/8 output hashes, 8/8 token sequences, and 8/8 FP32 top-5
log-probability fingerprints** (`base` vs. `q3xgpu` with zero swaps and room
hits). All **8/8** checkable quality tasks passed with zero truncations
(`90.9 tok/s` total across 3 clients). Earlier [initial Wave 21 release data](docs/data/2027-01-01-eight-slots/)
(17.92 / 11.92 tok/s untuned) remains archived separately.

**Wave 21 CPU results.** The [38-worker replay](docs/data/2027-01-01-broadwell/dual/)
on both Xeons took 112.71–114.88 ms per synthetic step with the base settings,
down **19.2–21.8%** from Wave 20. All 48 timed segments across three comparisons
matched by input. This test excludes the GPUs and cannot predict user tokens/s.

## Earlier benchmarks

### Maya vs. Voltaseek · December 2026

Same [HPE DL380 Gen9](docs/HARDWARE.md), same DeepSeek V4.1 Flash 1214 weights (`UD-IQ1_M`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2026-12-26-production/maya-dark.svg">
  <img src="docs/data/2026-12-26-production/maya-light.svg" width="680" alt="Maya and Voltaseek in tokens per second. Single-user code decode measured 20.4–22.7 and 96.9. Cold prefill measured 171 and 2,004.">
</picture>

[Maya 1.2.17 · Dec 15](docs/HISTORY.md#dec-15-getting-it-running) · [Voltaseek · Dec 26](docs/data/2026-12-26-production/)

These December 2026 measurements used different workloads and routing settings.
The early Maya build already included local CPU optimizations. Voltaseek decoded Python
code in the solo test. The cold prompts were about 3,700 tokens for Maya and 13,280 for Voltaseek.
### Single-client power test · Dec 30

The [Wave 19.1 comparison](docs/data/2026-12-30-power150/) used short proxy
requests. Decode averaged 79.67 tok/s at 250 W per card and 78.19 at 150 W.
Cold prefill measured 1,867 and 1,766 tok/s respectively.

### Wave 14 and earlier · Dec 23–29

Output tokens/s **per user** on two Tesla V100s

| Workload | Dec 23 | Dec 25 | Dec 26 | **Dec 29 · W14** | Goal |
|---|---:|---:|---:|---:|---:|
| Solo code | 83.5 | 92.3 | 96.9 | **107.0** | 100 |
| Solo reasoning | 57.0 | 61.8 | 69.4 | **64.9** | 100 |
| Two users, each | 44.5 | 45.4 | 46.0 | **44.3** | 45 |
| Three users, each | 31.7 | 37.2 | 36.6 ¹ | **32.3** | 40–50 |

The [Dec 29 measurements](docs/data/2026-12-29-w138/) use two warmed passes capped at 96 output tokens.
Parallel rates count only rounds with all requested users decoding. Older windows used different answer lengths
and sometimes included partially occupied rounds. The 107.0 tok/s result covers four short code completions.
Long generations can have different rates.

| Cold prompt length | Read rate | Median time to first token | Production sample |
|---|---:|---:|---|
| 372–811 tokens | 398 tok/s | 1.42 s | Dec 29 |
| 7,020–7,460 tokens | 1,884 tok/s | 3.80 s | Dec 26 |
| 13,280 tokens | 2,004 tok/s | 6.76 s | Dec 26 |

**Quality on Dec 26.** Production answered 24 of 24 test tasks correctly. Against exact routing the KL was
0.082 and the most likely token matched 91.1% of the time. The Dec 29 task and edit tests ran on a separate
[experimental W16 setup](docs/data/2026-12-29-w138/#separate-startup-experiment).

¹ Without one group that waited 12 s for a disk. With it, 33.6.

[Dec 29 data](docs/data/2026-12-29-w138/) · [Dec 26](docs/data/2026-12-26-production/) · [Dec 25](docs/data/2026-12-25-wave8/) ·
[Dec 23](docs/data/2026-12-23-wave5/) · [History](docs/HISTORY.md)

## How it works

The quantized model occupies about 140 GB. Each V100 handles part of every layer
and keeps frequently used experts in VRAM. Two Xeon E5-2680 v4 CPUs run the other
experts from system RAM while the GPUs work. A 2-bit DSpark model proposes several
tokens for the main model to verify in one round.

The [Python server](engine/serve/) exposes OpenAI chat completions and Anthropic
messages. The [inference engine](engine/src/ds4/) runs in C++ and CUDA.

## Build

Use CUDA 12.x, GCC 13, CMake and Ninja. Set `MAYA_GGML_DIR` to a llama.cpp checkout
at the revision pinned in [`engine/setup.py`](engine/setup.py) as `LLAMA_CPP_COMMIT`.

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DMAYA_PORTABLE=ON -DMAYA_BUILD_TESTS=OFF \
  -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build --target maya-ds4 -j4
```

To serve the model, prepare the [GGUF pack](engine/tools/ds4/pack_gguf.py) and
[DSpark drafter](engine/tools/ds4/drafter_from_gguf.py). The [production recipe](docs/PRODUCTION.md#building-the-binary)
includes the compiler flags for Broadwell.

This fork targets `maya-ds4`. The upstream setup menus and guides still mention
the retired GLM/Qwen, Inkling, Hy4 and MiniMax launchers. Use the explicit
DeepSeek build above.

---

[Contributing](CONTRIBUTING.md) · [Roadmap](docs/ROADMAP.md) · [MIT license](LICENSE) · [Notices](NOTICE) · [Model license](engine/LICENSE.deepseek-v41) · [Engine licenses](engine/LICENSES.md)
