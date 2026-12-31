<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img src="assets/logo-light.svg" alt="voltaseek" width="310">
</picture>

**DeepSeek V4.1 Flash on two 16 GB Tesla V100s**

A [Project Maya](https://github.com/mw00/project-maya) fork tuned for Volta GPUs and Broadwell Xeons.

[Benchmarks](docs/BENCHMARKS.md) · [Architecture](docs/ARCHITECTURE.md) · [Build](#build) · [Production setup](docs/PRODUCTION.md)

</div>

## Maya vs. Voltaseek

Same [HPE DL380 Gen9](docs/HARDWARE.md), same DeepSeek V4.1 Flash 1214 weights (`UD-IQ1_M`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2026-12-26-production/maya-dark.svg">
  <img src="docs/data/2026-12-26-production/maya-light.svg" width="680" alt="Maya and Voltaseek in tokens per second. Single-user code decode measured 20.4–22.7 and 96.9. Cold prefill measured 171 and 2,004.">
</picture>

[Maya 1.2.17 · Dec 15](docs/HISTORY.md#dec-15-getting-it-running) · [Voltaseek · Dec 26](docs/data/2026-12-26-production/)

These December 2026 measurements used different workloads and routing settings.
The early Maya build already included local CPU optimizations. Voltaseek decoded Python
code in the solo test. The cold prompts were about 3,700 tokens for Maya and 13,280 for Voltaseek.
Both Voltaseek values use the settings production runs.

## Current speed

[W145 scaling tests](docs/data/2026-12-31-w145/) reached 23.3 code and 12.4 reasoning tokens/s per slot at eight concurrent users with ping-pong enabled on the isolated bridge.

[Dec 31 production reference](docs/data/2026-12-31-w143-w144/) on Wave 19.1
(`b2d8131`, 150 W per V100, three slots, 0 MiB Engram, 8 GiB recode).
Output tokens/s **per user**. W144 used short answers capped at 128 tokens.
Solo medians cover two requests each. Concurrent medians cover four groups each,
using the mean slot rate while all requested slots were active.

| | Dec 23 | Dec 25 | Dec 26 | **Dec 31** | Goal |
|---|---:|---:|---:|---:|---:|
| Solo code | 83.5 | 92.3 | 96.9 | **99.4** | 100 |
| Solo reasoning | 57.0 | 61.8 | 69.4 | **68.7** | 100 |
| Two users, each | 44.5 | 45.4 | 46.0 | **46.0** | 45 |
| Three users, each | 31.7 | 37.2 | 36.6 ¹ | **38.9** | 40–50 |

### Earlier measurements through Dec 26

Complete solo edits copy unchanged text and reached 162.1 tok/s on Dec 25. They were not measured in W144.

| New prompt, nothing cached | Read rate | First token |
|---|---:|---:|
| 380–820 tokens | 463 tok/s | 1.28 s |
| 7,020–7,460 tokens | 1,884 tok/s | 3.80 s |
| 13,280 tokens | **2,004 tok/s** (Dec 25: 1,724) | 6.76 s |

**Quality:** 24 of 24 test tasks right with three users at a time. Against exact routing the KL is 0.082 and
the most likely token is the same 91.1 % of the time.

¹ Without one group that waited 12 s for a disk. With it, 33.6.

[Measurements and raw counters](docs/data/2026-12-26-production/) · [Dec 25](docs/data/2026-12-25-wave8/) ·
[Dec 23](docs/data/2026-12-23-wave5/) · [History](docs/HISTORY.md). The columns come from separate test windows with
different answer lengths, so small differences mean little.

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
