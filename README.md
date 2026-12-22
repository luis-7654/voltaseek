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
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2026-12-21-q6k-production/maya-dark.svg">
  <img src="docs/data/2026-12-21-q6k-production/maya-light.svg" width="680" alt="Maya and Voltaseek in tokens per second. Single-user decode measured 20.4–22.7 and 62.7. Cold prefill measured 171 and 1,144.">
</picture>

[Maya 1.2.17 · Dec 15](docs/HISTORY.md#dec-15-getting-it-running) · [Voltaseek · Dec 21 morning](docs/data/2026-12-21-q6k-production/)

These December 2026 measurements used different workloads and routing settings.
The early Maya build already included local CPU optimizations. Voltaseek decoded Python
code in the solo test. The cold prompts were about 3,700 tokens for Maya and 2,510 for Voltaseek.

## Current speed

[Dec 22 production checks](docs/data/2026-12-22-v100-decode/), tokens/s per user.
Solo compares graph replay with direct launches on the same build. Shared
rates divide group throughput by the active users while all are decoding.
The cache comparison ran under variable CPU load and both intervals include zero.

| Workload | Before | Now | Goal |
|---|---:|---:|---:|
| Solo Python | 60.8 | **68.1** | 100 |
| Solo reasoning | 41.5 | **48.0** | 100 |
| Complete solo edits, 2/3 exact in both modes | 132.1 | **143.0** | 100 |
| Two users, mixed, temporary cache off → on | 31.2 | **33.0** | 45 |
| Three users, mixed, temporary cache off → on | 23.2 | **24.1** | 40–50 |

In the earlier single-stream comparison, two users together rose from 66.0
to 74.3 tok/s and three from 76.1 to 82.2. The two comparisons had different
baselines and host loads.

The [adaptive verification results](docs/data/2026-12-21-verify-prefix/) explain how
draft acceptance affected solo speed. The [latest GPU and CPU profile](docs/data/2026-12-21-profile-c/)
covers Python and reasoning with one to three clients.
In the [three-slot test](docs/data/2026-12-21-triple-head/), the slowest
slot reached 15.00–16.52 tok/s across five experimental settings.
No five-second interval reached 40 tok/s on all three slots.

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
