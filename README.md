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
  <source media="(prefers-color-scheme: dark)" srcset="docs/data/2026-12-23-v100-decode-prefill/maya-dark.svg">
  <img src="docs/data/2026-12-23-v100-decode-prefill/maya-light.svg" width="680" alt="Maya and Voltaseek in tokens per second. Single-user code decode measured 20.4–22.7 and 79.8. Cold prefill measured 171 and 1,703.">
</picture>

[Maya 1.2.17 · Dec 15](docs/HISTORY.md#dec-15-getting-it-running) · [Voltaseek · Dec 23 (`w115`)](docs/data/2026-12-23-v100-decode-prefill/)

These December 2026 measurements used different workloads and routing settings.
The early Maya build already included local CPU optimizations. Voltaseek decoded Python
code in the solo test. The cold prompts were about 3,700 tokens for Maya and 13,280 for Voltaseek.
The 1,703 needs `DS4_PP_AR2=2`, which rounds the prompt's all-reduce to FP16 and is **off in production**.
Without it the same prompt was read at 1,521 tokens/s.

## Current speed

Tokens/s per user. The new version is in production since Dec 23, 12:06 UTC.
[Dec 21](docs/data/2026-12-21-expert-exchange/) and [Dec 23](docs/data/2026-12-23-v100-decode-prefill/) come from separate test windows.

| | Dec 21 | Dec 23 | Goal |
|---|---:|---:|---:|
| Solo code | 69.4 | **79.8** | 100 |
| Solo reasoning | 42.4 | **52.6** | 100 |
| Complete solo edits | 142.1 | **148.0** | 100 |
| Two reasoning users | 30.9 | **37.2** | 45 |
| Three users | 23.3 | **29.7** | 40–50 |

The prompts for three users were not the same on both days. Against the same prompts
in the same window, the new version made their rounds 7 % shorter.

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
