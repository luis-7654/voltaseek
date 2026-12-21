# Eight lanes per Q-B row on V100, Dec 21

Offline checks only. The [13 recorded pair steps](../2026-12-21-q6k-production/runs.jsonl)
with `label=candidate-trace` and `rows=6+6` used the existing activation
planes. The median `proj_qb` times were 2.464 ms on the synchronized scale,
9.694 ms on rank 0 and 5.796 ms on rank 1 (fields 0, 2 and 3). The streams
overlap. These numbers locate the work and cannot be added or converted
directly into tokens per second. There are no triple steps in that trace.

## Arithmetic

From the engine directory, with a C++20 compiler and no GPU:

```sh
g++ -std=c++20 -ffp-contract=off -march=broadwell -Isrc/ds4 -Itests -O3 \
    tests/q6k_repack_cpu_test.cpp -o /tmp/q6check
/tmp/q6check
/tmp/q6check --full-qb
```

The short run compared 19,584 QB8 outputs including a partial final block.
The full run compared 16,384 rows × (1 + … + 16) columns × two bias/alpha
settings = 4,456,448 FP32 outputs for each of the current planes and QB8.
Both matched the independent GGUF reference bit for bit. The CPU test
emulates lanes and arithmetic. GPU compilation, memory access and graph
replay need their own checks.

## Compiler experiment

CUDA 12.9.1 on Ubuntu 24.04, targeting sm_70. From the engine directory:

```sh
nvcc -std=c++20 -arch=sm_70 -O3 -DNDEBUG -DDS4_Q6_BENCH \
    '-DMAYA_VERSION="0.1.27"' -Iinclude -Isrc -Isrc/ds4 -Ithird_party/ggml \
    -Wno-deprecated-gpu-targets -Xptxas=-v -c tests/ds4_iq_bench.cu \
    -o /tmp/iq.o 2>/tmp/iq.ptxas
python3 ../docs/data/2026-12-21-qb8/resources.py </tmp/iq.ptxas
```

[All 16 widths](sm70.csv) use the same kernel header as the engine.
The following are registers per thread, with compiler-reported spill
store/load bytes in parentheses. B is the width of one projection call.

| Kernel | B=10 | B=11 |
|---|---:|---:|
| Current planes, one row per warp | 64 (0/0) | 74 (0/0) |
| QB8 prototype, unrolled | 78 (0/0) | 80 (0/0) |
| QB8 unrolled, minimum eight blocks per SM | 64 (20/20) | 64 (20/20) |
| QB8 unrolled, minimum seven blocks per SM | 72 (0/0) | 72 (16/16) |
| QB8 with a loop above eight columns | 62 (0/0) | 61 (0/0) |

The final variant has zero reported spill loads and stores for all 16
widths. The [Volta notes](../../V100-GUIDE.md#a2-on-the-activation-planes-dec-21)
describe the tradeoff. The extra loop control and the cost of the different
weight access pattern remain unmeasured.

## On a free V100

Build the `ds4_q6k_paths_bench` target. Select one idle device and run
`ds4_q6k_paths_bench --qb8 >qb8.csv 2>qb8.log`. Both arms keep activation
planes on. Arm 0 uses one row per warp and arm 1 uses four. `qb` includes
Q8 conversion, while `qb_reused` consumes the same packed bytes directly.
Each width checks eager results against CUDA graph replay and verifies the
launch dimensions and number of kernels. The log includes the compiled
register count, local memory and the runtime occupancy limit for each kernel.

Compare four ABBA rounds per width, taking the median CUDA event time per
arm. Evaluate 3+3 (graph), 6+6, 6+10 and 5+11 (eager) separately for each
input mode. Check actual greedy tokens and logprobs on both ranks before
timing warmed one-, two- and three-client runs as specified in
[BENCHMARKS](../../BENCHMARKS.md#measurements-and-release-checks).
