# Solo verification experiments · 2026-12-21

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="iq1x-dark.png">
  <img width="720" src="iq1x-light.png" alt="One-thread IQ1x gate and up, ns per block. Direct at one token 11.64 to 11.46. Shared packing at two tokens 18.90 to 20.07 and three tokens 24.70 to 27.54. Lower is better.">
</picture>

## Scope

[Recorded run medians and minima](iq1x.log) · [chart input](iq1x.json) ·
[controls and device checks](../../BENCHMARKS.md#solo-decode-experiments-dec-21)

One-thread CPU microbenchmark on a Xeon E5-2680 v4, GCC 13.3, Release
build for Broadwell in the isolated build container. The IQ code and
fixture are from [aeb4e06](https://github.com/luis-7654/voltaseek/commit/aeb4e06).
The fixture generates deterministic synthetic weights and Q8_K activations.
Each job covers 64 rows. A block means 256 weights. The same executable
performs its parity tests before timing each arm.

The per-job width is the number of tokens routed to this expert. It
does not measure client concurrency. At width one, the candidate reads
activations directly. At widths two and three it packs the activations
once for both gate and up. IQ1x prefetch was off. The test did not use
a model, a GPU, the scheduler, NUMA flow, or production requests.

## Reproduce

From the repository root with the Broadwell build configured, choose an
available physical core. The recorded run used CPU 27. The shell sets
the two disjoint switches together so each width sees exactly one change.

```bash
cmake --build build --target ds4_iq1_fast_test
export MAYA_FORCE_AVX2=1 DS4_IQ_AVX2=1 DS4_IQ512=0
for arm in 0 1 1 0 1 0 0 1; do
  echo "arm=$arm"
  MAYA_DS4_IQ1X_DIRECT=$arm MAYA_DS4_IQ1X_PAIR=$arm \
    taskset -c 27 build/ds4_iq1_fast_test --bench --threads 1 --rows 16384 \
    --k 5120 --nts 1,2,3 --fused --kinds iq1x_gate_up --reps 51
done
python3 docs/pr-charts/render.py docs/data/2026-12-21-solo-verify/iq1x.json
```

The chart takes the median of the four reported run medians per arm
and width. Each run uses one warm pass followed by 51 timed passes.
The benchmark reports summary statistics, so individual pass times are
unavailable. The host was shared and compilation overlapped the experiment.
The one-token change (−1.5%) is small relative to run variation. Shared
packing took more time at widths two (+6.2%) and three (+11.5%). Leave
both off pending a controlled replay on the real distribution of jobs.

## CUDA resource check

CUDA 12.9.86, sm_70. `cuobjdump -res-usage` on the triplet benchmark
reported 64 registers per thread for both three-column long-row kernels
and 44 vs 47 for eight-lane Q-B. The staged versions use 20,736 and
4,320 bytes of static shared memory per block respectively. Neither had
local or stack bytes. This check covers compilation and resource usage.
Timing, device parity, graph capture and branch promotion still need the
isolated GPU runs described in the benchmark guide.
