# Broadwell CPU lane with shared Q3x activation packing

With the same benchmark and Wave 20 base settings, [6697263](https://github.com/luis-7654/voltaseek/commit/6697263b90498dff93b03a0c5149bc5bada96779)
cut CPU time per step by **28.4–29.8%** across three synthetic sequences.
The longest sequence took 533.0 ms per step, down from 759.0 ms. That is
1.42 times as many CPU steps per second on four workers. Measuring user
tokens/s requires a separate run with the actual worker pool and GPUs.

## Matched comparisons

The [eight-slot profile](../ds4_8slot_40L.txt) covers 40 layers. Four
workers ran on one socket of a Xeon E5-2680 v4 with seven experts per
format pair, 355.7 MiB of raw weights and a 246 MiB recode cap. For the
four rows below, the two binaries use the same benchmark from fda72c1.
The control uses Wave 20's three kernel files at cfaf707. The candidate
uses 6697263. See the [settings](../README.md#results) for base and gain.

| Run | Settings on both | Seed | Steps per segment | Wave 20 ms/step | Candidate ms/step | Change |
|---|---|---:|---:|---:|---:|---:|
| equal-1 | base | 1 | 2 | 761.9 | 545.3 | −28.4% |
| equal-29 | base | 29 | 2 | 779.3 | 547.5 | −29.7% |
| longer-53 | base | 53 | 8 | 759.0 | 533.0 | −29.8% |
| equalgain-1 | gain | 1 | 2 | 654.5 | 474.0 | −27.6% |

Each row uses four fresh processes in A B B A order. Each process warms
up for at least 0.1 s and records four segments. Divide wall time by steps
per segment and take the median of eight values per arm. This includes
output hashing and excludes building the recode cache. The long sequence
has 320 CPU calls, 3,537 expert entries and 10,720 token assignments per
segment. Repeating a sequence measures timing variation on those inputs.

The base path prefetches two rows ahead and packs each band of up to
four tokens once for gate and up. Normally it applies weight signs to
the activation. If any signed byte is −128, it applies the signs to the
weights instead, since negating −128 in a signed byte would wrap. This
preserves the full input range in the base path. The Q3x cache still
uses [106 bytes per 256 weights](../followup/).

## Isolating the last change

Both arms use the new replay counters. A uses the [preceding kernels](../followup/)
with the dispatch reporting helper backported. B adds prefetch and shared
packing. Both use the base settings.

| Run | A ms/step | B ms/step | Change |
|---|---:|---:|---:|
| paired9-1 | 609.1 | 548.4 | −10.0% |
| paired9-29 | 614.6 | 547.7 | −10.9% |

## Settings and limits

These are separate experiments. The first five compare the original Wave 20
control to 6697263 with its updated counters. The last three use 6697263
for both arms. Only `peaktuned` changes the code and the cache policy together.

| Run | A → B | A ms/step | B ms/step | Change |
|---|---|---:|---:|---:|
| peak-1 | base → base | 756.3 | 545.2 | −27.9% |
| peak-29 | base → base | 768.6 | 547.2 | −28.8% |
| peakprof-29 | prof → prof | 713.6 | 513.3 | −28.1% |
| peakgain-1 | gain → gain | 653.3 | 474.0 | −27.4% |
| peaktuned-1 | base → gain | 758.2 | 473.4 | −37.6% |
| bound246-1 | gain, automatic jobs → 192 gate/up and 256 down rows | 473.4 | 464.1 | −2.0% |
| bound550-1 | gain, fixed 192/256 jobs, 246 → 550 MiB | 467.0 | 428.3 | −8.3% |
| noise97-97 | same gain binary and options on both sides | 465.40 | 465.39 | <0.01% |

The larger cache fits all 84 eligible roles (546.9 MiB) in this small
synthetic pool. No production cache, switch or job size changed. The
identical-binary run checks the procedure on one seed. It cannot establish
a general noise floor for small changes.

[Logical work](work.csv) for seed 1 covers 120,960,000 blocks across two
steps. One block contains 256 weights. The new `--check` counters separate
gate/up and down by type, recode kind and tokens per expert. They count
each selected matrix once per entry. A step accounts for 3.850 GB raw,
5.141 GB at base, 5.351 GB at gain and 5.956 GB with the full pool recoded.
The fastest run processed about 13.9 GB/s of logical weights.

A separate [read loop](reads.cpp) on those four workers streamed 128 MiB
per pass with first-touch placement, three warm-ups and 15 measured passes.
The [three process medians](reads.csv) were 33.64, 34.02 and 32.19 GB/s.
The loop measures sequential reads. Logical weight bytes omit cache hits,
repeated passes, packing and other traffic. Dividing the two rates would
give neither hardware utilization nor an achievable speedup. These tests
do not establish a physical limit.

## Validation

- [224 timed segments](segments.csv) matched by seed and step count across
  every comparison. The raw `--check` controls matched, including seed 53
  (`f8e6f6814ed05666`). [Per-process phases](phases.csv) use the benchmark's
  individual step statistics. Their medians need not sum to the segment median.
- A separate two-part `--act-local --check` matched raw execution
  (`fb8158503ba9dddf`). The container denied NUMA memory binding. Only
  the one-socket runs supply timing data.
- The Broadwell-targeted build passed all 151 DS4 CPU tests on the build
  machine. The portable build passed 29 focused tests, including forced
  AVX2 coverage. The updated dispatch tests check priority over IQ2_FAST,
  weight byte counts, block totals and token-weighted totals. The Q3x test
  puts −128 in the final chunk and checks the exact result against twice
  the ggml dot for −64.
- The [original SMT load guard](../README.md#checks-and-data) applied to
  the timing runs. This test excludes both V100s, production traffic, the
  full 38-worker pool and dynamic cache replacement.

## Reproduce

Use the [original build recipe](../README.md#reproduce) for the control,
including GCC 15.3 and the pinned ggml. Use the same flags for three more
trees, named `new`, `matched` and `prior`. For `new`, use 6697263. For
`matched`, use 6697263 with `engine/tests/ds4_lane_replay.hpp` from fda72c1.
For `prior`, use 6697263 with only the Q3x changes in ds4_iq_cpu.cpp reverted
to 0e73b33. To prepare the latter two from the repository root, run

```bash
for version in new matched prior; do
    mkdir "$tmp/$version"
    git archive 6697263 engine | tar -xf - -C "$tmp/$version"
done
git archive fda72c1 engine/tests/ds4_lane_replay.hpp | tar -xf - -C "$tmp/matched"
python3 - "$tmp/prior/engine/src/ds4/ds4_iq_cpu.cpp" <<'PY'
from pathlib import Path
import subprocess, sys
dst = Path(sys.argv[1])
new = dst.read_text()
old = subprocess.check_output(["git", "show", "0e73b33:engine/src/ds4/ds4_iq_cpu.cpp"], text=True)
# Keep the new dispatch helper and use the old Q3x implementation and caller.
start, stop = "static void lane_swiglu(", "void iq_cpu_q3x_gate_up("
dst.write_text(old[:old.index(start)] + new[new.index(start):new.index(stop)] + old[old.index(stop):])
PY
```

Build each tree with the same CMake loop as the control, setting
`-DCMAKE_C_FLAGS="-march=broadwell -mtune=broadwell"` for C as well.
Run the binaries on four idle physical cores on one socket.

```bash
data=docs/data/2027-01-01-broadwell
bash "$data/replay.sh" "$tmp/build-control/ds4_lane_bench" \
    "$tmp/build-new/ds4_lane_bench" "$tmp/results" --limits \
    "$tmp/build-matched/ds4_lane_bench" "$tmp/build-prior/ds4_lane_bench"
python3 "$data/limits/summary.py" "$tmp/results"
```

Run [summary.py](summary.py) without arguments to recalculate the published
table. To reproduce the streaming reference, compile on a build machine with
`g++ -std=c++20 -O3 -march=broadwell -mtune=broadwell -pthread reads.cpp -o reads`
and run `./reads 37 38 39 40` three times on the measurement machine, replacing
the CPU numbers with the same four idle CPUs used for the replay.
