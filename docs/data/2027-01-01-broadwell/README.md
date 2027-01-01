# Broadwell CPU lane, 1 January 2027

**[Latest results on 38 workers](dual/)** cover both sockets.
The [four-worker results for 6697263](limits/) cover shared Q3x activation
packing. The [second report](followup/) covers the sign layout. The
results below describe the first build, fda72c1.

**The first switch tested here was `lane_q3x=2` on the candidate.** Keeping the Q3x-only
cache and all other base settings fixed, it cut CPU replay time by 27.1%.
Simply changing binaries with that switch off made little difference.

These are offline measurements on a Xeon E5-2680 v4. The [synthetic profile](ds4_8slot_40L.txt)
models eight slots across 40 layers. Each segment replays the same two steps.
Four workers share one socket and a pool of seven experts per format pair
(42 experts, 355.7 MiB of raw weights). Production uses 38 workers across two
sockets, two V100s, and an 8 GiB recode cache. GPU overlap, dynamic cache changes,
speculation and request latency are outside this test. It gives no user tok/s.

## Results

Median wall time in ms per synthetic step. Each row uses separate processes in
A B B A order. Each process warms up for at least 0.1 s, then records four
two-step segments. Divide each segment's `total_ms` by two and take the median
of eight observations per arm. This includes instrumentation and output hashing.
Cache construction and warm-up are excluded. The repeated segments measure
timing variation on a fixed sequence.

| Run prefix | Cache cap | Seed | Wave 20 settings | Candidate settings | Wave 20 ms | Candidate ms | Change |
|---|---:|---:|---|---|---:|---:|---:|
| `asis` | 246 MiB | 1 | base | base | 748.6 | 747.6 | −0.1% |
| `prof` | 246 MiB | 29 | prof | prof | 699.1 | 528.7 | −24.4% |
| `matched` | 246 MiB | 1 | gain | gain | 646.8 | 483.3 | −25.3% |
| `abba-80` | 80 MiB | 1 | base | gain | 705.7 | 533.4 | −24.4% |
| `abba-246` | 246 MiB | 1 | base | gain | 751.3 | 486.3 | −35.3% |

- **base** uses `only_q3x` with the profile-ranked cache. Wide rows, IQ1x
  pairing and prefetch, lane packing and the newer Q3x kernel are off.
- **prof** keeps the same cache policy and enables `rows_wide`, `iq1x_pair`,
  `iq1x_pf`, `lane_pack` and `lane_q3x=2`. IQ1x switches have no recoded IQ1x
  rows to act on here. Mode 2 selects v2 on Wave 20 and v3 on this branch.
- **gain** uses those switches with `q3x_iq1x` and the [same calibration](calibrated.csv)
  on both builds. The planner ranks gate/up and down separately by time saved per byte.
  In the matched run each arm executed 66,424 Q3x and 12,988 IQ1x row jobs per segment.
- Every run uses `--nt-gate`. The two tuned comparisons change both code and
  settings. The byte caps match, while whole matrices leave different amounts
  unused. The larger cap covered 242.2 MiB for base and 245.0 MiB for gain.
  Calibration used four workers on this CPU. Recalibrate before changing the
  deployment's cache policy.

### Isolating switches

These runs alternated A B B A then B A A B within one process, seed 1 and
246 MiB. Medians use four segments per arm. Each row changes one switch.

| Run | Build and settings | Switch | A ms | B ms | Change |
|---|---|---|---:|---:|---:|
| `q3-old` | Wave 20 base | `lane_q3x` 0 → 2 | 754.8 | 709.9 | −5.9% |
| `q3-compare` | Candidate base | `lane_q3x` 0 → 2 | 744.2 | 542.3 | −27.1% |
| `pack-compare` | Candidate gain | `lane_pack` 0 → 1 | 488.5 | 486.6 | −0.4% |

Two additional candidate runs without a paired control measured 518.7 ms
with prof (`same-plan`) and 590.9 ms with wide rows, packing and no recoded
copies (`raw-wide`). Small differences such as the packing result need a
longer run. The percentages above cannot be added.

## Checks and data

[All 112 segments](segments.csv) have matching output hashes within each seed,
including both binaries, all policies and both budget sizes tested with seed 1.

| Seed | Sequence | Output |
|---:|---|---|
| 1 | `9e8ace3c3e8c516e` | `adeb712bb29c7f4c` |
| 29 | `66b019423ed2dd6c` | `4a2c47458f18a39c` |

For seed 1, `--check` also matched the raw control. A separate two-part
`--act-local` check matched its raw output (`fb8158503ba9dddf`).
The container denied NUMA memory binding, so the two-part run supplies no
timing evidence. During timed runs, workers used logical CPUs 37–40. We
waited for mean load on their SMT siblings to drop below 7.5% and restarted
runs if it exceeded 18% in a 250 ms sample. No other workload was stopped.

All 149 DS4 CPU tests passed for the Broadwell build. The portable build
passed 27 targeted tests, including the forced AVX2 replay runs. The
mixed-format test compares packed gate/up and down rows directly against
ggml for one to eight tokens. GPU execution and service throughput remain
untested.

## Reproduce

Use the CPU code at [fda72c1](https://github.com/luis-7654/voltaseek/commit/fda72c1dfb2e8ec3581a33cc165deda43bde1c4e).
Build a second copy with just the three CPU kernel files from Wave 20
(`cfaf707`). This keeps the benchmark harness identical. Set `LLAMA_CPP` to
the absolute path of the llama.cpp checkout pinned in `engine/setup.py`.
The measurement builds used GCC 15.3, CMake Release and Ninja. From the
repository root on a build machine with Broadwell or newer AVX2 support, run

```bash
set -euo pipefail
tmp=$(mktemp -d)
for version in control candidate; do
    mkdir "$tmp/$version"
    git archive fda72c1 engine | tar -xf - -C "$tmp/$version"
done
git archive cfaf707 engine/src/ds4/ds4_iq_cpu.cpp \
    engine/src/kernels/cpu/iq_few.cpp engine/include/maya/kernels/cpu/iq_few.hpp |
    tar -xf - -C "$tmp/control"
for version in control candidate; do
    cmake -S "$tmp/$version/engine" -B "$tmp/build-$version" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-march=broadwell -mtune=broadwell" \
        -DMAYA_ENABLE_CUDA=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON \
        -DMAYA_PORTABLE=ON -DMAYA_GGML_DIR="$LLAMA_CPP"
    cmake --build "$tmp/build-$version" --target ds4_lane_bench -j 4
done
bash docs/data/2027-01-01-broadwell/replay.sh \
    "$tmp/build-control/ds4_lane_bench" "$tmp/build-candidate/ds4_lane_bench" "$tmp/results"
```

[The replay script](replay.sh) includes the complete environment and run order.
Use a quiet socket. It leaves machine-specific SMT monitoring to the operator.
To recalibrate, use the gain environment in that script with
`--gain-calibrate out.csv --threads 4 --mb 96 --reps 7 --iq1s-rows 1 --w15 lane_q3x=2,lane_pack=1,lane_lines=0`.
Run separately with `--only gu:K,dn:K` for K = 2, 6, 7 and 8. Combine the gain
and conversion rows with a single set of parameter rows. The committed table
contains the original measurements so new timings can use exactly the same plan.
