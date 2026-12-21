# Q6_K_R on one Tesla V100 16 GB, Dec 21, 2026

Three synthetic runs on GPU 0 from 07:05:14 to 07:05:34 UTC. The server stayed
idle and kept its allocation. These are isolated projection and weight expansion
times. The [later two-GPU run](../2026-12-21-q6k-production/) covers production
throughput, acceptance, first-token latency and model output.

| Work in the sum | Control µs | Candidate µs | Time saved | Per-run savings |
|---|---:|---:|---:|---:|
| Solo split 3+3, CUDA graph | 208.30 | 189.95 | 8.81% | 8.76–8.80% |
| Pair split 6+6, eager | 341.33 | 245.93 | 27.95% | 27.80–28.23% |
| Balanced triple 6+10, eager | 396.33 | 314.20 | 20.72% | 20.63–20.81% |
| Alternate triple 5+11, eager | 393.77 | 319.57 | 18.84% | 18.71–18.84% |
| Prefill weight expansion, four 1,024-row samples | 118.02 | 54.78 | 53.58% | 53.52–53.57% |

## What was measured

[Source](../../../engine/tests/q6k_paths_bench.cu) at
[749303b](https://github.com/luis-7654/voltaseek/commit/749303b903d00dfbbe806ec2f00bc28ea87eb3a2),
[CI build](https://github.com/luis-7654/voltaseek/actions/runs/50747783071),
CUDA 12.9.1, sm_70. SHA-256 of the executable was
`0b56389e2211a032a6b9e92fc1d8ff51f35c180c8299e310c0423791671f7067`.
Each process used the same synthetic inputs (seed 4711). Each passed a byte
comparison of 4,282,368 FP32 outputs and 21,233,664 FP16 weights. B=3 also
checked each arm's CUDA graph replay against its eager output.

| Shape | K | Output rows per job in decode | Input vectors per column |
|---|---:|---|---:|
| qa_kv | 5120 | 1280 + 512 | 1 shared |
| qb | 1280 | 16384 | 1 |
| oa | 4096 | 4 × 1024 | 4 |
| ob | 4096 | 5120 | 1 |
| engram | 6144 | 4096 (compact) | 1 |

* B=1…16 is the number of input columns in a single call to `gg::mv`. The timing
  includes batched Q8 rounding and sharing, the repacked Q6_K GEMVs and stores.
  The control uses the fast repacked path, one row per warp and no K=1280 tail.
  Above eight columns the control uses its simple kernel. The candidate selects
  `DS4_Q6K_X_PLANES` including its B=12/13 fallback for K other than 1280.
* B=0 marks one call to `iq::f16_rows` on the first 1,024 rows of the first
  matrix of each shape. It compares the existing expansion with `DS4_Q6K_F16_WARP`.
  It excludes GEMM and all other prefill work. Input matrices are reused, so
  these samples include warm-cache effects.
* The four attention shapes above Engram are summed once per split half.
  The examples correspond to five DSpark proposals and the available bonus
  rows. A balanced triple groups the two five-row runs together. A six-row
  run in the middle can give 5+11 with balancing disabled. The probe runs
  each width separately on a single stream. It does not replay the server's
  schedule, mixture of weight formats, strides, TP communication, drafts or
  concurrent requests. Never multiply these sums into a model speedup.
* Engram is reported separately. The 25,600-row case would have violated
  the probe's 300 MiB reserve, so all complete runs used `--compact`.

## Reproduce

Run `python3 report.py` here to check and summarize [run 1](ci01.csv),
[run 2](ci02.csv) and [run 3](ci03.csv), including every width and Engram.
Each process first warmed the GPU for 200 ms. Each shape and width then used
four ABBA rounds. Each position had three untimed calls followed by 12 calls
between CUDA events. One CSV row is the mean in µs for those 12 calls.
`candidate=0` denotes control and `candidate=1` denotes the opt-in dispatch.

The report pools the 24 measurements per arm, shape and width and sums their
medians for the widths in each row. Saved time is 100 × (1 − candidate / control).
The range repeats that calculation separately for each run with eight samples
per median. Pooling before taking medians can give a ratio just outside that
range. The range describes variation across three runs, without a confidence
interval.

To repeat on an idle V100, use the `ds4-q6k-paths-sm70` artifact from the
push workflow or the `ds4_q6k_paths_bench` target in a CUDA build configured
as in [build.yml](../../../.github/workflows/build.yml). From the unpacked artifact
directory run the following for each independent process, changing the filename.

```sh
sha256sum -c ds4_q6k_paths_bench.sha256
chmod +x ds4_q6k_paths_bench
CUDA_VISIBLE_DEVICES=0 ./ds4_q6k_paths_bench --compact > repeat-01.csv
```

## Exploratory data excluded from the table

[The first probe](exploratory/test02.csv) covered B=3,6,10 before trimming address
arithmetic. [The next run](exploratory/test03.csv) stopped before allocating full
Engram. [Screen 1](exploratory/test04.csv) and [screen 2](exploratory/test05.csv)
tested all widths without the final dispatch guard or clock warm-up. O-A was
5–8% slower at B=12 and 13 in both screens. Compact Engram also regressed.
Q-B saved 20–23% at both widths. The final implementation keeps Q-B and falls
back conservatively on the remaining shapes at these two widths.
