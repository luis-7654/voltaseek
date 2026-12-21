# Contributing

voltaseek serves real traffic on one box (2× V100 16 GB, 2× Xeon E5-2680 v4, 160 GB DDR4). Contributors usually do not have that box, so work is split by what can be tested where.

## Where to start

Start with the [open tasks](docs/ROADMAP.md#open-tasks). Since Dec 19 the GPU side sets the decode step (attention 44 %, VRAM experts 21 %, routing/combine/TP 29 %; the CPU lane is hidden by the pipeline), so V100 kernel work counts most. The CPU-lane project [#13](docs/CPU-WORK.md) is parked until the GPU side is under ~40 ms a step. Before optimizing anything, measure where the step goes with the GPU step trace (`TLLX_LIVE_gpu_trace`, [BENCHMARKS](docs/BENCHMARKS.md)). Base changes on current main. IQ1 LUT, IQ2 down kernels and split graph replay are already present. Keep new performance work separate from the [two correctness investigations](docs/BUGS.md#greedy-divergence).

- **`cpu-only`**: CPU-lane kernels and tooling (parked for decode, see above). Fully testable without GPUs: the `cpu-lane` CI job builds and runs the `ds4_*` tests (including an AVX2-forced rerun) and uploads the bench binaries as the `ds4-cpu-benches` artifact. The maintainer times that artifact on the box and posts the numbers in the PR.
- **`needs-gpu-box`**: correctness and timing need the real GPUs. Usually done by the maintainer.

Comment on the issue before you start, so two people do not build the same thing.

## Rules for a PR

1. **Behind a switch, off by default.** Read `MAYA_DS4_<NAME>` first, then `DS4_<NAME>`. With the switch unset, behaviour must not change.
2. **Bit-exact unless stated otherwise.** Pair = solo and GPU/CPU parity depend on it. Add or extend a test that compares against the existing path bit for bit. Anything lossy needs a measurement and an explicit decision by the maintainer.
3. **Target Broadwell AVX2.** No AVX-512 on the box. Other paths may exist but are not measured.
4. **CI green** (`server`, `cpu-lane`, `maya-ds4` for sm_70).
5. **Document the switch** and how to measure it in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
6. **Show before and after in the PR body.** Embed a [comparison chart](docs/pr-charts/)
   with units, a source and a short takeaway. Include regressions. Label simulations
   and projections explicitly. When a change has no comparable measurements, show
   the old and new behavior in a diagram or paired screenshots. Update the comparison
   when matched results arrive. This also applies to PRs opened via API or CLI.

## How changes reach production

CI green → merge to `main` (switch off) → A/B on the box (control, candidate, candidate, control, warm) → switch enabled in production only if it wins and the pair-vs-solo check passes → [docs/ROADMAP.md](docs/ROADMAP.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) updated with the numbers.

**Every production change and measurement window gets a report.** Publish raw data and charts
in `docs/data/`, update [benchmarks](docs/BENCHMARKS.md) and [history](docs/HISTORY.md), and
link the latest results from the [README comparison](README.md#maya-vs-voltaseek).
Include only metrics with a recorded Maya baseline in the chart. Put other measurements
and performance targets in the report.

The engine's general contributor notes from Project Maya are in [engine/CONTRIBUTING.md](engine/CONTRIBUTING.md).
