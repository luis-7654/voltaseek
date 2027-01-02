# Contributing

voltaseek serves real traffic on one box (2× V100 16 GB, 2× Xeon E5-2680 v4, 160 GB DDR4). Contributors usually do not have that box, so work is split by what can be tested where.

## Where to start

Start with the [open tasks](docs/ROADMAP.md#open-tasks) and the [SM70/CUBIN audit](docs/OFFENE-FUNDE.md). Both the Volta GPU path and the Broadwell AVX2 CPU lane matter under `5 × 512K` multi-user traffic (solo and 2U sit near a 50/50 GPU/CPU balance, while 4U–5U are CPU-lane-heavy). Before optimizing anything, measure where rounds spend time using the engine counters and GPU step trace (`TLLX_LIVE_gpu_trace`, [BENCHMARKS](docs/BENCHMARKS.md)). Base all changes on current `main`.

- **`cpu-only`**: Broadwell AVX2 CPU-lane kernels, recode planners, VMM page-pool logic, and server/cache tooling. Fully testable without GPUs: the `cpu-lane` CI job builds and runs `ds4_*` tests (including an AVX2-forced rerun) and uploads bench binaries.
- **`needs-gpu-box`**: `sm_70` CUDA kernel parity and live timing on the dual-V100 host. Usually measured by the maintainer in a drained [measurement window](docs/WINDOW.md).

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
