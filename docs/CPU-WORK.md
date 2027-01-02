# Broadwell CPU lane project

> **Shipped in production (Jan 2, 2027 · [PR #100](https://github.com/luis-7654/voltaseek/pull/100) + [PR #101](https://github.com/luis-7654/voltaseek/pull/101)):**
> The Broadwell AVX2 CPU-lane overhaul (`BlockIq1x` 74 B, `q3x` `lut1`, 2-row fused `gate+up`/`down`, bit-exact AVX2 SwiGLU, zero-repack epoch cache, lock-free `Pool`, and gain-planned `MAYA_DS4_Q4X_GB=11`) is merged on `main` and live in [production](PRODUCTION.md). See [Voltaseek Final results](data/2027-01-02-voltaseek-final/).

[January 1 results on both sockets](data/2027-01-01-broadwell/dual/) ·
[Four-worker tests and calibration](data/2027-01-01-broadwell/limits/).
The 38-worker replay covers CPU time only. See [production](PRODUCTION.md) for the deployed configuration.

> **Open again (Dec 23, 2026).** The lane was parked on Dec 19, when GPU traces showed a wait of only 2–4 ms a step. Over
> 544 real one-user requests of Dec 22 a round was 0.37–0.54 ms longer for each ms of lane time (a correlation between
> requests, not an A/B). The lane took 38.7 of 71.9 ms a round there. [Rows for one to four tokens, band cuts and
> counters](data/2026-12-23-cpu-rows/README.md). The brief below is kept as it was.

Start from current main, including 100241d. The maintainer runs hardware
tests. No weights or GPU are required for the first PR. Aim for 15% lower
CPU time at equal memory cost. A reproducible negative result is useful.

## Evidence and scope

On Dec 18 the existing AVX2 LUT increased IQ1_S gate/up time against iq1x.
The down projection improved selectively. These are one-thread kernel
deltas using identical input sequences from a 192-token code trace and
model embeddings as activation proxies. Negative means faster.

| Path | 1 | 2 | 3 | 4 | 8 | 16 rows per expert |
|---|---:|---:|---:|---:|---:|---:|
| IQ1 LUT vs iq1x | +24.4% | +34.9% | +43.7% | +45.2% | +33.6% | +30.5% |
| IQ2_XXS down | −11.4% | −12.1% | −12.3% | −19.7% | −19.0% | −14.2% |
| IQ2_XS down | +15.2% | −16.2% | −10.0% | −12.1% | +1.7% | +2.3% |
| IQ2_S down | +9.9% | +11.2% | +12.6% | +14.7% | +8.7% | +19.8% |

Selective dispatch saved 1.33% of verification time on fixed tokens
across widths 4, 6 and 8. Free generation results changed sign between
pairs. The first LUT and IQ2 implementations are already present.
Leave CUDA scheduling, graph keys, placement and sampling to separate PRs.

## Work in reviewable increments

1. **Trace and replay.** Inspect `engine/src/ds4/ds4_lane_census.hpp`
   and `engine/tools/ds4_lane_census.py`. Counts alone cannot recover
   chronological locality. Extend the opt-in trace with bounded, versioned
   group-size and reuse information as needed. Exclude text, token IDs,
   activations and weights. Add a deterministic synthetic fixture and a
   reader to `engine/tests/ds4_lane_bench.cpp`. Validate malformed inputs.
   Report gate/up, down, quantization, dispatch, waits and wall time.
2. **IQ1.** Profile `ds4_iq_cpu.cpp` and `ds4_iq1_lut.inc`. Compare at least
   two AVX2 designs, such as sharing unpacked weights across tokens and
   blocking accumulators to avoid spills. Inspect generated assembly.
   Measure raw IQ1_S, iq1x and the existing LUT. Include packing cost.
3. **IQ2.** Improve IQ2_S and the weak IQ2_XS sizes in
   `engine/src/kernels/cpu/iq2v_down.inc`. Test every width 1–16 and both
   sockets. Keep the existing dispatch where gains fail to reproduce.
4. **NUMA and memory.** Compare per-socket scheduling, load imbalance and
   remote reads. Rank recodes by measured time saved per byte under the
   same hard budget. Test buffer ownership during eviction and worker
   shutdown. Include allocation, rebuild and cold-start costs.

## Acceptance

Use a separate default-off switch per candidate. Require bitwise comparison
against the existing path on edge cases, deterministic random inputs, tails,
odd widths and multiple thread counts. Include sanitizer coverage. Run the
[CI commands](../.github/workflows/build.yml) with forced AVX2. Supply one
command for the maintainer to replay a fixture on one thread, one socket
and both sockets with 38 workers. Use 65 seconds of warmup per arm and
multiple ABBA and BAAB groups. Publish medians, dispersion, peak bytes,
actual fast-path calls and counterexamples. Label CI host measurements
separately. Model throughput requires a separate on-box run.
