# Faster CPU-lane rows for a few tokens · Dec 23, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Median time of a CPU-lane call before and after: one expert 652 to 602 µs, two 1272 to 1170, three 1892 to 1736. Lower is better.">
</picture>

Measured on two E5-2680 v4 with seven threads (cores 9–12 of one socket and 23–25 of the other, through their second
hardware threads), synthetic weights past the caches, the production engine idle. **Not measured in the engine yet:** no
tokens per second, and not the lane's 38 threads.

Four live switches, all off by default. None changes a result.

| Switch | What it does |
|---|---|
| `TLLX_LIVE_rows_few=1` | IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S rows for calls of a few tokens ([iq_few.cpp](../../../engine/src/kernels/cpu/iq_few.cpp)) |
| `TLLX_LIVE_q8k_fast=1` | ggml's scalar `quantize_row_q8_K` in AVX2 ([ds4_q8k_avx2.hpp](../../../engine/src/ds4/ds4_q8k_avx2.hpp)) |
| `TLLX_LIVE_lane_tail=1` | a call's last expert in row bands that shrink, the ones before it in coarse ones ([ds4_lane_bands.hpp](../../../engine/src/ds4/ds4_lane_bands.hpp)) |
| `TLLX_LIVE_read_spin=<us>` | the lane's idle workers sleep after that long while a prompt is read, instead of 20 ms |

## Rows

Median of 15 runs on five cores against the rows production uses today (`ds4_rows_few_test --bench 3`), the range in
parentheses. The switch takes IQ1_S and IQ2_S up to two tokens, IQ2_XXS up to three and IQ2_XS up to four.

| Type | Tokens | Gate / up ns a block | Change (range) | Down ns a block | Change (range) |
|---|---:|---:|---:|---:|---:|
| IQ1_S | 1 | 22.7 → 21.3 | -5.7 % (-10 to -3) | 23.2 → 22.9 | -2.4 % (-8 to +2) |
| IQ2_XXS | 1 | 28.9 → 23.9 | -17.6 % (-23 to -13) | 28.2 → 24.6 | -12.8 % (-16 to -10) |
| IQ2_XS | 1 | 28.1 → 26.5 | -4.7 % (-7 to -2) | 28.7 → 27.2 | -4.1 % (-11 to -1) |
| IQ2_S | 1 | 28.3 → 26.7 | -6.1 % (-10 to -1) | 28.6 → 27.6 | -5.5 % (-9 to -1) |
| IQ1_S | 2 | 30.1 → 28.8 | -3.9 % (-8 to +0) | 30.7 → 30.1 | -0.8 % (-6 to +2) |
| IQ2_XXS | 2 | 35.8 → 30.9 | -12.4 % (-16 to -11) | 33.8 → 32.2 | -4.5 % (-9 to +0) |
| IQ2_XS | 2 | 44.0 → 32.3 | -26.7 % (-30 to -24) | 37.9 → 33.6 | -11.6 % (-20 to -8) |
| IQ2_S | 2 | 34.7 → 33.3 | -4.7 % (-8 to -1) | 35.0 → 34.2 | -2.6 % (-9 to +3) |
| IQ1_S | 3 | 41.7 → 40.1 | -2.4 % (-7 to -1) | 38.2 → 39.2 | +1.1 % (-4 to +7) |
| IQ2_XXS | 3 | 43.1 → 37.6 | -10.5 % (-16 to -9) | 43.1 → 39.1 | -9.9 % (-13 to +2) |
| IQ2_XS | 3 | 51.7 → 40.0 | -22.6 % (-30 to -18) | 43.5 → 40.5 | -7.9 % (-14 to +3) |
| IQ2_S | 3 | 41.9 → 41.8 | -1.2 % (-4 to +5) | 41.6 → 42.0 | -0.5 % (-6 to +5) |
| IQ1_S | 4 | 52.9 → 52.7 | +0.3 % (-2 to +2) | 48.9 → 49.4 | +0.4 % (-5 to +4) |
| IQ2_XXS | 4 | 50.8 → 49.0 | -3.8 % (-6 to +4) | 45.5 → 47.7 | +5.0 % (+1 to +10) |
| IQ2_XS | 4 | 61.3 → 50.9 | -16.8 % (-19 to -14) | 51.7 → 48.8 | -4.5 % (-8 to -2) |
| IQ2_S | 4 | 53.0 → 52.6 | -0.9 % (-5 to +1) | 51.5 → 49.3 | -4.3 % (-9 to +0) |

Weighted by the lane's bytes in the [census of Dec 19](../night-2026-12-19/), one-token rows take about 9 % less time.
The quantizer takes 1.7 instead of 7.9 µs for 5120 values and 0.7 instead of 3.6 µs for 2304.

## Whole calls

Mean of three runs' medians (`ds4_lane_flow_bench`): the engine's flow, one token an expert, every output compared bit for
bit. `small` is the older `TLLX_LIVE_lane_small=24,64`, `tail+q` the band cut and the quantizer, `+one` the new rows.

| Experts a call | wave | small | tail+q | wave+one | tail+q+one |
|---:|---:|---:|---:|---:|---:|
| 1 | 652 µs | 664 µs (+1.8 %) | 638 µs (-2.2 %) | 615 µs (-5.8 %) | 602 µs (-7.8 %) |
| 2 | 1272 µs | 1274 µs (+0.1 %) | 1250 µs (-1.8 %) | 1182 µs (-7.1 %) | 1170 µs (-8.0 %) |
| 3 | 1892 µs | 1898 µs (+0.3 %) | 1889 µs (-0.2 %) | 1758 µs (-7.1 %) | 1736 µs (-8.3 %) |

## Why the old rows were slow

Hardware counters on one core, IQ1_S with one token and its weights in the cache: 2.97 uops issued a cycle of 4 possible,
no port busier than 0.74, nothing issued in a quarter of the cycles. The stalls came from the load buffer and the vector
register file (`RESOURCE_STALLS`, `RESOURCE_STALLS2`). The new rows prepare a row's indices, signs and scales in vectors
first, load 16-bit indices in pairs and build each table vector from fewer registers. Broadcast-and-blend assembly needs
more registers and was slower for every type.

## What is not known

- **The band cut is a prediction.** A queue model of the lane, fitted to six timings of Dec 19 within 1.4 %, says −14 % lane
  time on the 38 production threads, a third of which share a core. With seven unshared threads there is little to gain
  and little was measured.
- **There is evidence against it.** The older `TLLX_LIVE_lane_small=24,64` also cut small calls finer. It shortened single
  calls by 11–17 % in a bench, but in the engine the rounds were 2–7 % longer in both pairs of
  [Dec 19](../../results/2026-12-19-claude24/README.md). Measure `lane_tail` apart from the rows.
- **Lane time is not round time.** Over 544 real one-user requests of Dec 22 a round was 0.37–0.54 ms longer for each ms of
  lane time. That is a correlation between requests.
- `read_spin` is built on one observation: for one second of a prompt read, the two launch threads were runnable but
  waiting for a CPU a quarter of the time.

## Looked at and dropped

| Idea | Finding |
|---|---|
| CPU governor and energy bias | all cores run at 2.8 GHz under load, 93 of 120 W |
| Summing the answers on the pools | 3.3 µs an expert on one thread, no faster on seven |
| Helping the other socket (`lane_steal`) | under 0.5 % in the model |
| The recode cache | serves about 1 % of the lane's rows, its experts moved to VRAM |

## Reproduce

The `ds4-cpu-benches` artifact of the `build` workflow brings its libraries. Set the production kernel switches first.

```sh
export MAYA_DS4_IQ1_PF=1 MAYA_DS4_IQ2_FAST=1 MAYA_DS4_IQ2_SELECTIVE=1 MAYA_IQ1S_MULTI=1 MAYA_IQ2S_V1=1
run="lib/ld-linux-x86-64.so.2 --library-path lib"
taskset -c 37 $run ./ds4_rows_few_test --bench 3
$run ./ds4_lane_flow_bench --cpus0 37,38,39,40 --cpus1 51,52,53 --seconds 30 --ne 1,2,3
python3 summary.py
```

Raw output in [rows](rows/) (a file a run and core) and [calls](calls/).
