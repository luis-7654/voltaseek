# Faster CPU-lane rows for a few tokens · Dec 23, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="CPU rows for one token before and after, ns a block, gate and up. Core alone: IQ2_XXS 27.1 to 23.4, IQ2_XS 28.8 to 27.2, IQ2_S 26.5 to 25.0. Core shared by two threads: 49.6 to 44.2, 52.1 to 47.0, 47.0 to 45.8. Lower is better.">
</picture>

The chart shows the rows alone, measured on two E5-2680 v4 with synthetic weights past the caches. In the engine
`rows_few` with `q8k_fast` made **rounds 2.7 % shorter**; `lane_tail` added nothing. See [In the engine](#in-the-engine).

Five live switches, all off by default. None changes a result.

| Switch | What it does |
|---|---|
| `TLLX_LIVE_rows_few=1` | IQ2_XXS, IQ2_XS and IQ2_S rows for calls of a few tokens ([iq_few.cpp](../../../engine/src/kernels/cpu/iq_few.cpp)) |
| `TLLX_LIVE_q8k_fast=1` | ggml's scalar `quantize_row_q8_K` in AVX2 ([ds4_q8k_avx2.hpp](../../../engine/src/ds4/ds4_q8k_avx2.hpp)) |
| `TLLX_LIVE_lane_tail=1` | a call's last expert in row bands that shrink, the ones before it in coarse ones ([ds4_lane_bands.hpp](../../../engine/src/ds4/ds4_lane_bands.hpp)) |
| `TLLX_LIVE_launch_free=1` | while a conversation writes, each GPU's launch thread runs on its node's CPUs without a lane worker ([ds4_launch_cpus.hpp](../../../engine/src/ds4/ds4_launch_cpus.hpp)) |
| `TLLX_LIVE_read_spin=<us>` | the lane's idle workers sleep after that long while a prompt is read, instead of 20 ms |

## In the engine

Dec 23, one restart of the production engine on this branch's build (ee4a66b), then only live switches. Four passes an arm in
turn: 4 pairs, 4 trios and 8 single prompts of 160–192 tokens each. Change against the same prompts in the same pass, 95 %
interval from resampling the prompt groups.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="engine/comparison-dark.png">
  <img width="720" src="engine/comparison-light.png" alt="Mean time per round in the engine with rows_few and q8k_fast off and on. 1 user: 65.1 to 63.6 ms. 2 users: 75.9 to 73.4 ms. 3 users: 98.3 to 95.5 ms. Lower is better.">
</picture>

| Against all off | ms a round | CPU-lane time | Tokens a round | Tokens/s |
|---|---:|---:|---:|---:|
| `rows_few` + `q8k_fast` | **−2.7 %** [−3.8, −1.6] | −9.5 % [−11.2, −7.7] | +0.7 % [−2.3, +3.6] | +3.5 % [+0.9, +6.1] |
| the same + `lane_tail` | −2.4 % [−3.3, −1.6] | −13.0 % [−14.7, −11.1] | +0.0 % [−2.7, +3.1] | +2.6 % [−0.2, +5.4] |
| `lane_tail` on top | +0.2 % [−0.8, +1.3] | −3.9 % [−5.7, −1.9] | −0.7 % [−3.3, +1.9] | −0.9 % [−3.3, +1.5] |

- **Read the ms a round.** The switches do not change a result, so tokens a round differ only by chance, and that chance is
  in the tokens/s. A round 2.7 % shorter is worth about 2.8 % more tokens/s.
- **The first pass after the restart favours the switches:** the baseline ran first and was still slow. Without that pass it is
  −2.3 % [−3.3, −1.2] for the rows and −1.9 % [−2.8, −0.9] with `lane_tail`.
- **For three users the rows' interval touches zero** (−2.8 % [−5.3, +0.4]).
- **`lane_tail` shortens the lane but not the round.** The lane then waits for something else. Leave it off.
- **`read_spin=200` shows no gain:** four prompts of 13,280 tokens read at 1,397 tokens/s, against 1,350 without it. The
  four runs without it spread from 1,264 to 1,446.
- 22 of 24 checkable tasks were right with all three switches on. One answer was 71.3 instead of 71.2, the same wrong answer as
  in the three earlier runs with this question. One ran into the token limit. No error lines in the engine log.
- `launch_free` was not part of this test.

[engine/rounds.csv](engine/rounds.csv) holds every group and pass, `python3 engine/paired.py` prints the table.

## Rows

Median ns a block of 256 weights against the rows production uses today. `alone`: the thread has its core to itself.
`shared`: two threads run the same rows on one core, as 12 of the lane's 38 workers do. 6 runs alone and 12 shared.

| Type | Tokens | Core | Gate / up ns a block | Change | Down ns a block | Change |
|---|---:|---|---:|---:|---:|---:|
| IQ2_XXS | 1 | alone | 27.1 → 23.4 | -13 % | 26.8 → 23.1 | -14 % |
| IQ2_XXS | 1 | shared | 49.6 → 44.2 | -11 % | 46.9 → 44.1 | -6 % |
| IQ2_XS | 1 | alone | 28.8 → 27.2 | -5 % | 27.3 → 27.5 | +1 % |
| IQ2_XS | 1 | shared | 52.1 → 47.0 | -10 % | 49.8 → 46.5 | -7 % |
| IQ2_S | 1 | alone | 26.5 → 25.0 | -6 % | 26.0 → 24.9 | -4 % |
| IQ2_S | 1 | shared | 47.0 → 45.8 | -2 % | 46.6 → 44.6 | -4 % |
| IQ2_XXS | 2 | alone | 33.1 → 33.7 | +2 % | 31.4 → 31.2 | -1 % |
| IQ2_XXS | 2 | shared | 59.2 → 53.6 | -9 % | 53.2 → 49.9 | -6 % |
| IQ2_XS | 2 | alone | 43.4 → 33.0 | -24 % | 36.7 → 31.1 | -15 % |
| IQ2_XS | 2 | shared | 72.9 → 61.0 | -16 % | 64.8 → 56.8 | -12 % |
| IQ2_S | 2 | alone | 33.9 → 31.2 | -8 % | 32.1 → 29.9 | -7 % |
| IQ2_S | 2 | shared | 61.4 → 61.4 | +0 % | 56.6 → 58.6 | +3 % |

Weighted by the lane's bytes in the [census of Dec 19](../night-2026-12-19/) and half shared, one-token rows take 5–6 % less
time. The switch takes IQ2_S up to two tokens, IQ2_XXS up to three and IQ2_XS up to four.

**IQ1_S keeps its present rows.** A new form was 4–6 % faster alone. On a shared core it was between 3 % faster and 1 % slower,
in one mixed run 7–10 % slower. IQ1_S is 36 % of the lane's bytes, so this is where the gain ends.

The quantizer takes 1.7 instead of 7.9 µs for 5120 values and 0.7 instead of 3.6 µs for 2304.

## Whole calls

Mean of three runs' medians on seven threads, each alone on its core (`ds4_lane_flow_bench`): the engine's flow, one token an
expert, every output compared bit for bit. `small` is the older `TLLX_LIVE_lane_small=24,64`, `tail+q` the band cut and the
quantizer, `+one` the new rows.

| Experts a call | wave | small | tail+q | wave+one | tail+q+one |
|---:|---:|---:|---:|---:|---:|
| 1 | 650 µs | 659 µs (+1.3 %) | 638 µs (-1.9 %) | 614 µs (-5.5 %) | 605 µs (-7.0 %) |
| 2 | 1259 µs | 1268 µs (+0.7 %) | 1243 µs (-1.2 %) | 1183 µs (-6.0 %) | 1174 µs (-6.8 %) |
| 3 | 1877 µs | 1893 µs (+0.8 %) | 1854 µs (-1.2 %) | 1768 µs (-5.8 %) | 1743 µs (-7.2 %) |

**Under memory load** the gain stays. With three more cores of the socket reading RAM at 26 GB/s together, IQ2_XXS went from
28.9 to 31.1 ns with the old rows and from 25.0 to 25.3 ns with a prototype of the new ones; IQ1_S from 22.1 to 23.3 ns
(core alone, workbench kernels, two runs).

**A waiting neighbour costs almost as much as a working one.** Best time a block of each run, median over the runs, one
token, workbench kernels ([rows/neighbour.txt](rows/neighbour.txt)):

| Rows | Other thread asleep | It spins, polling with `PAUSE` | It computes |
|---|---:|---:|---:|
| IQ1_S, today | 19.9 ns | 32.5 ns | 38.6 ns |
| IQ2_XXS, today | 26.1 ns | 41.6 ns | 45.4 ns |
| IQ2_XXS, new form | 22.8 ns | 35.6 ns | 40.1 ns |

More `PAUSE`s between two looks (`TLLX_LIVE_lane_pause`) change nothing. Broadwell probably splits its load buffer and
reorder buffer for as long as both threads are awake. Letting the lane's idle siblings sleep still gains little: the queue
model, refitted with this factor (error 2.2–2.9 %), gives −0.8 % lane time, and −14.7 instead of −12.3 % with `lane_tail`.

## Launch threads

The lane's workers are pinned and spin between calls, so their CPUs never look idle. The thread that launches on a GPU may
run anywhere on its node. In 21 one-second windows of real writing ([launch/wait.txt](launch/wait.txt), read from
`/proc`) it was runnable but without a CPU for:

| Thread | Mean | Median | Worst window |
|---|---:|---:|---:|
| GPU 0's launch thread | 52 ms a second | 46 | 216 |
| GPU 1's launch thread | 14 ms a second | 5 | 109 |

Four CPUs beside the lane's (34, 35, 48, 49) were free for them. A likely cause is `SIS_UTIL`: on a node this busy the
kernel cuts the search for an idle CPU short. In 7.5 % of the samples GPU 0's thread sat on a lane worker's CPU, and the
worst-off lane worker of a window waited 30 ms a second on average.

`launch_free` names the free CPUs for both threads. **Expect little of it.** In 732 more one-second windows of real writing
the same morning, rounds were no slower where the launch threads or the lane waited longer. The threads mostly wait by
`sched_yield`: that and other kernel time is a third of their samples. This compares moments of different requests, it is
no A/B.

## Bursts of kernel memory compaction

About every half minute `kcompactd` tries for one to four seconds to move memory pages, and nearly all of the moves fail. Each failed page
interrupts every CPU the engine runs on, 60,000–100,000 times a second, to flush its TLB. All 38 samples with many such interrupts
fell into its runs, none of 256 others did. In 14 bursts ([launch/bursts.txt](launch/bursts.txt)) the engine finished 6.8 % fewer
rounds a second than in the seconds around them (95 % range 3.9–9.9 %). Bursts are 6.4 % of the writing time, so this
costs about 0.4 % on average. The remedy would be the host setting `vm.compaction_proactiveness=0` (now 20). It is untested.

## Why the old rows were slow

Hardware counters on one core, IQ1_S with one token and its weights in the cache: 2.97 uops issued a cycle of 4 possible,
no port busier than 0.74, nothing issued in a quarter of the cycles. The stalls came from the load buffer and the vector
register file (`RESOURCE_STALLS`, `RESOURCE_STALLS2`). The new rows prepare a row's indices, signs and scales in vectors
first, load 16-bit indices in pairs and build each table vector from fewer registers. Broadcast-and-blend assembly needs
more registers and was slower.

Where two threads share a core, both together issue about 3.4 uops a cycle (from the times, at 2.8 GHz). There only fewer uops help, and the new IQ1_S rows have
as many as the old ones.

## What is not known

- **The band cut did not hold what the model said.** A queue model of the lane, fitted to six timings of Dec 19 within 1.4 %,
  said −14 % lane time for `lane_tail`. In the engine it was about −4 % on top of the new rows, and nothing for the round.
- **Lane time is not round time.** Over 544 real one-user requests of Dec 22 a round was 0.37–0.54 ms longer for each ms of
  lane time. That is a correlation between requests.
- `read_spin` was built on one observation: for one second of a prompt read, the two launch threads were runnable but
  waiting for a CPU a quarter of the time.

## Looked at and dropped

| Idea | Finding |
|---|---|
| CPU governor and energy bias | all cores run at 2.8 GHz under load, 93 of 120 W |
| Summing the answers on the pools | 3.3 µs an expert on one thread, no faster on seven |
| Helping the other socket (`lane_steal`) | under 0.5 % in the model |
| 2 MB pages for the weights (now 4 KB in tmpfs) | rows from RAM on seven threads −1 to +3 %, no gain |
| Prefetching 1, 3, 4 or 8 rows ahead instead of 2 | no faster under full memory load |
| Table entries by ready-made pointers and blends | up to 58 % slower, IQ2_XS excepted, where the new rows are faster still |
| Three bit planes with table lookups | 3.2 instead of 2.1 bits a weight: bound by memory, and the RAM is full (estimate) |
| The recode cache | serves about 1 % of the lane's rows, its experts moved to VRAM |

## Reproduce

The `ds4-cpu-benches` artifact of the `build` workflow brings its libraries. Set the production kernel switches first.

```sh
export MAYA_DS4_IQ1_PF=1 MAYA_DS4_IQ2_FAST=1 MAYA_DS4_IQ2_SELECTIVE=1 MAYA_IQ1S_MULTI=1 MAYA_IQ2S_V1=1
run="lib/ld-linux-x86-64.so.2 --library-path lib"
# --hold <ggml type> <tokens> <switch off or on> <seconds>; the two lines together for a shared core
taskset -c 13 $run ./ds4_rows_few_test --hold 16 1 1 0.35 &
taskset -c 41 $run ./ds4_rows_few_test --hold 16 1 1 0.35 ; wait
$run ./ds4_lane_flow_bench --cpus0 37,38,39,40 --cpus1 51,52,53 --seconds 13 --ne 1,2,3
python3 summary.py
```

Raw output in [rows](rows/hold.txt) (`allein`: alone, `paar`: shared) and [calls](calls/).
