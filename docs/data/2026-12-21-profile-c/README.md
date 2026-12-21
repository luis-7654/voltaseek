# Configuration C on two V100s · Dec 21, 2026

[GPU and host records](runs.jsonl) · [Device samples](gpu.jsonl) · [I/O samples](io.jsonl) · [Recompute](report.py)

A short diagnostic on [a8b3e5f](https://github.com/luis-7654/voltaseek/commit/a8b3e5fd023bd586021246c15d21f4fa7cae81fc) with [configuration C](../2026-12-21-verify-prefix/).
Each client generated 96 tokens. The first one, two or three prompts of each
type ran concurrently. This is one sample per workload and client count.
The [20–30 prompt protocol](../../WINDOW.md#paired-workloads-and-decode-rates)
still applies to speed comparisons.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="cpu-dark.png">
  <img width="720" src="cpu-light.png" alt="Average wait for CPU results on GPU 0 over the whole stream rose from 6.14 to 14.57 ms for reasoning and 4.16 to 15.13 ms for Python with one vs three clients.">
</picture>

## GPU breakdown

| Task | Clients | Steps | Sync ms | Attention | VRAM experts | CPU wait | Wait in sync ms | GPU 0 full wait ms | Full TP ms GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reasoning | 1 | 32 | 51.42 | 40.5% | 19.5% | 10.4% | 5.36 | 6.14 | 5.66 / 25.44 |
| Python | 1 | 37 | 48.70 | 42.6% | 19.5% | 6.6% | 3.21 | 4.16 | 5.83 / 24.46 |
| Reasoning | 2 | 32 | 31.72 | 34.6% | 27.4% | 14.5% | 4.60 | 8.58 | 5.15 / 31.10 |
| Python | 2 | 38 | 28.71 | 37.4% | 27.8% | 11.0% | 3.17 | 5.63 | 4.87 / 28.54 |
| Reasoning | 3 | 32 | 40.16 | 30.7% | 28.8% | 17.0% | 6.82 | 14.57 | 7.34 / 31.27 |
| Python | 3 | 39 | 37.27 | 31.4% | 26.3% | 18.2% | 6.77 | 15.13 | 6.80 / 34.36 |

The percentages divide summed section time by summed synchronization time
on the output GPU. They describe the part visible during the host's final
wait. The chart and final two columns cover full streams, including work
overlapping host execution. All durations in this table are means per step.
GPU times overlap each other and CPU work. Adding them would double count.
TP includes synchronization with the other GPU. The gap between ranks
warrants inspecting when each reaches the collective.

Only steps with all requested clients decoding count here. The 210 steps
include solo graph capture, eager execution and pipeline fill. The other
33 steps in the six runs have fewer clients active. The engine dropped
no complete trace. It suppresses the attention subdivision for three
clients because one pipeline half can visit the same markers twice.
For solo reasoning the input and output projections together took
11.37 of 20.82 ms in the visible attention interval. See the [event definitions](../../../engine/src/ds4/ds4_step_trace.hpp)
and [triple guard](../../../engine/src/ds4/ds4_model.cu#L33591-L33594).

## Separate host pass, reasoning

| Clients | Rounds | ms/round | Accepted drafts/round | Output/round | tok/s per client | CPU lane ms per reported draft round |
|---|---:|---:|---:|---:|---:|---|
| 1 | 32 | 83.69 | 1.94 | 3.00 | 35.85 | 48.39 |
| 2 | 34 | 109.29 | 1.44 | 2.44 | 22.34 | 42.37 / 43.48 |
| 3 | 30 | 147.35 | 1.59 | 2.56 | 17.34 | 44.52 / 45.21 / 41.52 |

CPU lane numbers are the engine's per-request anatomy counters, including
overlapping intervals and tails. A shared round counts one draft round per
client, so with three clients the lane worked about 131 ms per shared round. Their denominator is the change in the
engine-wide draft-round counter during that request. They measure elapsed
work on the CPU expert path. They do not measure per-core utilization.
For two and three clients the other columns use only shared rounds and
divide total committed tokens by summed slot time. Solo uses the request
duration and generated tokens. These rates include host instrumentation.
Cache reuse and sampled continuations varied. The host pass and the
GPU pass cannot establish the overhead of tracing.

No multi-client step reached the 500 ms slow-step threshold in these
runs. Reasoning streams still had gaps of up to 3.58 s. This run did
not reproduce the previous late-arrival experiment. A gap between
client events alone does not identify a storage stall.

## Data and reproduction

The first series was stopped early to shorten the window. Its [preliminary
counters](preliminary.jsonl) are excluded. Admission paused at 17:43:06–17:43:42
and 17:44:08–17:45:30 UTC. Original live settings were restored and a
three-client request confirmed both instruments off. No engine restart.

In a drained window, apply [the probe patch](profile.patch) to a temporary
copy of [probe_slots.py](../../../engine/tools/window/probe_slots.py).
Use a common monotonic clock origin in milliseconds for `TRACE_ORIGIN_MS`
and [the sampler](sample.py). Use `--clients N --tokens 96 --series 0` and
the default seed. Warm each pass with 32 tokens of Python on three clients.
The first pass uses `TLLX_LIVE_host_timing=1` alone and `--think` with
N = 1, 2, 3. The second uses `TLLX_LIVE_gpu_trace=1` alone, running
`--think` then `--code` for N = 3, 2, 1. Keep production FLy settings.

Run `python3 -B report.py` in this directory to check section sums and
print all sections, rank timings and available attention details.
The [chart inputs](cpu.json) use mean rank 0 wait time per step.
The [renderer](https://github.com/luis-7654/voltaseek/tree/964a2237c5c202703cfc01622183afdd51874dab/docs/pr-charts) generates both themes.

Device rows contain start and end milliseconds then two GPU samples.
Each sample has index, GPU and memory utilization percentages, used and
free MiB, watts, temperature in °C, SM and memory clocks in MHz.
I/O rows have start and end milliseconds, change in host I/O pressure
in microseconds, then counters for the whole SSD, cache partition and
Engram partition. Each vector records completed reads, sectors read,
read ms, completed writes, sectors written, write ms, outstanding I/O,
busy ms and weighted busy ms. All except outstanding I/O are deltas.
Only numerical telemetry and synthetic workload fingerprints are included.
