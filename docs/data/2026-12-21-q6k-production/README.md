# Q6_K_R on two V100s, 21 December 2026

[Sanitized records](runs.jsonl) · [Bridge probe](../../../engine/tools/window/probe_slots.py) · [Recompute](report.py) · [Single-GPU tests](../2026-12-21-q6k-paths/)

## Results on the production engine

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="speed-dark.svg">
  <img src="speed-light.svg" width="780" alt="Decode speed relative to each goal. Raw rates are in the next table.">
</picture>

| Decode group | Both switches | ms/round | Tokens/round per client | Accepted | Tokens/s per client | ms/round by run |
|---|---|---:|---:|---:|---:|---:|
| Solo Python | off | 78.31 | 4.39 | 69.2% | 56.08 | 73.53 / 83.10 |
| Solo Python | on | 70.08 | 4.39 | 69.2% | 62.67 | 70.75 / 69.41 |
| Two reasoning clients | off | 122.33 | 3.01 | 41.7% | 24.57 | 129.19 / 115.38 |
| Two reasoning clients | on | 116.30 | 3.01 | 41.7% | 25.85 | 117.95 / 114.66 |
| Three reasoning clients | off | 163.39 | 2.82 | 38.6% | 17.29 | 170.79 / 156.45 |
| Three reasoning clients | on | 164.62 | 2.79 | 37.7% | 16.94 | 169.22 / 160.19 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="first-token-dark.svg">
  <img src="first-token-light.svg" width="720" alt="Median time to first token with both switches off and on. Values are in the next table.">
</picture>

| Prefill group | Both switches | Total tokens read | Total reused | Read tokens/s | Median first token in ms | Median by run in ms |
|---|---|---:|---:|---:|---:|---:|
| New solo prompt | off | 5020 | 0 | 983.35 | 2565.0 | 2852 / 2278 |
| New solo prompt | on | 5020 | 0 | 1143.77 | 2208.5 | 2231 / 2186 |
| Follow-up | off | 728 | 5024 | 239.79 | 1527.5 | 1529 / 1526 |
| Follow-up | on | 728 | 5024 | 239.0 | 1533.0 | 1530 / 1536 |
| Three new prompts | off | 6330 | 0 | 508.56 | 3140.0 | 3097 / 3183 |
| Three new prompts | on | 6330 | 0 | 530.51 | 2981.5 | 2998 / 2965 |

With both switches on, the clients never all reached 40 tokens/s together
in the two complete five-second intervals with two clients or the six
intervals with three. Minimum individual slot rates were 25.6 and 11.4
tokens/s respectively.

### What moved

Both repeats shortened solo and two-client rounds. The solo estimate changed
from 78.31 to 70.08 ms. The two-client round went from 122.33 to 116.30 ms
at the same aggregate acceptance and tokens per client per round. In a separate
trace of 13 full 6+6 steps per arm the median sum of the four synchronized
projection sections fell from 7.61 to 6.61 ms. The corresponding full stream
sums on ranks 0 and 1 fell from 30.75 to 26.56 ms and 20.46 to 17.11 ms.
The two ranks overlap.

Three-client round times moved in opposite directions between repetitions.
The pooled round was 0.75% longer and acceptance fell by 0.94 percentage
points. Per-client throughput fell about 2%. No consistent three-client
speedup was demonstrated.

### Separate prefill check

The first off run took 2.85 s to return a token on a fresh prompt, compared
with 2.28 s in the second off run. That first run amplifies the combined
result. A second ABAB kept decode planes on and toggled only warp unpacking.
It used the same lengths with fresh leading tags, 2,510 new tokens per read
and 364 new tokens after reuse. Samples A3/B3/A4/B4 gave these results.

| Group | Warp off | Warp on |
|---|---:|---:|
| Fresh prompt read rate | 1,111.85 tok/s | 1,101.36 tok/s |
| Fresh prompt median TTFT | 2,273 ms | 2,294.5 ms |
| Follow-up median TTFT | 1,551 ms | 1,554 ms |

The isolated weight expansion win did not yield a repeatable reduction in
end-to-end prefill time. Both switches were enabled for the requested live
trial. Keep their live overrides separate. A longer run should revisit warp
unpacking and three-client latency before changing any compiled defaults.

### Response checks and rollout

Public admission was paused for most of 07:31:36–08:10:01 UTC. The first
controller disconnected during startup. After checking that the engine
was ready and drained, we resumed the run. The two rollbacks described
below extended the maintenance window. Only the third attempt supplied
the timings above. The final solo and three-client smoke requests passed
with tracing off and both overrides on.

After a restart of the previous build, the baseline and all four settings
of the new build matched on 577 returned token probability records per
setting. The shared Python prompts also matched across concurrency levels.
This covers short greedy requests with FLy off. Sampling, longer prompts
and arbitrary cache histories can still produce different results.

## Setup

DeepSeek V4.1 Flash 1214, UD-IQ1_M, three 262144-token slots, TP2, full DSpark
blocks. The production binary came from the [Broadwell build](https://github.com/luis-7654/voltaseek/actions/runs/50750430342)
of [8a9a6fc](https://github.com/luis-7654/voltaseek/commit/8a9a6fc1f9fde6deb2df510e617d48ad46f1c678).
The benchmark streamed synthetic requests over the production bridge on loopback
while public admission was closed. The records contain counters and fingerprints.
No user traffic or completions are included.

For parity, compare greedy streaming responses with FLy disabled, seed 4242.
Compare the previous build with both switches off, activation planes alone,
warp unpacking alone and both on. Each group warms up, then reads 96 records
and runs one, two and three concurrent Python requests of 96 tokens each.
Compare each client's text, top-five logprob fingerprint and returned token count.
The record prompt returned one probability record. The Python groups supplied
96, 192 and 288 respectively.

The timing series uses one process with production FLy settings. A1 and A2
use the previous kernels. B1 and B2 enable both Q6_K_R switches. Each group
starts with 40 warm-up tokens per client. Solo Python uses greedy decoding,
seed 4242 and 224 tokens. Two and three simultaneous reasoning requests use
temperature 1, high reasoning effort, seeds 4242+i and 256 or 288 tokens per
client. Separate pair runs trace every fourth step and stay out of the timings.

The prefill probe gives each group and client a different leading tag to
limit prefix reuse. Cold runs use 192 records, follow-ups append a tool result
to those records, and concurrent runs send 80 records per client. Check the
actual read and reuse counts when comparing first-token times.

## Calculation

Run `python3 -B report.py` from this directory. Rebuild the decode and latency
charts with `python3 -B chart.py` and `python3 -B first_token.py`. Run
`python3 -B maya_comparison.py` to regenerate the root README chart using the
[Dec 15 Maya measurements](../../HISTORY.md#dec-15-getting-it-running) and
the two Voltaseek runs with both switches on. The tick on Maya’s decode bar
marks the low end of the recorded range.

Multi-user round time and
per-user rates use only steps with every requested slot active. Each slot
reports the same shared time. Count it once and average the committed tokens
over the slots. Solo rounds use generated tokens minus accepted draft tokens,
as in the [preceding report](../2026-12-20-dspark-full/). This is an estimate
because of the initial token and final truncation. Five-second slot counters
are a separate measure of simultaneous throughput. The prompt read rate divides
new tokens by the sum of request read times. TTFT uses client clocks and includes
queueing. Two repetitions provide a range, with too few independent runs for a
reliable tail estimate. Fixed seeds do not guarantee identical draft acceptance
under concurrent scheduling.

## Why the first attempt rolled back

[Initial records](attempt1.jsonl) cover the long-running 660e176 and the first
start of 8a9a6fc with both new paths off. The numerical comparison failed and
the original build was restored. The record prompt gave the same answer and a
different top-five fingerprint. The old process read all 1,262 input tokens
and the restarted process read one and reused 1,261. Client 0 of each Python
group produced a different output and top-five fingerprint. Clients 1 and 2
matched. All three of the new process's Python fingerprints matched the
[Dec 20 production run](../2026-12-20-dspark-full/runs.jsonl).

The first control had been serving real traffic for hours. This comparison
alone cannot distinguish effects of restart, cache history and code changes.
The next control uses the previous binary after a restart. It reproduced
the first candidate's fingerprints for all four groups before the second
swap. From then on we primed the record prompt before checking probabilities
and preserved the existing conversation state.

On all three starts of the new binary and on the restarted control, GPU 0 and
GPU 1 had the same counts of resident experts as before the window, 1,497
and 1,494. The counts alone do not prove identical expert assignments.
The cache build ID stayed at `ee53614-sf3`. All runs used the existing
conversation volume. Benchmark timings exclude the initial attempt.

The [PR artifact](https://github.com/luis-7654/voltaseek/actions/runs/50749216743)
and the [main artifact](https://github.com/luis-7654/voltaseek/actions/runs/50750430342)
passed their individual SHA-256 checks. A file comparison found 31 different
bytes in the ELF build ID, compilation time and CUDA temporary file names.
The host code and CUDA fatbinary sections matched byte for byte.

## Incomplete counter group on the second attempt

[The second attempt](attempt2.jsonl) retained 29 complete groups. After
restarting the old binary the parity probes agreed with the first candidate.
The new binary with the switches off and the two individual switches passed
all four comparisons. With both on, the record prompt, solo and pair matched.
The three-client probe saw an incomplete or overlapping set of engine log
records and triggered another rollback. Its missing group is excluded.

The engine flushes the completion to the bridge before writing its request
and anatomy statistics. The original reader waited a fixed 250 ms. The
revised probe waits for a complete line for each distinct request ID, up to
five seconds. The window controller retried incomplete groups up to twice
on exit code 75. After the run we tightened the probe to reject mismatched
request IDs and incomplete anatomy groups too. All published groups have
complete counters. Engine errors stay fatal.

The third attempt produced 70 complete groups in [runs.jsonl](runs.jsonl).
