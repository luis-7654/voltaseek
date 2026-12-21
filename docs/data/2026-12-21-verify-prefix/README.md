# Adaptive DSpark verification on two V100s · Dec 21, 2026

[Window records](runs.jsonl) · [Release records](release.jsonl) · [Slot probe](../../../engine/tools/window/probe_slots.py) · [Recompute](report.py) · [Engine and bridge](https://github.com/luis-7654/voltaseek/commit/5d55b103498b948d1c60e57968951d98b0865ae3)

## What changed

With two or three users, the engine can keep drawing five DSpark proposals
and adapt how many it sends to the large model. Production uses C as of
17:27 UTC. B and C differ only by
`MAYA_DS4_VERIFY_PREFIX=1`. The two-client round went from 115.1 to 97.3 ms
and the three-client round from 155.0 to 125.2 ms. Mean request rates per
user rose 15.3% in both cases. With three users, fewer proposals survived
each round, but the shorter rounds more than compensated.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="decode-dark.png">
  <img width="720" src="decode-light.png" alt="A to C, mean tokens/s per user. Solo Python 49.45 to 51.97, two reasoning clients 20.46 to 24.25, three 15.43 to 17.88.">
</picture>

## Workloads and settings

Synthetic requests used the production bridge with public admission paused.
The [production build](https://github.com/luis-7654/voltaseek/actions/runs/50823986522)
of `5d55b10` has the same tree as [main at a8b3e5f](https://github.com/luis-7654/voltaseek/commit/a8b3e5fd023bd586021246c15d21f4fa7cae81fc).
The engine used three 262,144-token contexts, TP2, UD-IQ1_M, full DSpark and
the two [Q6_K_R overrides](../2026-12-21-q6k-production/). All four timed
settings ran on that one new process. A measures that process with new
features off. The old binary was used only for the short control checks.

| Arm | Enabled above the common configuration, using the `MAYA_DS4_` prefix |
|---|---|
| A | No new switches |
| B | `Q6K_QB8`, `QB_REUSE`, `MULTI_KV`, `MULTI_KV_SIDE`, `MULTI_MOE_POST`, `EG_HINT_DECODE`, `PROMPT_SPARSE_ROWS` |
| C | B plus `VERIFY_PREFIX` |
| D | C plus `VERIFY_COST`, `EG_JOINT`, `FRONT_SIDE`, `DSPARK_QCAL`, `FULL_SUFFIX`, `DECODE_FIRST` |

The bridge memo and shared-expert counter stayed off. Order was A B C D D C B A,
with a 40-token three-client warm-up before each arm. The first warm-up had
a cold prefix. Warm-ups are excluded. Solo Python and edits used temperature
0, seed 4242 and a 224-token budget. Reasoning used high effort, temperature
1 and seed 4242 plus the client index. Two clients generated 256 tokens each,
three generated 288 each. Timings use production FLy, with the GPU trace off.

## Decode results

| Workload | Arm | ms/round | Accepted drafts/round | Output/round | Verified rows/round | Mean request tok/s | Simultaneous tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Solo Python | A | 79.60 | 2.89 | 3.93 | — | 49.45 | — |
| | B | 75.75 | 2.89 | 3.93 | — | 51.95 | — |
| | C | 75.72 | 2.89 | 3.93 | — | 51.97 | — |
| | D | 72.50 | 2.89 | 3.93 | — | 54.20 | — |
| Two reasoning | A | 119.03 | 1.42 | 2.42 | 5.86 | 20.46 | 20.32 |
| | B | 115.09 | 1.42 | 2.42 | 5.85 | 21.04 | 21.04 |
| | C | 97.34 | 1.39 | 2.39 | 4.18 | 24.25 | 24.54 |
| | D | 101.45 | 1.39 | 2.39 | 4.34 | 23.17 | 23.51 |
| Three reasoning | A | 159.19 | 1.47 | 2.43 | 5.26 | 15.43 | 15.27 |
| | B | 154.96 | 1.42 | 2.38 | 5.27 | 15.51 | 15.33 |
| | C | 125.23 | 1.22 | 2.22 | 3.86 | 17.88 | 17.69 |
| | D | 133.23 | 1.37 | 2.37 | 4.15 | 18.61 | 17.76 |

All token and row counts are per client. The request mean averages the
recorded per-request decode rates, excluding prompt time and including tails
after a peer finishes. Simultaneous rates and multi-client round statistics
pool only rounds with all clients decoding. Each slot reports the shared time,
so dividing the sum of committed tokens by the sum of those slot times yields
the per-client rate. Solo uses the recorded anatomy round count including the
effect of the initial token and end truncation on output per round.

In C, mean request rates by repeat were 24.20 / 24.30 for two and
18.51 / 17.25 for three. B recorded 21.16 / 20.92 and 15.12 / 15.90.
The improvement held in both orders. These short runs reuse the same tasks.
They do not estimate the distribution over long agent sessions.

### What the acceptance rate measures

With three simultaneous clients B accepted 953 of 3,268 offered proposals
(29.2%). C predicted 3,400 and submitted 2,039 for verification. The 849
accepted proposals were 41.6% of the submitted set and 25.0% of all predictions.
The higher percentage among submitted tokens reflects the shorter prefix.
It says little about the drafter's accuracy on the omitted suffix. Report the
denominator alongside accepted tokens per round and round time.

### Why the morning solo number differs

All eight solo code responses here have the same fingerprint. Each kept 165
of 285 proposals and took 57 rounds. The [earlier production measurements](../2026-12-21-q6k-production/runs.jsonl)
kept 173/250 in 50 measured rounds for the same 224-token budget, with a
different text fingerprint. The morning report estimated round counts from
output minus accepted tokens. Its raw counters give 71.48 ms per round at
62.67 tok/s. Here D took 72.50 ms at 54.20 tok/s and C took 75.72 ms at
51.97 tok/s. The cause of the changed output is unresolved. The short
same-process comparisons cannot establish a solo speedup over the old image.
The width planner only applies to two or three clients.

## Why the extra six switches stay separate

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="added-dark.png">
  <img width="720" src="added-light.png" alt="C to D, mean tokens/s per user. Solo Python up 4.3%, two reasoning clients down 4.5% and three up 4.1%.">
</picture>

During simultaneous three-client decoding, the difference between C and D
was only 17.69 vs 17.76 tok/s per user. The larger difference in whole
request rates includes faster tails. On the edit fixture A/B/C/D reached
85.78 / 84.02 / 85.00 / 115.51 tok/s. All eight edits hit the 224-token cap
and returned the same partial text. Every `edit_exact` was false. A complete
edit and a comparison isolating `FULL_SUFFIX` are still needed.

A third request arrived three seconds after two reasoning clients. Each arm
read a fresh 3,907-token prompt. Time to first token starts when the third
client sends its own request. Each configuration ran once.

| Arm | First token for arrival | Longest gaps for peers | Rounds with all three decoding |
|---|---:|---:|---:|
| A | 3.073 s | 5.48 / 5.34 s | 73 |
| D | 20.915 s | 9.89 / 11.55 s | 0 |

D delayed the new client and stalled both peers. Its late client ultimately
decoded at 31.7 tok/s after the other two had finished. A single bundled
comparison cannot attribute this to `DECODE_FIRST` or any other individual
switch. The engine's slow-step log missed the streaming stalls.

## Response coverage

The old build and A matched in three greedy groups. Twelve individual
switches matched A in three groups each. All 39 comparisons matched text,
top-five log probability fingerprints and counts. Each client supplied 96
records, with FLy off, seed 4242 and temperature 0. `VERIFY_COST` and
`DSPARK_QCAL` had no individual comparison. Sampled reasoning can change
with a different verification layout. This check covers the selected greedy
prompts only.

## Release checks

Admission paused from 17:20:45 to 17:27:48 UTC. The release used the same
image tested above, tagged for main. The old build, the new build with the
switches off, and C each ran solo, pair and triple greedy checks with FLy
off. All clients matched their corresponding old-build text and top-five
log probability fingerprints, including all 576 token records per setting.
These are short checks of the combined configuration. Production resumed
with its prior FLy setting and all eight C switches enabled.

The [release run](release.jsonl) repeated the staggered arrival on a fresh
process with C. It took **3.369 s** for the third client to see its first
token after submitting 3,907 uncached tokens. The existing clients saw
maximum gaps of **5.37 and 6.00 s**. All three generated 256 tokens each.
The clients shared 90 rounds averaging 3.91 verified rows per client.
Different restart and cache histories limit comparisons with A and D.

Nine of those 90 rounds lasted at least 500 ms. They accounted for **10.31
of 21.83 seconds** of shared decode. The three-client mean was 242.6 ms per
round, or 9.65 tok/s per client. The other 81 rounds averaged 142.3 ms.
In the nine slow rounds draft work took 0.105 s and verification took
9.67 s. The [Engram counter](../../../engine/src/ds4/ds4_model.cu) accumulated
18.67 s across overlapping waits. It cannot be added to wall time. The
exact source of those waits is open. The old build had a single 774 ms
round in its pair check with only 0.84 ms on the Engram counter.

For the next arrival comparison, alternate settings across matched cache
states and record Engram wait times, device latency and stream gaps together.
The longest peer gap here still exceeded the two-second target.

Run `python3 -B report.py` from this directory. The JSONL records contain
only synthetic counters and fingerprints. The [chart renderer](https://github.com/luis-7654/voltaseek/tree/964a2237c5c202703cfc01622183afdd51874dab/docs/pr-charts)
uses [decode.json](decode.json) and [added.json](added.json).
The [paired workload protocol](../../WINDOW.md#paired-workloads-and-decode-rates)
calls for 20–30 distinct prompts per configuration for future speed claims.
