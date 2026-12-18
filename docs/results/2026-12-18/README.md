# Adaptive TP2 on two V100s · 18 December 2026

**Keep the fixed placement and XS2 drafter.** The fastest fixed-placement
solo control reached 50.91 tok/s. The combined policy looks promising for
two concurrent requests. Repeat it with both prompts cached before enabling
it. Migration remains blocked by the greedy divergence described below.

[20 blocks](blocks.csv) · [12 fixed traces](replay.csv) · [24 diagnostics](diagnostics.csv) · [Switches and checks](../../BENCHMARKS.md#adaptive-tp2-experiments)

## What ran

[100241d](https://github.com/luis-7654/voltaseek/commit/100241d026ad3d3ec71ec95a853daa5425dd8284)
with isolated measurement hooks for counters, forced verification, swap
checks and separate draft caches. Two V100 16 GB, two Broadwell sockets,
38 CPU workers, TP2, two slots, UD-IQ1_M, IQ1x, selective IQ2 and eight
shared graph buckets. Experiments shared a process within each layout.
The public engine omits the private forced-continuation protocol.

Each arm decoded for 65–81 seconds before measurement. Requests used public
Python source excerpts, a code-review task, temperature 0.65, top-p 0.95,
top-k 64, fixed seeds, FLy 1 and routing priors 0.40/0.25. We kept production
lookup enabled. Generated tokens, acceptance and subsequent histories can
differ. The controls bracket candidates, with no randomized replication.
These are screening results. They cannot establish production gains.

Solo throughput pools the two fixed prompts (thinking enabled and direct
answer, each capped at 640 tokens) by dividing tokens by total decode
seconds. The follow-up turn and warmup are excluded. The DSpark percentage
uses the engine's DSpark-only counters. The broader kept/offered columns
include lookup. Pair throughput uses both outputs divided by elapsed time
including prompt reads. Each initial pair read 8,330 tokens across both
requests. Later pairs read two. Compare only like cache states.

## Warm 8k solo and two 4k prompts

| Layout | Policy in run order | Solo tok/s | DSpark % | Pair tok/s including read |
|---|---|---:|---:|---:|
| Fixed XS2 | Control | 46.41 | 78.66 | 23.27 cold |
| | Adaptive cut | 39.00 | 73.08 | 39.39 |
| | Selective graphs | 49.27 | 74.54 | 49.28 |
| | Draft feedback | 42.35 | 71.16 | 36.90 |
| | All three | 45.79 | 74.91 | 53.05 |
| | Control | 50.91 | 78.18 | 41.96 |
| Session XS2 | Frozen after byte check | 40.62 | 72.80 | 27.11 cold |
| | Move experts | 48.28 | 72.42 | 49.20 |
| | Moves and all three | 45.28 | 70.06 | 55.14 |
| | Freeze learned placement | 44.64 | 71.65 | 44.48 |
| MXFP4 block 0 | Control | 43.68 | 71.34 | 25.63 cold |
| | Draft feedback | 41.35 | 75.62 | 42.08 |
| | All three | 43.31 | 67.30 | 51.85 |
| MXFP4 blocks 0–2 | Control | 44.13 | 74.75 | 26.94 cold |
| | Draft feedback | 45.94 | 79.61 | 42.89 |
| | All three | 42.70 | 68.75 | 54.86 |

The fixed combined arm had one paired graph hit. Most paired work ran
eagerly. Compare against eager splits directly before attributing the
pair result to replay. All timed blocks had zero graph invalidations and
fallbacks. Deliberate skips count separately. Counters span the follow-up,
solo and pair turns after warmup. A higher acceptance fraction can reflect
offering fewer drafts. Lookup-heavy warmups sometimes repeated the same
output and exceeded 100 tok/s. They do not measure fresh generation.

| Fixed XS2, context | Control | All three | Order |
|---|---:|---:|---|
| 32k | 44.81 | 44.64 | control first |
| 64k | 43.39 | 45.38 | combined first |

The 64k DSpark acceptance changed from 67.84% to 75.68%. Each context
had one run per arm. The two MXFP4 layouts replaced only routed draft
experts. They added 1.24 and 3.72 GB of weights and changed placement.
Neither beat both XS2 controls in solo decode.

## Identical-token verification

An 8k prefix and the same 768 continuation IDs, 128 windows of six rows,
forced full acceptance after computing logits, FLy and routing priors off.
Divide the CSV's milliseconds by 128. No draft generation or sampling is
timed. Draft feedback has no work here. All fixed runs processed 43,432
CPU expert rows each.

| Fixed policy | Outbound ms/window | Return ms/window |
|---|---:|---:|
| Control | 102.09 | 89.73 |
| Adaptive cut | 89.58 | 87.41 |
| Selective graphs | 87.02 | 87.08 |
| Combined | 85.81 | 85.81 |

The first control is unusually slow. In the session run the two frozen
endpoints were 96.02 and 80.77 ms. The two moving runs took 87.82 and
85.51 ms. CPU expert rows fell from 36,811 to 24,933 across the sequence.
Freezing preserves previous moves, so these controls have different state.

## Correctness and recovery

Fixed placement passed 158 cases and 1,718 bit-identical logit rows
including continuation, 254 paired rows and 48 variable-cut rows.
One deliberate refusal triggered the expected fallback and recovery.
The session smoke test had 85 completed moves and 46 post-move hits.
Its output differed on a restored prompt. The subsequent diagnostic
separated fresh reads, restoration and movement.

The diagnostic used a 1,169-token prompt and 96 greedy tokens, suffix
drafts off, FLy and both routing priors zero. Other production settings
including RAM weight skipping remained in effect. Stage order was fixed,
moving, then frozen. For each stage run two full reads without drafts,
one restored read without drafts, four full reads with DSpark in eager /
graph / graph / eager order, then one restored read with DSpark and graphs.
Mode 1 means eager split and 2 allows graphs. A negative divergence index
means all tokens matched. Indices start at zero. The stage reference is
the first output in that stage with the same speculation setting.

* Each stable stage produced six equal full-read results internally.
  The two stable stages first differed at token 10.
* During moves, even two full reads without drafts diverged at token 2.
  All 87 initial and 319 diagnostic byte checks matched the model file.
  Numerical differences between paths, routing and state are still under
  investigation. This does not isolate a graph defect.
* Reusing 1,168 prompt tokens changed the answer even before migration,
  at token 2. After freezing the changed placement it diverged from that
  stage's fresh read at token 0. Both restored outputs within each stable
  stage agreed with and without speculation.

Keep the flags off for general deployment. See the [open tasks](../../ROADMAP.md#open-tasks).
