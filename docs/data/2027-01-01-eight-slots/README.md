# Eight-slot release check · January 1, 2027

[Wave 20](https://github.com/luis-7654/voltaseek/commit/cfaf70745087a3754884c898daa8f2b98a59c266)
and [Wave 21](https://github.com/luis-7654/voltaseek/commit/0d3bf141d3743845b713312fe968c42600fc8c29)
served the same synthetic inputs on two 16 GB V100s at 150 W each, with
38 pinned Broadwell workers. The engine and local HTTP bridge ran on the
production machine with public admission closed. No client or billing data
is included.

## Deployed image · 10:07 UTC

[Confirmation groups](confirmation.csv) after restoring all production
settings. Eight-slot code rates were 16.96 and 18.87 tok/s per user, with
a mean of **17.92**. Reasoning rates were 11.69 and 12.14, averaging **11.92**.
The lowest individual rates were 14.13 and 8.69. One reasoning stream
paused for 9.23 s. Solo code reached 81.53 and reasoning 65.57 on one
prompt each. This check followed the fixed-routing diagnostic. Cache state
and warm-up differed from the first run, so keep the two samples separate.

## Initial comparison · output tokens/s per user

| Users | Workload | Wave 20 | Wave 21 | Change |
|---:|---|---:|---:|---:|
| 8 | Code | 17.41 | 18.68 | +7.3% |
| 8 | Reasoning | 11.53 | 11.57 | +0.4% |
| 1 | Code | 66.23 | 68.87 | +4.0% |
| 1 | Reasoning | 61.80 | 63.83 | +3.3% |

Eight-user rates include only rounds with all eight users decoding. Each
slot contributes its committed tokens divided by its elapsed time in those
rounds. Average the slots, then the two runs with equal weights. Solo rates
use generated tokens divided by request decode time, one prompt per category.

| Full occupancy | Wave 20 code | Wave 21 code | Wave 20 reasoning | Wave 21 reasoning |
|---|---:|---:|---:|---:|
| ms per round | 275.22 | 261.59 | 257.73 | 260.76 |
| Output per round | 4.77 | 4.88 | 2.97 | 3.01 |
| Accepted drafts per round | 3.77 | 3.88 | 1.97 | 2.01 |
| Verified rows per round | 5.98 | 5.99 | 5.74 | 5.76 |
| Rounds per slot | 25.00 | 29.50 | 42.00 | 41.50 |
| Slowest slot, tok/s¹ | 14.36 | 14.19 | 9.79 | 9.22 |

¹ Mean of the two group minima. [Individual groups](groups.csv) also show
whole-request rates, first-token delay, longest stream gap and CPU time.
Request-level timing includes partially occupied rounds. CPU work overlaps
GPU work and the CPU-lane counter does not measure exposed GPU wait.

## Protocol and limits

Both arms used a three-client warm-up and a separate greedy probe with
approximate verification disabled. After restoring the serving settings,
each arm ran solo code and reasoning, then two repetitions of eight code
and eight reasoning requests. Output was capped at 192 tokens. Code used
temperature 0, reasoning used temperature 1 with fixed seeds. Both used
the same input order and [production configuration](../../PRODUCTION.md).
The full workload repeated prompts, so the two groups are not independent.
Wave 20 was already running. Wave 21 started from a regenerated expert profile.
Cache state, expert placement and request order within a group could differ.
This is a short A/B check with no reversed order or long-context test.
It cannot isolate the contribution of the CPU kernels.

## Correctness checks

- The 32-token greedy probe matched on 0/8 output hashes,
  0/8 token sequences and 0/8 top-five log-probability
  fingerprints. The probe used three solo requests, a pair and a trio.
- 0/34 timed outputs matched. Sampling and approximate verification
  were active for the reasoning workload. Input fingerprints matched for all 34.
- On eight separate tasks with checkable answers, Wave 20 solved 7/8
  and Wave 21 solved 8/8. Respectively 1 and 0 reached
  the 1,100-token limit. The harness used three clients and low reasoning effort.
  This small check cannot establish general quality equivalence.

[Timing counters and fingerprints](counters.jsonl) · [Task scores](quality.jsonl) ·
[Offline CPU replay](../2027-01-01-broadwell/dual/)

Run `python3 analyze.py` in this directory to reproduce the group table and
chart inputs. Use `python3 ../../pr-charts/render.py comparison.json` for the PNGs.

## Why the first launch rolled back

The first comparison started with different expert placements. Even after
using one saved profile and disabling swaps before prewarm, each binary
reproduced only five of its own eight solo token sequences. The serving
profile has a timing-dependent expert budget (`skip_auto`). Fixed placement
alone leaves that budget active.

The final diagnostic used the same saved profile, placement fingerprint
`252dc7ea25545c35`, and [fixed routing](../../WINDOW.md#matching-cpu-builds-across-restarts)
on each build. Both runs warmed the same eight inputs before two solo passes
and two mixed passes. A mixed pass consists of three single requests, a pair
and a trio. The diagnostic covered 32 generated tokens per input and five
alternatives at each position. The serving profile was restored for speed tests.

| Comparison, matches out of eight | Tokens | Tokens and FP32 log probabilities |
|---|---:|---:|
| Fixed placement only, Wave 20 solo repeat | 5 | 0 |
| Fixed placement only, Wave 21 solo repeat | 5 | 0 |
| Fixed placement only, Wave 20 vs Wave 21 solo | 4 | 0 |
| Fixed placement only, Wave 20 vs Wave 21 mixed | 2 | 0 |
| Fixed routing, Wave 20 solo repeat | 8 | 8 |
| Fixed routing, Wave 21 solo repeat | 8 | 8 |
| Fixed routing, Wave 20 vs Wave 21 solo | 8 | 8 |
| Fixed routing, Wave 20 mixed repeat | 8 | 5 |
| Fixed routing, Wave 21 mixed repeat | 8 | 7 |
| Fixed routing, Wave 20 vs Wave 21 mixed | 8 | 5 |

[Input, output, token and probability fingerprints](diagnostic.csv).
The mixed differences were also present within each build. The diagnostic
changed several routing options together, so it cannot identify one cause
for the original mismatch. It does not establish bitwise equivalence for
arbitrary concurrent requests.

One Wave 21 restart was rejected before measuring. A periodic CPU policy
service changed the effective CPU mask during startup. Only 26 distinct
target CPUs were occupied. The retry started after that service finished,
confirmed the effective mask twice and checked all 38 pinned workers. It
reused the preceding Wave 20 reference after verifying its file hashes.
