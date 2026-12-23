# Direct launches and prompt memory on two V100s

On Dec 22, 2026, direct launches sped up all four solo comparisons. With the
same prompt memory available to experts in both modes, latency fell from
80.7 to 69.8 ms per round. Verification accounted for most of the difference
(72.3 to 61.6 ms, round weighted). Drafting took 4.3 and 4.2 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Solo throughput in tokens per second. Overall 49.3 to 56.3, Python 60.8 to 68.1 and reasoning 41.5 to 48.0.">
</picture>

## One user, production build 93773d2

[Timing counters](w105.jsonl) · [Edits](w107.jsonl) · [Task scores](tasks.jsonl) · [Recompute](compare.py)

Four Python prompts at temperature 0 and four reasoning prompts at temperature
1, 96 tokens each. The order was ABBA ABBA, A = graph replay (`raum`),
B = direct launches (`beide`). Both used one stream on each V100 and the
temporary expert cache. The test ran between production requests. All 64
observations count. Prefix reuse was balanced in count, with placement and
cache contents free to evolve. The paired bootstrap gives +9.0 to +19.2%
across these eight prompts. Longer workloads may differ.

| Workload | Graphs, tok/s | Direct, tok/s | ms/round | Output/round | Accepted drafts/round |
|---|---:|---:|---:|---:|---:|
| All | 49.3 | 56.3 | 80.7 → 69.8 | 3.98 → 3.93 | 2.90 → 2.85 |
| Python | 60.8 | 68.1 | 76.6 → 64.1 | 4.65 → 4.36 | 3.59 → 3.30 |
| Reasoning | 41.5 | 48.0 | 83.8 → 74.5 | 3.48 → 3.58 | 2.38 → 2.48 |

| Prefix | Requests per mode | Decode tok/s | Median time to first token |
|---|---:|---:|---:|
| No reuse | 16 | 47.7 → 55.8 | 599 → 578 ms |
| Reused | 16 | 51.1 → 56.9 | 120 → 96 ms |

Including all client time, throughput rose from 41.3 to 46.4 tok/s. The
fraction of offered drafts accepted fell from 60% to 58%. Faster rounds
explain the improvement.

The separate rollout check ran twelve scored tasks per mode, one at a time,
then three full edits per mode. Graphs scored 10/12 and direct launches 11/12.
One graph answer hit the 1,100-token limit. Both reproduced two edits exactly. Decode on the edits rose from 132.1 to
143.0 tok/s. This small check cannot establish parity or a quality gain.
The first attempt (w106) repeated a task due to a loop variable collision.
It stopped before switching modes. The replacement verified all twelve distinct
task indices. Direct launches stayed on from 08:19:53 UTC.

## Multiple users

The following values are **aggregate tokens/s while all slots in a group
are decoding**. Each comparison has its own baseline. Host load changed
between runs. Adding the percentages would overstate what we know.

| Change | Users | Before → after | Relative change (95% interval) | ms/round | Output/round |
|---|---:|---:|---:|---:|---:|
| One stream | 1 | 50.0 → 49.5 | −1.0% (−4.6 to +3.0) | 77.0 → 76.3 | 3.86 → 3.78 |
| One stream | 2 | 66.0 → 74.3 | +12.6% (+8.5 to +16.5) | 89.9 → 79.6 | 5.94 → 5.92 |
| One stream | 3 | 76.1 → 82.2 | +8.0% (+4.6 to +11.6) | 112.9 → 101.5 | 8.60 → 8.34 |
| Temporary expert cache | 2 | 62.5 → 65.9 | +5.5% (−3.7 to +12.0) | 93.6 → 94.2 | 5.85 → 6.21 |
| Temporary expert cache | 3 | 69.7 → 72.2 | +3.5% (−1.6 to +12.6) | 123.4 → 115.5 | 8.60 → 8.34 |

- [w102](w102.jsonl) compared the previous build (`alt`) with local command
  buffers (`neu`), hardware waits (`hw`) and split balancing (`balance`).
  The [NUMA report](../2026-12-22-gpu-near/) explains the slow three-user
  pass. Socket placement alone had little effect on the two-user round.
  We restored the prior build, then retained local placement in both w103 arms.
- [w103](w103.jsonl), d08d5e0, compared the previous stream schedule
  (`heute`) with a single stream per GPU (`eins`). At 7.8 rows per pair
  step, attention fell from 40.3/30.9 ms to 24.1/24.1 ms on GPUs 0/1.
  GPU 0 then spent 11.5 ms waiting for CPU experts, up from 4.7 ms. For
  three users that wait rose from 7.9 to 15.8 ms. A separate restart with
  a 4,352-token prefill chunk (`klein`) under load reduced throughput to
  45.8/70.4/79.4 tok/s and prefill from 1,328 to 1,086 tok/s. We kept 8,704.
- [w104](w104.jsonl), 93773d2, compared one stream alone (`ohne`) with
  the temporary cache (`raum`). Each GPU lends 1.94 GB between prompts.
  About 380 extra experts become available in 0.53–0.63 s alongside decode.
  The CPU share fell from 16.6% to 14.1% for pairs and from 17.5% to 14.0%
  for triples. The throughput effect is uncertain. Background CPU load
  disproportionately slowed the control. Without screening, the apparent
  gains are 7.7% and 22.0%. The cache went live at 08:08 UTC. Its short
  solo trial without the cache is separate from w105.

## Reproduction and limits

Run `python3 compare.py` here to print rates, round statistics, acceptance
and CPU share, and regenerate the chart input. Throughput divides total
tokens by total decode time. For concurrent slots, sum committed tokens and
divide the duplicated elapsed and round counters by the group size. The
mixed tests use four fixed prompt groups each for two and three users, three
passes per mode at 160 tokens per client in w103 and 224 in w104. Solo w103
uses two passes at 160 tokens. These short screens fall below the target of
20–30 distinct prompts. The intervals resample paired prompt groups 2,000
times with seed 1. They exclude systematic load differences.

The original screen drops runs above 1.4 times the within-group median
CPU lane cost per verified row or above 25 ms estimated Engram wait.
It counts each remaining repetition in each arm, so their counts can differ.
The script also prints the unfiltered cache comparison. The raw files
contain synthetic test identifiers, timings, counts and fingerprints only.
