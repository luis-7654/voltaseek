# Wave 16 failed the repeatability check

**Dec 29, 2026 · w138 · two Tesla V100 16 GB cards · DeepSeek V4.1 Flash 1214**

Production resumed on [Wave 14](https://github.com/luis-7654/voltaseek/commit/d64bc02da86b672a46e4ed924e17522e025048d3)
at 03:33 UTC. No switch changed. The [Wave 16 candidate](https://github.com/luis-7654/voltaseek/commit/4c82de416614ced3590e9fbe37fb726e704deaf2)
already differed from the reference before we tried individual switches.

## Why the rollout stopped

Each pass used eight identical inputs with a 48-token cap, greedy decoding, seed 4242, FLy off and adaptive skipping disabled.
Three ran alone, two together and three together. One solo input reused 6,673 of 6,674 tokens.
Every response supplied all 48 token records, with the selected log probability and five alternatives per position.

| Matching responses out of eight | Input | Output | Token bytes | Token bytes and FP32 log probabilities including top five |
|---|---:|---:|---:|---:|
| W14 reference vs. repeat | 8 | 8 | 8 | 8 |
| W14 vs. W16 pass 1 | 8 | 5 | 5 | 0 |
| W14 vs. W16 pass 2 | 8 | 4 | 4 | 0 |
| W16 pass 1 vs. repeat | 8 | 6 | 6 | 6 |

The [W14 diagnostic build](https://github.com/luis-7654/voltaseek/commit/4cebb3de2b8dfe6afd46088d74faf88b928326bc)
prints nine significant digits so binary32 values round-trip. The ordinary serving format rounds to seven digits.
The W14 probe raised the threshold for moving experts. W16 used its temporary parity mode to drain pending transfers
and freeze swaps. Both reported zero swaps and zero room experts throughout the checks. Initial placement could
still differ across restarts. The counters do not establish the cause.

The two disagreements between W16 passes were in the same three-user group. A mismatching fingerprint means at least
one difference somewhere in a response. It gives neither the size of the difference nor the first position.
The runner skipped the individual bit checks and final confirmation runs. **All switch results below are exploratory.**

## Production and candidate timing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="W14 and W16 tokens per second per user. Solo code 107.0 and 124.4, reasoning 64.9 and 70.4, two users 44.3 and 46.4, three users 32.3 and 33.4.">
</picture>

We warmed each build before measuring. Production ran two passes before the first restart. W16 ran one pass
with production settings and the probe disabled. Each pass had 34 requests in 22 groups. All hit the 96-token limit.
In each comparison, [all 34 input fingerprints matched and only two outputs matched](timing-inputs.csv).
The timed runs used production sampling and routing. They are separate from the greedy parity tests.
The rates include different amounts of accepted speculative work and different output sequences.

| Workload | W14 tok/s each | W16 tok/s each | W14 → W16 ms/round | W14 → W16 tokens/round each |
|---|---:|---:|---:|---:|
| Solo code | 107.0 | 124.4 | 44.9 → 41.7 | 4.80 → 5.19 |
| Solo reasoning | 64.9 | 70.4 | 53.8 → 51.5 | 3.49 → 3.62 |
| Two active | 44.3 | 46.4 | 67.8 → 66.0 | 3.00 → 3.06 |
| Three active | 32.3 | 33.4 | 90.9 → 92.7 | 2.93 → 3.09 |

With three users W16 took longer per round but committed more tokens. On ten cold 372–811 token prompts
per pass, median time to first token was 1.421 s on W14 and 1.312 s on W16.

## A long prompt changes the trade-off

For cold prompts of about 99,315 tokens the wide indexer reduced mean time to first token from **51.78 to 48.29 s**.
The two pairs were 52.15 → 48.67 s and 51.41 → 47.91 s. The pooled read rate rose from 1,929 to 2,070 tok/s.
We varied the short prefix to avoid reuse. The input lengths differed by one token between arms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="indexer-dark.png">
  <img width="720" src="indexer-light.png" alt="With a cached 99K prefix the wide indexer increased solo code speed from 102.3 to 114.3 tok/s, reduced solo reasoning from 62.6 to 55.8 and reduced two-user throughput from 51.1 to 42.5 each.">
</picture>

The cached cases reused all but the last input token. Each setting ran twice. One solo code response
ended after 147 tokens, the others reached 160. The cached two-user case lost **16.9%** per user.

## Switch trials on W16

[Paired results for nine candidates](screen.csv) give the relative time saved in each pair. A positive value means faster.
Each pass uses the preceding control in the same series. We average relative changes across groups with equal weight.
The primary metric is first-token latency for the ten cold prompts in `pb`, and round time for the four two-user
and four three-user groups in `eg` and `sc`. The secondary metric is read time or time per committed token.
The interval resamples groups with both repetitions together, using 3,000 draws and seed 138. It excludes
between-boot variation and has no multiple-testing adjustment.

| Trial | Primary time saved, pair 1 / pair 2 | Mean and 95% bootstrap interval | Interpretation |
|---|---:|---:|---|
| Duplex prompt transfers | +1.57% / +4.87% | +3.22% [1.69, 4.86] | Control latency also fell across this series |
| Reuse joined prompt IDs | +1.80% / +2.71% | +2.25% [1.16, 3.36] | Same drift caveat |
| Q6 plane cap | +1.95% / +2.52% | +2.23% [0.98, 3.67] | Both time-per-token comparisons improved |
| Engram cut | +0.73% / +3.79% | +2.26% [−1.61, 6.28] | Interval crosses zero |
| Inline DMA off | +2.63% / +1.75% | +2.19% [0.12, 4.35] | Pair 2 took 1.58% longer per token |
| Sibling steal fix | −3.27% / −4.48% | −3.87% [−7.91, −0.56] | Slower in both pairs |

The three short-prompt controls averaged 1,057, 1,034 and 990 ms. In a separate series with fresh
13.3K prompts, duplex reduced mean time to first token from 6.459 to 6.191 s (four controls, three trials).
Adding joined prompt IDs gave 6.201 s in two runs. For the unsplit pipeline with threshold 11, two-user throughput
rose from 47.6 to 51.4 tok/s each, while three-user throughput fell from 38.1 to 37.3.

## Separate startup experiment

The second W16 start changed memory allocation, placement, prompt processing and scheduling together.
It cannot isolate any one change. The first warmed two-user and three-user rates were 23.1 and 24.8 tok/s each.
A 99,316-token read submitted with two short generations finished with 325 and 139 MiB free on the two GPUs.
Both short streams had a maximum gap of 5.095 s. They finished before the long request decoded,
so this stress test supplies no three-way decode rate.

With Engram cut and duplex enabled on that start, **24/24** verifiable tasks passed with no truncation
(9,946 tokens over 146.1 s, 68.1 tok/s total). Only **1/3** edits reproduced the requested output exactly
after trimming boundary newlines. The other two also ended naturally. W14 did not run these tasks in this window,
so the counts alone cannot attribute a quality change to W16.

## Reproduce the numbers

From this directory, run `python3 -B report.py` and then
`python3 ../../pr-charts/render.py comparison.json indexer.json` with `rsvg-convert` and Liberation Sans available.

- [Raw synthetic counters and fingerprints](groups.jsonl.gz) contain 1,020 groups with 1,863 responses, plus 24 scored tasks
  and their total. Each JSON line is a group or score record. The labels identify the pass, workload and synthetic cases.
  The file omits text, token sequences, per-token probabilities, logs and deployment files.
- [Parity](parity.csv) compares SHA-256 fingerprints of the request (`spec`), text and reasoning (`out`), token bytes
  (`tk`) and token bytes with FP32 log probabilities and ranked alternatives (`lp`). [Checks](checks.csv) reports the scored tasks and edits.
- [Pooled measurements](pooled.csv) use generated tokens over engine generation time for solo requests. For concurrent work
  we use the intervals with every requested slot decoding. Each slot reports the same elapsed time and round count.
  Divide summed commits by the slot count and by elapsed time counted once. Pool across runs before dividing.
  Earlier windows sometimes included partially occupied rounds. A blank rate means no matching interval.
- `base` covers the production passes and the first pass after each candidate start. `x` and `xl` test cached and cold 99K inputs.
  `pf` uses fresh prefixes and `pb` fixed short prompts. `eg`, `sc`, `rm`, `un` and `qc` cover Engram/DMA, individual switches,
  room caching, unsplit thresholds and draft calibration. `k1` and `k2` test combinations on each start. `B` denotes that series'
  control, `K2` combines Engram cut with duplex and `K2room` adds the VRAM room option. Pooled controls include the last control.
  Paired comparisons use only the preceding controls. Warm-ups, switch checks and tracing runs remain in the raw data.
