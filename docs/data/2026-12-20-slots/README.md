# Three slots on two V100s, 20 December 2026

[Sanitized runs](runs.jsonl) · [Earlier precheck](precheck.jsonl) ·
[Probe](../../../engine/tools/window/probe_slots.py) · [Recompute](report.py)

## Setup

DeepSeek V4.1 Flash 1214, UD-IQ1_M, TP2, 262144 tokens per slot. The bridge
streamed synthetic requests directly on loopback during a drained window.
Temperature 0, seed 4242, reasoning off. Prompts are in the probe. No user
messages, account data, raw completions or credentials are in these records.
The initial precheck includes six groups from before a process inspection
race aborted startup verification. The original two-slot service was restored.
The main series starts after a fresh drain and verified backup.

Use `python3 -B docs/data/2026-12-20-slots/report.py` from the repository root.
It prints the round-weighted mean, median, p90 and a request bootstrap 95%
interval, mean committed tokens per round, draft acceptance, TTFT median and
sum, and per-slot minimum, nearest-rank p10 and mean for complete intervals.
An interval based on one request collapses to a point. These samples are too
small for a reliable estimate of a production percentile.

* `clients` is in prompt order. `requests` follows engine completion order.
  Slots can change between runs. Text and top-five logprob fingerprints are
  compared by client. The probe never pairs these arrays by position.
* Estimate rounds per response as generated minus accepted drafts, including
  the first token. Engine-wide `anatomy` timers can cover multiple clients.
  Shared counters can count one GPU step for each participant. Never add
  overlapping `schedules` or read shared wall time as per-request latency.
* For simultaneous rates, divide each slot's count by five. Use only complete
  windows with every target slot decoding. The total is the mean of their
  simultaneous sums. A request average can include a faster solo tail.
  `tok_s` in the report is output divided by summed request decode time.
* Per-request TTFT includes the bridge. On a staggered start each client's
  timer starts after its delay. No measurement includes the public gateway.
* Keep `MAYA_DS4_FLY_WINDOW=0` for the diagnostic runs. The production probes
  use the previous production FLy setting of 1. GPU tracing is off. No single
  standalone full-logit test, long-context stress run or quality suite was
  performed in this window.

## Reproduction

Run the probe inside the isolated bridge after prewarm with an unused label.
For example, the following command collects the three coding responses with
the current settings. Use a drained instance and a separate slot volume.

```sh
python3 -I probe_slots.py code-b3 --clients 3 --code --tokens 768
```

The startup control is 9442c12 with two slots. The test binary is 93cb04c
([Broadwell build](https://github.com/luis-7654/voltaseek/actions/runs/50672632496)).
It used a separate volume for prompts with the existing expert profile,
plugins and live settings. Both boots used the same context ceiling and
`MAYA_DS4_SLOT_RATES=1`. The two-slot boot placed 1558 and 1555 experts in
VRAM, the three-slot boot 1497 and 1494. Per-GPU cache use rose from 0.50
to 0.74 GB. Free memory just after prewarm was 1109/523 and 1281/687 MiB
respectively. The placement change confounds cross-boot comparisons.

| Labels | Work and switches |
|---|---|
| base*, warm2, check2 | Previous binary, then the new binary with the new options off. `check` requests include 144 tokens of top-five probabilities. |
| solo-a*, solo-b* | Orchard, 384 tokens. B enables `tp_balance=1` and `lane_combine_side=1`. |
| pf-i-x, follow-i-x | Read 4171 fresh tokens, then reuse 4173 and append 364. A fresh tag identifies each arm. x is `DS4_FLOW_X_ROWS`. |
| pair-a*, pair-b* | Orchard and Python, 512 each. B sets `MAYA_DS4_DRAFT_FAIR=1` and `TLLX_LIVE_multi_finish=1`. plan and finish test each alone. |
| iq-a*, iq-b*, iq-code-* | Mixed pair or Python solo, 384 tokens each. A is `TLLX_LIVE_iq1_pf=1`, B is 0. |
| triple-unsplit, triple-a*, triple-attn | Add an orchestra essay. A enables `TLLX_LIVE_multi_pipe=1`. attn adds `TLLX_LIVE_multi_pipe_attn=1`. |
| triple-b*, triple-check | The attention settings plus both pair options and `TLLX_LIVE_multi_balance=1`. |
| triple-stagger | Same as B. The last client sends a longer prompt three seconds later. |
| code-solo, code-a2/b2, code-a3/b3, code-attn3 | One Python task at 512, or distinct Python tasks at 768 each. A uses defaults, B the full options at that concurrency. attn3 uses only pipe and attention. |
| repeat3, split3, split-attn3 | Repeat the unsplit check, then pipe alone and pipe with attention. |

## Results

The table pools A1 and A2 and B1 and B2 separately where both exist.
The last column counts simultaneous five-second intervals where **all**
participants reached at least 40 tok/s. All three-slot trials missed 50 too.

| Arm | Estimated ms/round | Tokens/round | Drafts kept | Simultaneous total tok/s | All ≥40 |
|---|---:|---:|---:|---:|---:|
| Solo A | 49.53 | 1.666 | 59.4% | — | — |
| Solo B | 53.29 | 1.710 | 57.9% | — | — |
| Mixed pair A | 76.45 | 2.151 | 71.3% | 61.30 | 0/4 |
| Mixed pair B | 73.80 | 2.219 | 73.1% | 59.45 | 0/4 |
| Python pair A | 100.49 | 4.063 | 88.7% | 79.47 | 1/3 |
| Python pair B | 110.22 | 4.243 | 86.1% | 75.87 | 0/3 |
| Mixed three unsplit | 89.91 | 1.757 | 76.2% | 55.07 | 0/3 |
| Mixed three A | 81.01 | 1.926 | 73.3% | 70.20 | 0/4 |
| Mixed three with attention | 76.80 | 1.882 | 74.0% | 72.10 | 0/2 |
| Mixed three B | 82.80 | 1.932 | 75.0% | 67.55 | 0/4 |
| Staggered B | 127.93 | 1.874 | 68.4% | 28.87 | 0/3 |
| Python three unsplit | 141.73 | 3.287 | 88.8% | 62.73 | 0/6 |
| Python three B | 144.05 | 3.759 | 84.6% | 73.60 | 0/5 |
| Python three with attention | 122.42 | 3.545 | 88.7% | 81.00 | 0/4 |

The full combination improves three-stream capacity relative to unsplit in
these samples. Pipe and attention alone were faster in the single Python
comparison. The two repeated mixed pairs do not establish an incremental
benefit from the full combination over pipe alone. There is no evidence for
a steady 40–50 tok/s per slot. Across the 34 full intervals with three active
slots in the performance probes (448 or more tokens per request, including
the production check), zero met the 40 tok/s floor on all three.

IQ1 prefetch on/off gave 70.07/70.58 ms per estimated mixed round, 2.204/2.122
tokens per round, 69.7/75.0% acceptance and 60.0/57.6 simultaneous tok/s.
Solo Python gave 60.56/66.40 ms, 3.282/3.640 tokens, 80.3/74.6% and 54.20/54.81
tok/s. The four responses per prompt had matching text. Keep the existing
prefetch setting.

With row selection on/off, fresh reads took 3520/3173 and 3102/3246 ms.
The direction reversed. The four follow-ups reached first content in
1529, 1575, 1580 and 1527 ms. These measurements do not separate storage,
model work and bridge latency. No new NVMe was installed in this test.

## Output checks

At two slots the control and previous binary agreed on text and top-five
probabilities. The solo and pair candidates also matched their corresponding
checks. At three slots the unsplit check differed on every response from the
full combination. Repeating unsplit after the coding prompts also differed
from the first unsplit run, with less prefix reuse. The three split paths
(pipe alone, pipe with attention, full combination) matched one another on
all three 144-token probes including top-five log probabilities. This leaves
the source of the unsplit divergence open. Global bit parity is unproven.

## Production check, 20:58–21:00 UTC

The original service was restored after the diagnostic window. A separate
drain and backup preceded activation of the full three-slot options with
the production slot volume and FLy at 1. The health assertion, backend
capacity and Console worker now all expect three. Admission reopened after
native receipts and the worker heartbeat were healthy.

* `prod3-code` ran three distinct Python tasks at 512 tokens each. The estimated
  mean was 143.52 ms per round at 4.163 tokens per round and 92.0% acceptance.
  The response rates were 29.41, 29.78 and 27.89 tok/s in completion order.
  The simultaneous total averaged 84.73 tok/s over three full intervals.
  Minima by physical slot were 27.2, 23.2 and 23.4 tok/s. None of the three
  intervals reached 40 tok/s everywhere. Median TTFT was 156 ms.
* `py-a1-0` through `py-b2-1` used the first and second Python prompt
  (`--code --offset 0` and `--code --offset 1`) separately with 320 tokens
  and top-five probabilities. Each arm followed a 64-token warm-up. A sets
  `TLLX_LIVE_tp_balance=0`, B sets 2. B reduced estimated round time from
  64.56 to 59.65 ms but reduced draft yield from 3.867 to 3.488 tokens per
  round. Decode fell from 59.90 to 58.47 tok/s. The comparison changed
  direction on both tasks. Text fingerprints also varied between control
  repeats with production FLy, so this is not an exact replay.
* The eight 320-token probes recorded 608 split graph hits and 16 captures.
  The four warm-ups added 28 captures. The `split` counters in the JSON
  come from the matching engine lines for these serial requests. The
  [solo graph policy](https://github.com/luis-7654/voltaseek/pull/59) was
  proposed afterwards. It was absent from the measured build.
