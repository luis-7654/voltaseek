# How far the fast settings are from the model · Dec 22, 2026

[Scored settings](arms.jsonl) · [Decode runs](runs.jsonl) · [Tasks](tasks.jsonl) · [Recompute](report.py) · [Production settings](../../PRODUCTION.md)

**In short.** Today's settings sit at KL 0.111 from exact routing and pick
another top token for 10 % of the tokens. Three new switches lower that to
0.092, for rounds that take 2 to 4 % longer. They are in the production build
since 04:38 UTC and off until Luis decides.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="kl-dark.png">
  <img width="720" src="kl-light.png" alt="Mean KL to exact routing 0.111 today and 0.092 with the three switches. Share of tokens with another top token 0.101 today and 0.095 with them.">
</picture>

## The question

Production answers with two lossy rules. The router prefers experts that sit
in VRAM (`DS4_ROUTE_PRIOR=0.40`), and the CPU lane leaves out light ones
(`MAYA_DS4_RAM_SKIP_W=0.22`). Exact routing would send 72 % of the picks to
the CPU and take 183 ms for six tokens instead of 65. What the rules cost had
not been measured. The goal was to get closer to the model without slower
decoding.

## How it is scored

The engine with exact routing answered 18 coding, reasoning, German and
writing prompts, sampled at temperature 1, up to 160 tokens each. Every
setting then reads the same 2,709 answer tokens in windows of six, the size of
a verify window for one user. KL is the distance from the exact distribution
in nats per token. "Same top token" says how often greedy decoding would pick
the same one. The milliseconds are the time of a window without drafting.
Compare them only within one test window, because expert placement differs
between starts. The ± is the standard error over the 18 texts. All settings
read the same texts, so the difference between two of them is more certain
than the ± suggests.

## What today's settings cost

| Setting | KL | Same top token | ms/window |
|---|---:|---:|---:|
| Exact routing | 0 | 100 % | 189 |
| Exact decoding, only the prompt rules on | 0.013 | 97.6 % | 186 |
| Preference for VRAM, nothing left out | 0.066 | 92.1 % | 97 |
| Both rules, fixed placement | 0.127 to 0.130 | 89 % | 70 to 73 |
| **Both rules with expert exchange, as in production** | **0.107 to 0.111** | **90 %** | **64 to 72** |

The two rules cost about the same. Expert exchange, live since Dec 21, already
took off a sixth of the KL because more of the wanted experts sit in VRAM.

## Closer for little time

Three live switches compute part of the light experts after all, where they
cost little. All are off by default.

- `TLLX_LIVE_skip_join=1` computes a light expert when the CPU lane runs it
  for another token of the request anyway. The tokens share the unpacked
  weights, so a CPU pick more costs a fraction of the usual time.
- `TLLX_LIVE_skip_size=1` judges light by weight times the expert's usual
  output size. The lane learns the sizes. 90 % of the 4,110 experts it knew
  lie between 0.70 and 1.38 times their layer's usual size.
- `TLLX_LIVE_skip_auto=60` fills the time in which the GPU does not need the
  answer yet. The GPU stamps answers it had to wait for, and the lane learns
  from that how long each layer may take.

| Window 96, with expert exchange | KL | Against today, by text | Same top token | ms/window |
|---|---:|---:|---:|---:|
| Today | 0.111 | | 89.9 % | 71.9 |
| `skip_auto`, two runs | 0.112, 0.108 | −0.001 ± 0.002 | 89.7 % | 68.8, 70.0 |
| `skip_auto`, `skip_join` | 0.099 | −0.013 ± 0.003 | 89.8 % | 69.7 |
| `skip_auto`, `skip_size` | 0.101 | −0.011 ± 0.004 | 90.6 % | 69.3 |
| `skip_join`, `skip_size` | 0.097 | −0.015 ± 0.004 | 90.5 % | 71.7 |
| **All three** | **0.092** | **−0.020 ± 0.006** | **90.6 %** | **71.2** |

These times come from one process with known tokens. Two runs of the same
setting differ by up to 2 %, so this table cannot show a small cost. Real
requests can.

### Real requests

Window 97 on the production build. Answers of 160 tokens, code greedy and
reasoning at temperature 1, settings alternated. The middle one of three passes
counts for each prompt. The range resamples the prompts. With two or three
groups it is the smallest and largest value.

| ms per round | Today | All three | Change |
|---|---:|---:|---:|
| Solo code, 4 prompts | 71.5 | 73.2 | +2.4 % (+1.0 to +3.8) |
| Solo reasoning, 4 prompts | 75.0 | 77.0 | +2.7 % (+1.4 to +3.8) |
| Two users, 2 pairs | 98.5 | 99.6 | +1.2 % (−1.1 to +3.4) |
| Three users, 3 groups | 127.2 | 132.7 | +4.4 % (−0.1 to +9.5) |

Leaving out `skip_auto` saves no clear time (window 98). With `skip_join` and
`skip_size` alone rounds took 0.5 % longer for code, 4.7 % for reasoning, 1.7 %
with two users and 0.4 % with three, counting the two passes after the expert
placement had settled. All three together are the better trade.

The first pass of window 98 came right after 48 unrelated tasks. It ran 28 % of
the code experts on the CPU instead of 18 % and took 89 instead of 72 ms per
round. A change of topic costs speed until the exchange has followed. The
tables of `report.py` include that pass.

`skip_auto` alone was measured in three versions. The first two guessed the
due time and gained more KL (0.109 to 0.098), but the first one made rounds
with three users 6.8 % longer. The final version learns from the stamps.
It held the speed in window 95 and took KL from 0.111 to 0.104 there.

## Which layers matter

Computing five layers exactly while the rest stays as today shows how much
they contribute. Fixed placement, KL today 0.127.

| Layers | KL saved | CPU picks added | KL saved per point |
|---|---:|---:|---:|
| 0 to 4 | 0.006 ± 0.004 | 7.7 points | 0.0008 |
| 5 to 9 | 0.018 ± 0.006 | 6.8 | 0.0026 |
| 10 to 14 | 0.019 ± 0.004 | 6.8 | 0.0028 |
| 15 to 19 | 0.018 ± 0.004 | 6.5 | 0.0028 |
| 20 to 24 | 0.022 ± 0.005 | 6.4 | 0.0034 |
| 25 to 29 | 0.013 ± 0.002 | 6.1 | 0.0021 |
| 30 to 34 | 0.010 ± 0.002 | 5.8 | 0.0016 |
| 35 to 39 | 0.009 ± 0.002 | 5.8 | 0.0015 |

The middle layers count up to four times as much as the first five. Moving
both rules between layers still gains nothing at equal CPU time. Raising them
by 40 % saves only 3 points of CPU picks, lowering them by 40 % costs 16.
Moving only the skip rule (0.35 in layers 0 to 4, 0.18 in 5 to 24, 0.31 in 30
to 39) gave KL 0.094 at 71.6 ms, less than the three switches together.

## Tasks with a checkable answer

Short calculations, dates, orderings and small programs to trace, answered by
three users at once with low effort. The answer is checked by a program.

| Setting | Task set | Correct |
|---|---:|---:|
| Exact routing | 1, first half | 24 of 24 |
| Today | 1 | 47 of 48 |
| `skip_auto`, first version | 1 | 48 of 48 |
| All three switches | 2 | 47 of 48 |

## FLy, the third lossy rule

`MAYA_DS4_FLY_WINDOW=1` keeps a draft token the model rejected when the next
draft fits and the token has at least 2 % of the top token's probability.

| Window 96 | With FLy, three passes | Without, five passes |
|---|---:|---:|
| Solo code, tokens per round | 4.76 | 4.34 |
| Solo code, tokens/s | 64.6 | 56.0 |
| Solo reasoning, tokens per round | 3.32 | 2.90 |
| Solo reasoning, tokens/s | 43.6 | 38.0 |

FLy brings about 15 % more tokens per second for one user. In return about 4 %
of all output tokens are ones the model had rejected (432 in 10,080, read from
a counter that prints every 256 rounds). For comparison, today's routing rules
shift 9.4 % of the probability mass (total variation), 8.5 % with the three
switches. A stricter guard is not measured yet.

## Tried and dropped

| Idea | Result |
|---|---|
| Late experts, added one layer later | KL 0.25 to 0.36, worse than leaving them out |
| Mean output in place of a light expert | KL 0.36 instead of 0.13. The mean explains only 10 to 12 % of an expert's output |
| Weights over the router's own picks | KL 0.131, no change |
| Exchange that counts the router's picks without the preference | KL 0.108, no change |
| Decode flow for one user | same KL, 16 % slower, and 57 fewer experts in VRAM |
| Three layers split 6:3 instead of 3:6 between the cards | no gain in real requests |
| Exchange that counts light picks as 30 % | KL 0.094 at 73.6 ms, no gain over the three switches alone |
| Preference 0.50 with the three switches | KL 0.107 at 70.8 ms |
| Undivided windows, lane stealing, small-batch lane, folded launches | same answers, 0 to 13 % slower |

## Limits

- 18 texts and synthetic prompts. Only window 96 stored KL by text
  (`text_kl`). In the other windows small differences between settings are
  uncertain.
- KL covers the target model with one user's windows. FLy comes on top and is
  not part of this score.
- The tasks are too easy to separate the settings.
- Settings 1 to 5 of window 93 ran with exact routing left over from an aborted
  window. They are marked `excluded` and appear nowhere here. That window also
  split three layers 6:3 between the cards.
- The last setting of window 95 (`p0.25-auto60`, 78.6 ms) ran while the CPU lane
  took 20 % longer per pick than usual. Use window 94 for it.
- Names in the data: `heute` is today, `exakt` exact routing, `auto60` is
  `skip_auto=60`, `three` and `neu` are all three switches, `jz` is `skip_join`
  with `skip_size`, `nofly` is without FLy.
