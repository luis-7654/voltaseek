# Three active slots and solo decode · Dec 21, 2026

[Sanitized records](runs.jsonl) · [Analysis](report.py) · [Probe changes](probe.patch) · [Build](https://github.com/luis-7654/voltaseek/actions/runs/50871823053)

## Three simultaneous requests

The slowest slot reached **15.00–16.52 tok/s** with one trial enabled.
Each of the seven reasoning runs yielded one full five-second interval.
**0 of 7** reached 40 tok/s on all three slots. None reached 50. The
last control was within 0.14 tok/s of the best trial and had a warmer
prompt cache. Keep configuration C. These samples do not justify enabling
any of the ten switches.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="triple-dark.png">
  <img width="720" src="triple-light.png" alt="Slowest slot in shared reasoning rounds. The first control reached 15.32 tok/s, NUMA reached 16.52 and the last control reached 16.39.">
</picture>

The first three rates are physical slots in shared rounds. A prompt
can land on different slots between runs. The last column gives the
slowest rate within the one complete interval. All rates are in tok/s.

| Run | Rounds | Slot 0 | Slot 1 | Slot 2 | Slowest | Slowest over 5 s |
|---|---:|---:|---:|---:|---:|---:|
| First control | 52 | 19.05 | 15.32 | 17.05 | 15.32 | 13.6 |
| Triple head | 50 | 16.01 | 20.01 | 18.15 | 16.01 | 16.4 |
| NUMA HQ | 52 | 18.39 | 16.52 | 20.54 | 16.52 | 14.6 |
| Q6_K triplet | 51 | 15.00 | 17.97 | 19.10 | 15.00 | 15.4 |
| IQ1x direct | 50 | 18.41 | 18.41 | 15.08 | 15.08 | 15.6 |
| IQ1x pair | 51 | 18.46 | 15.86 | 17.50 | 15.86 | 13.6 |
| Last control | 55 | 19.49 | 16.39 | 20.20 | 16.39 | 15.4 |

Accepted proposals, rows verified and output tokens below are means per
slot per shared round. Whole-request decode rates include time with
fewer active slots and are sorted independently. The final two columns
give the longest first-token delay and stream gap across the three clients.

| Run | ms/round | Accepted | Rows | Output | Request tok/s | TTFT (s) | Gap (s) |
|---|---:|---:|---:|---:|---|---:|---:|
| First control | 144.36 | 1.47 | 4.35 | 2.47 | 11.90, 13.73, 18.83 | 4.39 | 4.87 |
| Triple head | 139.95 | 1.54 | 4.51 | 2.53 | 15.36, 16.04, 19.82 | 2.51 | 4.83 |
| NUMA HQ | 133.87 | 1.47 | 4.35 | 2.47 | 14.77, 17.46, 20.22 | 2.47 | 4.46 |
| Q6_K triplet | 138.60 | 1.42 | 4.42 | 2.41 | 14.68, 17.20, 18.90 | 2.60 | 4.82 |
| IQ1x direct | 137.97 | 1.43 | 4.41 | 2.39 | 15.94, 16.77, 17.45 | 2.63 | 4.62 |
| IQ1x pair | 143.42 | 1.48 | 4.46 | 2.48 | 14.50, 16.94, 18.49 | 2.43 | 4.99 |
| Last control | 128.72 | 1.42 | 4.21 | 2.41 | 17.85, 19.51, 19.92 | 0.33 | 4.30 |

- NUMA HQ and the first control produced the same three text fingerprints
  and committed 115, 128 and 143 tokens in 52 shared rounds. Their shared
  durations were 6.96 s and 7.51 s. With 115 tokens on the slowest slot,
  40 tok/s would require those rounds to finish in **2.88 s** or less,
  about 55 ms per round at the same acceptance. This is a target calculation.
- The compact head made 540 draws for 540 offers. The first control made
  738 draws for 542 offers. Removing unused draws still left a 140 ms round.
  Q6_K triplet and IQ1x direct both fell below the first control.
- Only NUMA matched all three sampled outputs of the first control.
  The last control reused 57, 57 and 68 prompt tokens. All earlier
  reasoning triples reused zero. The controls alone differed by 7.0%.
  The graph, NUMA and individual kernel dispatches lack separate hit counts.

## One request

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="solo-dark.png">
  <img width="720" src="solo-light.png" alt="Single request decode. The partial edit reached 104.71 tok/s with copying and 77.71 with the control.">
</picture>

| Run | Rounds | ms/round | Accepted/round | Output/round | Request tok/s |
|---|---:|---:|---:|---:|---:|
| Edit control | 27 | 76.26 | 4.89 | 5.93 | 77.71 |
| Branch | 27 | 69.67 | 4.89 | 5.93 | 85.06 |
| Copy | 11 | 138.91 | 13.36 | 14.55 | 104.71 |
| Code control | 42 | 75.71 | 2.40 | 3.43 | 45.28 |
| Graph | 42 | 71.48 | 2.40 | 3.43 | 47.97 |
| Width | 45 | 69.09 | 2.18 | 3.20 | 46.32 |
| Reasoning control | 98 | 77.13 | 1.59 | 2.61 | 33.87 |
| QCAL | 98 | 70.28 | 1.59 | 2.61 | 37.17 |

- **Copy** kept 92 of 92 copied tokens. Decode fell from 2,059 to
  1,528 ms for the same 160 tokens (+34.8% throughput). All three edit
  requests reused 1,083 tokens and stopped short of the complete edit.
  Check complete edits with varying amounts of reusable code next.
  No branch round was recorded, so the branch timing is inconclusive.
- The graph and width trials reused 40 prompt tokens each. Their control
  reused zero. Width chose three proposals 18 times and five 26 times.
  It cut the number offered from 207 to 188 and needed three more rounds.
- Both reasoning runs produced the same text and accepted 156 of 477
  proposals. No calibration statistics appeared. There is no evidence
  here that QCAL changed a sampling scale.

All ten greedy comparisons matched text and returned top-five fingerprints.
These comprise one binary comparison, five triple switches, two edit
switches and two solo code switches. QCAL used sampling. The screen
did not include the standalone GPU path tests or a pair-vs-solo suite.

## What ran

This short screen used the two 16 GB V100s, two Xeon E5-2680 v4 CPUs,
DeepSeek V4.1 Flash 1214 UD-IQ1_M, full DSpark and three 262,144-token
slots. The [reference](../2026-12-21-verify-prefix/) was configuration C
on `a8b3e5f`. The candidate used the Broadwell binary from
[`96c24d2`](https://github.com/luis-7654/voltaseek/commit/96c24d26f06308a389021a26b07e43d675b0a32f),
the same source tree as [main at 0aaf168](https://github.com/luis-7654/voltaseek/commit/0aaf1684e4bf4b84a395b7a50d9ab467a7636008).
Only the executable changed in the image. [PR 70](https://github.com/luis-7654/voltaseek/pull/70)
added the solo and kernel trials. [PR 71](https://github.com/luis-7654/voltaseek/pull/71)
added the compact triple drafter head and live NUMA control.

Admission closed at 18:53:29 UTC with no active jobs. The individual
checks ran from 18:58:59 to 19:01:33. The service reopened at 19:05:00
after restoring the original image, binary and settings, warming all
three slots and checking readiness. The window lasted 11 min 31 s.

Each comparison starts from C. The candidate ran in one process with
one experimental switch at a time. A change to the live settings can
invalidate graph entries. The prompt cache, slot assignment, expert
placement and generated text can all affect wall time. This short run
cannot establish a repeatable gain. Follow the [paired workload protocol](../../WINDOW.md#paired-workloads-and-decode-rates)
for confirmation.

## Reproduce

Run `python3 -B report.py` in this directory to recompute the metrics.
Add `--charts` to regenerate the inputs for
`python3 -B ../../pr-charts/render.py triple.json solo.json`.
To repeat the screen on a drained test instance, apply [probe.patch](probe.patch)
to a copy of [probe_slots.py](../../../engine/tools/window/probe_slots.py).
The patch also collects solo plan, branching and temperature calibration
counters. Keep one log slice per invocation. Use the script's default
seeds, the same prompts and the live settings from C. Allow both seconds
of the IQ polling interval after changing its overrides.

| Rows in the file | Request options | Extra live setting |
|---|---|---|
| old-code, off-code | `--clients 3 --code --parity --tokens 64` | Reference binary, then candidate with all trials off |
| off-edit, check-branch, check-copy | `--clients 1 --edit --parity --tokens 160` | Control, `MAYA_DS4_SOLO_BRANCH`, `MAYA_DS4_SOLO_COPY` |
| run-before, run-after | `--clients 3 --think --tokens 144` | No experimental switch, before and after the group |
| check-*, run-* for head, numa, q6, iq-direct, iq-pair | Three-client code check as above, then reasoning as above if the check passes | In order, `MAYA_DS4_TRIPLE_HEAD`, `MAYA_DS4_NUMA_HQ`, `MAYA_DS4_Q6K_TRIPLET`, `TLLX_LIVE_iq1x_direct`, `TLLX_LIVE_iq1x_pair` |
| off-solo, check-graph, check-width | `--clients 1 --code --parity --tokens 144` | Control, `TLLX_LIVE_solo_graph_hot`, `MAYA_DS4_SOLO_VERIFY` |
| off-think, check-qcal | `--clients 1 --think --tokens 256` | Control, `MAYA_DS4_SOLO_QCAL` |

Set each listed switch to 1 in its own case. Turn FLy off for the
greedy probes with top-five logprobs. Restore the production FLy setting
for reasoning. Each reasoning client uses high effort and temperature 1.
The bridge streams synthetic requests directly. The recorded fingerprints
cover output text and, where requested, the returned logprob lists.
No prompt text, request IDs, receipt data or credentials are included.

We divide each slot's committed token count by elapsed time in rounds
shared by all three. Every slot records the same duration, so it enters
the denominator once per slot. The five-second monitor counts tokens
only in complete intervals. To qualify, every slot must generate at
least 200 tokens for 40 tok/s or 250 for 50 tok/s in the same interval.
Request rates include any faster tails. Time to first token and gaps
between streamed chunks are separate measurements.
