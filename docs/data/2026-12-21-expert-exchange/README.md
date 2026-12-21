# Expert exchange, solo copying and host tuning · Dec 21, 2026

[Runs](runs.jsonl) · [Recompute](report.py) · [Engine 0aaf168](https://github.com/luis-7654/voltaseek/commit/0aaf1684e4bf4b84a395b7a50d9ab467a7636008) · [Production settings](../../PRODUCTION.md)

## What changed

Since 23:16 UTC production exchanges experts between RAM and VRAM while it
runs and copies unchanged text in solo edits. Two host changes came first.
The engine has CPU priority over the other containers, and its rarely used
experts moved to the slow part of the memory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="decode-dark.png">
  <img width="720" src="decode-light.png" alt="Tokens/s per user before and after. Solo code 64.9 to 69.4, solo reasoning 41.8 to 42.4, complete solo edits 92.9 to 142.1, two reasoning users 27.9 to 30.9, three users 21.9 to 23.3.">
</picture>

## Expert exchange

The engine starts without `--no-expert-cache` and with `DS4_SESSION_SWAP=1`
and `DS4_SESSION_SWAP_PREFILL=1`. An expert that the current conversations use
more often replaces a colder one in VRAM.

| Workload | Prompts | ms/round | Change | CPU lane ms | Experts on the CPU | Tokens/round | Tokens/s per user |
|---|---:|---:|---:|---:|---:|---:|---:|
| Solo code | 8 | 73.8 → 71.5 | −3.0 % (−4.9 to −0.9) | 57.1 → 49.0 | 22 → 18 % | 4.78 → 4.97 | 64.9 → 69.4 |
| Solo reasoning | 8 | 76.1 → 74.1 | −2.5 % (−4.5 to −0.6) | 50.7 → 42.2 | 19 → 15 % | 3.17 → 3.14 | 41.8 → 42.4 |
| Two reasoning users | 2 pairs | 109.9 → 99.9 | −9.1 % | 87.7 → 66.8 | 20 → 15 % | 3.07 → 3.09 | 27.9 → 30.9 |
| Three users | 3 groups | 141.1 → 125.6 | −10.7 % | 114.7 → 85.5 | 19 → 14 % | 3.10 → 2.92 | 21.9 → 23.3 |

Before is one run on `a8b3e5f` with the host changes in place, after is two
runs on `0aaf168` after a restart. The intervals resample prompts. The answers
differ because greedy output depends on which experts sit in VRAM. Part of the
higher code rate comes from more tokens per round, not from shorter rounds.
The gain grows with the number of users because the CPU lane sets their round.

## Copying in solo edits

`MAYA_DS4_SOLO_COPY=1` proposes text from the prompt outside of reasoning.
Three complete edits, two runs each, both with expert exchange.

| | ms/round | Tokens/round | Tokens/s |
|---|---:|---:|---:|
| Off | 61.6 | 5.97 | 97.0 |
| On | 102.7 | 14.56 | 142.1 |

Rounds take longer because they check more tokens. All three texts match the
ones before the change. The model itself missed the requested edit in one or
two of three cases in every setting, with and without copying. The check after
the rollout reached 128.1 tok/s.

## CPU priority

All containers had the same CPU weight, and 40 of the engine's 52 CPUs also
serve other containers. With 24 busy threads in another container and the same
answers, a round took 596 ms at the default weight and 165 ms with
`cpu_shares: 262144`. The same four prompts took 95 ms without load. A shorter
scheduler slice (0.1 ms) made rounds 10 % longer and was dropped.

## The slow part of the memory

Each CPU has five DIMMs on four channels. The memory that only the fifth DIMM
backs, physical 66–82 GB on node 0 and 146–162 GB on node 1, delivers about
15 GB/s instead of 47. Most CPU experts of layers 34–39 happened to be there.
A helper swapped those pages with the ones of the least used experts through
`move_pages`. Files, addresses and contents stay the same, and all 14,122
expert checksums matched before and after.

| Same answers, four prompts each | ms/round | Tokens/s |
|---|---:|---:|
| Code | 76.8 → 73.3 (−4.6 %) | 60.2 → 63.1 |
| Reasoning | 79.1 → 75.5 (−4.5 %) | 43.4 → 45.5 |

The placement survives a restart of the engine, not one of the host. Equal
DIMMs on all channels would remove the problem. A first attempt moved both
nodes at once from one CPU and stopped half way. It gained nothing.

## No gain

Letting GPU 0 wait for the CPU lane in hardware (branch `claude/hw-wait`)
changed two-user rounds by −0.3 % and three-user rounds by +2.5 % against the
two warm control runs. The first control run was slower and is excluded there.
It stays off.

## Method and limits

Synthetic prompts, production sampling and FLy, admission closed and drained.
160 or 256 output tokens per request, complete edits up to 2,600. Rows with
several users count only rounds in which all of them were decoding. The sets
are smaller than the [20–30 prompts](../../WINDOW.md#paired-workloads-and-decode-rates)
of the protocol, and only two or three groups cover several users. Compare
within a table. `report.py` prints every table from the raw counters. The
records hold counters and output fingerprints, no text.
