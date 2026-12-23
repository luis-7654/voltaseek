# Wave 4 and 5 on the production engine · Dec 23, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Tokens a second per user, production at 12:06 and at 19:15 UTC. Solo code 79.8 to 83.5, solo reasoning 52.6 to 57.0, solo edits 148.0 to 152.6, two users 43.3 to 44.5 each, three users 29.7 to 31.7 each. Separate test windows.">
</picture>

Production runs `a98164d` since 19:15 UTC. The two bars come from different windows (`w115`, `w119`) with a restart in
between, so differences of a few percent are uncertain. Only the comparisons below were made inside one window.

## Speed now

Tokens/s per user, three passes in `w119` with production's settings, 128 tokens a prompt.

| Workload | Tokens/s |
|---|---:|
| Solo code | 83.5 |
| Solo reasoning | 57.0 |
| Complete solo edits (one pass, 3 edits) | 152.6 |
| Two reasoning users | 38.5 |
| Two users, code and reasoning | 44.5 |
| Three users, code and reasoning | 31.7 |
| Cold prompt, 13,282 tokens | 1,367 |
| Cold prompt, 99,314 tokens, two users writing beside it | 1,385 |

## Which switches help

Time a round against the same prompts without the switch, trimmed mean. `±` is the standard error over prompts.

| Switch | Passes | 1 user | 2 users | 3 users |
|---|---:|---:|---:|---:|
| **`TLLX_LIVE_smt_sched=1`** (`w119`) | 3 | −1.1 % ± 1.5 | **−5.9 % ± 1.7** | −0.5 % ± 3.2 |
| `direct_ring`, `ar2_one=1`, `q6r_v5` and `smt_sched` together (`w118`) | 3 | +1.3 % ± 1.9 | +1.3 % ± 3.3 | +0.3 % ± 0.9 |
| `MAYA_DS4_IQ_REPACK=1`, across a restart (`w118` → `w119`) | 3 | +1.3 % ± 1.5 | +3.6 % ± 2.3 | +1.0 % ± 1.8 |

- **On in production:** `smt_sched`, and from Wave 4 `router_fast=3`, `hc_msn=2`, `tp_balance=5` and `lane_tail=1`.
- **Left off:** `direct_ring`, `ar2_one`, `q6r_v5`. In two single passes `direct_ring` and `ar2_one=1` were 1.5–2.9 % faster
  for one and two users and 1.5–1.7 % slower for three. A switch by number of users is the next idea.
- **`IQ_REPACK` brings nothing.** Its kernels take 28–46 % fewer instructions, and the rounds are no shorter. It is still on
  in production, because turning it off needs a restart.
- The first pass after a restart is slow. The two single passes of `w118` started with the baseline and showed 1–3 % for one user with
  every switch; the three pairs after them did not.

## A bug fixed

`ar2_kernel`, the all-reduce between the GPUs, compared its sequence words as signed numbers. A word 2^19 all-reduces old
counted as a new one, so after minutes of small windows a larger one could sum rows that were not written yet. Whether that
ever changed an answer is not known. Every earlier version has it. Fixed in `1475fa1`.

## Checks

- Each new GPU kernel is compared with the one it replaces, bit for bit, on both cards at load or when its switch goes on.
  All passed. `tp_balance` has no such check: it moves partial sums between the cards and may change FP16 rounding.
- 23 of 24 checkable tasks right, no error lines, 14,255 expert checksums right.
- After the 99,314-token prompt 103 MiB were free on GPU 0 and 515 MiB on GPU 1.
- Three of the 24 tasks ran at 7–9 tokens/s: Engram waited 160–250 ms a round for the SATA SSD.

`main` holds `8eef597`, two small kernel changes after production's `a98164d`. They are built and tested in CI, not yet run on the V100s.

[rounds.csv](rounds.csv) has every group and pass (synthetic prompts, counters only), [current.json](current.json) the table's values.
