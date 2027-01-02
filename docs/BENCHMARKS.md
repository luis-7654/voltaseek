# Benchmarks

## Voltaseek Final lossless deployment (5×512K), Jan 2, 2027

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/2027-01-02-voltaseek-final/comparison-dark.png">
  <img width="680" src="data/2027-01-02-voltaseek-final/comparison-light.png" alt="Voltaseek Final vs. previous production A0 on 5x512K across solo, 2-5 users, and 105K long context.">
</picture>

[Report, charts, quality and counters](data/2027-01-02-voltaseek-final/). Isolated drained window
(`final-270102`) on `2× Tesla V100-PCIE-16GB @ 250 W` and dual Xeon E5-2680 v4
(38 pinned workers, `5 slots × 524,288`, `UD-IQ1_M-abliterated` weights),
combining [PR #100](https://github.com/luis-7654/voltaseek/pull/100) (Broadwell AVX2 CPU lane + 74-B `BlockIq1x`),
clean Wave 22 rescue (P0 stability + Block 5a/5b + `F53` SWA fix, excluding AR2-split,
Broadwell `width=4`, and CUDA Graphs), dynamic VMM KV↔expert lending
(`TLLX_LIVE_vram_vmm_lend=1`: +276–292 extra VRAM experts with live zero-OOM
105K KV reclaim), +24 permanent VRAM experts (`DS4_DRAFT_SEED_GPU1=1`,
`DS4_VRAM_SCRATCH=3`, `DS4_VRAM_ARENA=3`), `DS4_PREFILL_ONLINE=1`, and verified
lossless live switches (`sparse_v2=5`, `verify_multi/head`, `engram_cut=0/row/first/pp_cache`,
`DS4_LOOKUP_THINK=1`, `verify_suffix=1`, `vram_rank/heat`, `lane_swiglu_avx2=1`):

| Workload (5×512K) | Previous Prod (`A0` warm) | `B0` (CPU lane + W22 P0/5a) | `L3` (`+vmm_lend=1`) | `L4b` (`+lossless live`) | Gain vs `A0` |
|---|---:|---:|---:|---:|---:|
| Solo · code (`code4`) | 77.0 tok/s (64.3 ms/R) | 86.8 (53.9) | 102.1 (47.1) | **102.7** (47.5) | **+33.4%** |
| Solo · reasoning (`think4`) | 59.9 tok/s (57.3 ms/R) | 60.3 (55.7) | 63.9 (48.1) | **67.8** (48.4) | **+13.2%** |
| Two users (`p2`) | 43.5 tok/s | 43.7 (57.1) | 49.7 (47.9) | **49.9** (47.9) | **+14.7%** |
| Three users (`t3`) | 31.1 tok/s | 30.6 (79.0) | 38.5 (64.6) | **39.0** (63.3) | **+25.4%** |
| Four users (`m4`) | 28.0 tok/s | 29.0 (127.5) | **31.2** (112.8) | 30.7 (119.1) | **+11.4%** |
| Five users (`m5`) | 23.2 tok/s | 24.5 (145.7) | **26.9** (135.3) | 26.5 (140.0) | **+15.9%** |
| 105K code (`lk0`) | 85.2 tok/s (62.6 ms/R) | 99.3 (61.4) | **98.1** (62.2) | — | **+15.1%** |
| 105K reasoning (`lk1`) | 47.5 tok/s (70.9 ms/R) | 53.6 (59.7) | **60.6** (58.7) | — | **+27.6%** |

Cold prefill measured **2,035 tok/s** on 13,278 tokens (`lang`, `B0` vs. `1,927` `A0`)
and **2,211 tok/s** on 104,827 tokens (`kalt100`, `L3`, live VMM reclaim, 0 OOM).
Warm 105K prefix reuse (`lk0`, 33 new tokens) dropped TTFT from `864 ms` to **`734 ms`**.
Checkable quality tasks scored **8/8** (`B0`, 0 truncated; `A0` scored 7/8 with 1 truncation).
Turning `vram_vmm_lend` back off on the same warm engine (`B0-drift`) immediately
reverted `think4` from `48.1–48.4 ms/R` (`10.3%` CPU) back to `56.5 ms/R`
(`16.5%` CPU), confirming a causal −8.4 ms/R win. Production rolled out on
`tllx-ds4-bridge:final-0415ae99ba67` (`cff3d68`) with `MAYA_DS4_Q4X_GB=11`
(pure RAM, no tmpfs punching), `1,770/1,773` fixed + `279` dynamic VMM VRAM
experts, `0` errors, `38/38` pinned, `7.3 GiB` free RAM, and `vram_room=1`
(default).

## Local KV sampler acceptance (PR #99), Jan 1, 2027

[Report and counters](data/2027-01-01-live-kv/). Deployed `tllx-ds4-bridge:flow-2766eba3c8e9`
(`2766eba`, [PR #99](https://github.com/luis-7654/voltaseek/pull/99)) on `5 × 512K`
at 250 W with `DS4_FLOW_DIR` on tmpfs, verifying live 2 × 768 physical 2 MiB page
maps and 5-lane sequence progress counters across concurrent prefill and decode
with zero engine errors.

## Five slots × 512K + 60 GiB NVMe prompt cache, Jan 1, 2027

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/2027-01-01-five-slots-512k/comparison-dark.png">
  <img width="680" src="data/2027-01-01-five-slots-512k/comparison-light.png" alt="Full-occupancy speed: 8x262K tuned vs. 5x512K post-boot.">
</picture>

[Report, charts, confirmation and quality](data/2027-01-01-five-slots-512k/).
Switched production on the Wave 21 binary (`0d3bf14`) from `8 × 262K` (150 W,
`DS4_PAGED_KV_MB=1024`, 16 GiB HDD slot cache) to **`5 × 512K`** (250 W,
`DS4_PAGED_KV_MB=1536`, **60 GiB NVMe slot cache** with all 575 sessions migrated
losslessly). Cold-to-warm `live5` confirmation (192-token cap):

| Workload (`live5`, 5×512K @ 250 W) | Group 1 (cold) | Group 2 (warming) | Mean |
|---|---:|---:|---:|
| Five users · code, tok/s per user | 26.22 (`178.8 ms/R`) | **28.69** (`164.8 ms/R`) | **27.46** |
| Five users · reasoning, tok/s per user | 14.73 (`186.5 ms/R`) | **16.71** (`168.5 ms/R`) | **15.72** |
| Solo · code / reasoning, tok/s | 78.75 / 60.06 | — | 78.75 / 60.06 |

Checkable quality tasks scored **8/8** (`0` truncated, `89.5 tok/s` total across 3 clients).

## Wave 21 tuned eight-slot deployment, Jan 1, 2027

[Report, mirrored ABAB screening, confirmation counters, parity and quality](data/2027-01-01-eight-slots-tuned/).
Enabling Wave 21's boot settings (`DS4_PAGED_KV_MB=1024` reclaiming +157 VRAM
experts, `DS4_ENGRAM_CACHE_MB=1024`, `q3x_iq1x` + `PLAN=gain` + Broadwell
`calibrated.csv`) and seven bit-exact live switches (`q3xgpu`: `lane_q3x=2`,
`iq1x_pf=1`, `iq1x_pair=1`, `gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`,
`draft_preconf_stop=2`, `pipe_pingpong=1`) improved same-window confirmation
over the untuned Wave 21 baseline:

| Workload | Untuned Wave 21 (`before-live`) | Tuned Wave 21 (`final-live`) | All 4 `q3xgpu` runs |
|---|---:|---:|---:|
| Eight users · code | 16.75 tok/s (285.5 ms/R) | **20.25 tok/s** (231.6 ms/R, +20.9%) | **21.07 tok/s** (230.3 ms/R) |
| Eight users · reasoning | 12.21 tok/s (248.5 ms/R) | **13.12 tok/s** (234.4 ms/R, +7.5%) | **13.21 tok/s** (230.4 ms/R) |
| Solo · code | 85.45 tok/s (57.6 ms/R) | **111.56 tok/s** (47.8 ms/R, +30.6%) | **103.16 tok/s** (45.7 ms/R) |
| Solo · reasoning | 60.11 tok/s (48.4 ms/R) | **73.25 tok/s** (44.4 ms/R, +21.9%) | **74.00 tok/s** (43.6 ms/R) |

In mirrored Stage 2 ABAB screening, `q3xgpu` cut 8-user round time by 3.81%
over the tuned boot baseline (`238.5 / 234.3 ms` → `229.1 / 226.4 ms`).
Fixed-routing parity matched **8/8 output hashes, 8/8 token sequences, and
8/8 FP32 top-5 log-probability fingerprints** (`swaps=0`, `room_experts=0`).
Checkable quality tasks scored **8/8** (0 truncated, `90.9 tok/s` total).
Slowest confirmation slots reached 15.65 tok/s (code) and 10.43 (reasoning);
one reasoning stream paused for 8.53 s. Both eight-user rates remain below
the 32 tok/s goal.

## Wave 21 confirmation, Jan 1, 2027

[Six groups on the deployed image](data/2027-01-01-eight-slots/confirmation.csv).
With the original serving settings restored, the eight-user code groups ran
at 16.96 and 18.87 tok/s per user. Reasoning reached 11.69 and 12.14.
The longest gap between streamed chunks was 9.23 seconds. First-token
latency, partial occupancy and the slowest slots matter for client experience.
Both eight-user averages remain below the 32 tok/s goal.

## Initial eight-slot release check, Jan 1, 2027

[Report, individual runs and counters](data/2027-01-01-eight-slots/).
Two groups each of code and reasoning, with eight clients at 150 W per V100.
Rates below count only rounds when all eight slots decoded simultaneously.

| Workload | Wave 20 runs, tok/s per user | Wave 21 runs, tok/s per user |
|---|---:|---:|
| Code | 16.09, 18.74 | 18.23, 19.13 |
| Reasoning | 11.14, 11.92 | 10.99, 12.15 |

Averages rose 7.3% for code and 0.4% for reasoning. Initial expert placement
differed. All eight greedy outputs changed, triggering a rollback. Treat
these results as short samples, with no causal attribution to the CPU lane.

## Broadwell CPU lane, Jan 1, 2027

[Both sockets with 38 workers](data/2027-01-01-broadwell/dual/) ran the
synthetic eight-slot replay in 114.88 and 112.71 ms per step, down from
142.15 and 144.14 ms with Wave 20 base settings. Matched mixed-cache
settings took 101.58 ms, down from 127.15 ms. The three comparisons used
short warm-ups in idle periods. No live throughput or GPU timing was measured.

On four Xeon E5-2680 v4 workers, [the third build](data/2027-01-01-broadwell/limits/)
reduced median CPU time by **28.4–29.8%** across three synthetic eight-slot
sequences with the same benchmark, base switches and 246 MiB cache cap.
The eight-step run took 533.0 ms per step, down from 759.0 ms on Wave 20.
With identical mixed IQ1x/Q3x settings on both arms, time fell from 654.5
to 474.0 ms per step (−27.6%). All 224 timed segments matched by seed.
The replay excludes GPU wait time and user throughput.

The [first build](data/2027-01-01-broadwell/) addressed wide rows.
The [second](data/2027-01-01-broadwell/followup/) changed the Q3x sign
layout. The third shares activation packing and prefetches future rows
in the base path. Use `--check` to see logical block and weight counts
by role, source type, cache kind and token count. These counters also
distinguish few/wide down jobs from the lower-priority IQ2_FAST paths.

Use `--w15 lane_q3x=2,lane_pack=1` for both calibration and replay. Replay
accepts `--recode only_q3x` or `--recode q3x_iq1x`. Add `--nt-gate` to
apply the gain table by token count in both planning and dispatch. An
`--abba` arm can override individual switches.

## December 2026

**Dec 31** · [W145, four to eight clients](data/2026-12-31-w145/). Ping-pong looked promising at four clients. At six and eight clients the differences from the final control were small. PCIe staging in the live comparison reduced throughput.

**Dec 31** · [W143–W144, Engram and Wave 20](data/2026-12-31-w143-w144/). Three long input pairs took 1.8–2.4% less read time with 1 GiB Engram. One sample per length and setting. Both Wave 20 attempts stopped before scaling measurements.

**Dec 30** · [250 W vs 150 W per V100](data/2026-12-30-power150/) on Wave 19.1.
Measured GPU energy together with both CPU packages and DRAM. See the [request counters](data/2026-12-30-power150/runs.csv)
and [paired results](data/2026-12-30-power150/results.txt) for cache exclusions, throughput and uncertainty.

**Dec 29** · [Wave 14 and Wave 16](data/2026-12-29-w138/) · **Dec 26** · [Production speed](data/2026-12-26-production/) · **Dec 25, evening** · [Wave 8](data/2026-12-25-wave8/) · **Dec 23, evening** · [Wave 4 and 5](data/2026-12-23-wave5/) · **Dec 23** · [V100 TP2 decode & prefill switches (`w112`–`w115`)](data/2026-12-23-v100-decode-prefill/) · **Dec 18** · [Warm results, fixed traces and greedy diagnostics](results/2026-12-18/README.md) · [CPU baseline by format](CPU-WORK.md) · [Adaptive switch guide](#adaptive-tp2-experiments)

## W14 stayed in production, Dec 29 (`w138`)

[Report, charts and raw counters](data/2026-12-29-w138/) · [Paired switch trials](data/2026-12-29-w138/screen.csv) · [Bit comparison](data/2026-12-29-w138/parity.csv)

Two warm passes on production `d64bc02` and one on candidate `4c82de4` used the same 34 requests per pass,
capped at 96 tokens. All-user rounds only for concurrent decode.

| Tokens/s per user | W14 production | W16 candidate |
|---|---:|---:|
| Solo code | 107.0 | 124.4 |
| Solo reasoning | 64.9 | 70.4 |
| Two users | 44.3 | 46.4 |
| Three users | 32.3 | 33.4 |

Only two of 34 timed outputs matched per comparison. In the separate greedy probe, W14 repeated exactly
on all eight responses. W16 repeated on six and matched none of W14's complete FP32 fingerprints.
The individual switch trials therefore had no path to rollout. The cause remains open.

The wide indexer reduced mean time to first token on a fresh 99K prompt from 51.78 to 48.29 s.
With a cached 99K prefix it reduced two-user decode from 51.1 to 42.5 tok/s each. Duplex transfers
reduced mean time to first token at 13.3K from 6.459 to 6.191 s. Both results describe W16 trials.

## Production, Dec 26 (`w135`, `w137`)

[Measurements, charts and raw counters](data/2026-12-26-production/) for `d64bc02`, live since Dec 26, 15:03 UTC.

| Tokens/s per user | Wave 8, Dec 25 | Production, Dec 26 | Round time |
|---|---:|---:|---:|
| Solo code | 92.3 | **96.9** | 52.2 → 44.0 ms |
| Solo reasoning | 61.8 | **69.4** | 55.6 → 48.4 ms |
| Two users | 45.4 | **46.0** | 61.1 → 65.7 ms |
| Three users | 37.2 | **36.6** (33.6 with a 12 s disk stall) | 79.0 → 82.1 ms |
| Cold 13.3K prompt | 1,724 | **2,004** | |

The windows used different answer lengths. KL against exact routing is 0.082 (0.092 on Dec 22), 24 of 24 tasks were right.

## Expert placement control for parity tests

In a drained measurement window, set `TLLX_LIVE_trace_parity=1` to drain pending expert swaps
and stop both burst and ordinary cache moves. Mode 2 also prints nine significant digits for
each FP32 token and top-k log probability, enough to round-trip the bits. Mode 0 (default)
restores ordinary swaps and the seven-digit wire format. Disable the room cache and FLy
separately. Warm the probe, require zero swaps and room hits, and compare the same greedy
workloads before and after each candidate. Discard the comparison if either control differs.
Measure speed separately with all probe settings removed.

## Wave 8 production rollout, Dec 25 (`w123`, `w124c`)

Full sanitized counters, charts, screening results, and checks are in [data/2026-12-25-wave8/](data/2026-12-25-wave8/). Live since Dec 25, 15:59 UTC on `3a81da3` (`b170271` on `main`, image `tllx-ds4-bridge:wave8-3a81da33481d`, 0 engine error lines).

- **Same-window `w123` (`prod-ref` Wave 7 live → `w8-win` Wave 8 pooled):**
  - **Solo code:** `59.1 → 52.2 ms/R` (−11.8%), `86.6 → 92.3 tok/s` (peak `103.8`).
  - **Solo reasoning:** `62.3 → 55.6 ms/R` (−10.7%), `54.1 → 61.8 tok/s` (+14.2%, peak `73.1`).
  - **Complete solo edits:** `88.3 ms/R`, **`162.1 tok/s`** (peak `176.2`).
  - **Two users (`p2`, full steps):** `76.4 → 61.1 ms/R` (**−20.1%**, CPU lane `60 → 33 ms`), `39.5 → 45.4 tok/s` per user (`90.9 tok/s` total; mixed `55.1 tok/s` each).
  - **Three users (`t3`, full steps):** `88.5 → 79.0 ms/R` (−10.7%; `w124c` live acceptance `80.6 ms/R`, CPU lane `91 → 59 ms` **−35%**), `31.6 → 37.2 tok/s` per user (**`111.6 tok/s`** total).
  - **Cold prefill:** 13.3K `1,599 → 1,724 tok/s` (+7.9%, `w124c` warm `1,697 tok/s`); 99.3K beside 2 users **`1,639 tok/s`**.
  - **Quality:** 24-task 3-user suite **23/24 correct** (0 truncated, `84.4 tok/s` over 10,075 tokens); 14,256/14,256 expert checksums valid.

## V100 TP2 decode & prefill switches, Dec 23 (`w112`–`w115`)

All new switches are off by default; production stayed on `main-93773d24f85d`. Full sanitized counters, `gpu_trace` breakdowns and `DS4_PP_PROF=1` logs are in [data/2026-12-23-v100-decode-prefill/](data/2026-12-23-v100-decode-prefill/).

- **100% lossless decode (`w115`, paired 2 mirrored rounds `vram` → `best`):** combines PR #84 (`TLLX_LIVE_rows_few=1`, `TLLX_LIVE_q8k_fast=1`), existing `w112` winners (`DS4_AR_POST=1`, `DS4_KV_ONE=1`, `DS4_FIN_FOLD=1`), vectorized combine/routing (`TLLX_LIVE_combine_vec=1`), early Engram prefetch (`TLLX_LIVE_eg_early=1`), sharded Markov sampling (`TLLX_LIVE_mk_sample=1`), fused HC + `q8_planes` (`TLLX_LIVE_hc_msn=1`), and eager router fast-path (`TLLX_LIVE_router_fast=2`) on top of balanced TP VRAM reclaim (`17×3,6 + 23×6,3`, `--reserve-mib 256`, `MAYA_VRAM_LATE_MB=64`, graphs off).
  - **1 user thinking (`think0/3/5/7`, 3.21 tok/R):** `68.0 → 60.9 ms/R` (−10.4%), `47.3 → 52.6 tok/s` (+11.2%; +13.9% vs `w113 alt` `46.2 tok/s`).
  - **1 user code (`code*`):** `66.4 → 57.1 ms/R` (−14.0%), `73.0 → 79.8 tok/s` (+9.3%).
  - **1 user mixed (`kurz2`):** `67.4 → 59.4 ms/R` (−11.9%), `57.4 → 63.4 tok/s` (+10.6%).
  - **2 users sum (`p2`):** `75.8 → 68.3 ms/R` norm. (−9.9%), `74.4 → 86.5 tok/s` (+16.3%; +18.0% vs `w113 alt` `73.3 tok/s`).
  - **3 users sum (`t3`):** `101.9 → 94.5 ms/R` (−7.3%, CPU lane `74 → 62 ms`, −16.2%); `88.3 → 89.1 tok/s` (lower random acceptance `2.72` vs `3.05 tok/R`; `w113`/`w114` measured `92.6–92.9 tok/s` at equal acceptance).
- **Prefill (`w115`, 13,280-token `lang`, `DS4_PP_PROF=1`):**
  - `DS4_PP_AR_POST=1` (100% bit-exact, fuses `hc_post_inplace` into `ar2_kernel`): −34 ms attention + −80–90 ms post (~100–120 ms / +1.2%).
  - `DS4_PP_AR2=2` (FP16 all-reduce wire, same precision as production decode `DS4_AR2_DECODE=2`, off by default): cuts **~1,135 ms** deterministically (`attention` −600 ms, `post` −535 ms), lifting 13.3K prefill from `1,468 → 1,721 tok/s` (+17.2%, pass 1) and `1,551 → 1,762 tok/s` (peak `1,774`, +13.6%, pass 2); client `read_ms` `1,515 → 1,703 tok/s`.
- **Quality (`w115`):** `edit` `148.0 tok/s`, 24-task 3-user suite **23/24 correct** (0 truncated) for both `best` (bit-exact, `80.5 tok/s`) and `ppf16` (`+ DS4_PP_AR2=2`, identical 23 passes and single miss `#7`, `86.0 tok/s`).
- **Rejected & removed:** `combine_peer`, `hc_msn=2` (`share_fn`), `iq1_ldg`, `iq1_rp4`, `DS4_W4_LANE_MEMBER=1`, `moe_skinny`, `MAYA_DS4_EG_JOINT`.

## V100 kernel launches and temporary expert placement, Dec 22

[Measurements, raw counters and analysis](data/2026-12-22-v100-decode/).
Keep `MAYA_DS4_GPU_NEAR=7` at startup and alternate one live setting at a time.
Compare full active groups separately from whole requests. Use the same
prefix state and record background CPU load.

| Live key | Comparison | Result |
|---|---|---|
| `TLLX_LIVE_one_stream` | 0 vs 1 for shared steps, 0 vs 2 solo | +12.6% for pairs, +8.0% for triples, −1.0% solo |
| `TLLX_LIVE_room_cache` | 0 vs 1 with one stream and chunk 8,704 | Lower CPU share, uncertain throughput gain |
| `TLLX_LIVE_solo_eager` | 0 vs 1 with both settings above enabled for solo | 49.3 → 56.3 tok/s, 80.7 → 69.8 ms per round |

## How far the answers are from exact routing

[Measurements, Dec 22](data/2026-12-22-routing-loss/). KL against exact routing on
the same 2,709 answer tokens, with expert exchange.

| Setting | KL | Same top token | ms per window of six |
|---|---:|---:|---:|
| Exact routing | 0 | 100 % | 183 to 197 |
| Dec 22 (`DS4_ROUTE_PRIOR=0.40`, `MAYA_DS4_RAM_SKIP_W=0.22`) | 0.111 | 89.9 % | 71.9 |
| The same with `TLLX_LIVE_skip_auto=60`, `TLLX_LIVE_skip_join=1`, `TLLX_LIVE_skip_size=1` | 0.092 | 90.6 % | 71.2 |

In real requests the three switches make rounds 2 to 4 % longer. They are on in production, where the KL
was [0.082 on Dec 27](data/2026-12-26-production/#quality).

`maya-ds4 --ppl FILE` with `DS4_PPL_ARMS` scores several live-tune files on
the same text in one process and prints KL, top-token agreement and the time
per window for each. The first file is the reference.

```sh
DS4_PPL_STEP=1 DS4_PPL_WIN=6 DS4_LIVE_TUNE=/tmp/live.env \
DS4_PPL_ARMS=exact.env:today.env:candidate.env \
  maya-ds4 --pack ... --gpus 0,1 --tp 2 --ppl text.ids
```

- A line of the text file is `P|ids`. The first P ids are read as a prompt,
  the rest is scored. Let the exact setting write that text, otherwise the
  setting that wrote it looks too good or too bad.
- `DS4_PPL_WIN=6` runs windows of six known tokens, the width of a solo
  round, through the same code as a verify window.
- `DS4_PPL_WARM=ids:file` runs text before the first arm.
- With `--no-expert-cache` the experts stay where they are and the numbers
  repeat to the last digit. With the exchange on, put the arms you compare
  next to each other and run each twice.
- Compare times within one process only.
- The line `texts N:` after each arm lists every sequence's KL. Compare two arms
  sequence by sequence, that is far more certain than comparing two means.

## Expert exchange, solo copying and host tuning, Dec 21

[Measurements and raw counters](data/2026-12-21-expert-exchange/). Live since 23:16 UTC.

| Same prompts, tokens/s per user | Before | After |
|---|---:|---:|
| Solo code | 64.9 | 69.4 |
| Solo reasoning | 41.8 | 42.4 |
| Complete solo edits | 92.9 | 142.1 |
| Two reasoning users | 27.9 | 30.9 |
| Three users | 21.9 | 23.3 |

Exchange (`DS4_SESSION_SWAP=1` without `--no-expert-cache`) lowers the share
of experts on the CPU from 19–22 % to 14–18 %. It shortens a three-user round
by 10.7 % and a solo round by 2.5–3 %. `MAYA_DS4_SOLO_COPY=1` only affects
solo requests outside of reasoning. Moving cold experts out of the fast memory
range saved another 4.6 % on the same answers. Under load from other
containers, CPU priority cut a round from 596 to 165 ms.

## Three concurrent slots, Dec 21

The target is 40–50 output tokens/s **on every slot at once**. Measure
the slowest slot during shared decode and count complete five-second
windows where all three reach 40 or 50. Report how many windows exist.
Keep solo tails, first-token delay and pauses separate. A short screen
can reject an experiment. Use the [paired set](WINDOW.md#paired-workloads-and-decode-rates)
to confirm gains.

In the [Dec 21 screen](data/2026-12-21-triple-head/) the slowest slot
reached 15.32 and 16.39 tok/s in the two controls. NUMA HQ reached
16.52 tok/s. The compact head made 540 draws for 540 offers and reached
16.01 tok/s. All seven complete five-second windows missed the target.
The controls differed in prefix reuse. None of the trials went live.

`MAYA_DS4_TRIPLE_HEAD=1` (default off) only affects three full five-token
DSpark blocks with `DSPARK_FULL` and `VERIFY_PREFIX` enabled. All 15 rows
still pass through the drafter layers. The preselected prefixes alone
go through its final norm, transfer, vocabulary projection and Markov
chains. Token indices, sampler counters, q offsets and the main verifier
keep their layout. With shorter prefixes the `predicted` counter now counts
the draws actually made. For example, 2+3+2 needs seven projections and
draws instead of fifteen. This is a work count, not a latency estimate.

On an isolated engine use `MAYA_DS4_TRIPLE_HEAD=1` with `--multi-check
--parallel 3 --dspark on` and a test prompt. It checks greedy, sampled
and mixed tokens plus exact proposal IDs and probabilities at four prefix
layouts. Compare C and C with only this switch changed. Check output and
top-five parity with FLy off, then measure reasoning with production
sampling. See [the recorded baseline](data/2026-12-21-verify-prefix/).

## Solo decode experiments, Dec 21

The [short solo trials](data/2026-12-21-triple-head/#one-request) found
92 of 92 copied tokens accepted on a partial edit. The same 160 tokens
took 11 rounds with copying and 27 in the control. Complete edits still
need testing. The branch and QCAL counters did not confirm activity.

The [configuration C traces](data/2026-12-21-profile-c/) motivated these
experiments. All switches default to off. Startup reads the `MAYA_DS4_`
name first, then its `DS4_` alias. Use one switch at a time. The
[Broadwell test](data/2026-12-21-solo-verify/) shows a regression on
multi-token IQ1x gate/up jobs. GPU parity and throughput remain unmeasured.

| Switch | Behavior at 1 |
|---|---|
| `MAYA_DS4_SOLO_GRAPH_HOT` | With split graph pipefill, defer the first non-3+3 miss even with space left. Use the existing 16-miss history when full. Prefer evicting an older narrow solo split if the LRU is a recently used 3+3, subject to the existing lane quota. The pool size stays fixed. Live key `TLLX_LIVE_solo_graph_hot`. |
| `MAYA_DS4_Q6K_TRIPLET` | For three planar Q6_K columns up to K=6144, stage Q8 activations in shared memory once per block. Requires `Q6K_X_PLANES`. With `Q6K_QB8` the eight-lane path stages 120 groups. Applies to any matching projection, including multi-client windows. |
| `MAYA_DS4_SOLO_VERIFY` | Use earlier acceptance in this request and phase to choose two, three or five proposals before a full DSpark draw. Score expected output per round cost. Greedy learns costs per width after first use, sampling uses a fixed prior. Probe the full width after short successes and periodically. |
| `MAYA_DS4_SOLO_COPY` | Enable the full-block suffix path with a cap of two, six or ten extra tokens for matches containing at least three, six or twelve committed tokens. Reduce the cap after an observed miss, recover after successful copies. An explicit `LOOKUP_EXTEND_MAX` is honored. |
| `MAYA_DS4_SOLO_QCAL` | Calibrate sampled reasoning on its own per-chain history. Use 2 for measurement only. The existing `DSPARK_QCAL` takes precedence in parallel serving. Leave it off to isolate this experiment. |
| `MAYA_DS4_SOLO_BRANCH` | Run greedy DSpark and a different request-local suffix in one batched trunk pass in parallel serving. Requires an empty, unreserved conversation, at least six matching committed tokens and no queued request. A successful full-block copy takes precedence. |
| `MAYA_DS4_IQ1X_DIRECT` | Read Q8_K activations directly for one-token AVX2 IQ1x jobs. Live key `TLLX_LIVE_iq1x_direct`. |
| `MAYA_DS4_IQ1X_PAIR` | Share Q8 packing and block sums between IQ1x gate and up for one to eight tokens per pass. Live key `TLLX_LIVE_iq1x_pair`. Off by default. |
| `MAYA_DS4_NUMA_HQ` | On the IQ flow lane, quantize contiguous bands of the gate/up result on the corresponding socket pools. Split at independent block boundaries, then wait for every writer. The 2304-wide row splits into four and five Q8_K blocks on two sockets. The same key works in the live-tune file between groups. |

The four DSpark policies need local full-block serving with
`MAYA_DS4_DSPARK_FULL=1`. Copy and branch also need a positive
`--suffix-draft` and request lookup enabled. Both operate outside thinking.
The branch reuses allocated rings and copies the live compressed prefix
on each device. It keeps separate attention and rollback state for both
paths. It can promote the second path only if that path verified the
entire accepted prefix and the correction. No sampled branch or FLy
acceptance on the copied path. Copy cost grows with context and the
second path adds rows. With no empty slot, serving keeps its normal path.

### Isolated verification

Build with tests enabled, then run on isolated V100s with a read-only
profile. The triplet harness checks dispatch, eager vs graph replay and
byte parity with planes and QB8 enabled in both arms. The branch check
forces either winner at each of five divergence positions, checks
top-5, the next draft and the following logits, and fails on a mismatch.

```bash
cmake --build build --target maya-ds4 ds4_q6k_paths_bench ds4_q6k_repack_cpu_test
build/ds4_q6k_repack_cpu_test
CUDA_VISIBLE_DEVICES=0 build/ds4_q6k_paths_bench --triplet
common=(--pack "$PACK" --gpus 0,1 --tp 2 --ids "@$IDS" --profile-readonly)
MAYA_DS4_SOLO_BRANCH=1 MAYA_DS4_FLY_WINDOW=0 DS4_LANE_PIPE=1 \
  build/maya-ds4 "${common[@]}" --no-expert-cache --parallel 2 --multi-check --dspark on --n 128
```

Compare against C, warm ABBA with one change per comparison. Use the
same set of 20–30 prompts, budgets, seeds, sampler, cache state and slots
per arm. Separate code, complete edits and reasoning, with one, two and
three clients. Include a late arrival and a long-context case. Record
round time, accepted proposals and emitted tokens per directly counted
round, output tokens/s, first-token delay and maximum stream gap. Use
`MAYA_DS4_SOLO_STATS=1` for widths, copy counts, branch wins and sampled
overlap statistics. Check greedy tokens, top-5 and rollback first. For
sampling, keep the target chain fixed and report changes in answers and
acceptance separately. Check NUMA with `DS4_CPU_FLOW_CHECK=1` for parity,
then unset that diagnostic for timing. No production switch was changed.

## Configuration C, Dec 21 · CPU and GPU trace

[Raw trace, charts and method](data/2026-12-21-profile-c/). In three short
reasoning runs with one, two and three clients, the visible wait for CPU
results occupied 10.4%, 14.5% and 17.0% of the final GPU synchronization
interval. Each run covered 32 steps at its requested concurrency. The
report separates these percentages from full GPU times and CPU counters.

## Adaptive verification on two V100s, Dec 21

[Raw counters, charts, limits and release checks](data/2026-12-21-verify-prefix/).
On the same binary, enabling `VERIFY_PREFIX` on top of seven native switches
cut the shared round from 115.1 to 97.3 ms for two reasoning clients and
155.0 to 125.2 ms for three. Mean request rates per client rose from 21.04
to 24.25 and 15.51 to 17.88 tok/s. Solo is outside this planner. There
were only two repeats per arm. In a separate [rollout check](data/2026-12-21-verify-prefix/#release-checks)
a late third client saw its first token after 3.37 s. Nine slow rounds
reduced simultaneous throughput to 9.65 tok/s per client.
See the [paired workload protocol](WINDOW.md#paired-workloads-and-decode-rates)
for future comparisons across 20–30 distinct prompts per configuration.

## Five decode candidates, Dec 21

[Design, checks and GPU protocol](data/2026-12-21-engine-five/). All default
to off. Four ran together in D. The expert sharing counter was disabled.
Only `EG_JOINT` and `FRONT_SIDE` had individual greedy checks on this box.

| Switch | Work affected |
|---|---|
| `MAYA_DS4_EG_JOINT` | Eager multi split: the first half's Engram layer projects all window rows. The second half only gates. |
| `MAYA_DS4_HALF_SHARE_STATS` | Start option. Counts experts both halves of a split window use in the same layer (VRAM and CPU lane). |
| `MAYA_DS4_DSPARK_QCAL` | `1`: per-position proposal temperature from the overlaps the verifier measures for nine scales. `2`: measure only. `MAYA_DS4_DSPARK_QCAL_MIN` rows per position before a scale is used (64). |
| `MAYA_DS4_FRONT_SIDE` | Multi-finish split: the next half's Engram, HC and Q-A/KV run on a side stream beside the other half's routing and experts. |
| `MAYA_DS4_VERIFY_COST` | With `VERIFY_PREFIX`: measured round time per slot count and half sizes instead of 7 + rows. `MAYA_DS4_VERIFY_FAIR` caps any slot's predicted loss against the complete layout (0.10). |

Measure in this order: sampler unit test on one V100, greedy parity for
`EG_JOINT` and `FRONT_SIDE`, then `HALF_SHARE_STATS=1` with `DSPARK_QCAL=2`
for statistics, then warm ABBA one switch at a time. `VERIFY_COST` last.

## Solo code edits and prefill during decode, Dec 21

Both ran in [configuration D](data/2026-12-21-verify-prefix/). Both default to off and
accept live overrides between request groups. Set either to `0` to go back
to the existing path. The bare `DS4_` alias also works.

- `MAYA_DS4_FULL_SUFFIX=1` requires `MAYA_DS4_DSPARK_FULL=1`, speculation
  and prompt lookup (`--suffix-draft` positive). In a solo answer, after
  DSpark proposes all five tokens, the engine looks for the same sequence
  preceded by at least three matching committed tokens in this request.
  It adds up to `MAYA_DS4_LOOKUP_EXTEND_MAX` tokens (default 8) within the
  context, generation and 16-row verifier limits. Increase
  `MAYA_DS4_LOOKUP_EXTEND_MIN` to require a longer match. Thinking, other
  active requests, partitioned verification and partial blocks disable
  the extension. The sampled verifier keeps the original five proposal
  distributions. It checks each copied token as a point proposal. FLy
  cannot accept a copied token or use one as lookahead. Wider windows
  cost time even when the first proposals fail.
- `MAYA_DS4_DECODE_FIRST=1` applies to chunked prefill in parallel serving.
  Flush ready tokens before a competing read and reserve the recent decode
  cost for that number of active answers. The remaining time sets the
  prefill piece size. `MAYA_DS4_DECODE_GAP_MS` at startup sets the target
  interval (default 750 ms). A piece is non-preemptible and can overrun,
  even at the 128-row floor. Existing read limits and an explicit
  `MAYA_DS4_READ_SHARE` still apply, including for consecutive short reads.
  Without a share, require the configured round count and repay the previous
  piece in decode time up to one target interval. Smaller pieces can increase
  expert reads and time to first token for the arriving request.

The CPU test `ds4_serve_turn_test` covers edit corrections, verifier limits,
all mismatch patterns at widths 5–15, publication, cancellation and read
pacing. GPU parity and performance require a separate measurement window.

### Measuring the two switches independently

In an isolated bridge with three slots, enable `MAYA_DS4_LOOKUP_STATS=1`,
`MAYA_DS4_READ_PROF=1` and `MAYA_DS4_SLOT_RATES=1` for diagnostics. Run
the [slot probe](../engine/tools/window/probe_slots.py) in A/B/B/A order,
matching placement, starting state and reused-token counts. Change only
one switch at a time. Use a fresh, equal-length stagger tag for each cold
trial. Repeat with warm prefixes separately.

```sh
python3 -I probe_slots.py edit-a --clients 1 --edit --tokens 2048 --parity
python3 -I probe_slots.py sampled-a --clients 1 --edit --tokens 2048 --temperature 1 --seed 4242
python3 -I probe_slots.py fresh-a --clients 1 --code --tokens 768
python3 -I probe_slots.py busy-a --clients 3 --code --stagger 3 --stagger-tag run001 --tokens 768
```

With FLy off, check greedy output and logprob fingerprints, token IDs and
`edit_exact` before timing without `--parity`. Compare sampled quality over
multiple seeds separately. A wider window can change a seeded continuation.
Check `ext_rounds`, `ext_reached`, `ext_kept` and `ext_offered` alongside
wall time and solo TPS. For staggered runs, verify that `busy_reads` shows
the overlap. Report each active slot's worst and p10 full five-second TPS,
the new client's time to first token, and the p95, maximum and count over
750 ms of gaps between nonempty stream events. One event may carry several
tokens. Repeat with `--think` and with three simultaneous arrivals.

## Full drafts, attention and prompt preparation candidates, Dec 21

All switches below default to off. Set one to `1` at a time. The `MAYA_` spelling
takes precedence over the bare `DS4_` alias. The Python switch is read at
service construction. The native switches also accept live tuning between
request groups. Remove overrides and restore the starting environment to revert.

| Switch | Work affected |
|---|---|
| `MAYA_DS4_VERIFY_PREFIX` | With full DSpark enabled, still draw five proposals per eligible slot. Choose 2–5 to verify before drawing, only on complete two- or three-client groups in a 16-row window. Solo and short tails keep the original layout. |
| `MAYA_DS4_MULTI_KV` | Group independent trunk KV ring reads, normalization, backup and writes in one launch. Unsupported layouts and drafter rings keep the old path. |
| `MAYA_DS4_MULTI_KV_SIDE` | In eager three-client split attention with multi-finish, overlap the two-run half's KV work with Q-B. Join the side stream before attention uses the ring. |
| `MAYA_DS4_MULTI_MOE_POST` | Fold the split expert residual into the existing AR2 reduction on the multi-finish stream, keeping rank order and transport. One fewer kernel per half and layer when eligible. |
| `MAYA_DS4_QB_REUSE` | Reuse the normalized query's INT8 output for the single Q6_K_R projection at K=1280 with decode trim bit 2, Q8 batching and X planes. Mismatched inputs take the original conversion. |
| `MAYA_DS4_Q6K_QB8` | Assign eight lanes per Q-B row. Requires Q8 batching, X planes, a single repacked K=1280 job, complete eight-row groups and B=1…16. Works with fresh or reused Q8 inputs. |
| `MAYA_DS4_PROMPT_SPARSE_ROWS` | Schedule only selected input rows for masked CPU prompt experts with compact output. Group sparse reductions by touched token in the original per-token sum order. |
| `MAYA_DS4_EG_HINT_DECODE` | With Engram hints and cache enabled, prefetch the first bounded text piece after prefix selection while a peer decodes and no other reader is queued. |
| `MAYA_DS4_PREFLIGHT_REUSE` | Reuse the raw text token IDs once for matching resolved 1214 inputs in the same bridge boot. Four entries per service, ten seconds of validity. Media, missing admission, disabled memo and memo verification follow the usual path. |

The verification planner tracks the fraction of rounds reaching each proposed
position, separately for thinking and answers. It uses full blocks for the first
eight observations, every 16 rounds and after three consecutive saturated
short rounds. Its approximate cost is seven fixed rows plus the actual trunk
row count, informed by the [full-block comparison](data/2026-12-20-dspark-full/).
This is a heuristic. The sampler still verifies against the original proposal
distribution. A different width can change a seeded stochastic continuation.

### Measurements and release checks

- [Q-B on Volta](data/2026-12-21-qb8/) covers the full CPU comparison
  and sm_70 register usage. Run `ds4_q6k_paths_bench --qb8` separately
  to compare against the existing activation planes on one free V100.
  Measure the switch with `QB_REUSE` fixed before testing their interaction.
- [Synthetic CPU preparation](data/2026-12-21-preflight/) saved 37.3% at
  99,127 tokens across two runs. Bridge preflight reuse stayed disabled in
  the GPU window. Its end-to-end impact on tool requests is still unknown.
- Build `ds4_multi_attn_test` and `ds4_q6k_paths_bench` by name. Run the
  former with `--time` and the latter with `--compact` on a single selected
  GPU. The pre-published AR2 peer in the arithmetic test still requires a
  separate two-device progress and parity check on the running model.
- Check greedy token IDs and logprobs with FLy off against the baseline
  for solo, pair and triple, including slot permutations and context restores.
  Then run warmed ABBA blocks with matched workloads and cache states.
  Measure per-slot p10 and minimum over full five-second intervals as well
  as mean decode rate, accepted tokens, shared round time and GPU memory.
  With `DS4_MULTI_STATS=1`, compare `predicted`, `offered`, `accepted` and
  `verify_rows`. Time the final runs without the GPU trace.
- Compare fresh and repeated tool results at fixed prefix length during
  peer decode. Record client TTFT, peer stalls and CPU expert time.
  The slot probe collects `decode_hint` issue time, lead time, reads,
  readiness and join time including cache insertion. Separate the NVMe
  comparison from software changes.

## Q6_K_R on the production engine, Dec 21

[Results, sanitized data, both earlier attempts and recompute script](data/2026-12-21-q6k-production/).
Two ABAB pairs on `8a9a6fc` kept full DSpark blocks enabled. The solo Python
round fell from 78.31 to 70.08 ms. Two reasoning clients went from 122.33
to 116.30 ms per shared round at 3.01 tokens each and 41.7% acceptance.
Three clients went from 163.39 to 164.62 ms at 2.82 → 2.79 tokens each
and 38.6% → 37.7% acceptance. The three-client result varied by run.

The median first token on new 2,510-token prompts arrived after 2,565 → 2,209 ms.
The first control read was unusually slow. When only the prefill switch varied,
median latency went from 2,273 to 2,295 ms. Greedy checks with FLy off agreed
across one to three clients after a restart of the previous binary. The first
comparison against the long-running process had diverged with both switches off.

## Full DSpark blocks, Dec 20

[Raw data and recompute script](data/2026-12-20-dspark-full/README.md). `MAYA_DS4_DSPARK_FULL=1` makes every
request draft the whole block (15 proposals, rotating bonus row at three slots). Two ABAB pairs on `660e176`:
solo code 53.2 → 60.2 tok/s; two thinking agents 82.8 → 119.1 ms per round, 26.0 → 24.1 tok/s per slot; three
thinking agents 98.3 → 158.4 ms, 20.0 → 18.4 tok/s. Tokens per round rise by 33-49 %, acceptance falls
(57 → 39 %, 62 → 41 %). Output is identical between switch off and on at temperature 0.

## Three slots and solo Python, Dec 20

[Raw data, script and full results](data/2026-12-20-slots/README.md).
On production build `93cb04c`, four 320-token solo Python responses
averaged **64.56 ms per estimated round** (median 62.91, p90 70.83,
bootstrap 95% 61.10–68.59), 3.867 tokens per round, 83.8% draft acceptance
and 59.90 tok/s. Overlapping KV with Q-B gave 59.65 ms (58.33, 64.10,
58.01–62.72) at 3.488 tokens per round, 83.2% acceptance and 58.47 tok/s.
Leave the overlap option off. Draft yield moved even on control repeats.

At three simultaneous Python requests the 512-token production checks gave
143.52 ms per estimated round (145.07, 145.69, 140.15–145.69), 4.163 tokens
per round, 92.0% acceptance and 84.73 tok/s total during the three full
five-second intervals. The slot minimum was 23.2 tok/s. The three-slot
configuration was enabled for capacity. Sustained 40–50 tok/s each remains open.

## Headline measure since 19 Dec 2026: milliseconds per round

Reports lead with **ms per decode round** (median, p90, round-weighted mean with 95 % interval) per request kind, and
give tok/s only together with tokens per round and draft acceptance; see [WINDOW.md](WINDOW.md) for the rule and
`engine/tools/window/roundstat.py` for the tool. Older sections below keep their tok/s tables; the runs of 19 Dec
re-read in ms per round (agent bench, greedy, seed 1000, warm, fenced):

| Run | thinking ms/round: median / p90 / mean (95 %) | tok/round, acceptance | tok/s | other ms/round: median / mean (95 %) | tok/round | lane ms |
|---|---|---|---|---|---|---|
| window 1, `cl1` base | 78.2 / 84.6 / 79.2 (77.5–82.6) | 3.26, 0.66 | 41.2 | 85.5 / 89.1 (79.8–104.3) | 4.96 | 38.9 |
| window 2, `cl3` + repack | 74.2 / 85.9 / 77.9 (75.5–83.3) | 2.91, 0.57 | 37.4 | 79.0 / 84.9 (78.5–98.2) | 4.99 | 39.6 |
| window 2b, final production | 74.4 / 87.3 / 77.1 (75.0–83.6) | 3.00, 0.63 | 38.9 | 75.4 / 86.0 (74.2–110.6) | 5.72 | 36.2 |

The thinking round got ~2 ms (mean) to ~4 ms (median) shorter from `cl1` to production, inside the intervals; tok/s fell
because the tokens per round fell (3.26 → 2.91–3.00). That is the reason tok/s is no longer the headline.

Sparse attention v2 (`TLLX_LIVE_sparse_v2`) in the ABAB of window 2, thinking, mean ms/round and tokens per round:

| Pair | off | on | Δ ms/round | tok/round off → on |
|---|---|---|---|---|
| 1 | 81.0 | 79.2 | −1.8 (−2.3 %) | 3.40 → 3.10 |
| 2 | 81.0 | 76.6 | −4.4 (−5.4 %) | 3.50 → 2.95 |

The round gets shorter in both pairs, and the tokens per round fall in both pairs (−9 % and −16 %), so thinking tok/s
falls (42.0 → 39.2 and 43.3 → 38.5). With FLy approximate verify on, a changed summation order changes which drafts are
kept; whether the acceptance loss is systematic is re-measured with fixed seeds and longer runs.

## Dec 21 Q6_K_R decode and prefill on V100

The Dec 20 split trace put much of the GPU time in attention projections and
output. On a single V100, the [isolated benchmark](data/2026-12-21-q6k-paths/)
reduced the sum of median projection times by 8.81% at 3+3 columns, 27.95% at
6+6 and 20.72% at 6+10. Expanding four samples of 1,024 rows to FP16 took
53.58% less time. All three runs matched the control bit for bit. These
measurements cover synthetic inputs. The [full-engine comparison](data/2026-12-21-q6k-production/)
measured decode rounds and prompt processing separately.

Both switches default to off and require weights repacked at load with
`MAYA_DS4_Q6K_REPACK=1`. Set them independently in the environment or live-tune
file. The `MAYA_` spelling takes precedence over the short spelling in each.

| Switch | Work affected |
|---|---|
| `MAYA_DS4_Q6K_X_PLANES=1` | Batched Q8 rounding writes two planes in the existing scratch. The one-row Q6_K_R GEMV reads contiguous halves for the exact column count. Mixed Q8_0 or low-bit formats, unequal widths and unbatched rounding keep the original layout. At widths 12 and 13 only K=1280 uses the new path. |
| `MAYA_DS4_Q6K_F16_WARP=1` | A warp expands a block of 256 Q6_K_R weights. Groups of four lanes share the packed codes. The following prompt GEMM is unchanged. |

For the [engine window](WINDOW.md), hold placement, full DSpark blocks,
sampling, graph settings, input IDs and seeds fixed. Check off versus the
previous build, then off versus each switch alone and both together. Compare
greedy token IDs, solo and paired verification, and the same three-slot replay
before timing. Warm graphs after each change. Run ABAB in one process with
one, two and three slots. Report round times, accepted tokens, per-slot rates,
warm and cold TTFT and prefill throughput. Use a separate trace for projection
and output times. Set both keys to 0 to return to the original paths.

## Dec 17 production baseline (routing level L1)

| Metric | Value | Source |
|---|---|---|
| Decode thinking / code / edit (engine) | 46.3 / 56.3 / 77.4 tok/s | fixed benchmark, fenced window |
| Decode in agent traffic | 42–45 tok/s | load generator + production logs |
| Step | ~62–70 ms, ~2.7 tokens | per-request anatomy line |
| CPU lane per step | ~21–25 ms (production), 36.5 ms (benchmark) | anatomy |
| Share of expert calls on the CPU | 10–11 % | anatomy |
| Two users | ~55 tok/s total in paired steps | two-client run |
| Prefill, agent turn (cache hit, ~2.6K new) | 718–726 tok/s, TTFT median 3.5 s | agent bench |
| Short turns (71 / 131 / 212 new tokens) | 0.79 / 1.09 / 1.54 s | small-turn bench |
| Cold, 20K | ~690 tok/s (28.7 s for 19,902 tokens) | |
| Long read, 183K | ~1,000 tok/s | production log |
| Right after a boot | prefill ~40 % slower until hot experts are back in VRAM | |

## Profiles

- **Decode:** GPU0 (leader) 55 ms per window, of which ~27 ms waiting for the CPU lane; GPU1 done after 27 ms, then ~28 ms at the all-reduce.
- **CPU lane:** 1.34 ms per call, 95 % inside the thread pool; gate/up 62 %, down 34 %, quantisation < 0.5 %, waits ~3.5 %.
- **Prefill** (1–3K turns): ~60 % GPU expert compute, ~25 % attention, ~6 % routing; copy waits 0.4–0.85 s per turn; the CPU computes 9–12K thin picks in parallel in 1.5–2.3 s.
- **Two users** (310 s run): 28 % both answering, 15 % solo decode, 56 % prefill and other, 1 % idle.

## Method

- Measure only in a fenced window (no other traffic).
- After every warm start, run one warm-up pass first.
- Decode is noisy: control, candidate twice, control; decide against both controls. Prefill noise is ~1 %.
- Server-side "generated in" includes time waiting for another conversation's prefill, and the anatomy line counts multi-step drafts per step. Neither is a pure decode number.

## Offline CPU-lane bench (no GPU)

From the repository root on x86-64 Linux with AVX2, point `MAYA_GGML_DIR` at a local llama.cpp checkout
(`LLAMA_CPP_COMMIT` in `engine/setup.py`). The tests use synthetic weights and need no model or CUDA toolkit.

```bash
cmake -S engine -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON \
  -DMAYA_PORTABLE=ON -DMAYA_GGML_DIR=/path/to/llama.cpp
cmake --build build/cpu --target ds4_cpu_tests -j 8
ctest --test-dir build/cpu -j 4 --output-on-failure -R ds4_
build/cpu/ds4_lane_bench --check --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
build/cpu/ds4_lane_bench --experts 8 --formats iq1_s,iq2_xxs,iq2_xs,iq2_s
```

`--check` compares the selected formats with a double-precision reference. CI timings are informational.
For a per-socket measurement on the Broadwell box, prefix the timing command with `numactl -N0 -m0`
and append `--threads 14`. Follow the warm-up and control order above.

## TP2 decode pipeline

Off by default. Measured on the box on Dec 17, 2026 with the resident bench (one loaded model, warm, runs
interleaved with and without the switch, median of four each after warm-up, greedy, `MAYA_DS4_FLY_WINDOW=0`):

| Case | `DS4_LANE_PIPE` off | on (`min_rows` 2) |
|---|---:|---:|
| Two conversations, shared drafting, total | 60.1 tok/s | **76.3 tok/s (+27 %)** |
| One user, Python task | 47.4 | 49.9 (+5 %) |
| One user, technical explanation | 38.8 | 38.4 (±0) |
| One user, synthetic prompt | 54.3 | 63.8 (+17 %) |

In production after 21:26 UTC two coding requests averaged **35.00** and **33.62 tok/s**
over their respective lifetimes. An earlier version added the averages and described
68.6 tok/s as sustained for about 200 s. The completion order rules that out.

| Completion order | Prompt | Reused | Read ms | Output | Decode ms |
|---|---:|---:|---:|---:|---:|
| 7 | 2186 | 1528 | 2404 | 7689 | 219683 |
| 13 | 9964 | 9875 | 836 | 140 | 2677 |
| 14 | 10159 | 10104 | 698 | 3967 | 133538 |
| 12 | 3155 | 3097 | 640 | 6652 | 197879 |

Requests 13 and 14 continued the first conversation and finished before 12.
Their combined reads and decode took 137,749 ms. That leaves **at most 60.13 s**
of overlap between 7 and 12. The 76.3 tok/s resident benchmark above is a separate
experiment. The old 49–55 ms figure also mixed per-request elapsed time with a
global round counter that can count both participants in a shared step.
Single answers after startup with cold expert caches ran at 37–66 tok/s.

Outputs were token-identical in all 58 runs. Draft acceptance was identical between modes.
These measurements used eager split windows and predate the graph experiment (#12). `min_rows` 3–5 gave similar results to 2, 6 was worse.

In a historical
sample of 384 nonempty CPU lane requests, 2,807 picks formed 2,026 entries
(up to eight rows per entry). Those counters lack the row membership needed
to predict the extra work of a split.

- `DS4_LANE_PIPE=stats` keeps the original schedule. For eligible windows it
  reports cumulative counts every 1,024 mailbox requests and on clean exit.
  Use the last report. `shared / distinct` measures cross-half expert reuse
  within each layer request, pooled across requests. `split_entries / entries`
  estimates entry inflation after CPU filtering and the eight-row cap. Neither
  ratio measures time. No token IDs, activations or expert IDs are logged.
- `DS4_LANE_PIPE=1` splits a verify window after half its rows (rounded up),
  or at the boundary between two conversations. Each rank posts A and B in
  order, then joins A before starting the next layer of A, and likewise for B.
  The final two combines drain before the head. This keeps K/V writes causal,
  uses the original CPU sum before the TP reduction and reuses window buffers.
  Single-row and prompt windows stay on the original path.
- Applies to CUDA GGUF, one TP2 group, up to two runs. Split windows run eagerly
  unless the separate graph experiment below is enabled. Helper GPUs, remote parts, lane parity, late CPU addition,
  adaptive disk skipping, ablation, stage profiling and certain debug checks
  or dumps bypass the prototype. Confirm the first-window activation message
  in each process. The setting is read at startup, with the `MAYA_` prefix
  taking precedence. The layer-split option `MAYA_DS4_PIPE` is separate.

On isolated hardware with the same pack and placement options for all runs,
use text token IDs with at least 17 free context positions. Vary prompt lengths
around ring wrap and compression boundaries. Set an external timeout for every
run. The first command disables expert swaps and graphs, restores the same slot
before each trial and compares drafter taps (if loaded) and all float logits
at widths 2–16, including an ordinary step after forced rejections and full acceptance. It fails on fallback.
The multi check compares solo and paired logits, then greedy draft outcomes
when DSpark is available. With the switch set to 1 it requires every ordinary
paired step to use the pipeline.

```bash
common=(--pack "$PACK" --gpus 0,1 --tp 2 --ids "@$IDS" --profile-readonly)
timeout -k 30s 30m maya-ds4 "${common[@]}" --lane-pipe-check
DS4_LANE_PIPE=1 timeout -k 30s 30m maya-ds4 "${common[@]}" \
  --no-expert-cache --parallel 2 --multi-check --dspark on --n 128
```

Collect sharing separately on representative traffic in a benchmark instance.
For timings use warmed control/candidate/candidate/control runs, fixed prompts
and seeds, and the same routing and cache settings. Record accepted tokens,
wall time per round, CPU lane time and throughput separately for solo and pairs.
Compare against eager and normal graph-enabled controls. A hang, a different
logit, missing coverage or a throughput regression blocks adoption.

### Split CUDA graphs on two V100s

Issue [#12](https://github.com/luis-7654/voltaseek/issues/12) is experimental.
Set `MAYA_DS4_LANE_PIPE_GRAPHS=1` (fallback `DS4_LANE_PIPE_GRAPHS=1`) in
addition to the pipeline and CUDA graphs. Only a literal `1` opts in.
Unset it or set it to `0` to keep split windows eager. The ordinary graph
path remains available. Fixed-placement parity passed on both V100s. A repeatable isolated solo speedup remains open.

Each member stream captures the attention, routing, mailbox publication
and GPU experts for one half of one layer. Before submitting either rank,
the engine prepares **all** posts for both ranks. A cache hit recomputes
the current positions, collective generations, routing pointers and mailbox
slots. Replay uses the original A/B order. Taps, waits for CPU replies,
combines, the MoE reductions, residuals and the head stay eager. A refusal
before dispatch drops the whole batch and runs the same split eagerly with
the reserved sequences. A submission error after dispatch can strand a peer
at a collective, so the engine exits with status 3 without retrying.

Split and ordinary windows share the `MAYA_DS4_GRAPHS_WINS` limit. A split
bucket includes the cut, width, slot binding, ordered conversation IDs,
single/multi and speculative modes, live tuning generation, and each
layer's compressor completions on **each** side and mailbox presence.
Keep spare VRAM for graph instantiation. Both halves must start at position
64 or later. Use `DS4_COPY_IDLE=0` and leave direct peer decode, early
routing copies, synchronous decode and PCIe window streaming off. A
refused refill invalidates the bucket. Three failed captures or repeated
invalidations beyond the graph recap limit disable split graphs for the
model. Use `MAYA_DS4_GRAPHS_DEBUG=1` only for diagnosis.

#### GPU verification

On isolated hardware, use a text prompt of at least 69 tokens in `$IDS`
(the second prompt loses five tokens), DSpark weights and a fixed placement.
Run with no competing GPU jobs. Give each command an external time limit.
Repeat around ring boundaries and on a long prompt that activates the sparse
indexer. Keep the same reserve, profile, route settings and CPU affinity.

```bash
export MAYA_DS4_LANE_PIPE=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8
export DS4_COPY_IDLE=0 MAYA_DS4_FLY_WINDOW=0
common=(--pack "$PACK" --gpus 0,1 --tp 2 --dspark on --profile-readonly --no-expert-cache)
for replay in 0 1; do
  export MAYA_DS4_LANE_PIPE_GRAPHS=$replay
  timeout -k 30s 30m maya-ds4 "${common[@]}" --ids "@$IDS" --lane-pipe-check || exit 1
  timeout -k 30s 30m maya-ds4 "${common[@]}" --ids "@$IDS" --parallel 2 --multi-check --n 128 || exit 1
done
```

With the experiment on, `--lane-pipe-check` compares the unsplit eager
reference against the first split run and an actual replay on every case.
It also forces one refusal on rank 1 after refill at width 16, checks the
eager result and requires recapture followed by reuse. With adaptive cuts disabled expect 57 cases,
590 unique logit rows, one deliberate invalidation and one fallback.
`--multi-check` requires ordinary paired replays and, with DSpark,
speculative paired replays. With at least 25 output tokens and DSpark it
also varies the cut at fixed width four, reverses slot order and forces
rejections. Require 48 matching rows and asymmetric hits in both orders,
bitwise equal ordinary logits and equal tokens in all exact passes. Repeat with eight buckets to exercise eviction and
run a long mixed-width soak. Any unexpected fallback, hang, missing coverage
or output drift needs investigation before interpreting throughput.

### Balance routing and attention in split decode

`TLLX_LIVE_tp_balance` in `DS4_LIVE_TUNE` selects two independent experiments
between requests. The startup value is `MAYA_DS4_TP_BALANCE` (fallback
`DS4_TP_BALANCE`, default **0**). Removing the live line restores the startup
value on reload. Invalid values select 0. Only CUDA TP2 lane-pipeline posts
use this setting. A change of live generation separates the graph buckets.

| Mode | Work in each half |
|---|---|
| 0 | Rank 0 publishes the CPU request. Q-B and KV run in sequence. |
| 1 | Rank 1 publishes the request, including lookahead with its own gate weights and the existing empty-answer shortcut. Both ranks still route locally. Different route priors keep publication on rank 0. |
| 2 | Rank 0 runs the ring, KV and index selection on its existing second stream after Q normalization, alongside Q-B and rotation. Sparse attention waits for both. |
| 3 | Both changes together. |

Mode 2 requires heads on rank 0 and a single run in the half. It keeps the
serial path when Q rotation is folded into KV or the index projections would
need extra stream scratch (only BF16 projections are eligible). With overlap,
the main stream's `attn_win` includes the exposed wait for the whole side
chain. Its `attn_idx` and `attn_topk` marks close at the same join, so compare
total `attn` across modes. Rank 1 keeps the original marks.

In 43 six-row eager pairs on Dec 20, full stream times on ranks 0/1 averaged
9.64/7.97 ms for projection, 8.80/7.73 for output, 3.99/3.95 for Engram and
8.56/5.85 for routing. The trace includes launch gaps. It cannot isolate
clock differences or the PCIe contribution. These are baseline observations.
The changes aim for bitwise equality on the two V100s. They preserve the
attention kernels, replicated router inputs, rank 0 CPU sum and TP order.

**GPU verification pending.** Repeat the [split checks](#gpu-verification)
with `MAYA_DS4_TP_BALANCE` exported as 0, 1, 2 and 3. Use startup settings
for both checks because `--multi-check` bypasses the request reload. Keep
`MAYA_DS4_MULTI_GRAPHS=1` for the replay checks. Include long contexts, ring
wrap, forced rejections, mailbox reuse, self-answer on/off and pipelined
refill. Require identical logits, taps and tokens with full split coverage.
Reject hangs, unexpected fallbacks or drift.

Then measure each candidate against 0 in warm ABAB blocks in one process,
solo and paired, with `TLLX_LIVE_multi_graphs=0` and `TLLX_LIVE_gpu_trace=16`.
Keep prompts, placement, routing and all other switches fixed. Warm the new
graph buckets after each change. Group by mode and row count. Compare wall
ms per round and rank 1 full `tp` (fourth field, includes the collective
itself), alongside both ranks' `route`, `attn`, `wait` and accepted tokens.
Confirm the winner with tracing off.

### Split decode for two and three users

**Unmeasured candidates, default off.** The [Dec 20 trace](https://github.com/luis-7654/voltaseek/pull/55)
covers 105 **two-user** steps on `9442c12`. Mean rank 0 time was 88.32 ms.
Attention, routing and VRAM experts took 68.07 ms. Wait, combine, TP and residual
took 18.35 ms. Even subtracting that entire last group, including the attention
collective that stays on the main stream, would leave 69.97 ms at unchanged
costs elsewhere. That is an optimistic calculation on the old trace. Stream
overhead, GPU contention and late CPU replies can erase a gain. At the observed
2.71 committed tokens per conversation per round, 40 or 50 tok/s would require
**67.75 or 54.20 ms for the whole round**, including drafting and sampling.
Three-user costs and acceptance need their own measurements.

| Startup switch | Override between requests | What to test |
|---|---|---|
| `MAYA_DS4_MULTI_FINISH=1` | `TLLX_LIVE_multi_finish` | Eager CUDA TP2 split windows of two or three users with AR2. Each rank combines its own rows on a side stream. The next half's attention collective releases the previous MoE collective and residual while the main stream routes and runs experts. Join before reusing those rows and drain both halves before the head. |
| `MAYA_DS4_MULTI_BALANCE=1` | `TLLX_LIVE_multi_balance` | With three users and `MULTI_PIPE=1`, put a strictly longest middle verification run first. For lengths 2, 5, 2 this gives 5 + 4 instead of 2 + 7. Only the launch descriptors move. Verify and apply feedback in request order. No change to draft lengths or sampling parameters. |
| `MAYA_DS4_DSPARK_FULL=1` | `MAYA_DS4_DSPARK_FULL` | Full DSpark blocks throughout local serving, across phases and user counts. |
| `MAYA_DS4_MULTI_STATS=1` | Startup only | Report physical multi-user rounds and slow steps on the adaptive control. Full mode includes this automatically. |
| `MAYA_DS4_DRAFT_FAIR=1` | `MAYA_DS4_DRAFT_FAIR` | With `DS4_DRAFT_COST=1`, plan DSpark prefixes and suffix proposals jointly for two or three users in serve mode. |
| `MAYA_DS4_MULTI_PIPE_ATTN=1` | `TLLX_LIVE_multi_pipe_attn` | Batch the two-run half of a three-user split with `DS4_MULTI_PIPE=1` and `DS4_MULTI_ATTN=1`. |
| `MAYA_DS4_SPARSE_V2=1` | `TLLX_LIVE_sparse_v2` | Startup equivalent of the existing sparse v2 switch for standalone checks. Keep identical on both arms. With v2 use a fixed `DS4_SPARSE_V2_SPLITS` on both arms. |
| `MAYA_DS4_SLOT_RATES=1` | Startup only | In `--serve --parallel N`, count emitted tokens per decoding slot over complete five-second windows. See below. |

The bare `DS4_` names work when their `MAYA_` names are absent. Enable
`DS4_LANE_PIPE=1`, `DS4_MULTI_GRAPHS=0` and, for triples, `DS4_MULTI_PIPE=1`.
The finish path retains rank 0's CPU contribution and the sequence of TP sums.
It requires response streams on both GPUs, mapped AR2 and no peer transport.
Its counter is `multi_finish` on the existing `ds4: multi` line. The GPU trace
shows `pair-finish` or `triple-finish`. Side-stream sections show only the time
exposed at the join. Triple traces omit attention subparts because one half
can contain two attention runs. Keep single-user measurements separate.

**Full-block experiment.** Both switches default to off. In local `--serve`, full mode uses one
DSpark block on every eligible step, including solo. It supersedes the confidence and cost cuts,
adaptive widths, cooldown, second block, and lookup substitution or extension. Explicit `spec=0`,
the configured draft maximum, remaining token and context limits, and thinking boundaries still
apply. At positive temperature each run draws from its own distribution using its seed and token
counter. Greedy requests use argmax. The target applies penalties and bias during verification.
Sampling can change seeded output. Disable FLy to check exact verification.

With a five-token drafter the trunk needs six rows per user including a bonus.
Three users share 16 rows by rotating the bonus. Two runs use their last row
to verify draft five. That verdict is their next token on both acceptance and
rejection. Four to eight users run in bounded groups. The CPU test
`ds4_full_draft_test` enumerates slot orders, truncations, rejections and hits.

Compare `MAYA_DS4_DSPARK_FULL=0/1` in a warm ABAB on the same local server.
Set `MAYA_DS4_MULTI_STATS=1` and `MAYA_DS4_SLOT_RATES=1` at startup.
Check greedy outputs and top-five logprobs with FLy off, mixed temperatures,
different seeds, penalties, context tails, cancellations and three-to-one transitions.
For a separate correctness run set `DS4_OPT15_CHECK=1` to recheck prepared picks.
Use the normal verifier for timings. Measure solo, pairs and triples separately.
The `multi_stats` line counts the engine's committed work, possibly including EOS.
Divide `total_ms` and `committed` by `rounds` for step time and yield. The elapsed
time is shared by the slots. Use `slot_rates` for delivered tokens. The `slow_multi`
line covers steps of at least 500 ms. Engram wait may overlap verification.
Greater width may cost more than it saves, especially at low acceptance.

Run the following on isolated hardware with fixed placement, a read-only
profile, fixed sparse splits, FLy disabled and a timeout. Use the same flags
with the finish switch off for the control. Repeat triples with balancing off.
Test the production widths, long contexts and ring wrap. `--multi-check`
uses startup settings and checks solo logits, accepted tokens, rollback and
actual split coverage. With DSpark and at least 25 output tokens, the triple
check also forces rejections in all six slot orders. Reject any drift, hang,
missing coverage or memory error.

```bash
for users in 2 3; do
  MAYA_DS4_LANE_PIPE=1 MAYA_DS4_MULTI_GRAPHS=0 MAYA_DS4_MULTI_PIPE=1 \
  MAYA_DS4_MULTI_FINISH=1 MAYA_DS4_MULTI_BALANCE=1 MAYA_DS4_FLY_WINDOW=0 \
  DS4_AR2_DECODE=2 timeout -k 30s 30m maya-ds4 --pack "$PACK" --gpus 0,1 --tp 2 \
    --ids "@$IDS" --profile-readonly --no-expert-cache --parallel "$users" --multi-check --dspark on --n 128
done
```

For each slot count run the [warm A/B protocol](WINDOW.md) in one process,
one switch at a time, then the combination. For three users include the
unsplit control and ordinary split control. Compare the same prompts, seeds,
cache hits and context lengths. Record placement and free VRAM on each boot.
Report wall ms per round, committed tokens per round, acceptance and TTFT.
Use the concurrent load driver with sustained overlapping generations and
a second workload with staggered prompt reads. Confirm with GPU tracing off.

An example `ds4: slot_rates ms=5000 s0=211 s1=204 s2=172` means 42.2, 40.8 and
34.4 tok/s. That interval misses a 40 tok/s floor. Count all complete intervals
with the target number of slots and report the minimum and p10 per slot plus
the fraction where **every** slot reaches 200 tokens. A 50 tok/s floor requires
250. Pauses count, including full zero windows. The clock starts on the first
shared output flush and resets when a slot joins or leaves. Discard partial
intervals. Missing intervals provide no evidence of sustained throughput.
The counters exclude the initial prompt wait and network delivery. They
contain no request IDs, prompt text or generated text. The existing
`engine/tools/window/multiload.py merge` command adds `engine.slot_rates`
grouped by active slots. Divide `all_ge_40` or `all_ge_50` by `windows` for the
fraction of intervals passing the corresponding floor.

### Three-slot test sequence

The [Dec 20 measurements](data/2026-12-20-slots/README.md) cover the serving path. Standalone GPU parity remains open. Use the same context
limit and weight placement wherever possible. Record any change in expert
placement when adding a slot. Keep the two-slot control on the current
production binary as well as a control with all new switches off on the new
binary. Keep FLy off for parity. Time cold starts separately.

1. Repeat the standalone checks above, setting `MAYA_DS4_SPARSE_V2=1` and
   `DS4_SPARSE_V2_SPLITS=16` in both arms. At three users set
   `MAYA_DS4_MULTI_PIPE_ATTN=1` for the candidate. Require DSpark, at
   least 25 tokens and full shared attention coverage. The two-run side
   uses one layout across ranks and layers, separate ring backups, original
   candidate offsets and one compressor snapshot per run. It shares KV
   and attention launches and compatible indexer work. V2 keeps its
   per-query split count and merge order. Adaptive v2 uses separate calls
   and fails the candidate coverage check. No extra VRAM pool is needed.
2. Check the actual serve path. Use the same four fixed prompts for solo,
   parallel control and parallel candidate. On a drained test instance
   run the following from `engine/tools/window` for each arm with `N=2`
   and again with `N=3`. Use a separate output directory per arm.

   ```bash
   for clients in 1 "$N"; do
     python3 -I parity.py --clients "$clients" --url "$URL" --api-key-file "$KEY_FILE" \
       --label "$ARM-$clients" --out "$OUT/$ARM-$clients.json" || exit 1
   done
   python3 -I parity.py --exact "$OUT/$ARM-1.json" "$OUT/$ARM-$N.json" || exit 1
   ```

   Also compare corresponding control and candidate files with `--exact`.
   It requires identical returned text, tokens, logprobs and top-five maps.
   The standalone test checks full logits. Inspect the matching engine log
   slice for actual overlap and switch coverage, since server queues can
   serialize concurrent HTTP calls.
3. Warm each arm after every live reload. Compare control and candidate
   twice in alternating order. Test fair scheduling alone at two slots.
   At three slots compare unsplit and split first, then hold the split
   fixed and toggle attention, scheduling, balance and finish individually
   before combining winners. Use aligned seeds, equal prompt reuse and the
   same workload mix. Measure the effect of scheduling on both width and
   committed tokens. Compare GPU time at matching widths. Run sustained
   and staggered clients, include long prompts and inspect TTFT.
4. Merge each isolated log slice with `multiload.py merge`. Check
   `engine.draft_fair` for planned rounds, probes and committed tokens
   per planned round for each slot. Require positive
   `requests_with_triples` and matching `requests_with_full_pipe_attn`
   for the attention arm. These count request summaries that can cover
   the same triple. Never add their per-request step counts. Evaluate
   all complete simultaneous windows as above. Exclude failed requests,
   missing coverage or parity drift from performance claims.

The fair scheduler learns acceptance corrections per request, phase and
draft position. It tests a read-only suffix after each eligible DSpark
prefix, subject to the existing lookup switches, confidence floor, room
and 16-row cap. It estimates costs by concurrency, context, total rows
and measured split. Among plans with at least 97% of the best **predicted**
aggregate rate, it maximizes the lowest predicted slot rate. Equal choices
rotate. High-confidence probes can explore a larger, poorly measured size.
The 97% threshold is a tuning choice, not a measured bound. Explicit
cumulative cuts, other concurrency levels and solo calls keep the existing
planner. All proposals still pass through the original verifier.

### Several conversations in one step (`DS4_MULTI_GRAPHS`, `DS4_MULTI_PIPE`)

Off by default; all also live (`TLLX_LIVE_multi_graphs`, `TLLX_LIVE_multi_unsplit`, `TLLX_LIVE_multi_pipe`, read between
requests).

**Why.** The production process's DraftCost table on Dec 19 (`gov-sched-2-engine.log`, process from 08:16 to 14:55
UTC) prices a step of two conversations at 9–12 rows at **150–175 ms** (ctx ≥ 64K, 37–175 rounds each), a solo step at
4–6 rows at 72–91 ms and at 10–16 rows at 118–156 ms. On Dec 17, before split graphs, a paired step at 8 rows cost
95–102 ms. A split graph's key names the rows, the cut, both conversations and every layer's compressor completions on
each side, so a pair's shape seldom repeats; every miss captures (host_timing `prep_cap` 75–90 ms against
`prep_rep` ~7 ms) and evicts a solo bucket (`buckets=8/8`). Steps of three or more conversations get no cut at all
(`ds4_lane_pipe::cut` returns 0), so they run unsplit, eager, with the CPU lane in series.

| Switch | Value | What changes | Output |
|---|---|---|---|
| `DS4_MULTI_GRAPHS` | 1 (default) | as before: every new multi shape is captured | – |
| | 0 | a multi step's split window runs eager, no lookup, no capture, no eviction | same launches, same bits |
| | 2 | replays a resident multi bucket; a missing shape is captured only after it came 3 times among the last 32 multi shapes, into a free bucket or the least recently used multi bucket, never a solo one; else eager | same |
| `DS4_MULTI_UNSPLIT` | 1 | every multi step runs unsplit, as before the pipeline: dense weights and shared experts once for all rows, attention in one launch (`DS4_MULTI_ATTN`), the CPU lane not hidden; solo windows keep the pipeline | the path of Dec 17 (token-identical to the pipeline then) |
| `DS4_MULTI_PIPE` | 1 | a step of 3+ conversations is cut at the most even conversation boundary (`cut_multi`); a half that holds several conversations rotates q by each row's position and runs attention a conversation at a time, each with its own snapshot (as the unsplit multi step does); these windows always run eager | must match the unsplit path; **check with `--multi-check` at `--parallel 3/4` before timing** |

Counters: one line per request, `ds4: multi rid=… graph_skips=… graph_captures=… pipe3=…`, next to the `split` line.
`TLLX_LIVE_gpu_trace=N` also traces every N-th step of two conversations through the pipeline; its line reads
`mode=pair-eager` (or `pair-replay`, `pair-capture`, `pair-pipefill`) with `rows=<first>+<second conversation>`.

**Measured Dec 19** ([data](data/2026-12-19-multi/README.md), two concurrent agent loops, ABAB in one process):
`multi_graphs=0` cuts the paired round from 109 to 92 ms pooled (−16 %) and raises decode over the run by 16 %;
it is faster at every width except the one 6 + 6 shape that graphs replay (98–100 ms against 100–113 ms eager).
`multi_unsplit=1` is slower than pipelined eager pairs at every width (rejected). `TLLX_LIVE_graph_wins` above 8 ran
a capture out of GPU1 memory and disarmed all graphs: keep 8. `multi_graphs=2` and `multi_pipe=1` are not measured yet.

Measure in one process (ABAB on ms per round, DraftCost `2 at once` / `3 at once` / `4 at once`, `host_timing`):

```sh
# live_tune.env, a block each, 240 s of 2 (then 3, 4) concurrent agent loops
TLLX_LIVE_host_timing=50
TLLX_LIVE_multi_graphs=1   # control
TLLX_LIVE_multi_graphs=0   # eager pairs
TLLX_LIVE_multi_graphs=2   # admission (with TLLX_LIVE_graph_wins=16 for room beside the solo buckets)
TLLX_LIVE_multi_unsplit=1  # pairs unsplit (shared weights and experts, lane in series)
TLLX_LIVE_multi_pipe=1     # 3+ conversations through the pipeline (needs --parallel 3 or 4)
```

Correctness of `DS4_MULTI_PIPE` before any timing (isolated GPUs, as the multi check above):

```sh
DS4_LANE_PIPE=1 DS4_MULTI_PIPE=1 timeout -k 30s 30m maya-ds4 "${common[@]}" \
  --no-expert-cache --parallel 4 --multi-check --dspark on --n 128
```

**Measured Dec 20 in production** ([data](data/2026-12-20-pair-trace/README.md), `TLLX_LIVE_gpu_trace=16` with two real
users, `multi_graphs=0`): a paired step costs what a solo step of the same width costs (rank 0, full stream time: 6 rows
80 ms, 8 rows 90 ms, 10+ rows 108 ms). The GPUs set the step (host posts it in ~47 ms); rank 1 waits 22–33 ms a step in
the all-reduce for rank 0. Note: in `--parallel` serving the live-tune file is re-read only when a request starts while
no other one runs.

### Resident TP2 benchmark

Use the test CLI on isolated GPUs. The model loads once, with a read-only
profile and fixed expert placement. The prompt state resets on each request.
The recode cache and CUDA graph caches persist. This measures a warm engine
without prefix reuse. It does not expose a server or change the serving CLI.

Prepare a text file with one comma-separated list of token IDs per line,
including the model's prompt delimiters. From the repository root:

```bash
timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
  maya-ds4 --pack "$PACK" --gpus 0,1 --tp 2 --parallel 2 --dspark on --lane-bench
```

At the prompt, or via stdin, send one command per line:

```text
SOLO 1 192 0.30 0,2
SOLO 1 192 0.30 0,2,2,0,2,0,0,2
SOLO 1 192 0.30 3,4,5
SOLO 1 192 -1 0
PAIR 1 64 0 0,2
PAIR 1 64 0 0,2,2,0
QUIT
```

Columns are test, one-based prompt line, output limit, draft confidence and
a list of minimum window widths. Zero disables the pipeline. Widths 2–16
split eligible windows at or above that size. Discard the first run of each
configuration for warm-up. SOLO uses greedy decoding, stops on EOS (ID 1),
and times decode after the first token. Confidence -1 disables drafts, 0
verifies all drafts. PAIR uses the existing multi-check with two slots, the
second prompt shortened by five IDs when possible, and requires confidence
zero. It retains full reference logits, so it is limited to 128 tokens.
Use --parallel 1 at startup to measure a dedicated single slot. Changing the
slot allocation requires reloading the same executable.

The driver emits JSON lines. Compare generated counts, rounds, accepted and
offered drafts, and actual splits before comparing rates. An enabled mode may
have zero eligible windows. The driver compares all greedy output IDs with
the first result for the same test, prompt and length, omits the IDs from
JSON, and exits nonzero on mismatch or a protocol error. PAIR also checks
solo/paired logits and reports aggregate rates in details. Use trusted local
input only. The raw engine protocol is `SOLO|PAIR min_rows tokens confidence ids`
(one width per line), with READY at startup, IDS and DONE per successful run,
ERROR on invalid input, and QUIT or EOF to unload.

#### Measuring split reuse

Run after the exact checks above. Use prompts that exercise drafting and
reach both halves past position 64. Plain widths retain their usual meaning.
The driver accepts `2e` to force eager splitting without flushing caches
(raw protocol suffix ` eager`) and `2g` to require an actual replay on the
graph-enabled engine. A PAIR requires a two-conversation hit. Use the same
engine for every width in a block. Discard each warm-up line before
aggregating the following balanced runs. Repeat for several prompt lines.

```bash
export MAYA_DS4_LANE_PIPE_GRAPHS=1
for fly in 0 1; do
  MAYA_DS4_FLY_WINDOW=$fly timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
    maya-ds4 "${common[@]}" --parallel 2 --lane-bench >"split-$fly.jsonl" <<'EOF' || exit 1
SOLO 1 192 0.30 0,2e,2g
SOLO 1 192 0.30 0,2e,2g,2g,2e,0,2g,2e,0,0,2e,2g
PAIR 1 128 0 0,2e,2g
PAIR 1 128 0 0,2e,2g,2g,2e,0,2g,2e,0,0,2e,2g
QUIT
EOF
done
```

Compare `0` with `2g` for the whole pipeline and `2e` with `2g` for the
incremental graph effect. Check `same` and `covered` on every line. Inspect
`captures`, `replays`, `pair_replays` (a subset), `invalidations`, `evictions`,
`fallbacks` and `graph_launches`. These count split windows except for
evicted buckets and individual launches (four per layer per graph window).
A cold capture alone does not count as a replay. PAIR includes the solo
reference and both draft schedules. Report rates by schedule alongside
draft counts, hit rate and peak VRAM. FLy can change answers, so keep its
results separate. For FLy PAIR the raw protocol also returns six `FLY_IDS`
lines. The driver checks the two slots of each draft schedule across modes
in memory and omits the IDs from JSON. Ordinary paired logits are still
checked against solo logits. Use FLy off for the exact acceptance gate.

## AVX2 gate/up LUT and IQ2 down

Both experiments default to off. A `MAYA_DS4_...` environment variable takes
precedence over the matching `DS4_...` variable. The two switches are independent.

* [#10](https://github.com/luis-7654/voltaseek/issues/10) uses
  `MAYA_DS4_IQ1_LUT=1` at load to replace the iq1x gate/up recode with
  `iq1_lut` for hot IQ1_S experts. Enable the existing cache with
  `MAYA_DS4_Q4X_GB` and a mode allowing iq1x. The same NUMA slabs, heat
  ordering and admission limits apply. Each 16-row tile costs 74 bytes per
  256 weights per row (50 raw, 80 iq1x), rounded up to whole tiles per
  matrix and NUMA part. The cache holds one recode per role. At dispatch,
  the LUT uses AVX2 shuffles of exact two-activation sums, shared by gate
  and up. Cold experts, calls above 16 tokens and a disabled LUT on this
  layout use raw IQ1_S. The down recode is unchanged.
* [#11](https://github.com/luis-7654/voltaseek/issues/11) uses
  `MAYA_DS4_IQ2_FAST=1` for raw IQ2_XXS, IQ2_XS and IQ2_S down rows with
  1–16 tokens. It packs Q8_K by chunk, reuses decoded signs and scales
  across up to four tokens per pass and keeps one integer sum per token.
  It adds no stored weight copies. Existing q4x and q4x16 hits keep their
  kernels. Both experiments require first-use bit checks against ggml.
* Set `MAYA_DS4_IQ2_SELECTIVE=1` at process startup to restrict IQ2_FAST to
  IQ2_XXS with 1, 2, 4 or 8 tokens per expert and IQ2_XS with 2–4 tokens.
  IQ2_S and other widths keep the old path. This opt-in Broadwell policy
  leaves IQ2_FAST off until explicitly enabled. Without the restriction
  IQ2_FAST retains its original coverage. Cached down rows are unchanged.
  Dispatch and fast-row accounting use the same eligibility check.
* `MAYA_DS4_IQ2_FAST2=1` (default off) takes a second AVX2 form of the same
  raw IQ2_XXS / IQ2_XS / IQ2_S down rows (`iq2v::fast_down2`). It packs Q8_K
  per pass like IQ2_FAST but takes up to eight tokens per pass (nt 1–16 are
  cut into balanced passes: 9 = 5 + 4, 13 = 7 + 6, never 4 + 1), decodes the
  next block ahead and keeps the eight chunk sums of a token in registers. It
  is bit-exact to ggml-cpu's dot like the other forms (same int32 lanes, same
  float steps) and needs F16C. IQ2_FAST2 wins over IQ2_FAST where both are on.
  `iq_cpu_iq2_fast2_live(0 / 1 / -1)` is its live override (as
  `iq_cpu_switches`'). The `DS4_LIVE_TUNE` key lives in `ds4_model.cu` and
  is not wired here.
* `MAYA_DS4_IQ2_SELECT=<spec>` (default unset) names, per format, the token
  counts that take IQ2_FAST2 (else IQ2_FAST): `xxs:5-16|xs:2-16|s:5,7-16`
  (`;` separates formats too; widths `n`, `a-b` within 1–16, `all`, `none`; a
  format left out takes none). It generalises `MAYA_DS4_IQ2_SELECTIVE`, which
  is its fixed table and keeps working without it. A spec that does not parse
  is reported once and ignored. The table is static: nothing is timed at run
  time. The spec above is what the Haswell development box measured as >= 3 %
  faster than the lane's default rows in every repeat at 14 and 18 threads;
  the Broadwell box has to confirm it.
* IQ1_S gate/up row variants. Each is off by default and reads `MAYA_DS4_<NAME>` first, then `DS4_<NAME>`. Each is bit-exact
  to the rows it replaces and needs no stored copy:
  * `MAYA_DS4_IQ1_FAST8=1` extends the existing `MAYA_DS4_IQ1_FAST` (packed activations, 1–4 tokens) to 5–16 tokens. It
    takes up to eight tokens per pass. Calls of 1–4 tokens still follow `MAYA_DS4_IQ1_FAST`.
  * `MAYA_DS4_IQ1_PF=1` makes the raw IQ1_S rows prefetch, for each block, the lines of the same block two rows ahead while they work on the
    current one. With `MAYA_IQ1S_MULTI=1` it also takes the one-token calls that otherwise go to ggml-cpu's dot.
  * `MAYA_DS4_IQ1X_PF=1` does the same for the iq1x recode.

  These rows only run where the IQ1_S own rows run. On the TP2 path that means `DS4_IQ1S_ROWS=1`, or `MAYA_IQ1S_MULTI=1`
  for calls of two or more tokens. Otherwise ggml-cpu's dot computes IQ1_S and the switches have no effect.
  `ds4_lane_bench --replay` reports the jobs per kernel, so check that the candidate actually ran.
* In serve mode, set either switch in the `DS4_LIVE_TUNE` file for the next
  request boundary. The prefixed key wins within the file. Removing a key
  on reload restores its environment value. Switching the LUT on needs the
  LUT layout allocated at startup. Changing the cache layout requires a reload.

### CPU-only checks and timing

Use the CPU build directory or unpack the CI artifact `ds4-cpu-benches`.
The two row tests compare every token count from 1 through 16 against
ggml-cpu by byte comparison. The LUT test includes partial tiles and the
gate/up epilogue. The lane check compares complete expert outputs bit for bit with a raw
control, then checks them against a double reference. The explicit `iq1_lut` format always selects that recode in
the synthetic benchmark. The `_down` formats pair IQ1_S gate/up with the
named IQ2 down format. The original `iq2_xxs` and `iq2_s` entries use IQ3 down.

```bash
set -e
export MAYA_FORCE_AVX2=1 DS4_IQ_AVX2=1 DS4_IQ512=0
./ds4_iq1_fast_test
for fast in 0 1; do
  MAYA_DS4_IQ2_FAST=$fast ./ds4_iq2_rows_test
  MAYA_DS4_IQ2_FAST=$fast ./ds4_lane_bench --threads 2 --check --experts 8 \
    --formats iq1_s,iq1_lut,iq2_xxs_down,iq2_xs_down,iq2_s_down
done
for on in 0 1 1 0; do
  echo "candidate=$on"
  MAYA_DS4_IQ1_LUT=$on numactl -N0 -m0 ./ds4_iq1_fast_test --bench --threads 14
  MAYA_DS4_IQ2_FAST=$on numactl -N0 -m0 ./ds4_iq2_rows_test --bench --threads 14
done
```

`ds4_iq2_rows_test --bench --threads N` times, for nt 1–16, the lane's
default rows (`def`: `iq_cpu_down` as the switches leave it), ggml-cpu's dot
(`ggml`), IQ2_FAST (`fast`) and IQ2_FAST2 (`fast2`); the kernels take turns
within each nt. `--kernels`, `--formats xxs,xs,s`, `--nt a-b` and `--width`
narrow a run (keep each run under three minutes under the bench lock).
`--abba SPEC` runs A B B A of the default against FAST2 + `SELECT=SPEC`
through the live switches and prints the ratio per format and token count.

Compare median ns/block separately for each token count. Use IQ1 width
5120 and IQ2 shape 5120×2304. The IQ1 test always prints raw and iq1x and
adds LUT timing when enabled. The single-matrix microbenchmark charges
table construction once per matrix. The real gate/up job shares it across both.
Repeat the four-run sequence before drawing conclusions.

### Resident A/B

After offline checks, use an isolated benchmark window. Start the driver
from the repository root with a fixed pack, profile and prompt file as above.
Use a cache budget that fits the test machine. This example restricts
recoding to IQ1 and requests preload from the existing profile, keeping
IQ2 down raw. Check that the log reports preloaded experts and LUT layers.

```bash
MAYA_DS4_Q4X_GB=2 MAYA_DS4_Q4X_MODE=iq1x MAYA_DS4_Q4X_PRELOAD=100 \
MAYA_DS4_Q4X_HITS=65535 MAYA_DS4_IQ1_LUT=1 MAYA_DS4_IQ2_FAST=0 \
timeout -k 30s 30m python3 engine/tools/ds4/lane_bench.py prompts.ids \
  maya-ds4 --pack "$PACK" --gpus 0,1 --tp 2 --parallel 2 --dspark on --lane-bench
```

`CPU <iq1_lut> <iq2_fast>` changes both flags between completed commands
and acknowledges them before any further measurement. The driver stops
on a rejected mode. Warm each mode once, discard those results, then
measure control, candidate twice, control. For IQ1 alone send the following.

```text
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 1 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
CPU 1 0
SOLO 1 192 0.30 0,0
PAIR 1 64 0 0,0
CPU 0 0
SOLO 1 192 0.30 0
PAIR 1 64 0 0
```

Repeat with `CPU 0 1` and then `CPU 1 1` replacing both candidate commands.
End with `QUIT`. Repeat on several prompts with the planner held fixed.
Require identical IDs, matching draft counts and passing pair logits.
Check `lut_rows` and `fast_rows` in the JSON results for nonzero exposure
to each enabled kernel. These count decode expert-token rows using the
first NUMA part's placement at dispatch. A zero count gives no evidence
for that kernel. The resident IQ1 control reads raw IQ1_S. Compare iq1x
separately with the offline test or a second load with the LUT unset.
Use measured `--bw iq1_lut=...` for a lane census containing cache kind 5.

## Lane census (where the CPU lane's time goes)

`DS4_LANE_CENSUS=<file>` (off by default) counts, per layer and expert, the decode lane's calls, rows and how many of them the recode cache served. The engine writes the file every `DS4_LANE_CENSUS_SEC` seconds (60) and at exit. `python3 engine/tools/ds4_lane_census.py <file> --bw iq1_s=…,iq1x=…` turns it into lane time by format, heat concentration, the ms per step that more recode budget would save (best value per GB first), how well the current recode budget is spent, and how much RAM cold copies hold. Calibrate `--bw` (GB/s per socket, in each format's own bytes) on the box with `ds4_iq1_fast_test --bench` and `ds4_iq2_rows_test --bench`.

### Replay bench (census profile)

`ds4_lane_bench --replay` times the CPU lane on the calls a real decode made, without a model, a GPU or any prompt: the
census's *shape* (format per layer, experts per call, tokens per expert, expert reuse, heat) is replayed on synthetic
weights through the same `gg::iq_cpu_*` entry points the engine uses, so every kernel switch runs through the real dispatch.

1. Count on the box. The totals of `DS4_LANE_CENSUS` are enough (the histograms are then estimated and marked `est=1`);
   `DS4_LANE_CENSUS_GROUPS=1` (`MAYA_DS4_` first, off by default, no engine decision reads it) adds the counted ones:
   tokens per expert (`G`), experts per call (`C`), reuse distance in lane calls (`R`):
   `MAYA_DS4_LANE_CENSUS=/tmp/census.csv MAYA_DS4_LANE_CENSUS_GROUPS=1 maya-ds4 ...`
2. Export the anonymised profile (counts only, no expert ids, tokens or prompts):
   `python3 engine/tools/ds4_lane_census.py /tmp/census.csv --export-profile lane_profile.txt`
   (`--synthetic --seed 7 --layers 8 --export-profile out.txt` writes a plausible one; `engine/tests/data/ds4_lane_profile_ci.txt` is CI's).
3. Replay it, one socket (14 cores) or both, after a 65 s warm-up, ABBA / BAAB of live switches over an identical sequence:

```bash
numactl -N0,1 -m0,1 build/cpu/ds4_lane_bench --replay lane_profile.txt --seed 1 --steps 100 --parts 2 --threads 28 \
  --warmup-s 65 --abba "iq1_lut=0;iq1_lut=1" --rounds 3 --recode iq1_lut --recode-mb 400 --json replay.jsonl
numactl -N0 -m0 build/cpu/ds4_lane_bench --replay lane_profile.txt --parts 1 --threads 14 --check --recode iq1x --recode-mb 400
```

`--parts 2` is the engine's NUMA split (part X: gate / up rows `FF/2`, down rows `E/2`, weights on node X, one pool a node on
its physical cores). `--abba "<A>;<B>"` takes comma lists of live switches (`name=value`; `iq1_lut`, `iq2_fast`; one line in
`ds4_iq_cpu.cpp`'s `kLive` adds a switch; unnamed ones stay on their environment). A round is ABBA then BAAB; every segment
replays the same steps, and the arms' output hashes must be bit-identical (exit 3 otherwise). `--check` runs the sequence once
and compares every arm and the recoded copies with a raw control (all live switches 0, no recoded copy). `--recode iq1x|iq1_lut|none`
with `--recode-mb` emulates the recode cache (`--recode-policy prof`: the engine's preload, `(heat+1) x 2.5` for iq1x / iq1_lut
layers, x 1.0 others, greedy to the budget; reported in bytes). Same `--seed` = same sequence (the hash is printed); the
generator uses its own PRNG. Each layer samples by heat among experts whose last use falls in the drawn reuse bucket.
An empty bucket falls back to the remaining heat. The summary counts distinct layer/expert pairs and shared pool
experts per step and overall. Each arm reports row jobs by raw format and recoded or fast kernel so you can check
which switches actually ran.

Weights are a pool of `--experts-per-layer P` experts per distinct format pair (layers with the same pair share it; the
default keeps the set near 400 MB, far above L3 so it streams from DRAM; a real expert comes back ~40 layers later, never
cache-resident, so reuse only matters for which experts the recode cache holds). Tokens per expert above 8 are split into
entries of 8 (`kMxCpuMaxN`), as the chunk path does. MXFP4 layers are skipped. The batches are the steps arrangement
(`DS4_CPU_FLOW=0`): same jobs and arithmetic as the flow tickets, but the phases do not overlap, so they time apart.

Columns (ms a decode step = one pass over all replayed layers; median, min, max, IQR over steps and segments):
`total` the calls' wall; `x-quant`, `h-quant` the serial activation quantisations on the caller; `gate/up`, `down` the phases'
wall; `dispatch ovh` phase wall minus the busiest thread's job time (pool start, tail, stragglers); `wait` threads x phase wall
minus all job time (idle threads); `kernel (sum)` the job times summed over threads. Then the call wall (median, IQR), per
format pair, and per tokens-per-expert bucket the entries' kernel time (gate/up, down, per token; summed over threads), and the
B/A ratio of the steps' median `total` for each adjacent segment pair and its median.

A kernel gain measured here is the lane's, not the model's: the lane is ~40 layers x ~3 experts of a decode step that also
spends time on GPU work, transfers and waits, so a few percent here is a fraction of that in tok/s. Decide on repeated ABBA,
never on one run; the CI profile is synthetic, so use a census of the box for numbers worth quoting.

### Recode plan (`MAYA_DS4_Q4X_PLAN=gain`)

The recode cache's preload ranks experts by `(profile hits + 1) x 2.5` (iq1x / iq1_lut layers) or `x 1.0` and converts both roles
(gate+up, down) of every pick. `MAYA_DS4_Q4X_PLAN=gain` (fallback `DS4_Q4X_PLAN`; off by default: unset = the score above, byte for
byte) instead plans over *roles*: a copy of one expert's gate+up or down is worth

```
saving = horizon x rate x sum_nt share(nt) x blocks x (t_raw(role, kind, nt) - t_recoded(role, kind, nt))
build  = conversion ns a block x blocks x nodes / conversion threads
```

and the roles with the most `(saving - build)` per byte are taken under the same slab cap (`MAYA_DS4_Q4X_GB` x
`MAYA_DS4_Q4X_PRELOAD` %). A role whose recoded form is not faster than the raw rows at the token counts it will see, or too cold to
repay its build within the horizon, is never chosen; a pick may hold gate+up only or down only (the lane serves `gu_p` / `dn_p`
independently). The rate is the layer's `entries_per_layer_step` (3) spread by the profile's hits; the token mix is a documented
default (the CI profile's). Runtime promotion (`MAYA_DS4_Q4X_HITS`) is unchanged: it fills what the preload left, whole experts,
never evicts. The preload logs `ds4: recode plan (gain): ...` with the bytes and the expected saving a decode step. Code:
`src/ds4/ds4_recode_plan.hpp` (pure C++, tests in `tests/ds4_recode_plan_test.cpp`).

The gain table gives ns per 256-weight block, raw and recoded, by role, kind (1 q4x, 2 iq1x, 3 / 4 q4x16, 5 iq1_lut, 6 / 7 / 8 q3x for IQ2_XXS / XS / S) and tokens per entry.
The built-in one was measured on the dev machine (Haswell-EP): **calibrate your own** on the box, one socket, idle, under the bench
lock, then point the engine at it:

```bash
numactl -N0 -m0 build/cpu/ds4_lane_bench --gain-calibrate gain.csv --threads 14      # ~10 s; --only gu:2,dn:1 for a subset
MAYA_DS4_Q4X_PLAN=gain MAYA_DS4_Q4X_GAIN=gain.csv MAYA_DS4_Q4X_GB=... maya-ds4 ...
```

`--gain-calibrate` streams whole experts' matrices (more than L3) through the lane's 64-row jobs for nt = 1..8, raw rows (the
production dispatch with the environment's switches) against each recoded form, and writes the median of the passes.
Raw IQ1_S defaults to `--iq1s-rows 0` like TP2. Pass `--iq1s-rows 1` to match an engine running with
`DS4_IQ1S_ROWS=1`. The bench prints this setting. Keep other overrides such as `MAYA_IQ1S_MULTI` consistent with the engine.
The CSV
(`#` comments; a file replaces the built-in points of every `(role, kind)` it mentions, interpolating between the nt it gives):

```
gain,<gu|dn>,<kind 1-8>,<nt 1-16>,<raw ns a block>,<recoded ns a block>
conv,<kind 1-8>,<ns a block, one thread's conversion>
param,<horizon_steps|entries_per_layer_step|conv_threads>,<value>     # defaults 20000, 3, 16
```

A malformed file is reported (`ds4: recode plan: <file>: line N: ...`) and the built-in table stays. Offline, the replay bench
compares the policies at an identical byte budget: `--recode-policy prof|gain [--recode-gain gain.csv] [--recode-horizon N]
--recode-pct P` (P % of what every candidate needs; `--recode-mb` as before), `--recode-seed S` (the policy sees seed S's hot set
while the replay runs another: the hot set moved), `--job-rows GU,DN` and `--act-local` (job size / remote-activation
sensitivity, bench only). Use `numactl -N1 -m1 ... --parts 1 --threads 14` on a machine whose node 0 is short of RAM: a part that
spills to the other node (`MPOL_PREFERRED`) makes the recoded copies, allocated last, slower than they are.

### Offline lane results (Dec 18, 2026, development box)

**This is not the production box.** The development machine is 2× Xeon E5-2699 v3 (Haswell-EP: same AVX2 + FMA + BMI2 ISA as
Broadwell, 18 cores and 45 MB L3 per socket, DDR4). The replay uses the synthetic CI profile
(`engine/tests/data/ds4_lane_profile_ci.txt`: 8 layers, IQ1_S gate/up with IQ2_XXS / IQ2_XS / IQ2_S down), seed 1, 390 MB of
weights. That is about 20 pool experts (~150 MB) per step, so the data is read from DRAM. No recode copy was used. Each row
below is one process:

1. 65 s of warm-up.
2. ABBA then BAAB, twice (16 segments of identical work). The output hashes of the two arms matched in every segment.

The ratio is B/A of the step's median `total`, taken over the 8 adjacent A/B pairs, as median (min–max). Raw output is in
[`docs/data/cpu-lane-2026-12-18/`](data/cpu-lane-2026-12-18/).

The arms are live switches, with `MAYA_DS4_IQ2_SELECT='xxs:5-16|xs:2-16|s:5,7-16'` exported and LUT, IQ2_FAST and both PF
switches set to 0:

| Arm | Live switches | Meaning |
|---|---|---|
| `own` | `iq1s_rows=1`, rest 0 | IQ1_S own rows (one-GPU path, or `DS4_IQ1S_ROWS=1`) |
| `ggml` | `iq1s_rows=0`, rest 0 | IQ1_S through ggml-cpu's dot (TP2 path default) |
| `cand` | `iq1s_rows=1 iq1_fast=1 iq1_fast8=1 iq2_fast2=1` | all candidates |
| `iq1` | `cand` without `iq2_fast2` | IQ1 candidates only |
| `iq2` | `own` + `iq2_fast2=1` | IQ2 candidate only |

| Run | Pinning, threads | A → B | B/A median (min–max) | A ms per step (gate/up, down) | B ms per step (gate/up, down) |
|---|---|---|---:|---:|---:|
| own_cand_14a | `-N0 -m0`, 14 | own → cand | **0.925** (0.917–0.931) | 13.10 (7.70, 4.54) | 12.11 (6.99, 4.28) |
| own_cand_14b | `-N0 -m0`, 14 | own → cand | **0.923** (0.916–0.932) | 13.18 (7.75, 4.58) | 12.18 (7.03, 4.31) |
| own_iq1_14 | `-N0 -m0`, 14 | own → iq1 | 0.946 (0.937–0.949) | 13.21 (7.75, 4.58) | 12.47 (7.02, 4.61) |
| own_iq2_14 | `-N0 -m0`, 14 | own → iq2 | 0.974 (0.966–0.979) | 13.16 (7.73, 4.58) | 12.83 (7.72, 4.27) |
| own_cand_18 | `-N0 -m0`, 18 | own → cand | 0.948 (0.914–0.980) | 11.14 (6.38, 3.92) | 10.50 (5.91, 3.72) |
| own_cand_28 | `-N0,1 -m0,1`, 28, 2 parts | own → cand | 0.937 (0.928–0.987) | 7.46 (4.16, 2.43) | 7.10 (3.92, 2.30) |
| own_cand_1 | `-C2 -m0`, 1 | own → cand | 0.914 (0.853–0.975) | 127.3 (82.3, 45.0) | 117.9 (75.4, 41.7) |
| ggml_cand_14 | `-N0 -m0`, 14 | ggml → cand | **0.586** (0.582–0.589) | 20.75 (15.22, 4.59) | 12.15 (7.01, 4.31) |
| ggml_cand_28 | `-N0,1 -m0,1`, 28, 2 parts | ggml → cand | 0.598 (0.593–0.611) | 11.43 (8.15, 2.39) | 6.85 (3.76, 2.26) |
| ggml_cand_1 | `-C2 -m0`, 1 | ggml → cand | 0.534 (0.518–0.561) | 216.8 (170.3, 44.8) | 116.1 (74.1, 41.5) |

Other phases, both arms, 14 threads:

| Phase | ms per step |
|---|---:|
| Activation quantisation (x + h) | ~0.80 |
| Dispatch overhead | ~0.05 |
| Wait (idle threads × phase wall) | ~6 |

The idle share comes from small groups: most entries have 1–2 tokens.

Memory: weights were 390.1 MB in every arm. The candidates add no stored copies, only per-call scratch. An earlier campaign, before the review fixes, gave the same ratios within ±0.02 (0.928, 0.596,
0.950, 0.976, 0.935, 0.616, 0.896, 0.552).

What this does and does not say:

* Against the IQ1_S own rows, the candidates take **6–9 % off the lane's wall** here. Two thirds of that comes from IQ1
  (FAST + FAST8) and one third from IQ2_FAST2. This is short of a 15 % target.
* Against ggml-cpu's IQ1_S dot, the candidates take about **40 %** off. On this machine ggml-cpu's dot is about 2× slower
  than the own rows at every token count, including one token. A source comment in `own_nt` claims the opposite for
  Broadwell at nt = 1 ("native wins"). That claim and the path the box actually runs (`DS4_IQ1S_ROWS`, `MAYA_IQ1S_MULTI`)
  decide which of the two rows applies. Measure it on the box with the campaign below.
* These are lane numbers from a synthetic profile on another CPU. Do not derive model tok/s from them (see the replay
  section above).

Kernel microbenchmarks (one socket, 14 threads, ns per 256-weight block, ABBA medians; IQ1 width 5120, IQ2 5120×2304):

| Kernel | Result |
|---|---|
| IQ1_FAST vs raw IQ1_S | −9 to −13 % at nt 2–4; about −4 % at nt 1 |
| IQ1_FAST8 vs raw IQ1_S | −8 to −13 % at nt 6–16; nt 5 is within noise |
| IQ2_FAST2 + SELECT vs lane default | in-spec cells 0.69–0.90 (XS 2–16: 0.69–0.76; XXS / S 5–16: 0.69–0.90); out-of-spec cells 1.00 ± 0.02 |
| IQ1_PF | −3 to −4 % at nt 1 on an idle socket, inconsistent under contention |
| IQ1X_PF | no consistent gain |
| `iq1_lut` vs iq1x | never faster at any nt |

Negative results (built, measured, not kept):

* For IQ1:
  * Broadcast + blend unpacking, `vpgatherqq` grid loads, fused gate + up over two rows, and a joint-unpack LUT across tokens.
  * Chunk pairing, which was not bit-exact.
* For IQ2: IQ2_S under IQ2_FAST loses because GCC turns its index loads into `vpextrw`. FAST2 at 1–4 tokens gains at most
  0–8 % (except IQ2_XS at 2–4), so those widths stay on the proven rows.
* For the recode budget: iq1x is DRAM-bound at nt = 1 from about 8 threads, so a recode only pays at nt ≥ 3.
* For the plan: `MAYA_DS4_Q4X_PLAN=gain` against the profile preload at the same byte budget was 3–14 % faster in the replay
  with about half the bytes and build time. Against no recode it was a wash on the CI profile and about −10 % on a
  high-token profile.
* `--act-local` (node-local activations) was slower. Job rows gu 8 / dn 64 looked about 4 % better in 2 repeats. That is not
  a result, and the engine is unchanged.

Gaps:

* No Broadwell, so the E5-2680 v4's 14 cores, DDR4-2133 and pdep timing are unmeasured.
* No real census, so the token and reuse mix is synthetic.
* The flow tickets' overlap of the GU, Q and DN phases is not replayed; the replay runs the steps arrangement.
* The MSVC build is unverified.
* IQ1_PF is unproven.
* No GPU window, so the engine path was not timed end to end.

#### Reproducing on the box

One command runs the correctness checks (exit 2 before any timing if one fails), the replay ABBA runs on one socket, both
sockets and one thread, the kernel microbenchmarks and a `MAYA_DS4_Q4X_GAIN` calibration. It takes about 40 min. Run it on an
idle box, from the repository root, with a CPU build directory or the unpacked CI artifact `ds4-cpu-benches`:

```bash
engine/tools/ds4/cpu_lane_campaign.sh build/cpu lane-campaign-$(hostname)-$(date +%Y%m%d) \
  --profile lane_profile.txt        # optional: a profile exported from the box's census (default: the CI profile)
```

`--dry-run` prints the commands and `--quick` is a 5-minute smoke test. `summary.txt` lists the B/A median per run, and every
run's `.txt` / `.jsonl`, `env.txt` and `gain14.csv` are in the output directory.

#### A/B for the next GPU window

This uses the resident A/B protocol above: warm, control, candidate, candidate, control, the planner fixed, and identical IDs
and pair logits required. Keep all GPU, CUDA Graph, session and draft settings as in production.

```bash
# control: production environment unchanged
# candidate (CPU kernels only; everything else identical):
DS4_IQ1S_ROWS=1 MAYA_DS4_IQ1_FAST=1 MAYA_DS4_IQ1_FAST8=1 \
MAYA_DS4_IQ2_FAST2=1 MAYA_DS4_IQ2_SELECT='xxs:5-16|xs:2-16|s:5,7-16'
```

If the box already runs `DS4_IQ1S_ROWS=1` or `MAYA_IQ1S_MULTI=1`, keep that in both arms and add only the other four. Use
the campaign's `s14_ggml_cand` and `s14_own_cand` ratios to predict which case applies. Optional later arms, one change at a time:

* `MAYA_DS4_Q4X_PLAN=gain MAYA_DS4_Q4X_GAIN=gain14.csv` against the current preload, with the same `MAYA_DS4_Q4X_GB`.
* `MAYA_IQ1S_MULTI=1 MAYA_DS4_IQ1_PF=1` instead of `DS4_IQ1S_ROWS=1`.

### Production A/B on the Broadwell box (Dec 19, 2026)

Raw data: [docs/data/night-2026-12-19](data/night-2026-12-19/README.md). Greedy load with fixed seeds, admission closed,
engine idle otherwise. Metric: median CPU-lane ms per decode step.

**Method findings.**

* Right after a restart the engine is cold: the second identical run had +92 % prefill and 33 % shorter agent wall
  time. Discard one warm-up gate per arm.
* Every restart places experts differently between VRAM and RAM. The same build, warmed up, moved round time by
  +13 % and lane time by +11 % between two restarts. A restart A/B cannot resolve effects of a few percent.
* tok/s gates fail even A against A: greedy answers still differ in length between runs. Compare lane ms in one
  process instead. The `TLLX_LIVE_<kernel>=0|1` lines in the live-tune file switch the PR #14 kernels while the
  engine runs, which allows ABAB without a restart.

| Change | Kind | CPU-lane ms, B vs A |
|---|---|---|
| `DS4_IQ1S_ROWS=1` + `MAYA_DS4_IQ1_FAST=1` | restart A/B, both arms warm | **+8.9 %** (38.9 → 42.4), round +7.3 % |
| `MAYA_DS4_CPU_LANE=cores` (no SMT) | restart A/B, both arms warm | **+6.4 %** (43.3 → 46.1) |
| `MAYA_DS4_Q4X_MODE=iq1x` | restart A/B | −1.5 %, inside restart noise |
| `DS4_IQ2_FAST` on vs off | ABAB, one process | +2.7 % / −2.6 %: no effect |
| `iq2_fast2` | ABAB, one process | −0.0 % / +5.4 % |
| `iq1_pf` | ABAB, one process, 5 pairs | −4.2 / −2.4 / −8.3 / **+3.9** / −9.5 %, mean **−4.1 %** |

The rule fixed before the runs (every pair faster, mean ≤ −3 %) failed on one `iq1_pf` pair. The owner adopted
`iq1_pf` anyway: production runs `MAYA_DS4_IQ1_PF=1` since Dec 19, 08:16 UTC (image `pr14live-57e4305`, engine binary
`57e43058…`).

**Warm production run with `iq1_pf` (08:28–08:34 UTC, same process as production, no restart).** Round 86.3 ms, lane
40.1 ms, prefill 859 tok/s, thinking 42.9 tok/s (engine) with draft acceptance 0.678. The previous build's two warm
runs on two other restarts measured round 82.3 / 93.0 ms, lane 38.9 / 43.3 ms, thinking 48.0 / 41.8 tok/s and
acceptance 0.736 / 0.718. The new run lies inside that restart spread, so it shows no gain and no clear loss. The lower
acceptance is plausible because `iq1_pf` with `MAYA_IQ1S_MULTI=1` moves one-token IQ1_S calls from ggml-cpu's dot to
the own rows. Those rows are not bit-identical to ggml, so greedy answers and drafts change.

**Where a decode step's GPU time goes (Dec 19, 10:26 UTC, GPU step trace, 6 warm replays).** Sync time 58 ms a step:
attention 25.7 ms (44 %), VRAM experts 12.2 (21 %), routing 5.8 (10 %), combine 5.5 (9.5 %), TP all-reduce 4.3 (7 %),
**waiting for the CPU lane 2.1 ms (3.6 %)**, residual 1.3, head 0.8, gaps 0.6 ms. The 34 captured steps agree (lane wait
4.0 ms). Since the pipeline went live (Dec 17) the CPU lane is off the critical path, which is why the lane work of
Dec 18–19 barely moved decode. The GPU side, above all attention, sets the step now.
[Data](data/2026-12-19-gpu-trace/README.md).

**Fixed draft cut against the cost plan (same window, in one process).** `DS4_DSPARK_CUM_LIVE=0.35` against the
production cost window: acceptance up (0.71 → 0.79, 0.68 → 0.83), but fewer tokens a round and longer rounds; thinking
−13.1 / +4.1 %, other −11.2 / −6.1 %. The cost plan stays.

**Census (5,141 decode steps).** Each step makes 113 expert calls with 1.18 tokens per call. By bytes the formats are
IQ2_XXS 40 %, IQ1_S 36 %, IQ2_XS 14 % and IQ2_S 8 %. The 2 GB recode cache serves about 3 % of the calls and saves
0.00 ms per step in the model; 0.66 GB of it is slower than the raw rows. A bandwidth model predicts 20 ms per step
against about 41 ms measured: at one token per call the lane is compute-bound.

### Ein Token auf Broadwell (19.12.2026)

Beide AVX2-Schalter sind standardmäßig aus. `MAYA_DS4_…` hat Vorrang vor `DS4_…`. Eine 1 schaltet den jeweiligen Pfad ein.

* `MAYA_DS4_IQ1_ONE` / `DS4_IQ1_ONE` nutzt im IQ1_S-Prefetch-Pfad (`IQ1_PF=1`) bei genau einem Token und Breite 5120 den vorhandenen Kern mit gepackten Q8-Aktivierungen. Die Zeilen eines Jobs teilen sich das gepackte Q8 und die Paarsummen. Der allgemeine Schalter `IQ1_FAST` bleibt aus.
* `MAYA_DS4_IQ2_ONE` / `DS4_IQ2_ONE` greift nur bei einem Token für IQ2_XXS Down, wenn die bisherige Auswahl `IQ2_FAST` ergibt. Der Kern liest Q8 direkt, hält die Skalen in Registern, lädt zwei Zeilen voraus und addiert gerade und ungerade 32er-Gruppen getrennt als Integer. Die Reihenfolge der Gleitkommaoperationen bleibt erhalten. `IQ2_FAST2` und die Formatauswahl haben weiter Vorrang.

Für einen Vergleich im selben Prozess unterstützen neue Builds `TLLX_LIVE_iq1_one` und `TLLX_LIVE_iq2_one` in der bestehenden Live-Tune-Datei. Nach dem Wechsel das Abfrageintervall von zwei Sekunden abwarten. Entfernen der Zeile stellt den Umgebungswert wieder her.

[Messdaten und Anleitung](data/lane-one-2026-12-19/README.md) · [Replay-Skript](data/lane-one-2026-12-19/replay.sh). Der Kontrollarm verwendet `iq1s_rows=0`, `MAYA_IQ1S_MULTI=1`, `MAYA_DS4_IQ1_PF=1`, `MAYA_DS4_IQ2_FAST=1` und `MAYA_DS4_IQ2_SELECTIVE=1`. Drei Threads, ein NUMA-Teil, neun Schritte pro Segment, drei Runden ABBA/BAAB nach mindestens vier Sekunden Aufwärmen. Zeiten je Schritt sind Mediane. Die letzte Spalte zeigt Median und Spannweite der zwölf paarweisen Änderungen.

| B | A (ms) | B (ms) | Änderung B/A |
|---|---:|---:|---:|
| [IQ1_ONE](data/lane-one-2026-12-19/iq1.log) | 159,46 | 158,32 | -0,42 % (-3,49 bis +9,04 %) |
| [IQ2_ONE](data/lane-one-2026-12-19/iq2.log) | 164,59 | 164,02 | +0,03 % (-3,69 bis +2,67 %) |
| [Beide](data/lane-one-2026-12-19/both.log) | 170,79 | 170,40 | -0,25 % (-5,22 bis +2,23 %) |

Alle 72 Segmente ergaben denselben Ausgabe-Hash `e22d4857b8a59c07`. Für das Formatpaar IQ1_S/IQ2_XXS sank im kombinierten Lauf der Median für Gate/Up von 2,458 auf 2,404 ms und für Down von 1,489 auf 1,438 ms. In der gesamten Lane gewann B in jedem Versuch nur sechs von zwölf Paaren. Damit bleibt der Nutzen unter Last offen. Die Produktionswerte bleiben unverändert.

### DeepSeek answer boundaries (#1392)

Set `MAYA_DS4_RECLOSE_STRICT=1` (fallback `DS4_RECLOSE_STRICT=1`) for
thinking requests that can wait for complete answer segments. The default
keeps the upstream 400-character streaming window. Strict mode holds the
current segment up to the request's generation limit, forwarding keepalives.
A second end-of-thinking token reclassifies the held segment as reasoning.
A distinct opening token at a clean content boundary preserves preceding
answer text. Tool events release the buffer. This changes neither sampling
nor the number of generated tokens.

Measure time to first **visible answer** separately from first engine token.
The trade-off is delayed output and memory proportional to buffered events.
A stray second close can hide genuine answer text. Commentary without any
control token cannot be distinguished from intended prose. Run
`python -m unittest serve.test_ds4_reclose` from `engine/` with server
dependencies installed. Unset the switch to restore normal streaming.

## Adaptive TP2 experiments

All new policies are opt-in. Start with fixed placement and the split GPU
verification above. Keep `MAYA_DS4_FLY_WINDOW=0`, `DS4_COPY_IDLE=0`, and
budget for ordinary and split graphs together. Eight buckets are a starting
point only. Monitor both devices and stop on memory pressure.

```bash
export MAYA_DS4_LANE_PIPE=1 MAYA_DS4_GRAPHS=1 MAYA_DS4_GRAPHS_WINS=8
export MAYA_DS4_LANE_PIPE_GRAPHS=1 DS4_COPY_IDLE=0 MAYA_DS4_FLY_WINDOW=0
common=(--pack "$PACK" --gpus 0,1 --tp 2 --dspark on --profile-readonly)
MAYA_DS4_LANE_BALANCE=1 MAYA_DS4_LANE_GRAPH_HOT=1 \
  timeout -k 30s 60m maya-ds4 "${common[@]}" --no-expert-cache --ids "@$IDS" --lane-pipe-check
timeout -k 30s 30m maya-ds4 "${common[@]}" --no-expert-cache --ids "@$IDS" --parallel 2 --multi-check --n 128
```

The expanded check forces all three cuts for each width from 4 to 16,
exercises compact refill, and bypasses adaptive admission to require real
replays. Use at least 69 prompt tokens. Check rejected drafts, logits,
continuation, the single deliberate refusal and recovery before timing.
These CLI checks do not exercise live swaps or request feedback.

For an isolated `--serve --parallel 2` instance, enable one policy at a time.
Use a private `DS4_LIVE_TUNE` file for changes between requests. A changed
generation invalidates split keys and resets cut costs. Warm each arm again.

* **Session placement** requires loading with expert cache enabled (omit
  `--no-expert-cache`), `MAYA_DS4_LANE_SESSION=1`,
  `MAYA_DS4_SESSION_SWAP=1` and `MAYA_DS4_SESSION_SWAP_PREFILL=1`.
  Run a correctness pass with `DS4_CHECK_SWAPS=1` and then unset it completely
  for timings. Require actual swaps and `post_swap` hits. Compare fixed-seed
  outputs with a frozen control. Check for changed expert bytes and stale
  routing after moves. Live `MAYA_DS4_LANE_MIGRATE=0` drains and freezes
  placement. Earlier moves and heat survive. Reload the original profile
  with fixed placement for a clean baseline.
* **Split** with `MAYA_DS4_LANE_BALANCE=1` times the full solo window,
  including the CPU join. It probes midpoint and adjacent cuts for 18 windows
  per width and context band (below 8k, 8k to 32k, 32k and up), then probes
  once per 32. Switching needs a 4% estimated gain. Pairs keep their boundary.
* **Graphs** with `MAYA_DS4_LANE_GRAPH_HOT=1` share one refill journal per
  rank and retain at most four split buckets within the global limit. The
  first two visits to a shape run eagerly. Recapture after eviction needs
  eight visits since the last attempt. Every 16th visit runs eagerly.
  After four hits and three eager samples, replay must beat eager by 1%
  or wait for a probe. Capture time still counts towards request throughput.
  Inspect `ds4: split` for shifts, hits, captures, skips, evictions, invalidations
  and fallbacks. Overlapping requests share some counters.
* **Drafts** with `MAYA_DS4_DRAFT_FEEDBACK=1` learn from verified DSpark
  prefixes separately per request and engine-reported phase. Every eight
  rounds set a cap of 2 below 55% acceptance, 5 below 75%, otherwise 10.
  Probe the normal horizon after each 16 rounds. Confidence and cost controls
  can still shorten it. Check `ds4: draft feedback` and measure accepted
  tokens per verification as well as end-to-end throughput.

For the precision experiment, use the matching original Flash DSpark GGUF
with MXFP4 routed experts. Keep the existing dense tensors and trunk. Use
a fresh output directory and separate caches for each layout.

```bash
python3 engine/tools/ds4/drafter_overlay.py "$PACK" "$GGUF" "$OUT" --blocks 0
maya-ds4 --pack "$OUT" --pack-info
```

Omit `--blocks 0` for all three blocks. Both source files must stay mounted.
Pack inspection checks metadata only. Verify residency, both GPU memory
margins and actual acceptance before making any performance claim. Keep
the original pack for rollback. Compare warm ABBA runs after at least
65 seconds per arm, using identical token traces at 8k, 32k and 64k,
solo and paired, separating thinking, coding and lookup-heavy traffic.
Keep cold-start figures separate. Unset the experimental switches and
restore the original pack and placement to return to the control.

## Offline loop reproduction

From the repository root, with Python and Jinja2 installed, run the following.

```sh
cd engine
python -m unittest serve.test_loop_guard serve.test_deepseek_tool_block serve.test_ds41_conformance serve.test_ds4_reclose
python tools/ds4/replay_loops.py
c++ -std=c++20 -O2 -Isrc/ds4 -Iinclude tools/ds4/replay_fly.cpp src/spec/suffix_drafter.cpp -o /tmp/replay_fly
/tmp/replay_fly
```

The Python replay feeds scripted DSML through the DeepSeek template, server and Anthropic adapter. No shell commands run. Each digit counts the repeated call returned on one turn. Other calls must survive. `MAYA_LOOP_GUARD_PARALLEL=1` is simulated alongside the legacy behavior with thinking both on and off. A changed result resets that key's count. The guard cannot see an external state change before it receives a new result. A new substantive user message resets the history. Identical calls can still pass in the same batch before the threshold.

The C++ replay uses the real suffix drafter and FLy helpers, with a synthetic verifier that picks an exit at each cycle boundary. It commits the bonus pick too. It tests periods 3–128 at widths 7 and 15 and caps each run at 12 copies. The target-repeats control deliberately picks the loop itself. `MAYA_DS4_FLY_NO_REPEAT=1` must preserve the target decision in both cases. Long gaps test a copied continuation beyond 16K. The replay models individual windows, without the GPU, scheduling policy or learned logits. Counts are regression fixtures, not a production loop rate.

For model validation compare exact verification, FLy alone, protected FLy, then protected FLy with the parallel guard. Hold prompts, seeds, sampler settings and hardware constant. Measure repeated commands, valid progress, latency and warmed decode throughput separately. Include long sessions since checking the full token prefix can add CPU time. Both protections default off.

## Persistent shared starts (experimental, off by default)

Use a private slot volume and a single writer. Treat the files like conversation
slots. A model slot contains recoverable token IDs and KV state. The separate
learning database stores only SHA-256 fingerprints and layout masks. Users
sharing a cache may infer a hit from timing. Use separate volumes and engine
processes across trust boundaries.

Enable these settings in both the server and engine environment before startup.

- `MAYA_DS4_STATIC_FIRST=1` moves session metadata behind system text and tools.
  `MAYA_DS4_PREFIX_TIERS=1` separates the core, installation (secondary system
  messages and MCP tools), stable user-role reminders and session. A shared
  start must reach the server minimum of 1024 tokens and the engine's
  `MAYA_DS4_PREFIX_MIN`. Tiering replaces the shared-only mode's 4096 floor.
- Set `MAYA_DS4_PREFIX_LEARNING_DIR` to a private 0700 directory on persistent
  storage. On a new conversation the server compares structured metadata with
  the same template seen earlier. Changed fields move to the session section.
  The initial layout is pinned by input fingerprint. Each table holds up to
  16384 entries. Eviction or unavailable storage can cost reuse. Free prose and
  arbitrary instructions are not candidates for learned reordering.
- Set `MAYA_DS4_RESTORE_POINTS=4`, `MAYA_DS4_SLOT_KEEP=1`,
  `MAYA_DS4_SLOT_DIR` to a private volume and `MAYA_DS4_PREFIX_KEEP=32`.
  `MAYA_DS4_PREFIX_GB` bounds the RAM payload (default 2 GiB).
  Set `MAYA_DS4_PREFIX_EPOCH` to an immutable model, tokenizer and build
  revision. Rotate it when weights or computation change, including in-place
  replacements with identical file sizes. The engine also checks its slot
  identity and build ID. Files in `shared-prefix-v1` are written via rename
  and restored at startup. An unreadable file produces a miss.
- To disable, unset the static, tier, learning and epoch settings and restart.
  Existing slot files remain intact. Disable automatic seed requests when
  measuring recovery from disk.

Run `python -m unittest serve.test_prefix_tiers serve.test_ds4_restore_points`
from engine/. Compile tests/test_prefix_disk.cpp with C++17 and -Isrc/ds4,
then run the executable with `save` and `load` in the same **empty temporary**
directory. This exercises the container format with synthetic slots.

For GPU validation capture TTFT from submission to first generated token for
a cold start, a different user with changed tools and a second directory.
Restart without prewarming and repeat. Check the reuse count against the exact
common token prefix. Compare greedy output and logprobs with cold reads of
the identical rendered prompt, solo and paired. Separately test instruction
following and tool use because static-first changes prompt ordering. No
latency or output parity guarantee follows from the CPU tests.

### Reminder learning

With tiering enabled, a historical time in a long user-role reminder does
not exclude the document from the first checkpoint. Leading session labels
and short dated metadata still follow the checkpoint. The server compares
hashes of leading blocks within each template and moves changed values to
the session. Exact input pins keep follow-ups stable. The server never
substitutes text from another request. A spare checkpoint for large prompts
can preserve the first 1024 tokens across version differences. When both
deeper checkpoints are needed they take priority. A new document must be
read once. Verify the second request with a different directory and question.

## GPU-Zeiten im TP2-Split-Pfad

Im laufenden Prozess in der von `DS4_LIVE_TUNE` bezeichneten Datei eine eigene Zeile
`TLLX_LIVE_gpu_trace=64` setzen. Beim nächsten Request liest der vorhandene
Live-Tuner die Datei neu ein. Zum Abschalten die Zeile auf 0 setzen oder aus
der Datei entfernen. Ohne Eintrag ist die Messung aus. Ein geänderter Wert
setzt den Zähler zurück. Zulässig sind 1 bis 1000000. Die Datei selbst muss
lesbar bleiben. Ein Reload ändert wie bisher die Graph-Generation und kann
die adaptive Fensterwahl zurücksetzen. Nach jeder Änderung neu aufwärmen.

Der Zähler läuft über Anfragen hinweg und erfasst jedes N-te geteilte
Solo-Forward mit zwei GPUs. `DS4_LANE_PIPE=1`, `DS4_PROF=0` und die oben
beschriebenen Split-Graph-Schalter verwenden. Ungesplittete Schritte,
Prefill und Multi sind ausgeschlossen. Bei ausgeschalteter Messung werden
keine Trace-Events erzeugt oder aufgezeichnet. Der Trace fügt beim Capture
vier explizite Event-Knoten pro Post ein. Der Cache unterscheidet Graphen
mit und ohne Zeitmessung. Fill reiht keine Events ein. Die übrigen Marken
liegen auf dem Hauptstream außerhalb des Graphen. Ein abgelehnter Capture
folgt dem vorhandenen Eager-Rückweg. `mode=eager`, `capture` und `replay`
getrennt auswerten. Nur Replay beschreibt den warmen Graph-Pfad.

Eine Zeile `ds4: gpu_trace step=… n=… rows=A+B layers=… mode=… head_rank=…`
je Stichprobe. `sync_ms` ist derselbe Zeitraum wie der einzelne Hosttimer
für `head_ms`. Die Abschnittsfelder enthalten der Reihe nach, durch Schrägstriche getrennt,

1. Millisekunden auf dem Head-Rank innerhalb des Host-Syncs,
2. Prozent des Syncs,
3. Millisekunden über den gesamten gemessenen Ablauf von Rank 0,
4. dasselbe für Rank 1,
5. bei den wiederholten Abschnitten die mittlere Dauer auf dem Head-Rank
   in µs je Halbblock über alle Schichten und A/B, einschließlich Nullzeiten.

| Feld | Intervall |
|---|---|
| embed | Eingabekopie, Embedding und Initialisierung |
| attn | Post bis Attention-Reduktion und deren Nacharbeit |
| route | FFN-Vorbereitung, Router und Veröffentlichung |
| experts | Shared- und VRAM-Experten einschließlich Stream-Join |
| wait | mx_wait_kernel vor Combine, bei fehlender Mailbox exakt null |
| combine | Ergebnissumme nach dem Wait |
| tp | beide All-Reduces samt Peer-Wartezeit und ggf. fusioniertem Post |
| residual | letzte Residual-Aktualisierung |
| head | Head-Aufruf einschließlich Norm und Logits |
| gap | zwischen den markierten Post-, Finish- und Head-Abschnitten, inklusive Tap-Kopien |
| outside | Teil des Host-Syncs außerhalb der GPU-Marken |

Nur die erste Spalte je Abschnitt summieren. Der Peer kann während des
Lane-Waits in TP stehen. `peer_overlap_ms` ist deren zeitlicher Schnitt im
Sync und bereits enthalten. Je Gerät wird nach Stream-Ende ein Event zwischen
zwei Host-Zeitstempeln verankert. `align_us` summiert die halben Klammerbreiten
ohne Taktdrift. Events messen Stream-Zeit einschließlich Launch-Lücken im
Abschnitt. Reine aktive Kernelzeit und alle einzelnen Leerlaufintervalle
erfordern zusätzlich einen Kernel-Trace. Der Wait enthält auch die Kosten
einer sofort erfolgreichen Prüfung.

### Prüfung auf isolierten GPUs

Mit den Variablen aus [GPU verification](#gpu-verification) eine eigene
Tune-Datei nutzen. Der Referenzpfad ohne Split bleibt in beiden Läufen
ohne Events. Der Check vergleicht aus demselben Slot die Verify-Ergebnisse,
Logits und Folgetokens auch bei Capture und Replay.

```bash
export DS4_LIVE_TUNE="$(mktemp)" MAYA_DS4_LANE_PIPE_GRAPHS=1
unset MAYA_DS4_LIVE_TUNE
for n in 0 1; do
  printf 'TLLX_LIVE_gpu_trace=%s\n' "$n" >"$DS4_LIVE_TUNE"
  timeout -k 30s 30m maya-ds4 "${common[@]}" --ids "@$IDS" --lane-pipe-check 2>"trace-$n.log" || exit 1
done
! grep -q 'ds4: gpu_trace ' trace-0.log || exit 1
grep -q 'ds4: gpu_trace .*mode=replay' trace-1.log || exit 1
```

Danach warm mit festen Prompts, Seeds und identischer Fensterwahl A/B/B/A
bei 0/64/64/0 messen. Schritte, Wandzeit, Capture- und Replay-Anteile sowie
Tokenparität prüfen. Bei 84 ms je Schritt liegt die 3-%-Grenze bei
161,28 ms Zusatzzeit je 64 Schritte. Beispielrechnung für warme Treffer
mit 1770 Event-Slots, je 10 µs für Aufzeichnung und Auslesen zusammen
und weiteren 5 ms pro Probe ergibt 22,7 ms bzw. 0,42 %. Diese Annahmen
sind ungemessen. Zusätzliche Verdrängungen und Captures im Graph-Cache
können den Ansatz übersteigen. Bei mehr als 3 % seltener messen.

### Attention-Unterabschnitte

Bei aktivem `TLLX_LIVE_gpu_trace` zerlegt derselbe Trace den Abschnitt `attn`
ohne eigenen Schalter weiter. `layer()`, `attn_core()` und `attn_sel()` setzen
je Halbblock elf weitere Marken auf den Hauptstream, beim Capture als
explizite Event-Knoten wie ArBegin bis Experts. Fill reiht keine ein. Eine
Marke, deren Teil die Schicht überspringt, folgt direkt der nächsten und
zählt null. Ohne Trace gibt es weder Events noch Knoten noch andere
Graph-Schlüssel.

Die Zeile `ds4: gpu_trace` bekommt am Ende neue Felder. Ihre Spalten sind
dieselben wie bei `attn` (Sync-ms Head-Rank, Prozent des Syncs, volle
Stream-Zeit Rank 0, Rank 1, µs je Halbblock auf dem Head-Rank), aber durch
**Doppelpunkte** getrennt. Auswertungen, die alle Schrägstrich-Felder zu
`sync_ms` summieren, bleiben damit richtig. Die neun `attn_*`-Felder ergeben
zusammen exakt `attn`.

| Feld | Intervall im Code | Kernel |
|---|---|---|
| attn_engram | Post bis nach `engram_gate` | Hostkopien, `engram_dequant`, Q6_K 6144→25600, `engram_gate` (nur Schichten mit Engram) |
| attn_hc | bis nach `hc_pre_norm` | HC-Eingang und Norm auf dem Hauptstream. Mix und Split laufen mit `hc_side` auf `st2` und erscheinen nur, wenn `attn_rest` auf sie wartet |
| attn_proj | bis nach Q-B und Q-RoPE | `attn_in_jobs` (Q-A+KV als Q6_K, in Schichten mit Kompressor dazu dessen BF16-KV und -Gate), Q-Norm/INT8 (`finish`), Q-B (Q6_K), Q-RoPE (`finish`) |
| attn_win | Ring bis Index-Keys, dazu Schreiben der komprimierten KV | `ring_to_ext`, KV-`finish`, `ext_to_ring` bzw. `kv_rows`; Kompressorzustand (`copy_regions`, `compress` bzw. `finish`); Index-Key-Projektion und `finish`, `replicate`; nach Top-k das KV-`finish` mit FP4 und `replicate` |
| attn_idx | Index-Query und Scores | `i_wq_b` (BF16), `finish` (RoPE, FP4p), `gemv_f16_rows`, `index_score` |
| attn_topk | Kandidaten und Auswahl | `block_max`/`cand_blocks`, `topk` bzw. `topk_seg`/`topk_merge` |
| attn_sparse | Sparse-Kern | `unpack_sel` + `sparse_attn` bzw. `sparse_attn_packed` |
| attn_out | inverse RoPE bis ArBegin | `finish` (inverse RoPE, FP8), O-A (8 Q6_K-Jobs), O-B (Q6_K) |
| attn_rest | ArEnd bis Route | Warten auf den HC-Nebenstrom, Ablation, `hc_post` |

Danach folgen vier Q6_K-Details, die bereits in `attn_proj` bzw. `attn_out`
enthalten sind und nicht addiert werden: `proj_qakv` (`q8_quant` plus Q-A+KV, ggf. Kompressorprojektionen),
`proj_qb` (Q-Norm, Q-B, Q-RoPE), `out_oa` (O-A), `out_ob` (O-B). Mit
`DS4_FIN_FOLD` und `DS4_KV_ONE` wandert die Q-RoPE nach `attn_win`, mit
`DS4_FIN_FOLD` die inverse RoPE in `attn_sparse`. In Produktion sind beide aus.
Sind Teilmarken auf einem Rank ungeordnet oder nicht lesbar, entfallen nur
die neuen Felder und die Zeile endet auf `attn_split=discarded`. Die
Basisfelder bleiben gültig.

```bash
python3 engine/tools/ds4/gpu_trace_attn.py engine.log           # je Modus
python3 engine/tools/ds4/gpu_trace_attn.py engine.log --rows    # je Modus und Zeilen
python3 engine/tools/ds4/gpu_trace_attn.py engine.log --json
```

Das Skript prüft je Zeile, dass die Basisfelder `sync_ms` und die Teile
`attn` ergeben. Nur `replay` beschreibt den warmen Graph-Pfad.

**Aufschlag, Schätzung, ungemessen.** Je Rank kommen 11×80 = 880 Event-Slots
hinzu, zusammen 3530 statt 1770. Mit denselben Annahmen wie oben (10 µs je
Slot für Aufzeichnung und Auslesen, 5 ms je Probe) sind das 40,3 ms je
64 Schritte bzw. 0,75 % bei 84 ms je Schritt, unter der 3-%-Grenze. Die
Knoten liegen im Graphen auf dem kritischen Pfad. Bei angenommenen 0,5–2 µs
GPU-Zeit je Knoten verlängern sie den gemessenen Schritt um 0,4–1,8 ms.
Diese Zeit steckt in den Teilen selbst. Daher im Messfenster `attn` und
`sync_ms` mit dem Trace ohne Unterteilung vergleichen (19.12.2026:
`attn` 25,73 ms, Replay) und Teile unter etwa 0,1 ms nur als Größenordnung
lesen.

## Q6_K auf Volta messen

Der Versuch ist standardmäßig aus. `MAYA_DS4_Q6K_FAST=1` hat Vorrang vor
`DS4_Q6K_FAST=1`. Im laufenden Prozess setzt eine Zeile
`TLLX_LIVE_q6k_fast=1` in der Datei aus `DS4_LIVE_TUNE` den Versuch für
beide Ranks. `=0` schaltet zurück. Nach Entfernen der Zeile und erneutem
Einlesen gilt der Startwert. Der Reload ändert die Graph-Generation.
Vor Messungen die neuen Graphen aufwärmen.

Der Warp bearbeitet eine Ausgabezeile. Er lädt bis zu vier 210-Byte-Blöcke
gemeinsam über ausgerichtete 16-Byte-Zugriffe in Shared Memory und den
Rest in 16-Bit-Schritten. Das GGUF-Layout bleibt unverändert. Die Lanes
verarbeiten dieselben 32er-Gruppen mit demselben DP4A- und FP32-Code.
Für andere K, unpassende Ausrichtung, gemischte Spaltenzahlen oder mehr
als acht Spalten bleibt der bisherige Pfad aktiv. Der Versuch kostet
6912 Byte Shared Memory pro Block. Zusätzliche Synchronisation und
Bankkonflikte können den Vorteil der gebündelten Lesezugriffe aufheben.

Im Verzeichnis `engine` mit einem für CUDA und sm_70 konfigurierten Build:

```sh
c++ -std=c++20 -O2 -ffp-contract=off tests/ds4_q6_cpu.cpp -o build/q6_cpu
build/q6_cpu
cmake --build build --target ds4_gguf_test -j3
# Ausschließlich im freigegebenen Fenster auf einer freien GPU
tests/ds4_q6_window.sh 0 build/ds4_gguf_test > q6.csv
```

Der CPU-Test prüft den Byte-Transfer und einen analytischen Skalarfall.
Der CUDA-Test verwendet synthetische Gewichte und alle B von 1 bis 8.
Er vergleicht pro Spalte neun Zeilen je Job mit der CPU und sämtliche
Ausgaben aller GPU-Varianten bitweise. Ein Fehler oder unerwarteter
Fallback bricht den Lauf ab. Nur bei Exitcode 0 auswerten.

| Aufruf pro Rank | K | Ausgabezeilen | Häufigkeit pro vollem Split-Schritt |
|---|---:|---:|---:|
| qa_kv | 5120 | 1280 + 512 mit gemeinsamer Eingabe | 80 |
| qb | 1280 | 16384 | 80 |
| oa | 4096 | 4 × 1024 mit getrennten Eingaben | 80 |
| ob | 4096 | 5120 | 80 |
| engram | 6144 | 25600 | 4 |

Die CSV enthält den Median aus sieben CUDA-Event-Intervallen mit je
50 Aufrufen nach zehn Aufwärmrunden. `mv_nc` und `warp` messen nur den
GEMV, `full_base` und `full_warp` zusätzlich die Rundung in `gguf::mv`.
GB/s zählt jeweils nur die Gewichtsbytes einmal pro Aufruf. `q8` misst
`q8_quant_jobs_kernel` separat mit 164 Byte pro 32 Eingabewerte.
Das sind logische Bytes. Kleine Matrizen können im L2 liegen.
Für einen Schritt mit B₁ und B₂ je Form die beiden Zeiten addieren und
mit der halben Häufigkeit multiplizieren. Vor Übernahme zusätzlich
warme A/B/B/A-Replays und Greedy-Parität für Solo und Paar prüfen.

## FP4p-Indexer auf Volta mit 128 Keys pro Block

In der von DS4_LIVE_TUNE bezeichneten Datei aktiviert eine eigene Zeile
`TLLX_LIVE_index_tile128=1` die Variante beim nächsten Request. 0 oder Entfernen
der Zeile deaktiviert sie. Standard aus. Die Live-Generation trennt die Graphen.
Der Test betrifft CUDA-Decode mit 32 Köpfen zu 128 Werten und bis zu acht Zeilen
pro Aufruf, einschließlich der Kandidaten aus Schicht 20. Der bestehende
Tensor-Core-Pfad hat Vorrang. Prefill und Mehrfachsessions bleiben unverändert.

[1CatRT Mode A](https://github.com/1CatAI/1CatRT/blob/1232761c4a84a85207a166845e8cbd6ed491e360/csrc/sm70/kernels/attention/mla_indexer_v4.cu)
liefert das Vorbild für die Kachelung. Je 16 Lanes laden 64 zusammenhängende
Codebytes und vier Skalenbytes. 17 Wörter pro Zeile verteilen die späteren
Zugriffe auf 32 Shared-Memory-Bänke. FP32-Reihenfolge und Score-Layout bleiben
erhalten. Zusätzliche Barriere, doppelte Query-Loads und 25.728 Byte Shared
Memory pro Block können den Vorteil aufheben. Noch keine GPU-Messung.

- CPU mit `python3 engine/tests/index_tile128.py` und g++ mit C++20. Simuliert
  beide Kerneltexte mit synchronen Phasen und prüft jedes Score-Bit und Padding.
  GPU-Codegenerierung und Scheduling bleiben offen.
- Auf einer freien V100 mit aktiviertem Test-Build `cmake --build build --target ds4_index_score_tc`
  und `build/ds4_index_score_tc`. Der zusätzliche Bytevergleich läuft auf sm_70
  vor dem bisherigen TC-Benchmark. Dessen Zeiten messen weiter den TC-Vergleich.
- Im freigegebenen Fenster zuerst Token- und Pair/Solo-Parität prüfen. Dann
  A/B/A/B im selben Prozess bei identischen Prompts, Seed, Temperatur 0 und
  konstantem Draft. Mit GPU-Trace aus PR #20 in jeder Phase denselben
  Abtastabstand verwenden. Nur warme 3+2-Replays, mindestens 20 je Phase und
  Kontext (20k und 45k). Beide Paare müssen je Kontext den Median der
  Attention im Sync um mindestens 0,25 ms verbessern, bei höchstens 1 %
  Verschlechterung von Sync und Decode-Zeit je Token. Abweichungen bei
  Ausgaben, fehlende Stichproben oder Fehler schließen eine Freigabe aus.

### CPU-Antwort im Split-Decode parallel addieren

`TLLX_LIVE_lane_combine_side=1` in der privaten `DS4_LIVE_TUNE`-Datei
schaltet den Versuch zwischen Anfragen ein, `=0` wieder aus. Ohne Eintrag
gilt der Startwert `MAYA_DS4_LANE_COMBINE_SIDE`, ersatzweise
`DS4_LANE_COMBINE_SIDE` (Standard aus). Nur für GGUF mit TP2 und aktivem
Split. Die Wahl der Zeilengrenze durch `DS4_LANE_BALANCE` bleibt unabhängig.

Rank 0 startet nach dem Post jeder Hälfte auf einem eigenen CUDA-Stream
den Wait auf die CPU-Antwort und den bisherigen Combine-Kernel. Parallel
kann der Hauptstream die andere Hälfte rechnen. Beide Hälften nutzen
getrennte Zeilen in `moe_out`, auch wenn eine Schicht ohne Mailbox im
Hauptstream bleibt. Vor dem MoE-All-Reduce wartet der Hauptstream auf das
Ende der Summe. Das gilt auch bei Capture und Replay der einzelnen Posts.
Mit `DS4_LANE_RESP_DMA=1` folgt die Summe auf demselben Stream direkt auf
die Kopie der Zeilen und Flags. Ohne DMA liest sie wie bisher Hostspeicher.

Bitgleichheit ist zu erwarten. Die FP32-Reihenfolge bleibt auf Rank 0
VRAM-Picks, CPU-Summe, Shared Expert, danach die TP-Summe. Die CPU-Summe
auf Rank 1 zu verschieben würde die Rundung ändern. Der CPU-Test
`ds4_lane_pipe` simuliert überlappende Ausgaben und die Zeitzuordnung.
CUDA-Parität und Gewinn sind offen.

1. Im isolierten Fenster die [GPU-Prüfung](#gpu-verification) mit Startwert
   0 und 1 bei fester Platzierung ausführen, zuerst ohne DMA. Für
   `--lane-pipe-check` Eager, Capture, Replay, erzwungenen Rückfall,
   Rollback, Logits und Folgetokens prüfen. Für `--parallel 2 --multi-check`
   die normalen Paar-Graphs eingeschaltet lassen. Zusätzlich die Paarläufe
   mit `TLLX_LIVE_multi_graphs=0` gegen dieselbe Referenz prüfen. Keine
   Abweichungen bei exakten Vergleichen zulassen. Mit DMA separat wiederholen.
2. Im selben warmen Prozess A/B/A/B mit Live-Werten 0/1/0/1,
   `TLLX_LIVE_gpu_trace=16` und festen Aufgaben, Kontexten und Seeds messen.
   Nach jedem Wechsel die Graphs aufwärmen. Solo und Paar (Paar eager)
   getrennt nach Zeilenzahl und Modus auswerten. Median der ms je Runde,
   volle Stream-Zeit beider Ranks, `tp` auf Rank 1 sowie `wait` und
   `combine` auf Rank 0 vergleichen. `tp` enthält beide Reduktionen samt
   Wartezeit. Bei früher Summe zeigen `wait` und `combine` nur die am
   Hauptstream verbleibende Zeit inklusive Join. Bereits überlappte Arbeit
   ist in den anderen Abschnitten enthalten. Auf verworfene Traces, Hänger,
   Tokenabweichungen und Verlagerung der Zeit in andere Abschnitte achten.

### Kleine IQ-Gruppen im Split-Decode auf sm_70

Im bestehenden `DS4_LIVE_TUNE`-File schaltet `TLLX_LIVE_moe_skinny=1` ab
Request-Beginn um. Standard aus. Bei erfolgreichem Neuladen deaktivieren
`0` oder Entfernen der Zeile den Pfad. Die Datei selbst muss lesbar bleiben.
Die Generation im Graph-Schlüssel ändert sich bei jedem Reload.

Nur Split-Hälften mit 2–4 Zeilen, D=5120, lokalem FFN 768 oder 1536,
sechs Picks, zwei Low-Bit-Rollen und Q8_K. Gate/Up und Down verwenden
die vorhandene NE=1-Schleife anstelle von NE=4. Doppelte Experten
durchlaufen mehrere Iterationen. Das spart Akkumulatoren bei einzelnen
Treffern, kostet bei Wiederholungen zusätzliche Gewichtslesevorgänge.
Die Zwischenquantisierung startet 6 statt 8 Blockzeilen pro Token und
behält den Achterstride. Die übrigen Grids und die Reihenfolge der
Summen je Pick bleiben erhalten. Die Idee aus [1CatRT #1754](https://github.com/1CatAI/1CatRT/pull/1754)
betrifft dort eine Schranke über alle Experten. Hier ist die Obergrenze
für die IQ-Gruppen bereits die Zahl der Picks. Herkunft siehe [NOTICE](../NOTICE).

Vor einer Übernahme den CPU-Adressentest aus CI sowie auf einer isolierten
V100 mit Tests im CUDA-Build `MAYA_IQ_DN_PAIR=1 MAYA_IQ_GU_PAIR_EX=1 DS4_IQ_Q8K=1 ds4_gguf_test --moe-skinny`
ausführen. Der CUDA-Test vergleicht Zwischenwerte, Picks und Ausgabe bitweise.
Der CPU-Test allein belegt keine CUDA-Parität.

Für ein freigegebenes Fenster mit [GPU-Trace #20](https://github.com/luis-7654/voltaseek/pull/20)
A/B/A/B im selben Prozess mit Trace-Intervall 8, identischen Aufgaben,
Seeds und Kontexten. Nach jedem Wechsel Warmlauf verwerfen. Pro Block
mindestens 20 Replays mit 3+2 Zeilen, je Abschnitt erste Spalte in ms.
In beiden Paaren mindestens 5 % weniger Median für `experts`, mindestens
1 % weniger Median für `sync_ms`, kein Rückgang der Decode-Tokens/s.
Bei fremder Last, fehlenden Replays, Fehlern oder abweichenden Tokens
verwerfen. Pair/Solo separat prüfen. Anschließend Ausgangsdatei wiederherstellen.
Kein gemessener Gewinn für diesen Schalter.

## Night8 auf sm_70 · noch ohne GPU-Messung

Die Versuche übernehmen Ideen aus dem eigenen Strata-Night8-Lauf für Qwen4-35B-A3B
vom 7./8. Dezember 2026. Dort nutzten `iq_kernels.cu` schmale Warps,
`q8_sm60.cuh::kernel_sm70_v4_2r` geteilte 16-Byte-Loads und `fused_gr.cu` fusionierte
Q8-DP4A-Operationen. Die Verbesserung des damaligen Verify-Fensters von 15,5 auf
12,1 ms umfasst mehrere Änderungen und ist keine DeepSeek-Prognose.

Jede Zeile in der von `DS4_LIVE_TUNE` bezeichneten Datei ist einzeln optional.
Nur der Wert 1 aktiviert den Versuch. Eine erfolgreiche Neuladung mit 0 oder ohne
die Zeile setzt ihn zurück. Die Datei selbst muss lesbar bleiben. Der Wechsel der
Graph-Generation erfolgt wie bei den übrigen Live-Schaltern.

| Zeile | Wirkung im Split-Decode mit 2 bis 8 Zeilen |
| --- | --- |
| `TLLX_LIVE_n8_pair=1` | IQ1_S bei D=5120 und FF=768/1536/2304. Gate/Up mit 16 Lanes, Down mit 8. Gerade und ungerade Durchläufe bilden getrennt die beiden alten Lane-Summen. Die erste XOR-Stufe wird zur lokalen Addition. |
| `TLLX_LIVE_n8_sign=1` | Gleiche Formen. IQ2_XXS und IQ2_XS berechnen die Parität einmal je Vorzeichenindex und Block. 128 Maskenpaare in 1 KiB Shared Memory, bei IQ2_S 256 Paare in 2 KiB. Der vorhandene Block-Sync genügt. Die IQ2-PAIR-Auswahl bleibt erhalten. |
| `TLLX_LIVE_n8_hc=1` | Vier HC-Ströme. Vorhandenes hc_mix_split auch auf dem Nebenstream, sofern HC_FUSE aus ist. Ist HC_MIX_SPLIT dort schon aktiv, entfällt der Vergleich. Der letzte Block berechnet Split einschließlich aller Sinkhorn-Schritte. |

Die Q8_K-Aktivierungen werden schon als zwei int4 geladen. Die GGUF-Blöcke
mit 50/66/74/82 Bytes erlauben keine durchgängig ausgerichteten int4-Gewichtsloads.
Die HC-Gewichte sind FP32. Eine Q8-Rundung würde den Vergleich verändern.
Pre-Norm verarbeitet das vorherige Pre parallel, Post braucht die TP-Summe.
Beide bleiben getrennt. Risiken sind zusätzlicher Registerbedarf, Konflikte
der Shared-Memory-Bänke und ein vollständig verdeckter HC-Start.

### Abnahme

1. Im Engine-Verzeichnis `g++ -std=c++17 -O2 tests/ds4_n8_cpu.cpp -o /tmp/n8-cpu && /tmp/n8-cpu`.
   Der Test prüft die Byte-Masken und simuliert die FP32-Reduktion.
2. Im freigegebenen GPU-Fenster `ds4_gguf_test --n8` mit der vorgesehenen
   PAIR-Konfiguration ausführen. Für vier Formate, drei FF-Breiten und T=2…8
   H, Down-Teilergebnisse und Ausgabe bitweise vergleichen. Der HC-Test nutzt
   D=5120 mit wiederverwendeten Zählern. Bei einer Abweichung abbrechen.
3. Je Schalter getrennt A/B/A/B mit derselben Binary, anderen Kandidaten aus,
   identischen festen Replays für Thinking und Other, gleicher Kontextlänge und
   gleichem Draft-Plan. Pro Arm zwei Aufwärmläufe nach Graphwechsel verwerfen,
   dann sechs warme Replays je Klasse mit `TLLX_LIVE_gpu_trace=64`. Pro Rang
   die synchronen Zeiten für experts bzw. attention und route sowie die gesamte
   Schrittzeit vergleichen. Den Durchsatz separat ohne Trace messen.
4. Vorabregel für eine Empfehlung. Greedy-Token und Needle-Antworten müssen
   identisch bleiben, auch im Paar-gegen-Solo-Test. Bei Differenzen mit festen
   Präfixen KL und erste abweichende Logits untersuchen, Kandidat bleibt aus.
   In beiden Paaren und Klassen muss die mediane Schrittzeit sinken und der
   Durchsatz steigen, im Mittel mindestens 2 % mehr Token/s. Bei mehr als 2 %
   A/A-Streuung wiederholen. Keine Übernahme allein aufgrund einer kürzeren
   Teilzeit. Am Ende Ausgangsdatei wiederherstellen und Graphen aufwärmen.

## Reusing solo split graphs when the cache is full

The opt-in `MAYA_DS4_SOLO_GRAPH_REUSE=1` (fallback `DS4_SOLO_GRAPH_REUSE`)
applies only to solo split windows with pipelined fill enabled. Use
`TLLX_LIVE_solo_graph_reuse=1` in the live-tune file for a window.
Zero turns it off. Removing the line restores the startup setting.

A miss first uses an empty bucket or reclaims an unpinned split graph from
an earlier live-tune generation. When neither exists and the cache cannot
grow, the split runs eagerly. The next miss of that
exact shape within 16 eligible misses can evict a graph and capture. The
history consumes both observations on admission. Hits still use pipelined
fill. Cold fills, multi windows, adaptive hot journals and session swaps
keep their existing paths. The 16 keys live on the host. GPU capacity
and the eight-bucket production limit stay unchanged.

Test with two fixed solo coding prompts, 512 or more generated tokens and
the same initial cache state. Alternate off/on/off/on, warm each arm, compare
greedy text and top-five log probabilities with FLy off, and record
`ds4: split` captures, hits, skips and evictions per 1,000 output tokens.
Use a separate host-timing run to measure capture overhead. A reduction in
captures can lose to more eager execution. Require shorter wall time and
comparable tokens per round on both prompts before enabling this in production.
The host test `ds4_lane_pipe` covers the policy. GPU performance is unmeasured.

### Live KV maps (optional, parallel serve on Linux)

Set `MAYA_DS4_FLOW_DIR` or `DS4_FLOW_DIR` to an absolute, dedicated, private
tmpfs directory. Default off. Mount only that directory read-only in the
observer. It contains one replace-only `flow.json` (0644) and a staging file.
Never point it at prompts, the slot cache or a directory with other writers.
Discard samples older than six seconds. The scheduler samples at turn and
prompt progress boundaries (250 ms throttle, immediate on prompt start and
idle, 1 s idle heartbeat). A blocked engine can leave a stale sample.

Version 1 has one `devices` entry per model rank. Each digit of `owners`
represents one physical page of `pageBytes` bytes in allocator order.
0 means free, 1–8 denote the sequence index plus one, 9 denotes sharing.
Count nonzero digits once per rank. Ranks carry complementary KV data, so
adding capacities does not give a single larger context. An idle sequence
can retain pages. Allocation may precede prefill progress.

`slots` follows sequence order. Phases 0–3 are idle, waiting to read,
reading and decoding. `done` includes the reused prefix and the engine's
PP progress (layer-major reports equivalent rows). `rateTenths` is ten
times new rows/s since prompt start or output tokens/s in the last
completed sampling window (at least 800 ms, initially zero). `cacheBytes`
counts disk-backed slot files in the in-memory index. Expert and draft
counts are engine counters, independent of billing.

For a matched A/B use the same parallel workload, residency, routing and
power settings with the directory unset/set. Compare token fingerprints,
TTFT and decode throughput. Check page conservation, cancellation, retained
pages and idle heartbeat. No speed or GPU parity result is claimed here.

## Wave 22 sparse attention and verification experiments

All experiments are off by default. For the two new process settings below,
`MAYA_DS4_*` takes precedence over `DS4_*`. Restart between process settings.
Keep routing, seeds, prompts and split count fixed in warm ABBA runs.

* With `DS4_SPARSE_V2_SPLITS=16`, compare `TLLX_LIVE_index_v2_pair=0/1`
  separately for `TLLX_LIVE_sparse_v2=4` and `5`. Paired CTAs assign each
  eight-lane store to four padded rows, preserving the original WMMA layout,
  split boundaries and combine order. Other split counts use the old path.
  Check ring and buffer outputs byte for byte with the KV CPU test
  (`check-v2-4`, `check-v2-5`) and the live admission test. Measure shared
  store bank conflicts, global load sectors and decode ms/round at 1–5 users.
  The partial buffer and its traffic are unchanged.
* `DS4_PREFILL_ONLINE=1` selects one KV traversal for generated V7 FP16
  prompt rows with `TLLX_LIVE_pp_sparse_fp16=1`. Existing WMMA selection
  takes precedence. The online kernel uses 43,008 dynamic and 1,280 static
  shared bytes per CTA. Its tiled softmax and FP16 weights change rounding.
  Run the KV CPU test's `v7` case (relative L2 below 1% on four fixtures),
  then compare logits, quality, KV reads and prompt tokens/s at 2K and 8K.
  Use zero for the original two-pass reduction.
* With QCAL and `TLLX_LIVE_verify_multi=1`, set `DS4_VERIFY_MULTI_QCAL=1`
  to batch full groups of 2–8 without bias. Other groups keep per-run
  sampling. Compare picks, calibration lists and acceptance with identical
  draft offsets and counters. Independently toggle `TLLX_LIVE_verify_head`
  on eligible TP2 runs without penalties, bias or logprobs and record
  `verify_head` bytes and `verify_multi` grids alongside sampling time.
  Build and run the model-free CUDA comparison from the repository root.

```sh
nvcc -std=c++20 -arch=sm_70 -Iengine/include -Iengine/src/ds4 \
  engine/tests/ds4_shortlist_test.cu engine/src/kernels/cuda/sampler.cu \
  -o /tmp/ds4_shortlist_test
/tmp/ds4_shortlist_test
```
