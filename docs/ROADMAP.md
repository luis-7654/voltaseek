# Roadmap

**Goal: push DeepSeek-V4.1-Flash to the limit of this box (2× V100, 2× Broadwell), measured on real production traffic:** coding agents with long contexts, frequent cache hits, two or more users at once. Quality stays lossless relative to the approved baseline (routing level L1). Anything lossy needs a measurement and an explicit decision. No new hardware for now.

Principle: **every idea gets implemented and measured, even if it promises 1–5 %.** Small wins add up. Decisions follow measurements, not estimates. Every change lands behind its own switch (default off), is A/B-measured on the real box, and is only enabled if it wins.

## Live KV telemetry (Jan 1, 2027)

[GPU smoke test](data/2027-01-01-live-kv/) on the five-slot release. Quantify observer overhead with matched routing and cache residency before attributing any throughput delta to sampling.

## Broadwell CPU lane (Jan 1, 2027)

The [38-worker CPU replay](data/2027-01-01-broadwell/dual/) cut time per
step by 19.2–21.8% at base settings. Repeat with longer warm-ups on an idle
test machine. Recalibrate the mixed cache for the full pool. The first [release check](data/2027-01-01-eight-slots/) measured solo and
eight-slot speed. Measure how long the GPU waits for CPU results and repeat
with longer prompts and reversed order.

## Targets

Production now runs **five 512K slots** at **250 W** per V100 with
`DS4_PAGED_KV_MB=1536` (~1.27M active KV tokens) and a **60 GiB NVMe prompt
cache** ([5×512K confirmation](data/2027-01-01-five-slots-512k/): **27.46 tok/s**
per user on 5-slot code, climbing to **28.69** in Group 2 as experts warmed;
**15.72 tok/s** on 5-slot reasoning, climbing to **16.71** in Group 2). The
preceding [eight-slot tuned deployment](data/2027-01-01-eight-slots-tuned/) at
150 W reached **20.25 tok/s** per user on code (21.07 across all four `q3xgpu`
runs) and **13.12 tok/s** on reasoning (13.21 across all four), with warm solo
code at **111.56 tok/s** and solo reasoning at **73.25 tok/s**. Next priorities:
reduce multi-second reasoning stream gaps (`5.77–6.09 s` at 5 slots), measure
sustained warmed 5-slot and long-context (256K–512K) KV behavior, and shrink
the ~88–90% unrecoded CPU expert tail in diverse multi-user batches. The older
targets below retain their original baselines.

| Metric | Dec 17 baseline | [Dec 26 snapshot](data/2026-12-26-production/) | Target | Measured with |
|---|---|---|---|---|
| Decode, one user | 42–45 tok/s | **69.4 thinking / 96.9 code** tok/s (edits 162.1 on Dec 25) | **75–90**, stretch 100 ([CEILING.md](CEILING.md)) | engine tok/s, per-step anatomy |
| Decode, two users | ~55 total (~27 each) | **46.0 each** | **≥ 45 each** | multi-agent load generator, 2 clients |
| Prefill, agent turn on cache hit (~2.6K new) | ~720 tok/s | not re-measured (Dec 19: ~860 tok/s) | **≥ 1,000 tok/s** lossless, stretch 1,200 | agent bench |
| TTFT, agent turn (warm) | 3.5 s median | not re-measured | **≤ 2.5 s**, stretch 2 s | agent bench |
| TTFT, short turn (≤ 200 new tokens) | 0.8–1.5 s | 1.28 s at 380–820 new tokens (Dec 19: read 0.33 / 0.63 / 0.96 s at ~15 / 50 / 110) | **< 0.5 s** | small-turn bench |
| Fixed overhead per turn (server + engine) | ~1.6 s | not re-measured | **< 0.4 s** | TTFT at zero new tokens |
| Long read (~180K) | ~1,000 tok/s | not re-measured | **≥ 1,500 tok/s** | engine read time |
| Cold read, 20K | ~690 tok/s | **2,004 tok/s** at 13.3K | **≥ 1,200 tok/s** | engine read time |
| Unexpected full re-reads | several per day | not re-measured | **0** | reuse-check event log |
| Pause of user B while user A's prompt is read | up to ~7 s | not re-measured | **≤ 2 s** | gaps between stream events |
| Three active slots | — | 36.6 tok/s each, pooled | **40–50 tok/s each** | slowest slot and simultaneous five-second windows |
| Context per slot | 262K, 2 slots | **3 slots × 262K** | **3 slots × 262K** | engine start |
| Server headroom while serving | ~4 GB available, IO pressure ~30 % (Dec 17) | ~5 GB available in the window | **≥ 8 GB available, IO pressure < 10 %** | `free`, `/proc/pressure/io` |
| Correctness | — | — | pair = solo bit-exact, needle test passes | pair check, `--opt15-check`, needle |

## Status (Dec 29, 2026)

[Window 138](data/2026-12-29-w138/) measured W14 at 107.0 tok/s for short code completions, 64.9 for reasoning,
44.3 per user with two active and 32.3 with three active. W14 remains live. The table above records the Dec 26 baseline.

1. Reproduce the two mismatches within the W16 three-user group. Record the initial expert placement and
   the order in which the requests enter the batch. Zero swaps alone did not establish equivalent execution.
2. Resolve the W14 vs. W16 FP32 differences before attributing speed to a particular switch.
3. Revisit duplex transfers for longer inputs and the Q6 plane cap for parallel decode only after parity holds.
   Include the cached-context regression when evaluating a wider indexer.

## Status (Dec 27, 2026)

Production runs `d64bc02`. [Current speed](data/2026-12-26-production/): solo code **96.9 tok/s**, solo reasoning **69.4**, two users
**46.0** each, three **36.6** each, cold 13.3K prefill **2,004 tok/s**. Solo and prefill gained since Wave 8, two and three
users did not. Next:

1. Measure Wave 15 on the V100s. Its switches are on [`w15/int`](https://github.com/luis-7654/voltaseek/tree/w15/int),
   off by default and green in CI. None has a GPU timing yet.
2. Move the Engram table to its own NVMe. One disk stall of 12 s took the average of three users from 36.6 to 33.6 tok/s.
3. Raise the reload limit at the start (B13 in [BUGS.md](BUGS.md)), so that a restart after many expert exchanges works.
4. Decide between speed and closeness to the model. `MAYA_DS4_RAM_SKIP_W=0.18` with `DS4_ROUTE_PRIOR=0.30` takes the KL from
   0.082 to 0.064 for about 8 % longer rounds.

## Status (Dec 22, 2026)

The [distance from exact routing](data/2026-12-22-routing-loss/) is measured.
Expert exchange took KL from 0.129 to 0.107. Three
switches, on since 05:05 UTC, take it from 0.111 to 0.092 for rounds that last
2 to 4 % longer. Slow
shared rounds [come from the disk](data/2026-12-22-engram-ssd/) of the Engram
table, which answers point 2 below.

1. More tokens per second for two and three users together. [Checking fewer
   uncertain proposals](data/2026-12-22-conf-verify/) brought 6.9 and 2.5 %.
   Next is the part of a round that does not depend on the rows, 41 to 52 ms:
   the draft, the Engram disk, and GPU work that few rows do not shorten.
2. Move the Engram table to a faster disk. Every round waits for it, not only
   the slow ones.
3. Measure FLy's guard (`MAYA_DS4_FLY_MIN_P`, now 0.02). A stricter one may
   keep most of the speed with fewer rejected tokens.

## Status (Dec 25, 2026)

Production runs [Wave 8](data/2026-12-25-wave8/) on `3a81da3` (`b170271` on `main`): solo code **92.3 tok/s** (`52.2 ms/R`), solo reasoning **61.8 tok/s** (`55.6 ms/R`), solo edits **162.1 tok/s**, two users **45.4 tok/s** each (`61.1 ms/R`), three users **37.2 tok/s** each (`79.0 ms/R` full steps), cold 13.3K prefill **1,724 tok/s** (99.3K beside 2 users **1,639 tok/s**). Next (Wave 9A, staged offline for the 04:00 night window):

1. Fix `DS4_DRAFT_VRAM=69,50,23` tmpfs handling for `l.mtp` draft layers (`+115` extra hot trunk experts per GPU).
2. Complete planar IQ repack (`kIQ2_SR`) for `L20–29` `down` + `kGuPass=2` SMEM table reuse, single-block SMEM `hc_msn=3`, 8-head packed `kv_rows`, `ar2_kernel` PCIe-x8 backoff, `iq_few` `sizeof(B) > 64` prefetch fix, and opt-in `DS4_LOOKUP_THINK=1`.
3. Move the Engram table from the shared SATA SSD to its own NVMe once installed.

## Status (Dec 23, 2026)

Production runs [Wave 4 and 5](data/2026-12-23-wave5/) on `a98164d`: solo code 83.5 tok/s, solo reasoning 57.0, two users
44.5 each, three 31.7 each. Next:

1. Move the Engram table from the shared SATA SSD to its own NVMe. In long conversations it costs mostly 4–9 ms a round.
2. Run `8eef597` on the V100s, with `MAYA_DS4_IQ_REPACK=0` and more free VRAM on GPU 0.
3. Turn `direct_ring` and `ar2_one` on for one and two users only.

Tried and not taken over, kept as tags:

| Tag | Idea | Result |
|---|---|---|
| `archive/pr-73-decode-flow` | the second V100 computes part of the CPU lane's experts | device test passed, 16 % slower solo |
| `archive/hw-wait` | GPU 0 waits for the CPU lane in hardware | not taken over |
| `archive/moe-defer` | light experts join a layer late | too far from the model's answers |
| `archive/layer-shares` | router prior and skip rule per layer | not taken over |

## Earlier status (Dec 21, 2026)

Production uses [configuration C](data/2026-12-21-verify-prefix/) on `a8b3e5f`
with three 262144-token slots and both [morning Q6_K_R overrides](data/2026-12-21-q6k-production/).
On short reasoning requests with two / three clients the shared round took
97.3 / 125.2 ms. During simultaneous decode each client received 24.54 /
17.69 tok/s. Solo Python averaged 51.97 tok/s on a different continuation
from the morning. The short trials leave the throughput targets open.

The [ten-switch screen](data/2026-12-21-triple-head/) left production
unchanged. The slowest of three active slots peaked at 16.52 tok/s with
NUMA HQ. The last control reached 16.39 tok/s. Retest NUMA with matched
cache state and check suffix copying on complete edits.

1. Recheck CPU expert completion and GPU 0 arrival at the all-reduce
   under sustained concurrency. The [short C profile](data/2026-12-21-profile-c/)
   shows visible waits on GPU 0 that the Dec 19 solo result cannot predict.
2. Measure late arrivals and existing streams together. Nine of 90 shared
   rounds took 47% of shared decode time during release. Correlate Engram
   waits with I/O latency (done, see Dec 22). Isolate decode priority before
   reconsidering it.
3. Use [20–30 paired prompts](WINDOW.md#paired-workloads-and-decode-rates)
   per setting, including solo reasoning, complete edits, and long agent
   turns with matched cache reuse. Check where the solo responses diverge.
4. Measure bridge preflight reuse separately on warm agent turns. The
   earlier cold reads alone do not measure the warm target.

## Status (Dec 19, 2026)

Production ran `pr14live-57e4305`: fixed placement, selective IQ2, IQ1x, XS2, pipeline, FLy 1, eight graph buckets,
persistent shared starts with learned reminders (PR #15) and `MAYA_DS4_IQ1_PF=1` (PR #16). The current numbers are in
the [production report](data/2026-12-21-q6k-production/).
The big steps below (leaner GPU path first, then the lane again, and better drafting) are still open.

**Where the time goes now (GPU step trace, Dec 19).** Of an 84 ms step the host waits 61 ms for the GPUs; of their
58 ms sync, attention takes 44 %, VRAM experts 21 %, routing/combine/TP 27 %, and waiting for the CPU lane only 3.6 %.
The pipeline (Phase 3) moved the bottleneck from the lane to the GPU side, so **Phase 4 comes first now**: port
[1CatRT](https://github.com/1CatAI/1CatRT)'s SM70 kernels for DeepSeek-V4.1 (attention, indexer, top-k, MoE decode,
fused all-reduce; Apache-2.0) behind live switches. Once the GPU side drops under ~40 ms the lane (36 ms a step) sets the
step again and Phase 2 matters again.

**How we measure (since Dec 19).** Every restart places the CPU lane's memory differently. The same build, warmed up,
moved round time by +13 % and lane time by +11 % between two restarts. Right after a restart the engine is cold (second
run +92 % prefill). Greedy runs with fixed seeds still differ in length, so tok/s gates fail even A against A. A
switch is therefore measured in one process, ABAB, on CPU-lane ms (±1.5 % A/A), with live switches
(`TLLX_LIVE_<kernel>` and the live-tune file). Restart-only settings need several restarts per arm.
[Details and data](BENCHMARKS.md#production-ab-on-the-broadwell-box-dec-19-2026).

## Open tasks

| Task | Starting point | Hardware |
|---|---|---|
| CPU replay, IQ1x, IQ2_S and NUMA-aware recoding (**parked**: lane off the critical path, see Phase 2) | [#13](https://github.com/luis-7654/voltaseek/issues/13) · [brief and acceptance](CPU-WORK.md) | CPU only, maintainer times on Broadwell |
| Split the first differing restore state from placement effects | [B8 and B9](BUGS.md#greedy-divergence) | GPU box |
| Repeat warm paired eager vs replay vs selective admission with identical cache hits | [Dec 18 CSVs](results/2026-12-18/README.md) | GPU box |
| Complete live tuning coverage and distinguish reload-only options | [#5](https://github.com/luis-7654/voltaseek/issues/5) | CPU tests and GPU validation |
| Port 1CatRT's SM70 attention / indexer / top-k kernels (attention is 44 % of a step) | Phase 4, in progress (Dec 19) | offline, then ABAB in one process |
| Port 1CatRT's SM70 MoE decode and fused all-reduce + residual + mHC (VRAM experts 21 %, routing/combine/TP 27 %) | Phase 4, in progress (Dec 19) | offline, then ABAB in one process |
| Decision: `DS4_PROMPT_ROUTE_PRIOR=0.5` for small prompt reads (lossy, +18 % prefill on Dec 17) | Phase 1, needs the owner | live tune, ABAB with quality check |

Start from main and follow [the contribution guide](../CONTRIBUTING.md).
The projections below retain the original Dec 17 baseline.

## Decode: where the speed has to come from

Updated Dec 19 from the GPU step trace. The Dec 17 plan put a shorter CPU lane first; the pipeline came first and
hid the lane, so the order changed.

| Stage | Step | Tokens a step | tok/s | Phase |
|---|---|---|---|---|
| Dec 19 production (pipeline live, lane hidden) | 84 ms | 3.77 | ~45 | measured |
| Faster GPU kernels: attention, VRAM experts, fused all-reduce, more of the step in graphs | ~45–60 ms | 3.77 | ~63–84 | 4 |
| Then the CPU lane sets the step again (~36 ms a step today) | ≥ ~40–45 ms | 3.77 | ~85–95 | 2 |
| Better drafting (+0.7 tokens a step) | same | ~4.5 | +~20 % | 4 |

Estimates, not measurements, except the first row. The Dec 17 derivation is in [CEILING.md](CEILING.md). Overlap *inside* a layer is not on this list: the engine already does it (the GPU computes its own experts' gate/up while the CPU lane runs and waits only before the expert sum), and it hides almost nothing because the GPU's own expert work per layer is far shorter than the lane.

## Phases

### Phase 0: bugs out
- [x] B1–B3 and B4 live since Dec 17, 19:13 UTC (image `opt14q`: #1743 indexer fix, TP prefill CPU mask, loop guard for DeepSeek content blocks; `MAYA_DS4_RESTORE_TAIL=16`, `MAYA_DS4_RESTORE_SHARED_ONLY=1`)
- [ ] Server-level determinism: identical requests can differ in production (seen Dec 17 on `opt14q`; on Dec 19 greedy runs with fixed seeds still differed in length), find the cause (DraftCost timing, concurrency); `pair_check.py` fixed for streaming and cache warm-up
- [ ] B7: stop client system-prompt churn, verify in the reuse log

### Phase 1: measure opt15 and live switches
Some knobs had an initial Dec 18 screen. Repeat the comparisons below with matched traces (guide: [`OPT15.md`](../OPT15.md), merged in #9). Overnight A/B with `ab.sh` (control, candidate twice, control):
- [ ] Repeat with matched traces after initial screening of Q4X. Include `DS4_POOL_FETCH` (#1), `DS4_IQ1_FAST` (#4), `DS4_Q4X_FAST` (#3). Dec 19: `MAYA_DS4_Q4X_MODE=iq1x` no clear effect, `DS4_IQ2_FAST` no effect in ABAB
- [ ] #1 YOCO mask (B5), #2 causal DraftCost (B6), #3 shared TP prefetch (recovers the overlap B2's fix cost)
- [ ] #4 indexer weights once per chunk, #5 IQ experts by group size, #6 attention FP16 once per layer, #9 top-k filter
- [ ] #7 heat only from cold prompts, #8 time-budgeted prompt pieces, #10 paired verification, #11 batch-invariance test
- [ ] Knobs: `DS4_FAT_ROWS`, `DS4_ATTN_SLAB_MB` / `DS4_W16_MB`, `DS4_SESSION_SWAP_PREFILL`, read piece/share, settle time
- [ ] TP 4:5 on layers 0–19, once every path is verified to support it
- [ ] Lossy, decision needed: `DS4_PROMPT_ROUTE_PRIOR=0.5` (+18 % prefill measured) with a needle test

### Phase 2: a shorter CPU lane (parked since Dec 19)
**Parked.** Since the pipeline (Phase 3, Dec 17) the lane runs hidden behind the GPU work: the GPUs wait for it only 2–4 ms a step (GPU step trace, Dec 19). Lane work only shortens the step again once the GPU side is under ~40 ms. The text below is the Dec 17 reasoning: In the Dec 17 baseline GPU0 waited ~27 of ~62 ms per step for the CPU lane. The lane is bound by unpacking 1–2-bit IQ weights, not by DDR4.
- [x] Per-format kernel timings on the real box (Dec 17): `iq1x` only 14–21 % faster than `iq1_s`; `q4x`/`q4x16` are not faster than IQ2 with the old kernels, 8–25 % faster with `DS4_Q4X_FAST`. Recode cache cut 7 → 2 GB (RAM pressure), live
- [x] Lane census (#6), Dec 19 on the production box with benchmark traffic: 113 expert calls a step, 1.18 tokens a call; bytes IQ2_XXS 40 %, IQ1_S 36 %, IQ2_XS 14 %, IQ2_S 8 %; the lane is compute-bound (~41 ms measured vs ~20 ms bandwidth model); the 2 GB recode cache saves ~0 ms a step (decision: turn it off and free the RAM?)
- [x] `iq1_pf` (#14) live since Dec 19 (−4.1 % lane, five ABAB pairs). Rejected on the box: IQ1_S rows + `IQ1_FAST` (+8.9 % lane), lane on physical cores only (+6.4 %), `iq2_fast2` (0 / +5.4 %)
- [x] Faster one-token rows for IQ2_XXS and IQ1_S (#19): bit-exact, offline −0.4 / ±0 / −0.3 %, off. The lane was not on the critical path
- [x] [IQ1 LUT and selective IQ2](CPU-WORK.md) implemented and tested (#10 and #11). Keep iq1x, enable IQ2 only for measured wins.
- [ ] NUMA-local workers, each socket reads only its own row half; each socket feeds "its" GPU (socket 0 → GPU0 over x8, socket 1 → GPU1 over x16), matching the TP split (#7, draft)
- [ ] Fewer CPU experts for the same VRAM: placement by real load, recode/LUT by time saved per byte

### Phase 3: pipelining (~53 → ~69 tok/s; implemented, solo gain still small)
The one remaining way to hide the lane. Split each decode step into two halves (the draft window's tokens, or two conversations): while the CPU computes half A's experts in layer *l*, the GPU runs half B's attention and routing in the same layer, then they swap. Causality allows it: B needs only A's K/V of layer *l*, not A's MoE result. The step then approaches max(GPU, CPU) instead of their sum. The same mechanism serves two users directly.
- [x] Opt-in TP2 pipeline with one mailbox per half and a cross-half sharing counter (#8, `DS4_LANE_PIPE=1|stats`)
- [x] Same-state logit and rollback check on the box: 57 cases / 590 logit rows bit-identical; pair check 94 rows identical; 58/58 resident runs token-identical
- [x] Warm interleaved measurement with the resident bench (`--lane-bench`): two conversations +27 % total; one user +5 % / ±0 / +17 % by prompt; `min_rows` 2–5 similar
- [x] In production since Dec 17, 21:26 UTC (`DS4_LANE_PIPE=1`)
- [x] Verify and time [opt-in split CUDA graphs](BENCHMARKS.md#split-cuda-graphs-on-two-v100s) on both V100s ([#12](https://github.com/luis-7654/voltaseek/issues/12))
- [ ] Measure with the production setting `MAYA_DS4_FLY_WINDOW=1` (the Dec 17 runs used 0) and the real cross-half sharing (`DS4_LANE_PIPE=stats`)

### Phase 4: GPU side and drafting (current priority since Dec 19)
- [x] Decode round anatomy and GPU step trace (#20, Dec 19): attention 44 %, VRAM experts 21 %, routing/combine/TP 27 %, lane wait 3.6 %
- [x] Fixed draft cut 0.35 vs. cost plan (Dec 19, in one process): cost plan wins; `DS4_DRAFT_PRUNE` no clear gain
- [ ] GPU work per step ~28 → ~20 ms: fewer syncs, fusions (all-reduce + residual + RMSNorm + Q8), CUDA graphs over more of the step
- [ ] Balance TP in decode as well (GPU1 waits at the all-reduce today)
- [ ] More tokens per step: 2-branch tree verify, stronger drafter, cost pruning. Every +0.3 tokens per step ≈ +10 %

### Phase 5: prefill and TTFT
- [ ] Fixed per-turn overhead ~1.6 s → < 0.4 s: rendering, tokenising, restore, piece start. Dec 19: a small read's time is mostly the RAM read of every CPU expert its tokens pick (~110 new tokens touch ~194 of a layer's RAM experts, ~72 GB at ~75–100 GB/s, the box's stream limit); the truly fixed part is ~44 ms. Huge pages do not change the bandwidth. Left: fewer bytes (lossy routing prior / top-k)
- [ ] Per-GPU, per-layer prefill profile with real DMA byte counts (#7 adds a byte trace), then targeted kernel and balance work
- [ ] Resume point on cancel: keep what was already read when a request is cancelled mid-prompt (#7, draft)
- [x] Shared prefixes across sessions (same agent system prompt computed once), warm harness prefix across restarts: persistent shared starts with learned reminders, live since Dec 18 (#15)
- [ ] Adaptive CPU/GPU split in prefill (`k_eff`, cost-based cut)

### Phase 6: more users, more context
- [ ] Sustain 40–50 tok/s on each of the three active slots at the current context limit.
- [ ] Scheduling: time-budgeted reads, never pause the other answer longer than 2 s
- [ ] Cheaper shared steps: paired verification, shared expert groups across conversations, pipelining (Phase 3) across the two conversations

### Phase 7: engineering
- [x] CI: `maya-ds4` build (CUDA 12.9, sm_70) and CPU kernel tests on every push; lane bench binaries as an artifact for timing on the real box
- [ ] Server headroom: conversation folder from the HDD pool to SSD
- [ ] Trim `engine/` to what `maya-ds4` needs, own CMake project
- [ ] Per-turn metrics (prefill, TTFT, decode, cache hits, lane time) exported continuously
- [ ] Automatic pair-vs-solo and needle test before every rollout
