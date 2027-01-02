# History

## 2027

**Jan 2, 12:26 UTC · Voltaseek Final live (`final-0415ae99ba67`).** Rolled out
[PR #100](https://github.com/luis-7654/voltaseek/pull/100) (Broadwell AVX2 CPU
lane + 74-B `BlockIq1x`) and [PR #101](https://github.com/luis-7654/voltaseek/pull/101)
(`cff3d68`, clean Wave 22 rescue + dynamic CUDA VMM KV↔expert lending pool
`TLLX_LIVE_vram_vmm_lend=1`) on `5 slots × 524,288`, `2× V100 @ 250 W`,
`UD-IQ1_M-abliterated`, `MAYA_DS4_Q4X_GB=11`, `1,770/1,773` fixed + `279`
dynamic VMM VRAM experts, and 100% lossless winners only. In the drained
[final benchmark window](data/2027-01-02-voltaseek-final/) vs. warm previous
production (`A0`, `flow-2766eba3c8e9`): solo code **`77.0 → 102.7 tok/s`**
(+33.4%, `64.3 → 47.5 ms/R`), solo reasoning **`59.9 → 67.8 tok/s`** (+13.2%;
causal `vmm_lend=0` drift check reverted to `56.5 ms/R`), two users
**`43.5 → 49.9 tok/s`** each (+14.7%), three **`31.1 → 39.0`** (+25.4%, ~117
total), four **`28.0 → 31.2`** (+11.4%), five **`23.2 → 26.9`** (+15.9%, ~135
total), 105K code **`85.2 → 98.1`**, 105K reasoning **`47.5 → 60.6`** (+27.6%,
0 OOM on live VMM reclaim), 13.3K cold prefill **`2,035 tok/s`**, 105K cold
prefill **`2,211 tok/s`**, quality **`8/8`** (`A0` was `7/8`). Measured and left
off: `MAYA_DS4_Q4X_INPLACE` (disk-backed prefill drop), `MAYA_DS4_DECODE_FIRST`
(+49% active server time), `lane_l3_pf`, `index_tp2`, and `vram_room=2`.

**Jan 2, 02:12 UTC · [PR #100](https://github.com/luis-7654/voltaseek/pull/100) merged (`b6569fb`).**
Bit-exact Broadwell AVX2 CPU-lane optimizations (`iq_few.cpp`, `ds4_iq_cpu.cpp`,
`ds4_pool.hpp`, `ds4_q8k_avx2.hpp`, `ds4_model.cu`): 74-B `BlockIq1x` (−7.5%
memory / +8.1% recode capacity), `q3x` `lut1` for `NT=1..8`, 2-row fused
`gate+up`/`down`, pure-FP broadcasts for `NT<=2`, 1-`vpshufb` prologues,
bit-exact AVX2 SwiGLU (0 deviations across 203M floats), zero-repack epoch
cache, and lock-free `Pool`. 153/153 Broadwell and 31/31 portable tests passed;
offline Broadwell replay cut step time by −6.1% raw and −6.5% gain-recoded.

**Jan 1, 16:36 UTC · 21-audit SM70, CUBIN & concurrency forensics (`docs/OFFENE-FUNDE.md`).**
Full `nvdisasm 12.9` inventory of all 2,658 SM70 DS4 CUBINs plus concurrency and
real-world wall-clock audits (`F01–F76`). Identified P0 long-uptime fixes
(`F44/F74`, `F60`, `F68–F73`) and SM70 bottlenecks (`F06`, `F07`, `F10`, `F34`,
`F48`, `F53`, `F64`) subsequently resolved in Wave 22 / PR #101.

**Jan 1, 14:50–15:24 UTC · `UD-IQ1_M-abliterated` weights & pack prepared.**
Applied the 42-tensor abliteration patch (layers 8–28) offline to Unsloth
`UD-IQ1_M` and built the validated `maya-ds4` pack (48,795 tensors + separate
Engram `Q6_K`, `dspark-xs2`, and vision encoder).

**Jan 1, 13:03 UTC · [PR #99](https://github.com/luis-7654/voltaseek/pull/99) live (`2766eba`, `flow-2766eba3c8e9`).**
Added opt-in physical KV page map and anonymous per-sequence progress reporting
on tmpfs (`DS4_FLOW_DIR`) on `5 × 512K` at 250 W. [Acceptance counters](data/2027-01-01-live-kv/).

**Jan 1, 11:56 UTC · Five slots × 512K + 60 GiB NVMe prompt cache live (`0d3bf14`).**
Switched production from `8 × 262K` (`DS4_PAGED_KV_MB=1024`, 16 GiB HDD cache)
to **`5 × 512K`** (`524,288` tokens/slot, `DS4_PAGED_KV_MB=1536`, ~1.27M active
KV tokens, `1,644` trunk VRAM experts) and migrated all 575 cached sessions
(`18.16 GB`) losslessly to a dedicated 60 GiB NVMe slot cache. Cold-to-warm
confirmation (`live5`): 5-user code `26.22 → 28.69 tok/s` each (mean `27.46`,
`131 → 143.5` aggregate), 5-user reasoning `14.73 → 16.71 tok/s`, quality `8/8`.
[Report and counters](data/2027-01-01-five-slots-512k/).

**Jan 1, 11:14 UTC · Both V100s restored to 250 W.**
Under real 6-agent production traffic, 150 W pinned both cards at
`sw_power_cap=Active` (`1327–1365 MHz`); restoring 250 W held `1380 MHz`
without throttling.

**Jan 1, 10:56 UTC.** Tuned Wave 21 eight-slot configuration went live on the
same `0d3bf14` binary (`DS4_PAGED_KV_MB=1024` reclaiming +157 VRAM experts,
`DS4_ENGRAM_CACHE_MB=1024`, `q3x_iq1x` + `PLAN=gain` + Broadwell gain table,
plus seven bit-exact `q3xgpu` live switches). [Confirmation](data/2027-01-01-eight-slots-tuned/)
lifted eight-user code from 16.75 to **20.25 tok/s** per user (21.07 across all
four `q3xgpu` groups, 285.5 → 231.6 ms/R), eight-user reasoning from 12.21 to
**13.12 tok/s** (13.21 across all four), solo code to **111.56 tok/s**, and solo
reasoning to **73.25 tok/s**. Fixed-routing parity matched 8/8 FP32 log-prob
fingerprints and 8/8 checkable tasks passed.

**Jan 1, 10:07 UTC.** Wave 21 went live on eight slots with the previous
serving settings. [Final check](data/2027-01-01-eight-slots/confirmation.csv)
at full occupancy averaged 17.92 tok/s per user for code and 11.92 for reasoning.

**Jan 1, 03:04–09:57 UTC, separate windows.** Freezing placement left
timing-dependent routing active. Both versions repeated five of eight solo
outputs. Fixing routing as well produced an exact solo control. A periodic
CPU policy update interrupted a separate start, triggering rollback.
The retry verified the effective CPU mask and reused the saved reference.

**Jan 1, 02:46–03:02 UTC.** [Release 95](https://github.com/luis-7654/voltaseek/pull/95)
integrated Waves 15–21 and the December reports into main. In the first
[eight-slot check](data/2027-01-01-eight-slots/), Wave 21 solved eight of
eight tasks and Wave 20 solved seven. The greedy fingerprints differed on
all eight inputs. The rollback restored Wave 20 and reopened admission.

**Jan 1, 2027.** [The 38-worker CPU replay](data/2027-01-01-broadwell/dual/)
on both Xeon sockets used 19.2–21.8% less time per synthetic step than the
Wave 20 kernels at base settings. All 48 timed segments matched by input.
The serving process and its CPU reservation stayed in place.

**Jan 1, 2027.** [Sharing activation packing between gate and up](data/2027-01-01-broadwell/limits/)
and prefetching two rows ahead cut a further 10.0–10.9% from the previous
Q3x base path on four Broadwell workers. With the same benchmark and base
settings, CPU time fell by 28.4–29.8% against Wave 20 across three synthetic
eight-slot sequences. Production stayed on Wave 20.

**Jan 1, 2027.** The [Broadwell CPU replay](data/2027-01-01-broadwell/)
led to a [second build](data/2027-01-01-broadwell/followup/) with a new
in-memory Q3x sign layout. With four workers on a synthetic eight-slot
profile, it cut CPU step time by 20.2% at the base settings and 27.3% with
matching mixed-cache settings. The deployed service stayed on Wave 20.

## 2026

Times in UTC.

**Dec 31, 22:41 UTC.** Wave 20 (`cfaf707`) went live with eight slots across
the engine, bridge, readiness check, backend and console. Each card has
1,536 MiB of paged KV. GPU1 draft seeding and the Engram cache stayed off.

**Dec 31, 21:14 UTC.** [W145](data/2026-12-31-w145/) tested cfaf707 with GPU1 seeding off. Eight clients completed synthetic tests through the isolated bridge. The production backend rejected the eight-slot identity.

**Dec 31, 20:24–20:48 UTC.** [W143](data/2026-12-31-w143-w144/) measured the Engram cache and live switch groups. The Wave 20 projection check stopped startup. W144 started with GPU1 seeding disabled and stopped during the first concurrent warm-up at 20:56 UTC. Wave 19.1 was serving again at 21:01 UTC.

**Dec 30.** [Power limit test](data/2026-12-30-power150/) on the running Wave 19.1 engine.
We alternated 250 W and 150 W per V100 during synthetic single-client requests.
Both cards returned to 250 W after each capped request. Admission stayed open throughout.

**Dec 29, 02:04–03:33 UTC.** [Window 138](data/2026-12-29-w138/) measured production on `d64bc02` and tested
`4c82de4` on both V100s. The W14 diagnostic reference repeated all eight responses exactly. W16 repeated six.
Neither W16 pass matched a complete W14 log-probability fingerprint. The window restored W14 and reopened
all three slots. No switch or startup experiment remained active.

**Dec 26, 23:43 to Dec 27, 00:14 UTC.** Closed to measure the [KL against exact routing](data/2026-12-26-production/#quality),
**0.082**. The first restart failed. After 1,006 expert exchanges the engine had to reload 8.5 GB, above the limit of
8,192 MB, and [refused to start](BUGS.md) (B13). It came back with an expert profile that puts the missing experts on the GPUs.

**Dec 26, 22:44–23:24 UTC.** [Measured production](data/2026-12-26-production/) while screening eight live switches: solo code
**96.9 tok/s**, solo reasoning **69.4**, two users **46.0** each, three **36.6** each (33.6 with one 12 s disk stall), cold
13.3K prefill **2,004 tok/s**, 24 of 24 tasks right. None of the switches won.

**Dec 26, 15:03 UTC.** `d64bc02` went live. Tools that a client loads through its tool search reach the model as native
definitions, which ends a loop of repeated searches. FLy no longer accepts substitutes for control and tool-call tokens
(B12). The start checks compare the sparse attention and the indexer with independent references. `79cd294` had brought
the first version of the tool search at 13:37.

**Dec 26, 12:15 UTC.** `TLLX_LIVE_index_v7` went from 3 back to 2. Mode 3 decoded nearly all FP4 code words wrong (B11).

**Dec 26, 09:49 UTC.** `3b07e04` repaired the FP16 sparse attention (B10), wrong since Wave 8. Long conversations had started to
loop in their reasoning. With the fix 24 of 24 tasks were right. FP16 combine and lookup in reasoning were
switched off as a precaution. **The speeds of Wave 8 to 14 below were measured with the faulty attention.**

**Dec 26, 05:41 UTC.** Waves 10 to 14 went live on `8e896d3` after six night windows (`w128`–`w133`): CPU lane sums in AVX2,
Engram reads ahead per draft stage, fewer kernel launches a round, and prompt compression on all 80 SMs. In `w133`: solo 80.9 tok/s on code and reasoning together, solo edits 176.7, two users 47.3 each, three 37.6 each,
cold 13.3K prefill 1,952 tok/s.

**Dec 25, 22:36 UTC.** Wave 9 went live on `cce7fa3`. Parts of the drafter moved to RAM and the Engram projection is split across
both cards, which leaves room for 3,497 experts in VRAM, 192 more than before. In `w125`: two users about 46 tok/s each, three
35–37 each, 24 of 24 tasks right.

**Dec 25, 15:59 UTC.** [Wave 8](data/2026-12-25-wave8/) went live on `3a81da3` (`b170271` on `main`, `w123`/`w124c`): solo code **92.3 tok/s** (`52.2 ms/R`, peak 103.8), solo reasoning **61.8 tok/s** (`55.6 ms/R`, peak 73.1), solo edits **162.1 tok/s**, two users **45.4 tok/s** each (`61.1 ms/R`, −20.1% vs Wave 7), three users **37.2 tok/s** each (`79.0 ms/R` full steps, `80.6 ms/R` acceptance, CPU lane `91 → 59 ms/R`), cold 13.3K prefill **1,724 tok/s** (99.3K beside 2 users **1,639 tok/s**). Brings BF16 router + FP16 mHC (`+69` experts/GPU), cost-weighted knapsack, 7 GiB flat Engram cache (`Q4X` off, 15.2 GiB free RAM), `DS4_RESPS_NUMA=1`, `MAYA_DS4_POOL_FETCH=1`, `DS4_W4_LANE_MEMBER=1`, 0 B SM70 cubin spills, and 12 bit-verified live switches (`moe_skinny=3`, `ar2_one=1`, `q6r_v5=2`, `q8r_rows=1`, `iq2_one=1`, `iq1_one=1`, `iq1_fast8=1`, `iq_act_copy=1`, `n8_pair/sign=1`, `EG_JOINT=1`, `eg_early=2`, `pp_router_blas=2`). 23/24 quality tasks right (84.4 tok/s), 0 errors.

**Dec 25, 04:06 UTC.** Wave 6 + Wave 7 went live on `a96c15d` (`w121`/`w122`): solo code 88.6 tok/s, solo reasoning 57.6, solo edits 153.5, two users 44.8 each, three 31.5 each, cold 13.3K prefill 1,679–1,880 tok/s. Added Volta FP16-WMMA sparse attention v2 (`sparse_v2=4`), DP4A indexer (`index_v7=2`), `Q8_0_R` + `Q6_K_R` wide staged GEMVs, `IQ2_XS_R` planes with 96 KiB MaxShared carveout, `fly_gpu=1`, `launch_free=1`, `ahead_off=1`, `direct_ring=1`, `DS4_PP_AR2=2`, `pp_sparse_fp16=1`, and `MAYA_DS4_NUMA_HQ=1`.

**Dec 23, 19:15 UTC.** [Wave 4 and 5](data/2026-12-23-wave5/) went live on `a98164d`: solo code 83.5 tok/s, solo reasoning
57.0, two users 44.5 each, three 31.7 each. It fixes an all-reduce that could sum rows not written yet after minutes of
decoding. Of the new switches only `smt_sched` won, the new expert layout brought nothing.

**Dec 23, 12:06 UTC.** The CPU rows of [#84](data/2026-12-23-cpu-rows/) and the decode switches of
[#85](data/2026-12-23-v100-decode-prefill/) went live on `7a99e61`, all of them bit for bit. First pass after the
restart: 73.9 tok/s solo code, 50.3 solo reasoning, 85.5 for two users together and 93.0 for three.
`DS4_PP_AR2=2` stayed off.

**Dec 23, 11:46 UTC.** [Measured V100 TP2 decode & prefill switches (`w112`–`w115`)](data/2026-12-23-v100-decode-prefill/) on `dl380` (all new switches off by default, production restored to `main-93773d24f85d`). Same-window paired `w115` 100% lossless decode (`best` vs `vram`): 1-user thinking `68.0 → 60.9 ms/R` (`47.3 → 52.6 tok/s`, +13.9% vs `w113 alt`), 1-user code `66.4 → 57.1 ms/R` (`73.0 → 79.8 tok/s`), 2-user sum `74.4 → 86.5 tok/s` (+16.3%, `75.8 → 68.3 ms/R` norm.), 3-user round `101.9 → 94.5 ms/R` (−7.3%, lane −16.2%). On 13.3K prefill (`DS4_PP_PROF=1`), bit-exact `DS4_PP_AR_POST=1` saved ~100–120 ms; FP16-wire `DS4_PP_AR2=2` (same wire precision as production decode `DS4_AR2_DECODE=2`, off by default) cut ~1,135 ms deterministically (`1,551 → 1,762 tok/s`, peak `1,774 tok/s`), matching the 24-task quality test (`23/24` correct, 0 truncated in both arms; 80.5 → 86.0 tok/s overall). Rejected and removed: `combine_peer`, `hc_msn=2` (`share_fn`), `iq1_ldg`, `iq1_rp4`, `DS4_W4_LANE_MEMBER=1`.

**Dec 22, 07:47–08:19 UTC.** [V100 decode measurements](data/2026-12-22-v100-decode/).
With local GPU command buffers and one stream per card on `d08d5e0`,
two users reached 74.3 tok/s together and three reached 82.2. On `93773d2`
the prompt buffers began holding extra experts between prompts at 08:08.
Direct solo launches went live at 08:19 after four pairs gained 14.2%
overall and the short rollout check passed.

**Dec 22, 05:49 UTC.** [Verify as far as the drafter is sure](data/2026-12-22-conf-verify/)
went live on `9083518`. Two users together went from 65.5 to 70.0 tok/s,
three from 72.5 to 74.3. The gain with three users is within the noise.

**Dec 22, 05:05 UTC.** The owner switched on `TLLX_LIVE_skip_auto=60`,
`TLLX_LIVE_skip_join=1` and `TLLX_LIVE_skip_size=1`. KL against exact routing
falls from 0.111 to 0.092, rounds take 2 to 4 % longer.
[Measurements](data/2026-12-22-routing-loss/).

**Dec 22, 04:38 UTC.** [Win back light experts](https://github.com/luis-7654/voltaseek/pull/75)
went live on `5a34eb0` with its switches off. The night before measured
[how far the fast settings are from the model](data/2026-12-22-routing-loss/).
KL against exact routing is 0.111 today and 0.092 with the three new switches,
whose rounds take 2 to 4 % longer.
FLy adds about 15 % solo speed and puts out about 4 % of tokens the model had
rejected. Slow shared rounds turned out to be
[waits for the disk of the Engram table](data/2026-12-22-engram-ssd/).

**Dec 21, 23:16 UTC.** [Expert exchange and copying in solo edits](data/2026-12-21-expert-exchange/)
went live on `0aaf168`. On the same prompts two reasoning users went from
27.9 to 30.9 tok/s each, three from 21.9 to 23.3 and complete solo edits from
92.9 to 142.1. Earlier that evening the engine got CPU priority over the other
containers, and its least used experts moved to the slow part of the memory.

**Dec 21, 19:05 UTC.** [Screened ten switches](data/2026-12-21-triple-head/)
on both V100s. No five-second interval reached 40 tok/s on all three
slots. Copying accepted 92 of 92 tokens on one partial edit. The service
reopened on configuration C after 11 min 31 s with all trials off.

**Dec 21, 17:45 UTC.** [Profiled configuration C](data/2026-12-21-profile-c/)
with separate host and GPU passes. The six short traces captured 210
steps at the requested concurrency. CPU waits were visible on GPU 0,
especially with three active clients. Both instruments are off again.

**Dec 21, 17:27 UTC.** [Adaptive DSpark verification](data/2026-12-21-verify-prefix/)
went live on `a8b3e5f` with seven other switches. Compared with those seven
alone, request decode rates rose 15.3% per user on the two- and three-client
reasoning fixtures. The rollout matched the previous greedy responses and
top-five log probabilities with one to three clients. A late arrival saw its
first token in 3.37 s. Existing streams still paused for up to 6.00 s.

**Dec 21, 07:05 UTC.** [V100 projection and unpacking tests](data/2026-12-21-q6k-paths/)
covered one through sixteen columns. The bit-exact Q6_K_R candidates saved
8.81% / 27.95% / 20.72% of isolated projection time for the solo / pair /
balanced triple splits and 53.58% of sampled prompt unpacking time. Both
were off until the full-engine comparison later that morning.

## Dec 15: getting it running

| | |
|---|---|
| morning | DeepSeek-V4.1-Flash-1214 prepared on Project Maya, `UD-IQ1_M` download, Engram tables on SSD |
| opt1–opt3 | Broadwell AVX2 IQ kernels (`IQ2_XS` 3.2× vs ggml), NUMA `q4x` cache, 2-bit `iq1x` kernel, Maya v1.2.17 |
| first window | Maya 1.2.17 `opt3` with a serial layer split and BF16 DSpark. Single-user decode **20.4–22.7 tok/s**, 3.7K cold prefill **171 tok/s** |
| opt4/opt5 | TP2 instead of a serial layer split, `dspark-xs2` drafter, YOCO across TP, `performance` governor, live tuning → **32.3 tok/s** |
| evening | public behind the API gateway |

The [original README](https://github.com/luis-7654/voltaseek/blob/bc9c5dc5d901a6b0a82393fb3fd37be98bd64aaf/README.md)
rounded this first window to 20–23 tok/s and called it “stock”. The local
`opt3` build already contained Broadwell CPU changes. The [Dec 21 comparison](data/2026-12-21-q6k-production/)
used the same server and model, with TP2, the XS2 drafter and different
routing and prompt lengths. The historical rates reflect all of these differences.
Only the same-process A/B isolates the two new switches.

## Dec 16: throughput

| | |
|---|---|
| opt6–opt8 (night) | CPU lane for small prefill slices, column-wise down copies (−40 % PCIe traffic on the x8 GPU) |
| opt9 | `q4x16`, hybrid CPU+PCIe experts, prefill top-k 4 on layers 2–19 (lossy), Markov drafter in Q8 → 24K cold prefill **1,247 tok/s** (2.9× opt5) |
| opt10 | session VRAM swapping, per-slot prompt lookup, AVX2 `NT=7/8` kernels, Engram prefetch → code edit 48 → **61 tok/s** |
| opt11b | server fault recovery, slot count from env |
| opt12–opt14 | CPU kernels (IQ1x at 6 threads +37–42 %), AVX2 quantisation, more accepted drafts; per-request "anatomy" line shows the CPU lane is the main block |
| opt14h | experts in a tmpfs volume that survives restarts, throttled boot → thinking-heavy decode 39 → **47 tok/s** |
| opt14j + L1 | new AVX2 kernels, lossy routing level L1 → thinking 46.3, code 56.3, edit 77.4 tok/s |

## Dec 17: prefill, two users, correctness

| | |
|---|---|
| profile | GPU0 waits ~27 ms per step for the CPU lane; lane on physical cores only: −10 %, rejected |
| night shift | drafter chain/confidence, recode v2, 46 threads, adaptive recode cache: all rejected after A/B |
| opt14n | prompt memo (tokenise 164 → 11 ms), linear rendering, loop guard keeps history, event log → short turns TTFT 1.01 → 0.79 s, agent prefill ~720 tok/s. **In production.** |
| two users | ~55 tok/s total in paired steps |
| afternoon | bugs B1–B3, B5, B6 found ([BUGS.md](BUGS.md)); tqLLM, buun-llama, DeepInfer and expert parallelism reviewed (EP rejected: −6 to +8 % estimated) |
| evening | opt15: 11 optimisations behind `DS4_OPT15_*` switches; this repo |

## Rejected after measurement

| Idea | Result |
|---|---|
| Drafter chaining (`DS4_DSPARK_CHAIN`) | acceptance 76 → 54 %, decode 56.7 → 52.9 tok/s |
| Drafter confidence 0.20 / 0.45 | worse than 0.30 |
| CPU lane on physical cores only | lane +10 % slower |
| 46 instead of 38 lane threads | no gain |
| Adaptive recode cache | lane slower (37.4 → 40.7 ms) |
| More CPU rows in prefill (`FLOW_CPU_MAX_TOKS` 20/40/64) | 658 / 550 / 472 vs ~720 tok/s |
| Pinned RAM copies | +3 %, not worth the boot cost |
| Prefill route prior 0.5 (lossy) | **+18 %**, pending a quality decision |
| IQ1_S rows + IQ1_FAST on the production box (Dec 19) | lane +8.9 %, round +7.3 % |
| `MAYA_DS4_Q4X_MODE=iq1x` (Dec 19) | no clear effect |
| PR #14 `iq2_fast2` (Dec 19) | 0 % / +5.4 % lane |

## Dec 18

* Overnight screening favored the pipeline for paired traffic. Morning
  [Broadwell replay](CPU-WORK.md) favored iq1x and selective IQ2.
* At 11:37 fixed placement with selective IQ2 and eight split graph
  buckets went live. XS2 stayed in use.
* 12:41–14:03. Tested adaptive cuts, graph admission, session migration,
  draft feedback and two MXFP4 layouts. Restored the same deployment.
  [Results and machine-readable counters](results/2026-12-18/README.md).

## Dec 19

* Overnight on the production box: restart A/B proved too noisy (cold start, expert placement ±10 %). Switched to
  ABAB in one process on CPU-lane ms. [Results](BENCHMARKS.md#production-ab-on-the-broadwell-box-dec-19-2026).
* 08:16 UTC: `iq1_pf` from PR #14 went live (`MAYA_DS4_IQ1_PF=1`, mean −4.1 % lane over five pairs). GPU code
  unchanged.
* 08:28–08:34 UTC warm production run with `iq1_pf`: inside the spread of the previous build's warm runs across restarts
  (thinking 43.5 tok/s, lane 40 ms). README table updated.
* 10:20 UTC: production on `trace-draft-1a964c7adc7b` (GPU step trace #20 and `DS4_DSPARK_CUM_LIVE`, both off). The trace
  shows attention at 44 % of a step and the CPU lane at 3.6 % wait: the lane is off the critical path since the
  pipeline. A fixed draft cut of 0.35 lost to the cost plan.
* Docs corrected: the CPU lane is no longer described as the bottleneck. It has been hidden by the pipeline since Dec 17;
  the CPU-lane project (#13) is parked and Phase 4 (GPU side) comes first.
* [Offline-Replay mit einem Token](BENCHMARKS.md#ein-token-auf-broadwell-19122026). IQ1_ONE und IQ2_ONE zusammen ergaben −0,25 % im Median der Paare. Beide bleiben aus. Keine Änderung der Produktionswerte.
* Evening: the open experiment branches were merged into `main` in one pass (PRs #19, #21, #22, #24, #26, #27, #28,
  #30), so `main` holds every result and switch from Dec 19. Every switch is off by default; production is unchanged.

  | PR | What | Switch (off by default) | Status |
  |---|---|---|---|
  | #19 | AVX2 one-token paths for IQ1_S and IQ2_XXS | `MAYA_DS4_IQ1_ONE`, `MAYA_DS4_IQ2_ONE` | measured: −0.25 % lane, gain not shown ([details](BENCHMARKS.md#ein-token-auf-broadwell-19122026)) |
  | #21 | Decode attention on V100: kernels, roofline, three test proposals | docs only | [2026-12-19-attention-v100.md](2026-12-19-attention-v100.md) |
  | #22 | FP4p indexer with 128 keys per block (after 1CatRT, Apache 2.0, see `NOTICE`) | `TLLX_LIVE_index_tile128` | CPU simulation and CI only, no GPU window yet ([details](BENCHMARKS.md#fp4p-indexer-auf-volta-mit-128-keys-pro-block)) |
  | #24 | Small IQ groups and compact Q8_K grid in split decode | `TLLX_LIVE_moe_skinny` | CI checks the addressing; CUDA bit test and ABAB window pending ([details](BENCHMARKS.md#kleine-iq-gruppen-im-split-decode-auf-sm_70)) |
  | #26 | V100 guide | docs only | [V100-GUIDE.md](V100-GUIDE.md) |
  | #27 | Q6_K GEMV with cooperative 128-bit loads | `TLLX_LIVE_q6k_fast` | CPU probe passed, GPU window pending ([details](BENCHMARKS.md#q6_k-auf-volta-messen)) |
  | #28 | Night8 sub-warps, IQ2 signs, HC fusion in the split | `TLLX_LIVE_n8_pair`, `TLLX_LIVE_n8_sign`, `TLLX_LIVE_n8_hc` | no GPU measurement yet ([details](BENCHMARKS.md#night8-auf-sm_70--noch-ohne-gpu-messung)) |
  | #30 | Attention split in the GPU step trace | part of `TLLX_LIVE_gpu_trace` | runs in production ([details](BENCHMARKS.md#attention-unterabschnitte)) |

## Dec 20

* Benchmarked the previous two-slot service and the main build from #58.
  [Data and measurement limits](data/2026-12-20-slots/README.md). Corrected
  the Dec 17 overlap claim using the original completion order.
* 21:00 UTC. Activated three slots on `93cb04c`, with split attention,
  balancing, shared finish and per-slot draft planning. The production
  Python probes reached 84.73 simultaneous tok/s and 59.90 solo. The
  40–50 tok/s floor per user remains unmet. Left TP balance mode 2 off.

## Dec 21

* 08:10 UTC. Reopened production with both Q6_K_R switches on in `8a9a6fc`.
  [Two-GPU results and rollbacks](data/2026-12-21-q6k-production/).
  Solo and paired decode rounds were shorter in both repeats. Three-client
  timing varied, and testing prefill on its own showed no consistent gain.
