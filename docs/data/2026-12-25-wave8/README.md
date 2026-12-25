# Wave 8 on the production engine · Dec 25, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Tokens a second per user from Wave 5 on Dec 23 to Wave 8 on Dec 25. Solo code 83.5 to 92.3, solo reasoning 57.0 to 61.8, solo edits 152.6 to 162.1, two users 44.5 to 45.4 each, three users 31.7 to 37.2 each. Separate test windows.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="wave7-vs-wave8-dark.png">
  <img width="720" src="wave7-vs-wave8-light.png" alt="Round latency in milliseconds in w123 from Wave 7 live to Wave 8 live. Solo code 59.1 to 52.2, solo reasoning 62.3 to 55.6, two users 76.4 to 61.1, three users 88.5 to 79.0.">
</picture>

Production runs `3a81da3` (`b170271` on `main`, image `tllx-ds4-bridge:wave8-3a81da33481d`) since **Dec 25, 15:59 UTC** (`w124c`, `rc=0`, 0 engine error lines).

## Speed now

Tokens/s per user, pooled across two mirrored passes in `w123` (`w8-win-1`, `w8-win-2`) with production's Wave 8 settings (192 tokens a solo prompt, 160 tokens multi).

| Workload | Round time | Tokens/s |
|---|---:|---:|
| Solo code (peak 103.8) | 52.2 ms/R | **92.3** |
| Solo reasoning (peak 73.1) | 55.6 ms/R | **61.8** |
| Complete solo edits (one pass, 3 edits, peak 176.2) | 88.3 ms/R | **162.1** |
| Two reasoning users (`p2`, full steps) | 59.6 ms/R | **39.2** |
| Two users, mixed (`code` + `think`, full steps) | 63.5 ms/R | **55.1** |
| Two users, pooled (`p2`, full steps) | 61.1 ms/R | **45.4** |
| Three users (`t3`, full steps) | 79.0 ms/R | **37.2** |
| Cold prompt, 13,280–13,282 tokens (client `read_ms`, mean of 2) | — | **1,724** |
| Cold prompt, 99,315 tokens, two users writing beside it | — | **1,639** |

Live production acceptance (`w124c`, post-rollout): `kurz2` `56.1 ms/R` (`72.1 tok/s` mixed), `p2` `61.6 ms/R` (`lane 34 ms`), `t3` **`80.6 ms/R`** (`lane 59 ms`), warm 13.3K prefill `1,697 tok/s`.

## What changed in Wave 8

**Boot-time architecture & memory layout (100% lossless / bit-verified):**
- **`DS4_ROUTER_BF16=2` (`DS4_ROUTER_CHECK=1`) + `DS4_HC_FP16=1`:** halves router and mHC weight footprint/bandwidth in VRAM (`+69` extra hot experts per GPU, 3,305 VRAM experts total: `1,655 + 1,650`).
- **`DS4_PLACE_COST_W=1`:** cost-weighted knapsack placement prioritizing layers with real CPU byte cost.
- **`DS4_ENGRAM_CACHE_MB=7168` + `MAYA_DS4_Q4X_GB=0` / `PRELOAD=0`:** flat-array lock-free 7 GiB Engram cache eliminates SSD wait spikes while freeing ~6 GiB host RAM (`15.2 GiB` free headroom in live prod).
- **`DS4_RESPS_NUMA=1` + `MAYA_DS4_POOL_FETCH=1` + `DS4_W4_LANE_MEMBER=1`:** pins host response mailboxes to GPU 1's NUMA node (PCIe 3.0 x16), removes CPU lane thread-pool dispatch friction, and cuts 3U CPU lane time from `91 → 59 ms/R` (−35%).
- **SM70 `0 B` cubin spill hygiene** across Wave 8 CUDA kernels + `kv_rows_kernel` Q-RoPE fast path.

**Live switches verified and enabled in `w123` (all bit-exact on both V100s):**
- `TLLX_LIVE_moe_skinny=3` (−2.20% avg), `TLLX_LIVE_ar2_one=1` (−2.16%), `TLLX_LIVE_q6r_v5=2` (−2.07%), `TLLX_LIVE_q8r_rows=1` (−1.81%), `TLLX_LIVE_iq2_one=1` (−1.64%), `DS4_EG_JOINT=1` (−1.53%), `TLLX_LIVE_eg_early=2` (−1.46%), `TLLX_LIVE_iq_act_copy=1` (−1.37%), `TLLX_LIVE_iq1_one=1` (−1.34%), `TLLX_LIVE_n8_pair=1` + `TLLX_LIVE_n8_sign=1` (−0.97%), `TLLX_LIVE_iq1_fast8=1` (−0.41%), `TLLX_LIVE_pp_router_blas=2`.
- **Rejected and kept off:** `resp_inline_dma=1` (+4.36%), `sparse_v2=5` (+0.82%..+4.19%), `draft_lazy_tp=1` (+1.68%), `head_poll_us=50` (p2 +44%), `moe_skinny=1/2`, `DS4_DSPARK_CHAIN=2`, `DS4_MOE_LATE_PART=1` (+25.7% 3U, lossy), `DS4_AR_SLAB2=1` (+300 ms prefill).
- **Deferred to Wave 9A (bug identified):** `DS4_DRAFT_VRAM=69,50,23` failed on boot (`40.index` lookup in trunk-only tmpfs); fixed in Wave 9A to allocate draft offloads from anonymous RAM (`+115` trunk experts/GPU).

## Checks

- Every enabled GPU kernel passed bit-exact runtime verification on both V100s (`hc_msn=2`, `q6r_v5=2`, `ar2_one=1`, `iq_few` types 16/17/22).
- 24-task 3-user quality suite: **23/24 correct**, 0 truncated, **84.4 tok/s** aggregate over 10,075 tokens.
- 14,256 / 14,256 expert checksums valid; `umzug` v2 `100.0% / 100.0%` hot 4-channel DDR4; `111 / 145 MiB` free VRAM after full acceptance; `0` engine error lines.

[rounds.csv](rounds.csv) has every group and pass (synthetic prompts, counters only), [current.json](current.json) the summary values.
