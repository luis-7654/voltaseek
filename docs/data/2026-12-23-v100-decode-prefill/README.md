# V100 TP2 Decode & Prefill Optimization (23 Dec 2026, w112–w115)

Measured on `dl380` (2× Tesla V100-PCIE-16GB sm_70, 1053 MHz HBM2, no P2P, GPU 0 PCIe 3.0 x8 / GPU 1 x16; 2× Xeon E5-2680 v4 Broadwell, 38 pinned SMT CPU-lane threads; DeepSeek-V4.1-Flash `UD-IQ1_M`, 3 concurrent slots × 262K context, `one_stream=2`, `solo_eager=1`, `room_cache=1`). All new switches are **off by default**; production remained restored to `main-93773d24f85d` after every window with 0 engine errors.

## Decode results (100% lossless / bit-exact)

Every GPU and CPU bit-exact self-check passed (`TLLX_LIVE_combine_vec: mx_combine's bits`, `TLLX_LIVE_mk_sample: sample_draft's bits`, `TLLX_LIVE_hc_msn=1: hc_msn + q8_planes bits verified`, `Q8_K activations in AVX2`, `iq_few` types 16/22/17).

### Same-window paired comparison (`w115`, `vram` vs `best`, 2 mirrored rounds)

`best` = VRAM reclaim + PR #84 (`TLLX_LIVE_rows_few=1`, `TLLX_LIVE_q8k_fast=1`) + existing `w112` winners (`DS4_AR_POST=1`, `DS4_KV_ONE=1`, `DS4_FIN_FOLD=1`) + Wave 1 (`TLLX_LIVE_combine_vec=1`, `TLLX_LIVE_eg_early=1`, `TLLX_LIVE_mk_sample=1`) + Wave 2/3 (`TLLX_LIVE_hc_msn=1`, `TLLX_LIVE_router_fast=2`).

| Workload | `w113 alt` (Prod baseline, cross-window) | `w115 vram` (VRAM reclaim only) | `w115 best` (All lossless switches) | Paired delta (`vram → best`) |
|---|---:|---:|---:|---:|
| 1 user thinking (`think0/3/5/7`, 3.21 tok/R) | 46.2 tok/s (`69.4 ms/R`) | 47.3 tok/s (`68.0 ms/R`) | **52.6 tok/s (`60.9 ms/R`)** | **+11.2% tok/s / −10.4% ms/R** (+13.9% vs `w113 alt`) |
| 1 user code (`code*`) | 72.9 tok/s (`62.7 ms/R`) | 73.0 tok/s (`66.4 ms/R`) | **79.8 tok/s (`57.1 ms/R`)** | **+9.3% tok/s / −14.0% ms/R** (+9.5% vs `w113 alt`) |
| 1 user mixed (`kurz2`, 16 reqs) | 56.5 tok/s (`66.7 ms/R`) | 57.4 tok/s (`67.4 ms/R`) | **63.4 tok/s (`59.4 ms/R`)** | **+10.6% tok/s / −11.9% ms/R** |
| 2 users sum (`p2`) | 73.3 tok/s (`76.5 ms/R`) | 74.4 tok/s (`75.8 ms/R`) | **86.5 tok/s (`68.3 ms/R` norm.)** | **+16.3% tok/s / −9.9% ms/R** (+18.0% vs `w113 alt`) |
| 3 users sum (`t3`) | 82.3 tok/s (`101.0 ms/R`) | 88.3 tok/s (`101.9 ms/R`) | **89.1 tok/s (`94.5 ms/R`)** | **+0.8% tok/s* / −7.3% ms/R** (lane −16.2%) |

*\*In `w115 t3`, random draft acceptance was 2.72 tok/R in `best-1` vs 3.05 tok/R in `vram-2`; in `w113` (`alt → wave1`) and `w114` (`vram → hc`) at equal acceptance, 3-user throughput reached 92.6–92.9 tok/s.*

### Per-lever `gpu_trace` breakdown (`w112`–`w115`, R0 median ms/round)

- `DS4_AR_POST=1` + `DS4_KV_ONE=1` + `DS4_FIN_FOLD=1` (`w112`): −0.85 to −0.90 ms/R.
- `TLLX_LIVE_combine_vec=1` (`w113`): halves GPU 0 `combine` (`4.67 → 2.32 ms` solo, `4.73 → 2.50 ms` pair, `5.00 → 3.03 ms` triple).
- `TLLX_LIVE_eg_early=1` (`w113`): cuts `engram_ms` `2.54 → 1.67 ms` (`p2`) and `3.00 → 1.92 ms` (`t3`).
- `TLLX_LIVE_mk_sample=1` (`w113`): cuts sampled `draft_ms` ~0.20–0.36 ms/R.
- `TLLX_LIVE_hc_msn=1` (`w114` `trace-hc1` vs `trace-w1`): −0.90 / −4.19 / −1.02 ms/R (`attn_hc` −0.30..0.46 ms, `proj_qakv` −0.18..0.35 ms, `route` −0.34..0.51 ms, `experts` via `swiglu_q8` `q8_planes` up to −1.58 ms).
- `TLLX_LIVE_router_fast=2` (`w114`–`w115`): additional −0.85 / −0.86 / −0.61 ms/R on `route`; combined `trace-best` reaches R0 totals `54.74` (`kurz2`) / `57.18` (`p2`) / `67.25 ms` (`t3`) with `route` down to `6.02 / 6.29 / 6.75 ms` (R1 `4.78 / 4.96 / 5.19 ms`).
- **VRAM reclaim (Start-Env, 100% lossless):** `DS4_TP_SHARES` shifted from 20×`3,6`+20×`6,3` to 17×`3,6`+23×`6,3`, `--reserve-mib 256`, `MAYA_VRAM_LATE_MB=64`, `MAYA_DS4_GRAPHS=0`, `MAYA_DS4_LANE_PIPE_GRAPHS=0`. Eliminates `CUDA1: 79 expert slots fewer`; free VRAM remained 483 MiB (GPU 0) / 401 MiB (GPU 1) after 13.3K prefill + 3-user stress + 24-task suites.

## Prefill results (`w115`, `lang`, 13,280 tokens, `DS4_PP_PROF=1`)

| Arm | Precision | `attention` (`ar+HC`) | `post` (GPU0 / GPU1) | Engine wall (`pp_prof`) | Client `read_ms` |
|---|---|---:|---:|---:|---:|
| `pp-base2` (FP32 chunk AR) | bit-exact | 3,617 ms (`1,337`) | 1,772 / 1,681 ms | 8,561 ms (**1,551 tok/s**) | 8,767 ms (**1,515 tok/s**) |
| `pp-arp` (`DS4_PP_AR_POST=1`) | **bit-exact** | 3,594 ms (`1,315`) | 1,647 / 1,832 ms | −34 ms attn / −80–90 ms post | ~100–120 ms faster (+1.2%) |
| `pp-exact1` / `pp-exact2` | **bit-exact** | 3,589 / 3,583 ms (`1,303`) | 1,773 / 1,784 ms | 9,046 / 8,512 ms (1,468 / 1,560 tok/s) | 9,250 / 8,731 ms |
| **`pp-f16-1` (`+ DS4_PP_AR2=2`)** | FP16 AR wire* | **2,973 ms (`693`)** | **1,248 / 1,029 ms** | **7,717 ms (1,721 tok/s, +17.2% vs `exact1`)** | **7,952 ms (1,670 tok/s)** |
| **`pp-f16-2` (`+ DS4_PP_AR2=2`)** | FP16 AR wire* | **3,000 ms (`720`)** | **1,240 / 973 ms** | **7,539 ms (1,762 tok/s, peak 1,774, +13.6%)** | **7,800 ms (1,703 tok/s)** |

*\*`DS4_PP_AR2=2` uses the exact same FP16 wire rounding in `ar2_kernel<true>` that production already uses for decode (`DS4_AR2_DECODE=2`). It cuts ~1,135 ms deterministically on every 13.3K prompt (`attention` −600 ms, `post` −535 ms). Off by default.*

## Quality & rejected trials

- **Quality (`w115`):** `edit` **148.0 tok/s** (`97.5 ms/R`), `code4` 76.4 tok/s. 24-task reasoning/coding/math suite at 3 users:
  - `best` (100% bit-exact): **23/24 correct**, 0 truncated, 80.5 tok/s overall (121.9 s).
  - `ppf16` (`+ DS4_PP_AR2=2`): **23/24 correct** (exact same 23 passes and same single miss `#7`), 0 truncated, **86.0 tok/s overall** (110.4 s).
- **Rejected & removed from this PR:**
  - `TLLX_LIVE_combine_peer=1` (`w113`): +0.5–1.1 ms slower than `combine_vec=1` alone (NUMA 0 locality of `resps`).
  - `hc_msn` `share_fn` / `=2` (`w114`): +1.14–3.22 ms/R slower than `hc_msn=1` (SM under-occupancy).
  - `TLLX_LIVE_iq1_ldg=1` & `TLLX_LIVE_iq1_rp4=1` (`w114`): regressed decode (+0.6–1.1 ms / +0.2–0.3 ms) and no prefill gain (`pp-base2` 9,099 ms vs `pp-ldg2` 9,219 ms).
  - `DS4_W4_LANE_MEMBER=1` (`w115`): shifted CPU-lane wait onto CUDA1 (`laneW1` 244–402 ms), leaving CUDA0 waiting in `post` — keep default `0`.
  - `TLLX_LIVE_moe_skinny=1` and `MAYA_DS4_EG_JOINT=1` (`w112`): regressed +1.1–1.35 ms/R.

## Files

- `counters.json` — sanitized numeric request/step counters and 24-task pass/fail counts (no user text or answers)
- `w113-urteil.txt`, `w114-urteil.txt`, `w115-urteil.txt` — paired `doppel_urteil.py` summaries
- `w115-pp-prof.txt` — `DS4_PP_PROF=1` stage timings from all 16 `w115` prefill runs
- `decode-w115-ms.{json,png}`, `prefill-w115-tps.{json,png}` — 2× PR charts
