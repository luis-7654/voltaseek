# Voltaseek Final Lossless Benchmark Window · January 2, 2027

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="comparison-dark.png">
  <img width="720" src="comparison-light.png" alt="Voltaseek Final vs. previous production A0 on 5x512K: solo code 77.0 to 102.7 tok/s, solo reasoning 59.9 to 67.8, two users 43.5 to 49.9 each, three users 31.1 to 39.0 each, four users 28.0 to 31.2 each, five users 23.2 to 26.9 each, 105K code 85.2 to 98.1, 105K reasoning 47.5 to 60.6.">
</picture>

Isolated drained benchmark window (`final-270102`) on the production HPE ProLiant DL380 Gen9 (`2× Tesla V100-PCIE-16GB @ 250 W`, dual Xeon E5-2680 v4, 38 pinned CPU workers, `5 slots × 524,288` context, `UD-IQ1_M-abliterated` weights, `DS4_PAGED_KV_MB=1536`, 60 GiB NVMe slot cache).

- **Baseline (`A0`):** live production `tllx-ds4-bridge:flow-2766eba3c8e9` (`2766eba`, binary `89fd6420d2b3…`), already warm on the same abliterated weights.
- **Candidate (`0415ae9`, merged as `cff3d68`, [PR #100](https://github.com/luis-7654/voltaseek/pull/100) + [PR #101](https://github.com/luis-7654/voltaseek/pull/101), SM70 build [53286071430](https://github.com/luis-7654/voltaseek/actions/runs/53286071430)):**
  - `B0`: new Broadwell AVX2 CPU lane (74-B `BlockIq1x`, `q3x` `lut1`, 2-row `gate+up`/`down`, bit-exact AVX2 SwiGLU, epoch cache, lock-free `Pool`) + clean Wave 22 rescue (P0 stability + Block 5a/5b + `F53` SWA fix; excluding AR2-split, Broadwell `width=4`, and CUDA Graphs), `TLLX_LIVE_trace_denom=1`.
  - `L1`: `+ sparse_v2=5` (FP32-verified, F53 SWA active) `+ verify_multi=1 + verify_head=1 + index_tp2=2` (bit-exact GPU self-test passed on both V100s).
  - `L2a` / `L2b`: `+ lane_l3_pf=1|2` (preemptible `glog_a` CPU L3 prefetch).
  - `L3`: `+ vram_vmm_lend=1` (dynamic KV↔expert VMM VRAM lending pool: **276–292 extra VRAM experts live** in `1,264 + 1,178 MiB` idle KV VRAM, 0 OOM on live 105K KV reclaim).
  - `L4a` / `L4b`: `+ engram_cut=0/row/first/pp_cache + DS4_LOOKUP_THINK=1 + verify_suffix=1 + vram_rank=1 + vram_heat=1 + lane_swiglu_avx2=1 + lane_steal_fix=1 + cpu_numa_fast=1 + lane_smt=1`.
  - `B0-drift`: `vram_vmm_lend` turned back off on the same warm engine (`think4` immediately reverted from `48.1–48.4 ms/R` / `10.3%` CPU to `56.5 ms/R` / `16.5%` CPU — causal proof of −8.4 ms/R).

## Decode results (5 slots × 512K, warm)

| Workload | Prev Prod (`A0`) | `B0` (AVX2 + W22) | `L3` (`+vmm_lend=1`) | `L4b` (`+lossless live`) | Gain vs. `A0` |
|---|---:|---:|---:|---:|---:|
| Solo · code (`code4`) | 77.0 tok/s (`64.3 ms/R`) | 86.8 (`53.9`) | 102.1 (`47.1`) | **102.7** (`47.5`) | **+33.4%** |
| Solo · reasoning (`think4`) | 59.9 tok/s (`57.3 ms/R`) | 60.3 (`55.7`) | 63.9 (`48.1`) | **67.8** (`48.4`) | **+13.2%** |
| Two users, each (`p2`) | 43.5 tok/s | 43.7 (`57.1`) | 49.7 (`47.9`) | **49.9** (`47.9`, `9.5%` CPU) | **+14.7%** |
| Three users, each (`t3`) | 31.1 tok/s | 30.6 (`79.0`) | 38.5 (`64.6`) | **39.0** (`63.3`, ~117 total) | **+25.4%** |
| Four users, each (`m4`) | 28.0 tok/s | 29.0 (`127.5`) | **31.2** (`112.8`, ~125 total) | 30.7 (`119.1`) | **+11.4%** |
| Five users, each (`m5`) | 23.2 tok/s | 24.5 (`145.7`) | **26.9** (`135.3`, ~135 total) | 26.5 (`140.0`) | **+15.9%** |
| 105K · code decode (`lk0`) | 85.2 tok/s (`62.6 ms/R`) | 99.3 (`61.4`) | **98.1** (`62.2`, 0 OOM reclaim) | — | **+15.1%** |
| 105K · reasoning decode (`lk1`) | 47.5 tok/s (`70.9 ms/R`) | 53.6 (`59.7`) | **60.6** (`58.7`, 0 OOM reclaim) | — | **+27.6%** |

Note: `A0` `wall_ms_per_round` in `summary.csv` for multi-user arms (`p2`–`m5`) reflects the older per-slot denominator prior to `TLLX_LIVE_trace_denom=1`; per-user `tok_s_per_user` is directly comparable across all arms.

## Prefill & long-context results (100% cold reads)

| Cold prompt length | Prev Prod (`A0`) | Voltaseek Final (`B0` / `L3`) | Notes |
|---|---:|---:|---|
| 13,278 tokens (`lang`, n=2) | 1,927 tok/s (`6.89 s` mean) | **2,035 tok/s** (`6.52 s` mean, `B0`) | +5.6% vs `A0` |
| 104,827 tokens (`kalt100`, n=1) | 2,199 tok/s (`47.67 s`) | **2,211 tok/s** (`47.41 s`, `L3`) / **2,221** (`B0`) | Live VMM KV reclaim verified, 0 OOM |
| 104,868 tokens (`lk1`, n=1) | 2,249 tok/s (`46.63 s`) | **2,242 tok/s** (`46.77 s`, `L3`) | 234–255 extra VRAM experts stay live at 105K |
| 104,844 cached (33 new, `lk0`) | `864 ms` TTFT (`547 ms` read) | **`734 ms` TTFT** (`406 ms` read, `L3`) | −15% TTFT at 105K prefix reuse |

## Quality & production rollout (`PROD-speed`)

- **Checkable tasks ([`quality.jsonl`](quality.jsonl)):** `B0` scored **8/8 correct** (`0` truncated, `3,943` tokens in `44.2 s`, `89.2 tok/s` total across 3 clients); `A0` scored **7/8** (`1` truncated by length).
- **Live deployment (`12:26 UTC`):** Rolled out `tllx-ds4-bridge:final-0415ae99ba67` (`sha256:e0c5f884aafd…`, binary `8401e6e829f1f989…`, server `42274eed90cf…`) with `MAYA_DS4_Q4X_GB=11` (pure RAM, no tmpfs punching), `1,770/1,773` fixed + `279` dynamic VMM VRAM experts, `DS4_PREFILL_ONLINE=1`, `DS4_VERIFY_MULTI_QCAL=1`, `DS4_VISION_FP16_TC=1`, `MAYA_LOOP_GUARD_MEMO=1`, `38/38` pinned workers, `5/5` prewarm, `0` errors, `7.3 GiB` free host RAM.
- **Partial cold acceptance (`PROD-speed` before early reopen on user order):** `code4` `97.7 tok/s`, `think4` `60.6`, `p2` `47.7` each, `t3` `34.0` each (`9.2%` CPU), `m4` (code) `36.7 tok/s`.

## Measured & rejected (left disabled in production)

- `MAYA_DS4_Q4X_INPLACE=1` (`C0`/`C1`, `FRAC=65`, `1,454` experts / `18.1 GiB` recode, `10.07 GiB` tmpfs punched; cleanly restored on stop): cut 4U CPU-lane time by −19.3% (`94.1 → 75.9 ms`), reached `126.7 ms/R` on 5U and `103.6 tok/s` solo code, but disk-backed reads dropped 13.3K prefill to `~436–498 tok/s` (and disk-backed long prefill to `88.8 tok/s`). Replaced by pure-RAM `MAYA_DS4_Q4X_GB=11`.
- `MAYA_DS4_DECODE_FIRST=1` (`L4c-pause`): cut stream freeze (`3.8 s → 1.0 s`), but doubled concurrent 18.8K TTFT (`13.9 s → 26.0 s`) and increased total active server time by +49% (`18.8 s → 28.1 s`).
- `TLLX_LIVE_lane_l3_pf`: neutral to slightly slower on steady-state decode.
- `TLLX_LIVE_index_tp2`: passed bit-exact GPU self-test on both V100s, neutral at 105K.
- `TLLX_LIVE_vram_room=2`: added +2–3 ms PCIe overhead on 4U–5U; default `1` retained.

## Data

Counters and aggregates only (no prompt or generated text).
- [`summary.csv`](summary.csv) — per-arm aggregate counters across all tested stages
- [`quality.jsonl`](quality.jsonl) — checkable 8-task accuracy counters (`A0` vs. `B0`)
- [`comparison.json`](comparison.json) & [`report.py`](report.py) — reproduces `comparison-{light,dark}.png` and `maya-{light,dark}.svg`
