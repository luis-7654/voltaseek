# Production configuration

## Voltaseek Final (five slots × 512K) · live January 2, 2027

| Component | Deployed setting |
|---|---|
| Source | Voltaseek Final [`0415ae9`](https://github.com/luis-7654/voltaseek/commit/0415ae99ba67bbcc4a24e35e4e68187e604510af) ([PR #100](https://github.com/luis-7654/voltaseek/pull/100) + [PR #101](https://github.com/luis-7654/voltaseek/pull/101), `main` [`cff3d68`](https://github.com/luis-7654/voltaseek/commit/cff3d68)) · [SM70 build](https://github.com/luis-7654/voltaseek/actions/runs/53286071430) (9/9 CI green) |
| Image | `tllx-ds4-bridge:final-0415ae99ba67`, `sha256:e0c5f884aafd962ae616d437cb2e2a27b1925d9189b45728edb6ed463048b25f` |
| Engine SHA256 | `8401e6e829f1f9891d158811edd6941e59f4314700755dad64c9157e7077a724` |
| Server SHA256 | `42274eed90cf602c83044d63c85a0061689bf35ff6d0b8cdbce7e1002ff9ef12` |
| [Hardware](HARDWARE.md) | HPE ProLiant DL380 Gen9, 2× Broadwell Xeon E5-2680 v4, 2× Tesla V100-PCIE-16GB at **250 W** and **1,053 MHz** HBM2 |
| Model pack | DeepSeek-V4.1-Flash-1214 `UD-IQ1_M-abliterated` (`maya-ds4` pack, 48,795 tensors + separate `Q6_K` Engram SSD + `dspark-xs2` + vision) |
| Slots & context | **5 slots × 524,288 tokens** (`--parallel 5`, `win_cap=30`), aligned across engine, bridge, readiness check, backend, and console |
| CPU | 38 pinned workers (`0-12,14-26,28-35,42-49`, `cpu_shares=262144`), 1:1 verified with 0 collisions |
| KV pool & VMM lending | `DS4_PAGED_KV_MB=1536` (~1.27M active KV tokens) + **`TLLX_LIVE_vram_vmm_lend=1`** (**+279 dynamic VRAM experts** lent from idle KV pages, zero-OOM reclaim verified at 105K context) |
| Fixed VRAM experts | **1,770 / 1,773** experts in VRAM (+24 permanent via `DS4_DRAFT_SEED_GPU1=1`, `DS4_VRAM_SCRATCH=3`, `DS4_VRAM_ARENA=3`) |
| Prompt / slot cache | Dedicated NVMe: `MAYA_DS4_SLOT_DIR=/nvme-slots`, `MAYA_DS4_SLOT_GB=60` |
| Expert recoding & Engram | **`MAYA_DS4_Q4X_GB=11`** (pure RAM, no tmpfs punching), `q3x_iq1x` with compact 74-B `BlockIq1x`, `MAYA_DS4_Q4X_PLAN=gain` (`q4x-gain-broadwell.csv`), `DS4_ENGRAM_CACHE_MB=1024` (~99.5% hit rate) |
| Boot flags added in Final | `DS4_PREFILL_ONLINE=1`, `DS4_VERIFY_MULTI_QCAL=1`, `DS4_VRAM_SCRATCH=3`, `DS4_VRAM_ARENA=3`, `DS4_DRAFT_SEED_GPU1=1`, `DS4_VISION_FP16_TC=1`, `MAYA_LOOP_GUARD_MEMO=1`, `DS4_COPY_REFILL_MB=16384` |
| Lossless live switches | Wave 21 `q3xgpu` (`lane_q3x=2`, `iq1x_pf=1`, `iq1x_pair=1`, `gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`, `draft_preconf_stop=2`, `pipe_pingpong=1`) + Final winners: `sparse_v2=5` (F53 SWA), `verify_multi=1`, `verify_head=1`, `trace_denom=1`, `vram_vmm_lend=1`, `engram_cut=0`/`row=1`/`first=1`/`pp_cache=1`, `DS4_LOOKUP_THINK=1`, `verify_suffix=1`, `vram_rank=1`, `vram_heat=1`, `lane_steal_fix=1`, `cpu_numa_fast=1`, `lane_smt=1`, `lane_swiglu_avx2=1`, `DS4_RESTORE_NEAR=4096`, `DS4_LADDER=8192`, `DS4_SETTLE_MS=25`, `MAYA_DS4_EG_HINT_DECODE=0` |
| Routing baseline (L1) | `DS4_ROUTE_PRIOR=0.40`, `MAYA_DS4_RAM_SKIP_W=0.22`, `TLLX_LIVE_skip_auto=60`, `skip_join=1`, `skip_size=1`, `MAYA_DS4_FLY_WINDOW=1` (structure-protected `DS4_FLY_PROTECT`); `KL 0.082` vs. exact routing |

Admission reopened at `12:26 UTC` on January 2, 2027 after the [Voltaseek Final benchmark window](data/2027-01-02-voltaseek-final/) (`5/5` prewarm HTTP 200, `38/38` CPU workers pinned 1:1, `0` engine errors, `7.3 GiB` host RAM free, `8/8` checkable quality tasks passed, `ledger_drift=0`).

Explicitly **disabled** after measurement in the same window:
- `MAYA_DS4_Q4X_INPLACE` (disk-backed reads regressed cold prefill; replaced by pure-RAM `MAYA_DS4_Q4X_GB=11`)
- `MAYA_DS4_DECODE_FIRST` (cut pause `3.8 → 1.0 s` but doubled concurrent TTFT and added +49% active server time)
- `TLLX_LIVE_lane_l3_pf`, `TLLX_LIVE_index_tp2`, `TLLX_LIVE_vram_room=2` (default `1` kept), `MAYA_DS4_LANE_BROADWELL` (`width=4`), and whole-trunk `DS4_TRUNK_GRAPHS`.

## Source and deployment

Compare both file hashes (`/opt/maya/build/maya-ds4` and `/opt/maya/serve/server.py`) to the release artifact before measuring. Drain active work, verify a database backup, save the configuration and expert profile, and retain the prior image for rollback. Restore CPU affinity in a safe interval between host pinning ticks, verify `cpuset.cpus.effective` and 1:1 worker affinity, then check all five prewarm seeds before reopening admission. See [measurement windows](WINDOW.md).

## Earlier configurations

- **January 1, 2027 (`13:03 UTC`) · KV page sampler (`flow-2766eba3c8e9`):** [PR #99](https://github.com/luis-7654/voltaseek/pull/99) (`2766eba`) on `5 × 512K`, 250 W, `DS4_PAGED_KV_MB=1536`, 60 GiB NVMe slot cache; remains the rollback image. [Acceptance counters](data/2027-01-01-live-kv/).
- **January 1, 2027 (`11:56 UTC`) · Five slots × 512K + 250 W + NVMe (`0d3bf14`):** Switched from `8 × 262K` (150 W) to `5 × 512K` (250 W) with 60 GiB NVMe slot cache (575 sessions migrated losslessly). [Report](data/2027-01-01-five-slots-512k/).
- **January 1, 2027 (`10:56 UTC`) · Wave 21 tuned (`0d3bf14`, 8 × 262K @ 150 W):** `DS4_PAGED_KV_MB=1024`, `DS4_ENGRAM_CACHE_MB=1024`, `q3x_iq1x` gain plan, and seven bit-exact `q3xgpu` switches. [Report](data/2027-01-01-eight-slots-tuned/).
- **December 31, 2026 · Wave 20 (`cfaf707`, 8 × 262K @ 150 W):** First eight-slot rollout. [W145 data](data/2026-12-31-w145/).
- **December 30–31, 2026 · Wave 19.1 (`b2d8131`, 3 × 262K):** `Q8_0_R` drafter, `draft_preconf_cache`, power limit test. [Power data](data/2026-12-30-power150/).
- **December 26–29, 2026 · Wave 14 (`d64bc02`, 3 × 262K):** [Deployment snapshot](data/2026-12-26-production/deployment-dec27.md) · [W138](data/2026-12-29-w138/).

## Building the binary

Production builds in the `nvidia/cuda:12.9.1-devel-ubuntu24.04` container (CUDA 12.9, `g++-13` as host and C++ compiler, CMake with Ninja), for Volta (`sm_70`) only and tuned for Broadwell (see [`.github/workflows/prod-sm70.yml`](../.github/workflows/prod-sm70.yml)):

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DMAYA_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_C_FLAGS="-march=broadwell -mtune=broadwell" \
  -DCMAKE_CXX_FLAGS="-march=broadwell -mtune=broadwell" \
  -DMAYA_GGML_DIR=/path/to/llama.cpp -DMAYA_BUILD_TESTS=OFF -DMAYA_PORTABLE=ON
cmake --build build --target maya-ds4 -j4
sha256sum build/maya-ds4
```

- `MAYA_GGML_DIR` points to a `llama.cpp` source tree at the commit pinned in [`engine/setup.py`](../engine/setup.py) (`LLAMA_CPP_COMMIT`).
- `maya-ds4 --version` prints the build id from `-DMAYA_BUILD_ID=...`, else `engine/BUILD_ID`, else the git commit. Keep `engine/BUILD_ID` (`ee53614-sf3`) stable across default-off releases so existing saved conversations remain cache-compatible.
- CI ([`.github/workflows/build.yml`](../.github/workflows/build.yml) and [`.github/workflows/prod-sm70.yml`](../.github/workflows/prod-sm70.yml)) builds both the portable AVX2 CI binary and the Broadwell-tuned `sm_70` production artifact, enforces zero stray AVX-512 instructions outside runtime-dispatched kernels, and runs the full `ds4_*` CPU/server test suite.
