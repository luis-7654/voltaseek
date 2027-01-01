# Production configuration

## Five slots × 512K · verified January 1, 2027

| Component | Deployed setting |
|---|---|
| Source | Wave 21 + [KV sampler](https://github.com/luis-7654/voltaseek/commit/2766eba3c8e9c9b4f5e8ed80a5b5ec8953c7659a) · [sm_70 build](https://github.com/luis-7654/voltaseek/actions/runs/53139498893) |
| Image | `tllx-ds4-bridge:flow-2766eba3c8e9`, `sha256:ae905d11100dbb997a8ad4d65db79757a1067688c28407bdb1d2cce385936dc5` |
| Engine SHA256 | `89fd6420d2b342625c8722e4a1651e337cdf09c312c118759222eb380f5d664c` |
| Server SHA256 | `42274eed90cf602c83044d63c85a0061689bf35ff6d0b8cdbce7e1002ff9ef12` |
| Observation | `DS4_FLOW_DIR` on dedicated tmpfs, five lanes and 768 × 2 MiB pages per device |
| [Hardware](HARDWARE.md) | DL380 Gen9, two Broadwell E5-2680 v4, two Tesla V100 16 GB at **250 W** and 1,053 MHz HBM |
| Slots | Five in the engine, bridge, readiness check, backend and console |
| CPU | 38 pinned workers, container CPUs `0-12,14-26,28-35,42-49`, 262144 CPU shares |
| Context & KV pool | **524,288 tokens** per slot, 30-row window (`win_cap=30`), shared paged KV pool of **1,536 MiB** per GPU (`DS4_PAGED_KV_MB=1536`, ~1.27M active tokens) |
| Prompt / slot cache | **60 GiB** on dedicated NVMe (`MAYA_DS4_SLOT_DIR=/nvme-slots`, `MAYA_DS4_SLOT_GB=60`, 575 sessions / 18.16 GB migrated at 11:56 UTC) |
| Expert recoding & Engram | 8 GiB, `q3x_iq1x`, `MAYA_DS4_Q4X_PLAN=gain` with Broadwell gain table (`calibrated.csv`, SHA256 `3ee32c53…`, 930 experts / 6.80 GiB preloaded), 1,024 MiB Engram cache (`DS4_ENGRAM_CACHE_MB=1024`) |
| GPU & VRAM | `DS4_DRAFT_SEED_GPU1=0`, VRAM pool and arena enabled, scratch mode 2, **1,639** trunk VRAM experts (`CUDA0 1,707`, `CUDA1 1,710`, fingerprint `41d656062d8fe5a8`) |
| Live switches (Wave 21 tuning) | `lane_q3x=2`, `iq1x_pf=1`, `iq1x_pair=1`, `gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`, `draft_preconf_stop=2`, `pipe_pingpong=1` (8/8 FP32 verified on the previous build) |

At 13:03:43 UTC admission reopened with the [local KV sampler](data/2027-01-01-live-kv/). The earlier release reopened at 11:56 UTC after the [5×512K confirmation](data/2027-01-01-five-slots-512k/)
(5/5 warm-ups, 38/38 CPU worker pinning check, 8/8 checkable quality tasks,
0 engine errors, 10.06 GiB host RAM free, 161/227 MiB VRAM free, 67 GiB NVMe
free). Both V100s were restored from 150 W back to 250 W at 11:14 UTC after
six-agent production traffic hit `sw_power_cap=Active`. That earlier check used the
same verified binary and bit-exact `q3xgpu` switch set as merge commit `8e7c64f`
and [the 8×262K tuned check](data/2027-01-01-eight-slots-tuned/). No diagnostic
mode remains on and no lossy switches were added (`verify_conf=2` stays off,
`TLLX_LIVE_skip_auto=60` unchanged).

The shared 1,536 MiB/GPU KV pool holds ~1.27M active tokens across the five
512K slots (backed by `kv_trim()` in `slot_load()` and `restore()` plus the
60 GiB NVMe slot cache for inactive conversations). Five slots do not guarantee
five simultaneous full 512K prompts in VRAM at once.

## Source and deployment

Compare both file hashes to the release before measuring. The image may
contain older source files. Drain new work, verify a database backup, save
the configuration and expert profile, and retain the prior image for rollback.
Restore CPU affinity before startup. Check all five slots and warm-up
before admitting requests. See [measurement windows](WINDOW.md).

## Earlier configurations

- [January 1, 10:56 UTC · Wave 21 tuned eight slots](data/2027-01-01-eight-slots-tuned/) ran 8 slots × 262K at 150 W with `DS4_PAGED_KV_MB=1024` (1,786 trunk VRAM experts) and 16 GiB HDD slot cache.
- [January 1, 10:07 UTC · initial Wave 21 eight slots](data/2027-01-01-eight-slots/) used 1,536 MiB KV, 0 MiB Engram cache, and untuned switches.
- [December 31 · Wave 20](https://github.com/luis-7654/voltaseek/commit/cfaf70745087a3754884c898daa8f2b98a59c266) remains the rollback image, with the earlier eight-slot configuration.
- [December 31 · W143 and W144](data/2026-12-31-w143-w144/) used Wave 19.1 at 150 W with three slots.
- [December 30 · power tests](data/2026-12-30-power150/) returned both cards to 250 W after each trial.
- [December 29 · W138](data/2026-12-29-w138/) restored Wave 14 after the repeatability check.
- [December 27 · full Wave 14 deployment snapshot](data/2026-12-26-production/deployment-dec27.md)

## Building the binary

Production builds in the `nvidia/cuda:12.9.1-devel-ubuntu24.04` container (CUDA 12.9.86, `g++-13` 13.3.0 as host and
C++ compiler, CMake with Ninja), for Volta only, tuned for Broadwell, tests off:

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_C_FLAGS="-march=broadwell -mtune=broadwell" -DCMAKE_CXX_FLAGS="-march=broadwell -mtune=broadwell" \
  -DMAYA_GGML_DIR=/path/to/llama.cpp -DMAYA_BUILD_TESTS=OFF -DMAYA_PORTABLE=ON
cmake --build build --target maya-ds4 -j4
sha256sum build/maya-ds4
```

- `MAYA_GGML_DIR` is a llama.cpp source tree for the ggml CPU backend (CI pins the commit in `engine/setup.py`,
  `LLAMA_CPP_COMMIT`).
- `maya-ds4 --version` prints the build id: `-DMAYA_BUILD_ID=...`, else the first line of `engine/BUILD_ID`, else
  the git commit. The id is compiled into the binary, so it is part of the sha256. Production's tree carried a
  `BUILD_ID` file with `ee53614-sf3`.
- Optional, by name (CUDA build): `ds4_plugin_cpu_test` (the plugin registry's checks, no GPU), `ds4_q6k_bench` (the
  Q6_K GEMVs alone, needs a GPU and ~300 MB of VRAM). A plugin cubin: `tools/ds4/plugin/build_plugin.sh`.
- The CPU checks of the production line run in CI (`ctest -R ds4_`): `ds4_q6k_repack_cpu_test`, `ds4_q6_cpu_test`,
  `ds4_moe_skinny_test`, `ds4_n8_cpu_test`, `ds4_w5kv_ladder_test`, besides the existing CPU-lane tests.
- CI (`.github/workflows/build.yml`) builds `maya-ds4` for sm_70 with `-DMAYA_PORTABLE=ON` (AVX2 baseline instead of
  `-march=broadwell`); that binary is for checking the build, not the one production runs.
