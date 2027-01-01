# Production configuration

## Eight slots · verified January 1, 2027

| Component | Deployed setting |
|---|---|
| Source | Wave 21 [`0d3bf14`](https://github.com/luis-7654/voltaseek/commit/0d3bf141d3743845b713312fe968c42600fc8c29) · [sm_70 build](https://github.com/luis-7654/voltaseek/actions/runs/53075116495) |
| Image | `tllx-ds4-bridge:wave21-0d3bf141d374`, `sha256:63dd79523afad9a64976364f2f9393e1e67798827035603f1e8b624ad30a0e45` |
| Engine SHA256 | `4158997032cbed12b6455cbcd412c3f673843b7f0bdcb80e1e161e4865193682` |
| Server SHA256 | `42274eed90cf602c83044d63c85a0061689bf35ff6d0b8cdbce7e1002ff9ef12` |
| [Hardware](HARDWARE.md) | DL380 Gen9, two Broadwell E5-2680 v4, two Tesla V100 16 GB at 150 W and 1,053 MHz HBM |
| Slots | Eight in the engine, bridge, readiness check, backend and console |
| CPU | 38 pinned workers, container CPUs `0-12,14-26,28-35,42-49`, 262144 CPU shares |
| Context | 262,144 tokens per slot, 48-row window, shared paged KV pool of 1,024 MiB per GPU (`DS4_PAGED_KV_MB=1024`, ~1.17M active tokens) |
| Expert recoding & Engram | 8 GiB, `q3x_iq1x`, `MAYA_DS4_Q4X_PLAN=gain` with Broadwell gain table (`calibrated.csv`, SHA256 `3ee32c53…`), 1,024 MiB Engram cache (`DS4_ENGRAM_CACHE_MB=1024`) |
| GPU & VRAM | `DS4_DRAFT_SEED_GPU1=0`, VRAM pool and arena enabled, scratch mode 2, 1,786 trunk VRAM experts (+157 vs. 1,536 MiB KV) |
| Live switches (added in Wave 21 tuning) | `lane_q3x=2`, `iq1x_pf=1`, `iq1x_pair=1`, `gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`, `draft_preconf_stop=2`, `pipe_pingpong=1` (all bit-exact, 8/8 FP32 verified) |

Admission reopened at 10:56 UTC after the [tuned eight-slot confirmation](data/2027-01-01-eight-slots-tuned/)
(5/5 warm-ups, 38/38 CPU worker pinning check, 8/8 fixed-routing FP32 parity,
8/8 checkable quality tasks, 0 engine errors, 11.01 GiB host RAM free). The
release uses the same engine tree as merge commit `8e7c64f`. No diagnostic mode
remains on and no lossy switches were added (`verify_conf=2` stays off,
`TLLX_LIVE_skip_auto=60` unchanged).

The shared 1,024 MiB/GPU KV pool limits aggregate context across the eight
slots (safe after Wave 21 added `kv_trim()` to `slot_load()` and `restore()`).
Eight slots do not guarantee eight simultaneous full-length prompts. The
[initial Wave 21 check](data/2027-01-01-eight-slots/) (1,536 MiB KV, untuned)
and the [W145 trial](data/2026-12-31-w145/) used earlier configurations.

## Source and deployment

Compare both file hashes to the release before measuring. The image may
contain older source files. Drain new work, verify a database backup, save
the configuration and expert profile, and retain the prior image for rollback.
Restore CPU affinity before startup. Check all eight slots and warm-up
before admitting requests. See [measurement windows](WINDOW.md).

## Earlier configurations

- [December 31 · Wave 20](https://github.com/luis-7654/voltaseek/commit/cfaf70745087a3754884c898daa8f2b98a59c266) remains the rollback image, with the same eight-slot configuration.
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
