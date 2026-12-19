# Production configuration

What the production box runs, read on **19 December 2026, ~21:40 UTC**, and how to build the engine binary. Keys,
tokens and other secrets are left out on purpose. Update this file with every production change.

## Box

| | |
|---|---|
| Server | HPE DL380 Gen9, 2 × Xeon E5-2680 v4 (Broadwell, 14 cores / 28 threads each), 160 GB DDR4-2133, 2 NUMA nodes (node 0: CPUs 0-13, 28-41; node 1: 14-27, 42-55) |
| GPUs | 2 × Tesla V100-PCIE-16GB, driver 580.178.04, ECC off |
| GPU power limit | **250 W** each (the default limit) |
| HBM2 clock | **1053 MHz** on both cards (raised from the stock 877 MHz by a boot-time helper on the host since 28 Nov 2026; `nvidia-smi` still reports 877 MHz as the maximum and applications clock, the current memory clock reads 1053 MHz) |
| CPU governor | **`schedutil` on all 56 CPUs since 19 Dec 2026, 14:05 UTC** (before: `performance` on the engine's CPUs). An A/B with `performance` (13:45–14:05 UTC) showed the same TTFT and round times and a CPU-lane median +1–2 ms (38.5 vs 40.4 / 39.2 ms); measurements before 13:48 UTC ran with `performance`. |

## Engine container

| | |
|---|---|
| Image | `tllx-ds4-bridge:main-dbe462b` (image id `sha256:da002ead45c618620da65f8bb62cc93ac7bd44855ba74206c54612be2bc4ba28`, the `cl3` image with only the binary replaced), production since 19 Dec 2026, 21:28 UTC |
| Binary | `/opt/maya/build/maya-ds4`, sha256 **`db9fadd227c231a9246d74870155c194d7114d13f38b07824ceac90592bd2896`**, `maya-ds4 1.2.17 (build ee53614-sf3)`, the `prod-sm70` artifact of `dbe462b` (PR #35) |
| Source of that binary | `main` after PR #35. With sparse v2 off its output matched the previous build except for the expert placement: `DS4_SPARSE_V2_SPLITS=16` takes 33.7 MB a GPU for sparse v2's own partials, so 9 fewer experts a GPU sit in VRAM (1,558 / 1,555 instead of 1,567 / 1,564), and the routing prior for VRAM experts changes some answers by the same amount as a restart does (306/667 parity tokens common, max Δlogprob 0.46, twice the same). With sparse v2 on, two runs in one process are identical (664/664) |
| Container cpuset | `0-12,14-26,28-40,42-54` (52 logical CPUs; 13, 27, 41, 55 stay free for the host's ZFS ARC threads) |
| CPU lane | 38 threads (`--cpu-threads 38`) over `MAYA_DS4_CPU_LANE_CPUS` (both sockets, SMT pairs), `MAYA_DS4_CPU_LANE=smt` |
| Command line | `maya-ds4 --serve --pack /data/UD-IQ1_M/maya-ds4 --gpus 0,1 --tp 2 --cpu-threads 38 --mmap-experts off --dspark on --dspark-conf 0.30 --vision on --max-context 262144 --parallel 2 --serve --layer-split auto --profile-readonly --no-expert-cache` (started by the image's `serve.py`) |
| Model | unsloth DeepSeek-V4.1-Flash `UD-IQ1_M` GGUF, packed for maya-ds4 (`tools/ds4/pack_gguf.py`), Engram table mounted read-only |

The host pins CPUs with a minutely timer (`homelab-cpu-pinning`): the engine gets the cpuset above, the four spare CPUs
take the unbound ZFS ARC kernel threads (measured: CPU lane 40.0 → 35.9 ms a round when they stopped preempting the
lane), everything else on the host shares the remaining CPUs.

### Environment

`docker exec tllx-strata env | grep -E '^(DS4|MAYA|TLLX)'`, sorted, secrets removed (none of the lines below is one):

```sh
DS4_AR2_DECODE=2
DS4_BORROW=0
DS4_COPY_DIR=/ram/experts
DS4_COPY_DROP_CACHE=1
DS4_COPY_HUGETLB=0
DS4_COPY_IDLE=0
DS4_COPY_MBPS=150
DS4_COPY_MODE=reuse
DS4_COPY_PIN=0
DS4_COPY_REFILL_MB=8192
DS4_COPY_THREADS=2
DS4_DECODE_TRIM=15
DS4_DSPARK_CHAIN=0
DS4_DSPARK_CONF=0.30
DS4_DSPARK_SAMPLE=1
DS4_EG_LATE0=1
DS4_EG_PRIO=1
DS4_ENGRAM_CACHE_MB=1024
DS4_ENGRAM_HINT=1
DS4_ENGRAM_PREFETCH=1
DS4_ENGRAM_PREFETCH_CHUNKS=-1
DS4_ENGRAM_THREADS=32
DS4_FLOW_COPY_DMA=0
DS4_FLOW_CPU_MAX_ROWS=14000
DS4_FLOW_CPU_MAX_TOKS=10
DS4_FLOW_LM_CHUNKS=0
DS4_FLOW_STATS=1
DS4_FLOW_TP=1
DS4_LANE_PIPE=1
DS4_LIVE_TUNE=/data/UD-IQ1_M/maya-ds4/slots/live_tune.env
DS4_LOAD_PERMIT=/ram/permit
DS4_LOOKUP_COLD_RATIO=4.0
DS4_LOOKUP_EXTEND=1
DS4_LOOKUP_PER_SLOT=1
DS4_LOOKUP_STATS=1
DS4_MARKOV_Q8=1
DS4_PROMPT_KEEP_MIN=6
DS4_PROMPT_ROUTE_PRIOR=0.25
DS4_PROMPT_SINGLETON_TOKS=0
DS4_PROMPT_SKIP_LIGHT=0
DS4_PROMPT_TOPK=4
DS4_PROMPT_TOPK_FROM=2
DS4_PROMPT_TOPK_TO=19
DS4_PUB_FOLD=1
DS4_Q6K_REPACK=1
DS4_RAM_MARGIN_GB=3
DS4_REUSE_CHECK=1
DS4_RING_MB=26,392
DS4_ROUTE_FUSE=2
DS4_ROUTE_PRIOR=0.25
DS4_ROUTE_WARP=1
DS4_SESSION_SWAP=0
DS4_SESSION_SWAP_BURST=4
DS4_SESSION_SWAP_DECAY=0.88
DS4_SESSION_SWAP_INFLIGHT=2
DS4_SESSION_SWAP_MS=40
DS4_SESSION_SWAP_PREFILL=0
DS4_SESSION_SWAP_RATIO=1.30
DS4_SOLO_STATS=1
DS4_SPARSE_V2_SPLITS=16
DS4_SPEC_Q=0.98
DS4_STREAM_WIN=0
DS4_TP_SHARES=3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:3,6:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3:6,3
DS4_XW_CHECK=0
DS4_X_EARLY=0
DS4_YOCO_MIN=256
MAYA_DS4_ARENA_THP=0
MAYA_DS4_CHUNK_CPU_MAX=160
MAYA_DS4_CPU_LANE=smt
MAYA_DS4_CPU_LANE_CPUS=0,14,1,15,2,16,3,17,4,18,5,19,6,20,7,21,8,22,9,23,10,24,11,25,12,26,28,42,29,43,30,44,31,45,32,46,33,47,34,48,35,49,36,50,37,51,38,52,39,53,40,54
MAYA_DS4_DRAFT_COST=1
MAYA_DS4_DRAFT_SPREAD=1
MAYA_DS4_DSPARK_CUM=0.35
MAYA_DS4_EG_RANDOM=1
MAYA_DS4_EXPERT_PROFILE=/data/UD-IQ1_M/maya-ds4/slots/expert-profile.bin
MAYA_DS4_FLOW_DOWN_PART=1
MAYA_DS4_FLY_MIN_P=0.02
MAYA_DS4_FLY_NO_REPEAT=1
MAYA_DS4_FLY_TOPK=8
MAYA_DS4_FLY_WINDOW=1
MAYA_DS4_GRAPHS=1
MAYA_DS4_GRAPHS_WINS=8
MAYA_DS4_IQ1_PF=1
MAYA_DS4_IQ2_FAST=1
MAYA_DS4_IQ2_SELECTIVE=1
MAYA_DS4_LANE_LPT=1
MAYA_DS4_LANE_PIPE_GRAPHS=1
MAYA_DS4_LANE_WAVE=1
MAYA_DS4_LANE_XQ=1
MAYA_DS4_PREFILL_CHUNK=8704
MAYA_DS4_PREFIX_EPOCH=ds4-1214-UD-IQ1_M-sf3-ee53614-v1
MAYA_DS4_PREFIX_KEEP=32
MAYA_DS4_PREFIX_LEARNING_DIR=/data/UD-IQ1_M/maya-ds4/slots/learned-fields-v1
MAYA_DS4_PREFIX_TIERS=1
MAYA_DS4_PROMPT_PICK=length:256
MAYA_DS4_PROMPT_SKIP=2
MAYA_DS4_Q4X_GB=2
MAYA_DS4_Q4X_HITS=2
MAYA_DS4_Q4X_MODE=both
MAYA_DS4_Q4X_PRELOAD=85
MAYA_DS4_RAM_SKIP_W=0.16
MAYA_DS4_READ_SHARE=40
MAYA_DS4_READ_SHARE_ALL=1
MAYA_DS4_READ_SLOTS=1
MAYA_DS4_RESIDENT_SKIP_W=0
MAYA_DS4_RESIDENT_TOPK=0
MAYA_DS4_RESTORE_SHARED_ONLY=2
MAYA_DS4_RESTORE_TAIL=16
MAYA_DS4_SKIP_KEEP_MIN=2
MAYA_DS4_SKIP_TOPP=0
MAYA_DS4_SLOT_CAP=24
MAYA_DS4_SLOT_KEEP=1
MAYA_DS4_SLOT_RAM_GB=2
MAYA_DS4_STATIC_FIRST=1
MAYA_DS4_TP_GGUF_UNEVEN=1
MAYA_DS4_YOCO_TP=1
MAYA_IQ1S_MULTI=1
MAYA_IQ2S_V1=1
MAYA_IQ_DN_PAIR=1
MAYA_IQ_GU_PAIR_EX=1
MAYA_LOOP_GUARD_PARALLEL=1
MAYA_REUSE_CHECK=1
MAYA_SAVINGS_PATH=off
MAYA_UPDATE_CHECK=0
MAYA_VRAM_LATE_MB=128
TLLX_BRIDGE_FAULT_RECOVER_S=30
TLLX_BRIDGE_SLOTS=2
TLLX_PREWARM=1
```

### Live-tune file

`DS4_LIVE_TUNE` points at this file; the engine re-reads it within about two seconds of a change, between requests.
A key in this file overrides the same key from the environment (deleting a line does **not** restore the environment
value; write the value explicitly). Content verbatim:

```sh
DS4_ENGRAM_PREFETCH=1
DS4_EG_LATE0=1
DS4_ENGRAM_HINT=1
DS4_EG_PRIO=1
DS4_FLOW_LM_CHUNKS=0
DS4_SESSION_SWAP=1
DS4_SESSION_SWAP_PREFILL=1
DS4_SESSION_SWAP_RATIO=1.30
DS4_SESSION_SWAP_DECAY=0.88
DS4_SESSION_SWAP_INFLIGHT=2
DS4_SESSION_SWAP_BURST=4
DS4_SESSION_SWAP_MS=40
MAYA_DS4_SKIP_TOPP=0
# 16.12.2026 16:05 UTC: DraftCost-Reset nach Kaltstart (opt14c)
# 16.12.2026 opt14i (Luis): Billing-Zeile und Effort sollen den Cache nicht brechen
MAYA_DS4_STRIP_BILLING=1
MAYA_DS4_EFFORT_AFTER_SYSTEM=1
DS4_ROUTE_PRIOR=0.40
MAYA_DS4_RAM_SKIP_W=0.22
DS4_DSPARK_CHAIN=0
DS4_SETTLE_MS=150
DS4_CHUNK_CPU_MAX=160
DS4_PROMPT_SKIP_LIGHT=0
DS4_PROMPT_KEEP_MIN=6
DS4_PROMPT_TOPK=4
DS4_PROMPT_TOPK_FROM=2
DS4_PROMPT_TOPK_TO=19
DS4_FLOW_CPU_MAX_TOKS=10
DS4_PROMPT_ROUTE_PRIOR=0.25
DS4_PROMPT_PICK_LEN=64
DS4_IQ_STATS_EVERY=0
MAYA_DS4_RESTORE_SHARED_ONLY=1
# 19.12.2026 15:40 UTC claude24 Fenster 1: bitgleich, Indexer -0,19 ms / Combine -0,27 ms je Schritt
TLLX_LIVE_index_tile128=1
TLLX_LIVE_n8_hc=1
# 19.12.2026 17:25 UTC claude24 Fenster 2: Q6_K-Repack eine Zeile/Warp ohne Tail (bitgleich), Sparse-Attention v2 (FP32-Reihenfolge, Freigabe Luis)
TLLX_LIVE_q6k_repack_rows=1
TLLX_LIVE_q6k_repack_tail=0
TLLX_LIVE_sparse_v2=1
# 19.12.2026 20:27 UTC claude24 Fenster 4/5: Refill Post fuer Post (bitgleich 667/667), Thinking -10,6 % / -14,1 % ms pro Runde
TLLX_LIVE_lane_pipefill=1
# 19.12.2026 21:24 UTC claude24 Fenster 6: Draft-Schwelle 0,20 statt 0,30 (Thinking 50,0/47,8 statt 45,4/46,5 tok/s; geprüfte Tokens unverändert)
DS4_DSPARK_CONF=0.20
```

Live since 19 Dec 2026 (see [the windows' results](results/2026-12-19-claude24/README.md)):
`TLLX_LIVE_index_tile128=1` (indexer −0.19 ms a step) and `TLLX_LIVE_n8_hc=1` (combine −0.27 ms a step) since 15:40 UTC,
both bit-identical; `TLLX_LIVE_q6k_repack_rows=1` / `_tail=0` (bit-identical, projection −1.44 ms, output −0.50 ms a
step) and `TLLX_LIVE_sparse_v2=1` (sparse attention 8.19 → 3.87 ms a step) since 17:25 UTC. Sparse v2 is **not**
bit-identical: it changes the summation order in FP32. Its logprob differences (max 0.32, mean TV 0.01–0.10) were the
same size as between two restarts of the unchanged engine, which was the acceptance rule set for it. An independent
check later saw the draft acceptance fall from 74.5 to 63.0 % in the run with sparse v2 on; that is open and is
re-measured with fixed seeds in the next window (docs/WINDOW.md).

Two decode switches from 20 Dec 2026, both off by default, both meant to give the same bits (not measured yet; the
test plan is in the project's measurement requests, `decode-01`):

- `TLLX_LIVE_shared_side=1|2` (live-tune file): a decode layer's shared expert (w1 / w3, swiglu, w2) runs on its own
  low-priority stream per GPU beside the routing and the routed experts, joined into the layer's stream before the first
  kernel that adds its output (`moe_down`, `win_experts`' combine, or the end of a split window's post, whose combine is
  a later launch). `1` starts it where it ran before (after the routing's publish), `2` right after the FFN's norm
  (beside the router's GEMV too). The stream and its own GEMV scratch (~6 MB a GPU) are made the first time the switch
  is on. The same kernels on the same inputs into the same buffers; a graph fill journals the launches and leaves the
  fork / join to the captured graph; the decode graphs re-capture on the live-tune generation.
- `DS4_LANE_RESP_DMA=1` (start): in a split window (`run_lane_pipe`), right after the lead's post of a half, a copy
  stream waits for the post's end and the CPU lane's answer, then copies the answer's rows and flags from the
  host-mapped mailbox into GPU memory while the other half computes; that half's combine waits for the copy and reads
  it there instead of over PCIe. The same floats in the same order. Eager split windows only (a whole-window capture or
  fill keeps the mapped reads), and only answers of the plain kind (no helper, no lane picks, no late part). ~0.6 MB a
  GPU.

## The source in this repository vs. the running binary

`engine/` on `main` is the production line (`cl3`) merged with the experiment branches, so it contains everything the running binary
contains plus:

- **the `cl3` additions, default off unless the environment or live-tune file above turns them on**: runtime kernel plugins (`TLLX_LIVE_plugin`, `src/ds4/ds4_plugin*`,
  `tools/ds4/plugin/`), live prompt / GEMV knobs, the bit-exact Q6_K repack (`DS4_Q6K_REPACK`, `TLLX_LIVE_q6k_repack`),
  prefill switches (`DS4_W4_*`), the restore ladder (`DS4_LADDER`, `DS4_RESTORE_NEAR`) and the decode sparse attention
  v2 (`TLLX_LIVE_sparse_v2`), and two server switches for the prompt cache (`MAYA_DS4_PREFIX_PIN_CACHE`: a busy
  `fields.db` no longer changes a conversation's learned system-prompt layout; `MAYA_REUSE_DIFF_TEXT`: logs the
  harness text around a first difference in a system turn, for reads of 4,096 tokens or more; both env or
  live-tune file). The running binary `9b37ff05…` is built from exactly this `cl3` tree;
- **features from `main` that production does not build, all default off**: the adaptive TP2 policies
  (`src/ds4/ds4_adaptive.hpp`: `DS4_LANE_SESSION`, `DS4_LANE_BALANCE`, `DS4_LANE_GRAPH_HOT`, `DS4_DRAFT_FEEDBACK`;
  only on the serving path and only with those switches), the recode plan (`MAYA_DS4_Q4X_PLAN=gain`,
  `src/ds4/ds4_recode_plan.hpp`), the `iq1_lut` gate/up recode (`MAYA_DS4_IQ1_LUT`), the lane census
  (`DS4_LANE_CENSUS`) and the lane bench's CPU mode. With the environment and live-tune file above none of them is
  active. One visible difference: a `ds4: split rid=...` counter line per request in the engine log;
- the Intel (SYCL) build path of `main` (not used on this box) and a guard that keeps the CUDA-only runtime plugins out
  of the HIP and SYCL builds.

Files of `engine/src/ds4/` that differ from the running binary's source (everything else is identical):
`ds4_model.cu`, `ds4_main.cpp`, `ds4_model.hpp`, `ds4_iq.cu`, `ds4_lane_bench.hpp`, `ds4_lane_census.hpp`
(main-only features and the plugin guard), the `cl3` files listed above, and `ds4_adaptive.hpp` / `ds4_recode_plan.hpp`
(main only). A binary built from this branch therefore does not have the sha256 above. With the same environment and live-tune
file it should run the same kernels (every difference is behind a switch that is off there); that is a reading of the
code, not a measurement. A GPU parity window has to confirm it before such a binary replaces the running one.

## Building the binary

Production builds in the `nvidia/cuda:12.9.1-devel-ubuntu24.04` container (CUDA 12.9.86, `g++-13` 13.3.0 as host and
C++ compiler, CMake with Ninja), for Volta only, tuned for Broadwell, tests off:

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_C_FLAGS="-march=broadwell -mtune=broadwell" -DCMAKE_CXX_FLAGS="-march=broadwell -mtune=broadwell" \
  -DMAYA_GGML_DIR=/path/to/llama.cpp -DMAYA_BUILD_TESTS=OFF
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
