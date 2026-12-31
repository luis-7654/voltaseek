# Production configuration

**Dec 31** · [W145](data/2026-12-31-w145/) used eight slots only for isolated tests. Production expects three slots across the engine, bridge, health check and backend.

**Dec 31** · [W143–W144](data/2026-12-31-w143-w144/) used Wave 19.1 (`b2d8131`) as the production reference, three slots, 150 W per GPU, `DS4_ENGRAM_CACHE_MB=0` and `MAYA_DS4_Q4X_GB=8`. The detailed snapshot below is historical.

## December 27 snapshot

What the production box runs, read on **27 December 2026**. The build is `d64bc02`, live since 26 December, 15:03 UTC, and how to build the engine binary. Keys,
tokens and other secrets are left out on purpose. Update this file with every production change.

## Box

| | |
|---|---|
| Server | HPE DL380 Gen9, 2 × Xeon E5-2680 v4 (Broadwell, 14 cores / 28 threads each), 160 GB DDR4-2133, 2 NUMA nodes (node 0: CPUs 0-13, 28-41; node 1: 14-27, 42-55) |
| GPUs | 2 × Tesla V100-PCIE-16GB, driver 580.178.04, ECC off (GPU 0 on PCIe 3.0 x8, GPU 1 on PCIe 3.0 x16) |
| GPU power limit | **250 W** each (the default limit) |
| HBM2 clock | **1053 MHz** on both cards (raised from the stock 877 MHz by a boot-time helper on the host since 28 Nov 2026; `nvidia-smi` still reports 877 MHz as the maximum and applications clock, the current memory clock reads 1053 MHz) |
| CPU governor | **`schedutil` on all 56 CPUs since 19 Dec 2026, 14:05 UTC** (C-states kept enabled for idle power). |
| Persistent host sysctls | `/etc/sysctl.d/99-voltaseek-tuning.conf`: `kernel.numa_balancing = 0` and `vm.compaction_proactiveness = 0` (eliminates AutoNUMA hint faults and `kcompactd` compaction stalls at zero idle wattage). |

## Engine container

| | |
|---|---|
| Image | `tllx-ds4-bridge:wave14fix-d64bc02da86b`, image ID `sha256:340f23e7885b9c656b75b10880b7f721005195319c0d865c6a5578950174a014` |
| Binary | `/opt/maya/build/maya-ds4`, SHA256 `9d15ab36e3abf9188bd160c4a45810d0c7a8b556499f4a46f0943c4032285a6c`, build ID `ee53614-sf3` |
| Source | [d64bc02](https://github.com/luis-7654/voltaseek/commit/d64bc02), built by the [`prod-sm70` workflow](https://github.com/luis-7654/voltaseek/actions/runs/51962451529) |
| Concurrent slots | Three in the engine, bridge, readiness check, backend and Console worker. The launch file is mounted read-only. |
| Container cpuset | `0-12,14-26,28-35,42-49` (42 logical CPUs) |
| CPU lane | 38 threads (`--cpu-threads 38`) over `MAYA_DS4_CPU_LANE_CPUS` (both sockets, SMT pairs), `MAYA_DS4_CPU_LANE=smt` |
| Command line | `maya-ds4 --serve --pack /data/UD-IQ1_M/maya-ds4 --gpus 0,1 --tp 2 --cpu-threads 38 --mmap-experts off --dspark on --dspark-conf 0.30 --vision on --max-context 262144 --parallel 3 --serve --layer-split auto --profile-readonly --reserve-mib 256` (started by the image's `serve.py`). Without `--no-expert-cache` since 21 Dec, 23:16 UTC. |
| CPU priority | `cpu_shares: 262144` in Compose since 21 Dec, 22:24 UTC. The other containers keep the default weight. |
| Expert pages | The least used experts lie in the slow memory range, physical 66–82 GB on node 0 and 146–162 GB on node 1. [Why and how](data/2026-12-21-expert-exchange/#the-slow-part-of-the-memory). Repeat after every restart of the host. |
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
DS4_DRAFT_VRAM=69,50,23
DS4_DSPARK_CHAIN=0
DS4_DSPARK_CONF=0.30
DS4_DSPARK_SAMPLE=1
DS4_EG_LATE0=1
DS4_EG_PRIO=1
DS4_EG_TP2=1
DS4_ENGRAM_CACHE_MB=10240
DS4_ENGRAM_HINT=1
DS4_ENGRAM_PREFETCH=1
DS4_ENGRAM_PREFETCH_CHUNKS=-1
DS4_ENGRAM_THREADS=16
DS4_FLOW_COPY_DMA=0
DS4_FLOW_CPU_MAX_ROWS=14000
DS4_FLOW_CPU_MAX_TOKS=10
DS4_FLOW_LM_CHUNKS=0
DS4_FLOW_STATS=1
DS4_FLOW_TP=1
DS4_HC_FP16=1
DS4_HEAD_COLS=16
DS4_HEAD_SHARES=off
DS4_LANE_PIPE=1
DS4_LANE_RESP_DMA=1
DS4_LIVE_TUNE=/data/UD-IQ1_M/maya-ds4/slots/live_tune.env
DS4_LOAD_PERMIT=/ram/permit
DS4_LOOKUP_COLD_RATIO=4.0
DS4_LOOKUP_EXTEND=1
DS4_LOOKUP_PER_SLOT=1
DS4_LOOKUP_STATS=1
DS4_MARKOV_Q8=1
DS4_PLACE_COST_W=1
DS4_PROMPT_KEEP_MIN=6
DS4_PROMPT_PICK_LEN=256
DS4_PROMPT_ROUTE_PRIOR=0.25
DS4_PROMPT_SINGLETON_TOKS=0
DS4_PROMPT_SKIP_LIGHT=0
DS4_PROMPT_TOPK=4
DS4_PROMPT_TOPK_FROM=2
DS4_PROMPT_TOPK_TO=19
DS4_PUB_FOLD=1
DS4_Q6K_REPACK=1
DS4_RAM_MARGIN_GB=3
DS4_REQS_NUMA=1
DS4_RESPS_NUMA=1
DS4_REUSE_CHECK=1
DS4_RING_MB=26,392
DS4_ROUTE_FUSE=2
DS4_ROUTE_PRIOR=0.25
DS4_ROUTER_BF16=2
DS4_ROUTER_CHECK=1
DS4_ROUTE_WARP=1
DS4_SESSION_SWAP=1
DS4_SESSION_SWAP_BURST=4
DS4_SESSION_SWAP_DECAY=0.88
DS4_SESSION_SWAP_INFLIGHT=2
DS4_SESSION_SWAP_MS=40
DS4_SESSION_SWAP_PREFILL=1
DS4_SESSION_SWAP_RATIO=1.30
DS4_SOLO_STATS=1
DS4_SPARSE_V2_SPLITS=16
DS4_SPEC_Q=0.98
DS4_STREAM_WIN=0
DS4_TP_SHARES=4,5:5,4:5,4:4,5:5,4:5,4:4,5:5,4:4,5:5,4:5,4:4,5:5,4:5,4:4,5:5,4:4,5:5,4:5,4:4,5:5,4:5,4:4,5:5,4:4,5:5,4:5,4:4,5:5,4:5,4:4,5:5,4:4,5:5,4:5,4:4,5:5,4:5,4:4,5:5,4
DS4_W4_LANE_MEMBER=1
DS4_X_EARLY=0
DS4_XW_CHECK=0
DS4_YOCO_MIN=256
MAYA_DS4_ARENA_THP=0
MAYA_DS4_CHUNK_CPU_MAX=160
MAYA_DS4_CPU_LANE_CPUS=0,14,1,15,2,16,3,17,4,18,5,19,6,20,7,21,8,22,9,23,10,24,11,25,12,26,28,42,29,43,30,44,31,45,32,46,33,47,34,48,35,49,36,50,37,51,38,52,39,53,40,54
MAYA_DS4_CPU_LANE=smt
MAYA_DS4_DRAFT_COST=1
MAYA_DS4_DRAFT_SPREAD=1
MAYA_DS4_DSPARK_CUM=0.35
MAYA_DS4_DSPARK_FULL=1
MAYA_DS4_EG_RANDOM=1
MAYA_DS4_EXPERT_PROFILE=/data/UD-IQ1_M/maya-ds4/slots/expert-profile.bin
MAYA_DS4_FLOW_DOWN_PART=1
MAYA_DS4_FLY_MIN_P=0.02
MAYA_DS4_FLY_NO_REPEAT=1
MAYA_DS4_FLY_TOPK=8
MAYA_DS4_FLY_WINDOW=1
MAYA_DS4_GPU_NEAR=7
MAYA_DS4_GRAPHS=0
MAYA_DS4_GRAPHS_WINS=8
MAYA_DS4_IQ1_LUT=1
MAYA_DS4_IQ1_PF=1
MAYA_DS4_IQ2_FAST=1
MAYA_DS4_IQ2_SELECTIVE=1
MAYA_DS4_IQ_REPACK=1
MAYA_DS4_LANE_LPT=1
MAYA_DS4_LANE_PIPE_GRAPHS=0
MAYA_DS4_LANE_WAVE=1
MAYA_DS4_LANE_XQ=1
MAYA_DS4_MULTI_STATS=1
MAYA_DS4_POOL_FETCH=1
MAYA_DS4_PREFILL_CHUNK=8704
MAYA_DS4_PREFIX_EPOCH=ds4-1214-UD-IQ1_M-sf3-ee53614-v1
MAYA_DS4_PREFIX_KEEP=32
MAYA_DS4_PREFIX_LEARNING_DIR=/data/UD-IQ1_M/maya-ds4/slots/learned-fields-v1
MAYA_DS4_PREFIX_TIERS=1
MAYA_DS4_PROMPT_PICK=length:256
MAYA_DS4_PROMPT_SKIP=2
MAYA_DS4_Q4X_GB=0
MAYA_DS4_Q4X_HITS=2
MAYA_DS4_Q4X_MODE=both
MAYA_DS4_Q4X_PLAN=gain
MAYA_DS4_Q4X_PRELOAD=0
MAYA_DS4_Q8_REPACK=1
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
MAYA_DS4_SLOT_RAM_GB=3
MAYA_DS4_SLOT_RATES=1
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
MAYA_VRAM_LATE_MB=64
TLLX_BRIDGE_FAULT_RECOVER_S=30
TLLX_BRIDGE_SLOTS=3
TLLX_PREWARM=1
```

### Live-tune file

`DS4_LIVE_TUNE` is read between requests. These are its active entries on
27 December. The [Q6_K_R comparison](data/2026-12-21-q6k-production/) used FLy 0 for
the greedy response checks and the production value of 1 for timing.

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
TLLX_LIVE_index_tile128=1
TLLX_LIVE_n8_hc=1
TLLX_LIVE_q6k_repack_rows=1
TLLX_LIVE_q6k_repack_tail=0
TLLX_LIVE_lane_pipefill=1
DS4_DSPARK_CONF=0.20
MAYA_DS4_PREFIX_PIN_CACHE=1
MAYA_REUSE_DIFF_TEXT=1
DS4_W4_RING_VAR=1
DS4_W4_TAIL_RING=1
DS4_W4_LANE_SIDE=1
DS4_W4_BOUNDS_EV=1
DS4_W4_SUM_ROWS=1
DS4_VA_MB=256
DS4_PF_CACHE=512
DS4_PF_RECENT=0.7
DS4_EG_LATE_TP1CH=1
DS4_PP_LASTPICK_SKIP=1
DS4_V7_WSYNC=1
DS4_FLOW_X_ROWS=1
TLLX_LIVE_multi_graphs=0
DS4_W4_SPLIT=1
DS4_W4_SPLIT_CCL=1
TLLX_LIVE_host_timing=0
MAYA_DS4_DRAFT_FAIR=1
TLLX_LIVE_multi_finish=1
TLLX_LIVE_multi_pipe=1
TLLX_LIVE_multi_pipe_attn=1
TLLX_LIVE_multi_balance=1
MAYA_DS4_Q6K_X_PLANES=1
MAYA_DS4_Q6K_F16_WARP=1
MAYA_DS4_Q6K_QB8=1
MAYA_DS4_QB_REUSE=1
MAYA_DS4_MULTI_KV=1
MAYA_DS4_MULTI_KV_SIDE=1
MAYA_DS4_MULTI_MOE_POST=1
MAYA_DS4_EG_HINT_DECODE=1
MAYA_DS4_PROMPT_SPARSE_ROWS=1
MAYA_DS4_VERIFY_PREFIX=1
MAYA_DS4_SOLO_COPY=1
TLLX_LIVE_skip_auto=60
TLLX_LIVE_skip_join=1
TLLX_LIVE_skip_size=1
MAYA_DS4_VERIFY_CONF=1
TLLX_LIVE_room_cache=1
TLLX_LIVE_solo_eager=1
TLLX_LIVE_q8k_fast=1
DS4_AR_POST=1
DS4_KV_ONE=1
DS4_FIN_FOLD=1
TLLX_LIVE_q6r_stage=1
TLLX_LIVE_q6r_v5=2
TLLX_LIVE_direct_ring=1
TLLX_LIVE_fly_gpu=1
TLLX_LIVE_sparse_v2=4
TLLX_LIVE_v2_splits=16
TLLX_LIVE_ahead_off=1
TLLX_LIVE_launch_free=1
DS4_PP_AR2=2
TLLX_LIVE_pp_router_blas=2
TLLX_LIVE_pp_sparse_fp16=1
MAYA_DS4_NUMA_HQ=1
TLLX_LIVE_rows_few=1
DS4_EG_JOINT=1
TLLX_LIVE_q8r_rows=1
TLLX_LIVE_n8_pair=1
TLLX_LIVE_n8_sign=1
TLLX_LIVE_moe_skinny=3
TLLX_LIVE_iq_act_copy=1
TLLX_LIVE_iq2_one=1
TLLX_LIVE_iq1_one=1
TLLX_LIVE_iq1_fast8=1
TLLX_LIVE_hc_msn=2
DS4_LOOKUP_THINK=0
TLLX_LIVE_one_stream=2
TLLX_LIVE_shared_side=1
TLLX_LIVE_lane_tail=1
TLLX_LIVE_smt_sched=1
TLLX_LIVE_combine_vec=1
TLLX_LIVE_mk_sample=1
TLLX_LIVE_router_fast=3
TLLX_LIVE_iq_dn_pass=0
TLLX_LIVE_iq_ne2_cap=0
TLLX_LIVE_iq_act_planar=0
TLLX_LIVE_cpu_numa_fast=0
TLLX_LIVE_pub_fp16=0
TLLX_LIVE_lane_small=0,0,2
TLLX_LIVE_read_spin=0
TLLX_LIVE_rows_wide=0
DS4_AR_SLAB2=0
TLLX_LIVE_pipe_min_t=-2
TLLX_LIVE_tp_balance=21
TLLX_LIVE_q6r_wide=1
TLLX_LIVE_kv_pack=1
TLLX_LIVE_index_v7=2
TLLX_LIVE_iq_gu_pass=1
TLLX_LIVE_dhand_f16=0
TLLX_LIVE_verify_nosync=1
TLLX_LIVE_ar2_one=4
TLLX_LIVE_mk_dp4a=1
TLLX_LIVE_draft_lazy_tp=1
TLLX_LIVE_local_tap=1
TLLX_LIVE_lane_steal=4
TLLX_LIVE_reader_free=1
TLLX_LIVE_ar2_backoff=1
TLLX_LIVE_wait_hw=1
TLLX_LIVE_resp_inline_dma=1
TLLX_LIVE_route_solo_fuse=1
TLLX_LIVE_lane_sum=2
TLLX_LIVE_eg_early=4
TLLX_LIVE_v7_h2=1
TLLX_LIVE_iq_lean=1
TLLX_LIVE_combine_fp16=0
DS4_FAT_ROWS=128
DS4_ATTN_W16=1
DS4_INDEX_W16=1
DS4_PP_AR_POST=1
TLLX_LIVE_pp_dec=1
TLLX_LIVE_pp_lane_sum=1
TLLX_LIVE_iq1_fast=1
TLLX_LIVE_pub_fold=2
TLLX_LIVE_hc_q8k=1
DS4_PP_PROF=0
TLLX_LIVE_gpu_trace=0
MAYA_DS4_FLY_WINDOW=1
```

The eight entries before `MAYA_DS4_SOLO_COPY` select [configuration C](data/2026-12-21-verify-prefix/).
`MAYA_DS4_SOLO_COPY=1` copies unchanged text in solo requests outside of reasoning.
DSpark draws a full block. During shared decode the engine adapts how much
of each block to verify. Solo keeps the original width. Bridge preflight
reuse and the extra switches in D stay off. Restore the earlier live settings
between request groups to disable these eight.

`MAYA_DS4_VERIFY_CONF=1` checks the proposals of two and three users only as far
as the drafter's confidence [pays for a row](data/2026-12-22-conf-verify/). The
three `skip` entries are on since 22 December, 05:05 UTC, on the owner's word.
They bring the answers [closer to exact routing](data/2026-12-22-routing-loss/)
for rounds that take 2 to 4 % longer. Removing the lines turns them off
without a restart.

After the [Dec 21 comparison](data/2026-12-21-q6k-production/), production runs with both Q6_K_R switches enabled.
Set either live key to `0` to restore its original path. Full DSpark and the cache identity are unchanged.

The later entries came with the waves of 23 to 26 December ([history](HISTORY.md)). Removing a line turns it off without
a restart. Most give the same bits as before. These do not:

- `TLLX_LIVE_sparse_v2=4` and `TLLX_LIVE_pp_sparse_fp16=1` compute the sparse attention in FP16, in decode and in prompts.
- `DS4_PP_AR2=2` rounds the prompt's all-reduce to FP16. It reads long prompts about 14 % faster.
- `DS4_W4_SPLIT=1` splits the tail of a prompt, `TLLX_LIVE_tp_balance=21` moves FP16 rounding between the cards.

Off on purpose since 26 December: `TLLX_LIVE_combine_fp16`, `TLLX_LIVE_dhand_f16` and `DS4_LOOKUP_THINK`.
`TLLX_LIVE_index_v7` stays on 2. [Mode 3](BUGS.md) is repaired (B11), but brought no speed in `w135`.

`TLLX_LIVE_one_stream=2`, `room_cache` and `solo_eager` came on [22 December](data/2026-12-22-v100-decode/). The CUDA graphs
are off, so going back to graph replay needs a restart.

**VRAM is tight:** 103 MiB were free on GPU 0 and 129 MiB on GPU 1 on 27 December. The way back is the image
`tllx-ds4-bridge:wave14fix-79cd294e345b` with the Compose, launch, lifecycle and live-tune files in
`/root/ds4-backup-261226-d64bc02`.

**Before a restart** after long uptime, expert exchanges may have moved more than `DS4_COPY_REFILL_MB` out of RAM. The
engine then refuses to start ([B13](BUGS.md)). Since 27 December, 00:08 UTC production starts from an `expert-profile.bin` that puts
the experts missing in RAM on the GPUs. The profile has to be made again before the next restart.

Live since 19 Dec 2026 (see [the windows' results](results/2026-12-19-claude24/README.md)):
`TLLX_LIVE_index_tile128=1` (indexer −0.19 ms a step) and `TLLX_LIVE_n8_hc=1` (combine −0.27 ms a step) since 15:40 UTC,
both bit-identical; `TLLX_LIVE_q6k_repack_rows=1` / `_tail=0` (bit-identical, projection −1.44 ms, output −0.50 ms a
step) and `TLLX_LIVE_sparse_v2=1` (sparse attention 8.19 → 3.87 ms a step) since 17:25 UTC. Sparse v2 is **not**
bit-identical: it changes the summation order in FP32. Its logprob differences (max 0.32, mean TV 0.01–0.10) were the
same size as between two restarts of the unchanged engine, which was the acceptance rule set for it. An independent
check later saw the draft acceptance fall from 74.5 to 63.0 % in the run with sparse v2 on; that is open and is
re-measured with fixed seeds in the next window (docs/WINDOW.md). Production has moved on to mode 4 since then.

The shared expert runs with mode 1. The response DMA is on.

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

## Source and deployment

The production binary came from the commit above. The source files
left in the parent image can be older. Compare the running executable's SHA256
to the artifact before benchmarking. Keep the existing slot volume and expert
profile. The three-slot boot moves 61 expert slots per GPU out of VRAM compared
with the two-slot control. See the [measurements and parity limits](data/2026-12-20-slots/README.md).
The independent solo graph admission experiment is outside the production binary.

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
