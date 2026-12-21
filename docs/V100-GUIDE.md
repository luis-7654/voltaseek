# V100 guide: what the GV100 does with this workload

How to get the DeepSeek-V4.1-Flash decode onto two Tesla V100-PCIE-16GB (GV100, sm_70) without P2P, with the HBM clock at 1053 MHz. This is not a CUDA textbook. Every statement is tied to a kernel in `engine/src/ds4`, to a number in [BENCHMARKS.md](BENCHMARKS.md) or to a cited source.

Status of statements: **[measured]** by a source, **[derived]** computed from measured values, **[assumed]** not verified, **[unmeasured]** estimate. All millisecond figures are gross scenarios on the sync scale of the GPU step trace (6 warm replays, Dec 19: sync 58 ms, attention 25.7, VRAM experts 12.2, routing 5.8, combine 5.5, TP all-reduce 4.3, CPU-lane wait 2.1, residual 1.3). They overlap and must not be added. Nothing here was run on the production GPUs. The instruction counts come from `cuobjdump -sass` on the live build's object file, with no GPU involved.

Sources: **[WP]** NVIDIA, *Tesla V100 GPU Architecture*, WP-08608-001_v1.1 · **[Jia]** Jia et al., *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking*, arXiv:1804.06826 (PCIe V100, 1380 MHz) · **[lxe]** third-party pages in `github.com/lxe/inference-optimization/techniques` about another V100 engine for the same model (SXM2, 8 GPUs, different quant formats; context only) · **[SASS]** static analysis described above.

## 1. The chip

| Item | GV100 / our V100-PCIE | Source |
|---|---|---|
| SMs, clock | 80 SMs (full chip 84), 1380 MHz boost on the PCIe card | [WP] |
| SM layout | 4 processing blocks, each 16 FP32 + 16 INT32 + 8 FP64 + **2 tensor cores**, one warp scheduler with **one dispatch unit**, 64 KB registers. Warp *w* sits on scheduler *w* mod 4. At least 128 threads per SM are needed to use all four. | [WP], [Jia] §2.2 |
| FP32 / INT32 | separate pipes, concurrent at full rate; dependent FFMA/IADD3 latency 4 cycles | [WP], [Jia] §4.1 |
| Peaks (1380 MHz) | FP32 14.1 TFLOPS (cuBLAS 14.0), tensor FP16/FP32-acc 113 TFLOPS (cuBLAS **83**), FP64 7.1 | [derived], [Jia] Tab. 5.3 |
| Tensor core | 8 per SM, 64 FMA/clock each. `mma.sync.m8n8k4` = four independent 8×8×4 products (one per quad-pair: lanes 0–3 with 16–19, 4–7 with 20–23, …), 1024 FMA per warp instruction = 8 cycles on one block's two tensor cores. Per lane: A 4×FP16, B 4×FP16, C/D 8×FP32. No INT8, BF16, TF32, FP8. | [Jia] §4.3, [lxe] |
| m8n8k4 accumulator map | lane L, register e: row `8q + (L&1) + 2((e>>1)&1) + 4h`, column `2((L>>1)&1) + (e&1) + 4(e>>2)`, `q=(L>>2)&3`, `h=L>>4` | [lxe] probe kernel |
| DP4A | `IDP.4A.S8.S8` in every Q6_K and IQ kernel. Rate on sm_70 **[assumed]** 64 lane-ops/clock/SM (INT pipe). Check with a microbenchmark before relying on it. | [SASS] |
| Registers | 64 K × 32-bit per SM, ≤255 per thread, two 64-bit banks (bank = index mod 2), reuse cache | [WP], [Jia] §3.5 |
| Occupancy | 2048 threads, 64 warps, **32 blocks**, 96 KB shared per SM. 256-thread blocks: ≤40 regs → 6 blocks, ≤48 → 5, ≤64 → 4, ≤80 → **3**, ≤96 → 2. | [WP] Tab. 2, [derived] |
| L1 / shared | 128 KB combined, up to 96 KB shared. L1 hit **28 cycles**, 32-B sector, ~109 B/clock/SM load throughput. Shared: 32 banks × 4 B, **19 cycles**, 12,080 GiB/s chip-wide. | [Jia] §3.1, §3.6 |
| L2 | **6 MB**, 16-way, 64-B line, **~193 cycles**, 2155 GB/s. **No persistence/set-aside on sm_70.** | [Jia] §3.2 |
| HBM2 | 4 stacks, **4096-bit**, 8 controllers × 512 bit. 877 MHz → 898 GB/s, **1053 MHz → 1078 GB/s**. Measured read 851 → 1008–1024 GB/s on our box (own bandwidth test, Nov 28; not in this repo). 32-B sector access. | [WP], [Jia] |
| Latency | HBM (L2 miss, TLB hit) **~375 cycles** (~270 ns); first access with TLB miss 1029 cycles. L1 TLB 2-MiB pages, 32 MiB coverage; L2 TLB ~8 GiB coverage (our 15.4 GB per GPU is larger, effect **[unmeasured]**). | [Jia] §3.7–3.8 |
| ECC | SECDED as sideband on V100: **no bandwidth and no capacity penalty**. Switching ECC off buys nothing and removes the only error detection at 1053 MHz. | [WP] |
| Thread scheduling | Independent thread scheduling: per-thread PC, warp intrinsics need masks, spin-waits on flags are legal | [WP] |
| Copies | Host↔device 12.2 / 12.9 GB/s on x16 Gen3, PCIe peer latency 7.2 µs. x8 Gen3 ≈ 6.5 GB/s **[derived]**. | [Jia] §5.1 |

Our box (read-only `nvidia-smi`, Dec 19): GPU0 Gen3 **x8** (slot limit), GPU1 Gen3 **x16**, topology `SYS`, `nvidia-smi topo -p2p r|w` reports **TNS** (topology not supported). The driver refuses P2P, it is not just unused.

Two consequences for everything below:

1. **One issue slot per block per clock.** An SM issues at most 4 warp instructions = 128 lane-instructions per clock, of which the INT pipe takes at most half. A kernel needing more than ~1.5–2 INT instructions per weight is issue-bound, not HBM-bound (section 2).
2. **Latency is long against our kernel run times.** An empty kernel in a CUDA graph costs ~0.8 µs and a dependent L2 access ~270 cycles [lxe]. Kernels shorter than ~10 µs are latency chains, not bandwidth problems.

## 2. Roofline at 877 and 1053 MHz

| | 877 MHz (stock) | 1053 MHz (live) |
|---|---:|---:|
| HBM peak (4096 bit × 2 × f) | 898 GB/s | **1078 GB/s** |
| Measured read | 851 GB/s | **1008–1024 GB/s** |
| Bytes per SM clock (measured) | 7.7 | 9.1 |
| Ridge FP32 (peak / measured BW) | 15.7 / 16.6 FLOP/B | **13.1 / 14.0** |
| Ridge tensor | 126 / 133 | **105 / 112** |
| Ridge DP4A **[assumed]** | 63 / 66 | **52 / 56** |

The ridge moves left by 1/1.2 = −16.7 %. Anything that sat just below the ridge at 877 MHz can sit above it now and gains nothing from the extra bandwidth.

**Instruction budget per weight** is the ridge that matters for our GEMVs. At 1008 GB/s the HBM delivers 9.1 B/clock/SM; per weight the kernel may issue at most:

| Format | bits/weight | weights/clock/SM supplied (877 → 1053) | INT budget | total issue budget |
|---|---:|---:|---:|---:|
| IQ1_M | 1.75 | 35 → 42 | 1.82 → **1.53** | 3.63 → 3.07 |
| IQ2_XXS | 2.06 | 30 → 35 | 2.14 → **1.81** | 4.28 → 3.61 |
| Q6_K | 6.56 | 9.4 → 11.1 | 6.81 → 5.75 | 13.6 → 11.5 |

Static counts from the live build ([SASS], smallest loop containing `IDP.4A`, 64 weights per thread and iteration):

| Kernel | instr/weight | INT pipe | share of 1053-MHz HBM rate the INT pipe allows | ceiling |
|---|---:|---:|---:|---:|
| `gate_up_kernel` IQ1_M, NE=1 / 4 / 8 | 3.9 / 6.5 / 10.0 | 2.42 / 4.17 / 6.39 | 63 / 37 / 24 % | 635 / 370 / 240 GB/s |
| `gate_up_kernel` IQ2_XXS, NE=1 / 4 / 8 | 4.2 / 6.3 / 9.0 | 2.42 / 3.78 / 5.39 | 75 / 48 / 34 % | 755 / 485 / 340 GB/s |
| `mv_rows_kernel` Q6_K, 1 / 3 columns | 6.1 / 7.5 | 3.33 / 4.17 | > 100 % | > 1 TB/s |

Reading it:

- **The VRAM-expert kernels are INT-issue-bound.** The ceilings are in GB/s and depend on the **SM clock**, not the HBM clock. About 3 GB of expert weights per step and GPU (**[unmeasured]**, ±40 %) in 12.2 ms is ~250 GB/s, inside the 240–635 GB/s band. This is why the HBM overclock bought only ~4 % decode (Nov 28 measurement, Qwen, not DeepSeek).
- The decode itself costs ~1.8 INT instructions per weight, every extra row in a group ~0.6 INT (0.85 total).
- **The Q6_K GEMV is not instruction-bound but load-bound** (section 3.1). Neither is HBM-bound.
- **Nothing in the decode step is HBM-bound today.** Streaming all weights once per step costs ~9.5 GB per GPU ≈ 10 ms at 1008 GB/s × 0.9 (**[unmeasured]**; Q6_K 4.46 GB, experts ~3 GB, router/Engram/head ~2 GB; [CEILING.md](CEILING.md) counts ~7.4 GB and ~7 ms). The GPU part of the step is ~58 ms in the sync window. The overclock only starts to pay once kernels exceed ~60 % of the stock peak.
- **250 W and clocks.** INT-bound kernels scale linearly with the SM clock. At a 125 W cap the SM clock fell to ~1.05 GHz (SW power cap 44 % of the time, Nov 2026); at 250 W a vLLM run held 1380 MHz at 166–175 W average. Power under the DeepSeek decode is **[unmeasured]**, see section 5.
- **Tiling.** For these kernels tiling is not the lever. Reduce instructions per weight and match NE/NC to the real group size. Register counts of `gate_up_kernel` IQ1_M: NE=1 43, NE=4 64, NE=8 73, NE=16 92 → 5 / 4 / 3 / 2 resident blocks.

## 3. Guide per section

### 3.1 Attention (25.7 ms, 44 %)

Two cost blocks, neither limited by HBM bandwidth.

1. **Q6_K projections** (Q-A+KV, Q-B, O-A, O-B): 4.46 GB per step. At the ~300 GB/s assumed in the attention analysis that is **14.9 ms (58 % of attention, [assumed])**. The only measurement behind it is an engine comment: 210 GB/s at four columns, 1.4–1.8× faster with two rows per warp. In the live build **[SASS]** each lane reads a 32-weight sub-block with **18 scalar 4-byte generic loads** (`LD.E`, not `LDG`), plus scales, block scale and activation loads: **53–65 load instructions per 64 weights**. The 210-byte block is only 2-byte aligned, so the 32 `ql` and 32 `qh` bytes come as 9 aligned words each, and every lane of a warp request lands in another 32-B sector (~16 `ql` / 8 `qh` sectors per instruction, **[derived]** from the `64·hf + 32·(qt&1)` addressing). [lxe] measured the same pattern on a V100: row-major layout with 32 cache lines per warp load **70–115 GB/s against 750 GB/s** warp-interleaved. A static estimate of the LSU limit for our kernel is 0.5–0.75 TB/s (**[derived]**, rough), which explains only part of a 300 GB/s figure; the rest is launch, ramp and tail (Q-A+KV: 112 blocks on 80 SMs, 70 % fill).
2. **Small kernels.** About 25 kernels per half-block (**[derived]** from the call plan in the attention analysis), ~2000 per step and rank. At ~5–6 µs per small kernel that is **10–12 ms** (**[derived]** as 25.7 ms minus ~14 ms for the large GEMVs; **[unmeasured]**). The small `gap` value (0.6 ms) is consistent with it: the cost sits inside the kernels, not between them.

| # | Action | Reason | ms | Effort | Bit-exact |
|---|---|---|---|---|---|
| A1 | Repack Q6_K at load: 16-B aligned, one contiguous block per warp load (warp-interleaved), `ql`/`qh`/scales/`d` as separate planes, one `LDG.128` instead of 18 `LD.E` | ~6× fewer load instructions, far fewer sectors per request, no generic `LD` | **−1…−4** | medium | yes |
| A2 | Q-B has K=1280 = 40 sub-blocks: the second warp iteration uses 8 of 32 lanes (62 % fill). Use 8 lanes per row, 4 rows per warp | lane utilisation, 3 instead of 5 shuffle stages | −0.3…−1.2 | small–medium | lane mapping must be rebuilt to keep the sum order |
| A3 | Choose grids as multiples of 80 (Q-A+KV: 160 or 240 blocks) | wave quantisation | −0.1…−0.3 | small | yes |
| A4 | Fuse kernels: HC-pre + RMSNorm + INT8 quant into the first GEMV, the two `finish_kernel` around Q-B, ring prep/commit, sparse unpack, output finish + O-A quant | every removed kernel saves start + ramp + tail ≈ 3–5 µs × 80 half-blocks = **0.25–0.4 ms** | **−2…−4** | high | yes if intermediate roundings stay |
| A5 | The items already in the attention analysis: duplicate Q-B rounding (`DS4_DECODE_TRIM`), sparse load hoisting, FP4p indexer tile (#22), HMMA indexer, sparse HMMA | see there | 0.08–0.24 / 0.4–1.6 / ±0.3 / 0.25–0.75 / 0.8–2.4 | | |

On sparse attention: [lxe] runs the same MQA structure (many heads share one 512-wide KV row used as K and V) as `[heads×512]·[512×rows]` on `mma.m8n8k4`: 797 → 292 µs per layer at 32 tokens per GPU, but at one token the kernel is **latency-bound** (index load then row load in series cost ~16 dependent latencies per block). For T=5 the FP32 ideal is 0.58 ms, so HMMA is only worth it if the measured sparse time is clearly above 1 ms. Measure partial times first. The FP32 indexer is compute-bound (102 FLOP/B, 6–8× above the FP32 ridge) but runs in 8 of 40 layers: ideal 0.34–0.52 ms at T=5, low priority.

#### A2 on the activation planes (Dec 21)

The [Q-B candidate](../engine/src/ds4/ds4_q6k_repack.cuh) targets the
one-row-per-warp path used with `DS4_Q6K_X_PLANES=1`. The older TAIL kernel
already handles the remainder differently on ordinary Q8 inputs. The estimate
in the table predates activation planes and needs a new measurement.

* **Scheduling.** [NVIDIA's Volta Tuning Guide, §§1.4.1.1–4](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)
  describes four warp schedulers per SM, separate INT32 and FP32 pipes,
  64 warps and 65,536 32-bit registers. A 128-thread block provides four
  warps. Each warp now handles four output rows using four groups of eight
  lanes. They read the same eight activation vectors and independent weights.
  The existing signed [DP4A](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html)
  dot products and FP32 scales stay intact.
* **Work per four rows.** Each row has 40 sub-blocks. The current kernel
  executes four full warp iterations and four with only eight useful lanes.
  QB8 executes five full iterations. That is 5 instead of 8 warp iterations
  of the dot product, with the same 160 useful sub-blocks and 4,200 weight
  bytes. Activation addresses repeat within each warp. Weight scales are
  more scattered, so the change in actual memory traffic needs measurement.
* **Independent scheduling.** For lane `i` within each group, accumulate
  sub-blocks `i` and `i+32` with the original FMAs. Add `i+16`, then the
  separately rounded sum of `i+8` and `i+24`. This evaluates the first two
  levels of the original XOR tree locally. Only XOR 4, 2 and 1 use
  [synchronized shuffles](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)
  with width eight. All 32 lanes participate. The row guard can only drop
  complete warps. Widths above eight use a second output tile.
* **Register budget.** The [CUDA 12.9.1 Best Practices Guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html#calculating-occupancy)
  gives a 256-register allocation unit per warp on sm_70. At B=10 a first
  fully unrolled prototype used 78 registers per thread. That rounds to 80,
  leaving room for six 128-thread blocks per SM. A forced eight-block
  minimum introduced spills. Keeping the five steps in a loop above B=8
  gave 62 registers, rounded to 64, or up to eight blocks. The current
  one-row kernel also fits 32 warps at B=10. Higher occupancy alone does
  not predict performance.

[Compiler records, CPU parity and the GPU test protocol](data/2026-12-21-qb8/).
No on-device result is available for QB8 yet.

### 3.2 VRAM experts at 2–8 rows (12.2 ms, 21 %)

INT-issue-bound (section 2). Decode ~1.8 INT/weight, +0.6 per extra row.

| # | Action | Reason | ms | Effort | Bit-exact |
|---|---|---|---|---|---|
| E1 | Decode diet: fewer `LOP3/SHF/IADD3` per IQ1 grid word (`PRMT` with selector, one `LDS.64`), compute Σx per activation sub-block **once at quantisation** (as ggml's `bsums`) instead of per weight row, avoid the 8 `POPC` per IQ2_XXS iteration. Target INT/weight at NE=1: 2.4 → ~1.6. | ceiling 635 → ~950 GB/s | **−1.5…−3** | medium | yes (integer sums exact, same float order) |
| E2 | Decode-friendly VRAM recode for IQ1 (same values): 2-bit ternary per weight (the CPU form `iq1x`), unpack with one `LOP3` + one `PRMT` per 4 weights (~0.5 instead of ~2.4 INT/weight). ~+14 % bytes for those experts; the CPU lane has slack (hidden since the pipeline). | removes the decode bottleneck for IQ1 | −2…−4 (IQ1 share only) | high | yes |
| E3 | Match NE to group size and cut registers (#24 `moe_skinny`): NE=1 uses 43 instead of 64–92 registers → 5 instead of 2–4 blocks per SM | occupancy, latency hiding | −0.3…−1.0 | small | yes |
| E4 | `mma.m8n8k4` for groups with ≥ 4 rows: decode once to FP16 registers as the A operand, activations from shared memory ([lxe]: 4-bit 750 / 712 / 662 GB/s at 1 / 4 / 8 tokens against 746 / 638 / 465 / 305 on CUDA cores). Removes only the per-row part (~0.6 INT/weight), not the grid decode; no gain at NE=1; changes the numeric path. | | −0.3…−1 (only if groups ≥ 4 rows are common) | high | no |
| E5 | Persistent grids (`DS4_IQ_PERSIST`) | **already measured: ~2 % slower on V100** (comment in `ds4_iq.cu`), off by default there. Do not repeat. | | | |

Not helpful: more HBM bandwidth, tensor-core tiles at 1–2 rows, reloading the 8 KB codebook per block (persistent was −2 %). Grid size today: 96/192 blocks per group × 12–48 groups; leave it alone without a microbenchmark.

### 3.3 Routing (5.8), combine (5.5), wait (2.1), TP all-reduce (4.3) without P2P

Physics with two GPUs on different sockets and no P2P:

- Every transfer is GPU → PCIe → host RAM (host-mapped, `cudaHostAlloc` without NUMA binding) → PCIe → other GPU, crossing QPI once, depending on where the buffer sits.
- One reduction moves 5 rows × 5120 × FP16 = **51 KB** per direction (`DS4_AR2_DECODE=2`). On GPU0 (x8, ~6.5 GB/s) that is ~8 µs of wire time, on x16 ~4 µs. Non-posted reads (flag polling, reading the peer's rows) cost ~1–2 µs per dependent round trip. A `cudaMemcpyPeer` of small data is ≥ 7 µs [Jia]; kernel-initiated zero-copy stores and loads (what `ar2_kernel` does) are faster than any `cudaMemcpyAsync`. The design is right for no P2P.
- Floor per all-reduce ≈ 8 µs wire + 3–4 µs round trips ≈ 11–12 µs; 160 per step → **1.8–2 ms** against 4.3 ms measured (rank 1 also waits for rank 0, so TP time is not pure transfer).
- Routing 5.8 ms / 80 ≈ **72 µs per half-block** against a bandwidth floor of 4–8 µs for the 384×5120 router; combine 5.5 ms / 80 ≈ **69 µs** for 5×5120 values × 8 sources (~1 µs of bandwidth). Both are latency chains.

| # | Action | Reason | ms | Effort | Bit-exact |
|---|---|---|---|---|---|
| R1 | Routing in fewer kernels: router GEMV, top-6 and publish today take 3–5 kernels with a last-block pattern; fuse to 1–2, one fence and one flag word. First add trace marks after GEMV, after top-6, after publish. | chains, not bandwidth: floor ~15–25 µs vs 72 µs | **−1…−3** | medium | yes with the same score/top-k/tie rule |
| R2 | Combine/wait: `mx_wait_kernel`, `mx_combine_kernel` and `hc_post` as one path, poll inside the combine kernel instead of a 1×32 wait kernel | one start less per half (0.25–0.4 ms) | −0.5…−2 | medium–high | yes |
| R3 | NUMA placement of all-reduce buffers: `ar2_kernel` uses `hmap()` (no `mbind`). Put member *m*'s segment on the **reader's** node (posted stores across QPI are cheap, non-posted reads are not); split the one `rows[member][slot]` allocation per member. `numa_pinned()` exists for the host reducer. | shorter read latency at every dependent round trip | −0.1…−0.5 | small | yes |
| R4 | `kAr2Piece` = 8192 float4 (128 KB FP32), but a decode all-reduce is 6400 float4 spread over `kAr2Blocks` = 64 blocks, ~100 float4 each: **exactly one piece**, so the "put piece k, sum piece k−1" pipelining never happens. Each block runs put → system fence → flag → poll peer → read → sum, four dependent PCIe round trips (~6–9 µs) before the wire time. Try pieces of 32–64 float4 and/or 16–32 blocks; optionally an LL protocol (flag in the data word, no fence) at twice the wire bytes. | latency chain | −0.2…−1.0 | small (parameter) to medium (LL) | yes |
| R5 | **Hardware, owner decision:** move GPU0 into the free x16 slot on CPU 2 (both GPUs on one socket, GPU0 at x16). Whether the driver then allows P2P is **unchecked** (`topo -p2p`, `p2pBandwidthLatencyTest` decide; Broadwell-EP has no documented P2P guarantee). Costs: the CPU lane's two NUMA halves and mailbox accesses become one-sided. | 51 KB at x16 ≈ 4 µs, direct P2P writes | −1.5…−2.5 | physical + lane rework | order unchanged |

Without P2P a host-bounce all-reduce cannot go much below ~10 µs at x8. The only way to save more is to reduce less often (both halves together, which costs overlap with the lane) or to fold the reduction into the HC post (`DS4_AR_POST` / `hc_post4` exist).

### 3.4 Host dispatch (17 ms, CUDA graphs)

- The 16.8 ms are the host replaying 160 launches (log; assumed graph starts) while **the GPU is already running**: 17 ms dispatch + 61 ms head wait ≈ 78 ms of GPU run, rank-0 attention 30.7 ms in total against 25.7 ms inside the sync window, and the trace `gap` is only 0.6 ms. The GPU lags behind the host, it does not wait for it.
- **Optimising dispatch therefore buys < 1 ms on average** (first-graph latency ~5–10 µs plus part of the 1.5 ms remainder). The host becomes the bottleneck only if a window runs shorter than the ~105 µs one graph start costs on the host; today a graph window is ~480 µs.
- What matters is **jitter**: the CPU lane threads cover up to 52 of 56 logical CPUs and compete with the dispatch thread. Pin the dispatch thread to a core outside the lane set (jitter, not mean: −0…−1 ms).
- On sm_70 programmatic dependent launch does not exist (`pdl_wait/pdl_trigger` compile to nothing below CC 9.0, see `ds4_pdl.cuh`). Only graphs shorten the start, ~0.8 µs per dependent node [lxe]. Reducing the kernel count (A4, R1, R2) also shortens graph build.

### 3.5 Concurrency

- Today: one ordered main stream per rank plus a side stream for HC. The pipeline overlaps the **CPU lane with the GPU**, not GPU kernels with each other.
- Unused: many small kernels fill less than one wave (112 blocks for Q-A+KV, 1×32 for wait and grouping, B×32 for `hc_split`), the other SMs idle. Running the **B-half attention front** on a second stream beside the **A-half routing and experts** can hide latency chains. B needs only A's KV rows (after A's cache write), not A's whole layer; A's experts and B's attention are independent. **Gain 2–6 ms (upper bound, unmeasured), effort high.** Risk: spin-wait kernels (`mx_wait`, `ar2`) hold SM slots while other streams need blocks (the deadlock note is already in `ds4_pdl.cuh`). Graph capture with event fork/join works. The arithmetic and sum orders stay identical.
- Stream priorities (`cudaStreamCreateWithPriority`) bias which pending blocks start first but never preempt running blocks; only worth trying if wait/all-reduce kernels queue behind heavy GEMVs, and then only with a measurement.
- Volta MPS thread limits work between processes only; nothing to gain inside one TP2 process.
- Copy engines run beside kernels (pinned memory, own stream), but every small transfer costs ≥ 7–10 µs, so use them only for large blocks (Engram rows, prefill experts). Decode keeps kernel-initiated zero-copy.

## 4. Measuring on V100

### 4.1 No GPU needed
`cuobjdump -res-usage` (registers, shared, stack) and `cuobjdump -sass -fun <mangled name>` on the object files from the GPU-free build container. This guide's instruction counts: find the smallest backward-branch loop containing `IDP.4A`, classify opcodes into INT (`LOP3 SHF IADD3 LEA SEL ISETP IDP PRMT …`), FMA (`IMAD FFMA FMUL FADD MOV`), LSU, and divide by the 64 weights an iteration covers. Compare with the budget table in section 2. Occupancy by hand: registers × threads against 65,536, shared against 96 KB, 32 blocks, 2048 threads.

### 4.2 Production-safe, read-only
- `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active,utilization.gpu,pcie.link.width.current --format=csv -l 1` or `nvidia-smi dmon -s pucvmet` during a normal decode. This answers the open question of SM clock and power under DeepSeek load. `utilization.gpu` is the share of time with at least one kernel running, not SM occupancy.
- `dmon -s t` shows PCIe throughput per GPU (does the all-reduce touch the x8 limit?), 1 s resolution, means only.
- Difference the `SW Power Capping` counter from `nvidia-smi -q -d PERFORMANCE` before and after a window. On our box the GPU1 counter reads ~1.5·10^16 µs and is unusable (probably overflow).
- The engine's own trace (`TLLX_LIVE_gpu_trace=N`): extend it with partial marks (Q6_K GEMVs, router, wait, combine) using the same CUDA events, not a profiler.

### 4.3 Offline, on a V100 without production load
1. **Bandwidth of one kernel without a profiler:** run the kernel N ≥ 200 times in a CUDA graph, time with events, bytes = weights + activations + results, **flush L2 before each run** (write ≥ 12 MB; L2 is 6 MB), report cold and warm separately, normalise to a pure read-stream kernel on the same card, record clocks during the run.
2. **Per-block timelines:** write `%globaltimer` and `%smid` at block start and end in a test build to see tails, waves and idle SMs. Check the `%globaltimer` resolution on Volta first.
3. **Nsight Compute** (CUDA 12.9 is the last toolkit with sm_70; confirm metric names with `ncu --query-metrics`): `gpu__time_duration.sum`; `dram__bytes_read.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed` (HBM use); `lts__t_sector_hit_rate.pct` (L2 hit); `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` divided by `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (**sectors per request = coalescing quality**, ≈ 4 for 16-byte loads per lane); `smsp__issue_active.avg.pct_of_peak_sustained_active`; `sm__warps_active.avg.pct_of_peak_sustained_active` (achieved occupancy); `launch__waves_per_multiprocessor`; `smsp__inst_executed_pipe_*` for the INT/FMA mix. **Tensor utilisation:** `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active` (Volta/Turing name), or count `HMMA.884` in SASS × 1024 FMA ÷ (time × 80 × 1024 FMA/clock × SM clock). Peak 113 TFLOPS, ~83 reachable (cuBLAS).
4. **First microbenchmark, resolves the main open question (A1):** six GEMV shapes (Q-A+KV 1792×5120, Q-B 16384×1280, O-A 4×(1024×4096), O-B 5120×4096, Engram 25600×6144, router), 1/2/3/5/8 columns, achieved GB/s per shape in a graph against the HBM read stream. Then A/B old against repacked weights (A1) and the quarter-warp Q-B (A2). About 20–30 minutes on a free card.
5. DCGM profiling fields (`DCGM_FI_PROF_*`) exist for Volta but need a privileged host service and conflict with other CUPTI sessions. Not on production.

## 5. Top five

Ranked by gain × certainty ÷ effort. Gross, sync scale, unmeasured. The five together overlap; the realistic gross range is **−8…−18 ms** of the 58 ms sync (84 ms step). That is less than the 45–60 ms step in the [roadmap](ROADMAP.md#decode-where-the-speed-has-to-come-from); getting there needs structural changes (fused persistent kernels) beyond this list.

| Rank | Action | ms | Effort | Precondition |
|---:|---|---|---|---|
| 1 | **Fewer kernels** (A4, R1, R2): HC-pre+norm+quant, finish chains, routing 3–5 → 1–2 kernels, wait+combine+hc_post as one path. 0.25–0.4 ms per removed kernel. | **−4…−8** | high, in steps | partial trace marks (router, wait, combine) |
| 2 | **Q6_K layout** (A1) with Q-B lane fill (A2) and grid fill (A3) | −1.5…−5 | medium | microbenchmark 4.3 (achieved GB/s per shape) |
| 3 | **Expert instruction diet** (E1), later IQ1 recode (E2), NE choice (#24) | −1.5…−3 (E1), −2…−4 (E2 on top) | medium / high | #24 result, SASS count before/after |
| 4 | **Two-stream overlap** of B attention front with A experts | −2…−6 (upper bound) | high, deadlock risk | partial times, per-kernel SM occupancy (4.3 item 2) |
| 5 | **All-reduce and host path**: NUMA-correct buffers (R3), piece size for decode (R4); later GPU0 into the x16 slot (R5) | −0.3…−1.3 (R3+R4), −1.5…−2.5 (R5) | small / hardware | R5 only after a P2P check and the owner's decision |

Not recommended: another HBM overclock step (no effect while kernels run below ~60 % of the stock peak), persistent IQ grids (−2 % measured), tensor-core tiles for 1–2 rows, optimising dispatch as a mean-value measure (< 1 ms). Keep ECC on if it can be switched (it costs nothing on V100) and read the corrected-error counters as the stability monitor for 1053 MHz; whether the HBM-clock keeper survives the mode switch is unchecked.

## Limits

All instruction counts are static (loop bodies, not weighted by branch frequency) for the object file of the live build. The DP4A rate, the INT/FMA pipe assignment of `IMAD`/`MOV` and the LSU wavefront figures are assumptions: the ceilings are orders of magnitude, not predictions. Still open and decisive: achieved GB/s of the Q6_K kernels (the 300 GB/s is an assumption of the attention analysis), the share of small kernels in attention (10–12 ms is derived only), the split of routing and combine into kernels, power and SM clock under DeepSeek load, and the number of distinct VRAM experts per layer. [lxe] describes another project's configuration and is used as a pointer only.
