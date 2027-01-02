# Hardware

One HPE ProLiant DL380 Gen9 (`nvidia-smi`, `dmidecode`, `numactl`, `lspci`).

| Part | Spec | Why it matters |
|---|---|---|
| CPUs | 2× Xeon E5-2680 v4 (Broadwell, 14 cores / 28 threads each, AVX2 + FMA, no AVX-512) | 38 pinned workers run every RAM expert not resident in VRAM |
| RAM | 160 GB = 10 × 16 GB RDIMM (5 per socket on 4 channels, **DDR4-2133**) | ~68 GB/s theoretical, ~55 GB/s practical per socket; 2 NUMA nodes of ~80 GB |
| GPU0 | Tesla V100-PCIE-16GB on **PCIe 3.0 x8** (riser limit), attached to CPU 1 | Tensor-parallel rank 0 + LM head + drafter block 0 |
| GPU1 | Tesla V100-PCIE-16GB on **PCIe 3.0 x16**, attached to CPU 2 | Tensor-parallel rank 1 + drafter blocks 1–2 (`DS4_DRAFT_SEED_GPU1=1`) |
| HBM2 | Memory clock **1,053 MHz** (stock 877 MHz) | ~1,078 GB/s peak (~1,008–1,024 GB/s measured) per GPU |
| GPU power | **250 W** per card in [production](PRODUCTION.md) (150 W tested Dec 30–Jan 1, hit `sw_power_cap=Active` under 6-agent load), SM boost 1,380 MHz | FP16 Tensor Cores (`mma.sync.m8n8k4`); no BF16/FP8/INT8 Tensor Cores; INT8 via `dp4a` |
| Storage | Model shards on ZFS; ~161 GB Engram tables on dedicated SSD; **60 GiB prompt/slot cache on dedicated NVMe** | Experts copy once into a ~122 GB tmpfs volume that survives engine restarts |

## Topology

```
          NUMA 0                                  NUMA 1
   ┌──────────────────────┐   QPI 2×9.6 GT/s   ┌──────────────────────┐
   │ CPU 1 (14C / 28T)    │◄──────────────────►│ CPU 2 (14C / 28T)    │
   │ 4× DDR4-2133, ~80 GB │                    │ 4× DDR4-2133, ~80 GB │
   │ expert rows, half 0  │                    │ expert rows, half 1  │
   └─────────┬────────────┘                    └─────────┬────────────┘
             │ PCIe 3.0 x8 (~6.5 GB/s)                   │ PCIe 3.0 x16 (~13 GB/s)
       ┌─────┴─────┐     zero-copy host AR     ┌─────────┴─┐
       │  GPU0     │◄─────────────────────────►│  GPU1     │
       │  V100 16G │   (no PCIe P2P: TNS)      │  V100 16G │
       └───────────┘                           └───────────┘
```

- RAM copies of all non-VRAM experts are **split by rows across both NUMA nodes**, so every worker reads local DDR4 (`38` workers pinned 1:1 across CPUs `0-12,14-26,28-35,42-49`, leaving cores free for host/bridge/dispatch).
- `nvidia-smi topo -p2p` reports `TNS` (topology not supported) across the dual-socket QPI boundary, so TP2 all-reduces run as kernel-initiated zero-copy host-mapped FP16 reductions (`ar2_kernel`).

## Memory layout (Jan 2, 2027 · Voltaseek Final `final-0415ae99ba67`)

| Resource | GPU0 | GPU1 |
|---|---|---|
| Layers | 0–40 (TP part 0) + LM head + drafter block 0 | 0–42 (TP part 1) + drafter blocks 1–2 |
| Dense weights | ~3.96 GB | ~4.08 GB |
| Fixed experts in VRAM | **1,770** of 15,488 parts (~8.1 GB) | **1,773** of 15,616 parts (~7.6 GB) |
| Paged KV pool (`DS4_PAGED_KV_MB=1536`) | 1,536 MiB (~1.27M active KV tokens across 5 × 512K slots) | 1,536 MiB |
| Dynamic VMM lent experts (`vram_vmm_lend=1`) | **+279** extra hot experts in idle KV pages (instant reclaim on KV growth) | **+279** (synchronized TP2 packing) |
| Host RAM (160 GB total) | ~122 GB persistent expert tmpfs + **11 GiB** `q3x_iq1x` recode pool + 1 GiB Engram cache; **~7.3 GiB free** | |

## Model

DeepSeek-V4.1-Flash-1214 as GGUF **`UD-IQ1_M-abliterated`** (Unsloth `UD-IQ1_M` base with 42 abliterated tensors across layers 8–28): ~140 GB core weights. Routed experts are `IQ1_S` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` depending on layer; dense weights `Q5_K` to `BF16`. 40 main layers plus 2-bit DSpark/MTP drafter (`dspark-xs2`) and vision encoder. 384 routed experts per layer, 6 active per token, hidden size 5,120, expert FFN width 2,304. Engram n-gram tables in `Q6_K` (~161 GB) on SSD. Production context: **5 slots × 524,288 tokens**.
