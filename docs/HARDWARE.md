# Hardware

One HPE ProLiant DL380 Gen9, as checked on Dec 17, 2026 (`nvidia-smi`, `dmidecode`, `numactl`, `lspci`).

| Part | Spec | Why it matters |
|---|---|---|
| CPUs | 2× Xeon E5-2680 v4 (Broadwell, 14 cores / 28 threads each, AVX2 + FMA, no AVX-512) | The CPU expert lane computes every expert that is not in VRAM |
| RAM | 160 GB = 10 × 16 GB RDIMM, 5 per socket on 4 channels, runs at **DDR4-2133** | ~68 GB/s theoretical, ~55 GB/s practical per socket; 2 NUMA nodes of ~80 GB |
| GPU0 | Tesla V100-PCIE-16GB on **PCIe 3.0 x8** (riser limitation), attached to CPU 1 | |
| GPU1 | Tesla V100-PCIE-16GB on **PCIe 3.0 x16**, attached to CPU 2 | |
| HBM | memory clock **1053 MHz instead of 877 MHz** | ~1,078 GB/s per GPU instead of ~900 GB/s |
| GPU power | 150 W per card in [production](PRODUCTION.md), 250 W default, ECC off, SM up to 1380 MHz | FP16 tensor cores; no FP8/BF16; int8 only via dp4a |
| Storage | model on ZFS, n-gram (Engram) tables on a separate SSD | experts are copied once into a tmpfs volume (~122 GB) that survives engine restarts |

## Topology

```
          NUMA 0                                  NUMA 1
   ┌──────────────────────┐   QPI 2×9.6 GT/s   ┌──────────────────────┐
   │ CPU 1 (14C)          │◄──────────────────►│ CPU 2 (14C)          │
   │ 4× DDR4-2133, ~80 GB │                    │ 4× DDR4-2133, ~80 GB │
   │ expert rows, half 0  │                    │ expert rows, half 1  │
   └─────────┬────────────┘                    └─────────┬────────────┘
             │ PCIe 3.0 x8 (~7 GB/s)                     │ PCIe 3.0 x16 (~13 GB/s)
       ┌─────┴─────┐            peer all-reduce    ┌─────┴─────┐
       │  GPU0     │◄─────────────────────────────►│  GPU1     │
       │  V100 16G │                               │  V100 16G │
       └───────────┘                               └───────────┘
```

- The RAM copies of the experts are **split by rows across both NUMA nodes**, so each socket reads its half from local memory.
- Today **GPU0 (the TP leader) collects the CPU lane's result** while GPU1 waits at the all-reduce. The topology allows each socket to feed "its" GPU directly, matching the tensor-parallel split. That is phase 2 of the [roadmap](ROADMAP.md).

## Memory layout (Dec 17 production build, engine start log)

| | GPU0 | GPU1 |
|---|---|---|
| Layers | 0–40 (TP part 0) + LM head + drafter block 0 | 0–42 (TP part 1) + drafter blocks 1, 2 |
| Dense weights | 4.37 GB | 4.51 GB |
| Experts in VRAM | 7.21 GB (1,531 of 15,488 parts) | 7.26 GB (1,526 of 15,616 parts) |
| Caches | 0.50 GB | 0.50 GB |
| Free | ~1.2 GB | ~0.7 GB |

System RAM is nearly full (~152 of 157 GB in use, 120 GB of it the expert tmpfs).

## Model

DeepSeek-V4.1-Flash-1214 as GGUF **UD-IQ1_M** (unsloth): ~140 GB core. Routed experts are IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S depending on the layer, dense weights Q5_K to BF16. 40 main layers plus a DSpark/MTP drafter (`dspark-xs2`, 2-bit). 384 routed experts per layer, 6 active per token, hidden size 5,120, expert FFN width 2,304. Engram n-gram tables in Q6_K (~161 GB) on SSD. Context 262,144 tokens.

## Dec 18 deployment and test headroom

The fixed production configuration placed 14,048 CPU experts in RAM
(121.3 GB) after restart. The two MXFP4 test layouts used 122.2 and
124.7 GB for the CPU copies. The lowest observed free memory on GPU 1
during the full MXFP4 run was 89 MiB at four-second sampling intervals.
Budget each GPU separately. Twenty shared graph slots previously failed
to cover width 12. Eight passed the fixed correctness suite. Recheck
headroom after any changes to placement, cache or concurrent contexts.
