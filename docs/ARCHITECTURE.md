# Architecture

How `maya-ds4` runs DeepSeek-V4.1-Flash on two V100s and two Xeons, and what voltaseek changed relative to Project Maya. Paths are relative to `engine/`.

## Overview

```
Client (coding agents, chat)
   │  Anthropic /v1/messages · OpenAI /v1/chat/completions
   ▼
Server (Python, serve/)
   - DeepSeek prompt format (ds41_encoding.py), incremental tokenisation (ds_prompt_memo.py)
   - cache-stable prompt normalisation, restore-point hints, reuse check + event log
   - loop guard (repetition inside answers and across tool turns)
   │  line protocol (GEN / T / DONE …)
   ▼
Engine maya-ds4 (C++/CUDA, src/ds4/)
   - scheduler: up to 3 conversations, prompts read in pieces, answers between pieces
   - model: 40 layers tensor-parallel over GPU0+GPU1, CPU lane for RAM experts
   - DSpark drafter + prompt lookup, exact verify, sampling
   - slots / sessions, restore points, live-tune file
```

## Running the model

**Tensor parallel (TP2).** Every main layer is split across both GPUs. The experts' FFN columns are split in blocks of 256 (`DS4_TP_SHARES`): layers 0–19 3:6 (GPU0:GPU1), layers 20–39 6:3, drafter blocks whole on one GPU each. Each layer does two all-reduces over peer access (`DS4_CUDA_PEER_AR`, `DS4_AR2`).

**Expert placement.** Of ~15,500 expert parts per GPU, 1,497 on GPU 0 and 1,494 on GPU 1 live in VRAM in the [three-slot run](data/2026-12-21-q6k-production/). A routing profile selects them. All others live as NUMA copies in a tmpfs volume (121.6 GB, each matrix split by rows across both sockets).
- **VRAM expert cache with heat.** The optional cache moves frequently routed experts into VRAM. Keep placement fixed for the reference run. [Greedy divergence](BUGS.md#greedy-divergence) occurred even with byte-correct copies.
- **Recode cache:** selected RAM experts are also kept in faster CPU formats (`iq1x`, `q4x`, `q4x16`).
- **Routing prior (lossy, level "L1"):** `DS4_ROUTE_PRIOR=0.40` slightly prefers VRAM experts in decode, `MAYA_DS4_RAM_SKIP_W=0.22` skips RAM experts with tiny weights. Prefill uses `DS4_PROMPT_ROUTE_PRIOR=0.25` and `DS4_PROMPT_TOPK=4` on layers 2–19. [Measured distance from exact routing](data/2026-12-22-routing-loss/): KL 0.111, with 10 % of the tokens getting another top token.

**CPU lane (decode).** After a layer's routing, the GPUs run the shared expert and VRAM experts while the CPU lane (38 threads, AVX2 kernels for IQ1/IQ2/q4x) computes the RAM experts. GPU0 (leader) collects the CPU result. In the Dec 17 profile that was **~10–11 % of the expert calls at ~21–25 ms per step**. Before pipelining, GPU0 waited ~27 ms per step and GPU1 ~28 ms at the all-reduce. The [Dec 19 GPU trace](data/2026-12-19-gpu-trace/) measured 2.1 ms of exposed CPU wait after pipelining.

**Prompt path (prefill).** Prompts are read in chunks of up to 8,704 rows. Per layer:
- **VRAM experts** run on the GPU directly.
- **RAM experts with many rows** are streamed over PCIe into ring slots (`flow`), with prefetch of likely experts (`flow_spec`).
- **Thin experts** (≤ `DS4_FLOW_CPU_MAX_TOKS` = 10 rows) go to the CPU lane.
- **Big groups** (≥ `DS4_FAT_ROWS` = 64 rows) run as FP16 GEMMs (cuBLAS), smaller ones through MMQ/IQ kernels.

Profile: ~60 % GPU expert compute, ~25 % attention, ~6 % routing.

**YOCO.** On long prompts, layers 20–39 only compute the last ~128 rows in full (the source layer produces KV for the rest). Long reads get ~3× faster (`MAYA_DS4_YOCO_TP`, `MAYA_DS4_PROMPT_SKIP=2`). Known issue: the sliding window of the first replayed rows is not masked ([BUGS.md](BUGS.md) B5).

**Attention.** DeepSeek-V4 sparse attention with an indexer (top-k over compressed keys), a sliding window of 128 and compressed KV (~1 KB per token per conversation: 190K tokens ≈ 0.2 GB).

## Decoding

- **DSpark drafter** (`dspark-xs2`, 2-bit) proposes tokens. Verification is exact, also when sampling (rejection rule, checked with `--sampler-test`).
- **DraftCost** can adapt the window size to cost and confidence. Production uses [full DSpark blocks](data/2026-12-20-dspark-full/) across all three slots with `MAYA_DS4_DSPARK_FULL=1`.
- **Prompt lookup** (suffix drafter per slot) adds proposals from the conversation's own history.
- The [Dec 21 measurements](data/2026-12-21-q6k-production/) break down round time, token yield and acceptance by workload.

## Concurrent users

- Production serves up to eight conversations with `--parallel 8`. The active slots share decode steps (`step_multi_spec` / `verify_multi`).
- **Prompts in pieces:** A prompt is read in pieces, and running answers write tokens between pieces (`MAYA_DS4_READ_SHARE=40` %, `READ_SHARE_ALL`, `READ_SLOTS=1`).
- The [production configuration](PRODUCTION.md) permits up to 262,144 tokens per slot within a shared paged KV pool. Compare rates over the rounds when all requested slots were active.

## Caching and reuse

- **Where state lives:** The live conversation stays in the engine. Saved slots go to RAM (`MAYA_DS4_SLOT_RAM_GB`) and to disk (LRU).
- **Reuse order** (`ds4_main.cpp`): state in place → `slot_put` → `restorable(limit)` → `slot_take` / `prefix_find` / `restore` → reset.
- **Restore points:**
  - `ck[0]` sits at the end of the prompt, `ck[1]` before its last token, `ck[2]` is a pinned anchor.
  - The server suggests further marks: `shared` = first user turn, `marks` = start of the last turn, `tail` = `len − MAYA_DS4_RESTORE_TAIL`.
  - Points deep inside a long read break the YOCO saving, so `MAYA_DS4_RESTORE_SHARED_ONLY` controls which marks are used.
- **Normalisation:** Billing lines and the reasoning-effort field are normalised so that prompt prefixes stay cache-stable.
- **Prompt memo:** Tokenises incrementally instead of re-tokenising the whole conversation each turn (193K tokens: 164 → 11 ms per turn).

## Live tuning

`DS4_LIVE_TUNE=<file>` is re-read every turn. Many `DS4_*` / `MAYA_DS4_*` switches can change without a restart. Each switch is documented where it is read (`prompt_env_f`, `live_knob` in `src/ds4/`).

## Split windows and graphs

Each TP2 rank records the post per layer and half. The host refreshes
parameters before dispatch. Mailbox waits and combines run outside capture.
Keys distinguish cut, shape, ordered slots, compressor boundaries and tuning
generation. A failed preparation falls back to eager execution. A failure
after dispatch terminates the process to avoid stranding a peer.

The experimental policy in `src/ds4/ds4_adaptive.hpp` times three solo cuts
by context band. Paired conversations retain their boundary. Selective
admission samples eager execution, shares a refill journal per rank and
reserves at most four split buckets within the common budget. Draft feedback
uses verified DSpark prefixes. Migration can be paused between requests.
Freezing preserves placement and heat. See the [experiment guide](BENCHMARKS.md#adaptive-tp2-experiments).
