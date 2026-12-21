# Five decode candidates for two V100s, 21 December 2026

Offline work on top of [107a2d4](https://github.com/luis-7654/voltaseek/commit/107a2d4) (PR #64).
No GPU was used. Nothing here has run on the production cards, so this page
contains no speed claims. Every new path is behind its own switch and off by
default. With all of them unset, the engine takes the previous code paths.
For the sampler, the compiled verify kernels are byte-for-byte identical to
107a2d4 in SASS (see [Checks](#checks)).

| # | Switch | Read | Work affected | Bit-exact |
|---|---|---|---|---|
| 1 | `MAYA_DS4_EG_JOINT=1` | live tune, per window | Eager multi split: the first half's Engram layer copies, dequantizes and projects every row of the window. The second half only gates with its rows. | Yes, if a GEMV column does not depend on how many columns its launch has (the existing pair = solo rule). GPU check below. |
| 2 | `MAYA_DS4_HALF_SHARE_STATS=1` | start | Counts the experts both halves of a split window route to in the same layer, VRAM and CPU lane separately. Statistics only. | Not applicable |
| 3 | `MAYA_DS4_DSPARK_QCAL=1` (`=2` measures only), `MAYA_DS4_DSPARK_QCAL_MIN=64` | at the first request of an idle engine | Per-position temperature of sampled DSpark proposals, chosen from the overlaps the verifier measures. | The target distribution stays exact. The concrete continuation of a seed changes, as with `VERIFY_PREFIX`. |
| 4 | `MAYA_DS4_FRONT_SIDE=1` | live tune, per window | Eager multi split with multi-finish: the next half's attention front (Engram, HC mix/split, pre-norm, Q-A/KV projection) runs on a side stream beside the previous half's routing and experts. | Yes (same kernels, inputs and buffers per row; other stream) |
| 5 | `MAYA_DS4_VERIFY_COST=1`, `MAYA_DS4_VERIFY_FAIR=0.10` | at the first request of an idle engine | With `MAYA_DS4_VERIFY_PREFIX=1` and full DSpark: verification width chosen with measured round times per slot count and pipeline split. | As `VERIFY_PREFIX` |

Return path: remove the keys or set them to `0`. The live-tune switches apply
to the next window (1, 4) or the next request group (3, 5). The new buffers
for item 4 stay allocated (about 0.6 MB per GPU plus one mv scratch).

## 1. Shared matrix work across users and pipeline halves

**What is already shared.** All rows of one pipeline half go through one
GEMV launch per weight, including several users in the two-run half of a
triple. The DSpark drafter, the embedding and the LM head run once for the
whole window. `attn_indexer_multi` batches the indexer of the paired half.

**What the data dependencies block.** The split pipeline keeps the CPU lane
busy while the GPU computes the other half. Half B reaches layer *l* only
after its CPU response for layer *l − 1*, which arrives while half A is
already in layer *l*. A joint Q-A/KV, Q-B, O-A or O-B launch for both halves
would make A wait for B's CPU lane. This is the unsplit schedule, which
measured slower ([Dec 19](../../HISTORY.md), `multi_unsplit`). In the
6+6 pair trace of 107a2d4's base (`docs/data/2026-12-21-q6k-production`,
`baseline-trace`) the attention projection and output sections take
32.2 ms of rank 0's stream time per step, 30.5 ms of it in these four GEMVs. They remain read twice per layer.

**What is shared now.** The Engram rows depend on token IDs only. With
`EG_JOINT`, the first half projects all window rows (one weight read, two
`cudaMemcpy2DAsync` instead of 2T copies). Rank 0 spent 2.13 ms of stream
time in `attn_engram` for the 6+6 trace. The possible saving is a part of
that, not measured.

## 2. The same experts of different users

**Within a half** each distinct VRAM expert is already one group. The IQ
kernels iterate over all rows of a group (`grp_start`), and the CPU lane
groups the picks of one request per expert (up to eight rows per entry).

**Across halves** a joint launch would have to wait for half B's routing.
Half A's combine, MoE all-reduce and residual (multi-finish) would then no
longer overlap half B's routing and experts but follow them on the critical
path of every layer. No implementation was made, because it is unknown
whether the saved reads outweigh that. `HALF_SHARE_STATS` measures the upper
bound: the line `ds4: half_share pairs=… vram_a=… vram_b=… vram_both=… cpu_a=… cpu_b=… cpu_both=…`
appears every 1024 pairs. `vram_both / (vram_a + vram_b)` is the fraction of
VRAM expert reads a cross-half grouping could save at most. If it is small,
the item is closed. If it is large, the next step is a schedule that delays
only the shared experts.

## 3. Proposal distribution for thinking

Speculative sampling is exact for every proposal distribution *q* that is
fixed before its draw and stored as drawn. The rate at which a proposal is
kept is the overlap α = Σ min(p, q). The drafter truncates (top_k, top_p,
min_p) on raw logits and applies the temperature afterwards, so the kept list
does not depend on the proposal temperature. From the stored list at scale s
the list at any scale s′ follows: q_s′ ∝ q_s^(s/s′).

With `DSPARK_QCAL` the verify kernel optionally writes the target's own kept
list per proposal row (a separate kernel instantiation; the ordinary one is
unchanged). The host computes α for nine scales (0.6 … 1.6 × the request's
temperature) on every verified row up to and including the first rejection.
Those rows depend only on random numbers before the next round's counter.
The estimator keeps an exponential mean per sampling chain, phase (thinking,
answer) and proposal position. Because every candidate is evaluated on the
same rows, no exploration round is needed. A scale is used after 64 rows at
that position. Ties keep 1.0. Every eligible slot still draws all five
proposals. The user's parameters and the target chain stay the same. Each
row's q is the one it was drawn from, and the separate Philox keys are
untouched. `=2` collects the table and prints it with `DS4_MULTI_STATS=1`
(`ds4: dspark_qcal thinking pos=… alpha_1=… best_scale=… alpha_best=…`)
without changing any draw.

## 4. Front of the next half beside the previous half

Multi-finish already queues each half's MoE reduction on `dma_st`. When it
ends, that half's rows for its next layer are final. `FRONT_SIDE` queues the
next front on its own stream right there (`ds4_lane_pipe::run_overlapped`'s
new front hook) while the main stream still runs the other half's routing and
experts. Ordering and isolation:

- The front waits for `dma_done[side]`. That event follows the half's
  previous post, so the front never overwrites buffers still in use.
- The second half uses its own copy of every front output and of the
  attention's HC buffers for its entire post (`FrontSet`). The first half
  keeps the ordinary buffers. The side stream has its own mv scratch and its
  own `hc_mix_split` counters.
- The post waits for `fr_done[side]` before Q norm, Q-B, KV ring, indexer and
  attention. KV ring writes, KV-side (`MULTI_KV_SIDE`) and every collective
  stay on their streams in the old order. The front contains no collective
  and no spin wait, so it cannot form a cycle with the all-reduce.
- Fallback per layer: DSpark tap layers, the first layer of each half, graph
  capture or fill, GPU trace, `DS4_PROF`, HC side stream and HC fusion keep
  the inline front. Setup failures leave the switch off.

The V100 guide estimated 2–6 ms per step for this class of overlap (upper
bound, unmeasured). In the 6+6 trace, the moved work (Engram, HC, Q-A/KV) used
12.4 ms of rank 0 stream time. How much of it can overlap with experts on the
same SMs is the open measurement.

## 5. Measured verification cost

`plan_verify` priced a layout as 7 + trunk rows. That ratio comes from the
two Dec 20 windows. `VERIFY_COST` keeps it as a prior in milliseconds
(pair 46.5 + 6.05 R, triple 43.2 + 7.2 R from
[the full/adaptive table](../2026-12-20-dspark-full/README.md)) and learns
from every full DSpark round: the shared round time (draw, trunk, verify) per
slot count and per pair of half sizes the engine cuts from the layout. A
ridge regression on rows and half imbalance covers unseen splits. Per-split
means take over as rounds accumulate. Both forget slowly (0.995 per round),
and outliers are clipped to 0.5–2 × the estimate.

The decision is made before the draws from earlier rounds only. Splits seen
rarely get up to 6 % optimism, so promising alternatives are measured a few
times. The score stays the product of per-slot rates. A plan is rejected if
any slot's predicted rate would fall more than `VERIFY_FAIR` (10 %) below its
rate in the complete layout. Probes, censoring and the complete five-proposal
draws are unchanged. `DS4_MULTI_STATS=1` prints
`ds4: verify_cost observed=… clipped=… planned=… explored=… pair_12=… triple_16=…`
every 512 rounds.

## Checks

Offline, from `engine/`:

```sh
g++ -std=c++20 -O2 -Wall -Wextra tests/ds4_verify_cost_test.cpp -o /tmp/vc && /tmp/vc
g++ -std=c++20 -O2 -Wall -Wextra -Iinclude tests/ds4_qcal_test.cpp -o /tmp/qc && /tmp/qc
g++ -std=c++20 -O2 -Wall -Wextra -Isrc/ds4 tests/ds4_lane_pipe_test.cpp -o /tmp/lp && /tmp/lp
g++ -std=c++20 -O2 -Wall -Wextra tests/ds4_full_draft_test.cpp -o /tmp/fd && /tmp/fd
```

- `ds4_verify_cost_test`: split derivation, exact prior without data,
  learning a different linear cost within 3 % from 4000 noisy rounds,
  clipping, fading optimism, rejected observations. With costs proportional
  to 7 + rows, the measured planner reaches the static planner's best score
  in all 240 history/turn combinations. Fairness bound and determinism.
- `ds4_qcal_test`: rescaling against a direct softmax (1e-9), α against a
  dense vocabulary sum for up to 300 random pairs and all nine scales,
  a 400,000-draw simulation of the verifier's rule at three scales (token
  histogram equals p within five standard errors; keep rate equals α within
  0.005), estimator thresholds, ties and the bounded book.
- `ds4_lane_pipe_test`: the front hook is offered exactly once per later
  layer and side, after the reduction and before the post. The collective
  order stays the reference order. Sharing counter on a fixed example.
- The four tests also pass with g++-13, `-fsanitize=address,undefined` and
  `-ffp-contract=off` in the build container below.
- CUDA 12.9.1, sm_70, production flags, in the GPU-free `ds4-ref-build`
  container (no device, no network, three CPUs, nice 19): `ds4_model.cu`,
  `ds4_main.cpp`, `sampler.cu` and `tests/ds4_verify_window_test.cpp` compile. `cuobjdump -sass` of the ordinary
  `sampler_kernel<2>` and `<3>` is identical to 107a2d4. The new target-list
  instantiation of MODE 2 spills 56 bytes in its serial thread-0 part. Only
  `DSPARK_QCAL` launches it.

## On the GPUs (next approved window)

1. `ds4_verify_window_test` on one free V100: unchanged picks with a target
   list, target list equal to the drafter's list without penalties, and a
   kept list independent of temperature.
2. Greedy parity with FLy off, seed 4242, one, two and three clients: token
   IDs and top-five logprobs with `EG_JOINT`, then `FRONT_SIDE`, each against
   off. Check `front_side=` and `eg_joint=` in the `ds4: multi` line.
3. `HALF_SHARE_STATS=1` and `DSPARK_QCAL=2` for at least 2,000 thinking
   rounds with two and three clients. Decide item 2 from `vram_both` and the
   QCAL scales from `alpha_best − alpha_1` per position.
4. Warm ABBA blocks in one process, one switch at a time, then together:
   ms per round, tokens per round, acceptance, per-slot rate in full
   five-second intervals (p10, minimum), GPU memory. Trace separately
   (the trace disables `FRONT_SIDE`).
5. `VERIFY_COST` only after 4: compare `verify_rows`, round time and per-slot
   rate against `VERIFY_PREFIX` alone.

## Risks

- `EG_JOINT` assumes column-independent GEMV results for the Engram weight's
  format at 2×T columns. This is the engine's pair = solo rule, but it was
  not checked for this shape on a GPU.
- `FRONT_SIDE` adds a third active stream per GPU. Concurrent kernels can slow
  each other down, so it may lose time on some layers. It has no CUDA graph
  path and is ineligible under trace or profiling.
- `DSPARK_QCAL` changes seeded continuations and adds one device-to-host copy
  of about 25 KB per round, read with the existing synchronization.
- `VERIFY_COST` learns wall time including the drafter. Context growth moves
  all estimates together. Strong drifts are forgotten over a few hundred rounds.
