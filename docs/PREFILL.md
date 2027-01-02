# Prefill on dl380: where an agent turn's time goes, and three switches

> **Note (Jan 2, 2027):** This document records the Dec 19–20 prefill investigation that introduced `DS4_PP_PROF`, `DS4_PF_CACHE`, `DS4_VA_MB`, `DS4_W4_SUM_ROWS`, `DS4_V7_WSYNC`, and `DS4_PP_LASTPICK_SKIP`. On Voltaseek Final (`final-0415ae99ba67`, with `DS4_PREFILL_ONLINE=1` and `TLLX_LIVE_vram_vmm_lend=1`), cold prefill reaches **2,035 tok/s** at 13.3K and **2,211 tok/s** at 105K ([data](data/2027-01-02-voltaseek-final/)).

Agent turns read ~2,000-3,000 new tokens on a cached prefix. On 19 Dec 2026 that took ~3.6 s for 2,600 tokens
(~690 tok/s). This page holds what the logs of window 2 (19 Dec 2026, `w2-261219-1633-w4-*`) show and the switches
added to look closer and to overlap the expert stream with compute. All of them are off by default; none changes a
computed value.

## What the logs show (window 2, agent suite, 12 turns a run)

Per prompt read and GPU, from the `DS4_FLOW_STATS` lines (`prompt stream, CUDA*`), reads of 1,500+ tokens:

| | without read-ahead (A) | `DS4_W4_TP_PREFETCH=1` and friends (B) |
|---|---|---|
| prompt tok/s | 690 / 689 | 516 / 522 |
| experts streamed a GPU | 16,169 (112 GB summed) | 40,965 (283 GB) |
| of them queued early / unpicked | 0 / 0 | 39,956 / 11,698 |
| host waited for reads, CUDA0 / CUDA1 | 8.5 / 6.9 s | 4.8 / 0.16 s |

- The host's wait for reads is about as long as the reads take on the link (CUDA1: ~6.5 GB a 2,600-token read at
  ~9.6 GB/s, 0.65 s waited): the layer's reads start only after its routing, and its experts are computed faster
  than they land.
- The unbounded read-ahead removed the wait but read 2.5x the bytes: a quarter of the likely experts were never
  picked, and many picked ones were thin (at most `DS4_FLOW_CPU_MAX_TOKS` rows), which the CPU lane would have
  computed. It also changes the virtual slots' order, and with it the sums' order: not bit-identical.
- A fit over 38 reads gives ~1.0 s + 0.69 ms a token + 0.66 ms a streamed expert (R² 1.00, tokens and experts are
  correlated). The fixed second is likely the YOCO tail: layers 20-39 compute 128 rows each, every RAM expert of
  theirs on the CPU lane (`DS4_CHUNK_CPU_MAX=160`), the GPU waiting for it. `DS4_PP_PROF` is there to check this.

## `DS4_PP_PROF=1` (live, diagnostic)

The prompt runs' existing `DS4_PROF` stage marks, switched on per run from the live-tune file, without `DS4_PROF`'s
restart and decode tax (a prompt's layers are few and long). Three more stages split the experts' time. One line per
device after each prompt run:

```
ds4 pp_prof CUDA0, 2600 tokens, 3600 ms wall: attention ... ms (...), routing + shared expert ... ms, idle for the
host's routing turn ... ms, experts of 20 flow slices ... ms (with the stream's waits), experts of 20 CPU-lane slices
... ms (with the lane's wait), post (lane sum, all-reduce, residual) ... ms, between layers ... ms
```

GPU time between event marks on each device's compute stream. On the member that does not run the CPU lane
(CUDA1), the lane's wait on a CPU-lane slice shows in its post (the all-reduce waits for CUDA0).

## `DS4_PF_CACHE=<MB>` (live, needs `DS4_W4_RING_VAR=1 DS4_W4_TAIL_RING=1`)

A bit-identical read-ahead. The end of the run's byte ring (the own room's tail past the run's rows, ~1.4 GB a GPU
at 2,600 rows) is kept as a cache of `<MB>` (at most half the tail). When a flow slice routes, the device plans the
next slice's likely streamed experts. Once its own items are all read, the readers copy those into a pinned staging
of their own (2 slots). Once its own items are all out on the copy stream, the copy stream lands them in the cache
slots exactly as `flow_copy` lands an item in the ring. When the next slice routes, a picked expert that landed is
copied VRAM to VRAM into its ring region instead of over PCIe.

The items, their ring regions, the batches and the bytes are the same as without it, so every sum is bit for bit the
same; the CPU lane's set (from the routing alone) is untouched, and each member decides its own reads (no B2 risk).
A wrong guess costs a read in idle link time and RAM bandwidth the CPU lane also wants.

- `DS4_PF_MIN_ROWS` (0: 3 x `DS4_FLOW_CPU_MAX_TOKS`): expected rows an expert needs, by the profile and the slice's
  top-k (`DS4_PROMPT_TOPK` on its layers).
- `DS4_PF_MAX` (0: what the cache holds): at most this many experts a slice.
- `DS4_PF_MIN_T` (512): slices of fewer rows read nothing ahead.
- `DS4_PF_RECENT` (0..1, 0: the profile alone): weight of the device's last slices' own routing per layer (halving the
  older slices each time, kept across runs) in the guess.

`DS4_FLOW_STATS` adds a line per device: experts read ahead, landed, used, picked before they landed, landed unused.

## `DS4_VA_MB=<MB>` (live, needs `DS4_W4_RING_VAR=1 DS4_W4_TAIL_RING=1`)

VRAM experts computed ahead, bit-identical. `flow_layer` runs a slice's VRAM experts in shares, one after each
batch of streamed experts, and the shares' bounds follow from the stream alone, so the whole schedule is known
once the slice routes. While the host waits for a batch, the next share not run yet is computed now: its pieces'
outputs go to a stash at the tail ring's end (at most a quarter of the tail) instead of the scratch `c.y`, and their
adds into `acc` are made later, where the share would have run, in the same order. Same pieces, kernels and adds:
the sums are bit for bit the same. A share that does not fit the stash runs in place. Three independent research
reports (1Cat/vLLM, SGLang, TRT-LLM/KTransformers) named this the first lever; estimate 0.10-0.21 s an agent turn.

`DS4_FLOW_STATS` adds a line per device: shares and rows computed ahead.

## `DS4_RUN_POLL_MS` (now also live)

`forward_chunks` looks every 50 ms whether the devices are done, so a prompt run waits 25 ms on average after its
last layer. 2-5 ms costs a few wake-ups a run. Default unchanged.

## `DS4_W4_LANE_EARLY=1` (live, bit-identical)

The YOCO tail (layers 20-39, the last 128 rows) gives every streamed expert of a slice to the CPU lane
(`DS4_CHUNK_CPU_MAX`, `chunk_cpu_run`). Before, the lane's host thread started it only after it had queued the
shared expert, waited for the bounds and launched the VRAM experts. With the switch, the lane starts on a thread of
its own as soon as its inputs' copies back are queued (it waits for `lane_ev` itself, so it needs
`DS4_W4_LANE_SIDE=1` or `DS4_W4_BOUNDS_EV=1`), and `chunk_cpu_run` joins it where it computed the lane before,
pumping the stream while it waits. The same call on the same inputs: the same sums. `DS4_FLOW_STATS` adds a line per
device: the slices that started early and how long the host still waited for their lanes in `chunk_cpu_run`.

## Review

An Astra review (19 Dec 2026) of both switches before their first GPU run found three issues, fixed before the
window: the cache's pinned staging was made on two device threads at once (now on the main thread before the
devices start); its reads could outlive a run or the model's RAM at teardown (drained at the run's end, readers
stopped before the RAM is freed); and the carve-outs shrank `flow_spec`'s room (it keeps the ring's size from
before them).

## Measuring

1. Parity with FLy off: all off against `main`, then `DS4_W4_RING_VAR=1 DS4_W4_TAIL_RING=1`, then
   `+ DS4_PF_CACHE=512`, then `+ DS4_PF_RECENT=0.7`: each 667/667, Δ 0.
2. ABAB on the agent suite with `DS4_PP_PROF=1` in every arm: A = ring/tail alone, B = A + `DS4_VA_MB=256`,
   then B + `DS4_PF_CACHE=512 DS4_PF_RECENT=0.7`. Watch the read-ahead line (used vs read ahead), the rows computed
   ahead and the hosts' waits. `DS4_RUN_POLL_MS=2` in every arm, or as its own pair.

## Window 14 (20 Dec 2026): results

Agent suite, 11 reads of 1,500 tokens or more (28,474 tokens), two ABAB pairs each, all arms bit-identical (664/664):
`DS4_VA_MB=256` 744 → 770 and 752 → 768 tok/s; `+ DS4_PF_CACHE=512 DS4_PF_RECENT=0.7` 763 → 771 and 768 → 780
tok/s. The cache cut the GPUs' waits for the stream by 25-30 %, but GPU1 then waited longer in the all-reduce for
GPU0: GPU0 is the critical path. Its profile at 2,663 tokens: attention 982 ms (output projections and all-reduce
426), routing 118, idle in the host's routing turn 162, flow experts 1,158, YOCO CPU lane 413, post 354 ms.

## `DS4_AR_SLAB2` (live, default off)

The attention computes in slabs of `c.A` rows. With three members or more, each slab's all-reduce already runs on
its own stream (`ar_s`) while the next slab computes; two members summed the whole chunk on the main stream after
the last slab. `DS4_AR_SLAB2=1` takes the slab path for two members too. `ar2_kernel` adds rank 0 and rank 1 element
by element (`__fadd_rn`), so a slab's sum is the same rows of the whole sum: bit-identical. Both members run the same
slabs, so the sums' sequence numbers stay in step. The switch is read once a run (`w4_read`), like every w4 switch,
so a live change cannot split the members. Estimate (Astra, 20 Dec): 60-130 ms a 2,663-token read; risk: the
summing kernel's blocks share the SMs with the next slab's GEMMs.

`DS4_PP_PROF` now reports the attention's all-reduce and HC apart (in the attention total) and each device's host
thread in the routing turn: the wait for the bounds, the stream pumping inside it, the longest single pump, and the
time from the bounds to the experts' launch. This tells whether GPU0's idle comes from a long pump or from the CPU
lane's 53 MB input copy on the x8 link.

## `DS4_W4_SUM_ROWS` now bit-identical

On every hybrid layer (`DS4_FLOW_CPU_MAX_TOKS`, layers 0-19 in production) the lane's member copies the lane's sums
for all T rows to the device (T x 5,120 floats, 54 MB at 2,663 rows, on GPU0's x8 link and on the main stream) and
adds them, although only the rows with a thin expert's pick (about a fifth) have a sum. `DS4_W4_SUM_ROWS=1` already
copied only those rows, but a row without picks then kept a -0.0f where the whole copy's +0.0f made it +0.0f. It now
marks the rows with sums on the device and adds `0.0f` (a kernel argument, so it cannot be folded) to every other
row: the same adds as the whole copy, bit for bit, without the zero rows over the link. The lane also skips its
T x 5,120 memset. Production already runs `DS4_W4_SUM_ROWS=1` (since 19 Dec 23:53), so its time is already in the
window 14 numbers; the change only makes it exact.

## `DS4_ATTN_W16`, `DS4_INDEX_W16` (live, default off)

The opt15 switches `DS4_OPT15_ATTN_W16` / `DS4_OPT15_INDEX_W16` (start-time, bit-identical by their own reference
check `DS4_OPT15_CHECK`) decode a layer's attention weights (wq_b, wo_a, wo_b) and the indexer's i_wq_b to FP16 once
a layer instead of once a slab: a 2,663-token chunk has three attention slabs, so two of three decodes go. Production
never ran them. These live names turn the same code on per run, for an ABAB without a restart. Estimate (Astra,
20 Dec): 6-20 ms a read.

## `DS4_V7_WSYNC` (live, default off)

The prompt's tensor-core attention (`sparse_attn_v7_kernel`, 16 heads a block of 16 warps) scores the keys in
phase 1 in steps: each step a warp writes its own 16 key rows into shared memory and multiplies them with the shared
query. Each step had two block barriers (96 a block at 640 keys), so all 16 warps moved in lock-step. A warp only
reads the key rows it wrote, so `DS4_V7_WSYNC=1` uses warp barriers there and one block barrier before the steps
(the query rows are shared). Softmax and phase 3 keep their block barriers, since their rows are shared. Same loads,
MMAs and stores in the same order: bit-identical. Estimate (Astra, 20 Dec): 4-14 % of the sparse attention's
~260 ms a 2,663-token read, so 10-35 ms.

## `DS4_PP_LASTPICK_SKIP` (live, default off)

Window 16's profile (2,663 tokens, GPU0): the host thread spent 200 ms between the routing bounds' arrival and the
experts' launch, and the device idled 170 ms there; GPU1 idled 0. Only member 0 runs `chunk_profile`, which on a run's
last chunk (an agent read is one chunk) copies the last rows' picks with a synchronous `cudaMemcpy` for `warm_after`.
On the lane's member that small copy waits behind the CPU lane's 53 MB input copy on the D2H engine, ~5 ms a layer.
`warm_after` returns before reading them on two GPUs without `DS4_WARM_GB` (production), so the copy is dead there.
`DS4_PP_LASTPICK_SKIP=1` leaves it out wherever `warm_after` would not read it (`warm_reads()`); the answers cannot
change. Estimate: up to ~170 ms a 2,663-token read on GPU0's critical path.

## Window 16 (20 Dec 2026): AR_SLAB2 loses, why, and `DS4_AR_SLAB2_BLOCKS`

All four switches were bit-identical (664/664). `DS4_ATTN_W16 + DS4_INDEX_W16`: +0.8 % and +0.4 % (noise; output
projections -6 ms). `DS4_AR_SLAB2`: -1.3 % and -2.7 %. Its profile shows why: GPU0's attention all-reduce + HC drops
from 338 to 124 ms, but q grows from 51 to 220 ms and the sparse attention from 259 to 302 ms - the summing kernel's
64 blocks sit on the SMs while they wait for the other GPU, and the next slab's GEMMs get the rest.
`DS4_AR_SLAB2_BLOCKS=N` (live, 1-64, default 64) launches the slab sums in at most N blocks: each block sums a longer
range with the same `__fadd_rn`, every member the same grid, so still bit-identical; fewer SMs held while waiting.

## Windows 18-21 (20 Dec 2026)

`DS4_PP_LASTPICK_SKIP` +4.8 % / +3.3 % (GPU0's idle in the routing turn 157 → 0 ms) and `DS4_V7_WSYNC` +1.1 % /
+1.7 % (sparse attention 259 → 224 ms): both adopted. `DS4_AR_SLAB2` with 8 blocks -1.1 % / -1.1 %: off. A larger or
less strict read-ahead cache (1024 MB, `DS4_PF_MIN_ROWS` 15 or 8) cut the waits for the stream by 20-30 % but left
prefill unchanged; `DS4_PF_MIN_ROWS=60` lost 1.8 %. GPU0's "experts of 20 flow slices" stays at ~1,230 ms however
little it waits for the link: on the lane's member `flow_cpu_run` joins the CPU lane of the thin experts at each
layer's end (~1.1-1.2 s a 2,663-token read), so the lane, not the x8 link, sets that stage.

## `DS4_FLOW_X_ROWS` (live, default off, needs `DS4_W4_LANE_SIDE=1`)

A hybrid layer copied all T rows of x (54 MB at 2,663 rows) to the host for the lane, which reads only the rows with
a thin expert's pick (about a fifth). With the switch the copy waits for the bounds and the picks: `flow_x_rows`
takes the rows with a pick of a masked expert (`chunk_cpu_moe`'s own terms: its picks, weight not 0), gathers
them on the side stream (`gather_rows`, FP32, 128 rows a time) and copies them to the front of `cc_x`; the lane reads
row t at `xmap[t]`. The same FP32 values reach the same quantisation: bit-identical. `lane_ev` follows the last
copy, so the stream still waits before it writes x again. Without room for the 2.6 MB gather buffer it falls back
to the whole copy. CPU-lane slices (the YOCO tail) still copy every row. Estimate (Astra, 20 Dec): 30-90 ms a read.
