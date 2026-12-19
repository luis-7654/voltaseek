# Prefill on dl380: where an agent turn's time goes, and three switches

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
