# Local KV sampler acceptance · January 1, 2027

[Source](https://github.com/luis-7654/voltaseek/pull/99) · [Broadwell artifact](https://github.com/luis-7654/voltaseek/actions/runs/53139498893) · [Counters](smoke.json)

| Observation | Before · 0d3bf14 | After · 2766eba |
|---|---|---|
| Physical page maps exported | unavailable | 2 × 768 pages at 2 MiB |
| Per-sequence counters | unavailable | 5 lanes |
| Simultaneous reads / decodes seen, separate peaks | unavailable | 1 / 2 |
| Peak occupied pages by rank, including retained KV | unavailable | 42 / 42 |
| Decoding lanes after both responses | unavailable | 0 |

Two synthetic streaming requests used the local bridge after all five warm-ups
and before reopening admission. Each stream had a budget of 112 generated
tokens. One used a longer prefix to exercise prefill. Both returned the final
stream marker. No prompts, payloads, client IDs or request keys are stored here.

The first field in the JSON file contains output count and elapsed wall time
in seconds per stream. The observer read the latest samples about every 70 ms.
Repeated observations are possible. The two arrays give individual maxima
and a final observation after 1.2 s, in the order prefill lanes, decode lanes,
pages on each rank, generated tokens across active lanes and combined PCIe
RX + TX bytes/s across the devices. Bus counters are device-wide. Occupied
pages can remain on idle lanes. The two ranks hold complementary KV state.

This check exercises reporting and request completion. It does not measure
the cost of sampling or establish token parity against the previous build.
