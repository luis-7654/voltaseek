# W143 and W144 · December 31, 2026

Two V100 PCIe 16 GB cards at 150 W each, two Broadwell sockets and 38 pinned CPU workers. Wave 19.1 (b2d8131) ran three slots with an 8 GiB recode budget and the existing routing settings. All inputs were synthetic.

## W143 · Engram and short switch trials

![Time to read three fresh prompts](engram-light.png)

| Fresh input | 0 MiB | 1,024 MiB | Time saved |
|---|---:|---:|---:|
| 13,278 tokens solo | 6.961 s | 6.835 s | 0.126 s |
| 52,976 tokens solo | 25.270 s | 24.660 s | 0.610 s |
| 99,312 tokens with two other requests | 50.921 s | 49.789 s | 1.132 s |

Each pair is one observation per setting. The long prompts had zero prefix reuse and a random fixed-width identifier. The OS page cache remained available. The shorter companion requests had different prefix reuse across boots. The longest pause in either companion stream was 5.754 s versus 5.659 s. The observations support a small improvement in this run. They cannot establish a typical speedup or isolate cache size from restart effects.

The short switch trials used four groups each at two and three users, up to 96 output tokens per request. Each entry below is the median across groups of the mean per-slot rate while all requested users were decoding. The final reference follows the switch trials. Prefix reuse, placement, output lengths and accepted proposals can differ.

| Setting | Two users, each | Three users, each |
|---|---:|---:|
| Final reference (base2) | 41.71 | 30.21 |
| CPU work stealing (steal) | 39.95 | 33.49 |
| Confidence and suffix verification (verify) | 45.83 | 35.77 |
| Router, index and expert kernels (gpu) | 48.01 | 37.28 |

The median slowest slot at three users moved from 28.86 to 29.48 tok/s with the GPU group. The reference answered 12/12 arithmetic and programming checks correctly. These trials do not measure quality for every switch group.

Wave 20 (7d5ebdb) stopped before serving during the DSpark projection startup check. The reference covered 16 rows while the comparison covered 48. W143 restored Wave 19.1 and reopened admission at 20:48 UTC. Commit 4859c49 extends reference coverage. W144 uses the original candidate with DS4_DRAFT_SEED_GPU1=0 so both GPUs retain a projection.

## Reading the counters

[W143 JSONL](w143.jsonl) contains one row per completed test group. The clients array follows the input order. The requests array follows completion order. Group step counters by slot with users equal to the requested group size. Divide each slot's committed tokens by its total_ms and multiply by 1,000. Exclude groups without all slots from full-concurrency rates. Complete request decode uses gen and ms. The two rates answer different questions. [Analysis script](analyze.py) emits one TSV row per group.

## W144 · DSpark fallback

[W144 JSONL](w144.jsonl) includes the three-slot Wave 19.1 reference (base) and two complete single-client warm-up requests on Wave 20 (nowarm). The next group returned a stream error. CUDA reported an invalid argument when copying projection inputs. With three slots the buffer holds 16 × 8 rows but the copy could request 48 × 3. KV scratch holds 16 rows while the seed loop could use 48. Commit cfaf707 limits both loops to the runtime capacity. Neither W143 nor W144 reached six or eight users.
