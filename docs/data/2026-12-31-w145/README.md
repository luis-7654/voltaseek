# W145 · Wave 20 scaling on two V100s

[Raw counters and fingerprints](w145.jsonl) · [TSV generator](../2026-12-31-w143-w144/analyze.py)

Candidate cfaf707, 150 W per card. DSpark kept both projection copies (`DS4_DRAFT_SEED_GPU1=0`). The isolated bridge and its container health check were set to eight slots. The production backend expected three and rejected the identity. Admission stayed closed. All synthetic requests went directly to the bridge. This tests the engine and bridge only. Eight-slot production service would require a coordinated backend change.

The engine confirmed a 48-row window, 1,024 MiB of demand-paged KV storage per card and PCIe staging for one and two experts respectively. This boot also used 1,024 MiB of Engram cache, 8 GiB recode, gain planning, burst 16, VRAM pool and arena enabled, scratch mode 2. These settings were common to both controls and the switch trials. There was no fixed-16-row eight-slot baseline.

## Mean output tokens/s per slot during simultaneous decode

Each cell shows code / reasoning. Each is one group with a 160-token limit per client. We require counters for every requested slot. Code review groups generally did not overlap at six or eight users and are omitted here. The JSONL retains those groups. Each slot's rate is committed tokens divided by elapsed seconds during full occupancy. Do not sum elapsed time across users.

| Setting | 4 users | 6 users | 8 users |
|---|---:|---:|---:|
| Initial control | 34.7 / 23.3 | 26.5 / 15.2 | 20.2 / 11.9 |
| Wide | 33.1 / 22.1 | 23.1 / 13.8 | 18.6 / 9.8 |
| Wide + tensor subset | 23.4 / 17.2 | 20.3 / 13.1 | 15.6 / 8.9 |
| Wide + ping-pong | 41.7 / 26.7 | 28.4 / 15.2 | 23.3 / 12.4 |
| Wide + PCIe | 16.1 / 10.8 | 12.8 / 6.9 | 9.6 / 6.3 |
| Combined | 11.9 / 9.4 | 9.6 / 6.2 | 7.2 / 4.7 |
| Final control | 35.4 / 21.0 | 28.7 / 14.8 | 22.3 / 11.9 |

The seven-user code / reasoning means were 23.7 / 14.2 in the first control, 20.6 / 12.1 with Wide, 8.1 / 5.4 combined and 21.7 / 12.6 in the final control. The controls differ enough to warrant repeats. At eight users, ping-pong averaged 23.3 tok/s on code over 19 shared rounds and 12.4 on reasoning over 34. The slowest slots averaged 16.8 and 11.1. No setting demonstrated 50 tok/s for every user.

Wide used unsplit mode 4, confidence verification 2, batched preconfidence 2, lane Q3X 2, work stealing fix, NE4 mode 2 and IQ1 LUT4. The tensor subset enabled Q6R WMMA mode 2 and index Q8R WMMA. The GPU expert tensor switch failed the IQ1_S launch or equality check and stayed off. Combined also used ping-pong and PCIe. The 12-task quality screen under Wide ran three clients at a time. Eleven finished correctly, one hit 1,100 tokens. The W143 reference completed all 12 correctly. Quality for the other combinations remains unverified.

The partial room-cache trial read 99,312 new tokens in 58.829 s while two other requests ran. The largest observed gap in those streams was 3.397 s. This trial also changed prompt length selection, chunking, and placement. It does not isolate a single change.

## Three slots with Engram cache disabled

After a separate boot we toggled `engram_fly_nocache` off / on / off. The medians of four groups per case were 49.54 / 48.63 / 47.51 tok/s per slot for two clients and 35.55 / 37.19 / 37.72 for three during full overlap. The single-client request medians were 75.74 / 89.75 / 94.86 tok/s. All three enabled results fell between their controls. There is no clear decode gain here. Median three-client time to first token was 779 / 532 / 681 ms, worth repeating with randomized order.
