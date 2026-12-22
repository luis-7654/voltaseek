# Slow rounds come from the disk of the Engram table · Dec 22, 2026

[Slow steps](slow-steps.jsonl)

## Finding

Shared rounds of 0.5 to 1.9 seconds instead of 0.1 are waits for the Engram
table. Its file (150 GiB) lies on the same SATA SSD as the read cache (L2ARC)
of the ZFS pool that all containers use. When another container reads a lot,
ZFS fills that cache at up to 32 MB/s, and our small reads take 1.2 to 2.5 ms
each.

This closes the open point from the
[Dec 21 release](../2026-12-21-verify-prefix/), where nine of 90 shared rounds
took 47 % of the time.

## Evidence

- Every step over 500 ms in this window logged its Engram wait. In 14 steps,
  12.8 s together, the wait makes up 96 % of the verify time. The CPU lane was
  no slower in those requests.
- On Dec 22 at 03:00 UTC Immich started its nightly check of all files. From
  then on the Engram partition served 1,500 to 2,600 reads per second at 1.2
  to 2.5 ms, and the cache partition next to it took 7 MB/s of writes.
- A decode window looks up 48 rows of 210 bytes per token, half of them for
  layer 1 and half for layer 14. Rows outside the 1 GB row cache are read when
  the window starts. Layer 1 needs its share right after layer 0, so the
  slowest of up to 24 parallel reads per token decides when the round goes on.

## What it costs without disturbance

Window 96, eight passes after Immich had finished. The `anatomy` line of each
request now reports the wait. Median per round:

| | Wait | Share of the round | Rows read from disk |
|---|---:|---:|---:|
| Solo code | 1.6 ms | 2.2 % | 77 of 287 |
| Solo reasoning | 3.5 ms | 4.6 % | 173 of 283 |
| Two users | 5.4 ms | 5.6 % | 249 of 479 |
| Three users | 8.0 ms | 6.0 % | 361 of 697 |

Right after a restart the row cache is empty. In the first pass of window 97
three quarters of the rows came from the disk, and code waited 13.6 ms per
round, 16 % of it. Let the engine warm up before comparing settings.

Three of the 40 groups with several users still hit a stall and waited more
than 160 ms per round on average, although no other container was reading. So
the disk also pauses on its own. [Runs](../2026-12-22-routing-loss/runs.jsonl),
fields `engram_ms` (added up over both GPUs), `eg_rows` and `eg_reads`.

## What would help

1. **A faster disk for the table.** It removes the stalls and most of the wait.
   The table above is the ceiling for the gain. An NVMe drive answers a hundred
   small reads well within the time of layer 0.
2. **Less writing on the SSD.** ZFS may fill the L2ARC on it at up to 32 MB/s
   (`l2arc_write_max`). A lower limit, or no L2ARC for the photo library, takes
   load off the disk but changes other services.

Tried or worked out, not worth it:

- Reading with real-time I/O priority (`ionice -c 1`) left the stalls. One pair
  still took 184 ms per round.
- One read batch per token, so that each half of a split window waits for its
  own rows only. Both halves need layer 1 within about 1 ms of each other, so
  the gain is about 1 ms at most. Not built.

Not tested is a larger row cache (`DS4_ENGRAM_CACHE_MB`, 1 GB now). Repeating
the same prompts lowered the rows read from disk for code from 69 to 20 %
within the window, so real use with fresh text sits nearer the upper value.
