# Five slots × 512K + 60 GiB NVMe prompt cache · January 1, 2027

Production switched from [tuned 8 slots × 262K](../2027-01-01-eight-slots-tuned/)
(150 W, `DS4_PAGED_KV_MB=1024`, 16 GiB HDD slot cache) to **5 slots × 512K**
(`524,288` tokens per slot, `DS4_PAGED_KV_MB=1536`, **60 GiB NVMe prompt cache**,
and **250 W** per V100) on the same verified Wave 21 binary
(`tllx-ds4-bridge:wave21-0d3bf141d374`) at `11:56 UTC`.

Why this layout:
- **250 W per V100 (restored at `11:14 UTC`):** Real multi-agent production
  traffic (six concurrent coding agents) pinned both cards at `sw_power_cap=Active`
  under 150 W (`1327–1365 MHz`), whereas restoring 250 W held `1380 MHz` with
  ~175–185 W real draw per card.
- **5 slots × 512K + `DS4_PAGED_KV_MB=1536`:** Real traffic analysis showed
  repeated long-context coding sessions outgrowing 262K and evicting cached
  conversations on the 16 GiB HDD slot cache. Moving to five slots lifts
  per-user full-occupancy throughput while `1,536 MiB/GPU` paged KV provides
  ~1.27M active KV tokens across the five slots (`1,644` trunk VRAM experts,
  −142 vs. `1,024 MiB` KV, placement fingerprint `c2df2e3cc2e50d37`).
- **60 GiB NVMe slot cache:** `MAYA_DS4_SLOT_DIR` moved from the shared `rpool`
  volume (`16 GiB` default cap) to the dedicated NVMe (`MAYA_DS4_SLOT_GB=60`).
  Because `max_context` is excluded from `slot_identity()`, all **575** prior
  conversations (`18.16 GB`) migrated with zero cache loss.

## Configuration changes adopted at 11:56 UTC

- **Slots & context:** `5` slots × `524,288` tokens (`--parallel 5`,
  `win_cap=30`), aligned across engine, bridge, readiness check, backend, and
  console.
- **KV pool:** `DS4_PAGED_KV_MB=1536` (~1.27M active tokens; `1,644` trunk
  VRAM experts, `CUDA0 1,712` / `CUDA1 1,715`).
- **Prompt/slot cache:** `MAYA_DS4_SLOT_DIR=/nvme-slots`, `MAYA_DS4_SLOT_GB=60`
  (dedicated NVMe; 575 sessions / `18.16 GB` retained on boot, `67 GiB` free).
- **GPU power limit:** `250 W` per V100 (restored at `11:14 UTC`).
- **Unchanged Wave 21 tuning:** same binary (`0d3bf14`), 38 pinned Broadwell
  workers, `DS4_ENGRAM_CACHE_MB=1024`, `MAYA_DS4_Q4X_GB=8`,
  `MAYA_DS4_Q4X_MODE=q3x_iq1x`, `MAYA_DS4_Q4X_PLAN=gain` with
  `q4x-gain-broadwell.csv` (945 hottest CPU experts / `6.80 GiB` preloaded),
  and all seven bit-exact `q3xgpu` live switches (`lane_q3x=2`, `iq1x_pf=1`,
  `iq1x_pair=1`, `gpuexp_iq1_lut4=1`, `gpuexp_ne4=2`, `draft_preconf_stop=2`,
  `pipe_pingpong=1`). No lossy switches added (`verify_conf=2` off,
  `TLLX_LIVE_skip_auto=60` unchanged).

## Cold-to-warm confirmation (`live5`, 192-token cap, 250 W)

The confirmation ran immediately after cold startup (after one short 64-token
warm-up pass) through the local bridge. Because session/VRAM expert placement
was still warming up during `live5`, Group 1 and Group 2 are reported both
separately and averaged:

| Workload | Group 1 (cold post-boot) | Group 2 (warming) | Mean (`live5`) | Prior 8×262K tuned (150 W, warm) |
|---|---:|---:|---:|---:|
| All slots · code, tok/s per user | 26.22 (`178.8 ms/R`) | **28.69** (`164.8 ms/R`) | **27.46** (`171.8 ms/R`) | 20.25 (`231.6 ms/R`) |
| All slots · reasoning, tok/s per user | 14.73 (`186.5 ms/R`) | **16.71** (`168.5 ms/R`) | **15.72** (`177.5 ms/R`) | 13.12 (`234.4 ms/R`) |
| Solo · code, tok/s | 78.75 (`62.5 ms/R`) | — | 78.75 | 111.56 (warm) |
| Solo · reasoning, tok/s | 60.06 (`52.4 ms/R`) | — | 60.06 | 73.25 (warm) |

| Five-slot full-occupancy detail | Code G1 → G2 | Reasoning G1 → G2 |
|---|---:|---:|
| ms per round | 178.8 → **164.8** | 186.5 → **168.5** |
| Output tokens per round | 4.69 → **4.73** | 2.75 → **2.82** |
| Slowest slot, tok/s | 23.60 → **26.22** | 12.58 → **14.11** |
| Fastest slot, tok/s | 29.02 → **32.88** | 17.84 → **20.53** |
| Aggregate decode, tok/s (5 users) | 131.1 → **143.5** | 73.6 → **83.6** |
| Longest stream gap, ms | 399 / 477 | 6,094 / 5,773 |
| CPU expert share | 18.3% → **15.3%** | 18.0% → **15.7%** |
| Engram time per round, ms | 1.78 → **1.38** | 2.30 / 2.35 |

## Quality & health checks

- **Checkable tasks ([`quality.jsonl`](quality.jsonl)):** **8/8 correct**, `0`
  truncated, `3,747` tokens in `41.9 s` (`89.5 tok/s` total across 3 clients,
  low reasoning effort).
- **Live health at `11:56 UTC`:** `5/5` prewarm HTTP 200, `38/38` CPU workers
  pinned 1:1 (`0` collisions), `0` engine errors, `10.06 GiB` host RAM free,
  `161/227 MiB` VRAM free, `67 GiB` NVMe free, `575` migrated slot-cache
  conversations intact, admission open, `ledger_drift=0`.

## Protocol limits

- `live5` ran right after a cold start; CPU expert share was still falling
  (`21.2%` solo → `18.3%` G1 → `15.3%` G2) and had not yet reached the
  warmed ~11–13% steady state seen in the earlier tuned window.
- Comparing `5×512K` (`250 W`, `1,536 MiB` KV, post-boot) against `8×262K`
  (`150 W`, `1,024 MiB` KV, warm) changes slot count, KV pool size, power
  limit, and warm state together; treat the chart as a production snapshot
  rather than a single-variable A/B test.
- Even fully warmed, five simultaneous reasoning streams remain hardware-limited
  by ~2.8–3.1 tokens/round acceptance over two V100s + two Broadwell CPUs.

[Raw counters](counters.jsonl) · [Confirmation CSV](confirmation.csv) ·
[Quality JSONL](quality.jsonl) · [Chart spec](comparison.json)
