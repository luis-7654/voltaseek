# Wave 21 tuned eight-slot deployment · January 1, 2027

The initial [Wave 21 rollout](../2027-01-01-eight-slots/) at 10:07 UTC kept the
previous Wave 20 serving settings: `DS4_ENGRAM_CACHE_MB=0`, `DS4_PAGED_KV_MB=1536`,
`MAYA_DS4_Q4X_MODE=only_q3x`, `MAYA_DS4_Q4X_PLAN=prof`, and all new Wave 21
live switches off. As a result, live gate+up recode coverage stayed at 1.4–1.8%,
Engram reads missed ~99% of the time, and the temporary 1,536 MiB KV buffer
(needed before Wave 21 added `kv_trim()` to `slot_load()` and `restore()`)
displaced 157 VRAM experts.

This window (`10:39–10:56 UTC`, same binary `tllx-ds4-bridge:wave21-0d3bf141d374`,
two 16 GB V100s at 150 W each, 38 pinned Broadwell workers) measured a warm
baseline (`before-live`), restarted with the Wave 21 boot configuration,
screened bit-exact live switch bundles in mirrored ABAB order, verified 8/8
fixed-routing FP32 parity and 8/8 checkable tasks, and adopted the winning
configuration at 10:56 UTC.

## Configuration changes adopted at 10:56 UTC

- **Boot environment (`compose.yaml`):**
  - `DS4_PAGED_KV_MB=1024` (was `1536`): reclaims **+157 VRAM experts**
    (`trunk_vram` `1,629 → 1,786`, placement fingerprint `a73c43174d526bb0`),
    keeping ~1.17M active paged KV tokens across the eight slots.
  - `DS4_ENGRAM_CACHE_MB=1024` (was `0`): raises Engram cache hit rate from
    `0.6%` to `99.5%` and cuts per-round Engram wait from `3.7–4.6 ms` to
    `0.9–1.5 ms`.
  - `MAYA_DS4_Q4X_MODE=q3x_iq1x`, `MAYA_DS4_Q4X_PLAN=gain`,
    `MAYA_DS4_Q4X_GAIN=q4x-gain-broadwell.csv` (from
    [`calibrated.csv`](../2027-01-01-broadwell/calibrated.csv), SHA256
    `3ee32c53…`): preloads 929 CPU experts (676 gate+up + 518 down copies,
    6.80 GiB across 2 NUMA nodes; 20 GU / 5 DN `iq1x` layers, 20 GU / 35 DN
    `q3x` layers, 0 `iq1_lut` layers, `nt_gate=1` for all formats).
- **Live tuning additions (`q3xgpu` bundle, all bit-exact and self-verified on startup/activation):**
  - `TLLX_LIVE_lane_q3x=2`, `TLLX_LIVE_iq1x_pf=1`, `TLLX_LIVE_iq1x_pair=1`
  - `TLLX_LIVE_gpuexp_iq1_lut4=1`, `TLLX_LIVE_gpuexp_ne4=2`,
    `TLLX_LIVE_draft_preconf_stop=2`, `TLLX_LIVE_pipe_pingpong=1`
- **Unchanged:** 150 W per V100, 38 pinned CPU workers, 8 slots, 262,144 max
  tokens per slot, `TLLX_LIVE_skip_auto=60`, `verify_conf=2` off (no lossy
  changes).

## Same-window confirmation · before vs. tuned

| Workload | Wave 21 untuned (`before-live`) | Wave 21 tuned (`final-live`) | Change | All 4 `q3xgpu` runs¹ |
|---|---:|---:|---:|---:|
| Eight users · code, tok/s per user | 16.75 | **20.25** | +20.9% | **21.07** |
| Eight users · reasoning, tok/s per user | 12.21 | **13.12** | +7.5% | **13.21** |
| Solo · code, tok/s | 85.45 | **111.56** | +30.6% | **103.16** |
| Solo · reasoning, tok/s | 60.11 | **73.25** | +21.9% | **74.00** |

¹ Combines both mirrored ABAB `s2-q3xgpu` passes and both `final-live`
confirmation groups (four 8-user groups and three solo prompts per category).

| Full-occupancy eight-slot detail | Untuned code | Tuned code | Untuned reasoning | Tuned reasoning |
|---|---:|---:|---:|---:|
| ms per round | 285.46 | **231.57** (−18.9%) | 248.49 | **234.35** (−5.7%) |
| Output tokens per round | 4.77 | 4.69 | 3.03 | 3.07 |
| Slowest slot mean, tok/s | 14.07 | **15.69** | 10.29 | **11.26** |
| Longest stream gap, ms | 635 | **502** | 9,072 | **8,529** |
| CPU expert share | 19.7% | **13.4%** | 14.7% | **13.5%** |
| Recoded CPU experts (GU / DN) | 1.6% / 9.4% | **11.1% / 9.4%** | 1.4% / 12.0% | **12.4% / 9.9%** |
| Engram cache hit rate | 0.6% | **99.6%** | 0.7% | **99.4%** |
| Engram time per round, ms | 3.73 | **0.98** | 4.64 | **1.41** |

Both eight-user averages remain below the 32 tok/s goal. At ~230 ms/round, code
commits ~4.7–5.0 tokens/round (20–21 tok/s) while reasoning commits ~3.0–3.1
tokens/round (~13 tok/s) and still shows multi-second gaps (`6.8–8.5 s`) in
one reasoning stream. Because the 8 GiB recode cache holds ~900 of ~14,000 CPU
experts, ~88–90% of CPU expert calls in diverse eight-user batches still hit
unrecoded weights.

## Stage 2 mirrored ABAB live-switch screening

After restarting with the tuned boot environment and warming up, four bundles
ran in palindrome order (`base1 → gpu1 → q3xgpu1 → all1 → all2 → q3xgpu2 →
gpu2 → base2`), each running solo code, solo reasoning, 8-user code, and
8-user reasoning (192-token cap):

| Bundle | 8U code tok/s (ms/R) | 8U reasoning tok/s (ms/R) | Solo code / reasoning tok/s | Notes |
|---|---:|---:|---:|---|
| `s2-base` | 20.75 (238.5) | 12.81 (234.3) | 100.6 / 74.9 | Tuned boot env only |
| `s2-gpu` | 21.10 (237.3) | 12.65 (230.8) | 109.3 / 72.1 | + GPU switches (`gpuexp_*`, `draft_preconf_stop=2`, `pipe_pingpong=1`) |
| **`s2-q3xgpu`** | **21.89 (229.1)** | **13.30 (226.4)** | **99.0 / 74.4** | **Selected (+3.81% geom. 8U round-time speedup vs `s2-base`)** |
| `s2-all` | 22.28 (228.6) | 14.08 (228.0) | 100.5 / 67.0 | + `rows_wide=1`, `lane_pack=1`, `lane_steal_fix=1` (+3.54% 8U round-time) |

`s2-q3xgpu` achieved the best 8-user geometric round-time reduction (`229.1` and
`226.4 ms/R`) while keeping solo reasoning fast (`74.4 tok/s`).

## Correctness, quality, and health checks

- **In-process fixed-routing parity ([`parity.csv`](parity.csv)):** With
  `TLLX_LIVE_trace_parity=2`, `MAYA_DS4_FLY_WINDOW=0`, `skip_auto=0`,
  `room_cache=0`, and `session_swap=0` (confirmed `swaps=0`, `room_experts=0`),
  `base` vs. `q3xgpu` matched **8/8 output hashes, 8/8 token sequences, and
  8/8 FP32 top-5 log-probability fingerprints** across 32 generated tokens per
  input.
- **Checkable tasks ([`quality.jsonl`](quality.jsonl)):** **8/8 correct**, 0
  truncated, 2,813 tokens in 30.9 s (`90.9 tok/s` total across 3 clients, low
  reasoning effort).
- **Live health at 10:56 UTC:** 0 engine errors, 38/38 CPU workers pinned 1:1
  (0 collisions), 11.01 GiB host RAM available (10.98 GiB at adoption),
  163/163 MiB VRAM free per V100, 5/5 prewarm HTTP 200, admission open,
  `ledger_drift=0`.

## Protocol limits & reproduction

The before/after confirmation uses two 8-user groups and one solo prompt per
category, capped at 192 output tokens, in a single drained window (before then
after; only the Stage 2 live-switch comparison was mirrored). In `final-live`,
solo reasoning reused 57 of 58 prompt tokens. These short synthetic runs do not
measure sustained long-context (100K–262K) KV pressure across eight clients.

[Raw counters](counters.jsonl) · [Confirmation CSV](confirmation.csv) ·
[ABAB CSV](abab.csv) · [All groups CSV](groups.csv) · [Parity CSV](parity.csv) ·
[Quality JSONL](quality.jsonl)

Run `python3 analyze.py` in this directory to verify parity and regenerate the
CSV tables and chart specs, then `python3 ../../pr-charts/render.py
comparison.json roundtime.json` to rebuild the PNGs.
