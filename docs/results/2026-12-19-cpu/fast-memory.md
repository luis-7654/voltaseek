# w11fastmem – hot CPU experts on fast physical memory (DS4_CPU_FASTMEM)

Worker w11fastmem, 19.12.2026. Production untouched: read-only `lspci -xxx`/`dmidecode`/EDAC sysfs on dl380, read-only
mappings of the expert tmpfs (`/var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data/experts`, `PROT_READ`, no allocation)
in throw-away `--privileged --network none` busybox containers (nice 19, only while no `WINDOW.lock`), one 4 MB read of
the engine's `/proc/<pid>/pagemap` for the two recode slabs. No requests to port 8080, nothing on the GPUs.

## TL;DR

* **Hypothesis confirmed from the memory controller's own registers.** Each socket has 5 × 16 GB DIMMs on two home
  agents × two channels (HA0: 1+1, HA1: 1+2). The SAD/TAD rules interleave the first 64 GiB of each node over all four
  channels and map the **last 16 GiB of each node onto the single channel with two DIMMs**:
  node 0 slow = physical 66–82 GiB = **PFN 0x1080000–0x1480000**, node 1 slow = 146–162 GiB = **PFN 0x2480000–0x2880000**.
* **Bandwidth by region** (19 lane threads of the node, reading real expert pages): fast region **47–51 GB/s**, slow
  region **15.0–15.2 GB/s** (3.2× slower). Per expert slot it is linear in the slot's slow-page fraction f:
  52 GB/s (f≈0) → 46 (0.1) → 34–38 (0.2) → 28–29 (0.4) → 20–23 (0.6) → 17 (0.9).
* **Where the experts are:** 15.0 % (node 0) / 17.5 % (node 1) of the 2 × 57.2 GiB expert parts sit in the slow region
  (the slow regions are 100 % full; all free RAM is in the fast region). 17.6 % of the lane's raw slot traffic (census
  weights) hits slots whose slower node part has f > 0.5, 7.5 % f > 0.75. The recode (q4x) slabs are already fast
  (2.1 % / 2.7 % slow) – nothing to do there.
* **But the lane kernels are mostly compute-bound:** the engine's own IQ rows on real slots (19 threads, 32 slots cycled)
  cost, at nt=1, IQ1_S +3 %, IQ2_XXS +22/+30 %, IQ2_XS +35/+37 %, IQ2_S +38/+61 % on fully-slow slots vs fast ones;
  slots with f≈0.4 are within ±0–14 %; at nt=2 +2…+49 %, at nt=4 no penalty. Only the f→1 tail costs.
* **Switch `DS4_CPU_FASTMEM=1`** (default off, at load): probes every copied slot's read time per node, then permutes
  experts *within each layer's slots* so the most-routed ones leave slow slots (swap with the least-routed experts on fast
  slots). Same bytes on other pages → **bit-exact**, **no extra memory** (256 KB scratch per worker), tmpfs records
  re-published so later restarts reuse the new placement. `=2` = measure and report only.
* **The probe works without privileges:** the engine's timing probe run read-only on the live tmpfs correlates with
  the PFN ground truth at r = 0.95 / 0.92 (cost ≈ 0.87 + 1.75 f), 2 passes over half the layers in 1.4–1.8 s.
* **Expected gain (offline simulation with the real PFN map + census, default THR 1.7):** traffic on slots with
  f>0.5 17.6 % → 0.5 %, 1473 swaps (25 GB moved once). Modelled lane kernel time **−2.6 % at nt=1** (≈ −1 % at nt=2, 0 at nt≥4);
  decode end-to-end ≈ **+0.2…1 %** depending on how much of `cpu_lane_ms` (35.7 ms of an 84 ms step) is visible.
  Small but free; prefill unaffected.

## 1. Evidence for the slow region

### 1.1 Memory controller configuration (read-only)

`pci_sad_tad.txt` = `lspci -xxx` of the CBo SAD (ff:0f.4) and the four home agents (ff/7f:12.0/12.4), decoded with the
`sb_edac` field layout (Haswell/Broadwell: SAD limit bits 6–25 <<26, interleave list 8×4 bit; TAD limit bits 12–31 <<26,
socket ways bits 10–11, channel ways bits 8–9):

| SAD rule | physical range | targets |
|---|---|---|
| 0 | 0 – 66 GiB (64 GiB RAM + 2 GiB MMIO hole) | socket 0, HA0/HA1 alternating (4-way with 2 ch each) |
| 1 | **66 – 82 GiB** | socket 0, **HA1 only** |
| 2 | 82 – 146 GiB | socket 1, HA0/HA1 alternating |
| 3 | **146 – 162 GiB** | socket 1, **HA1 only** |

TAD of socket 0 HA1 (7f:12.4): 66–82 GiB `chways=1 tgt=ch1`; socket 1 HA1 (ff:12.4): 146–162 GiB `chways=1 tgt=ch0`.
EDAC sysfs: socket 0 HA1 ch1 and socket 1 HA1 ch0 are exactly the channels with 2 DIMMs; all DIMMs 16 GB 1R
DDR4-2400 running at 2133 MT/s (`dmidecode -t 17`). One DDR4-2133 channel = 17 GB/s peak.

### 1.2 Bandwidth vs physical address (`fastmap bw`, `out_bw1.txt`)

Real expert pages (layers 0–11 of the tmpfs, read-only), grouped by PFN, read by the node's 19 lane CPUs
(node 0: 0-12,28-33; node 1: 14-26,42-47), best of 3, 256 MB each:

| node | fast-region pages | slow-region pages | slots f≈0.02 | 0.10 | 0.20 | 0.30 | 0.40 | 0.6 | 0.86–0.9 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 47.1 GB/s | 15.0 GB/s | 51.1 | 45.9 | 33.9 | 30.5 | 27.9 | 19.8 | 17.0 |
| 1 | 51.4 GB/s | 15.2 GB/s | 52.5 | 45.9 | 37.6 | 34.2 | 29.3 | 22.8 | 16.6 |

Read time of a slot ≈ fast × (1 + 2.4 f). (The earlier membw "17–24 GB/s chunks" were 64 MB chunks with mixed f.)

### 1.3 Where things are (`fastmap free`, `fastmap slots`; `out_free.txt`, `slots.tsv`)

kpageflags scan (GiB): node 0 slow region: 9.77 tmpfs + 4.69 anon, **0.01 free**; node 1 slow: 10.44 tmpfs + 3.93 anon,
0.02 free. All free memory (2.4 / 6.5 GiB) is in the fast regions. Expert parts: node 0 15.0 % slow, node 1 17.5 %
slow; node-1 parts also have 113 k pages (442 MB, 0.8 %) on node 0 (remote). Per-slot f histogram (deciles, node 0):
8581 / 1788 / 1249 / 848 / 571 / 344 / 243 / 246 / 185 / 173. The two nodes' f are nearly independent (both > 0.5:
201 slots, only one: 2108).

### 1.4 Kernel-level cost (`iqfast`, `out_iqfast1.txt`, `out_iqfast2.txt`)

`iqfast.cpp` = `tests/ds4_iq1_bench.cpp`'s pool and job shape (64-row jobs, gate/up then down) on a node's half of an
expert, but the weights are **real tmpfs slots** chosen by PFN (fast f<0.02, mid 0.3–0.6, slow f>0.9; 32 slots cycled,
> L3), the lane's own row functions (`iq1s_rows_n`, `iq_cpu_rows` with `MAYA_DS4_IQ2_FAST=1 MAYA_DS4_IQ2_SELECTIVE=1`).
µs per expert-half, node 0 / node 1:

| type (traffic share) | nt=1 fast | nt=1 mid | nt=1 slow | nt=2 fast/slow | nt=4 fast/slow | raw read fast/slow |
|---|---|---|---|---|---|---|
| IQ1_S (25 %) | 177 / 250* | 175 / 168 | 182 / 180 | 226/207, 217/206 | 359/313, 344/305 | 50 / 162 µs |
| IQ2_XXS (46 %) | 194 / 200 | 199 / 187 | 236 / 259 | 232/252, 245/255 | 338/302, 357/311 | 61 / 214 µs |
| IQ2_XS (17 %) | 190 / 207 | 201 / 213 | 260 / 280 | 254/271, 263/267 | 363/336, 383/334 | 69 / 242 µs |
| IQ2_S (11 %) | 208 / 220 | 224 / 250 | 287 / 355 | 250/289, 237/352 | 356/332, 316/381 | 100 / 299 µs |

(*outlier.) The rows run at 13–19 GB/s, so they hide reads up to roughly f≈0.45; the penalty appears when the read time
approaches the compute time. Caveat: the bytes differ between the sets (real slot contents read as IQ data), so
±10 % between sets at nt≥2 is content/noise, not memory.

### 1.5 Hotness

Engine: `prof` (`expert-profile.bin`, routing hits per layer×expert). Census 19.12 01:57 (`census.csv`, 1.19 M lane
calls): top 1000 of 13 921 CPU experts = 46 % of raw slot bytes, top 2000 = 66 %, top 4000 = 88 %. Raw slot bytes by
type: IQ2_XXS 46 %, IQ1_S 25 %, IQ2_XS 17 %, IQ2_S 11 %; recode slab only 4.1 % of the lane's bytes.

## 2. How the engine holds the CPU experts (read in /cl3-src)

* `copy_experts()` (ds4_model.cu ~11766): with `DS4_COPY_DIR=/ram/experts` (`ds4_copy_cache.hpp`) every layer has two
  tmpfs files `<il>.<node>` of equal slots (`part` = that node's rows of gate/up/down, 3.5–4.9 MB), mapped `MAP_SHARED`
  and `mbind(MPOL_PREFERRED)` to the node (`os::prefer_node`). The lane computes straight from these pages
  (`ram_part[slot][X]`), `l.ram[e]` = slot. 4 KB pages (`shmem_enabled=never`, `MAYA_DS4_ARENA_THP=0`), no mlock.
* Reuse: `<il>.index` holds one tag per slot (expert + CRC32C of both parts); `plan()` keeps hits where they are.
  Slots are therefore fixed physical memory across restarts; which expert sits where is free to choose.
* Recode cache (`MAYA_DS4_Q4X_GB=2`): 1 GiB anonymous slab per node (`node_map`), hottest 142–161 CPU experts recoded.
* Hotness: `prof` from `expert-profile.bin` (also drives the copy order and the recode preload); live counts via
  `DS4_LANE_CENSUS`.

## 3. Design and switch

Not a new pool: the slow regions are full and only ~9 GB is free, so a copy of hot experts would need memory that is not
there (or a hole punched into the reuse cache). Instead a **permutation inside each layer**: the slots of a layer have the
same size and layout, so two experts can trade slots; the hot one gets the fast pages, the cold one the slow pages.

`fastmem_place()` (new, called at the end of `copy_experts()` before `copy_mode = true`, so before pinning, recode
preload and pools; patch `w11fastmem.patch`, new `src/ds4/ds4_fastmem.hpp`, `tests/ds4_fastmem_test.cpp`):

1. **Probe** (both nodes at once): a temporary pool per node on that node's cores reads every occupied slot's node-X
   part (64 KB jobs) and times it; best of `DS4_CPU_FASTMEM_PASSES` (2). Cost of a slot = max over nodes of
   time / node median (a call waits for both nodes). No privileges needed (production has no CAP_SYS_ADMIN, so PFNs are
   not readable in the container; the probe measures what matters directly, including remote pages).
2. **Plan** (`fastmem::plan_layer`): slots with cost > `DS4_CPU_FASTMEM_THR` (1.7 ≈ f > 0.47, where the IQ2 rows
   start to lose time) are slow. Per layer the
   hottest occupants of slow slots pair with the coldest occupants of fast slots while strictly hotter; all pairs
   ranked by (Δweight × Δcost); `DS4_CPU_FASTMEM_MAX` caps the count. Spare/free slots are never touched.
3. **Move** in batches of 32 swaps: tmpfs records of the batch invalidated → each node's parts swapped by that node's
   threads in 256 KB pieces through a per-thread scratch → `l.ram` updated → records re-published (CRC of both parts).
   A crash mid-batch leaves ≤ 64 invalid slots (≤ 0.55 GB refill, well inside `DS4_COPY_REFILL_MB=8192`).
4. `DS4_CPU_FASTMEM_VERIFY=1`: CRC32C of every moved expert before and after, mismatches counted in the log.
   `DS4_CPU_FASTMEM_DUMP=<file>`: TSV of slot, layer, expert, weight, cost, per-node ms.

One log line: `ds4: DS4_CPU_FASTMEM=1: N copied slots probed in x s (node 0 … GB/s, n slow; …); routing weight on slow
slots a % -> b %: k swaps (… GB moved in … s)`.

Not live-switchable: it moves data once at load; afterwards nothing runs (no per-token cost). Going back to the old
binary is safe – it finds the experts by checksum – and keeps the better placement.

| env | default | meaning |
|---|---|---|
| `DS4_CPU_FASTMEM` | 0 | 1 = probe + move, 2 = probe + report only |
| `DS4_CPU_FASTMEM_THR` | 1.7 | slow if read time > THR × node median |
| `DS4_CPU_FASTMEM_PASSES` | 2 | probe passes (min taken) |
| `DS4_CPU_FASTMEM_MAX` | all | max swaps (largest gain first) |
| `DS4_CPU_FASTMEM_VERIFY` | 0 | CRC before/after every move |
| `DS4_CPU_FASTMEM_DUMP` | – | per-slot TSV |

(`MAYA_` prefix also accepted, via `ds4_env`.)

## 4. Memory budget

No growth: the experts stay in their tmpfs pages (122.3 GB), only contents move. Transient: two pools (≈26 threads) with
≤ 256 KB scratch each (≈ 7 MB), the probe arrays (< 1 MB). Load time (measured probe rate, estimated moves): probe 2
passes over all slots ≈ 3–3.6 s (1.4–1.8 s measured for half the layers); first run ~1.5 k swaps (25 GB memcpy,
NUMA-local) ≈ 3–4 s + CRC republish ≈ 2 s;
later restarts only the probe plus the few swaps from profile drift. `DS4_CPU_FASTMEM_PASSES=1` halves the probe.

## 5. Expected gain (`sim.py`, `analyze.py`)

Offline with the real PFN map (`slots.tsv`), census weights and the probe's measured cost model
(`out_probe.txt`: cost = 0.87 + 1.75 f, slot cost = the larger node's):

| | traffic on slots f>0.5 | f>0.75 | kernel-time model (nt=1) |
|---|---|---|---|
| now | 17.6 % | 7.5 % | 1.0273 |
| THR 1.5 (2144 swaps, 37 GB moved) | 1.2 % | 0.6 % | 1.0019 |
| **THR 1.7 (1473 swaps, 25 GB) – default** | **0.5 %** | **0.24 %** | **1.0009** |
| THR 2.0 (962 swaps, 17 GB) | 7.2 % | 0.05 % | 1.0051 |

Probe vs ground truth (`probe.cpp` = the engine's probe loop, 14 threads on the node's first siblings, 2 passes,
layers 0–19 read-only): node 0 median 45.6 GB/s, node 1 43.6 GB/s; median cost by f bin 0.89 (f<0.05) → 1.19 (0.2)
→ 1.58 (0.4) → 1.80 (0.5) → 2.11 (0.65) → 2.54 (f>0.75); r = 0.947 / 0.924. At THR 1.7 nearly every slot with
f > 0.55 is caught, very few with f < 0.35 (p90 of f 0.25–0.35 is 1.50–1.54).

Kernel model: penalty 0 below f=0.45 rising linearly to +30 % at f=1 (IQ2 at nt=1; traffic-weighted mix measured +24 %).
→ lane compute −2.6 % at nt=1, about −1 % at nt=2, 0 at nt≥4 (prefill). Decode anatomy (19.12): `cpu_lane` 35.7 ms of an
84 ms step, overlapping the GPU; if fully visible 0.9 ms (+1.1 % tok/s), half visible ≈ +0.5 %, hidden 0. Honest
summary: a small, free, lossless gain; the real bandwidth loss (3×) is mostly hidden by the compute-bound IQ rows.

Upper bound for comparison (not proposed): the slow regions disappear only with balanced channels (4 or 8 DIMMs per
socket); removing a DIMM per socket would cost 32 GB, adding 3 per socket is a purchase – both Luis' call.

## Build

`ds4-ref-build:/w11fastmem-build/maya-ds4`, **sha256 `7879704216b69c505d9759b12f956f4a99c175f75b2b855245bd9b883023531b`**
(build.sh flags, `/w11fastmem-src` = `/cl3-src` + `w11fastmem.patch`; patch dry-run applies cleanly to `/cl3-src` with
`-p1`). Note: the container has a 6 GiB memory cgroup; with w10lane building at the same time two `ptxas` runs were
OOM-killed inside that cgroup (19:07, 19:24 – production unaffected, cgroup-local); the remaining objects were built with
`-j1`. `tests/ds4_fastmem_test.cpp` (planner + the swap pattern on buffers, bit-exact check): OK with g++-13
(`out_fastmem_test.txt`). The engine-level path (`fastmem_place`) needs the GPUs to load and is therefore untested on
the engine itself – see the plan below; its probe loop was validated standalone (`probe.cpp`, `out_probe.txt`).

## 6. Test plan for the GPU window

1. Build sha below; candidate = production env + `DS4_CPU_FASTMEM=2` first: check the log line – medians ≈ 40–50
   GB/s per node, ≈ 0.5–0.8 k slow slots per node, ≈ 1.5 k swaps planned, weight on slow slots → ≈ 0–1 %.
2. `DS4_CPU_FASTMEM=1 DS4_CPU_FASTMEM_VERIFY=1 DS4_CPU_FASTMEM_DUMP=/tmp/fm.tsv`: expect `0 checksum mismatches`,
   load +8–12 s on this first run; note `expert tmpfs: x/y hits` unchanged.
3. Parity: same prompts/seeds as `parity.py` against the baseline binary (greedy tokens and logprobs must be identical –
   only placement changed).
4. Restart once more with `=1`: expect few swaps (placement persisted) and probe-only load overhead.
5. Speed: ABAB solo decode (≥500 steps per block, same contexts), compare `cpu_lane_ms` (anatomy), output tok/s;
   optionally `DS4_IQ_STATS_EVERY=128` for iq_node time. Expect lane −1…−2.5 %, tok/s +0.2…1 %. Prefill unchanged.
6. Offline cross-check (no window needed): `fastmap slots …` after the move → traffic share on f>0.5 slots ≈ 1 %.

## 7. Risks

* Probe noise at load (other host load) → some useless swaps; harmless (lossless), costs load time only.
* First run with `=1` rewrites ~25 GB (≈1.5 k swaps) inside the production tmpfs (records invalidated/re-published per batch);
  a kill in that phase costs ≤ 0.55 GB of disk refill on the next start. The tmpfs stays consistent by checksum.
* Load time +8–12 s first time, +3–4 s later (probe). `DS4_COPY_MBPS`/HDD limits are not involved (memory only).
* Hotness from `expert-profile.bin`; if live routing drifts, placement is slightly off until the next restart.
* Gain is small (see 5); measure before adopting.

## Files

* `w11fastmem.patch` – `diff -ruN` vs `/cl3-src`, apply with `-p1`: `src/ds4/ds4_model.cu` (+`fastmem_place`, call in
  `copy_experts`), new `src/ds4/ds4_fastmem.hpp`, new `tests/ds4_fastmem_test.cpp`, `CMakeLists.txt` (test target).
* `src/` – copies of the new files. `edit/` – the edited ds4_model.cu.
* Tools: `fastmap.c` (free / slots / bw / pid), `iqfast.cpp` (kernel on real slots), `probe.cpp` (the engine's probe vs
  PFN truth), `layout.sh`, `analyze.py`, `sim.py`. Static binaries also in dl380:/root/claude24/w11fastmem/.
* Outputs: `pci_sad_tad.txt`, `out_free.txt`, `slots.tsv`, `out_bw1.txt`, `out_iqfast1.txt`, `out_iqfast2.txt`,
  `out_q4xslab.txt`, `out_probe.txt`, `out_fastmem_test.txt`, `build-tail.txt`.
