# Wave 10 Deep-Dive — Forensische Bottleneck-Analyse (dl380, nach Wave 9)

Stand: 2026-12-25 · Quelle: `w125-wave9` (`gpu_trace=2`, `DS4_PP_PROF=1`, `anatomy`), `w126` (`abnahme-s.jsonl`), `dl380` `lsblk`/`free`.  
Alle Zeiten sind `[gemessen]` auf `dl380` (2× NVIDIA V100 PCIe 16GB: GPU 0 PCIe 3.0 x8 / GPU 1 PCIe 3.0 x16, 2× Xeon E5-2680 v4 56T, 157 GiB RAM, `sdc` V7 SATA/SAS SSD geteilt zwischen ZFS L2ARC `sdc2` und Engram `sdc3`).

---

## 0. Ausgangslage nach Wave 9 (`[gemessen]`)

| Workload | Wave 5 | Wave 8 Prod | Wave 9 (`w125`) |
|---|---:|---:|---:|
| **Solo `kurz` (ms/R)** | `71,8 ms` | `61,2 ms` | **`53,1–54,9 ms`** (`3+3`) / **`47,9 ms`** (`6+0`) |
| **2 User `p2` (ms/R · tok/s je User)** | `77,1 ms` · `41,6` | `68,8 ms` · `37,9` | **`60,5 ms`** · **`45,4–46,8`** (`~93 tok/s` ges.) |
| **3 User `t3` (ms/R · tok/s je User)** | `181,8 ms` · `15,4` | `110,1 ms` · `25,7` | **`80,0 ms`** · **`35,1–36,8`** (`~108 tok/s` ges.) |
| **Prefill 13.3K `lang` (warm)** | — | `1.658 tok/s` | **`1.816 tok/s`** (`7.085 ms` wall) |
| **VRAM-Experts / Qualität** | `~3.050` | `~3.210` | **`3.497`** (`40/40` Planes) · **`24 / 24`** · `0` Fehler |

---

## 1. Bottleneck #1 — ZFS L2ARC (`sdc2`) vs. Engram (`sdc3`): `6–13 ms/R` Basis + `185–240 ms/R` Stalls!! `[gemessen]`

**Befund aus `w126_abnahme_s.jsonl` + `lsblk`:**
- `/mnt/deepseek-engram/1214/DeepSeek-V4.1-Flash-1214-engram-Q6_K.gguf` (`161,28 GB`) liegt auf `sdc3` — **derselben physischen Consumer-SSD (`V7 SSD` hinter `hpsa0`) wie der ZFS-L2ARC-Cache (`sdc2`, `252,9 GB`)**!
- **Normaler kalter/halbwarmer Decode (`w126` Req 1, 5, 6, 7, 8):** `engram_ms = 5,82–10,06 ms/R` (`eg_io_ms = 6,67–11,14 ms/R`).
- **Sobald ZFS L2ARC auf `sdc2` schreibt/evictet (`w126` Req 2 & 3):**
  - Req 2: **`engram_ms = 185,13 ms/R`**, `eg_io_ms = 117,05 ms/R` → `wall_ms = 156,7 ms`!
  - Req 3: **`engram_ms = 239,95 ms/R`**, `eg_io_ms = 180,92 ms/R` → `wall_ms = 182,0 ms`!
  - **Genau diese zwei L2ARC-Stalls haben `w126 abnahme-s` von `53 ms` auf `86,1 ms` hochgezogen — NICHT `6+0`!** (Req 8 mit 6.689-Token-Kontext lief mit `6+0` sogar **`52,4 ms` inkl. `9,72 ms` Engram-I/O**, also effektiv **`~43 ms/R`** ohne Engram-Warten!)
- **Gegenprobe Cache-Hit (`w9` `rid=110`):** `eg_reads = 0,6` → **`engram_ms = 0,07 ms/R`** (**`180×` schneller**)!

**Fixes (sofort + Wave 10 + Hardware):**
1. **Sofort (schon in `w126b-wave9-prod`):** `DS4_ENGRAM_CACHE_MB=10240` (`10 GB`, `+43 %` größer!) + `MAYA_DS4_SLOT_RAM_GB=3` (netto `0 GB` Mehr-RAM) + `DS4_ENGRAM_THREADS=16` (statt 64 Threads, die die SATA-Queue mit L2ARC ertränken).
2. **Wave 10 Software:**
   - **Inkrementeller DSpark-Engram-Prefetch:** Heute startet `TLLX_LIVE_eg_early=2` nur für Token 0 (`1/6`). Wenn jeder der 5 DSpark-Draft-Token direkt nach seinem Block (`t+1,3 ms`) asynchron seinen `eg_prefetch` abfeuert, überlappt Engram-I/O die gesamten `4 ms` DSpark + Layer 0!
   - **Persistente Hot-Engram-Liste (Top-2M N-Grams beim Boot vorwärmen):** Zipf-Verteilung sorgt dafür, dass die heißesten 2–4 GB 90 %+ aller Engram-Treffer sofort ab Boot ohne einen einzigen `sdc3`-Read bedienen.
3. **Hardware (sobald neue NVMe da ist):** `/mnt/deepseek-engram` (und Slots) auf **dedizierte NVMe** trennen → trennt Engram komplett vom ZFS-L2ARC, killt **sofort `6–13 ms/R` Basis-Overhead + alle `180–240 ms` L2ARC-Stalls**!

---

## 2. Bottleneck #2 — GPU 0 schläft `+6,5 ms` (Solo) / `+12,0 ms` (2U) / `+25,3 ms` (3U) im `tp` Spin-Wait auf GPU 1!! `[gemessen]`

**Exakter Befund aus `w125` `gpu_trace=2` (gemittelt über 144 Solo-, 85 2U-, 35 3U-Schritte):**

| Phase | Solo GPU 0 | Solo GPU 1 | 2U GPU 0 | 2U GPU 1 | 3U GPU 0 | 3U GPU 1 |
|---|---:|---:|---:|---:|---:|---:|
| `attn` | `20,16 ms` | `20,06 ms` | `22,97 ms` | `22,60 ms` | `28,35 ms` | `27,73 ms` |
| `experts` | `14,49 ms` | `14,01 ms` | `19,22 ms` | `18,50 ms` | `27,75 ms` | `26,64 ms` |
| **`route` (+ `publish` auf GPU 1)** | `4,96 ms` | **`6,10 ms`** | `5,49 ms` | **`6,75 ms`** | `6,36 ms` | **`7,88 ms`** |
| **`wait` (CPU-Lane auf GPU 1)** | **`0,00 ms`** | **`4,29 ms`** | **`0,00 ms`** | **`9,39 ms`** | **`0,00 ms`** | **`21,90 ms`** |
| **`combine` (PCIe-Read auf GPU 1)** | `0,61 ms` | **`2,48 ms`** | `0,65 ms` | **`3,36 ms`** | `0,72 ms` | **`4,78 ms`** |
| **`tp` (All-Reduce + Idle-Spin!)** | **`11,60 ms`** | `5,08 ms` | **`18,52 ms`** | `6,52 ms` | **`33,64 ms`** | `8,35 ms` |

**Ursache (Architektur-Goldmine!):**
- `DS4_W4_LANE_MEMBER=1` hat die gesamte CPU-Lane-Koordination (`publish` + `wait` + `combine`) sauber auf GPU 1 (PCIe x16) geschoben.
- **ABER:** `attn` (`20,16` vs `20,06 ms`) und `experts` (`14,49` vs `14,01 ms`) sind immer noch **`50:50`** balanciert!
- Dadurch trägt GPU 1 **`+7,3 ms` (Solo) / `+13,4 ms` (2U) / `+27,5 ms` (3U)** mehr Arbeit pro Runde — und **GPU 0 wartet exakt diese Zeit völlig untätig im `tp` Spin-Wait (`+6,5 / +12,0 / +25,3 ms` totes Silizium!)**!

**Wave-10-Fixes (`100 % bit-exakt`, schlägt sofort in Solo, 2U UND 3U durch!):**
1. **Asymmetrische Attention-Heads `40:24` (`5:3` `o_groups`) + `DS4_TP_SHARES` zugunsten GPU 0 kippen (`6:3` / `5:4` → GPU 0 bekommt ~60 % der Dense/Attention/Expert-Last, GPU 1 nur ~40 %!):**
   - GPU 1 wird in `attn + experts` **`~6–9 ms` schneller**, füllt damit direkt seine `route + wait + combine`-Schuld auf, während GPU 0 die Zusatzarbeit **kostenlos in seinem toten `11,6 / 18,5 / 33,6 ms` `tp`-Spin-Wait** erledigt!
   - **Erwarteter Gewinn `[gerechnet]`:** **`-5 bis -8 ms/R`** in **Solo, 2U UND 3U** — **100 % bit-exakt**!
2. **`combine` `rp.part` als FP16 (statt FP32) über PCIe (`DS4_COMBINE_FP16`):** Halbiert die PCIe-Read-Bytes in GPU 1s `combine` (`2,48 / 3,36 / 4,78 ms` → **`-1,0 bis -2,2 ms/R`**).
3. **`publish` `req->x` als `Q8_K` (statt FP32) über PCIe (`DS4_PUBLISH_Q8K`):** `3,5×` weniger PCIe-Write-Bytes auf GPU 1 (`route` `-0,8 bis -1,2 ms`) **UND** eliminiert `XQ`-Quantisierung auf der CPU (`cpu_lane_ms` `-2 bis -4 ms`!).

---

## 3. Bottleneck #3 — Smart `6+0` (statt blindem `pipe_min_t=-1`) + Intra-Layer-Overlap `[gemessen/gerechnet]`

**Befund:**
- In `3+3` werden `attn_proj (4,86 ms) + attn_out (5,17 ms) + attn_hc (2,11 ms) + route (4,96 ms) + tp_floor (5,08 ms) = 22,18 ms` **zweimal pro Layer (80× statt 40×)** ausgeführt!
- `s-pipe60` (`6+0`) hat Solo schon auf **`47,9 ms`** (`-7,0 ms`) gedrückt, und selbst `w126` Req 8 (6.689-Token-Kontext!) lief **`52,4 ms` inkl. `9,72 ms` Engram-I/O (= `~43 ms` Compute!)**.
- **Warum es sauberer entwickelt werden muss:**
  1. `T <= 6` Deckel (große Prompt-Lookup-Fenster `T = 7..16` bleiben sauber gesplittet).
  2. **Intra-Layer-Overlap:** CPU-Lane direkt nach dem Router starten und **parallel** Shared Expert + alle VRAM-Experts (`14,5 ms` = 90 % der MoE-Arbeit!) auf der GPU rechnen — dann ist selbst bei `12 %` CPU-Misses fast die komplette CPU-Lane hinter den VRAM-Experts versteckt!
  3. Zusammen mit Bottleneck #2 (`40:24` Heads) und #1 (NVMe/10 GB Engram) fällt Solo auf **`~36–41 ms/R`** (**`~85–97 tok/s` Thinking, `~120–140 tok/s` Code!**)!

---

## 4. Bottleneck #4 — VRAM-Experts auf V100 nur bei ~8 % HBM2-Bandbreite (`14,49 ms` vs. `1,14 ms` Physik-Floor!) `[gerechnet/gemessen]`

**Befund aus `gpu_trace=2`:**
- `experts` frisst **`14,49 ms` (Solo) / `19,22 ms` (2U) / `27,75 ms` (3U)** — der **größte Einzelblock** auf der GPU!
- Dabei liest eine GPU im Solo nur `~1,15 GB` aktive VRAM-Expert-Gewichte → bei `1.008 GB/s` HBM2 sind das **`1,14 ms` Physik-Floor** (**`12,7×` langsamer als HBM2**!).
- **Warum:**
  1. `40 KiB` SMEM-Lookup-Tabellen (`iq1s_grid`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`) begrenzen V100 SM70 auf **2 Blocks/SM = 256 Threads/SM (nur 12,5 % Warp-Occupancy!)**.
  2. Jeder Block entpackt `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` mit ~25–30 INT32-Shift/Mask/SMEM-Instruktionen pro 8 Gewichte (INT32-ALU-Issue- und SMEM-Bank-Konflikt-limitiert!).
- **Wave-10-Hebel:**
  - **2-Byte-kompakte SMEM-Tabellen (`uint16` / halbierte Tabellen + `PRMT`-Entpackung) → `<= 20 KiB` SMEM → 4 Blocks/SM (doppelte Occupancy!)**
  - **Persistente / Multi-Expert-Grid-Fusion (`gate_up` + `swiglu` + `down` mit weniger Launches und weniger Tail-Wave-Verlust bei `NE=1`!)** → Ziel **`-4 bis -6 ms/R`**!

---

## 5. Bottleneck #5 — Decode `tp` All-Reduce (`5,08 / 6,52 / 8,35 ms` reiner Floor) `[gemessen]`

- Selbst ohne Idle-Spin kostet `ar2_kernel` auf GPU 1 **`5,08 ms` (Solo) / `6,52 ms` (2U) / `8,35 ms` (3U)** für 80 PCIe-x8-Synchronisationen (`63,5 µs`/Call).
- **Hebel:**
  1. Mit Smart `6+0` sinken die Solo-AR2-Calls von **80 → 40** (`-2,5 ms` direkt!).
  2. **Check `DS4_AR2_DECODE=2` (FP16 Wire) vs. `1` (FP32 Wire)** + Host-mapped-Puffer auf **NUMA-Node 1** (direkt an GPU 1 x16 statt GPU 0 x8) prüfen!

---

## 6. Bottleneck #6 — Prefill 13.3K (`7.085 ms` = `1.874 tok/s`) → Roadmap auf `2.600–3.000+ tok/s`! `[gemessen]`

**Exakter Befund aus `w125` `DS4_PP_PROF=1` (`13.281` Tokens, `7.085 ms` warm):**
- **`experts` (60 Flow-Slices): `2.990 ms` (`42,2 %`)** — GPU 0 (PCIe x8, `6,5 GB/s`) drosselt das Expert-Streaming, während GPU 1 (PCIe x16, `12,2 GB/s`) doppelt so schnell streamen könnte!
- **`attention` gesamt: `2.923 ms` (`41,3 %`)** davon:
  - `sparse`: **`841 ms`** (`11,9 %`)
  - **`attention all-reduce + HC`: `711 ms`** (`10,0 %`)
  - `Engram + mixing + projections`: `619 ms` (`8,7 %`)
  - `output`: `356 ms` | `comp + idx`: `242 ms` | `q`: `155 ms`
- **`post` (lane sum + FFN all-reduce + residual): `782 ms` GPU 0 / `939 ms` GPU 1 (`13,3 %`)**
- **`routing + shared`: `323 ms` (`4,6 %`)**

**SOFORT-HEBEL (großteils SCHON IM CODE VORHANDEN, nur noch nicht gescreent/aktiviert!!):**
1. **`DS4_W4_LINK_GBS=6.5,12.2` (asymmetrische Flow-Slices `35:65` GPU0:GPU1!):** Entlastet GPU 0s x8-PCIe-Flaschenhals beim Expert-Streaming → **`-700 bis -1.100 ms`** (`1.874 → ~2.200 tok/s`)!
2. **`DS4_AR_SLAB2=1` + `DS4_PP_AR_POST=1` (schon in `ds4_model.cu:2859, 2866`!!):** Überlappt die `711 ms` Attention-AR Slab-für-Slab mit dem nächsten Slab + fusioniert `hc_post` in FFN-AR → **`-400 bis -650 ms`**!
3. **`DS4_V7_WSYNC=1` + `DS4_ATTN_W16=1` + `DS4_INDEX_W16=1` + `DS4_FLOW_X_ROWS=1` + `DS4_PP_LASTPICK_SKIP=1` (alle schon in `ds4_model.cu`!!):** Direkt im nächsten Nachtfenster mit `DS4_PP_PROF=1` screenen → **`-250 bis -450 ms`**!
4. **Kombiniert (`[gerechnet]`):** `7.085 ms` → **`~4.800–5.300 ms` = `~2.500–2.770 tok/s` Prefill (`+35 bis +50 %`!)** — und mit NVMe fallen kalte Engram-Prefill-Lags (`916 → 619 → ~400 ms`) komplett weg!

---

## 7. Bottleneck #7 — Multi-User-Skalierung Richtung `300 tok/s` gesamt (`6–10` User)

1. **`kWin` von `16` auf `32–48` anheben** (aktuell deckelt `kWin=16` bei 3+ Usern auf ≤5 Draft-Token/User → `tok/R` fällt von `4,2` auf `2,8`).
2. **Tensor-Core-GEMM (`cuBLAS` FP16) erst ab `T >= 20..24`** (bei `T=3..6` war WMMA langsamer als `__dp4a`-GEMV; bei `T=32..48` amortisiert 1× HBM2-Read alle 8 User über `250 TFLOPS`!).
3. **`DECODE_FLOW` auf GPU 1 (x16) für Multi-Row CPU-Experts (`hits >= 3`)** + **DDR4 Broadwell-Kernels (`_mm_prefetch`, `F16C`, Multi-Row AVX2)** → halbiert CPU-Lane-Wait bei 6–10 Usern!
4. **Schärferer `Q4/Q8`-DSpark** (hebt `tok/R` im Thinking von `~3,5` auf `~4,1–4,3` — reiner Multiplikator auf jeden einzelnen ms-Gewinn!).

---

## 8. Priorisierte Reihenfolge für Wave 10 (höchster echter ms-Gewinn zuerst)

1. **P0 (Sofort, heute Abend `w126b`):** `DS4_ENGRAM_CACHE_MB=10240`, `MAYA_DS4_SLOT_RAM_GB=3`, `DS4_ENGRAM_THREADS=16` (+ später dedizierte NVMe für `/mnt/deepseek-engram`!).
2. **P0 (Wave 10A — größter Decode-Brocken, 100 % bit-exakt):** **`40:24` Attention-Heads + asymmetrische `DS4_TP_SHARES` zugunsten GPU 0** (eliminiert GPU 0s `+6,5 / +12,0 / +25,3 ms` toten `tp`-Spin!) + **`combine` FP16** + **`publish` Q8_K** → **`-6 bis -10 ms/R` (Solo, 2U UND 3U!)**.
3. **P0 (Wave 10B — Smart `6+0` + Engram-Prefetch):** `6+0` nur für `T <= 6` mit Intra-Layer VRAM-Expert-Overlap + inkrementellem DSpark-Engram-Prefetch → **Solo stabil `~38–43 ms/R`!**
4. **P1 (Wave 10C — Prefill-Turbo `1.816 → 2.600+ tok/s`):** Screening aller existierenden `DS4_W4_*` Prefill-Hebel (`DS4_W4_LINK_GBS=6.5,12.2`, `DS4_AR_SLAB2=1`, `DS4_PP_AR_POST=1`, `DS4_V7_WSYNC=1`, `DS4_ATTN_W16=1`, `DS4_INDEX_W16=1`, `DS4_FLOW_X_ROWS=1`).
5. **P1 (Wave 10D — `experts` `14,5 ms` knacken):** Kompaktere SMEM-Tabellen (`<= 20 KiB` → 4 Blocks/SM auf V100) + 24-Aufgaben-Qualitätsaudit für die 6 Wave-9-Einzel-Live-Hebel (`kv_pack`, `q6r_wide`, `index_v7=3`, `cpu_numa_fast`, `iq_gu_pass`, `dhand_f16`) um die genaue Ursache der `2/12` `length`-Cutoffs zu isolieren!
