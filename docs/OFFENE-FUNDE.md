# Offene Funde — Volta SM70 GPU-Audit, CUBIN-Forensik & Real-World-Engpässe

> **Resolution status (Jan 2, 2027 · Voltaseek Final, [PR #100](https://github.com/luis-7654/voltaseek/pull/100) + [PR #101](https://github.com/luis-7654/voltaseek/pull/101), `cff3d68`):**
> This historical Jan 1 audit (`F01–F76`) drove the Voltaseek Final release. Since it was written, the following items have been **resolved and shipped live on `main`**:
> - **P0 concurrency & stability:** `F44`/`F74` (VMM/checkpoint transaction safety), `F60` (slot identity includes shard metadata & prefix epoch), `F68` (separate CPU service completion), `F69` (64-bit lane generations), `F70` (AR2 progress ABA clear), `F71` (48-flag mirror), `F72` (separated PCIe status), `F73` (atomic cache switch).
> - **SM70 & build fixes:** `F06` (indexer query quant reuse & coalesced block-max), `F07` (paired `sparse_v2` splits & conflict-free KV staging), `F10` (mHC norm reuse), `F34`/`F64` (slimmed SM70-only CUDA target with Broadwell host flags), `F48` (online prefill `DS4_PREFILL_ONLINE=1`), `F53` (ring SWA `S=1` fast path under `sparse_v2=5`).
> - **Broadwell AVX2 CPU lane (`F55–F58`):** 74-B `BlockIq1x`, `q3x` `lut1`, 2-row `gate+up`/`down`, bit-exact AVX2 SwiGLU, epoch cache, lock-free `Pool` (PR #100).
> - **VRAM & live quick wins:** Dynamic KV↔expert VMM lending (`TLLX_LIVE_vram_vmm_lend=1`, +279 live VRAM experts), +24 fixed VRAM experts (`DS4_DRAFT_SEED_GPU1=1`, `DS4_VRAM_SCRATCH=3`, `DS4_VRAM_ARENA=3`), `DS4_VISION_FP16_TC=1`, `MAYA_LOOP_GUARD_MEMO=1`, and verified lossless live switches.
> - **Intentionally left out after measurement:** AR2 transport/post split, Broadwell `width=4`, whole-trunk CUDA Graphs, `MAYA_DS4_Q4X_INPLACE`, `MAYA_DS4_DECODE_FIRST`, `TLLX_LIVE_lane_l3_pf`, `TLLX_LIVE_index_tp2`.

**Stand:** 2027-01-01 · **Auditierte Basis:** `main` (`d848e9b`, PR #99, Git-Tree `c3e20b0ecf16`, CUDA 12.9.1) · **Produktionsprofil:** 2× Tesla V100-PCIE-16GB (`sm_70`, 250 W, 1053 MHz HBM2 ≈ 1.008 GB/s, GPU0 PCIe Gen3 ×8 / NUMA 0, GPU1 PCIe Gen3 ×16 / NUMA 1, `SYS` über QPI ohne P2P), 2× Xeon E5-2680 v4 (38 gepinnte Worker), `5 × 512K`, `DS4_PAGED_KV_MB=1536`, 60 GiB NVMe-Slot-Cache, DeepSeek-V4.1-Flash `UD-IQ1_M`.

> **Epistemische Kennzeichnung:**
> - **`[Gemessen]`** — direkte Hardware-/Engine-/Produktionszähler (ohne Anfrageinhalte).
> - **`[Binary-Fakt]`** — direkt aus den extrahierten SM70-ELF-CUBINs des laufenden Produktiv-Binaries via `nvdisasm 12.9` ausgelesen (2.659 Kernelvarianten).
> - **`[Code-Befund]`** — direkt im aktiven Live-Codepfad gegen die laufende Konfiguration verifiziert.
> - **`[Schätzung]`** — analytische Roofline-/Auswirkungsrechnung (vor isolierter A/B-Messung auf der Zielhardware).
>
> **Abgeschlossene unabhängige Audits (21/21 komplett; alle gegen Live-Env, `live_tune.env` & `nvdisasm 12.9` gegengeprüft):**
> - **Audit 1 (Neon Extra):** Real-World-Wall-Clock-Zerlegung + erster Decode-SM70-Audit
> - **Audit 2 (Neon Low 1):** Attention / MLA / Paged-KV / Prefill-DMA / DSpark-Drafter
> - **Audit 3 (Neon Low 2):** Quant-, Dense- & GPU-MoE-Kernels (`Q6_K_R`, `Q8_0_R`, `Q5_K`, `IQ1`/`IQ2`)
> - **Audit 4 (Neon Low 3):** Layer-Inventur, Kernel-Fusions, Flag-Konflikte & CUDA-Graph-Bauplan
> - **Audit 5 (Astra Max):** **CUBIN-/SASS-`nvdisasm`-Binary-Forensik**, Gegencheck aller Vor-Audits & Clean-Architecture-Blueprint
> - **Audit 6 (Neon Low 4):** SWA, TopK, mHC/Norms, Router/Grouping & Engram-Glue-Kernels
> - **Audit 7 (Neon Low 5):** 16-GiB-VRAM-Budget, Prefill-WMMA & NVCC/Server-Fixkosten
> - **Audit 8 (Neon Low 6):** CPU-Lane, Recode-Cache, Mailbox/Pool-Work-Stealing & NUMA/HugePages
> - **Audit 9 (Neon Low 7):** Scheduler, 6s-Stream-Pausen, Session-Swap, Engram & PR-#99-Telemetrie
> - **Audit 10 (Neon Low 8):** SWA (`attn_win`), YOCO-Compression, SwiGLU & übrige GPU-Hilfskernels
> - **Audit 11 (Neon Low 9):** Broadwell-AVX2/FMA-Inner-Loops (`IQ1`/`IQ2`/`q3x`/SwiGLU)
> - **Audit 12 (Neon Low 10):** `server.py` / Tokenizer / IPC & `UD-IQ1_M-abliterated`-Switch-Check
> - **Audit 13 (Neon Low 11):** Quantitatives SM70-Roofline- & ms-Budget-Modell (1U–5U & 4K–512K)
> - **Audit 14 (Neon Low 12):** 280s-Kaltstart/Prewarm & Hot-Path-Alloc/Lock-/RSS-Audit
> - **Audit 15 (Neon Low 13):** Thinking-Phase (`71,9 %` Solo), Speculative-Policy & Multi-User-Lookup
> - **Audit 16 (Neon Low 14):** Totcode, 2.659-Varianten-Bloat, Modularisierung & Offline-Test-Matrix
> - **Audit 17 (Astra XHigh):** **Vollzählung aller 2.658 DS4-CUBINs (`nvdisasm`), Concurrency-/Fence-/ABA-Bugs (F68–F76) & Phase-0/1-Spec**
> - **Audit 18 (DeepSeek Standard Low):** Pre-Flight-Check der 13 Null-Code-Quick-Win-Schalter (Live/Boot & Bitgleichheit)
> - **Audit 19 (Neon Low 15):** Engram-I/O, NVMe-Cache, Prefetch & `w15/engram`-Flags
> - **Audit 20 (Neon Low 16):** Expert-Placement, Dynamic-Cache, Recode-LRU & Lane-Bands
> - **Audit 21 (Neon Low 17):** `PrefixDisk`/Storage-Engine, `loop_guard.py`/`telemetry.py` & `ds4_vision.cu` SM70

---

## 0. Real-World-Basis & Binary-Fakten `[Gemessen]` + `[Binary-Fakt]`

### 0.1 Reale Agent-Wall-Clock-Verteilung (`[Gemessen]`)
- **End-to-End-Wall-Clock (7 Tage, `n = 13.562` Jobs / `68,7` User-Stunden; bestätigt nach 5×512K-Wechsel, `n = 509`):**
  - **Decode:** **`76,2 %`** (Solo-Decode besteht zu **`71,9 %`** aus `phase=thinking` mit nur `3,46 tok/R` / `49,2 %` MTP-Akzeptanz vs. `5,57 tok/R` / `72,7 %` in `phase=other`).
  - **TTFT / Prefill:** **`17,8 %`** (davon **30,0 %** Warm-Medium-Deltas `200–2K` neue Tokens mit nur `368 tok/s` effektiv, **30,4 %** Partial-Misses, **8,4 %** Tiny-Deltas `<200` Tokens mit `88 tok/s`).
  - **Queue / Bridge / Settle / Overhead:** **`6,0 %`** (echtes Queueing `≥ 15 s` nur `1,2 %`; Median-Fixkosten `679–763 ms`/Turn).
- **Reale Parallelität (Nutzerzeit nach 5×512K-Umstellung):** **`94,8 %`** bei **1–3 gleichzeitigen Nutzern** (`44,6 %` 1U, `38,0 %` 2U, `12,2 %` 3U; `5,2 %` 4U, `0 %` 5U).
- **Reale Kontextlänge:** **`64 %`** der Wall-Clock laufen bei **64K–240K** Kontext (Median ~110K–124K, P90 ~198K–204K).
- **Live-GPU-Profil (`nvidia-smi dmon` unter Last):** GPU0 **`95–99 %` SM / `18–28 %` Mem / `95–134 W`**, GPU1 **`94–97 %` SM / `17–28 %` Mem / `100–131 W`** bei **~91–94 % VRAM-Experten-Hitrate** und `45,9–50,1 ms/R` (1U-HBM2-Roofline `~8,8 ms/R` für ~7,9 GB/GPU).

### 0.2 SM70-CUBIN-Ressourcen ausgewählter Live-Kernels (`nvdisasm 12.9`, `[Binary-Fakt]`)

> **Wichtige Warnung aus dem Binary-Audit:** Viele anspruchsvolle Quant-/WMMA-Kernels (`gpuexp_iq1_lut4_ne4`, `q6r_pair<6,true,192>`, `sparse_v2_pair`, `hc_msn_kernel<uint16_t>`) sind im ausgelieferten SM70-Binary **komplett framefrei (`0 B` Stack, `0 LDL/STL`)**. Dagegen haben pauschale 64-Register-Varianten (`q6r_pair<6,false,192>` / `<6,true,32>`) **224–256 B Stackframes und `84–87` LDL / `76–80` STL** → kein pauschales `-maxrregcount` setzen!

| Kernel (Live-Binary `ae905d11100d`) | Regs/Thr | SMEM (B) | Stack (B) | Stat. `LDL / STL` | Befund |
|---|---:|---:|---:|---:|---|
| `ar2_one_kernel<true,true>` | **120** | 0 | 0 | 0 / 0 | 61.440 Regs/CTA (94 % eines SM!) |
| `sparse_v2_pair_kernel<RingWin>` | **124** | 1.280 + 43.008 | 0 | 0 / 0 | 128 HMMA, 4-Wege-SMEM-Bankkonflikt (`STS.128`) |
| `sparse_attn_v7_kernel<true,true,true>` | 85 | 128 + **95.232** | 0 | 0 / 0 | 1 CTA/SM (25 %), liest & dequantisiert K=V **2×** |
| `sparse_v2_combine_kernel<true>` | 64 | 928 | **32** | **36 / 24** | 50,2 KB Codegröße (unfusioniert: `0 B` Stack, 12,7 KB) |
| `index_score_dp4a_v7_kernel` / `wide<true>` | 96 / 101 | 14.464 / 28.672 | 0 | 0 / 0 | 25–31 % Occ.; quantisiert 16-KiB-Query **4.096×** bei 512K |
| `topk_merge_kernel` / `topk_seg_kernel` | 32 / 32 | 3.008+65K / 1.440 | **40 / 24** | **18/18** / 5/3 | 1 CTA/Query, 18 Barrieren im Merge |
| `hc_msn_kernel<uint16_t>` | **64** | 576 | **0** | **0 / 0** | Framefrei, aber **24×** redundante Normberechnung! |
| `gpuexp_iq1_lut4_ne4` / `gpuexp_ne4<IQ2_XXSR>` | 115 / 122 | 40.960 / 32.896 | 0 | 0 / 0 | Framefrei (160 DP4A), aber 32-KiB-SMEM-Copy je CTA & Re-Read ab `ne>4` |
| `q6r_pair_kernel<6,true,192>` | 121 | 41.472 | 0 | 0 / 0 | Framefrei; aber 4.040 CTAs = 139,6 MB Staging im LM-Head |
| **`xfer_put_kernel` / `xfer_get_kernel`** | 28 / 30 | 0 | **104** | **21 / 13** | **13 `STL.64` pro Thread** (bis 1,7 MB priv. Stores/Launch!) |
| **`finish_kernel<false,5>`** | 31 | 160 | **32** | **90 / 60** | **93,3 KB** Codegröße (dynamische Zweige in `finish_vec`) |
| **`kv_rows_kernel<2,true,true>`** | 28 | 160 | **32** | **45 / 30** | **50,9 KB** Codegröße + unnötiger `ext`-HBM2-Roundtrip |
| **`engram_gate_tp2_pack` / `apply`** | 50 / 32 | 160 / 0 | **72 / 80** | **3/9** / **5/10** | Skalar + wiederholte PCIe-Gate-Reads |
| **`sampler_kernel<3,true>` / `<2,true>`** | 60 / 32 | 12.832 | **1.024 / 1.056** | **35/22** / **69/44** | **207 DADD / 311 DFMA / 33 DMUL** (FP64), `double[64]` |
| `verify_multi_kernel` *(aktuell AUS)* | **40** | 14.112 | **0** | **0 / 0** | Framefrei, durch `qcal_mode=1` gesperrt! |
| `markov_sample_pick` vs. `_dyn` | — / 72 | — | **512** vs. **0** | — | `_dyn` framefrei, behält aber `272` FP64-Ops (`draft_pick`: `272` FP64 + 4× `div_f64`) |
| `set_tc_kernel<IQ2_SR, RM2>` (`LDX40` vs. `LDX32`) | **143** vs. **124–127** | 29K vs. 45,6K | 0 | 0 / 0 | `LDX40` hart auf 1 CTA/SM; `LDX32` (`ppexp_x32`) kann 2 CTAs/SM; RM4 bis **231 Regs** |
| `kv_rows<32,false,false>` *(Fallback)* | — | — | **32** | **1.161 / 774** | **1.172.096 B** Maschinencode (größter DS4-Abschnitt; 79 Abschnitte > 64 KiB, 226 mit Frame) |
| `mv_reg<8,3>` / `mv_heads_reg<8,3>` | **255** | 0 | **96 / 56** | 24/24 · 13/13 | Architektonisches Registerlimit erreicht (aus Auto-Auswahl ausschließen) |
| `route_pair_group_kernel` | 38 | — | 0 | 0 / 0 | **83.712 B** Code (3 inline Kopien des Atomic-Abschlusses, 15 `MEMBAR`, 29 `CALL`) |

> **Vollzählung aller `2.658` DS4-Codeabschnitte (Audit 17, `nvdisasm 12.9.88`):** `956` > 64 Regs, `420` > 96 Regs, `241` > 120 Regs, **`226` mit Stackframe (`LDL/STL`)**, **`79` > 64 KiB Code**, `333` HMMA, `1.780` `IDP.4A`, `237` `LDG.E.EF`, `32` FP64 (`DADD/DMUL/DFMA`). **Zusatzfund:** `gpuexp_ne4<122>` (`IQ2_SR` Gate/Up) existiert im Binary nicht (`ds4_gpuexp.cuh:249-285`; Down unterstützt `IQ2_SR`).

### 0.3 Quantitatives 80/20-Pareto-Budget (`1U–5U` & `4K–512K`, Audit 13) `[Gerechnet]` + `[Schätzung]`

| Last (~128K) | HBM2-Floor (`1.008 GB/s`) | PCIe-Floor (`GPU0 ×8`) | Broadwell-CPU-Floor | **Ist-Wall** `[Gemessen]` | **Clean-SM70-Ziel** `[Schätzung]` |
|---|---:|---:|---:|---:|---:|
| **1U (`T=6`)** | `5,9 ms` | `4,8 ms` | `~7,5 ms` | **`46 ms/R`** | **`~19–22 ms/R`** |
| **2U (`T≈5–7`)** | `6,4 ms` | `5,6 ms` | `~9,5 ms` | **`50 ms/R`** | **`~22–25 ms/R`** |
| **3U (`T≈8–10`)** | `7,5 ms` | `7,4 ms` | `~13,0 ms` | **`63 ms/R`** | **`~28–32 ms/R`** |
| **4U (`T=24` → `10–12`)** | `11,8 ms` | `16,5 ms` | `~26,0 ms` | **`135 ms/R`** | **`~38–45 ms/R`** *(mit F14)* |
| **5U (`T=30` → `13–15`)** | `13,2 ms` | `20,2 ms` | `~32,0 ms` | **`~155 ms/R`** | **`~44–52 ms/R`** *(mit F14)* |

- **Kontext-Skalierung Attn-Core (Indexer + Sparse + SWA, `T=6` Solo):** `4K`: `4,2 → 1,1 ms` · `128K`: `6,8 → 1,7 ms` · `256K`: `8,7 → 2,0 ms` · **`512K`: `12,4 → 2,6 ms`** (`F06` liest bei 512K aktuell `~4,2 GB/R` statt `0,54 GB/R`!).
- **Die ~14 Decode-Kernfunde (>80 % des echten ms/R-Gewinns):**
  - *Broadwell-CPU-Lane (`~10–17 ms/R` auf 1U–3U):* **F01, F18, F35, F36, F55, F56, F57**
  - *Launch/Sync/Graphs (`~5–9 ms/R`):* **F04, F50, F02**
  - *Long-Context-Attn, MoE, Drafter, Sampler & 4U (`~7–12 ms/R` 1U–3U; `+55–75 ms/R` 4U/5U):* **F06, F07+F53, F08+F19, F11, F12, F14**
- **Die 5 Non-Decode-Kernfunde (End-to-End-Agent-Time & Stabilität):** **F44** (P0 VMM-Stabilität), **F13** (23 % Prefill-Reuse, 0 LOC), **F38** (6s-Pausen weg, 0 LOC), **F15+F39** (Async-Slot-Save/Admit), **F48** (1-Pass-Prefill-Attention).
- **Hygiene / `< 0,2 ms/R` im Decode:** **F22, F29, F30, F37, F43, F54** (Teile), **F58** (Teile) — sauber für Codequalität, aber erst nach den Kernfunden priorisieren.

---

## 1. P0 — Betriebsstabilität, Dauerbetriebsfestigkeit & Concurrency

### F44 / F74 · Physische KV-Kapazität (`5 × 512K` vs. `1.536 MiB` Pool) & lückenhafte VMM-/Checkpoint-Transaktionen (`R7`)
- **Status:** offen (P0) · **Quelle:** Audit 5 & Audit 17 (`R7`) · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:2305-2318`, `8227-8248`, `8570-8585`, `17156-17260`, `17306-17327`, `17623-17656`, `engine/src/ds4/ds4_vmm_kv.hpp:84-96`, `117-148`, `295-345`
- **Befund:**
  1. Ein voll belegter 512K-Slot braucht exakt **238 2-MiB-Seiten = `476 MiB/GPU`** (`3` volle Slots = `1.428 MiB`, `4` = `1.904 MiB`, `5` = **`2.380 MiB`** gegenüber **`1.536 MiB`** Pool → `844 MiB/GPU` überbucht).
  2. Schlägt in `kv_ensure()` eine spätere Region-Reservierung fehl, werden vorher vergrößerte Regionen desselben Aufrufs **nicht gemeinsam zurückgerollt**; `ds4_vmm_kv.hpp:336-345` ignoriert den Rückgabewert von `cuMemUnmap`.
  3. **Neu aus Audit 17 (`R7`):** `ds4_vmm_kv.hpp:84-95` kappt Übergröße still per `min(need_bytes, va_bytes)` (Erfolg trotz unvollständiger Abdeckung!); `r.pages` wird nicht vorab reserviert; `share_prefix()` (`134-148`) prüft keine Ziel-VA-Größe; ungültige Region gilt bei `ensure()` (`295-297`) als Erfolg; `reset()` (`17156`) löscht logischen Zustand vor ungeprüften Memsets/Syncs; **`snap_into()` (`17194-17216`) veröffentlicht `c.pos` vor ungeprüften asynchronen Checkpoint-Kopien** (unvollständiger Checkpoint wirkt für `restore()` gültig!); Checkpoint-Ersetzung (`17239`) kann älteren gültigen Eintrag vorher verlieren; `restore()` (`17306-17327`) ignoriert `cudaMemcpyAsync`/`cudaStreamSynchronize`-Fehler.
- **Lösung:** Vollständige `KvTxn`-Transaktion (Plan → Reserve → Map → Commit/Rollback) über beide GPUs + geprüfte `reset_checked`/`snapshot_checked`/`restore_checked` (siehe Abschnitt 6.4).

### F68 (`R1`) · P0 — GPU-Selbstbeantwortung bestätigt keinen abgeschlossenen CPU-Service (Data-Race auf `l.slot`/Heat/Profil!)
- **Status:** offen (P0 — wichtigster neuer Korrektheitsfund!) · **Quelle:** Audit 17 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:6413-6430`, `engine/src/ds4/ds4_model.cu:2493-2501`, `20995-21004`, `21656-21670`, `21734-21755`, `25613-25618`, `25748-25750`, `25811-25835`, `26126-26131`, `38130-38133`
- **Befund:** Sind in späten Layern alle Experten VRAM-resident, beantwortet `publish_kernel` (`req.seq` bei `0x0170`, eigener Response bei `0x09d0`) die Anfrage selbst, das Fenster läuft auf beiden GPUs durch und der Host startet `cache_switch()` / Heat-Decay (`cache_tick()` wartet via `l3_drain()` nur auf L3-Helfer!) — **während der CPU-Service-Thread dieselbe Anfrage noch verarbeitet und parallel `l.slot`, Profil und Heat liest/verändert**! Stärkster Kandidat für timingabhängige Placement- und Paritätsabweichungen.
- **Lösung:** Getrennte monotone Tickets für `response_ready` und `service_retired`; vor jeder Mutation von Slot-/Heat-/Profil-/Recode-Metadaten `drain_lane_until(generation)` mit Acquire abwarten.

### F69 (`R2`) · P0 — CPU-Lane hängt beim 32-Bit-`unsigned`-Überlauf (`0xffffffff → 0 → 1`)
- **Status:** offen (P0) · **Quelle:** Audit 17 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:2497-2515`, `25632`, `25694`, `26180`, `engine/src/ds4/ds4_lane_pipe.hpp:34-45`
- **Befund:** `reserve_lane()` zählt `unsigned` hoch (`++seq_issued`), GPU behandelt `seq == 0` als inaktiv, während der CPU-Service bei `++next` exakt auf `0` wartet → dauerhafter Hänger nach ~56 Tagen Dauerlast (mit Split-Windows deutlich früher).
- **Lösung:** Interne 64-Bit-Tickets + kontrollierter Drain beider GPUs & CPU-Lane vor Reset des 32-Bit-Drahtformats.

### F70 (`R3`) · P0 — AR2-Fortschrittswort (`seq << 12 + piece`) hat ABA-Kollision nach exakt $2^{20}$ Generationen (~10 min!)
- **Status:** offen (P0) · **Quelle:** Audit 17 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:6591-6611`, `7163-7177`, `7228-7255`, `9905-9941`
- **Befund:** `seq = 1` und `seq = 1.048.577` erzeugen dasselbe 32-Bit-Wort `0x00001001` im selben 4er-Slot. Bleibt ein höheres CTA-Fortschrittswort (regulärer AR2-Pfad bei Geometriewechsel) über den ~10-Minuten-Zyklus unberührt, akzeptiert `wait_piece()` den veralteten Wert sofort!
- **Lösung:** 64-Bit-Fortschrittswörter mit System-Scope oder kontrollierter Drain + Nullung aller aktiven & inaktiven Progress-Wörter vor Wrap.

### F71 (`R4`) · P0 bei `T=33..48` — `mx_wait_kernel` (`<<<1,32>>>`) spiegelt nur 32 CPU-Flags statt 48!
- **Status:** offen (P0 bei >32 Rows) · **Quelle:** Audit 17 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_gguf.cu:54`, `1565-1569`, `1977`, `3008-3014`
- **Befund:** `ds4_gguf.cu:54, 1977` unterstützen und allokieren 48 Flag-Wörter, aber `mx_wait_kernel` läuft mit 1 Warp (32 Threads) ohne Schleife (`nvdisasm` bestätigt: kein zweiter Durchlauf!). Bei `T=33..48` lesen Combines für Zeilen 32–47 alte/uninitialisierte Flags. *(Aktuell 5×6=30 Rows und Unsplit-Cap 16, aber reproduzierbarer Bug vor jeder Skalierung >32 Rows!)*
- **Lösung (3-Zeilen-Fix):** `for (int i = tid; i < n_flag; i += blockDim.x) d_flag[i] = ...;` + `__syncwarp()`.

### F72 (`R5`) · P0 bei `DS4_TP2_STREAM_EXPERTS` — `~seq`-Fehlerkollision (`0x7fffffff → 0x80000000`) & stilles Weglassen von Experten
- **Status:** offen (P0 vor Aktivierung des PCIe-Hybridpfads) · **Quelle:** Audit 17 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_pcie.cuh:97-114`, `138-145`, `engine/src/ds4/ds4_model.cu:26394-26396`, `26442-26446`, `26481-26539`, `38308-38309`
- **Befund:** `stream_fetch_kernel` kodiert Fehler als `~seq` (`nvdisasm` `0x0770/0950/0980`): `~0x80000000 == 0x7fffffff` kollidiert mit dem vorherigen Erfolg! Zudem entfernt `26525` gestreamte Experten aus der CPU-Liste und `138-145` überspringt sie bei `read_mx()`-Fehler auch auf der GPU (Experte fehlt vollständig). *(Aktuell live AUS; zwingend vor Aktivierung beheben.)*

### F73 (`R6`) · P0 — Nicht-atomarer `cache_switch()` kann CPU- & GPU-Expertentabellen dauerhaft auseinanderlaufen lassen
- **Status:** offen (P0) · **Quelle:** Audit 17 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:20764-20791`, `20979-20984`, `21734-21782`
- **Befund:** `cache_switch()` ändert Slots, Hostpointer und Q4x-Zustand **vor** dem GPU-Tabellencommit; `tab_bufs()` prüft `rc_go`-Erstellung gar nicht und gibt bei Event-/Mappingfehler still `false` zurück, worauf der nächste Tick die ausstehenden Updates löscht! CPU hält Experten dann für VRAM-resident, während die GPU noch die alte Tabelle (oder später fremde Expertendaten!) liest.
- **Lösung:** Tabellen-Events/Mappings beim Start vollständig anlegen; Swap transaktional erst nach erfolgreichem GPU-Tabellencommit auf beiden Rängen in Host-Metadaten veröffentlichen.

### F75 / F76 (`R8`, `R9`, Memory-Ordering & ungeprüfte CUDA-Fehler) · P1 — `live_tune`/Q4x-LRU-Einbahnstraße, fehlende System-Acquires & ungeprüfte Launch-Returns
- **Status:** offen (P1) · **Quelle:** Audit 17 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `ds4_model.cu:3507-3517`, `4357-4377`, `5562`, `21773-21781`, `ds4_flow.hpp:74-86`, `ds4_kernels.cu:5657-5848`, `6583-6589`, `6693-6704`, `7249-7259`, `ds4_gguf.cu:1971-1981`, `2881-2900`, `w15/ar2dup.inc:100-104`, `w15/draft.inc:764-787`, `ds4_pdl.cuh:207-237`
- **Befund:**
  1. **`live_tune`/Q4x-LRU (`R8`):** Ein-/Ausschalten von Q4x-LRU ist asymmetrisch (`q4x_lru_ever_on` sperrt alten Fill dauerhaft; VRAM-Promotionen bei abgeschaltetem LRU werden nicht reconciliert); `live_tune.env` wird vor erfolgreichem Parsing per `stat` als gesehen markiert.
  2. **Flow-Publisher (`R9`):** Festes `.flow.tmp` + `unlink`/`O_EXCL`/`rename` nur für 1 Writer sicher (pro Writer/Generation eigene Temp-Datei nutzen).
  3. **Memory-Ordering (`nvdisasm`):** `ar2_one<true,true>` hat zwischen erfolgreichem Poll (`0x7950/79c0`) und Nutzdaten (`0x7c50`) keinen expliziten System-Acquire; `markov_pick` und `draft_follow` haben kein `MEMBAR`; `stream_fetch` publiziert `done` (`0x1d90`) vor letzten Descriptor-Loads (`0x20b0/22d0`).
  4. **Ungeprüfte CUDA-Aufrufe:** `ds4_pdl.cuh:207-237` verwirft `cudaLaunchKernelEx`-Rückgabe; `ds4_gguf.cu:1971` leakt partielle Scratch-Allocs und `2892` schaltet `hw_wait` prozessweit ab; `ar2dup.inc:100` ignoriert 3× Stream-Sync-Fehler; `draft.inc:764` startet Kernel ohne Launch-Check (TP2-Hang-Risiko ohne rangübergreifende Abbruchgeneration).
  5. **Exakter Greedy-Paritäts-Gegenbeweis (Audit 17, Abschnitt 6):** Weil AR2 beide lokalen Summen getrennt auf FP16 rundet, ändert sich bei Rangwechsel der CPU-Summe das FP32-Bitmuster exakt (`half(1 + 2^-12) + half(0) = 0x3f800000` vs. `half(1) + half(2^-12) = 0x3f800800`). Daher immer per-Layer-6-Grenzen-Bitvergleich statt nur Token-Vergleich nutzen.

---

## 2. P1 — Kritische GPU-, Transport-, Sync- & Host-Orchestrierungs-Funde

### F01 · Toter `wait_hw`- & `resp_inline_dma`-Pfad auf 1U–3U (94,8 % Traffic) + exponierte CPU-Lane
- **Status:** offen · **Quelle:** Audit 1 & Audit 5 (bestätigt) · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:34389-34405`, `36475`, `36585`, `engine/src/ds4/w15/pipe.inc:1-8`, `engine/src/ds4/ds4_gguf.cu:1494-1571`, `2873`, `3012`
- **Befund:** Durch `TLLX_LIVE_pipe_min_t=-2` + `TLLX_LIVE_pipe_unsplit_v2=3` laufen 1U–3U ungesplittet (`lane_cut = 0`), sodass die `~18,7–19,9 ms/R` CPU-Lane (41 % der Runde) voll im kritischen Pfad liegt. `gg::win_experts()` ruft `win_combine(a, s)` mit Default `hw_wait = false` auf → **`TLLX_LIVE_wait_hw=1` (`cuStreamWaitValue32`) ist auf 1U–3U wirkungslos (`0` `stream waits` live)**. GPU1 pollt in `mx_wait_kernel<<<1,32>>>` (Thread 0 mit `__nanosleep(200)`), und `mx_combine_vec_kernel` liest die betroffenen CPU-Ergebnisse per Shader aus Host-Mapped-Memory über PCIe statt per Copy-Engine-DMA. Im Split-Pfad (≥4U) blockieren `one_stream=2` (`can_fork=false`) und `pipe_idma_hw=0` den HW-Wait.
- **Lösung:** `win_combine` im Unsplit-Pfad sauber an `cuStreamWaitValue32` + Copy-Engine-DMA anbinden; `TLLX_LIVE_pipe_idma_hw=1` testen.

### F02 · `ar2_one_kernel<true,true>`: 120 Register/Thread (`61.440` Regs/CTA) blockieren ganze SMs + kein Backoff auf Post-Signalen + Halbsektor-Strides
- **Status:** offen · **Quelle:** Audit 1, 5 & 17 (korrigiert) · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:7152-7270`, `9905-9941`, `engine/src/ds4/ds4_model.cu:37874-37893`, `38365-38379`
- **Befund:** *(Korrektur aus Audit 5 & Audit 17: In den Post-CTAs pollt nur Thread 0; **UND selbst `ar2_one<false,true>` OHNE `hc_post4` belegt im Binary noch 120 Register!** Das bloße Abtrennen von `hc_post4` löst das Registerproblem NICHT — auch `own[M]`/`in[M]` und die voll entrollten Transportstücke in `7224-7266` müssen auf 1–2 gleichzeitig lebende `uint4`-Paare umgebaut werden!)* Referenz `ar2_kernel<true,false,true>` braucht nur **32 Register** (`0 B` Stack). Zudem fehlt `sig[e]`-Backoff + System-Acquire nach Poll (`F76`) + `128-Bit`-Sektor-Strides.
- **Lösung:** Getrennte `ar2_transport` (`≤ 64` Regs, Ziel `< 64`, 0 B Stack, Referenz `ar2_kernel<true,false,true>`) + `ar2_post` (`hc_post4`) mit exakter Rundungsinvariante `sat4 → to_h4 → Transport → from_h4 → __fadd_rn(m0, m1) → hc_post4` (siehe Abschnitt 6.4).

### F45 · Generischer `xfer_put`/`xfer_get`-Kernel: `104-B`-Stackframe + `13 STL.64`/Thread + doppelter LM-Head-Copy
- **Status:** offen (P1) · **Quelle:** Audit 5 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cuh:799-804`, `engine/src/ds4/ds4_kernels.cu:6536-6614`, `9841-9868`, `engine/src/ds4/ds4_model.cu:34516-34597`, `28484-28512`
- **Befund:** `Xfer` (4 Quell-, 4 Zielzeiger, 4 Größen) wird per Wert übergeben und dynamisch indiziert → `nvdisasm` zeigt **`104 B` Stackframe, `13 STL.64` und `21 LDL / 13 STL` pro Thread**! Bei `64 × 256` Threads sind das bis zu **`1,70 MB` logische private Stores je Launch**, obwohl der reguläre Head-Gather genau **1 Segment** kopiert! Beim LM-Head kopiert `head_share` danach nochmal per `cudaMemcpy2DAsync` aus einem Temp-Puffer in die Logitmatrix (bei `T=6..30`: `3,1–15,5 MB` über beide PCIe-Teilstrecken). Auch der Drafter-Residual-Transfer (`81,9 KB`/Row bei `dhand_f16=0`) läuft über `Xfer`.
- **Lösung:** Spezialisierter, gepitchter Einsegment-Transport (skalare Parameter / `__grid_constant__`, direkt ins Endlayout, `0 B` Stack) + vorrangig TP2-Head-Shortlist (`F11`).

### F50 · Host-Submit-Overhead bei fast jedem Launch: Volta-PDL-`cudaGetDevice()`, globaler Scratch-Mutex & `80+×` `cudaSetDevice()`
- **Status:** offen (P1) · **Quelle:** Audit 4 & Audit 5 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_pdl.cuh:43-51`, `207-227`, `engine/src/ds4/ds4_kernels.cu:7618-7639`, `9259-9268`, `engine/src/ds4/ds4_gguf.cu:1962-1982`, `2517-3010`, `engine/src/ds4/ds4_iq.cu:135-147`, `engine/src/ds4/ds4_model.cu:34524`, `34603`, `34620`, `37554-37555`
- **Befund:**
  1. `pdl_on()` ruft bei ungesetztem `DS4_PDL` **bei fast jedem Kernel-Launch `cudaGetDevice()`** auf — obwohl SM70 PDL zur Compilezeit komplett entfernt und niemals nutzen kann!
  2. `ds4_gguf.cu:1962-1982` nimmt bei fast jedem GGUF-Launch einen **globalen Mutex**, fragt das aktuelle Device ab und sucht den Stream in einer Map — Synchronisationspunkt zwischen beiden GPU-Worker-Threads.
  3. `layer()` (`37554`), `head_share()` (`34524`) & Co. rufen wiederholt `cudaSetDevice(d.id)` auf (`80+×/R`), obwohl die Worker-Threads fest gebunden sind.
- **Lösung:** Fester `DeviceContext` pro GPU-Worker (Stream, Scratch-Pointer, Capabilities, Kernel-Attribute vorab aufgelöst; PDL auf SM70 komplett compile-time no-op).

### F04 · Null CUDA Graphs auf dem gesamten Trunk (`captures=0`, ~1.100–1.750 eager Launches/R)
- **Status:** offen (P3 nach Bereinigung) · **Quelle:** Audit 1, 4 & 5 · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:35006-35068`, `35198-35210`, `35499`, `35665-35680`, `35913`, `36246-36305`, `36889`, `36987`, `37615-37632`, `37909`, `38067`, `39167`, `engine/src/ds4/w15/verify.inc:7`
- **Befund:** Pro MoE-Schicht laufen **26–32 Launches (1U)** bzw. **32–44 Launches (2U/3U)** = **~1.100–1.750 eager Launches/R je GPU** (`layers_ms = 9,53 ms` Median). Konkrete Blocker:
  1. `graphs_want()` sperrt `wplan.nrow > 0` (2U/3U) aus; Multi-Verify (`39167`) umgeht die Solo-Graph-Auswahl; Split-Lane-Graphs schließen `eg_tp2` & `>2` Runs aus.
  2. `graphs_gate()` hat eine kaputte `else if`-Kette im TP2-Fall (`DS4_COPY_IDLE`-Zweig überspringt spätere Ausschlussprüfungen!).
  3. Bestehender Replay ruft ~600× `cudaGraphExecKernelNodeSetParams` auf + 160 Graph-Objekte für Split + Topologie-Explosion durch `ng > 0`-Compressor-Launches.
  4. `eg_finish(batch)` + `2×T` Memcpys blocken im Layer; `pipe_gpu0_pub` & `hc_q8k` schalten sich bei Capture ab; `graphs_env()` in `w15/verify.inc:7` sperrt pauschal die Head-Shortlist aus.
- **Clean-Architecture-Bauplan (`−3,5 bis −9,0 ms/R` `[Schätzung]`):**
  1. **16-KB `GraphStepParams` Device-Indirection-Buffer** (1× H2D vor Launch → **0× `SetParams`**).
  2. **`ng == 0` als Early-Return im Kernel** → ~6–10 gecachte Graphen decken 95 % der Last ab (Solo + Multi + Engram-TP2).
  3. `eg_finish` vor `cudaGraphLaunch` + 1× `cudaMemcpy2DAsync`; `idle_ev` nach Graph; saubere gemeinsame Kompatibilitätsprüfung statt `else if`-Kette.

### F05 · Flag-Chaos & stille Selbst-Sabotage in `live_tune.env`
- **Status:** offen · **Quelle:** Audit 1, 4 & 5 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:3191`, `35927`, `36474`, `36578-36600`, `37567`, `37723`, `37961`, `38010-38080`, `ds4_main.cpp:4211-4213`
- **Befund:** Live-Kollisionen, die aktiv gesetzte Flags still unwirksam machen:
  - `one_stream=2` deaktiviert still `shared_side=1`, `multi_finish=1`, `LANE_RESP_DMA=1` (Fork), `MULTI_KV_SIDE=1` und `d.dma_st`.
  - `hc_msn=1` verdrängt `n8_hc=1` und verhindert `hc_q8k=1` (fordert `msn >= 2`).
  - `wait_hw=1` ist im Unsplit-Pfad tot (`hw_wait=false`) und im Inline-DMA-Pfad durch `pipe_idma_hw=0` tot.
  - `DSPARK_QCAL=1` sperrt den framefreien `verify_multi_kernel` (`ds4_main.cpp:4211`).
  - `router_fast=3` aktiviert Early-Publish trotz `DS4_X_EARLY=0` (`38076`); `ahead_off=1` macht Router-Lookahead unerreichbar.
  - `pp_sparse_fp16=1` macht `DS4_V7_WSYNC=1` redundant; `W4_SPLIT_CCL=1` verdrängt `CHUNK_CPU_MAX=160`.
- **Lösung:** Expliziter, einmal ausgewerteter **ExecutionPlan** beim Start/Shape-Wechsel, der jede verdrängte Option klar loggt (Schritt 1 des Clean-Architecture-Blueprints).

### F03 · Host-Synchronisation im Abschluss-Wait (`TLLX_LIVE_head_poll_us=0`)
- **Status:** offen · **Quelle:** Audit 1 & Audit 5 (präzisiert) · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:2620-2633`, `29214-29222`, `38685-38710`
- **Befund:** `verify_nosync=1` überspringt den frühen Head-Wait häufig, aber der abschließende Sampler-Wait synchronisiert weiterhin per `cudaStreamSynchronize` (`head_poll_us=0`, Hauptthread heute gemessen bei 78,6 % User-Time auf 42 erlaubten CPUs). `TLLX_LIVE_head_poll_us=25` + separates Pinning des Hauptthreads abseits der 38 Worker-Siblings im Testfenster A/B-messen.

---

## 3. Attention-, Indexer-, TopK- & KV-Funde (Volta SM70, 64K–512K Kontext)

### F06 · Indexer (64K–512K): 4.096× redundante Query-Quantisierung (`1.008 MiB`/R!), Solo umgeht Wide-Kernel, 8× FP4-Decode & 2× TP-Duplizierung
- **Status:** offen (P1) · **Quelle:** Audit 1, 2 & 5 (korrigiert & stark erweitert) · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:2878-2985`, `3003-3045`, `3288-3366`, `8382-8404`, `8570-8583`, `engine/src/ds4/ds4_model.cu:36919-36974`, `37358-37393`
- **Befund:**
  1. **Größter neuer Indexer-Fund (`Audit 5`):** `ds4_kernels.cu:2878-2895` quantisiert in **jeder 128-Key-CTA** die gesamte 16-KiB-FP32-Query (32×128) und baut FP4-Tabelle/Gewichte neu auf → bei 512K Keys **`4.096×` je Query = `64 MiB` logische Query-Loads** (`~1.008 MiB` pro 6-Row-Solo-Runde über die 8 Indexer-Layer — fast 2× so viel wie die `535,5 MiB` Keys!).
  2. **Solo umgeht Wide-Kernel:** `Rows::gen == 0` (`ds4_kernels.cuh:306`) sperrt 1U-Solo (`44,6 %` Nutzerzeit) aus `index_score_wide_kernel` aus → liest alle Keys `T=6×` hintereinander.
  3. **8× redundantes E2M1-Decode:** `index_score_wide_kernel<DP=true>` ruft weiterhin `index_v7_dot` (2 Passes × `QT=4` Queries = 8× Decode über SMEM-`pair_lut` mit datenabhängigen Bankkonflikten + `ldexpf()`). *(Hinweis aus Binary-Audit: `index_v7=3` hat 104 statt 96 Regs — Gewinn messen, und Wide-DP4A separat umstellen!)*
  4. **32-Bit-Loads statt 5× `uint4`:** *(Korrektur: Der globale Stride von `kKvFp4p` beträgt sauber **80 Byte** = 16-B-aligned, nicht 68 B! `ds4_kernels.cu:3344-3351` lädt trotzdem 32-Bit-weise + Tail; Occupancy liegt bei 25–31,25 %, nicht 12,5 %.)*
  5. **100 % doppelte Full-Scan-Arbeit auf GPU0 & GPU1** (L2/L8/L14/L20) + `sel_multi` fällt bei unterschiedlichen Kandidatenbedingungen zurück (`pipe_idx_wqb_fix=0`).
- **Lösung:** Query-Quantisierung & Scales 1× pro Query auslagern, persistente Key-Tiles + gemeinsames `e2m1_prmt_x4`-Decode + `uint4`-Loads, Wide-Dispatch für Solo öffnen, langfristig TP2-50/50-Sharding der 4 Full-Scan-Layer.

### F07 · Sparse Decode Attention (`sparse_v2=4`): `482 MiB/R` FP32-Partial-Traffic, SASS-bewiesener 4-Wege-SMEM-Bankkonflikt, kein Pipelining & 25 % Occupancy
- **Status:** offen (P1/P2) · **Quelle:** Audit 2 & Audit 5 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_sparse_v2.cuh:37`, `55`, `387-467`, `1071-1298`, `1330-1660`
- **Befund:**
  1. **~482 MiB/R/GPU logischer FP32-Partial-Verkehr:** 16 Splits × 32 Heads × 8.224 FP32-Werte = `1,05 MB` je Query × Layer × GPU (6 Queries × 40 Layer = ~482 MiB inkl. Merge).
  2. **SASS-bewiesener 4-Wege-SMEM-Bankkonflikt (`STS.128` Offsets `0x5760..0x58a0`):** `KV + rr * 520 + (tid & 15) * 32` erzeugt 64-B-Stride (= 16 Bänke!) zwischen benachbarten Lanes → Lanes `0, 2, 4, 6` kollidieren trotz 520-Padding.
  3. **Kein Software-Pipelining + FP8→FP32→FP16-Roundtrip** im aktiven `v7_fp16_attention` (`sparse_v2=4`, 4 CTA-Barrieren je 16 Rows); `v8_fp16_attention` (`sparse_v2=5`) löst beides, unterstützt aber noch kein `Pair=true`.
  4. **Ungünstige Split-Geometrie & Combine-Overhead:** Splitgröße auf 4 statt 16 gerundet (8/48 leere WMMA-Plätze bei 640 Keys); `index_v2_pair=1` senkt Grid bei `T=1..4` auf 16–64 CTAs; `sparse_v2_combine_kernel<true>` hat `32 B` Stackframe (`36 LDL / 24 STL`, 50,2 KB Code), 32.896-B-Stride auf Maxima/Nenner und 2 serielle `tid==0`-Loops.
- **Lösung:** Konfliktfreies SMEM-Swizzle, kompaktes Metadaten-Layout, weniger FP32-Partials, `Pair=true` in `v8_fp16_attention` portieren, 1-Warp-Shuffle im Combine.

### F48 · Prefill Sparse Attention (`sparse_attn_v7_kernel`): Liest & dequantisiert K=V **zweimal** + 16,25 KiB totes SMEM (`Ql`) nagelt Occupancy auf 25 %
- **Status:** offen (P1/P2) · **Quelle:** Audit 5 & Audit 7 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:8812-8838`, `8885`, `8977-9087`, `9467-9475`
- **Befund:** `sparse_attn_v7_kernel<true,true,true>` (`85` Regs, **`95.232 B` SMEM = 1 CTA/SM = 25 % Occupancy**, `0 B` Stack) lädt und dequantisiert alle selektierten KV-Zeilen für `QK^T` (`8977-9019`), macht Softmax (`9025-9055`) und **lädt + dequantisiert dieselben KV-Zeilen komplett erneut für `PV`** (`9062-9087`)! Zudem reserviert `kV7RegA` bei `kSinglePass=true` `16,25 KiB` totes `Ql`-SMEM.
- **Lösung:** Online-Softmax (1 KV-Durchlauf für `QK^T` + `PV`) + `Ql` entfernen → SMEM ≤ 48 KiB für **2 CTAs/SM (50 % Occupancy)** (`~15–30 %+` schnellere Prefill-Attention `[Schätzung]`).

### F53 · SWA-only-Layer (`attn_win`, `l.ratio == 0`, `SWA=128`): `S=16` Splits → 50 % Zero-Padding & `>15×` mehr Partial-Traffic als KV!
- **Status:** offen (P1) · **Quelle:** Audit 10 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:9379-9421`, `9452-9482`, `9545-9558`, `engine/src/ds4/ds4_sparse_v2.cuh:55`, `1357-1384`, `engine/src/ds4/ds4_model.cu:30482-30486`
- **Befund:**
  1. **Decode:** Reine SWA-Layer (`n_sel == 0`, `≤ 128` Keys) laufen mit `S = 16` Splits → `8` Rows/Split auf einer 16-Row-WMMA-Tile = **50 % Zero-Padding**! Zudem wird `Q` **16× redundant** geladen, ungenutztes `e2m1_pair[256]` initialisiert, und `16` FP32-Partials erzeugen **`~2,1 MiB` Partial-Roundtrip pro Token für nur `67,6 KiB` echtes FP8-KV-Fenster (`>15×` mehr Partial-Traffic als KV!)**.
  2. **Prefill:** SWA nutzt den vollen Sparse-Kernel ohne Q-Tile-Sharing über benachbarte Queries (`8–16×` unnötiger KV-Traffic).
- **Lösung:** Dedizierter SWA-Decode-Fast-Path (`n_sel == 0`, `S = 1` bei `T ≥ 2`, direkter Output ohne Combine-Kernel → **`~0,7–1,1 ms/R`** `[Schätzung]`) + Q-geblockter SWA-Prefill-Kernel.

### F54 · `swiglu_q8_kernel` (`40×/R`), `compress_win` & GPU-Hilfskernels: Skalar-Loops, FP32/Int-Divisionen & toter `h[i]`-Write
- **Status:** offen (P2/P3) · **Quelle:** Audit 10 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:298-305`, `2161-2205`, `2216-2341`, `5028-5037`, `5894-5910`, `8310-8353`
- **Befund:**
  1. `swiglu_q8_kernel` (`2186-2195`): skalar 32-Bit statt `float4`, `v / sc`-Division + Runtime-`i / row_len, i % row_len`, und schreibt `h[i]` in FP32 nach HBM2 zurück, obwohl `PreQ8` nur `q`/`qd` liest (`~0,15–0,30 ms/R` `[Schätzung]`).
  2. `compress_value` / `compress_groups_kernel` (`2231, 2303`): `R×` FP32-Division `x[s] / den` im Inner-Loop statt 1× `inv_den`; `compress_kernel` macht HBM2-Write→Barrier→Read je Token und läuft als 1-Block-Kernel bei `ng==1` / Graph; `compress_state_tail_kernel` kopiert skalar `float` als separater Launch.
  3. `copy_regions_kernel` (`2198`, skalar `uint32_t`), `embed_kernel` (`298`, skalar `uint16_t` + separates `init_pre`), `hc_mean_kernel` (`5028`, skalar + `/ hc`), `engram_dequant_kernel` (`5894`, **1-Byte-`uint8_t`-Loop** statt `uint32_t`/`v2_fp8x4` + `float4`).

### F27 · `block_max_kernel` 100 % uncoalesced + `topk_kernel`/`topk_merge_kernel` (`40 B` Stack, 1 CTA/Query, 18 Barrieren)
- **Status:** offen (P1) · **Quelle:** Audit 5 & Audit 6 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:3748-3765`, `3894-3915`, `3939-3955`, `8699-8732`
- **Befund:** `block_max_kernel` liest `score[b * blk + j]` mit 256–512-B-Strides (32 Cachelines/Warp-Load); `topk_kernel` erzeugt SMEM-Atomic-Sturm auf 2–4 Exponent-Bins + 1-Thread-256-Scan; `topk_merge_kernel` läuft mit nur 1 CTA/Query, **`40 B` Stackframe (`18 LDL / 18 STL`), 18 Barrieren** und 32-Iter-Serienschleife auf jedem Thread; voller Scorebuffer wird separat materialisiert.
- **Lösung:** Warp-kooperatives `float4`-Lesen + lokale Segment-TopK-/Kandidatenbildung direkt im Scorekernel (`−0,30 bis −0,75 ms/R` bei 128K–512K `[Schätzung]`).

### F28 · `finish_kernel` (`93,3 KB`, `90/60 LDL/STL`) & `kv_rows_kernel` (`50,9 KB`, `45/30 LDL/STL`, `ext`-Roundtrip, 64-Bit-Div)
- **Status:** offen (P2) · **Quelle:** Audit 5 & Audit 6 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:319-379`, `4920-4962`
- **Befund:**
  1. `finish_vec()` trägt alle dynamischen Zweige (RMS, RoPE, Inv-RoPE, alle Ausgabeformate) in einem riesigen Kernel mit sich → `finish_kernel<false,5>` hat **`93,3 KB` Codegröße, `32 B` Stack, `90 LDL / 60 STL`**, `kv_rows_kernel<2,true,true>` **`50,9 KB`, `32 B` Stack, `45 LDL / 30 STL`**.
  2. Trotz `TLLX_LIVE_direct_ring=1` schreibt `finish_vec` neue KV-Zeilen erst als BF16 nach `ext` (HBM2) → `__syncthreads()` → `ext_row_to_ring` liest `ext` sofort wieder für E4M3 zurück.
  3. Im `kQPack`-Pfad (`4920-4931`): **64-Bit-Signed-Division** `(long long) v / fq.vpp`, skalare `vp[2*i]`/`vp[2*i+1]` statt `float2`, und mehrfache Winkelberechnung (`cosf`/`sinf`) pro Head.
- **Lösung:** Schlanke Spezialisierungen (RMS-only, RMS+Q8, RoPE64+KV) + direktes Ring-Quantisieren aus Registern + gemeinsame `sin/cos`-Tabelle pro Position.

---

## 4. MoE-, Dense-, mHC-, Sampler-, Drafter- & Fusion-Funde

### F08 · GPU-MoE (`win_experts`): 32-KiB-SMEM-LUT-Copy je CTA, HBM2-Re-Reads ab `ne > 4`, `T*8`-Down-Quant & ungenutzte `moe_skinny` bei `T=6`
- **Status:** offen (P2) · **Quelle:** Audit 1, 3 & 5 (korrigiert) · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_gguf.cu:2799`, `2861-2869`, `engine/src/ds4/ds4_iq_planes.cuh:75-95`, `360-416`, `459-520`, `engine/src/ds4/ds4_moe_skinny.hpp:11-13`, `engine/src/ds4/ds4_gpuexp.cuh:90-151`
- **Befund:** *(Korrektur aus Audit 5: Aktive NE4-Kernels sind im Binary **framefrei** und leere CTAs kehren **vor** dem LUT-Load zurück — kein GB-HBM-Traffic durch tote CTAs!)* Die realen verbleibenden Probleme sind:
  1. Jeder **gültige** IQ1-Block kopiert `Copies=4` → **32 KiB SMEM-Tabelle** neu (`40.960 B` SMEM → 25 % Occupancy).
  2. `for (int mm = m0; mm < m1; mm += NE)` liegt **außerhalb** der Gewichtsschleife → bei `ne > 4` (Multi-User!) wird die **gesamte Expertenmatrix 2× aus HBM2 gelesen**.
  3. Aktivierungs-Loads (`415-416`) nutzen zwei benachbarte `int4` mit Halbsektor-Stride; Down-Quantisierung (`q8k_quant_kernel<false,6,false>`) startet `T*8` Blöcke in Y *(Präzisierung Audit 17: unbenutzte Picks verlassen den Kernel per `@!P0 EXIT` vor dem ersten Load → `T*6` spart nur leere CTA-Zuteilungen, keine komplette Zeilenquantisierung)*; `ds4_moe_skinny.hpp:11-13` greift nur für `T=2..4` (nicht für Solo `T=6`!); zudem fehlt `gpuexp_ne4<122>` für `IQ2_SR` Gate/Up (`ds4_gpuexp.cuh:249-285`).
- **Lösung:** Kompakte gültige Gruppendeskriptoren + einheitlicher Kernel für `NE=4..8` mit LUT-Reuse über Gruppen + `T*6`-Kompaktifizierung auch bei `T=6`.

### F19 · `Lane::load` (`IQ1`/`IQ2` MoE) nutzt `__ldg` statt `__ldcs` → spült Voltas 6-MiB-L2-Cache aus
- **Status:** offen (P1/P2) · **Quelle:** Audit 3 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_iq_planes.cuh:38-49`
- **Befund:** Anders als `q6r`/`q8r` (die im Binary `LDG.E.EF.128` nutzen) lädt `Lane::load` alle MoE-Gewichts-Planes per `__ldg` statt Streaming-Load `__ldcs` und verdrängt Aktivierungen/KV aus dem nur 6 MiB großen Volta-L2 (`+5–12 %` VRAM-MoE-Durchsatz `[Schätzung]`). `kIQ1_SR` macht zudem 3 kleine Loads (`u32+u16+u16`).

### F20 · Shared Experts (13 `Q5_K`-Layer unrepacked + getrennte `d.sg`/`d.su`-Materialisierung auf allen 40 Layern)
- **Status:** offen (P2) · **Quelle:** Audit 3 & Audit 5 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_iq.cu:511-521`, `1959-2016`, `engine/src/ds4/ds4_model.cu:27672-27696`, `30718-30722`
- **Befund:**
  1. Die 13 `Q5_K`-Shared-Expert-Layer (39 Tensoren) haben keinen Repack-Pfad: 16× uncoalesced 32-Bit-Loads/Lane (176-B-Stride), kein `__ldcs`, kein Pipelining, `minBlocks=1` CTA/SM (`~2×` langsamer als repacked `[Schätzung]`).
  2. Alle 40 Layer (27 `Q8_0` + 13 `Q5_K`) materialisieren Gate (`d.sg`) & Up (`d.su`) getrennt in HBM2, bevor SwiGLU+Q8 und Down laufen (im Prefill zusätzlich Float→FP16 getrennt).
- **Lösung:** Planarer `Q5_K_R`-Repack + gemeinsamer Gate/Up-SwiGLU-Epilog für `Q8_0`/`Q5_K`.

### F09 / F21 / F51 · Dense (`Q6_K_R`, `Q8_0_R`), kaputte WMMA-Pfade & LM-Head-Staging (`139,6 MB` / `271,5 MB`)
- **Status:** offen (P2) · **Quelle:** Audit 1, 3 & 5 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_q6k_repack.cuh:285-299`, `372-438`, `585-652`, `740-839`, `engine/src/ds4/ds4_gguf.cu:819-1047`, `engine/src/ds4/ds4_model.cu:34526-34534`
- **Befund:**
  1. **LM-Head (`Audit 5`):** `q6r_pair<6,true,192>` (framefrei!) startet `4.040` CTAs (nur 16 Vocab-Zeilen/CTA) → **`139,6 MB` wiederholtes Aktivierungs-Staging** je GPU für `34 KiB` Aktivierungen! Und `DS4_HEAD_COLS=16` zwingt bei `T > 16` zu einem **zweiten kompletten `271,5 MB` Head-Gewichtsdurchlauf**!
  2. **`q8r_mv_kernel` (`819-848`):** Nutzt `__ldcs`, aber ohne Double-Buffering (`cur`/`nxt`) für `kb+32` und ohne `minBlocksPerSM` (`+10–18 %` HBM2-Effizienz `[Schätzung]`).
  3. **`q6r_wmma` & `q8r_wmma` (aus):** `q6r_wmma` startet bei `MT=2/3` nur **2 Warps/CTA (6,25 % Occupancy!)**; `q8r_wmma` nutzt skalare 32-Bit-Loads, unpadded `[32]` SMEM-Bankkonflikte und `store_matrix_sync` pro 32er-K-Block. *(Warnung aus Binary-Audit: `occ_mode=2` / 64-Reg-`q6r_pair` spillt `224–256 B` mit `84/80` LDL/STL — NICHT blind aktivieren!)*

### F10 · `hc_msn_kernel` (`80×/R`): **24× redundante Normberechnung** + 47,5 % idle SMs; `engram_gate_tp2` (`72–80 B` Stack, wiederholte PCIe-Gate-Reads)
- **Status:** offen (P2) · **Quelle:** Audit 1, 5 & 6 (korrigiert) · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_kernels.cu:909-1002`, `8015-8028`, `6647-6745`, `9819-9824`
- **Befund:**
  1. *(Korrektur aus Binary-Audit: `hc_msn_kernel<uint16_t>` hat **`64` Regs und `0 B` Stackframe** — kein Spilling!)* **Echter Hauptbug (`Audit 5`):** Alle **24 Mix-Ausgänge berechnen dieselbe Eingangs-Norm 24× neu (`491.520` Elemente/Token statt 1×!)**; plus `dim3(7, T)` = 42/80 SMs bei `T=6`, und `hc_q8k=1` braucht `hc_msn >= 2`.
  2. `engram_gate_tp2_pack` (`72 B` Stack) lädt skalar + 3× `block_sum` (`6× __syncthreads()`); `engram_gate_tp2_apply` (`80 B` Stack, `index_eg_tp2_vec4=0`) läuft skalar auf `T` CTAs und lädt 4 identische Gate-Werte je Thread statt 1× in SMEM.

### F11 · `sampler_kernel` (`1.024–1.056 B` Stack, `311 DFMA` FP64, Atomic-Sturm) & `head_share` (`3,1–15,5 MB` PCIe)
- **Status:** offen (P1) · **Quelle:** Audit 1 & Audit 5 · **Typ:** `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/kernels/cuda/sampler.cu:31-35`, `308-610`, `676-693`, `engine/src/ds4/ds4_main.cpp:4205-4213`, `engine/src/ds4/w15/verify.inc:6-13`, `engine/src/ds4/ds4_model.cu:34516-34597`
- **Befund:** Mit `verify_head=0`, `verify_multi=0`, `index_sampler_fast=0` wandert die gesamte Vocab-Hälfte (`3,1–15,5 MB` über beide PCIe-Teilstrecken) über `xfer` + `cudaMemcpy2DAsync`, und `sampler_kernel<<<T, 1024>>>` läuft mit **`1.024–1.056 B` Stackframe (`35–69 LDL / 22–44 STL`)**, **`207 DADD / 311 DFMA / 33 DMUL` FP64**, SMEM-`atomicAdd`-Histogramm und `O(nc²)`-Ranking. Der im Binary bereits **framefreie `verify_multi_kernel` (`40` Regs, `0 B` Stack)** wird durch `DSPARK_QCAL=1` (`ds4_main.cpp:4211`) gesperrt!
- **Lösung:** Exakte TP2-Head-Shortlist (lokales TopK + Guard-Logit) + QCAL-kompatibler Gruppensampler auf Basis von `verify_multi_kernel`.

### F12 · DSpark-Drafter (`4,21–4,45 ms/R` trotz Conditional Graph) + `markov_sample_pick` (`512 B` Stack)
- **Status:** offen (P2) · **Quelle:** Audit 1, 2 & 5 · **Typ:** `[Gemessen]` + `[Binary-Fakt]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/w15/draft.inc:325-345`, `581-810`, `engine/src/ds4/ds4_model.cu:28484-28512`, `8956-8978`, `engine/src/ds4/ds4_kernels.cu:5657-5742`
- **Befund:** Trotz `draft_preconf_stop=2` verbleiben pro Schritt massenhaft Eager-Calls: mehrere `cudaSetDevice`, je Benutzer & GPU separate 4-B- und 512-B-H2D-Copies, 5× serielles Cross-GPU-Event-Ping-Pong über PCIe/QPI, bis zu 10 Stage-Graph-Launches, 2 volle 129K-LM-Head-Passes in Schritt 0, einzelne `draft_move_row_kernel`-Launches im Tail-Graph und `Xfer` (`104 B` Stack) für `81,9 KB`/Row Residual (`dhand_f16=0`). Zudem hat `markov_sample_pick_kernel` einen **`512 B` Stackframe** (während `_dyn` bereits `0 B` über SMEM hat) und `DS4_DRAFT_SEED_GPU1=0` belegt `83,6 MB` redundantes VRAM auf GPU0.
- **Lösung:** Gebündelte Draft-Eingaben pro Rang + 1 konsistenter Conditional Graph (`~1,2–1,8 ms/R` `[Schätzung]`); SMEM-Scratch auf beide Markov-Varianten; `DS4_DRAFT_SEED_GPU1=1` im nächsten Boot testen.

### F22 / F29 / F30 · Mikro-Sünden in Quant-, Router- & Glue-Kernels
- **Status:** offen (P2/P3) · **Quelle:** Audit 3, 5 & 6 · **Typ:** `[Code-Befund]`
- **Stellen:** `ds4_gguf.cu:422-424`, `ds4_q6k_repack.cuh:295-296`, `530`, `ds4_kernels.cu:1817-1870`, `2237-2268`, `6195-6286`, `7219-7224`, `7383-7425`
- **Befund:** `q8_quant_block`: 32× FP32-Division `v / sc` statt 1× `127.0f / am` + Mult; `q6r_f16_rows_kernel`: 64-Bit-`long long`-Division `i / nq, i % nq`; `route_pair_arrive_group` (`40×/R`): 3× $O(ne^2)$-Schleifen + 15/16 Warps idle bei `DS4_ROUTE_WARP=1` + 6× vollständiger 384-Score-Scan im Warp-TopK; `gemv_f32_pair_nt_kernel` (`router_fast=3`) ohne `__ldcs`; Runtime-Divisionen in `ar2_one<kPost>` (`7220`), `compress_kernel` (1-Block-Kernel) und `bounds_scan_kernel` (1 Thread). *(Positiv bestätigt: Keine versehentliche FP64-Promotion in den Quant-/Index-/WMMA-Hauptpfaden.)*

### F23 / F24 / F25 / F26 · Fehlende Layer-Fusions auf dem 1U–3U-Unsplit-Trunk (`~2,5–4,5 ms/R` `[Schätzung]`)
- **Status:** offen (P2) · **Quelle:** Audit 4 & Audit 5 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:37382-37458`, `37615-37632`, `37682`, `37775-37803`, `37862`, `37909-37912`, `38373`
- **Befund:**
  - **F23:** 2U/3U fehlen die auf 1U aktiven `fin_fold`-Fusions für `finish_rows(d.q)` und `finish_rows(d.o)` (**+80 Launches & ~30–50 MB HBM2/R**).
  - **F24:** Engram Unsplit feuert `2×T` (12–36) einzelne `cudaMemcpyAsync`-Calls statt 1× `cudaMemcpy2DAsync`, und `eg_finish(batch)` blockt den Submit-Thread.
  - **F25:** `allreduce_post` + nächstes `hc_msn` un-fusioniert (**80 Launches & ~38 MB HBM2/R**).
  - **F26:** Per-Run-`attn_sel`-Schleife auf 2U/3U (`copy_regions`, `compress_win`, `i_wk`, `finish(d.latent)`) feuert ~80–160 Winz-Grid-Launches (1–4 Blöcke auf 80 SMs).

---

## 5. Prefill-, VRAM-, CPU-Lane-, Cache-, Scheduler- & Build-Funde

### F13 · `reuse-check`-Checkpoint-Leck: `23,0 %` aller Prefill-Tokens (`18,3 %` Prefill-Zeit) unnötig verworfen
- **Status:** offen (Quick Win, 0 LOC) · **Quelle:** Audit 1 & Audit 5 (bestätigt) · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_main.cpp:2561-2645`, `engine/src/ds4/ds4_model.cu:17265-17335`
- **Befund:** `MAYA_DS4_RESTORE_SHARED_ONLY=1` (überschreibt Container-Default `=2`) + `RESTORE_TAIL=16` werfen bei jedem Agent-Retry >16 Tokens vor Ende alles bis zum uralten `shared`-Checkpoint weg (`33/442` Live-Requests, `238.403` Tokens / `~230 s`, Spitzen bis 61K Tokens / 49,2 s).
- **Lösung (0 LOC — im Binary vorhanden!):** `DS4_RESTORE_NEAR=4096` + `DS4_LADDER=8192` in `live_tune.env` prüfen und aktivieren.

### F15 · Synchrones Pageable-`cudaMemcpy` + Zero-Fill in `slot_save` / `slot_restore` (`0,3–1,0 s` Blockade)
- **Status:** offen (P1) · **Quelle:** Audit 1 & Audit 5 (bestätigt & präzisiert) · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_main.cpp:2428`, `engine/src/ds4/ds4_model.cu:17374-17484`, `17606-17684`
- **Befund:** Alle 41/41 Live-Saves blockierten den Serve-Thread (`0,3–1,0 s`; bei vollem 512K-Kontext umfasst allein KV+Index ~460 MiB zzgl. Metadaten): `out.assign(slot_bytes, 0)` nullt pageable RAM + >40 blockierende `cudaMemcpy`.
- **Lösung:** Pinned Staging-Ring (`cudaHostAlloc`), asynchrones Chunking, explizite Completion-Events und Background-NVMe-Writer (`<30 ms` `[Schätzung]`).

### F16 / F52 · Prefill-Pipeline: `set_tc_kernel`-Double-Buffering, `5.440` `ar2dup`-Pieces, `150 MiB` Router-Konvertierung & asymmetrisches PCIe
- **Status:** offen (P2) · **Quelle:** Audit 2, 5 & 7 · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `ds4_iq.cu:1718-1840`, `ds4_pp_dec.cuh:74`, `w15/ar2dup.inc:3-93`, `ds4_model.cu:11000`, `11164-11185`, `11443-11451`, `11600-11618`, `13832-13885`, `30546-30576`, `30642-30769`
- **Befund:**
  1. **`set_tc_kernel` (`F32`, `ds4_iq.cu:1834-1840`):** `stage(kb + 1)` steht *vor* `mma(kb)` → ohne `cp.async` wartet Volta auf die Global-Loads vor dem MMA; statisches 48-KiB-Limit kappt `NB=2` statt 96 KiB; fehlendes `__ldcs` in `set_tc_kernel` & `f16_rows_lean_kernel`.
  2. **`ar2dup_duplex=2` (`w15/ar2dup.inc:3-93`):** 128-Zeilen-Pieces erzeugen bis zu **5.440 Host-Pieces/Rank** pro 8.704-Chunk (Mutex + Condvar + Yield + Events pro Piece).
  3. **Prefill-Router (`30546-30576`):** Konvertiert pro Chunk `≥ 64` Zeilen bis zu **150 MiB** BF16→FP16 Router-Gewichte erneut.
  4. **Konkurrierende TP2-Pläne auf ×8 (`5,98 GB/s`) vs. ×16 (`9,62 GB/s`):** `TP_GGUF_UNEVEN=1` gibt GPU0 im Mittel sogar mehr FFN-Anteil (`4,67` vs. `4,33`), während der Flow-Plan Linkkosten getrennt bewertet; `DS4_W4_SPLIT_CCL=1` drückt Warm-Deltas (`200–2K` Tokens, nur `368 tok/s`) über `FLOW_CPU_MAX_TOKS=10` ins PCIe-×8-Streaming mit Host-Sync-Barrieren pro Layer.
- **Lösung:** `set_tc_kernel` Register-Load vor `mma` aufspalten; gemeinsames TP/Flow-Kostenmodell; dynamisches `FLOW_CPU_MAX_TOKS(T)`; größere `ar2dup`-Pieces; optional physischer Umzug GPU0 → ×16-Slot.

### F31 · 16-GiB-VRAM-Budget auf der engeren GPU0 (~160–260 MiB = ~38–60 extra heiße Experten!)
- **Status:** offen (Quick Win + P2) · **Quelle:** Audit 1 & Audit 7 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/w15/vram.inc:223-241`, `265-269`, `engine/src/ds4/ds4_model.cu:8628-8668`, `8714`, `9821-9827`, `10060-10077`, `engine/src/ds4/w15/draft.inc:325-345`
- **Befund:** GPU0 limitiert paarweise das TP2-Experten-Cap: (1) **`DS4_VRAM_SCRATCH=2`** lässt Bit 0 aus → `d.attn_scr.v2` doppelt so groß (`=3` spart sofort `16–64 MiB/GPU`, 0 LOC!); (2) `lay_chunk` Part 1 (`c.scores` 64 MiB, `c.q/o/oa`, `c.w16` 32 MiB) ungealiast + `DS4_VRAM_ARENA=1` statt `=3` (`40–64 MiB`); (3) `d.q`/`d.o` nicht TP2-geshardet, `d.scores`/`d.logits` ungealiast (`20–50 MiB`); (4) `DS4_DRAFT_SEED_GPU1=0` (`83,6 MiB`). *(Bestätigt: `DS4_VRAM_POOL=1` ist live bereits aktiv.)*

### F18 / F35 / F36 / F37 · Broadwell-CPU-Lane (`18,7–19,9 ms/R` = 41 % der 1U-Runde): 3 Null-Code-Flags + saubere 2-MiB-HugePages
- **Status:** offen (Quick Win) · **Quelle:** Audit 1 & Audit 8 · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `ds4_pool.hpp:266-271`, `358`, `w15/lane.def:6, 12`, `ds4_model.cu:3319`, `19543-19661`, `19725`, `ds4_os.hpp:770-795`
- **Befund:**
  - **F35 (Toter Code live):** `MAYA_DS4_POOL_FETCH=1` + `TLLX_LIVE_lane_steal=4` ohne `TLLX_LIVE_lane_steal_fix=1` → **Cross-Socket-Work-Stealing ist live zu 100 % tot** (`0,5–1,5 ms/R` `[Schätzung]`).
  - **F36:** `TLLX_LIVE_cpu_numa_fast=0` zwingt 50 % `c_xhd`/`x_act` über QPI + Cross-Socket-Atomic-Barriere `40×/R` trotz `MAYA_DS4_NUMA_HQ=1` (`0,8–1,8 ms/R` `[Schätzung]`).
  - **F37:** `TLLX_LIVE_lane_smt=0` trotz `smt_sched=1` + `lane_sum=2` → SMT-Geschwister bremsen Down-Tail (`0,2–0,5 ms/R` `[Schätzung]`).
  - **F18 (`DS4_COPY_HUGETLB=0`):** Explizite 2-MiB-HugePages (`MAP_HUGETLB` + `mbind`) sind sauber in `os::huge_alloc()` implementiert — **0 `kcompactd`-Stalls** (anders als `THP=1`), L2-STLB-Reichweite `6 MiB → 3 GiB` auf den 120 GB CPU-Experten (`0,8–1,5 ms/R` `[Schätzung]`).
  *(Live gegengecheckt: `q4x-gain-broadwell.csv` ist geladen und nutzt `iq1x` ab `nt=1` korrekt; Pool-Atomics sauber `alignas(128)`, Mailbox sauber NUMA-lokal auf Socket 1.)*

### F55 / F56 / F57 / F58 · Broadwell-AVX2/FMA-Inner-Loops (`86,4 %` unrecodete CPU-Experten): Skalar-`std::exp`, fehlendes F16C, fehlende Prefetches & YMM-Spills
- **Status:** offen (Quick Win + P1/P2) · **Quelle:** Audit 11 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_iq_cpu.cpp:82-173`, `936`, `2075-2158`, `2674-2735`, `3081-3173`, `4402-4486`, `engine/src/ds4/w15/lane.def:14`, `engine/src/kernels/cpu/iq2v_rows.cpp:64-91`, `iq2v_avx2.inc:99-208`, `iq2v_down.inc:26-80`, `engine/src/ds4/ds4_q8k_avx2.hpp:41-64`
- **Befund:**
  - **F55 (SOFORT-FLAG 0 LOC!):** **`TLLX_LIVE_lane_swiglu_avx2=0`** → nach jedem CPU-Expert-Band läuft skalares `g / (1.f + std::exp(-g)) * u` mit vollem `libm`-`expf` pro Neuron! (`TLLX_LIVE_lane_swiglu_avx2=1` spart **`~0,5–1,2 ms/R`** sofort; Fusion ohne `go`/`uo`-Zwischenpuffer weitere `~0,2–0,4 ms/R` `[Schätzung]`.)
  - **F56 (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`):** Kompiliert mit `target("avx2,fma")` **ohne `f16c`** → branchiges Software-FP16 (`h2f`) pro Block statt 1× `vcvtph2ps`; **0 `_mm_prefetch`** auf den 66–82-B-Blöcken; YMM-Spills ab `NT=4` (`3*NT` YMMs auf 16 YMM-Registern) → **`~1,2–2,5 ms/R`** `[Schätzung]`.
  - **F57 (`iq1_fast_pass`):** Bei `NT=5..8` (`iq1_fast8=1`) bleiben 19–23 YMMs live → garantierte Stack-Spills, und `Packed` ist ab `NT=5` aus (`44 KB` Kopie > 32 KB L1D!); bei `nt <= 2` nur 1-Line-Prefetch (`+0` ohne `+49` auf 50-B-Blöcken, `PFD=1`) → **`~1,2–2,5 ms/R`** `[Schätzung]`.
  - **F58 (`q3x`, `IQ2`-Pair, `lane_sum`, `q8k`):** `q3x` (106 B) überspannt in ~65 % der Blöcke 3 Cachelines, prefetched aber nur 2 (`pf+105` mit Scales/dx fehlt); doppeltes Aktivierungs-Packing für `IQ2_XS`/`IQ2_S`-Gate+Up; `lane_sum` verbietet FMA per Inline-Asm (Port-1-Engpass); `q8k::quantize` macht 3 Pässe + skalare Shift-Schleife statt `tzcnt` (`~0,45–1,2 ms/R` gesamt `[Schätzung]`).

### F14 / F17 / F38 / F39 / F40 / F41 / F42 / F43 · Scheduler, 6s-Pausen, CoW-KV-Sharing, 4U-Verify & Fixkosten
- **Status:** offen · **Quelle:** Audit 1, 5, 7 & 9 · **Typ:** `[Gemessen]` + `[Code-Befund]`
- **Stellen:** `ds4_main.cpp:1712-1778`, `2298`, `2366-2461`, `3387-3408`, `3700-3725`, `3916-3937`, `4080-4094`, `ds4_conf_verify.hpp:60-64`, `ds4_vmm_kv.hpp:132-365`, `ds4_model.cu:18161-18406`, `20903-20922`, `21970-21998`
- **Befund:**
  - **F38 (0 LOC):** `MAYA_DS4_PREFILL_CHUNK=8704` ohne `DS4_DECODE_FIRST` / `READ_PIECE_BUSY` verursacht die `5,77–6,09 s` Stream-Pausen (`DS4_DECODE_FIRST=1` + `DECODE_GAP_MS=500..750` → `~0,5–1,2 s` `[Schätzung]`).
  - **F39:** Single-Thread-`admit()` blockiert Decode-Slots synchron mit NVMe-`slot_write_file()`, O(K²)-`slot_trim()` (`directory_iterator` über ~659 Dateien in jeder Iteration) und `slot_take()` (`0,3–1,5 s` Stop-the-World).
  - **F40:** `VmmKvPool` reicht das in `PagedKvTracker` fertige **CoW-Prefix-Sharing** nicht durch → 5 parallele Agenten duplizieren System-Prompts physisch (`~15–35 %` KV-VRAM verschenkt `[Schätzung]`).
  - **F14:** `ConfVerify` (`ds4_main.cpp:4080-4094`, `ds4_conf_verify.hpp:64`) unterstützt bewusst nur 2U & 3U → ab 4U fällt adaptive Verify-Kürzung weg (`62,7 → 135,0 ms/R`, `vrows 2,56 → 6,00`).
  - **F17:** `MAYA_DS4_EG_HINT_DECODE=1` blockierte heute `32,8 s` (`14,7 %` Ready-Rate, Max `2,0 s`); `DS4_SETTLE_MS=150` blockiert synchron bis zu 150 ms/Turn; `vram_mark()` + `fflush(stdout)` im Hot-Path.
  - **F41:** `DS4_SESSION_SWAP` serialisiert ohne `vram_copy` beide TP2-Ranks per `cudaStreamSynchronize` auf GPU0s ×8-Bus.
  - **F42:** `DS4_REUSE_CHECK=1` scannt ~659 Slots dreimal hintereinander linear (~15–90 ms/Turn). *(Positiv: PR-#99-Telemetrie `DS4_FLOW_DIR` ist lockfrei, `<0,15 ms / 250 ms` = `<0,06 %` CPU!)*
  - **F43:** `eg_issue()` allokiert pro Runde eine neue `std::unordered_map` auf dem Heap; `engram_ms` zählt beide TP2-Worker doppelt (echte Wanduhrzeit `~0,70 ms` durch 0,5-%-Miss-Tail-Latenz).

### F34 · Build-Bug in `prod-sm70.yml`: 40.661 Zeilen Host-C++ in `ds4_model.cu` ohne `-march=broadwell` + fehlende CUBIN-CI-Berichte
- **Status:** offen (Quick Win) · **Quelle:** Audit 5 & Audit 7 · **Typ:** `[Code-Befund]`
- **Stellen:** `.github/workflows/prod-sm70.yml:34-46`, `engine/CMakeLists.txt:646-671`, `1330-1350`
- **Befund:** `-march=broadwell -mtune=broadwell` steht nur in `CMAKE_C/CXX_FLAGS`, **nicht in `CMAKE_CUDA_FLAGS` (`-Xcompiler=...`)** → der gesamte Host-Code aller `.cu`-Dateien (u. a. 40.661 Zeilen `ds4_model.cu`) wird als generisches `x86-64`-SSE2 übersetzt! Zudem fehlen `-flto` für Host-CPU-Bibliotheken und ein automatischer CI-Ressourcenbericht (`-Xptxas=-v`, Register/Stack/SMEM je Hot-Kernel).

### F59 · `server.py` / IPC-Fixkosten (`~75–220 ms/Turn` bei 120K–240K): 1-Slot-`join`-Cache, `deepcopy(messages)`, `DsPromptMemo`-Lücken & synchrones CSV-Parsing
- **Status:** offen (Quick Win + P2) · **Quelle:** Audit 12 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/serve/frontend.py:144`, `engine/serve/ds41_encoding.py:1074-1087`, `engine/serve/server.py:2218-2231`, `3802`, `4991-4992`, `engine/serve/ds_prompt_memo.py:86-162`, `engine/src/ds4/ds4_main.cpp:1334-1352`, `3781`, `5036-5052`
- **Befund:**
  1. `self._multi_join` (`server.py:2222-2228`) hat selbst mit aktivem `TLLX_LIVE_ttft_join=1` nur **1 Cache-Slot pro Engine** → bei 2–3 parallelen Agenten verfehlt fast jeder abwechselnde Turn den Cache und serialisiert `",".join(...)` über 120K–240K Tokens (`0,8–1,6 MB` ASCII, `~30–80 ms` `[Schätzung]`). Auf C++-Seite wird diese 1,6-MB-Zeile per Value-Capture `[&, l]` kopiert und **synchron auf dem Serve-Thread** per `parse_ids()` geparst (`~15–40 ms` `[Schätzung]`).
  2. `DsPromptMemo` wird bei `suffix != ""` (z. B. `tool_choice` / `_force_tool`, `server.py:3802`) komplett umgangen (voller 200K-Re-Encode) und hat `keep=8` ohne Session-Deduplizierung.
  3. `frontend.py:144` macht jeden Turn ein volles `copy.deepcopy(messages)` + String-Rendering über 500 KB–1 MB (`~30–100 ms` `[Schätzung]`). *(Positiv: SSE flusht sofort ohne Buffering.)*
- **Lösung:** `self._multi_join` auf `keep=8`-LRU erweitern + `DsPromptMemo` auch bei `suffix != ""` für den `prompt`-Anteil nutzen; mittelfristig binäres/Delta-IPC (`int32[]` statt 1,6 MB ASCII-CSV).

### F60 · Versteckte Prefix-Cache-Brecher in `server.py` (`drop_thinking` ohne Tools, `_BILLING_RE`) & `slot_identity()`-Größen-Lücke
- **Status:** offen (P1 Sicherheit / P2 Cache) · **Quelle:** Audit 12 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/serve/ds41_encoding.py:956`, `1002-1006`, `1057-1064`, `engine/serve/frontend.py:497-506`, `engine/src/ds4/ds4_model.cu:17780-17800`, `engine/src/ds4/ds4_main.cpp:1611-1662`, `2110`
- **Befund:**
  1. Bei tool-losen Turns (oder Subagents ohne `tools`) greift `effective_drop_thinking = True` (`ds41_encoding.py:1057-1064`) und streicht bei jedem Turn frühere Thinking-Blöcke → Cache-Miss ab dem 1. Assistant-Turn.
  2. `_BILLING_RE` (`frontend.py:497-506`) matcht nur am absoluten Anfang (`\A`) des ersten Text-Parts.
  3. **`slot_identity()` (`ds4_model.cu:17780-17800`) prüft NUR Dateigrößen** (keinen Content-Hash, keine `mtime`/`inode`, keinen Pfad), und `/nvme-slots` prüft **nicht** `MAYA_DS4_PREFIX_EPOCH` (`ds4_main.cpp:1611, 2110`) → gleich große gepatchte Modell-Shards würden still alte KV-Caches wiederverwenden!
- **Lösung:** `slot_identity()` um `mtime`/Header-Hash (oder `MAYA_DS4_PREFIX_EPOCH`) erweitern!

### F61 · `MAYA_DS4_DSPARK_FULL=1` macht 4 Draft-Flags tot → 1U-Solo-Thinking schickt immer `T=6`; `TLLX_LIVE_verify_conf` & `verify_suffix` (0 LOC!) lösen 1U-Thinking, 4U/5U & Multi-User-Lookup
- **Status:** offen (Quick Win, 0 LOC) · **Quelle:** Audit 15 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_main.cpp:841-875`, `3823-3827`, `4082-4083`, `4118-4120`, `4177-4195`, `4409-4439`, `engine/src/ds4/w15/verify.def:3-5`, `engine/src/ds4/ds4_conf_verify.hpp:24-39`, `121-130`, `engine/src/ds4/ds4_full_suffix.hpp:22`, `72-78`, `engine/src/ds4/ds4_fly.hpp:51-53`, `engine/src/ds4/ds4_model.cu:11349-11404`
- **Befund:**
  1. Unter `MAYA_DS4_DSPARK_FULL=1` sind `DS4_DSPARK_CONF=0.20`, `MAYA_DS4_DSPARK_CUM=0.35`, `MAYA_DS4_DRAFT_COST=1`, `MAYA_DS4_DRAFT_FAIR=1` und `DS4_LOOKUP_EXTEND=1` **komplette No-Ops**! Alle drei Solo-Kürzungen (`MAYA_DS4_SOLO_VERIFY`, `TLLX_LIVE_verify_adapt`, `TLLX_LIVE_verify_conf`) stehen auf `0` → 1U-Solo-Thinking (`71,9 %` Solo-Zeit, nur `49,2 %` Acc) schickt fast immer volle `T=6` Verify-Rows.
  2. **`TLLX_LIVE_verify_conf=1` (oder `2`, 0 LOC!)** schaltet `live_verify` mit getrennten Thinking/Other-Bins sowohl für **1U-Solo** (`ds4_main.cpp:874`) als auch für **Multi-User `n <= 8`** (`ds4_main.cpp:4082` — löst damit auch **F14** für 4U/5U ohne Rebuild!) frei (`+8–15 %` Solo-Thinking `[Schätzung]`).
  3. **`off_parallel=33.800`** entsteht durch `acts.size() == 1`-Sperre im `full`-Solo-Zweig + `DS4_LOOKUP_THINK=0`. Die fertige Multi-User-Per-Slot-Lookup-Logik (`full_group`, `ds4_main.cpp:4177-4195`, nutzt nur freie Rest-Rows innerhalb `verify_max()`) liegt hinter **`TLLX_LIVE_verify_suffix=1`** (default `0`)!
  4. `DS4_SPEC_Q=0.98` drückt bei kleinerem `T=3..4` die Prefetch-Hürde in `flow_spec` auf `p >= 11,5–15 %` (ggf. `0.92` A/B testen); `MAYA_DS4_FLY_NO_REPEAT=1` (`ds4_fly.hpp:51`) deaktiviert FLy komplett, falls ein Client `pen_n > 0` oder `logit_bias` sendet.
- **Lösung (0 LOC, ABAB im Testfenster):** `TLLX_LIVE_verify_conf=1|2` + `TLLX_LIVE_verify_suffix=1` + `DS4_LOOKUP_THINK=1` (+ `DS4_SPEC_Q=0.92` A/B). *(Hinweis: `verify_conf` beeinflusst Verify-Breite, daher sauber auf Durchsatz + Qualität prüfen!)*

### F62 · 280–290 s Kaltstart- & Prewarm-Engpässe (7 serielle Blocker → `<60–90 s` `[Schätzung]`)
- **Status:** offen (P2 Betrieb) · **Quelle:** Audit 14 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:5336-5480`, `6738-6765`, `8913-8937`, `9276-9314`, `9635-9662`, `13277-13375`, `14965-15055`, `15690-15778`, `engine/src/ds4/ds4_main.cpp:1711-1741`, `2080-2135`
- **Befund:**
  1. **`load_experts_mx()` (`~120–180 s` `[Schätzung]`):** Phase A (VRAM, 12 Threads) kopiert per synchronem **Default-Stream-`cudaMemcpy`** (`15020`) und serialisiert alle Threads; Phase B (CPU-RAM-Copy) startet erst nach `t.join()` von Phase A (2 volle I/O-Durchläufe).
  2. **Single-Threaded `cudaHostRegister()` (`9295-9314`, `~15–45 s` `[Schätzung]`):** Pinnt >100 GB `host_maps` streng seriell auf dem Main-Thread (Page-Table-Walk + `mlock` + IOMMU/DMA).
  3. **`load_dense()` (`8925-8937`, `6738-6765`, `~15–35 s` `[Schätzung]`):** Nur 1 Thread/GPU, single-threaded CPU-Repack, pageable `cudaMemcpy`, und replizierte Dense-Matrizen werden bei TP2 doppelt gelesen und doppelt repacked.
  4. **`q4x_init()` (`5336-5480`, `~8–25 s` `[Schätzung]`):** Synchrones 85-%-Pre-Recoding mit hartem Cap `16` Threads vor Server-Start.
  5. **Blockierender `/nvme-slots`-Scan (`ds4_main.cpp:2080-2135`, `~3–15 s` `[Schätzung]`):** 2× kompletter `directory_iterator`-Pass + $O(N^2)$-`slot_trim()` + synchrones `prefix_disk.read` erst *nach* `m.load()`.
  6. **Serielle Post-Load-Checks:** `DS4_CPU_PREPARE_ROWS`, `tune_lane()`, `calibrate_paths()` (`9635-9658`, `~5–15 s`) und serieller `q8r_check()` (`8913-8921`, `~1–3 s`).
- **Lösung:** Top-4-Umbauten (`load_dense()` dedup/parallel+pinned-async `−15..25 s`, paralleles/überlapptes `cudaHostRegister()` `−15..35 s`, Single-Pass-`/nvme-slots` parallel zu `m.load()` + asynchroner `q4x`-Preload `−15..35 s`, Async-H2D-Streams + 1-Sweep-Overlap in `load_experts_mx()` `−40..90 s`) senken den Kaltstart auf **`<60–90 s`** `[Schätzung]`.

### F63 · Hot-Path-Heap-Churn, Locks & Dauerbetriebs-RSS (`slots[].tokens` ~1,2 GB+)
- **Status:** offen (P2/P3 Hygiene & Dauerbetrieb) · **Quelle:** Audit 14 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_model.cu:18561-18570`, `18648-18657`, `18925`, `19087`, `19303`, `19330`, `19489`, `19772`, `20717`, `24501`, `24574`, `30084`, `30769`, `31039`, `31642-31646`, `engine/src/ds4/ds4_main.cpp:1698`, `1829-1848`, `4501-4758`
- **Befund:** *(Positiv: Kein CUDA-Memory-Leak im Steady-State gefunden.)* Verbleibender Host-Churn:
  1. **~180–250 `malloc`/`free`-Paare/Step im CPU-Lane-Hot-Path:** `want`, `qa` (feste kleine Größe `kWin`!), `slots` werden je MoE-Layer neu allokiert (`18925..19772`).
  2. **`eg_early_start` & `_draft` (`18561-18657`):** Per-Step Heap-`std::string`-Formatierung + `pk.get()` + neue `std::unordered_map` + `eg_cache_mu` über komplette Token×Ngram×Head-Schleife (`~0,1–0,4 ms/R` Jitter `[Schätzung]`).
  3. **~20+ verschachtelte `std::vector`s je Decode-Runde** in `ds4_main.cpp:4501-4758` (~40–80 Allocs/Runde) + `rc_tick()` Hit-List-Kopie (`20717`) + `now_ms()` in jeder Spin-Iteration im Helper-Wait (`24501, 24574`) + Prefill-`scratch`-/`bounds`-Allocs (`30084, 30769, 31039`).
  4. **Dauerbetriebs-RSS (`5×512K`):** `ds4_main.cpp:1829-1848` hält für jeden ausgelagerten Disk-Slot die vollen `std::vector<int32_t> tokens` (bis zu 2 MB/Slot → **~1,2 GB+ fragmentierter Host-Heap** bei ~600 Disk-Slots) dauerhaft im RAM; `slots.erase` (`1698`) verschiebt alle Folge-Slots.
- **Lösung:** Member-Scratch-Vektoren/Stack-Arrays, Engram-Pointer beim Laden cachen, `(++spins & 63) == 0` im Helper-Wait, und Token-Prefix-Hashes/Kompression oder harte Slot-Anzahl-Grenze für Disk-Slots.

### F64 · `2.659`-SM70-Varianten-Bloat, toter SM80-Code & ~50 fremde CUDA-Dateien in `maya-ds4` (6–12 min CI-Build)
- **Status:** offen (P2 Build/Clean-Architektur) · **Quelle:** Audit 16 · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_iq.cu:1128-1133`, `2532-2607`, `engine/CMakeLists.txt:201`, `442`, `530-531`, `1006-1061`, `1347`, `1370`, `engine/tests/ds4_iq_bench.cu`, `engine/src/ds4/w15/all.def`, `gpuexp.def:4-5`, `draft.def:3`, `engine/src/ds4/ds4_model.cu:34831-35896`, `38715-39020`
- **Befund:**
  1. **`ds4_iq.cu` allein erzeugt 2.260 der 2.659 SM70-Varianten:** Ungefiltertes kartesisches Produkt aus **19 Quant-Typen** × allen Kernel-Familien × **`DS4_IQ_PERSIST_BUILD=1` (100 % tot auf SM70 — laut eigenem Kommentar `:2604` nur SM80+ und ~2 % langsamer auf V100!)** × AMD-8065S-only `DS4_IQ_RP=4`/`DS4_IQ_AHEAD=1` (`:2580-2598`) + 4.498 LOC duplizierte Bench-Kopie `ds4_iq_bench.cu`.
  2. **`maya-ds4` linkt die gesamte `maya_kernels`-Bibliothek (`CMakeLists.txt:1347`):** Kompiliert **~50 fremde CUDA-Dateien** für GLM/QSA/GDN/PLE/S2 mit, obwohl `maya-ds4` genau **4 Dateien** nutzt (`exl3.cu`, `exl3_legacy.cu`, `sampler.cu`, `glm_fast.cu`)!
  3. **Altlasten im Monolithen:** `110` `W15(...)`-Schalter (inkl. überholter `gpuexp_q8k` und antwortändernder `draft_vram`), ~1.340 LOC inaktiver `MAYA_DS4_GRAPHS`/`MAYA_DS4_PIPE`-Code inline im Hot-Path, `ds4_plugin.cu` immer gelinkt.
- **Lösung:** Schlankes `maya_ds4_kernels`-Target (nur die 4 `.cu`-Dateien) + `DS4_IQ_PERSIST_BUILD=0` + `DS4_IQ_SM70_PROD_TYPES` für `prod-sm70` drücken Buildzeit und Fatbin-Größe drastisch.

### F65 · Engram-I/O & Prefetch: `engram_cut=1` live an (verliert Draft-Vorlauf), `engram_row`/`first` aus, ungeshardeter `EgRowCache` & 1-Miss-Queue ohne `io_uring`
- **Status:** offen (Quick Win + P2) · **Quelle:** Audit 19 (live gegengeprüft) · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_engram_io.hpp:64-261`, `419-446`, `724-750`, `799`, `924`, `engine/src/ds4/w15/engram.def:3-10`, `w15/engram.inc:107-189`, `engine/src/ds4/ds4_model.cu:9119-9134`, `18165`, `18254-18280`, `18383-18398`, `18475`, `18788-18793`, `28846-28873`, `37621`
- **Befund:** *(Live bestätigt: `DS4_ENGRAM_THREADS=16`, `MAYA_DS4_EG_RANDOM=1` und `DS4_ENGRAM_CACHE_MB=1024` sind bereits gesetzt.)*
  1. **`TLLX_LIVE_engram_cut=1` ist live an (`28871`):** Überspringt `eg_fly_issue` für die Draft-Tokens nach `draft_multi()` und verliert den Prefetch-Vorlauf bis Verify; gleichzeitig sind **`engram_row=0`**, **`engram_first=0`**, **`engram_join=0`** und **`engram_pp_cache=0`** alle AUS.
  2. **Ursache der `14,7 %` `EG_HINT_DECODE`-Ready-Rate (`F17`):** `hint_tokens()` stellt große Chunks mit niedrigster Priorität `kEgLow` (`qlo_`) ein; `eg_hint_pending()` meldet bereits bei 1 offenen Zeile `ready=0`, worauf `feed_release()` synchron in `eg_ahead_end()` blockiert.
  3. **NVMe-Miss-Tail (`~0,70 ms`):** Kein `io_uring`/Linux-`O_DIRECT` (`eg_direct` nur `#ifdef _WIN32`); im Decode ist jeder Miss ein eigener `Job` (`step=1`) über globale `mu_`/`done_mu_`; `EgRowCache` ist ungeshardet hinter einem einzigen `eg_cache_mu` (selbst `find()` schreibt `ref_[s]=1` + Clock-Eviction unter Lock); `eg_fly_issue()` allokiert pro Layer ein neues `std::unordered_set<uint64_t>` + `EgFlight::at_` (`unordered_map`).
- **Lösung:** `TLLX_LIVE_engram_cut=0` + `engram_row=1` + `engram_first=1` + `engram_pp_cache=1` (0 LOC ABAB testen, `−0,2..0,4 ms` bei kalten Runden `[Schätzung]`); mittelfristig `EgFlight` auf flache Tabellen + 16/64 Cache-Shards + Linux-`io_uring`-Batching. *(RAM-Hinweis: Host hat nur `~6,2 GiB` verfügbares RAM bei `Swap=0B` → `DS4_ENGRAM_RAM=1` wäre OOM-Risiko!)*

### F66 · VRAM-Placement (`DS4_RECENT_FIT=0`, `vram_rank=0`), `recoded_gu=13,6 %` (4 GiB/NUMA-Node!) & `lane_bands_cost()`
- **Status:** offen (Quick Win + P2) · **Quelle:** Audit 20 (live gegengeprüft) · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_place.hpp:39-139`, `engine/src/ds4/ds4_model.cu:4732-4733`, `5024-5026`, `5362-5396`, `14218-14262`, `14592-14601`, `19242-19254`, `19528-19536`, `21802-21849`, `engine/src/ds4/ds4_q4x_lru.hpp:187-259`, `engine/src/ds4/ds4_lane_bands.hpp:68-107`
- **Befund:** *(Live bestätigt: `DS4_PLACE_COST_W=1`, `TLLX_LIVE_lane_tail=1` und `TLLX_LIVE_tp_balance=21` [inkl. Bit 16] sind bereits aktiv.)*
  1. **`DS4_RECENT_FIT=0` (Default, live ungesetzt!):** Jeder IQ2-Layer (L20–39) mit `< recent_n + 2` (`< 34`) VRAM-Slots bekommt **0 Recency-Slots**! **`DS4_RECENT_FIT=1|2`** (0 LOC) vergibt `min(recent_n, n_slots - 2)` bzw. bepreist Floor+Static korrekt → **`+1,0 bis +2,5 %` VRAM-Hitrate (`~1,5–3,8 ms/R` weniger CPU-Lane `[Schätzung]`)** aus denselben 16 GiB!
  2. **`TLLX_LIVE_vram_rank=0` & `vram_heat=0` (live ungesetzt!):** `cache_queue()` läuft stur `L[0..39]` ab — frühe günstige IQ1_S-Layer schnappen sich die `sw_inflight=2`-Slots vor teureren IQ2-Layern (L20–39)! **`vram_rank=1` + `vram_heat=1`** (0 LOC) rankt Swaps global nach `place::move_gain(hot, cold, cost, bytes, mass)` (**`~1–2 ms/R`** `[Schätzung]`).
  3. **Echte Ursache für `recoded_gu = 13,6 %`:** `MAYA_DS4_Q4X_GB=8` wird auf `NH=2` NUMA-Nodes gespiegelt = **nur 4 GiB/Node** (~1.200–2.000 von ~13.700 RAM-Experten = 9–15 %), PLUS `MAYA_DS4_Q4X_PLAN=gain` deaktiviert `plan_preload_balanced()`, PLUS LRU-Hysterese (`min_age=4`, `margin=1.5 + 2`). *(Wichtig: Bei nur `6,2 GiB` verfügbarem Host-RAM ist `Q4X_GB=32..48` KEINE Option — OOM-Gefahr! Hebel sind `Q4X_PLAN`-Vergleich, lockerere LRU-Hysterese und mittelfristig ein nicht-gespiegeltes/geteiltes Q4X-Budget.)*
  4. **Lane-Bands:** Live steht `TLLX_LIVE_lane_small=0,0,2` (A/B gegen `24,64` testen); `lane_bands_cost()` kennt keinen Recode-Speedup und vergisst `case 29` (`IQ1_M` → stiller `return`).

### F67 · `DS4_VISION_FP16_TC=0` (V100 ohne BF16-TC!), `MAYA_LOOP_GUARD_MEMO=0` & `PrefixDisk` Byte-FNV-1a (`~1,3–2 s/GiB`)
- **Status:** offen (Quick Win + P2) · **Quelle:** Audit 21 (live gegengeprüft) · **Typ:** `[Code-Befund]`
- **Stellen:** `engine/src/ds4/ds4_vision.cu:56-62`, `215-216`, `513-544`, `634-656`, `engine/serve/ds4_vision.py:157-166`, `engine/serve/loop_guard.py:254-279`, `378-396`, `438-446`, `1076-1081`, `engine/src/ds4/ds4_prefix_disk.hpp:21-25`, `45-78`, `engine/src/ds4/ds4_main.cpp:2031`
- **Befund:** *(Live bestätigt: `MAYA_DS4_GPU_NEAR=7` und `MAYA_DS4_PREFIX_EPOCH` sind aktiv; `telemetry.py` ist 100 % frei von Hot-Path-SQLite/Locks; `ds4_vision.cu` erzeugt keine VRAM-Spikes.)*
  1. **`DS4_VISION_FP16_TC` live ungesetzt (Default `0`)!** V100 SM70 hat **keine BF16-Tensor-Cores** → Vision fällt auf **FP32-SIMT-Emulation** (`CUDA_R_16BF`) UND eine serielle Per-Head-Schleife statt `cublasGemmStridedBatchedEx` zurück! **`DS4_VISION_FP16_TC=1`** (0 LOC) beschleunigt Bild-Prefills auf V100 um **`~3–6×`** `[Schätzung]`. Außerdem hält `ds4_vision.py:157` `self.lock` während Pillow-`prepare()`.
  2. **`MAYA_LOOP_GUARD_MEMO` live ungesetzt (Default `False`)!** Jeder Request parst die gesamte Konversation neu (`json.loads/dumps` + `_units()`-Regex; ~32 ms bei 1.700 Messages), und `collapse()` ruft `echoes()` doppelt auf. **`MAYA_LOOP_GUARD_MEMO=1`** (0 LOC) eliminiert das. Auf dem Per-Token-Pfad nutzt `LoopDetector.seen` `list` + $O(|q|)$ `del q[:k]` statt `deque` (aber $O(1)$ in Gesamtlänge dank `P_MAX=2048`), und `ToolSafeGuard.push()` detokenisiert jedes Token doppelt + Regex pro Token (`~5–15 %` eines Python-Kerns bei 5 Streams `[Schätzung]`).
  3. **`PrefixDisk` (`MAYA_DS4_PREFIX_EPOCH` ist live aktiv!):** `ds4_prefix_disk.hpp:21-25` berechnet eine **skalare Byte-für-Byte-FNV-1a-Prüfsumme** (`~0,5–0,8 GB/s` = **`~1,3–2 s` CPU-Blockade je GiB** synchron im Request-Pfad `prefix_keep()` UND beim Start vor `DS4SLOT2`-Header-Check!) und schreibt `writing.tmp` ohne `fsync` → auf 64-Bit-Blockhash (xxHash/CRC32C) + Header-Vorprüfung umstellen.

---

## 6. Clean-Architecture-Blueprint („Top-Inference-Engineer-Zielzustand“ für 2× V100)

*Aus Audit 5 (Astra Max), integriert mit allen Detailfunden F01–F67 und Modularisierung/Test-Matrix aus Audit 16:*

1. **Schritt 0 (P0 — Stabilität & Dauerbetriebsfestigkeit ZUERST):**
   - **0a (Synchronisationsvertrag, Audit 17):** Monotone `response_ready`/`service_retired`-Tickets (**F68**), 64-Bit-Lane-Tickets + kontrollierter Wrap-Drain (**F69**), AR2-64-Bit-Progress/Drain gegen $2^{20}$-ABA (**F70**), atomarer `cache_switch()` (**F73**).
   - **0b (VMM & Checkpoints):** Transaktionale `KvTxn`-Admission + geprüfte `reset`/`snapshot`/`restore` (**F44/F74**) + `VmmKvPool` CoW-Prefix-Sharing (**F40**).
   - **0c (Skalierungs-Absicherung):** `mx_wait_kernel`-48-Row-Schleife (**F71**, 3 LOC) + `stream_fetch` Status-/Sequenz-Trennung vor jeder Hybrid-Nutzung (**F72**).
2. **Schritt 1 (Quick-Win-Paket — 0 LOC / Mini-Fixes):**
   - `live_tune.env`-Screening (ABAB): `DS4_RESTORE_NEAR=4096` + `DS4_LADDER=8192` (**F13**), `TLLX_LIVE_lane_swiglu_avx2=1` (**F55**), `TLLX_LIVE_lane_steal_fix=1` (**F35**), `TLLX_LIVE_cpu_numa_fast=1` (**F36**), `TLLX_LIVE_lane_smt=1` (**F37**), `TLLX_LIVE_vram_rank=1` + `vram_heat=1` (**F66**), `TLLX_LIVE_verify_conf=1|2` + `TLLX_LIVE_verify_suffix=1` (**F61/F14**), `TLLX_LIVE_engram_cut=0` + `engram_row=1` + `engram_first=1` + `engram_pp_cache=1` (**F65**), `TLLX_LIVE_head_poll_us=25` (**F03**), `MAYA_DS4_EG_HINT_DECODE=0` + `DS4_SETTLE_MS=0|25` (**F17**), `DS4_DECODE_FIRST=1` (**F38**).
   - Boot-/Build-Quick-Wins: `DS4_RECENT_FIT=1|2` (**F66**), `DS4_VISION_FP16_TC=1` + `MAYA_LOOP_GUARD_MEMO=1` (**F67**), `DS4_VRAM_SCRATCH=3` + `DS4_VRAM_ARENA=3` + `DS4_DRAFT_SEED_GPU1=1` (**F31**), `DS4_COPY_HUGETLB=1` mit statischen 2-MiB-HugePages (**F18**), `-Xcompiler=-march=broadwell,-mtune=broadwell` + CI-CUBIN-Report (**F34**), `DS4_IQ_PERSIST_BUILD=0` + schlankes `maya_ds4_kernels`-Target (**F64**).
3. **Schritt 2 (Host- & Ausführungsplanung bereinigen):** Einmaliger expliziter `ExecutionPlan` (ersetzt Flag-Chaos **F05**); fester `DeviceContext` pro GPU-Worker → weg mit PDL-`cudaGetDevice()`, globalem Scratch-Mutex und 80× `cudaSetDevice()` (**F50**); Hot-Path-Allocs/Locks raus (**F63**).
4. **Schritt 3 (Saubere Transport- & Sync-Schicht für PCIe ×8/×16 ohne P2P):** Einsegment-`Xfer` ohne `104-B`-Stack (**F45**); `wait_hw` + Copy-Engine-DMA für Unsplit (**F01**); AllReduce-Transport (`<64` Regs) vom Residual-Post entkoppeln (**F02**); Pinned-Async-`slot_save`/`restore` + Background-NVMe-Writer (**F15/F39**).
5. **Schritt 4 (Indexer + Attention als einheitlicher Long-Context-Datenfluss):** Query-Quantisierung 1× pro Query + Solo-Wide + `e2m1_prmt_x4` + `uint4` (**F06**); lokale Segment-TopK + `block_max` `float4` (**F27**); konfliktfreies SMEM-Swizzle + kompakte Partials + `v8_fp16_attention` mit `Pair` (**F07**) + dedizierter SWA-Fast-Path (`S=1`) (**F53**); 1-Pass-Online-Softmax-Prefill-Attention (**F48**); `finish_vec`-Spezialisierungen ohne `90/60 LDL/STL` (**F28**); langfristig TP2-Sharding der 4 Full-Scan-Indexer-Layer.
6. **Schritt 5 (MoE, Dense, Broadwell-AVX2 & mHC auf echte Arbeit reduzieren):** `Lane::load` auf `__ldcs` (**F19**); Broadwell-`f16c` + Prefetches + YMM-Spill-Fix (`IQ1`/`IQ2`/`q3x`, **F56–F58**); mHC-Norm 1× statt 24× pro Token + `hc_q8k`-Fusion (**F10**); kompakte MoE-Gruppendeskriptoren + `NE=4..8` + LUT-Reuse (**F08**); `Q5_K_R` + Gate/Up-SwiGLU-Epilog (**F20**); `q8r_mv` Double-Buffering + sauberes 4-Warp-WMMA ab `T≥8` (**F09/F21**); `set_tc_kernel` Load-vor-MMA-Überlappung (**F32**).
7. **Schritt 6 (LM-Head, Sampler & Drafter):** Exakte TP2-Head-Shortlist + QCAL-kompatibler `verify_multi_kernel` (`0 B` Stack!) (**F11/F51**); gebündelter 1-Graph-DSpark-Drafter (**F12**); Kaltstart-Parallelisierung `<60–90 s` (**F62**).
8. **Schritt 7 (Einheitliche CUDA Graphs):** 16-KB `GraphStepParams` Device-Buffer (**0× `SetParams`**) + `ng == 0`-No-Op → ~6–10 Graphen für 95 % der Produktion (Solo, Multi, Engram-TP2) (**F04** + Fusions **F23–F26**).

### 6.1 Modularisierungs-Schnitt (`ds4_model.cu`, 40.661 LOC → 8 Module, Audit 16)
Über einen internen Header `ds4_model_impl.cuh` ohne Verhaltensänderung trennbar in: `ds4_pack_geo.cpp` (reines C++), `ds4_vmm_kv_mgr.cu` (`F44`), `ds4_live_config.cpp` (`w15/`), `ds4_transport_tp2.cu` (`F01/F02/F45/F50`), `ds4_prefill_flow.cu` (`F10`), `ds4_decode_step.cu` (`F06/F07/F53/F11`), `ds4_graphs_pipe.cu` (`~1.340` LOC isoliert) und `ds4_drafter_verify.cu`.

### 6.2 Offline-Test- & Paritäts-Matrix (vor jedem Umbau, Audit 16)
- **Bereits voll in CI/lokal abgedeckt:** `F55–F58` (`build.yml` `cpu-lane` + `ds4_lane_bench --check --abba` + `prod-sm70` `zmm`-Gate), `F44` (`ds4_vmm_kv_test.cpp` — um ~30 LOC Multi-Region-Partial-Failure & CoW-Rollback erweitern), `F07/F53` (`ds4_multi_attn_test.cu` + SWA-Wraparound), `F01/F02/F45` (`ds4_peer_allreduce_test.cu` + `ds4_ar_decode_latency.cu`), `F06` (`index_tile128.py` + `ds4_index_score_tc.cu`), `F19` (`ds4_gguf_test` + `ds4_q6k_paths_bench`), E2E (`--opt15-check` + `Twins`-Harness).
- **Einzige zwei echte Test-Lücken (neu anlegen, modellfrei via `Twins`):** **`ds4_hc_parity_test.cu`** (**F10**) und **`ds4_shortlist_test.cu`** (**F11**).

### 6.3 Quick-Win Pre-Flight-Matrix (Live vs. Boot & Bitgleichheit, Audit 18 — `[Code-Befund]`)

| Schalter | Live / Boot | FP32-Bitgleich? | Voraussetzungen / Konflikte |
|---|---|---|---|
| `DS4_RESTORE_NEAR=4096` + `DS4_LADDER=8192` | **Live** | **Ja** | Braucht `RESTORE_SHARED_ONLY=1` (live erfüllt) & `marks_cap() > 0` |
| `TLLX_LIVE_lane_steal_fix=1` | **Live** | **Ja** | Braucht `POOL_FETCH=1` + `lane_steal>0` (erfüllt); bei `lane_smt=1` stehlen nur starke `hold==0`-Worker + Caller |
| `TLLX_LIVE_cpu_numa_fast=1` | **Live** | **Ja** | Braucht `MAYA_DS4_NUMA_HQ=1` (erfüllt); schließt ungenutztes `lane_pack` aus (`ds4_model.cu:19378`) |
| `TLLX_LIVE_lane_smt=1` | **Live** | **Ja** | Braucht `smt_sched=1` + `lane_sum>0` (beide live erfüllt) |
| `TLLX_LIVE_head_poll_us=25` | **Live** *(non-atomic int)* | **Ja** | OS-Timer-Minimum ~50 µs; A/B gegen `0`/`25`/`100` messen |
| `MAYA_DS4_EG_HINT_DECODE=0` | **Live** | **Ja** | Sofort sicher |
| `DS4_DECODE_FIRST=1` | **Live** | **Ja** | Partner **`MAYA_DS4_DECODE_GAP_MS`** (Default `750 ms`) ist **Boot-only** (`ds4_main.cpp:3408`)! |
| `TLLX_LIVE_lane_swiglu_avx2=1` | **Live** | **Nein** (`1e-6f` FMA-Poly) | Nur mit Logit-Drift-/Qualitätsprüfung & Freigabe dauerhaft einschalten (`iq1v_rows.cpp:58-74`) |
| `DS4_SETTLE_MS=25` | **Live** | Placement-sensibel | Kann Experten-Cache-Placement verschieben; Hit-/Swap-Zähler + Qualität prüfen |
| `DS4_VRAM_SCRATCH=3` | **Boot-only** | Placement-sensibel | **Achtung:** Bit 0 (`vram_heads`) greift nur bei gesetztem **`DS4_SPARSE_V2_SPLITS`** beim Boot (`ds4_model.cu:8660-8667`)! |
| `DS4_VRAM_ARENA=3` | **Boot-only** | Placement-sensibel | Aktiviert Bit 1 (`LightArena` in `run_set`, `13091`); auf Logit-Parität prüfen |
| `DS4_DRAFT_SEED_GPU1=1` | **Boot-only** | Projektion `memcmp`-gleich, Placement-sensibel | Gibt `83,6 MB` auf GPU0 frei; **`TLLX_LIVE_draft_seed` auslassen** (sonst Konflikt!) |

### 6.4 Verbindliche Phase-0/1-Spezifikation, SASS-Freigabekriterien & Rollback (Audit 17)
- **Umsetzungsreihenfolge:** (1) **F68, F69, F70, F73** (Service-Retirement, 64-Bit-Sequenzen/ABA, atomarer Cache-Commit) → (2) **F44 + F74** (`KvTxn` & geprüfte Checkpoints) → (3) **F71 + F72** (48-Row-Mirror & PCIe-Hybrid) → (4) **F45 + F50** (`xfer_put_1`/`xfer_get_1` `0 B` Stack + `DeviceContext`/`StreamContext` ohne PDL-Probe/Mutex) → (5) **F01 + F02** (`ResponsePlan` Software/HW × Mapped/DMA + getrenntes `ar2_transport` `≤ 64` Regs / `0 B` Stack + `ar2_post`).
- **Verbindliche SASS-/CI-Abnahme:** `xfer_put_1`/`xfer_get_1` `0 B` Stack & `0 LDL/STL`; `ar2_transport` `≤ 64` Regs (Ziel `< 64`), `0 B` Stack, kein pollender Post-CTA, exakte FP16/FP32-Rundungsinvariante; Wrap-/ABA-CI-Tests mit künstlich kurz vor Grenze (`0xfffffff0`, `1 + 2^20`, `0x7fffffff`) gestarteten Zählern; Fault-Injection an jeder `cuMemMap`/`SetAccess`/`Unmap`- und Snapshot-Position.
- **Harte Rollback-Regel:** Ein Fallback darf **nur vor dem ersten zustandsverändernden Submit oder nach nachgewiesenem Drain beider Ränge** erfolgen (niemals spontanes Re-Enqueue nach partiellen Copies/Collectives!).

---

## 7. Vorgemerkt für den nächsten Produktions-Start (unabhängig von den Audits)

- **Modell-Wechsel auf abliteriertes Pack:** `/data/UD-IQ1_M-abliterated/maya-ds4` (geprüft via `--pack-info`, 48.795 Tensoren). **Code-verifizierte Pflichtmaßnahmen beim Wechsel (Audit 12):**
  1. **`/nvme-slots` zwingend trennen oder leeren** (am besten eigener Bind-Mount `/mnt/deepseek-engram/slot-cache-abliterated:/nvme-slots`, damit der bestehende Rückweg-Cache unberührt bleibt!) — weil `slot_identity()` nur Dateigrößen prüft und `/nvme-slots` `MAYA_DS4_PREFIX_EPOCH` ignoriert (**F60**)!
  2. **`/ram/experts` leeren und beim ersten Start `DS4_COPY_MODE=create`** setzen (danach wieder `reuse`), weil `ds4_copy_cache.hpp:132` geänderte `ino`/`mtime` der Shards 2 & 3 erkennt und den Start unter `reuse` sonst abbricht.
  3. **`MAYA_DS4_PREFIX_EPOCH` anheben** (für `prefix_disk` Shared-Prefix-Store).
  4. **Unverändert wiederverwendbar:** `learned-fields-v1/fields.db`, `q4x-gain-broadwell.csv`, `live_tune.env` und `expert-profile.bin` (adaptiert sich weiter selbst).
  5. A/B-Speed-/Paritätsmessungen vorher sauber auf einheitlichem Pack durchführen.
