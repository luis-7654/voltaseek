# Voltaseek × DeepSeek-V4.1-Flash — Ultra-Deep Silicon-, Kernel-, OS- & Architektur-Audit (Ebene 1–7)

**Stand:** 2026-12-25, 05:06 CET *(Update v3: Wave 7 umgesetzt, in `w121`/`w122` gemessen & live auf Prod ausgerollt!)*  
**Live-Prod-Stand (seit 2026-12-25 04:06 UTC):** Image `tllx-ds4-bridge:wave7-a96c15d33c54` (`a96c15d`), `MAYA_DS4_IQ_REPACK=1` (40/40 Layer inkl. `IQ2_XS_R` + `MaxShared` 96 KiB = 2× Occupancy + `kPreload`), `MAYA_DS4_Q8_REPACK=1`, `MAYA_DS4_ARENA_THP=0` *(kritisch: `THP=1` löste bei 93 % vollem Host-RAM `kcompactd0` + `766.534` Compaction-Stalls aus!)*, exakt balanciertes `DS4_TP_SHARES` (`15× 4,5 + 25× 5,4` → **`265 / 265 MiB` VRAM frei am Start, +46 Extra-Experten dauerhaft im VRAM**, `109 / 117 MiB` nach 100K `xl`), permanente 0-Watt-Sysctls (`/etc/sysctl.d/99-voltaseek-tuning.conf`: `kernel.numa_balancing=0`, `vm.compaction_proactiveness=0`), aktive Wave-6+7-Live-Flags (`q6r_stage=1`, `q6r_v5=1`, `direct_ring=1`, `fly_gpu=1`, `sparse_v2=4`, `index_v7=2`, `ahead_off=1`, `launch_free=1`, `MAYA_DS4_NUMA_HQ=1`, `DS4_PP_AR2=2`, `pp_router_blas=1`, `pp_sparse_fp16=1`).  
**Gemessene Ergebnisse `w121` / `w122` `[gemessen]`:**
- **GPU `experts` (`gpu_trace=2`, `IQ_REPACK=1` Wave 7 vs. `IQ_REPACK=0` Wave 6):** Solo `3+3` **`18.22 → 15.02 ms` (−17,6 %)** · 2-User `6+6` **`29.84 → 24.84 ms` (−16,8 %)** · 3-User `6+10` **`43.83 → 30.07 ms` (−31,4 %!)**; GPU0/GPU1-Balance von `1.13 ms` auf **`0.35–0.44 ms`** geglättet; `attn_idx` (`2×16` `<96r` `__dp4a`) `1.054 → 0.975 ms` (−7,5 %).
- **Live-Prod-Abnahme (`w122`, `ARENA_THP=0`, `0` Fehlerzeilen):** Solo Code **`88,6 tok/s`** (`56,2 ms/R`, Spitze `code5` **`97,7 tok/s`**) · Solo Thinking **`57,6 tok/s`** (`60,9 ms/R`, Spitze `think5` `60,1 tok/s`; `kurz` 128 tok `55,2 ms / 69,8 tok/s`, `lane 28 ms`) · 2-User `p2` **`44,8 tok/s`** je Nutzer (**`89,6 tok/s`** Summe, `67,1 ms/R`, vs. Prod-Ref `86,9 ms / 35,5 tok/s` = **+26,2 %**) · 3-User `t3` **`31,5 tok/s`** je Nutzer (**`94,5 tok/s`** Summe, `90,7 ms/R`; `c-opt` `101,1 tok/s`) · Edit **`153,5 tok/s`** (`96,2 ms/R`) · **13,3K Prefill** **`1.679 tok/s` Schnitt / `1.810–1.880 tok/s` Peak** (`7,06–7,34 s` vs. `~9,15 s` Prod = **+20–30 %**) · 100K-Prompt (`xl`) **`1.606 tok/s`** Prefill, `121,1 ms/R` Decode · **24/24 Aufgaben (`100 %`) korrekt**, `0` abgeschnitten.

---

**Audit-Basis (v2, 2026-12-25 03:24 CET):**  
**Zielmaschine (`dl380`):** 2× Tesla V100-PCIE-16GB (`sm_70`, ECC aus, HBM2 @ 1053 MHz ≈ 1.008 GB/s, SM @ 1380 MHz, 80 SMs, 65.536 Regs/SM, 96 KiB SMEM opt-in, **kein NVLink / kein P2P**; **GPU 0 = PCIe 3.0 x8 in Slot 2 [CPU 0], ~5,8 GB/s**; **GPU 1 = PCIe 3.0 x16 in Slot 5 [CPU 1], ~12,2 GB/s**; **`80:03.0` Slot 4 auf GPU 1's Dual-x16-Riser ist LEER & voll x16!!**; `GPU0↔GPU1 = SYS` über QPI) + 2× Intel Xeon E5-2680 v4 (Broadwell-EP, 14C/28T je Sockel = 28C/56T, AVX2/FMA/F16C/BMI2/PDPE1GB, 70 MiB L3 gesamt, **10× 16 GiB 2400-MT/s-RDIMMs = 160 GiB, zwangsgedrosselt auf 2133 MT/s durch 1 einzelnen 2Rx4-Stick `PROC 1 DIMM 5` + 32 GiB 1-Kanal-Todeszone wegen 5 DIMMs/Sockel**, `scaling_governor=schedutil`, Engram `151 GiB` auf `/dev/sdc3` SSD `ROTA=0`).  
**Modell:** DeepSeek-V4.1-Flash `UD-IQ1_M` (`19.584 IQ2_XXS`, `17.280 IQ1_S`, `5.376 IQ2_XS`, `3.840 IQ2_S` geroutete Experten; `39 Q5_K + 81 Q8_0` Shared; `Q6_K_R` + `Q8_0_R` Dense; `BF16` Indexer/Kompressor; `40× F32` Router; `engram-Q6_K`; `dspark-xs2`).  
**Geprüfte Quellen:** Live-Messfenster `w120-wave6-261225` (`tllx-ds4-bridge:wave6-bf13eb82c836`, Branch `claude/v100-wave6-volta` `bf13eb8`), `/proc/vmstat`, `/proc/$P/smaps_rollup`, `perf stat` & `perf record` (`w6fast.stat.txt`, `w6fast.sym.txt`), x86-64-Disassembly via `objdump -d` auf dem ungestrippten Wave-6-Binary, vollständiges `.nv_fatbin`/CUBIN-Parsing aller **3.741 `sm_70`-Kernel** (Register, SMEM, Spills, Codegröße), 531 `gpu_trace=2`-Zeilen, `DS4_PP_PROF=1`-Logs und direkter Quellcode-Audit.

**Epistemische Kennzeichnung im gesamten Dokument:**
- **`[gemessen]`** — direkt aus `dl380`-Hardware-Countern, `w120-wave6`-JSONL, `gpu_trace`, `pp_prof`, `perf`, `/proc/*` oder CUBIN-Metadaten abgelesen.
- **`[gerechnet]`** — deterministisch aus gemessenen Bytes, Bandbreiten, Register-/SMEM-Formeln oder Zählern abgeleitet.
- **`[geschätzt]`** — begründete Prognose für Effekte, die noch nicht isoliert auf `dl380` gemessen wurden.

---

## 0. Ergebnisse des Testfensters `w120-wave6-261225` & Prod-Status

### 0.1 Operativer Status (verifiziert 2026-12-25 02:01 UTC / 03:01 CET)
- Der T3-Server-Neustart um 02:51 CET brach das Fenster-Skript mitten in Schritt 7 (direkt nach Abschluss der 24 Qualitätsaufgaben, vor `w6-xl` und `finish()`) ab.
- **Prod wurde sofort sauber wiederhergestellt:**
  - `tllx-strata` läuft wieder auf **`tllx-ds4-bridge:wave5b-a98164d13840`** (`running healthy`, Prewarm ok, `12.3 GiB` Host-RAM frei).
  - `live_tune.env`, `compose.gitops.yaml`, `engine-lifecycle.json`, `ds4-three.json`, `vm.compaction_proactiveness=20`, C6-Status identisch zum Vorher-Zustand.
  - DB-Annahme offen (`insert_jobs=true`, `insert_holds=true`, `ledger_drift=0`), `/root/claude24/WINDOW.lock` entfernt.

### 0.2 Vollständige Ergebnisse `w120-wave6` (`wave6-bf13eb82c836`, `[gemessen]`)

#### A) Infrastruktur, Integrität & Qualität
- **`Q8_0_R` In-Place-Repack:** 209 Matrizen (`1,70 GB`) in **`0,26 s`** repacked (`0 MiB` Zusatz-VRAM), **`q8r_check passed on every GPU`** (100 % bitgleich).
- **Alle Bitgleich-Selbsttests im Lauf bestanden:** `q6r_v5=1`, `q6r_v5=2`, `direct_ring=1`, `ar2_one=1`, `ar2_one=2` alle auf beiden V100 verifiziert.
- **Engine-Fehlerzeilen über das gesamte Fenster:** **`0`** (kein CUDA-Fehler, kein OOM, kein Verify-Mismatch).
- **24-Aufgaben-Qualitätstest (`w6fast.auf.jsonl`) auf vollem `W6_FAST`** *(inkl. Volta FP16-WMMA `sparse_v2=4`, INT8-`__dp4a`-Indexer `index_v7=2`, `mk_dp4a=1`)*:
  - **`24 / 24 richtig`** · **`10.046 Tokens` in `121,3 s` = `82,8 tok/s` Gesamtdurchsatz** · **`0` abgeschnitten**.

#### B) Einzel-Screening aller 21 Live-Hebel (auf `w6-base`, `tokens=128`)
> **Wichtige methodische Korrektur:** `w6-base` war beim allerersten `kurz`-Durchlauf unmittelbar nach Warmup noch kalt (`64,8 ms`), während danach alle Durchläufe bei `~55–58 ms` lagen. Für faire Einordnung zählen deshalb **`p2` (`71,1 ms`)**, **`t3` (`94,1 ms`)** sowie der **Absolute-Wert bei `kurz` (`~57–58 ms` als echte warme Baseline)**.

| Hebel | Flags | `kurz` (ms / tok/s) | `p2` (ms / Δ vs. Base) | `t3` (ms / Δ vs. Base) | Urteil |
|---|---|---:|---:|---:|---|
| `w6-base` *(kalt bei kurz)* | `IQ_REPACK=0, Q8_REPACK=1` | `64,8 / 60,3` | `71,1` | `94,1` | Basis |
| **`s-sv4`** | `sparse_v2=4` (Volta FP16-WMMA 2blk/SM) | **`55,0 / 73,9`** | **`65,4 (−8,0 %)`** | `91,7 (−2,6 %)` | **KLARER GEWINNER** |
| **`s-host`** | `compaction_proactiveness=0` (+C6) | **`55,7 / 73,0`** | `68,5 (−3,7 %)` | **`89,0 (−5,4 %)`** | **KLARER GEWINNER** |
| **`s-fly`** | `fly_gpu=1` (100 % bitgleich) | **`55,7 / 74,8`** | **`67,8 (−4,6 %)`** | `93,4 (−0,8 %)` | **KLARER GEWINNER** |
| **`s-idx2`** | `index_v7=2` (Volta INT8 `__dp4a`) | **`56,2 / 76,6`** | **`67,6 (−4,9 %)`** | `93,6 (−0,5 %)` | **GEWINNER** *(noch optimierbar: 184 Regs!)* |
| **`s-q6v5-1`** | `q6r_stage=1, q6r_v5=1` (bitgleich) | `57,4` | **`68,3 (−3,8 %)`** | **`91,6 (−2,7 %)`** | **GEWINNER** |
| **`s-ring`** | `direct_ring=1` (bitgleich) | `58,7` | `70,0 (−1,6 %)` | **`90,8 (−3,6 %, lane 70)`** | **GEWINNER** |
| `s-q8r1` | `q8r_rows=1` | `56,8 / 69,8` | `71,0 (−0,1 %)` | `91,8 (−2,5 %)` | Neutral/leicht gut |
| `s-spl8` | `v2_splits=8` | `55,9 / 70,5` | `69,7 (−2,0 %)` | `90,9 (−3,4 %)` | Gut für `v2=1` |
| `s-mk` | `mk_dp4a=1` | `55,8 / 75,3` | `68,7 (−3,4 %)` | `96,7 (+2,8 %)` | Gemischt |
| `s-idx1` | `index_v7=1` (FP16 WMMA) | `56,1 / 68,6` | `67,3 (−5,3 %)` | `96,8 (+2,9 %)` | Schwächer bei `t3` |
| `s-n8` | `n8_pair=1, n8_sign=1` | `56,4` | `71,9 (+1,1 %)` | `94,x` | **BREMS-FLAG** *(fälschlich gepickt)* |
| `s-ar2-2` | `ar2_one=2` | `56,9 / 73,1` | `68,3 (−3,8 %)` | **`99,2 (+5,4 %)`** | **BREMS-FLAG bei `t3`** *(fälschlich gepickt)* |
| `s-ltap` | `local_tap=1` | **`62,1`** | **`74,1 (+4,2 %)`** | `90,0 (−4,4 %)` | **BREMS-FLAG bei `kurz/p2`** *(fälschlich gepickt)* |
| `s-q6v5-2` | `q6r_stage=1, q6r_v5=2` | `62,4` | `75,3 (+5,9 %)` | `103,3 (+9,7 %)` | Verwerfen |
| `s-ar2-1` | `ar2_one=1` | `57,2` | `70,8` | `103,7 (+10,2 %)` | Verwerfen |

#### C) Gespiegelte Vollmessungen (Schritt 4), Edit & 13,3K-Prefill (Schritt 5)
> **Ursache für die gebremsten `w6-exact`/`w6-fast`-Zahlen in Schritt 4:** Weil `pick_w6.py` gegen das kalte `w6-base kurz = 64,8 ms` selektierte, nahm es die 3 regressiven Flags **`local_tap=1` + `ar2_one=2` + `n8_pair/sign=1`** mit auf! Das bereinigte Wave-6-Set **ohne** diese 3 Bremsen (`q6r_stage=1 q6r_v5=1 direct_ring=1 fly_gpu=1` für Exact + `sparse_v2=4 index_v7=2` für Fast) wurde dadurch noch nicht sauber isoliert gemessen.

| Lauf | `kurz2` Solo (ms / tok/R / tok/s) | `p2` 2-User (ms / tok/s je User) | `t3` 3-User (ms / tok/s je User) | Anmerkung |
|---|---:|---:|---:|---|
| `prod-solo` (`wave5b`, warm) | `59,3 / 3,89 / 65,6` *(Code `79–84`, Think `53–57`)* | — | — | `lane 38,8`, `cpu 17,5 %` |
| **`w6-base-1`** *(ohne die 3 Bremsen)* | **`57,7 / 4,04 / 70,0`** *(Code `79–92`, Think `53–70`)* | `71,4 / 40,5` | **`88,3 / 30,4`** | `lane 34,9` (`−3,9 ms`), `cpu 13,9 %` |
| **`w6-base-2`** *(ohne die 3 Bremsen)* | **`59,1 / 3,89 / 65,8`** *(Code bis **`100,9 tok/s`**!)* | **`66,8 / 43,6`** | **`89,5 / 31,2`** | `lane 34,7` |
| `w6-exact-1 / -2` *(MIT 3 Bremsen)* | `60,8 / 60,2` (`65,3 / 64,9`) | `69,6 / 68,5` (`43,8 / 43,2`) | `92,2 / 88,6` (`31,5 / 31,3`) | `local_tap + ar2_one + n8` kosten `~2–4 ms` |
| `w6-fast-1 / -2` *(MIT 3 Bremsen)* | `61,4 / 59,8` (`62,9 / 65,4`) | **`68,8 / 67,5`** (`43,7 / 43,8`) | `92,5 / 95,8` (`30,4 / 32,8`) | Trotz 3 Bremsen stark bei `p2` |
| `w6-edit` (`edit`, 160 tok) | **`101,6 ms · 14,37 tok/R · 141,4 tok/s`** | — | — | `lane 59,1`, `cpu 9,1 %` |
| `trace-w6-exact` vs. `trace-w6-fast` | `69,6 → 64,6 ms` (**`−5,0 ms`**) | `84,1 → 78,0 ms` (**`−6,1 ms`**) | `112,4 → 101,5 ms` (**`−10,9 ms`**) | inkl. `gpu_trace=2` Event-Overhead |

#### D) 13,3K-Prefill-Anatomie (`DS4_PP_PROF=1`, `13.281` Tokens, `[gemessen]`)
| Phase | `pp-w6-exact` (FP32 AR) GPU0 / GPU1 | `pp-w6-f16` (`DS4_PP_AR2=2`) GPU0 / GPU1 | Anteil (bei FP16-AR) |
|---|---:|---:|---:|
| **Gesamt-Wandzeit** | **`8.939–10.142 ms`** (`1.310–1.485 tok/s`) | **`7.530–7.537 ms`** (**`1.764 tok/s`**, **`−15,8 %`**) | **100 %** |
| `experts` (60 Flow-Slices, `set_tc_kernel`) | `3.348–4.059 / 2.837–4.068 ms` | **`3.206 / 2.605 ms`** (**`+601 ms` PCIe-x8-Gap auf GPU 0!**) | **42,6 %** |
| `attention` gesamt | `3.575 / 3.586 ms` | **`2.942–2.959 ms`** | **39,2 %** |
| ↳ `sparse` (`sparse_attn_v7_kernel`, 2-Pass!) | `1.032 ms` | **`1.032 ms`** | *13,7 %* |
| ↳ `ar + HC` (Attention All-Reduce + HC) | `1.330 / 1.361 ms` | **`706–734 ms`** (`−624 ms` durch FP16-Wire!) | *9,5 %* |
| ↳ `Engram + mixing + projections` | `417 / 396 ms` | `410 / 396 ms` | *5,4 %* |
| ↳ `output` (`wo_a + wo_b`) | `358 / 357 ms` | `358 / 358 ms` | *4,8 %* |
| ↳ `compression + indexer` | `246 / 247 ms` | `246 / 246 ms` | *3,3 %* |
| ↳ `q` (`finish(c.q)`) | `192 ms` | `192 ms` | *2,5 %* |
| `routing + shared expert` (`gemv_f32`!) | `554 / 537 ms` | **`556 / 538 ms`** | **7,4 %** |
| `post` (`lane sum, AR, residual`) | `1.895 / 1.903 ms` | **`720 / 1.340 ms`** (**GPU 1 wartet `620 ms` leer auf GPU 0!**) | **9,6 % (GPU 0)** |
| `between layers` | `14 / 7 ms` | `14 / 8 ms` | 0,2 % |

---

## 1. Exakte Ist-Anatomie eines Decode-Schritts auf Wave 6 (`gpu_trace=2`, `[gemessen]`)

Aus `/root/ds4-backup-w120-wave6-261225/w6_trace_pp.log` (`ds4_step_trace.cuh:148`: Feld 2 = **Rank 0 / GPU 0 [PCIe x8]**, Feld 3 = **Rank 1 / GPU 1 [PCIe x16]**). Da in Prod bereits `TLLX_LIVE_tp_balance=5` (`PeerPublish | PeerConsume`) aktiv ist, liegen `publish` und `combine` bereits auf **GPU 1** — weshalb nun **GPU 0** in `tp` (`ar2_kernel`) auf GPU 1 wartet!

| Stage (`trace-w6-fast`, `gpu_trace=2`) | Solo `3+3` (N=84) GPU0 / GPU1 | 2-User `5+6` (N=8) GPU0 / GPU1 | 3-User `6+10` (N=7) GPU0 / GPU1 | Physik-Untergrenze (Solo) `[gerechnet]` |
|---|---:|---:|---:|---:|
| **`attn` gesamt** | **`20,82 / 20,84 ms`** | **`23,96 / 23,95 ms`** | **`29,46 / 29,48 ms`** | **~3,5–5,0 ms** |
| ↳ `attn_out` (`oa` + `ob`, `Q6_K_R`) | `5,33 / 5,33 ms` (`2,50 + 2,66`) | `6,32 / 6,33 ms` (`3,01 + 3,15`) | — | ~1,3 ms (HBM2) |
| ↳ `attn_proj` (`qakv` + `qb`, `Q6_K_R`) | `4,82 / 4,85 ms` (`1,57 + 3,25`) | `5,65 / 5,67 ms` (`2,18 + 3,47`) | — | ~1,4 ms (HBM2) |
| ↳ `attn_sparse` (`sparse_v7_fp16`) | `3,24 / 3,22 ms` | `4,32 / 4,27 ms` | — | ~0,6–0,9 ms |
| ↳ `attn_hc` (`hc_msn`) | `2,12 / 2,12 ms` | `2,50 / 2,49 ms` | — | ~0,4 ms |
| ↳ **`attn_engram`** *(nur 2 Layer!)* | **`1,92 / 1,93 ms`** *(exact `1,58`)* | **`1,60 / 1,62 ms`** | — | **< 0,15 ms** |
| ↳ `attn_win` (SWA) | `1,53 / 1,53 ms` | `1,54 / 1,53 ms` | — | ~0,3 ms |
| ↳ `attn_idx` (`index_dp4a_v7`, 184 Regs!) | `1,22 / 1,22 ms` | `1,43 / 1,45 ms` | — | ~0,35 ms |
| ↳ `attn_topk` | `0,47 / 0,47 ms` | `0,42 / 0,42 ms` | — | ~0,15 ms |
| ↳ `attn_rest` | `0,17 / 0,17 ms` | `0,17 / 0,17 ms` | — | ~0,05 ms |
| **`experts` (VRAM-MoE)** | **`18,49 / 17,34 ms`** *(+1,15 GPU0!)* | **`27,11 / 25,46 ms`** *(+1,65 GPU0!)* | **`44,32 / 40,95 ms`** *(+3,37 GPU0!)* | **~2,2–3,0 ms** (HBM2) |
| **`route` (Router + Shared + Publish)** | `5,32 / 6,43 ms` *(+1,11 GPU1)* | `6,17 / 7,51 ms` *(+1,34 GPU1)* | `6,49 / 8,07 ms` *(+1,58 GPU1)* | ~1,5 ms |
| **`wait` (GPU 1 wartet auf CPU-Lane!)** | **`0,00 / 4,83 ms`** *(exact `8,86`!)* | **`0,00 / 15,89 ms`** *(6+6: `22,02`!)* | **`0,00 / 27,28 ms`** | **0,00 ms** (versteckt) |
| **`combine` (GPU 1 liest `rp.part`)** | `0,58 / 2,64 ms` | `0,59 / 3,90 ms` | `0,61 / 5,34 ms` | ~0,6 ms (FP16 + Split) |
| **`tp` (All-Reduce — GPU 0 spinnt leer!)** | **`11,38 / 4,45 ms`** *(exact `15,48`!)* | **`24,72 / 5,73 ms`** *(6+6: `31,23`!)* | **`38,39 / 8,07 ms`** | **~1,5–2,0 ms** |
| `residual` + `gap` | `0,52 / 0,53 ms` | `0,52 / 0,53 ms` | `0,52 / 0,53 ms` | ~0,2 ms |
| `head` (`head_rank=0`, GPU 0 x8!) | `0,93 / 0,64 ms` | `1,47 / 0,94 ms` | `1,90 / 1,12 ms` | ~0,4 ms |
| **Summe GPU-Trace (inkl. Event-Overhead)** | **`58,10 / 57,78 ms`** | **`84,59 / 84,01 ms`** | **`121,75 / 120,94 ms`** | **~10–13 ms** |
| **+ `draft_ms` (DSpark, SERIELL pro Runde!)** | **`+3,4 bis +4,5 ms`** (`anatomy`) | **`+3,4 bis +4,5 ms`** | **`+3,4 bis +4,1 ms`** | **~0,5–1,2 ms** *(überlappt/Graph)* |

> **Zentraler Befund — GPU IST DER #1 BOTTLENECK (nicht CPU!):**
> Direkte Auswertung aller `gpu_trace=2`-Messpunkte aus `/root/ds4-backup-w120-wave6-261225/w6_trace_pp.log` (`GPU1_pure` = `attn + route + experts + combine + tp + residual + head + gap`, also **100 % GPU-Arbeit OHNE CPU-`wait`**) `[gemessen]`:
>
> | Modus / `rows` | `N` | Gesamt (GPU1) | **Reine GPU-Arbeit** | **GPU-Anteil** | CPU-`wait` | `attn` | `experts` (G0/G1) | `route` (G0/G1) | `comb` | `tp` (G0/G1) |
> |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
> | **`2+2` (`pair-eager`)** | `31` | `48,2 ms` | **`45,3 ms`** | **`94,1 %`** | `2,86 ms` | `19,19` | `14,29 / 13,39` | `4,83 / 5,89` | `2,02` | `8,41 / 3,87` |
> | **`3+2` (`pair-eager`)** | `21` | `53,3 ms` | **`48,6 ms`** | **`91,2 %`** | `4,69 ms` | `19,93` | `15,91 / 14,94` | `5,11 / 6,20` | `2,35` | `10,86 / 4,17` |
> | **Solo `3+3` (`eager`)** | `180` | `58,7 ms` | **`52,5 ms`** | **`89,5 %`** | `6,14 ms` | `20,74` | `18,21 / 17,08` | `5,32 / 6,44` | `2,67` | `12,62 / 4,42` |
> | **`6+4` (`triple-eager`)** | `15` | `78,9 ms` | **`68,7 ms`** | **`87,0 %`** | `10,25 ms` | `25,08` | `27,17 / 25,43` | `6,10 / 7,32` | `3,89` | `18,53 / 5,51` |
> | **`6+6` (`pair-eager`)** | `12` | `83,8 ms` | **`72,2 ms`** | **`86,1 %`** | `11,65 ms` | `24,80` | `29,86 / 28,10` | `6,43 / 7,74` | `4,11` | `20,71 / 5,94` |
> | **`6+10` (`triple-eager`)** | `12` | `127,1 ms` | **`90,5 ms`** | **`71,2 %`** | `36,62 ms` | `27,04` | `43,83 / 40,46` | `6,49 / 8,08` | `5,34` | `47,63 / 7,94` |
>
> **Klare Konsequenz:** Selbst wenn die CPU-Lane magisch **`0,00 ms`** kosten würde, bliebe Solo bei **`52,5 ms` + `3,9 ms` DSpark = `56,4 ms`** und 2-User `6+6` bei **`72,2 ms`**! **86–94 % der Zeit bei Solo/2-User und 71–87 % bei 3-User sind reine V100-GPU-Zeit** — bei nur **~18–48 % HBM2-Nutzung** und **< 3 % Tensor-Core-Nutzung**!

---

## 2A. DIE BRUTALSTEN GPU- & HARDWARE-VERBRECHEN (Ziel: die 52,5–90,5 ms reine V100-Zeit!)

### GPU-BOMBE #0 [BARE-METAL GPU-INTERCONNECT]: **LEERER, VOLLER `PCIe 3.0 x16`-SLOT 4 (`80:03.0`) AUF GPU 1'S RISER!**
**Direkt verifiziert per `lspci -vv` + `dmidecode -t slot` auf `dl380` `[gemessen]`:**
- Primary Riser (CPU 0): Slots 1, 2, 3 (`00:02.0`, `00:03.2`, `00:03.0`) sind **alle elektrisch nur `x8`** (`LnkCap: Width x8`). **GPU 0 (`0b:00.0`) steckt in Slot 2 (`x8` = ~5,8 GB/s real)!**
- Secondary Riser (CPU 1) ist der **Dual-x16-GPU-Riser**: Slot 5 (`80:02.0`, `x16`) trägt GPU 1 (`84:00.0`) — **und Slot 4 (`80:03.0`, `LnkCap: 8GT/s, Width x16`, Long) ist `Available` (KOMPLETT LEER!!)!**
- **Was Umstecken von GPU 0 (Slot 2 → Slot 4) bewirkt** *(vorbehaltlich physischer Dual-Slot-Freigängigkeit + 8-Pin-EPS-Kabel + Kühlung im DL380 Gen9!)*:
  1. **Verdoppelt GPU 0's PCIe-Bandbreite** (`~5,8 → ~11–12,2 GB/s`), löscht den **`+601 ms` GPU-0-Prefill-Stau** und halbiert `combine`/`tp`/DSpark-Transfers.
  2. **Beide V100 hängen am selben CPU-1-IIO (`PHB/NODE` statt `SYS`)**: **ZERO QPI-Hop** auf allen 160 All-Reduces pro Schritt **und potenziell echtes direktes PCIe-P2P (`cudaDeviceEnablePeerAccess`)** ohne Umweg über Host-DRAM! *(Ehrlicher Hinweis: CPU 1 hat 40 PCIe-Lanes = `x16 + x16 + x8`, beide GPUs laufen elektrisch voll x16; bei sehr hoher gleichzeitiger Host↔GPU-DMA-Last teilen sie sich Sockel 1's 4 DDR4-Kanäle — im echten Betrieb überwiegt das Ende von x8 + QPI deutlich.)*

---

### GPU-BOMBE #1 [`experts` = `18,21 ms` Solo / `29,86 ms` `6+6` / `43,83 ms` `6+10` vs. `5,5–8,5 ms` HBM2-Floor!]: **5× unter V100-Physik & 0 % Tensor Cores!**
**Exakte Byte-Rechnung aus `/var/lib/docker/volumes/tllx_deepseek_1214_data/_data/UD-IQ1_M/maya-ds4/tensors.txt` (`p[5]`) `[gemessen/gerechnet]`:**
- Routed-Expert-Größe je GPU (`w1+w3+w2`): `IQ1_S` `3,30 MiB`, `IQ2_XXS` `4,35 MiB`, `IQ2_XS` `4,88 MiB`, `IQ2_S` `5,41 MiB` → gewichteter Schnitt **`~4,2 MB` auf GPU 0 (`5/9`) / `~3,6 MB` auf GPU 1 (`4/9`)**.
- Solo `3+3`: `~1.000` unique GPU-Experten (`~4,2 GB`) + Shared Expert (`689 MiB/GPU × 2 = 1,38 GB`) = **`~5,5 GB` → `5,5 ms` HBM2-Floor** vs. **`18,21 ms` gemessen (`3,3×` drüber = nur `305 GB/s`!)**.
- 3-User `6+10`: `~1.700–2.000` unique Experten + Shared = **`~8,5 GB` → `8,5 ms` HBM2-Floor** vs. **`43,83 ms` gemessen (`5,2×` drüber = nur `180 GB/s`!)**.

**Alle 7 direkt im Code bewiesenen GPU-Ursachen (`ds4_iq.cu`, `ds4_iq_planes.cuh`, `ds4_gguf.cu`, `ds4_model.cu`):**
1. **`IQ_REPACK=0` quält `gate_up_kernel` / `down_kernel` ohne Prefetch & mit Bank-Konflikten:**
   - `ds4_iq.cu:1006`: **`Ahead::on = false`** fest verdrahtet für `IQ2_XXS`, `IQ2_XS`, `IQ2_S` (**63 % aller Experten — 0 Software-Prefetch!**).
   - `ds4_iq.cu:359-385`: Unaligned 16-Bit-`ld2()`-Loads + **Single-Copy-`tab[]`-SMEM (`4,4–8×` Bank-Konflikte!)**.
   - `ds4_iq.cu:1137-1157`: **`gate_up_kernel` lädt `xa, xb, dx` ZWEIMAL pro Iteration** (separat für Gate & Up, ohne `__ldg`)!
   - **100 % aller Bit-Entpackung, Adress-`IMAD`s UND `__dp4a` verstopfen Voltas EINZIGE 16-wide INT32-Pipe pro Sub-Partition**, während alle 16 FP32-Cores, die FP16x2-Pipe und **alle 640 Volta Tensor Cores (`125 TFLOPS`, `HMMA.884`) zu 100 % brachliegen!**
2. **`IQ_REPACK=1` (`ds4_iq_planes.cuh`) wurde auf V100 von 4 Bugs sabotiert:**
   - **Fehlendes `MaxShared` (`96 KiB`)** trotz Kommentar in `ds4_iq_planes.cuh:17` → **`40.960 B` SMEM fällt auf 1 Block/SM (25 % statt 50 % Occupancy)!**
   - **`ds4_iq_planes.cuh:175`: `kPreload = (NE == 1)`** → sobald `NE >= 2` (JEDER `3+3`/`6+6`/`6+10`-Schritt!), ist **Software-Prefetch komplett AUS!**
   - **`ds4_iq_planes.cuh:333`** kennt **weder `IQ2_XS_R` noch `IQ2_S_R`** (`9.216` Matrizen im Modell bleiben un-repacked!).
   - **`ds4_iq_planes.cuh:183,201`**: Bei `IQ1_S_R` rechnen alle ~80 Blöcke pro Experte `sums_of(x)` **80× redundant** neu statt 1× im `q8k_quant_kernel`, und bei `ne > 4` (`6+6`/`6+10`) liest `for (mm = m0; mm < m1; mm += 4)` den **gesamten Experten mehrfach aus HBM2!**
3. **`TLLX_LIVE_one_stream=2` schaltet `TLLX_LIVE_shared_side=1` STILL AB (`ds4_model.cu:34526`)!**
   - `live_tune.env` setzt `TLLX_LIVE_shared_side=1` UND `TLLX_LIVE_one_stream=2` → `!wp.one_stream` wird `false` → **der komplette Shared Expert (`39× Q5_K` un-repacked! + `90× Q8_0` = `1,38 GB/Runde`) läuft seriell INSIDE `experts` (`~3,5–4,5 ms`)!** (`one_stream=2` killt außerdem still `DS4_LANE_RESP_DMA=1`, `FRONT_SIDE` und `ATTN_OL`!)
4. **`ds4_gguf.cu:2478`: `iq_act_quant(..., a.T * 8, ...)` quantisiert `T * 8` Zeilen statt `T * 6` (25 % Müll-Zeilen + alle CPU-Slots!)** — und `moe_skinny::use` (`ds4_moe_skinny.hpp:12`) prüft hart `ff == 768 || ff == 1536` und greift bei DeepSeek (`ff = 1024/1280`) **NIEMALS**!
5. **`win_experts` launcht blind `grid.y = T * 6` (`18..60`) Gruppen**, wovon ~50–65 % leer abbrechen!
6. **DER VOLTA-TENSOR-CORE-DURCHBRUCH FÜR `experts` (bei `NE >= 3..16`, `6+6`/`6+10` & unsplit `T=6`):**
   - Statt `8 × NE` serielle `__dp4a`-Befehle auf der überfüllten INT32-Pipe (bei `NE=8`: **64 `__dp4a` pro Subblock!**) entpackt ein Warp die Gewichte direkt über eine **FP16-LUT (`half2`)** und jagt den Dot-Product durch **Voltas 640 `HMMA.884` Tensor Cores** — **1 Tensor-Core-Instruktion ersetzt 32–64 INT32-`__dp4a`s**, parallel zur INT32-Entpackung! Das bricht die `43,83 ms` (`6+10`) bzw. `29,86 ms` (`6+6`) Richtung HBM2-Floor (**`−8 bis −18 ms` bei Multi-User, `−5 bis −8 ms` Solo!**).

---

### GPU-BOMBE #2 [`attn_proj + attn_out` = `10,15 ms` Solo für `2,44 GB/GPU` + `3+3`-Split-Steuer = `~13–15 ms`!]: **4,2× über unsplit HBM2!**
**Exakte `tensors.txt`-Größen aller Attention-Gewichte über alle 40 Layer (pro GPU TP2) `[gemessen/gerechnet]`:**
- `wq_a` (`225 MiB` repl.) + `wkv` (`90 MiB` repl.) = **`315 MiB`** → unsplit `0,33 ms` / `3+3` `0,66 ms` (**gemessen: `1,57 ms` = `2,4×` drüber!**)
- `wq_b` (`1.440 MiB` / 2) = **`720 MiB`** → unsplit `0,75 ms` / `3+3` `1,50 ms` (**gemessen: `3,25 ms` = `2,2×` drüber!**)
- `wo_a` (`1.152 MiB` / 2) = **`576 MiB`** → unsplit `0,60 ms` / `3+3` `1,20 ms` (**gemessen: `2,50 ms` = `2,1×` drüber!**)
- `wo_b` (`1.440 MiB` / 2) = **`720 MiB`** → unsplit `0,75 ms` / `3+3` `1,50 ms` (**gemessen: `2,66 ms` = `1,8×` drüber!**)
- **Summe:** **`2,44 GB/GPU`** (`2,42 ms` unsplit / `4,84 ms` bei `3+3`) — **real `10,15 ms` (`480 GB/s` = < 48 % HBM2)!**
- **Ursachen:** (a) **`3+3`-Split bei Solo** verdoppelt ALLE Dense-Gewichts-Reads (`attn_proj`, `attn_out`, `hc_msn`, `route`, `shared_expert`), All-Reduces (`160` statt `80`) & Kernel-Launches (**kostet `~13–15 ms` reine GPU-Zeit**, obwohl CPU-Wait Solo nur `6,1 ms` ist — sobald CPU-Lane unter `~12 ms` fällt oder in VRAM-reichen Layern, spart unsplit `T=6` sofort `−10 bis −14 ms`!); (b) `q6r_pair_kernel`/`q6r_kernel` ohne `MaxShared` (`12,5 %` Occupancy); (c) `wo_a → wo_b` ohne gefustes `Q8` (80 extra Launches + HBM2-Roundtrips); (d) `attn_pl = false`-Bug bei gemischtem `Q6_K_R + Q8_0_R`.

---

### GPU-BOMBE #3 [`route` = `6,44 ms` + `attn_hc` = `2,12 ms` + `DS4_TP_SHARES` + `DSpark` = `3,97 ms`]: **Vier reine GPU-Selbstsabotagen!**
1. **TOTES `DS4_AHEAD=1` läuft in Prod & Wave 6 JEDE Halbschicht auf GPU 1 (`ds4_model.cu:34569,34605`):**
   - Weil `DS4_AHEAD` nicht auf `0` gesetzt ist, rechnet GPU 1 `gemv_f32_pair` = **2× `384×5120` F32 (`15,72 MB` × 80 = `1,26 GB` F32!!)** + doppeltes `route_pair_kernel`, um tote SSD-Lookahead-Guesses (`req->ahead`) zu schreiben — obwohl 100 % der Experten im RAM liegen! Kostet direkt **`+1,12 bis +1,59 ms` auf GPU 1** (`route 6,44 vs 5,32 ms`)! Zudem belegt `l.gate_w` in `F32` **`300 MiB` VRAM/GPU** (`FP16` halbiert VRAM & Bandbreite!).
2. **`hc_msn_wide_kernel` (`attn_hc 2,12 ms` + FFN-`hc_msn ~2,1 ms` = `~4,2 ms` für `161 MiB` F32!):**
   - `ds4_kernels.cu:933-990` liest `l.hca_fn` / `l.hcf_fn` (`F32`, **`161 MiB` VRAM/GPU**!) **`T` Mal pro Halbschicht** (`3×–10×` redundanter HBM2-Traffic!), launcht nur `T=3` Blöcke auf 80 SMs für den Norm-Tail, und rechnet **20 serielle Sinkhorn-Iterationen (40 FP32-Divs + 160 Shuffles) auf EINEM EINZIGEN WARP** während 79 SMs schlafen! (`FP16`-Gewichte + 1× Weight-Read über alle `T` Tokens + paralleler Sinkhorn → **`~4,2 ms → ~0,9 ms`!**)
3. **`DS4_TP_SHARES` steht verkehrt herum (`compose.gitops.yaml`: `5,4` in 30 von 40 Layern!):**
   - Gibt der **langsamen `PCIe x8` GPU 0** (die nur `0,1 GB` VRAM frei hat!) **`5/9` = `1280` FF** (`+25 %` mehr MoE-Arbeit!) und der **schnellen `PCIe x16` GPU 1** (`0,5 GB` frei!) nur `4/9` = `1024` FF!
   - Direkt gemessen: `experts` GPU 0 ist **`+1,13 ms` Solo / `+3,37 ms` `6+10` / `+601 ms` im 13,3K-Prefill** langsamer als GPU 1!
4. **`DSpark` (`3,97 ms` SERIELL!) wird per `MAYA_DS4_DRAFT_SPREAD=1` über PCIe x8 ↔ QPI ↔ PCIe x16 zerrissen!**
   - `ds4_model.cu:25140-25231`: `block 0` läuft auf **GPU 0 (x8)**, `blocks 1,2` laufen auf **GPU 1 (x16)**! Jede serielle Draft-Runde schiebt `1,64 MB` (`h` + `pre`) per `xfer_put`/`xfer_get` über **PCIe x8 → Host RAM → QPI → PCIe x16** von GPU 0 zu GPU 1 und `100 KB` (`x`) wieder zurück zu GPU 0 für den Head — **obwohl GPU 1 `400 MiB` mehr freies VRAM hat!** Alle 3 Blöcke auf **eine Karte (GPU 1)** + CUDA Graph drückt `draft_ms` von **`4,0 ms` auf `~1,2–1,8 ms`** und gibt GPU 0 Block-0-VRAM für mehr TP2-Experten frei!
5. **`attn_win` = `1,52 ms` (völlig konstant bei `2+2`, `3+3`, `6+10`!) — `586 KiB` SASS-I-Cache-Thrashing + 80 Eager-Launches:**
   - Für nur ~2 MB KV-Window-Daten (`0,002 ms` HBM2-Floor!) bremst `finish_vec` (`586 KiB` SASS = **18× Voltas 32 KiB L1-I-Cache!**) + Eager-Dispatch auf `1,52 ms` aus!
6. **`MAYA_DS4_GRAPHS=0` + `MAYA_DS4_LANE_PIPE_GRAPHS=0` + `TLLX_LIVE_solo_eager=1` (`captures=0 hits=0`!):**
   - Jeder Decode-Schritt feuert **~2.500 einzelne Eager-`cudaLaunchKernel`-Calls** (`layers_ms` Host-Submit `18–31 ms` in `anatomy`!).

---

## 2B. WEITERE SILICON-, OS- & ARCHITEKTUR-BOMBSHELLS (Details + Bare-Metal-RAM/CPU für die restlichen 10–29 % `wait`)

*(Anmerkung zum Bare-Metal-RAM-Audit auf `dl380` via `dmidecode -t memory` + `cpufreq` `[gemessen]`: Alle 10 DIMMs sind **2400-MT/s-RDIMMs**, werden aber auf **`2133 MT/s` (−12,5 %)** gedrosselt, weil ein einzelner Stick (**`PROC 1 DIMM 5`**, `2Rx4`) als Rank-2 im Sekundärslot hinter einem Rank-1-Stick (`PROC 1 DIMM 4`, `1Rx4`) steckt! Zudem erzeugen **5 DIMMs/Sockel** (`32+16+16+16 GB`) auf den oberen `16 GB` je Sockel (**`32 GB` gesamt**, mitten im `121,3 GB` `tmpfs`) eine **1-Kanal-Todeszone (~15 GB/s = 4× langsamer!)**. Außerdem steht der CPU-Governor auf **`schedutil`** statt `performance` und alle Broadwell-Mitigations [KPTI/VERW/Retpoline/IBPB] sind aktiv — relevant für die CPU-Lane bei `t3` `36,6 ms`, aber sekundär gegenüber den GPU-Bomben oben! Korrektur zu Engram: `engram-Q6_K.gguf` [151 GiB] liegt auf `/dev/sdc3` **SSD** [`ROTA=0`], NICHT auf den 7× SAS-HDDs; der `1,0–4,8 ms` Engram-Verlust kommt von `eg_joint=0` [2× pro Layer] + `2×T` winzigen `cudaMemcpyAsync` + 33 % Miss-Rate bei nur `2048 MB` Cache + globaler `std::mutex`.)*

Hier folgen die detaillierten Einzelbeweise aus CUBIN, `perf`, `objdump` & Quellcode:

---

### BOMBSHELL #1 [OS / LINUX KERNEL]: AutoNUMA (`numa_balancing=1`) + **0 MiB HugePages** auf 117,1 GiB Experten = **7,08 % ALLER CPU-Zyklen reine TLB-Shootdown-IPIs + 150 Mio. zerstörte NUMA-Seiten!**

**Direkt gemessen auf `dl380` (`/proc/$P/smaps_rollup`, `/proc/vmstat`, `w6fast.stat.txt`, `w6fast.sym.txt`, `/proc/kallsyms`):**

```text
/proc/<maya-ds4>/smaps_rollup:
  Rss:             120,795.2 MiB   (118,0 GiB)
  Pss_Shmem:       119,958.7 MiB   (117,1 GiB tmpfs /ram/experts!)
  AnonHugePages:         0.0 MiB   <--- ZERO!!
  ShmemPmdMapped:        0.0 MiB   <--- ZERO!! 30.709.427 einzelne 4-KiB-PTEs!!
  HugetlbPages:            0 kB    <--- ZERO!!

/proc/sys/kernel/numa_balancing:                              1      <--- AutoNUMA AKTIV!!
/sys/kernel/mm/transparent_hugepage/shmem_enabled:           [never] <--- SHMEM-THP AUS!!
mount /var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data:     tmpfs (KEIN huge=always!)
compose.gitops.yaml:                                         DS4_COPY_HUGETLB=0, MAYA_DS4_ARENA_THP=0

/proc/vmstat (Live-Zähler auf dl380!):
  numa_pte_updates         1,165,526,441   (1,16 MILLIARDEN PROT_NONE PTE-Unmaps!)
  numa_hint_faults           901,145,175   (901 MILLIONEN erzwungene Page-Fault-Traps!)
  numa_pages_migrated        149,626,630   (150 MILLIONEN 4-KiB-Seiten = ~600 GB zwischen Sockeln kopiert!)
  compact_daemon_wake          1,250,146   (1,25 Mio. kcompactd-Weckrufe)
  compact_migrate_scanned 32,988,177,670   (33 MILLIARDEN Seiten gescannt!)
  compact_fail                   743,057

perf stat (3,01 s während pw6fast):
  267.96B cycles | 373.13B insns (1.39 IPC) | 58.15B (21.7%) stalls_ldm_pending
  19.04B (7.1%) stalls_l2_pending | 1.216B dtlb_load_misses.walk_duration!

perf record (w6fast.sym.txt -> /proc/kallsyms):
  2.50% + 0.44% + 0.38%  common_interrupt_return    (3.32%)
  0.75% + 0.37%          native_flush_tlb_one_user  (1.12%)
  0.74%                  native_irq_return_iret     (0.74%)
  0.60%                  flush_tlb_func             (0.60%)
  0.51%                  __flush_smp_call_function_queue (0.51%)
  0.47%                  llist_reverse_order        (0.47%)
  0.32%                  error_entry                (0.32%)
  =========================================================
  SUMME:                 7.08 % ALLER CPU-ZYKLEN ÜBER ALLE 38 THREADS!
```

**Was auf dem Metall passiert:**
1. **Broadwell L2 STLB kollabiert komplett:** Broadwells Shared-L2-TLB hat exakt **1.536 Einträge**. Mit 4-KiB-Seiten deckt er genau **`1.536 × 4 KiB = 6,0 MiB`** ab — **ein einziger** CPU-Experte (5–11 MiB in Q4X/IQ2) sprengt die gesamte STLB! Mit **2-MiB-HugePages** deckt dieselbe STLB **`1.536 × 2 MiB = 3.072 MiB (3,0 GiB)` — 512× mehr!** Jeder Experte braucht nur noch **3–6 STLB-Einträge statt 1.500–2.800**, `dtlb_load_misses.walk_duration` (1,22 Mrd. Zyklen / 3 s) kollabiert gegen ~0!
2. **AutoNUMA sabotiert `umzug` aktiv im laufenden Betrieb:** Alle paar Sekunden sperrt der Linux-Kernel hunderttausende der 30,7 Mio. 4-KiB-PTEs (`PROT_NONE`), feuert IPI-TLB-Shootdowns an **alle 56 logischen Kerne** (reißt spinnende & rechnende AVX2-Worker mitten aus den Schleifen: **7,08 % aller CPU-Zyklen!**), triggert 901 Mio. `numa_hint_faults` und migriert 150 Mio. Seiten quer über QPI — und zerstört damit eure mühsam per `umzug` gepinnte NUMA-Verteilung!
3. **Beweis aus `w120-wave6`:** Allein `vm.compaction_proactiveness=0` (`s-host`) hat `t3` sofort von **`94,1` auf `89,0 ms` (`−5,1 ms` / `−5,4 %`)** gedrückt — und da war `kernel.numa_balancing=1` noch AN und `tmpfs` noch auf 4-KiB-Seiten!

**Fix (0 Zeilen Engine-Code, 100 % bitgleich, 15 Minuten Ops):**
1. Host-Sysctls dauerhaft: `kernel.numa_balancing=0`, `vm.compaction_proactiveness=0`, `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled` (oder direkt `huge=always` am `tmpfs`-Mount `/var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data`, Größe durch 2 MiB teilbar).
2. In `compose.yaml`: `MAYA_DS4_ARENA_THP=1` (oder `MADV_HUGEPAGE` auf `ram_h`-Mappings in `ds4_os.hpp:591`, plus optional `DS4_COPY_HUGETLB=1` mit festem 2-MiB-Pool — oder viel sauberer `tmpfs -o huge=always`, da es keine statische Boot-Reservierung braucht!).
3. **Erwarteter Gewinn `[gerechnet/geschätzt]`:** Solo **−1,5 bis −3,5 ms**, 2-User **−4 bis −7 ms**, 3-User **−8 bis −14 ms** (und Ende der nächtlichen Jitter-Spikes).

---

### BOMBSHELL #2 [x86-64 / CACHE COHERENCY]: **23,62 % ALLER CPU-Zyklen** in `Pool::loop(int)` (`0x1761f4..0x176272`) + **1,97 %** in `cpu_experts_iq`-Spin (`0x11f6d8`) = **25,6 % False-Sharing- & Cross-QPI-MESI-Sturm!**

**Direkt bewiesen per `objdump -d -C` auf `/root/ds4-backup-w120-wave6-261225/sym/opt/maya/build/maya-ds4` gegen `w6fast.sym.txt`:**

```asm
00000000001761f0 <maya::ds4::Pool::loop(int)+0x70>:
  1761f0: mov    (%rsp),%rax          ; &gen_ (Offset 0x080, eigene Cacheline)
  1761f4: mov    (%rax),%rsi          ; <--- 7.19% ALLER CPU-SAMPLES!!
  1761f7: cmp    %r12,%rsi            ; <--- 0.30%
  1761fa: jne    176320
  176200: movzbl 0x108(%rbx),%eax     ; <--- quit_ @ Offset 0x108 (SELBE 64B-LINE WIE done_ @ 0x104!!)
  176216: mov    0x140(%rbx),%rax     ; <--- smt_  @ Offset 0x140 (0.91%, Adjacent-Line Prefetch!)
  176222: mov    (%rax),%rdx          ; <--- 0.45%
  17622a: cmpb   $0x0,(%rdx,%rcx,1)   ; <--- 7.80% ALLER CPU-SAMPLES!!
  17622e: je     17623e               ; <--- 0.36%
  17623e: pause                       ; <--- 2.52%
  176240: mov    lane_pause()::n,%eax ; <--- 2.89%
  17626c: mov    0x134(%rbx),%eax     ; <--- active_ @ Offset 0x134 (SELBE 64B-LINE WIE done_ @ 0x104!!)
  176272: cmp    %eax,0x28(%rsp)      ; <--- 1.20%
======================================================================
SUMME DIESER 130 BYTES: 23.62 % ALLER CPU-ZYKLEN IN MAYA-DS4!!
```

**Exakte Struct-Layout-Forensik in [ds4_pool.hpp:351-366](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_pool.hpp:351-366):**
- `0x040`: `alignas(64) ticket_` (alle 19 Worker-Threads hämmern `lock cmpxchg` / `lock xadd` drauf!)
- `0x080`: `alignas(64) gen_`
- **`0x100..0x13f` — EINE EINZIGE 64-BYTE-CACHELINE MIT 8 KONKURRIERENDEN ATOMICS!!**
  - `0x100`: `total_` (gelesen von jedem Worker bei Start)
  - **`0x104`: `done_` (BESCHRIEBEN via `lock xadd` von JEDEM Worker am Batch-Ende + gepollt von `wait()`!)**
  - **`0x108`: `quit_` (gelesen auf JEDER Spin-Iteration von JEDEM wartenden Worker!)**
  - `0x10c`: `sleeping_`
  - `0x110..0x130`: `sib_[4]`, `nsib_`
  - **`0x134`: `active_` (gelesen auf JEDER Spin-Iteration von JEDEM wartenden Worker!)**
- **`0x140..0x17f`:** `smt_own_`, `smt_`, `stolen_` — direkt benachbarte 64-B-Line (von Broadwells 128-B-Adjacent-Cache-Line-Prefetcher bei jedem RFO auf `0x100` mit-invalidiert!).
- **ZWEITER KILLER-BUG ([ds4_model.cu:15238](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:15238)):** Beide NUMA-Pools werden im Main-Thread auf **Sockel 0** mit `std::make_unique<Pool>(...)` allokiert! **Alle 19 Worker von Sockel 1 spinnen und feuern `lock xadd`/`lock cmpxchg` auf `ticket_` und `done_` quer über den QPI-Link in Sockel 0's Home Agent!**
- **DRITTER BUG (`0x11f6d8 + 0x11f6da = 1,97 %`):** In `cpu_experts_iq` Lambda #12 spinnen Worker auf einer `gate/up`-Fertig-Barriere vor `down` — und lesen in **jeder** Spin-Iteration das globale `Pool::lane_pause()::n` aus dem Speicher.
- **VIERTER BUG:** `Pool::work_fetch()` ([ds4_pool.hpp:237-254](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_pool.hpp:237-254)) lässt alle 19 Worker beim Batch-Start gleichzeitig eine `compare_exchange_weak`-Schleife auf `ticket_` fahren (Thundering Herd), statt jedem Worker `i` statisch sein initiales Band `i` zuzuweisen und erst ab Band `n_workers` dynamisch über `fetch_add` nachzuholen!
- **FÜNFTER BUG:** `Pool::loop()` dereferenziert auf **jeder einzelnen Spin-Iteration** `smt_ → smt_->weak.data()[worker_id]` (drei abhängige Pointer-Chases!), obwohl `is_weak` für diesen Thread zeitlebens konstant ist!

**Fix (100 % bitgleich, ~40 Zeilen in `ds4_pool.hpp` + `ds4_model.cu`):**
1. Jede geschriebene Atomic (`ticket_`, `gen_`, `done_`, `sleeping_`, `stolen_`) auf eine **eigene 128-Byte-Grenze (`alignas(128)`)** legen (um auch den Intel-Adjacent-Line-Prefetcher zu trennen!), getrennt von allen Read-Mostly-Feldern (`total_`, `quit_`, `active_`, `smt_`, `fn_`).
2. `is_weak` lokal im Register von `Pool::loop()` cachen statt pro Spin 3 Pointer zu dereferenzieren.
3. Sockel-1-`Pool` per `mmap` + `mbind(MPOL_BIND, node 1)` lokal auf **NUMA Node 1** allokieren!
4. Initial-Partitionierung in `work_fetch`: Worker `id` nimmt direkt Job `id` ohne CAS (0 Contention beim Batch-Start!), erst danach `ticket_.fetch_add(1)` ab `n_workers`.
5. **Erwarteter Gewinn `[gerechnet/geschätzt]`:** Massive Entlastung des L3-Rings, QPI-Links & der Load-Buffer (Broadwell hat nur 72 Load-Buffer-Einträge pro Kern — ein spinnender SMT-Sibling halbiert die Load-Buffer des rechnenden AVX2-Kerns von 19,9 auf 32,5 ns/Block, wie `ds4_pool.hpp:78` selbst misst!): **−2 bis −5 ms** auf `lane` (Solo bis 3-User) + deutlich stabilere P95-Latenzen.

---

### BOMBSHELL #3 [VOLTA `sm_70` SILICON]: **Fehlendes `cudaFuncAttributePreferredSharedMemoryCarveout = MaxShared` (96 KiB) halbiert die Occupancy auf den größten GPU-Kernels (Decode UND Prefill!!)**

**Direkt bewiesen aus dem `.nv_fatbin`-CUBIN-Dump aller 3.741 `sm_70`-Kernel + `grep cudaFuncSetAttribute engine/src/ds4/*`:**

In der **gesamten** `ds4_iq.cu` und `ds4_q6k_repack.cuh` wird `cudaFuncAttributePreferredSharedMemoryCarveout` **EXAKT ZERO-MAL** aufgerufen! Auf Volta (`sm_70`) liegt der Standard-Carveout bei **48 KiB SMEM** (+ 80 KiB L1). Jeder Kernel mit **`> 24 KiB` SMEM** fällt daher **lautlos auf 1 Block/SM** zurück, obwohl V100 **96 KiB SMEM** bietet!

| Kernel (aus echtem `sm_70` CUBIN) | Regs | SMEM | Threads | Blöcke/SM **heute** (48 KiB) | Blöcke/SM mit **`MaxShared` (96 KiB)** | Effekt |
|---|---:|---:|---:|---:|---:|---|
| **`gate_up_planes_kernel<kIQ2_XXSR, 1/2/4>`** | `64` | **`40.960 B`** | `512` | **1 (25 %)** | **2 (50 % — 65.536/65.536 Regs!)** | **EXAKT 2,0× Occupancy!** *(erklärt, warum `IQ_REPACK=1` auf V100 verlor!!)* |
| **`down_planes_kernel<kIQ2_XXSR, 1/2/4>`** | `63–64` | **`40.960 B`** | `512` | **1 (25 %)** | **2 (50 %)** | **EXAKT 2,0× Occupancy!** |
| **`set_tc_kernel<16/17/21 (IQ2_*), true, *, 2>`** *(Prefill `3.206 ms`!)* | `124` | **`43.520–45.568 B`** | `256` | **1 (12,5 %)** | **2 (25 % — 63.488/65.536 Regs, 91/96 KiB!)** | **EXAKT 2,0× Occupancy auf Prefill-Experts!!** |
| **`set_tc_kernel<19 (IQ1_S), true, *, 2>`** *(Prefill!)* | `106` | **`49.664 B > 48 KiB`** | `256` | **Fällt auf `NB=1` (single-buf!)** | **`extern __shared__` → `NB=2` Double-Buffer!** | Halbiert `__syncthreads()`, versteckt Load-Latenz! |
| **`q6r_pair_kernel<6, true>`** (`q6r_v5`) | `64` | **`34.560 B`** | `256` | **1 (12,5 %)** | **2 (25 %)** *(bei `NC=3`: `20,7 KiB` → **4 Blöcke/SM = 50 %** statt 2!)* | **2,0× Occupancy auf `attn_proj`/`attn_out`!** |
| **`q6r_kernel<6..8, 1, false, true, true>`** | `82–88` | **`34.560–36.864 B`** | `256` | **1 (12,5 %)** | **2 (25 %)** | **2,0× Occupancy** |
| **`sparse_v2_kernel` / `ring`** *(aktuell Prod!)* | **`235–238`** | **`37.376 B`** | `128` | **1 (4 Warps = 6,25 %!!)** | Register-limitiert (`238×128=30.464` → 2 Blöcke nur mit `MaxShared` = **12,5 %**!) | **Prod-Sparse lief auf 6,25 % Occupancy!!** |

**Zusatzfund zu `ds4_iq_planes.cuh`:**
- Der Autor schrieb wörtlich in [ds4_iq_planes.cuh:17](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh:17): *"40 KB, so its blocks have 512 threads: two of them fill a multiprocessor's shared memory at 64 registers a thread"* — **hat aber den `cudaFuncSetAttribute`-Aufruf schlicht vergessen!**
- Außerdem kennt [ds4_iq_planes.cuh:333](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh:333) **nur `kIQ1_SR` und `kIQ2_XXSR`** — die **`5.376` `IQ2_XS`-Matrizen** und **`3.840` `IQ2_S`-Matrizen** in deinem echten `UD-IQ1_M` haben **gar keinen** `planes`-Kernel!
- **Und für `experts` (`18,5 ms` Solo / `27,1 ms` p2 / `44,3 ms` t3):** `experts` ist auf V100 NICHT HBM2-limitiert (`~2,5 ms` HBM2-Floor!), sondern **INT32-Issue- & SMEM-Bank-Konflikt-limitiert** (`sub_dot` + `decode` + `IQ2_XS` ohne Planes + 1 Block/SM bei `IQ2_XXS_R`). `MaxShared` + `IQ2_XS_R`-Planes + vorberechnete Aktivierungs-Subblock-Summen im `q8k_quant_kernel` (spart `8× __dp4a(0x01010101, xa)` in jedem Experten-Aufruf!) sparen direkt **`−4 bis −7 ms` Solo / `−8 bis −14 ms` bei `p2`/`t3`** (100 % bitgleich!).

---

### BOMBSHELL #4 [VOLTA `sm_70` TENSOR CORES & SPARSE ATTENTION]: Wave-6 `sparse_v7_fp16_kernel` (`mode=4`) macht **32× SMEM-Roundtrips pro Max-Update + 5× `__syncthreads()` pro 16 KV-Rows + kein Double-Buffering!**

**Verifiziert in [ds4_sparse_v2.cuh:984-1225](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_sparse_v2.cuh:984-1225) + CUBIN (`114–122 regs`, `43.008 B` dyn. SMEM):**

Warum gewann `s-sv4` im Screening **`−8,0 %` auf `p2`**, sparte im `gpu_trace` auf `attn_sparse` aber erst `3,43 → 3,24 ms` (`3+3`) bzw. `4,63 → 4,32 ms` (`6+6`), obwohl Volta `125 TFLOPS` FP16 Tensor Cores hat?

1. **Katastrophales `O`-Rescaling über Shared Memory ([ds4_sparse_v2.cuh:1174-1184](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_sparse_v2.cuh:1174-1184)):**
   ```cpp
   if (any_resc_s != 0) {
       for (int f = 0; f < 4; ++f) {
           wm::store_matrix_sync(ts, o[f], 16, wm::mem_row_major);  // SMEM WRITE!
           __syncwarp();
           for (int idx = lane; idx < 256; idx += 32) ts[idx] *= resc_s[idx >> 4]; // SMEM R/W!
           __syncwarp();
           wm::load_matrix_sync(o[f], ts, 16, wm::mem_row_major);   // SMEM READ!
       }
   }
   ```
   Auf Volta (`sm_70`) hat `wmma::accumulator<16,16,16,float>` (intern 4× `mma.sync.aligned.m8n8k4`) ein **festes, deterministisches Register-Layout** (`o[f].x[0..7]` — die 2 Zeilen jedes Threads sind direkt über `(lane & 3)` + `(lane >> 4)` bekannt!). Rescaling gehört **direkt in Register (`o[f].x[k] *= r_row`) — 0 SMEM-Traffic, 0 `__syncwarp()`, 0 `S_tmp`-Runden!**
2. **5× `__syncthreads()` pro 16 KV-Zeilen** (Zeilen 1126, 1143, 1149, 1171, 1195) — bei 256–512 KV-Zeilen pro Split sind das **80–160 CTA-Barrieren pro Block!**
3. **Single-Buffered `KV[16][520]`:** Global-Loads & FP4/FP8-Unpack laufen streng seriell *vor* den WMMAs statt Register-Preload der nächsten 16 Zeilen während der WMMA-Phase!
4. **FP32-Unpack statt Volta FP16x2 (`__hmul2`, 2× Durchsatz auf Volta!):** Zeile 1119 macht `e2m1_val14(b) * ks` in FP32 + `__floats2half2_rn` statt 16-Einträge-`__half`-LUT + `__hmul2` (HFMA2 läuft auf Volta mit 2× FP32-Durchsatz!).
5. **Prefill `sparse_attn_v7_kernel` (`1.032 ms` bei 13,3K!):** Nutzt 2-Pass `Qh+Ql / Ph+Pl` (2× WMMAs, `90 KiB` SMEM, **1 Block/SM**, `107 Regs`). Dieselbe Single-Pass-FP16-WMMA-Technik (`2 Blöcke/SM`, `42 KiB`, Register-Rescaling) halbiert die **`1.032 ms` Prefill-Sparse-Attention auf `~450–550 ms` (`−500 ms` bei 13,3K!)**!

---

### BOMBSHELL #5 [VOLTA `sm_70` INDEXER]: `index_score_dp4a_v7_kernel` (`index_v7=2`) verbraucht **184 Register/Thread → 12,5 % Occupancy!**

**Direkt aus dem CUBIN-Dump:**
- `index_score_tile128_kernel` *(Prod)*: **`142 regs`**, `25.728 B` SMEM → **1 Block/SM (12,5 % Occupancy!)**
- `index_score_dp4a_v7_kernel` *(Wave 6 `index_v7=2`)*: **`184 regs`**, `14.464 B` SMEM, `40.832 B` SASS → **1 Block/SM (12,5 % Occupancy!)** — genau deshalb war `attn_idx` im `gpu_trace` bei `1,22 ms` (kaum besser als `1,13 ms`)!
- `index_score_v7_wmma_kernel` *(Wave 6 `index_v7=1`)*: **`79 regs`**, `36.608 B` SMEM (`MaxShared` an) → **2 Blöcke/SM (25 %)**!
- **Fix:** `index_score_dp4a_v7_kernel` mit `__launch_bounds__(256, 2)` + K-Unroll-Reduktion unter **128 Register** drücken (2 Blöcke/SM = **2× Occupancy**, ideal `<= 96 Regs` / `128 Threads` = **4 Blöcke/SM**!) → **`attn_idx` von `1,22 ms` auf `~0,5–0,6 ms` (`−0,7 ms` Decode + schnellerer Prefill-Indexer)!**

---

### BOMBSHELL #6 [DENSE PROJECTIONS `attn_proj + attn_out` = `10,15 ms` Solo / `12,0 ms` `p2` vs. `~2,7 ms` HBM2-Floor!]: 4 konkrete Verschwendungen!

In `trace-w6-fast` fressen `attn_proj` (`4,82 ms`: `qakv 1,57 + qb 3,25`) und `attn_out` (`5,33 ms`: `oa 2,50 + ob 2,66`) zusammen **`10,15 ms` Solo / `12,0 ms` `p2`** — obwohl alle `Q6_K_R` + `Q8_0_R`-Matrizen pro GPU nur `~3,60 GB` wiegen (`~2,7–3,5 ms` bei 1.008 GB/s HBM2 für die Attention-Matrizen selbst doppelt gelesen bei `3+3`!). Die Ursachen im Code & CUBIN:

1. **`attn_pl = false`-Bug ([ds4_model.cu:34263](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:34263)):** Sobald irgendeine `Q8_0_R`-Matrix im `attn_in_jobs`-Batch neben `Q6_K_R` liegt, setzt `if (m.fmt == gg::kFmtQ8_0 || m.fmt == gg::kFmtQ8_0R) ok_pl = false;` `q8_planes` für den **gesamten** Batch auf `false` → extra `q8_quant`-Launches & langsameres Aktivierungs-Layout!
2. **Fehlendes gefustes `PreQ8` zwischen `wo_a → wo_b` ([ds4_model.cu:34439-34443](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:34439-34443)):** `wo_a` schreibt `d.oa` als FP32 ins HBM2, dann startet ein separater `q8_quant`-Kernel, liest `d.oa`, schreibt `xq8/xd8` ins HBM2, dann liest `wo_b` es wieder — **80 extra Kernel-Launches + 80 HBM2-Roundtrips pro Runde!** `wo_a` kann `d.oa` direkt im Epilog als `Q8` (+ `q8_planes`) ausgeben!
3. **`q6r_pair_kernel<6, true>` & `q6r_kernel<6..8>` ohne `MaxShared`** (Bombshell #3: `34,5–36,8 KiB` SMEM → **1 Block/SM = 12,5 % Occupancy** statt 2–4 Blöcke/SM!), plus `q8r_mv_kernel<16, 2>` nutzt **`94 Regs`** (>64-Reg-Tier → halbe Occupancy bei großen Batches!).
4. **Doppeltes Lesen aller Dense-Gewichte durch `3+3`-Split:** Jede der 40 Schichten wird im `3+3`-Pipeline-Split **2×** (A-Hälfte mit 3 Rows, B-Hälfte mit 3 Rows) durchlaufen → **2× alle Dense-Gewichte (`7,2 GB/GPU` statt `3,6 GB/GPU`), 2× alle Kernel-Launches (~1.600/Runde!), 2× alle PCIe-All-Reduces!** Solange die CPU-Lane das Verstecken braucht, lohnt der `3+3`-Split — **aber sobald die CPU-Lane durch Bombshells #1, #2, #8, #9 unter ~15–20 ms fällt oder bei Solo-Runden mit fast 0 CPU-Wait, öffnet unsplit (`T=6`) bzw. partielles Unsplit in VRAM-reichen Layern (`L00–09`) sofort `−35 bis −45 %` auf `attn_proj`, `attn_out`, `attn_hc`, `route` und `tp`!**
5. **`finish_kernel<32>` / `finish_rows_kernel<32>` hat `586 KiB` SASS-Codegröße!** (CUBIN-Dump!) — übertrifft den Volta-L1-Instruction-Cache um das **~18-Fache** und löst bei jedem Aufruf massive I-Cache-Misses aus (`#pragma unroll 1` senkt die Codegröße auf ~20 KiB!).

---

### BOMBSHELL #7 [ENGRAM I/O & H2D]: `attn_engram` frisst **`1,58–1,93 ms` JEDE Runde** (fast 10 % der Attention!) für 2 Layer!

**Verifiziert in `w6_trace_pp.log` (`attn_engram=1.92/1.93 ms` bei `3+3`) + [ds4_model.cu:34218-34242](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:34218-34242) + [ds4_engram_io.hpp](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_engram_io.hpp):**
1. **`2 × T` einzelne `cudaMemcpyAsync`-Calls ([ds4_model.cu:34231-34237](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:34231-34237)):** Immer wenn `!wp.eg_joint`, feuert jede Halbschicht `T` winzige H2D-Kopien für `eg_rows` + `T` winzige H2D-Kopien für `scales` (6–20 separate PCIe-DMA-Deskriptoren!) statt **einer einzigen** kompakten H2D-Kopie (oder GPU-Zero-Copy-Read aus Pinned-RAM direkt im `engram_dequant_kernel`!).
2. **Globale Mutex- + `std::unordered_map`-Contention & synchrone `pread`-Blockade ([ds4_engram_io.hpp:93,204,230,371,413,435,455,521](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_engram_io.hpp:93)):** `eg_finish()` blockiert den GPU-Launch-Thread synchron auf `done_mu_`, während 32 Engram-Threads sich alle um eine einzige `std::mutex mu_` + Pointer-Chasing-`std::unordered_map` prügeln und synchrone `pread`-Syscalls auf SATA fahren (Cache in Prod nur `DS4_ENGRAM_CACHE_MB=2048`!).
3. **Fix:** `wp.eg_joint` immer an + 1× Zero-Copy-`engram_dequant_kernel` (oder 1× `cudaMemcpyAsync`), Lock-free / geshardeter Open-Addressing-Row-Cache + größerer RAM-Cache (oder `io_uring` für Misses) → **`attn_engram` von `1,9 ms` auf `< 0,25 ms` (`−1,6 ms` JEDE Solo-Runde, 100 % bitgleich!)**.

---

### BOMBSHELL #8 [BROADWELL-EP CPU-LANE COMPUTE]: **3–5× unter DDR4-2133-Roofline** (`18–35 GB/s` vs. `110 GB/s`) — bewiesen direkt im x86-64-Disassembly!

Aus `w6fast.sym.txt` + `objdump -d` + Quellcode-Audit:

| Befund | Beleg im Code / Disassembly | Auswirkung |
|---|---|---|
| **1. `k_iq2_xxs` (`glm_lane_row4_avx2.cpp`) = #1 echter Compute-Hotspot (~4,5 %+ in Top-45!)** | `0xc6d66e..0xc6daa6`: 4× skalares `vmovd` + 4× `vpinsrd` + 2× `vpunpcklqdq` + `vinserti128` nur zum Laden von 8 Scales + **`vmovaps %ymm7, 0x300(%rsp)` Stack-Spills** mitten in der inneren Schleife! | Broadwell verliert ~35–45 % Issue-Breite an Shuffle/Spill statt `vpmaddubsw`/`vpmaddwd`! |
| **2. `iq1s_rows_avx2<1, 2>` (`ds4_iq_cpu.cpp`) = #2 Compute-Hotspot (~1,3 %+)** | `0x5b57a8..0x5b588b`: Entpackt erst in einen Stack-Puffer (`vmovdqa %ymm1, -0x40(%rsi)`), lädt dann skalar `movzwl (%rax), %r11d` wieder zurück! | Doppelte L1D-Stores/Loads + skalare Engpässe |
| **3. `iq3v_rows.cpp:46` kompiliert OHNE `"f16c"`!** | `#define IQ_AVX2 IQX_TARGET("avx2,fma")` ([iq3v_rows.cpp:46](/home/coding/projekte/voltaseek/engine/src/kernels/cpu/iq3v_rows.cpp:46)) — Broadwell hat Hardware-`f16c` (`lscpu` verifiziert!), ruft aber ~100.000× pro Expert branchiges Software-`h2f()` (`iq3v_rows.cpp:73-85`) statt 1-Zyklus-`vcvtph2ps` auf! | ~5–12 % verschenkte Cycles in allen `iq3v`-Kernels |
| **4. ZERO `_mm_prefetch` in `rowsq()` (`iq3v_avx2.inc`), `q4x16_rows_avx2` (`ds4_iq_cpu.cpp:1053`), `q4_wide_rows` (`NT=4..8`)!** | 3 getrennte Streams (`codes`/`scales`/`d`) ohne Prefetch über 4-KiB-Seitengrenzen — Broadwells L2-Hardware-Prefetcher stoppt an JEDER 4-KiB-Grenze! Derselbe Prefetch-Fix brachte laut eigenem Kommentar (`ds4_iq_cpu.cpp:1310`) **`−35 %`** auf Haswell/Broadwell! | Erklärt `58.15B` (`21,7 %`) `stalls_ldm_pending` + `19.04B` (`7,1 %`) `stalls_l2_pending` in `perf stat`! |
| **5. `Q4X16` (`IQ2_XS`) ohne 2nd-Gen-`iq3v`-Kernel & `rowsq()` nur 1 Row / 1 Kette** | `IQ2_XS` (5.376 Experten!) hat keinen 2nd-Gen-Kernel (`3 Ops/Tok` bei `NT=1..3`, `thread_local std::vector` bei `NT=4..8`); `rowsq()` verarbeitet nur 1 Row/Iter mit 1 seriellen `sumi[t]`-Abhängigkeitskette (Broadwell hat 2 FMA/INT-Ports + 4–5 Zyklus-Latenz!) | Halber IPC (`1.39` statt `~2.5+`) |
| **6. `MAYA_DS4_Q4X_PRELOAD=85` bläht 2-Bit-Experten auf `4,35 bpw` auf (2,1× DDR4-Traffic & RAM!)** | Bläht 2-Bit-Experten auf >2× Speicherbandbreite (und verursachte den 01:22-OOM-Kill!). Sobald `k_iq2_xxs` / `iq1s` sauber ohne Spills + mit HugePages laufen, ist das native 2-Bit-Format bei 3 Usern bandbreitenseitig **2× überlegen**! | Halbiert DDR4-Bytes bei Multi-User + spart ~15–25 GiB RAM! |
| **7. `x-quant` (6,1 %) + `h-quant` (5,2 %, `MAYA_DS4_NUMA_HQ` aus!) + single-threaded `rp.part`-Summe (3–5 ms)** | GPU 1 schreibt `T × 5120` **FP32** über PCIe, CPU quantisiert es erneut zu `Q8_K`! GPU hat `q8k_quant_kernel` (19 Regs!) schon fertig → **3,51× kleinerer PCIe-Transfer + 0 CPU-`x-quant`!** + `MAYA_DS4_NUMA_HQ=1` + NUMA-Split `rp.part` (Sockel 0 → GPU 0, Sockel 1 → GPU 1, FP16 = 2× kleiner)! | **`−3,5 bis −4,5 ms` Solo / `−11 bis −16 ms` bei 3 Usern** (bitgleich für Q8_K + NUMA_HQ!) |

---

### BOMBSHELL #9 [VRAM-PLATZIERUNG]: **402 MiB brachliegender V100-VRAM auf GPU 1 (`665` vs. `263 MiB` frei) + 6×-Fehlplatzierung durch statisches `expert-profile.bin` & `--profile-readonly`!**

**Verifiziert aus `w120-wave6` Boot-Log + [ds4_model.cu:12095-12128](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:12095-12128) + `census-261219-015709.csv`:**
1. **`402 MiB` toter HBM2 auf GPU 1:** `trim_to_fit()` kappt alle TP2-Trunk-Layer an der engeren GPU 0 (die `head` + `DSpark` trägt!). Verschiebt man einseitige Puffer / DSpark / Markov-Head auf GPU 1 (oder gleicht über `DS4_TP_SHARES` aus), passen sofort **~45–50 zusätzliche Hot-Experts ins V100-VRAM** (`−8,27 MB` DDR4-Traffic pro Hit!).
2. **6×-Lücke bei den 1.439 VRAM-Slots (realer Census über 5.141 Schritte `[gemessen]`):**
   - `L00–04` belegen **208 VRAM-Slots (`1,44 GB`)**, verursachen aber nur **6,5 %** der CPU-Bytes!
   - `L20–39` (600 Slots) verursachen **60,7 %** der CPU-Bytes (`L23/38/39`: 4,0–4,1 Calls/Step = 40–42 MB/Step)!
   - Top-113 echte Decode-Experten (`+1,0 GB`) sparen **12,5 %** aller CPU-Bytes; die Top-137 nach altem `expert-profile.bin` nur **2,1 %** (**6×-Fehlplatzierung!**).
   - Dazu verzerrt `DS4_ROUTE_PRIOR=0,40` die `heat`-Zählung zugunsten bereits platzierter VRAM-Experten (selbstverstärkende Fehlallokation!), und `--profile-readonly` friert das veraltete Profil ein.
3. **Fix:** Frisches Decode-Profil (Code + Thinking) + kosten-gewichteter Knapsack in `ds4_place.hpp` (`share[j] * cpu_cost(layer) / unit`) + schichtübergreifendes Rebalancing + Prior-entzerrtes `heat` + 402 MiB GPU-1-VRAM nutzen → **`−14 bis −22 %` CPU-Bytes = `−2 bis −5 ms` Solo / `−14 bis −22 ms` bei 3 Usern!**

---

### BOMBSHELL #10 [TP2- & PCIE-ASYMMETRIE + `ar2_kernel`-SPIN-STURM + `DECODE_FLOW`]: GPU 0 wartet **`11,4–38,4 ms/Schritt` leer** — während `DS4_TP_SHARES` und `head`/`DSpark` falsch herum liegen!

**Verifiziert aus `w6_trace_pp.log` + `lspci -vv` + `compose.gitops.yaml`:**
1. **Physische Wahrheit (`lspci -vv`):** GPU 0 = **PCIe 3.0 x8 (~6,5 GB/s)**, GPU 1 = **PCIe 3.0 x16 (~12,2 GB/s)**.
2. **Aktueller Stand mit `TLLX_LIVE_tp_balance=5` (`w6_trace_pp.log`):**
   - `publish` und `combine` laufen bereits über GPU 1 (x16) → GPU 1 hat `wait (4,8–27,3 ms) + combine (2,6–5,3 ms) + route (+1,1–1,6 ms)`.
   - **GPU 0 (x8) wartet deshalb `11,4–15,5 ms` (Solo) / `24,7–31,2 ms` (`p2`) / `38,4 ms` (`t3`) im `ar2_kernel`-Spin leer!**
   - **Trotzdem:**
     - `DS4_TP_SHARES` gibt auf **30 von 40 Layern** GPU 0 `5/9` und GPU 1 nur `4/9` → `experts` ist auf GPU 0 **`+1,15 ms` (Solo) bis `+3,37 ms` (`t3`)** langsamer (im 13,3K-Prefill sogar **`+601 ms` langsamer auf GPU 0!!**).
     - `ar2_kernel` ([ds4_kernels.cu:5650-5691](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu:5650-5691)) lässt **15–50 Blöcke** gleichzeitig auf Host-Pinned-PCIe-Flags spinnen (belegt >50 % der SMs + flutet PCIe-Read-Queues!) statt 3-Phasen **`ar2_put` → 0-SM-HW-`cuStreamWaitValue32` → `ar2_sum`** (100 % bitgleich!).
     - **`TLLX_LIVE_launch_free=1`** ([ds4_launch_cpus.hpp:8](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_launch_cpus.hpp:8): GPU-0-Launch-Thread wartete bis zu `52 ms/s` hinter spinnenden Sockel-0-Lane-Threads!) ist in `live_tune.env` **AUS**!
     - **Totes SSD-Lookahead `DS4_AHEAD=1`** ([ds4_model.cu:6243](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:6243)): Alle Experten liegen in tmpfs (`--mmap-experts off`), trotzdem rechnet `route_pair_kernel` 80× pro Runde ein doppeltes Router-GEMV + Lookahead!
     - **`MAYA_DS4_DECODE_FLOW` (PR #73)** liegt fertig im Repo (unvermessen in Prod!): Wenn `ar2_kernel` per `cuStreamWaitValue32` 0 SMs belegt, kann die leerlaufende GPU (und GPU 1's x16-Bus bei 2–3 Usern) **~30 % der Multi-Row-CPU-Experts (`rows ≥ 2`)** übernehmen → **`−18 bis −26 ms` bei 3 Usern!**
     - **Ungleiche Attention-Heads (`40:24` bzw. `24:40` nach `o_groups = 3:5`):** Je nachdem, welche Karte mehr `wait+combine` vs. `experts` trägt, schiebt eine `3:5`-Head-Teilung **~4–5 ms** direkt auf die wartende Karte!

---

### BOMBSHELL #11 [CUDA GRAPHS & KERNEL-LAUNCH-OVERHEAD]: `MAYA_DS4_GRAPHS=0` + `TLLX_LIVE_solo_eager=1` + `MAYA_DS4_LANE_PIPE_GRAPHS=0` = **~1.200–1.600 Eager-Launches/Runde**!

- In Prod sind **alle** CUDA Graphs komplett abgeschaltet (`MAYA_DS4_GRAPHS=0`, `TLLX_LIVE_multi_graphs=0`, `TLLX_LIVE_solo_eager=1`).
- Jeder Eager-Kernel-Launch kostet auf V100/PCIe `~3–6 µs` Host-Driver- + Launch-Latenz (`V100-GUIDE.md:171`: Graph-Node nur `~0,8 µs`!). Über 80 Halbschichten × ~15–20 Kernels = **~1.200–1.600 Launches → `~4–7 ms` reiner Launch-/Bubble-Overhead pro Runde!**
- **Warum waren Graphs früher problematisch?** Wegen Capture-Thrashing bei wechselnden Token-Shapes (`6× 78 ms` in `profile-c` weil `SOLO_GRAPH_HOT` aus war) und Neben-Stream-Waits.
- **Saubere Lösung (Level 7):**
  1. **Stückweise statische CUDA Graphs pro Halbschicht** (mit `cudaGraphExecKernelNodeSetParams` oder gepaddeten Fix-Shapes `T ∈ {2, 3, 4, 6}` + `one_stream=2` — nur **4 Graph-Buckets total**, 0 Capture-Thrashing nach Warmup!) — **und zwar auch für den DSpark-Drafter!**
  2. **Aggressive Kernel-Fusion (senkt Launches von ~1.600 auf ~480!):**
     - `wo_a + q8_quant` fusionieren (`−80` Launches),
     - `engram_dequant + eg_wkv + engram_gate` fusionieren (`−6` Launches + 0 H2D-Stückelung),
     - Solo-`allreduce_post` für MoE-`hc_post` freischalten (`ds4_model.cu:31792`, 1 Zeile, `−80` Launches),
     - `sparse_v2_combine + finish_vec` + `topk_merge` + `rope` zusammenziehen,
     - `route_fuse` ohne totes `DS4_AHEAD=1`.
  3. **B-Hälfte Attention-Front parallel zu A-Hälfte Experts auf 2. Stream** (`V100-GUIDE.md:175` — funktioniert sauber, sobald `ar2_kernel` & `mx_wait` durch `cuStreamWaitValue32` ersetzt sind!): füllt unterbelegte Small-Grid-Kernels (`qakv`, `hc_msn`, `topk`) auf den freien SMs → **`−2 bis −6 ms` Solo** (100 % bitgleich!).

---

### BOMBSHELL #12 [DSPARK DRAFTER = SERIELLE `3,4–4,5 ms` + MULTIPLIKATOR]: Der einzige Hebel, der **über 100 tok/s Solo Thinking** freischaltet!

**Verifiziert aus `w6_trace_pp.log` (`anatomy`):**
- Jede einzelne Runde zahlt **`3,4–4,5 ms` seriell** für DSpark (`draft_ms`), **bevor** der nächste Trunk-Schritt startet!
- **Hebel 12a (sofort, bitgleich, `−1,5 bis −2,5 ms`):**
  - `mk_split` für `drafts_q == true` (Sampled Thinking, [ds4_model.cu:24015](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:24015)) freischalten → **`−1,0 bis −1,3 ms` Solo / `−2,5 bis −3,5 ms` bei 3 Usern** `[gerechnet]`.
  - **CUDA Graph für den kompletten DSpark-Block** (`draft_step` hat winzige Matrizen, fast 100 % Launch-Overhead!) → drückt `draft_ms` von `~4,0 ms` auf **`~1,2–1,8 ms`**!
  - **Asynchrones Pipelining / Overlapped Speculation:** Bei akzeptiertem Präfix den ersten Draft-Schritt bereits parallel zum letzten Layer-Finish/Head-Logit starten (`~1 ms` extra).
- **Hebel 12b (Multiplikator für `tok/R` im Thinking!):**
  - Heute läuft **2-Bit `dspark-xs2`** (`~3,1–3,5 tok/R` im Thinking, `~4,7–5,5 tok/R` im Code).
  - Ein **Q4_K / Q8_0 DSpark** (~400–500 MB — passt direkt in **GPU 1's freie `665 MiB` VRAM!**) oder Nachkalibrierung/Feintuning auf DeepSeek-V4.1-Flash-1214 hebt `tok/R` im Thinking von `~3,4` auf **`~4,0–4,3`** (**+18–26 % tok/s** auf JEDE Millisekunde — bei `40 ms/Runde` sind das sofort **`100–108 tok/s` Solo Thinking**!).
  - Plus `DS4_DSPARK_CHAIN=2` unter `DSPARK_FULL` ([ds4_model.cu:23723](/home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu:23723)) mit hohem Gate `prod(conf) ≥ 0,78` → **+7–10 % Solo Code** (`~110–130+ tok/s`!).

---

### BOMBSHELL #13 [PREFILL `13,3K` & `100K`]: Von **`7.530 ms` (`1.764 tok/s`) auf `< 3.800 ms` (`> 3.500 tok/s`)** — 5 konkrete Silicon-Fixes!

Aus der echten `DS4_PP_PROF=1`-Anatomie (`7.530 ms` mit `DS4_PP_AR2=2`) und dem CUBIN-Dump:

| Prefill-Balken (`13.281` Tokens) | Ist (`ms`) | Ursache im Code / CUBIN | Fix | Erwartete Zeit (`ms`) |
|---|---:|---|---|---:|
| **`experts` (60 Flow-Slices)** | **`3.206` (GPU0) / `2.605` (GPU1)** | 1) `set_tc_kernel<16/17/21>` `43,5–45,5 KiB` ohne `MaxShared` → **1 Block/SM statt 2!**<br>2) `set_tc_kernel<19 (IQ1_S)>` `49,6 KiB > 48 KiB` → **`NB=1` Single-Buffered!**<br>3) `deq8` FP32 + **8× skalares `STS.U16`** statt `__half2`-Codebook + **`uint4` (`STS.128`)**!<br>4) **GPU 0 (PCIe x8) bekommt gleich viele Flow-Bytes wie GPU 1 (x16)** → **`+601 ms` Stau auf GPU 0 + `620 ms` Leerlauf in `post` auf GPU 1!** | `MaxShared` + `extern __shared__` (`NB=2`) + `__half2`/`STS.128` + **2:1 PCIe-Flow-Split (GPU 1 : GPU 0)**! | **`~1.400–1.700 ms`** (`−1.500 bis −1.800 ms`!) |
| **`sparse` (`sparse_attn_v7`)** | **`1.032`** | 2-Pass `Qh+Ql / Ph+Pl`, `90 KiB` SMEM, **1 Block/SM**, `107 Regs` | Single-Pass FP16-WMMA (`42 KiB`, **2 Blöcke/SM**, Register-Rescaling) | **`~450–550 ms`** (`−500 ms`!) |
| **`routing + shared`** | **`556`** | Router `l.gate_w` (`384×5120` F32) läuft über `gemv_f32` (~261 GB HBM2-Traffic bei 13,3K!) statt `cublasSgemm` / FP16-Tensor-Core-GEMM! | **`cublasGemmEx` / `cublasSgemm`** für Prefill-Router | **`~150–200 ms`** (`−350–400 ms`!) |
| **`ar + HC` + `post`** | **`720 + 720` (GPU0)** | `post` auf GPU 1 (`1.340 ms`) war nur Wartezeit auf GPU 0's `601 ms` langsamere Experts! + `DS4_PP_AR2=2` dauerhaft an | Durch 2:1-Flow-Split verschwindet die `620 ms`-Wartezeit komplett! | **`~1.150–1.250 ms`** |
| **`q` (`finish(c.q)`)** | **`192`** | Liest/schreibt alle 512 Floats statt nur die 64 RoPE-Dimensionen | `finish_rope_only` (64/512 = 8× weniger HBM2!) | **`~45–60 ms`** (`−135 ms`!) |
| **`proj` + `out` + `idx`** | **`1.014`** | `idx` (`246 ms`) auf `index_score_dp4a_v7` mit `<128 Regs` + `Q8_0_R` / `MaxShared` | `MaxShared` + `<128 Regs` Indexer | **`~750–850 ms`** (`−200 ms`!) |
| **SUMME 13,3K PREFILL** | **`7.530 ms` (`1.764 tok/s`)** *(Prod exact: `8.939 ms`)* | | | **`~3.950–4.600 ms` (`2.900–3.350 tok/s`, >2× vs. Prod!)** |

---

### BOMBSHELL #14 [VERLUSTBEHAFTETE / ALGORITHMISCHE MOONSHOTS — NUR MIT LUIS' FREIGABE!]: Wie nah kommt man wirklich an **100–150+ tok/s Solo**?

Alle Punkte #1–#13 oben sind **verlustfrei** (entweder 100 % bitgleich oder nur FP16/FP32-Reassoziation wie `sparse_v2=4`, das `24/24` im Qualitätstest bestand). Falls man später zusätzlich kontrollierte algorithmische Hebel prüft *(niemals ohne KL- & Aufgaben-Check + Luis' Okay!)*:
1. **`MAYA_DS4_MOE_DEFER` (bereits in `w90` getestet, verlustbehaftet):** Verschiebt MoE-Addition um 1 Schritt → ermöglicht **unsplit Attention** (`T=6` in 1 Pass statt `3+3` in 2 Pässen!) → spart ~35–40 % auf `attn_proj`, `attn_out`, `attn_hc`, `tp` (`−6 bis −10 ms` Solo), aber Qualitätsrisiko streng prüfen!
2. **Dynamisches Top-K / Confidence-Expert-Pruning im Decode (`Top-4` statt `Top-6` bei den 1–2 schwächsten Experten mit `weight < 0.04`):** Schneidet **25–33 %** der CPU- & GPU-Expert-Arbeit weg (`−8 bis −15 ms` bei 2–3 Usern, `−5 bis −8 ms` Solo!).
3. **Aggressive `DS4_ROUTE_PRIOR` / Adaptive VRAM-Routing-Bias (nur auf den untersten 2 Router-Slots):** Drückt CPU-Expert-Rate von ~14 % auf ~5–7 % → CPU-Lane kollabiert auf `< 15 ms` (Qualitäts-KL zwingend messen!).

---

## 3. Harte Physik-Roofline auf genau deinem `dl380` (`[gerechnet]`)

Warum ist **200 tok/s Solo Thinking** physisch nicht drin — und wo liegt das **echte** Limit deiner 2× V100 + 2× E5-2680 v4?

### 3.1 Absolute HBM2- & PCIe-Untergrenze eines Decode-Schritts (`T = 6`, `3+3`-Split, TP2)
| Komponente | Bytes je GPU / Schritt | Hardware-Limit | Absolutes Physik-Minimum | Heute (`w6-fast`) | Lücke (Faktor) |
|---|---:|---|---:|---:|---:|
| Dense `Q6_K_R` + `Q8_0_R` (`3,60 GB` × 2 wegen `3+3`) | `7,20 GB` | `1.008 GB/s` HBM2 | **`7,14 ms`** *(unsplit `T=6`: `3,57 ms`!)* | `~14,5 ms` (`proj+out+shared`) | **2,0×** *(unsplit 4,1×)* |
| VRAM-Experts (`~135 Calls/GPU × ~4,2 MB` TP2-Anteil, viele hits) | `~1,8–2,4 GB` | `1.008 GB/s` HBM2 | **`2,2 ms`** | **`18,5 ms`** *(INT32-Issue-bound!)* | **8,4×!!** |
| Sparse Attention + SWA + Indexer + KV | `~0,8 GB` | `1.008 GB/s` + 125 TFLOPS | **`1,5 ms`** | **`6,46 ms`** | **4,3×** |
| 80× Attention-AR + 80× MoE-AR (`FP16`, `6×5120×2B = 60 KB` × 160) | `~9,6 MB` + `160 × ~4 µs` Latenz | PCIe x8 `6,5 GB/s` + Sync | **`~2,1 ms`** | **`4,45 ms`** *(GPU1)* / `11,4 ms` *(GPU0 wait)* | **2,1×** |
| Kernel-Launches (~500 gefuste Nodes im CUDA Graph × `0,8 µs`) | — | V100 Graph-Dispatch | **`~0,4–0,8 ms`** | **`~4–6 ms`** *(1.600 Eager!)* | **7×** |
| DSpark (5 Draft-Steps im CUDA Graph) | `~0,4 GB` | `1.008 GB/s` + Graph | **`~0,8–1,2 ms`** | **`3,8–4,5 ms`** | **3,8×** |
| **ABSOLUTES SILIZIUM-MINIMUM (mit `3+3`, 0 CPU-Wait)** | — | — | **`~14–16 ms`** *(unsplit: `~11 ms`)* | **`~58 ms`** | **~3,8×** |
| **REALISTISCH ERREICHBARES ENGINEERING-ZIEL (verlustfrei!)** | — | mit echten Kernels, 60–70 % HBM2 | **`~30–36 ms` Solo / `~42–48 ms` p2 / `~55–65 ms` t3** | **`58 / 67 / 89 ms`** | **~1,7–1,9× Speedup!** |

### 3.2 Was das konkret in **Tokens/Sekunde** bedeutet (`[gerechnet/geschätzt]`)

| Ausbaustufe | Solo Runde (ms) | **Solo Thinking** (`tok/s`) | **Solo Code** (`tok/s`) | **Solo Edit** (`tok/s`) | **2 User `p2`** (`tok/s` je User) | **3 User `t3`** (`tok/s` je User) | **13,3K Prefill** (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prod `wave5b` (Heute live)** `[gemessen]` | `~59 ms` | `~55–57` | `~80–83` | `~130` | `~41–42` | `~29–30` | `~1.485` |
| **Stufe 1: Clean Wave 6 + OS/NUMA/HugePages + `Pool`-Fix** *(kein Umbau, 100 % sicher)* | **`~48–51 ms`** | **`~68–73`** | **`~95–105`** | **`~165–175`** | **`~50–54`** (`~58 ms`) | **`~37–41`** (`~74 ms`) | **`~1.764`** (`DS4_PP_AR2=2`) |
| **Stufe 2: Wave 7 — Volta Silicon (`MaxShared` 2× Occ + `IQ2_XS_R` + `sparse_v7` Reg-Rescale + `idx` <128r + Engram + `ar2` HW-Wait + Broadwell `f16c`/Prefetch/Q8_K-GPU + VRAM-Knapsack + `DECODE_FLOW`)** | **`~38–42 ms`** | **`~83–92`** *(bei `3,5 tok/R`)* | **`~115–130`** *(bei `4,9 tok/R`)* | **`~200–225`!** | **`~60–67`** (`~46 ms`) | **`~46–54`** (`~56 ms`) | **`~3.000–3.400`** (`~4,0 s`!) |
| **Stufe 3: Wave 8 — Piecewise CUDA Graphs + DSpark-Graph + B-Front-Overlap + Q4/Q8-DSpark (`4,0–4,2 tok/R` Think, `5,5 tok/R` Code!)** | **`~33–37 ms`** | **`~108–125`!!** | **`~145–165`!!** | **`~240–265`!!** | **`~72–82`** (`~40 ms`) | **`~55–64`** (`~48 ms`) | **`~3.300–3.600`** |

**Ehrliches Fazit zur „200 tok/s“-Marke:**
- **Im Solo-Edit (`14+ tok/R`):** **200+ tok/s sind mit Stufe 2 absolut realistisch erreichbar** (heute schon `141,4 tok/s` gemessen!).
- **Im Solo-Code (`5,0–5,5 tok/R`):** **130–165 tok/s** sind verlustfrei drin!
- **Im Solo-Thinking (`3,5 → 4,2 tok/R`):** **85–95 tok/s** rein über Silizium- & OS-Fixes (Stufe 2), und **110–125 tok/s** mit CUDA Graphs + Q4/Q8-DSpark (Stufe 3) — also **mehr als doppelt so schnell wie heute (`55 → 115+ tok/s`)!**

---

## 4. Konkreter Umsetzungs-Fahrplan (nach ROI × Risiko geordnet)

### Sofort-Paket A — **Host/OS + Clean Wave 6** (niedrigstes Risiko, riesiger Sofort-Effekt, ~1–2 h Vorbereitung + 1 Nachtfenster)
1. **Host-Sysctls & tmpfs HugePages (Bombshell #1):**
   - `sysctl -w kernel.numa_balancing=0 vm.compaction_proactiveness=0`
   - `echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled` + `tmpfs -o remount,huge=always` für `/var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data` (verifizieren via `ShmemPmdMapped` in `/proc/$P/smaps_rollup`: Ziel `> 110.000 MiB` statt `0,0 MiB`!).
   - `MAYA_DS4_ARENA_THP=1` + `TLLX_LIVE_launch_free=1`.
2. **`ds4_pool.hpp` False-Sharing + NUMA-Fix (Bombshell #2):**
   - `alignas(128)` auf `ticket_`, `gen_`, `done_`, `sleeping_`, `stolen_`; `is_weak` im Register cachen; Sockel-1-`Pool` auf NUMA Node 1 allokieren; statische Erst-Partitionierung in `work_fetch()`.
3. **Bereinigtes Wave-6-Set OHNE die 3 `pick_w6.py`-Bremsen (`local_tap`, `ar2_one`, `n8`):**
   - `MAYA_DS4_IQ_REPACK=0`, `MAYA_DS4_Q8_REPACK=1`, `TLLX_LIVE_q6r_stage=1`, `TLLX_LIVE_q6r_v5=1`, `TLLX_LIVE_direct_ring=1`, `TLLX_LIVE_fly_gpu=1`, `TLLX_LIVE_sparse_v2=4`, `TLLX_LIVE_index_v7=2`, `DS4_PP_AR2=2`.

### Paket B — **Wave 7 „Volta & Broadwell Silicon“** (die dicksten Kernel-Bretter, alle 100 % verlustfrei, ~2–3 Tage Engineering)
1. **`cudaFuncSetAttribute(..., cudaFuncAttributePreferredSharedMemoryCarveout, 100)`** auf **alle** `ds4_iq.cu`- & `ds4_q6k_repack.cuh`-Kernels (`gate_up_planes_kernel`, `down_planes_kernel`, `set_tc_kernel`, `q6r_pair_kernel`, `q6r_kernel`) + `IQ2_XS_R` in `ds4_iq_planes.cuh` ergänzen → **`MAYA_DS4_IQ_REPACK=1` endlich mit 2× Occupancy auf Volta!**
2. **Prefill-Booster:** `set_tc_kernel` auf `extern __shared__` (`NB=2` für `IQ1_S`), direktes `__half2`-Codebook + `uint4` (`STS.128`), 2:1-Flow-Split (GPU 1 x16 : GPU 0 x8), `cublasSgemm` für Prefill-Router (`−350 ms`), Single-Pass-FP16-WMMA für `sparse_attn_v7_kernel` (`−500 ms`), `finish_rope_only` (`−135 ms`).
3. **`sparse_v7_fp16_kernel` v2:** Direkte Register-Reskalierung des Volta-`m8n8k4`-Akkumulators (eliminiert 32 SMEM-Roundtrips!), Double-Buffer `KV`, FP16x2-LUT + `__hmul2`, Reduktion von 5 auf 2–3 `__syncthreads()`.
4. **`index_score_dp4a_v7_kernel` < 128 Regs** (2× Occupancy) + `attn_pl` nicht durch `Q8_0_R` abschalten (`ds4_model.cu:34263`) + gefustes `wo_a → Q8` (`ds4_model.cu:34439`) + `finish_kernel<32>` `#pragma unroll 1` (gegen `586 KiB` I-Cache-Thrashing!).
5. **Engram-Fix:** `eg_joint` immer an + 1× Zero-Copy-H2D + lockfreier/geshardeter Cache (`−1,6 ms` Solo!).
6. **Broadwell-AVX2-Fix:** `"f16c"` in `iq3v_rows.cpp:46`, `_mm_prefetch` in `rowsq`/`q4x16`/`q4_wide`, `k_iq2_xxs` Scale-Gather + YMM-Spills fixen, `iq1s_rows_avx2` Single-Pass, **GPU→CPU `Q8_K`** + `MAYA_DS4_NUMA_HQ=1` + NUMA-Split `rp.part` (FP16).
7. **TP2- & VRAM-Fix:** `ar2_put + cuStreamWaitValue32 + ar2_sum` (0 SM-Spin!), `DS4_AHEAD=0` unter `route_fuse`, `402 MiB` GPU-1-VRAM balancieren + frisches Decode-Profil + kosten-gewichtetes `ds4_place.hpp` + Prior-entzerrtes `heat`, **`MAYA_DS4_DECODE_FLOW`** (PR #73) auf 2–3 User messen!

### Paket C — **Wave 8 „Sub-40 ms & 100+ tok/s Thinking“**
1. **Piecewise CUDA Graphs** für Fix-Shapes (`T ∈ {2,3,4,6}`) + **DSpark-CUDA-Graph** + `mk_split` für Sampled Thinking (`−4 bis −7 ms` Solo!).
2. **B-Hälfte Attention-Front parallel zu A-Hälfte Experts** auf 2. Stream (nach 0-SM-HW-Wait, `−2 bis −6 ms` Solo).
3. **Asymmetrische Attention-Heads (`3:5` `o_groups`) + `DS4_TP_SHARES`-Neuabgleich** auf die neue GPU0/GPU1-Balance.
4. **Q4/Q8-DSpark** (~450 MB in GPU 1's Reserve!) + `DS4_DSPARK_CHAIN=2` für High-Confidence Solo → hebt Thinking-`tok/R` Richtung `4,0–4,3` (**> 100 tok/s Solo Thinking**).

---

*Erstellt ohne Subagenten direkt aus Hardware-Countern, x86-64-Disassembly, `sm_70`-CUBIN-Parsing, `gpu_trace=2`, `DS4_PP_PROF=1` und Quellcode-Audit auf `dl380` / `/home/coding/projekte/voltaseek`.*
