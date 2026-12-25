# Voltaseek / `maya-ds4` — Tiefenbohrung Runde 2: 17 neue Funde (Zero-Code-Schläfer + Wave-9-Silizium-Durchbrüche)

**Stand:** 25.12.2026 (nach Wave-8-Implementierung & Staging `tllx-ds4-bridge:wave8-4fb1ffa748ee`, ergänzend zu [WAVE8-SILICON-DEEP-DIVE.md](file:///home/coding/projekte/voltaseek/docs/WAVE8-SILICON-DEEP-DIVE.md))
**Methodik:** Direkte Code-, Disassembly- (`objdump` auf dem produktiven `wave8-4fb1ffa748ee`-Binary), Live-115K-Prod-Log- (`rid=250–264`), `tensors.txt`- und `umzug.c`-Forensik. Keine einzige Vermutung ohne exakten Quellcode-/Messbeleg.
**Kennzeichnung:** `[gemessen]` = direkt aus Live-Prod-Logs, `w122`-Trace oder Hardware abgelesen · `[gerechnet]` = exakte Arithmetik aus Tensor-Bytes/Instruktionen · `[geschätzt]` = konservative Kritischer-Pfad-Projektion.

---

## 0. Kurzfassung: Was diese zweite Tiefenbohrung zutage gefördert hat

Über die 24 Funde aus Wave 8 hinaus stecken im System **zwei völlig neue Goldminen**:

1. **Tier 0 — 10 „Zero-Code-Schläfer"**, die **heute schon kompiliert im gestageten `wave8-4fb1ffa748ee`-Binary liegen**, aber in Prod `0` sind oder von `live_tune.env` still überschrieben werden — sofort im Nachtfenster `w123-wave8` testbar ohne einen einzigen Recompile!
2. **Tier 1 — 7 echte Wave-9-Silizium- & Architektur-Durchbrüche**, die selbst nach einem vollen Wave-8-Erfolg die verbliebene Wandzeit nochmal massiv Richtung HBM2-/DDR4-Physik drücken (`TP2`-Sharding von `engram.wkv` inkl. `+28` extra Experts/GPU, Sharded-Verify-Logits ohne `4,9 MB` PCIe-x8-Transfer, Lookup-Freischaltung in `<think>` bei 115K Coding-Kontexten, Single-Block-SMEM-`hc_msn`, `TP2`-DSpark-Blöcke, `Q6_K_R` Volta-WMMA + Fused-`d.o`-Q8, `ds4_iq_planes` SMEM-Pass-Amortisierung & `IQ1_S`-`sums_of`-Wegfall, `kv_rows` 8-Head-Packing, `umzug.c`-4×-YOCO-Bug und Broadwell-AVX2-Port-5-Entstörung).

---

## 1. Tier 0 — 10 „Zero-Code-Schläfer" (sofort im gestageten Binary verfügbar!)

### Fund #1: `TLLX_LIVE_q6r_v5=1` statt `=2` macht `q6r_pair_kernel` für Solo (`3+3`/`6+0`), 2U (`6+6`), 3U (`6+10`) und `lm_head` (`NC=6`) KOMPLETT TOT `[gemessen/Code]`
- **Code-Beweis:**
  - [ds4_q6k_repack.hpp:64-105](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.hpp#L64-L105): `can_pair(..., wide=false)` (`v5 == 1`) verlangt **`nc == 2`**; erst `v5 == 2` (`wide=true, staged`) schaltet `q6r_pair_kernel<N, true>` (2 Zeilen/Warp + Shared-Memory-Staging, 64 Register, 0 Spill) für **`NC = 2..6`** frei!
  - [ds4_q6k_repack.cuh:584-603](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.cuh#L584-L603): `if (v5m >= 2 && staged && q6r::can_pair(..., true))`!
  - [ds4_model.cu:3481](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L3481): `TLLX_LIVE_q6r_v5` parst bereits `0..2`, und `q6r_v5_twins` ([ds4_q6k_repack.cuh:683](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.cuh#L683)) verifiziert `NC = {2, 3, 4, 6}` automatisch bitgleich auf beiden GPUs!
- **Realität in Prod:** `live_tune.env` setzt **`TLLX_LIVE_q6r_v5=1`** → der schnelle 2-Rows/Warp-Kernel lief in Solo (`NC=3`), 2U (`NC=6`), 3U (`NC=6`) und `head` (`NC=6`) **kein einziges Mal**!
- **Betroffenes Budget:** `wq_a + wkv` (`1,56 ms`), `wo_a` (`2,53 ms`), `wo_b` (`2,67 ms`), `eg_wkv` (`1,93 ms`), `head` (`0,64/0,94 ms`) = **`9,6 ms` pro Solo-Runde**!
- **Fix:** `TLLX_LIVE_q6r_v5=2` (Zero Code, in `w123-wave8` als `s-q6v5-2` aufgenommen).

### Fund #2: `live_tune.env` (`DS4_PROMPT_PICK_LEN=64`) überschreibt `compose.yaml` (`MAYA_DS4_PROMPT_PICK=length:256`) → `+650 ms` Fix-Strafe + kompletter `room_cache`-Abriss auf JEDEM Coding-Turn! `[gemessen]`
- **Direkter Live-Prod-Beweis vom 25.12.2026 (`rid=256–264` bei `103K–117K` Kontext):**

| Request | Kontext | Neue Tokens | Pfad | Prefill-Zeit | Prefill-Speed | `room_cache` |
|---|---:|---:|---|---:|---:|---|
| `rid=261` | `110.170` | `+25` | Windows (`<64`) | **`214 ms`** | `116,9 tok/s` | **100 % intakt!** |
| `rid=257` | `104.376` | **`+69`** | **Chunked Flow (`>=64`)!** | **`843 ms`** | **`81,8 tok/s`!** | **500 Experts gelöscht (~1,4 s Reload)** |
| `rid=263` | `115.847` | **`+190`** | **Chunked Flow (`>=64`)!** | **`1.183 ms`** | **`160,7 tok/s`!** | **501 Experts gelöscht (`1.437 ms` Reload)** |
| `rid=258` | `108.301` | `+201` | Chunked Flow | `1.225 ms` | `164,1 tok/s` | gelöscht |
| `rid=259` | `109.013` | `+345` | Chunked Flow | `1.632 ms` | `211,4 tok/s` | gelöscht |
| `rid=264` | `117.012` | `+348` | Chunked Flow | `1.682 ms` | `206,9 tok/s` | **497 Experts gelöscht (`1.374 ms` Reload)** |

- **Lineare Regression über `rid=257..264` (`[gerechnet]`):** `T_flow(N) ≈ 650 ms + 2,9 ms × N`! Jeder Chunked-Flow-Start zahlt **`~650 ms` Fix-Overhead** (plus löscht den kompletten `3,82 GB` `room_cache`, sodass die ersten ~20 Decode-Runden bei `~10 %` schlechterer VRAM-Hit-Rate und unter PCIe-x8-Vollast laufen).
- **Ursache:** `compose.yaml` setzt bereits sauber `MAYA_DS4_PROMPT_PICK=length:256`, aber `live_tune.env` überschreibt es beim Start stillschweigend mit einem alten **`DS4_PROMPT_PICK_LEN=64`**!
- **Fix:** `DS4_PROMPT_PICK_LEN=256` (spart `~400–520 ms` TTFT pro 64–255-Token-Tool-Turn **UND** verhindert den `1,4 s` `room_cache`-Abriss).

### Fund #3: Vier bewährte `w120`-Gewinner fehlen in Prod `live_tune.env` `[gemessen/Code]`
Alle vier wurden in `w120-wave6` bitgleich verifiziert und in `PICK W6_EXACT` gewählt, stehen aber im Live-`live_tune.env` weiterhin auf `0`:
1. **`TLLX_LIVE_q8r_rows=1` (oder `2`)** ([ds4_model.cu:3482](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L3482)): Planar `Q8_0_R` Multi-Row-Kernel für die **`27/40` `Q8_0_R` Shared-Expert-Layer** (`209` Matrizen = `1,70 GB` repacked beim Boot!).
2. **`TLLX_LIVE_n8_pair=1` + `TLLX_LIVE_n8_sign=1`** ([ds4_model.cu:3375-3376](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L3375-L3376), [ds4_model.cu:34968](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L34968)): Aktiviert das schnellere N8-Pair/Sign-Packing im GPU-MoE-Pfad (`T=2..8, D=5120, FF=2304`).
3. **`TLLX_LIVE_local_tap=1`** ([ds4_model.cu:835,3484](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L835)): Hält die DSpark-Seeding-Taps lokal auf jeder GPU statt PCIe-Bounce über Host-RAM auf den Target-Layern.
4. **Alle 4 jetzt im `w123-wave8`-Screening aufgenommen!**

### Fund #4: `TLLX_LIVE_head_poll_us=0` → Serve-Thread brennt `25–55 ms/Runde` 100 % Spin auf einem CPU-Lane-SMT-Sibling! `[Code]`
- **Code-Beweis ([ds4_model.cu:2358-2372](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L2358-L2372)):**
  > *"polls the head stream every N us asleep in between, instead of `cudaStreamSynchronize`, which with the runtime's default (auto: spin while contexts <= CPUs) keeps a logical CPU busy for the whole wait. The free logical CPUs here are the SMT siblings of CPU-lane cores, so the spin competes with lane threads."*
- In Prod steht `head_poll_us = 0` → während jeder gesamten `head_ms`-Phase (`23–28 ms` Solo, `>50 ms` Multi) rattert der Serve-Thread in einem 100-%-Busy-Spin auf einem freien SMT-Sibling eines Broadwell-CPU-Lane-Kerns!
- **Fix:** `TLLX_LIVE_head_poll_us=50` (Zero Code, in `w123-wave8` als `s-hpoll` im Screening).

### Fund #5: Fünf schlafende Prefill-Turbo-Schalter in `ds4_model.cu:2754-2844` (alle `0` in Prod!) `[Code]`
- **`DS4_AR_SLAB2=1`** ([ds4_model.cu:27451,2839](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L27451)): Überlappt den **`750 ms`** Prefill-Attention-All-Reduce (`w122` `pp_prof`!) slab-by-slab auf `c.ar_s`! Funktioniert seit Wave 7's `MAYA_DS4_ARENA_THP=0` perfekt, weil beide GPUs jetzt identischen freien Speicher (`same_a() == true`) haben!
- **`DS4_ATTN_W16=1`** ([ds4_model.cu:27467,2840](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L27467)): Dekodiert `wq_b`, `wo_a[0..7]`, `wo_b` (`Q6_K_R → FP16`) **einmal pro Layer** in freien Scratch (`c.sg`/`c.iq`) statt auf jedem Attention-Slab neu (riesig bei `13.3K` und `98K` Prefill!).
- **`DS4_INDEX_W16=1`** ([ds4_model.cu:2841](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L2841)): Dekodiert `i_wq_b` einmal pro Chunk statt pro Slab.
- **`DS4_W4_LANE_EARLY=1`** ([ds4_model.cu:2824](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L2824)) + **`DS4_W4_TP_PREFETCH=1`** ([ds4_model.cu:2819](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L2819)): Startet die Prefill-CPU-Lane sofort beim Rückkopieren der Inputs.
- **Im `w123-wave8`-Fenster direkt als `pp-w8-turbo` gegen `pp-w8` gemessen!**

### Fund #6: `w120`/`w121` haben Broadwell `C6` noch NIE wirklich abgeschaltet (`state3 == C3`, `C6 == state4`!) `[gemessen]`
- **Direkt auf `dl380` abgelesen:**
  - `state0: POLL (disable=0)`, `state1: C1 (0)`, `state2: C1E (0)`, **`state3: C3 (disable=1)`**, **`state4: C6 (disable=0)`**!
- `w120-wave6.tail` schrieb blind auf `state3/disable` (das ohnehin `1` war!) — echtes Broadwell `C6` (`133 µs` Wake-up-Strafe) war **noch nie aus**, `scaling_governor` blieb auf `schedutil` (`1200 MHz`), und `/dev/sdc` blieb auf `mq-deadline` + `read_ahead_kb=256`.
- **Bereits in [w123-wave8.tail](file:///home/coding/deepseek-window/2026-12-21-offen/w123-wave8.tail) gefixt:** dynamischer Match auf `name == C6` (`state4`) + `performance` + `/dev/sdc` `none`/`ra=0` mit garantiertem Restore in `finish()`.

### Fund #7: Versteckte Schalter-Kollision `DS4_FIN_FOLD=1` + `DS4_KV_ONE=1` tötet `kv_side` `[Code]`
- [ds4_lane_pipe.hpp:45-47](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_lane_pipe.hpp#L45-L47) + [ds4_model.cu:34555](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L34555): `kv_side` verlangt `!folded_q` (`!(fin_fold && kv_one)`). Solange `one_stream=2` an ist, ist `d.st2` ohnehin inaktiv; falls jemals `one_stream=0/1` getestet wird, verhindert `DS4_FIN_FOLD=1` die Überlappung von `KV/Indexer` neben `wq_b` (`3,27 ms`).

---

## 2. Tier 1 — 10 echte Wave-9-Silizium- & Architektur-Durchbrüche (mit Code- & Messbeweis)

### Durchbruch #8: `TP2`-Sharding von `engram.wkv` (`258 MB` repliziert → `129 MB/GPU` = **`-1,0 ms` Serial + `+28` permanente Experts/GPU!**) `[gemessen/gerechnet]`
- **Ist-Zustand ([tensors.txt], [ds4_model.cu:11998](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L11998), [ds4_kernels.cu:4750-4775](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L4750-L4775)):**
  - `layers.{1,14}.engram.wkv.weight`: jeweils `25.600 × 6.144` `Q6_K_R` = **`129,02 MB` × 2 Layer = `258,05 MB`** — **100 % identisch auf BEIDEN GPUs repliziert!**
  - Beide GPUs rechnen in jedem Schritt exakt dieselbe `25.600 × 6.144`-GEMV (**`1,93 ms`** im `w122`-Solo-Trace = nur `27 %` HBM2-Effizienz!).
- **Der Architektur-Trick (100 % bit-exakt!):**
  - Die 25.600 Zeilen sind `K_0, K_1, K_2, K_3` (`4 × 5.120` = **`80 %` = `206,4 MB`**) + `V` (`5.120` = `20 %`).
  - In `engram_gate_kernel` ([ds4_kernels.cu:4750](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L4750)) werden `K_0..K_3` **ausschließlich** dazu benutzt, **4 skalare Gates `gate[0..3]` (`16 Bytes/Token`!)** über ein volles `D=5120`-Dot-Product mit dem replizierten `h` zu berechnen — danach werden alle `K_0..K_3` weggeworfen!
  - **Sharding:** GPU 0 hält `K_0, K_1 + V[0..2559]` (`12.800` Zeilen = `129 MB`), GPU 1 hält `K_2, K_3 + V[2560..5119]` (`12.800` Zeilen = `129 MB`).
  - Jede GPU berechnet ihre 2 skalaren Gates **lokal ohne jede Kommunikation** (`100 %` identische Rundung!) + ihre halbe `V`-Zeile (`10 KB/Token` = `30 KB` für `T=3`, `15 KB` in FP16). Ein winziger `15 KB + 8 B`-Austausch (`~25 µs` wie `ar2`) macht beide GPUs komplett!
- **Gewinn:**
  1. **`-0,95 bis -1,05 ms` PURE SERIAL** im Decode (`1,93 → ~0,9 ms`) + halbe `eg_wkv`-Zeit im Prefill!
  2. **`+129 MB` freies VRAM pro GPU = `+28` zusätzliche permanente VRAM-Experts/GPU** (zusammen mit Wave 8's `+51` = **`+79` extra Experts/GPU = `+158` gesamt!**).

### Durchbruch #9: `head_share()` Sharded Verify / Top-K statt `1,5–4,9 MB` F32-Logit-Transfer über PCIe x8 `[gemessen/Code]`
- **Beweis ([ds4_model.cu:31456-31478](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L31456-L31478) + `w122` `gpu_trace`):**
  - Beim Target-`verify()` kopiert GPU 1 ihre komplette Vokabular-Hälfte (`rows × 64.640 × 4 B` = **`1,55 MB` bei `T=6`**, **`3,1 MB` bei 2U**, **`4,1 MB` bei 3U**) als rohe `F32`-Logits über Host-RAM + PCIe x8 auf GPU 0 + ein zusätzliches `cudaMemcpy2DAsync` D2D!
  - **Gemessen im `w122` `gpu_trace` (`GPU 0` vs. `GPU 1`):**
    - Solo: `0,94 ms` vs. `0,64 ms` = **`+0,30 ms`** reiner Logit-Gather-Overhead!
    - 2 User: `1,55 ms` vs. `0,96 ms` = **`+0,59 ms`**!
    - 3 User: `1,90 ms` vs. `1,12 ms` = **`+0,78 ms`**!
  - Dabei hat die Engine für DSpark **bereits** `topk_share` + `argmax_share` (überträgt `~2 KB` statt `4 MB`!).
- **Fix:** Sharded Softmax-LogSumExp + Top-K + Draft-Token-Logit-Lookup auf GPU 1 (`~4 KB` Transfer statt `1,5–4,1 MB`) → **`-0,30 ms` Solo / `-0,59 ms` 2U / `-0,78 ms` 3U** 100 % Serial!

### Durchbruch #10: `MAYA_DS4_DSPARK_FULL=1` schaltet Prompt-Lookup in **100 % aller Thinking-Runden** ab! `[gemessen/Code]`
- **Code-Beweis ([ds4_main.cpp:4084](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_main.cpp#L4084)):**
  ```cpp
  const bool allow_lookup = full ? (full_suffix || spare >= 0) && try_spec && !a.in_think && acts.size() == 1 &&
                                      room > m.draft_block() + 1
                                 : acts.size() == 1 || per_slot;
  ```
- **Live-Prod-Beweis (`rid=262`, 114K Coding-Agent-Kontext):**
  - `phase=thinking`: `406` Runden → **`off_parallel=406`** (Lookup **0× erlaubt**!).
  - `phase=other`: `34` Runden → `ext_rounds=8`, **`ext_kept=21 / 30` (`70,0 %` Akzeptanz!!)** kostenlose Zusatz-Tokens über DSpark hinaus!
- **Warum das in Agent-Runs weh tut:** Im `<think>` über eine 115K-Codebase zitiert das Modell permanent Dateipfade, Funktionsnamen, Fehlermeldungen und Zeilen aus dem Kontext.
- **Fix:** `!a.in_think` in `allow_lookup` hinter einen Schalter legen (z. B. `DS4_LOOKUP_THINK=1`) + `DS4_LOOKUP_SAMPLED=1` + `DS4_VERIFY_FUSED=1` prüfen → hebt reale Thinking-`tok/R` im Coding-Agenten bei 100 % exaktem Rejection-Sampling!

### Durchbruch #11: `hc_msn` Single-Block-SMEM-Kernel (in Wave 8 noch NICHT umgebaut!) `[gemessen/Code]`
- **Beweis (`git show c1bb6a0 -- engine/src/ds4/ds4_kernels.cu` + [ds4_kernels.cu:6360](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L6360)):**
  - Wave 8 hat nur die Gewichte `hca_fn` / `hcf_fn` auf `FP16` umgestellt — der Launch startet weiterhin **`dim3(T, a.n_mix + 1)` = `25` Blöcke pro Token**!
  - Jeder der 24 Mix-Blöcke liest weiterhin den kompletten `80 KB` `xh`-Vektor redundant (**`24×` zu viel `xh`-Traffic**), rechnet `sq` **`24×` redundant** und synchronisiert per `atomicAdd` + `2× __threadfence()` (**`160×`/Runde**).
- **Fix (Wave 9):** **1 Block pro Token** lädt `xh` einmal als `FP16` (`40 KB`) in Voltas `96 KB` SMEM → berechnet alle 24 Dot-Products + `sq` + Sinkhorn + Pre-Norm + Q8-Quant in einem Block ohne Atomics/Fences!
- **Gewinn (zusätzlich zu Wave 8):** **`-2,0 bis -3,0 ms` PURE SERIAL** `[gerechnet/geschätzt]`.

### Durchbruch #12: `DSpark` `draft()` (`4,23 ms` Serial!): `TP2`-Sharding der 3 DSpark-Blöcke statt serieller 1-GPU-Hop-Kette `[gemessen/Code]`
- **Code-Beweis ([ds4_model.cu:25260-25385](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L25260-L25385)):**
  - Mit `MAYA_DS4_DRAFT_SPREAD=1` liegt Block 0 auf GPU 0, Block 1+2 auf GPU 1.
  - Jede Draft-Runde läuft **komplett 1-GPU-seriell**: Block 0 auf GPU 0 (GPU 1 idle) → **`410 KB` `F32` `h`-Bounce** über PCIe x8+QPI → Block 1+2 auf GPU 1 (GPU 0 idle) → **`102 KB` `F32` `x`-Bounce** zurück über PCIe+QPI → erst dann `head_share` + 5× Markov!
- **Fix (Wave 9):**
  - *Schnell:* `h`- und `x`-Bounce im `dhand` als `FP16` (`2×` kleiner über PCIe x8!).
  - *Architektur:* Alle 3 DSpark-Blöcke `TP2`-sharden wie den Trunk → **2× V100 HBM2-Bandbreite auf allen 3 Blöcken + `0` `410 KB`-Bounce + `dl.x` sofort lokal auf beiden GPUs** → `draft_ms` fällt von **`4,23 ms` → `~2,3–2,6 ms` (`-1,6 bis -1,9 ms` PURE SERIAL!)** `[gerechnet/geschätzt]`.

### Durchbruch #13: `Q6_K_R` Volta FP16 Tensor Core `WMMA` + Fused `d.o`/`d.oa` Q8-Quant (`12,90 ms` Dense-Budget!) `[gemessen/gerechnet]`
- **Beweis ([tensors.txt], [ds4_model.cu:34634-34643](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L34634-L34643)):**
  - Alle 7 Dense-Matrizen (`wq_a`, `wkv`, `wq_b`, `wo_a[0..3]`, `wo_b`, `eg_wkv`, `head` = **`12,90 ms`** in Solo `3+3`!) sind `Q6_K_R` und hängen an Voltas einziger **15,7-TOPS-INT32-Pipe** (`27–51 %` HBM2-Auslastung), während die **125-TFLOPS-FP16-Tensor-Cores** zu ~97 % leer stehen.
  - **Zusatz-Leck (`160` unnötige Q8-Quant-Launches/Runde!):** [ds4_model.cu:34638](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L34638) ruft `mv_n(d, j, OG, err)` für `wo_a` (`4` Slices) mit **`pre = nullptr`** auf und `wo_b` ebenfalls mit `pre = nullptr` — obwohl `finish(o_r)` unmittelbar zuvor `d.o` geschrieben hat! Fused `q8_planes` in `finish(o_r)` (genau wie `fq.q8_planes` vor `wq_b`!) eliminiert 80 Quant-Launches + 80 HBM2-Roundtrips von `d.o`.
  - **WMMA `m16n16k16` für `NC = 6..16`** (`6+0` Solo, `6+6` 2U, `6+10` 3U): 6-Bit-Gewichte (`-32..+31`) sind in FP16 100 % exakt; `16×16×16` WMMA hebt `Q6_K_R` von `~42 %` auf **`75–85 %` HBM2** → **`-5 bis -8 ms` Serial im `6+0`-Pfad** `[gerechnet/geschätzt]`.

### Durchbruch #14: 4 neue GPU-Kernel-Lecks in `ds4_iq_planes.cuh` (`experts = 15,02 / 30,07 ms`) & `kv_rows_kernel` (`attn_win = 1,50 ms`) `[Code/gerechnet]`
1. **SMEM-Table-Reload-Overkill ([ds4_iq_planes.cuh:109-196,241](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L109-L196)):** `gate_up_planes_kernel<IQ2_XXSR / IQ2_XSR>` lädt **`40 KiB` konstante Lookup-Tabellen** pro CTA, rechnet aber nur `32` Zeilen (`~35 KB` Gewichte!) → **mehr Bytes für die konstante Tabelle als für die eigentlichen Gewichte (`~30.720` CTAs × `40 KiB` = `1,2 GB` Tabellen-Loads/Runde!!)**! Mit `kGuPass = 2..4` (wie `down_planes_kernel` schon `kDnPass = 2` hat) fällt dieser Overhead um `2–4×`!
2. **`96×` redundantes `sums_of()` bei `IQ1_S_R` ([ds4_iq_planes.cuh:198-210,249](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L198-L210)):** Auf `L03–L19` (`42,5 %` aller Layer!) berechnet jede CTA `sums_of(a.xq)` (`5.120` int8 + `8` `__dp4a`) **96× pro Expert (~500× pro Layer)** identisch neu statt 1× beim Q8-Quantisieren!
3. **Fehlendes Planes-Repack für `IQ2_S` (`L20–L29` `down` = 25 % aller Layer) & `Q5_K` (`13/40` `shared_experts`)** ([ds4_iq_planes.cuh:386](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L386)).
4. **`kv_rows_kernel` (`ds4_kernels.cu:4018-4055`):**
   - **96 von 99 CTAs nutzen nur `32` von `256` Threads (`87,5 %` sofort `return`!)** → 8 Q-Heads/CTA (1 Warp/Head) schrumpft `99 → 15` CTAs (`6,6×` weniger Blöcke, 0 Tail-Wave)!
   - Bei `kDirect == true` (`TLLX_LIVE_direct_ring=1` in Prod!) schreibt `kv_rows` die neuen KV-Zeilen unnötig als `BF16` nach `ext` und liest sie nach `__syncthreads()` direkt für `ext_row_to_ring` wieder raus — obwohl `sparse_v2` `ext` gar nicht mehr liest! Direktes FP8-Ring-Quantisieren in `finish_vec` spart den kompletten `ext`-Roundtrip!

### Durchbruch #15: `umzug.c:52`-Bug — verschiebt aktiv die **LANGSAMSTEN `L20–L39`-Experts** in die 4× langsamere 1-Kanal-RAM-Zone! `[gemessen/Code]`
- **Beweis ([umzug.c:52](/home/coding/deepseek-window/2026-12-21-offen/mem/umzug.c)):**
  ```c
  uint32_t w = e && e <= (uint32_t)L[l].ne ? prof[l][e-1] : ~0u;
  ```
- `umzug.c` vergleicht **rohe, nicht schicht-normalisierte** Zähler aus `expert-profile.bin` quer über alle 40 Layer!
- Weil YOCO-Prefill `L00–L01` (`96,0 Mio.`) und `L02–L19` (`74,7 Mio.`) um **`3,1–4,0×`** gegenüber `L20–L39` (`23,9 Mio.`) aufbläht, hält `umzug.c` systematisch die **langsamsten `IQ2_S`/`IQ2_XS`-Layer (`L20–L39`, `0,279 ms` vs. `0,183 ms`!)** für „kalt" und tauscht genau sie in die **1-Kanal-Todeszone (`66–82 GB` / `146–162 GB`, `~13 GB/s` statt `~52 GB/s`)**!
- **Fix (10 Zeilen in `umzug.c`):** Pro Layer auf `share = prof[l][e] / sum(prof[l])` normalisieren und mit `cpu_ms(l)` gewichten (`share * cpu_ms(l)`) — genau wie der Wave-8-Knapsack-Fix!

### Durchbruch #16: Broadwell-AVX2-Mikroarchitektur (`objdump` von `iq1s_rows_avx2` + `iq_few.cpp`) `[gemessen/Code]`
1. **`iq1s_rows_avx2` ([ds4_iq_cpu.cpp:1337](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_cpu.cpp#L1337) + `objdump` auf `wave8-4fb1ffa748ee/maya-ds4`):**
   - Berechnet `pbuf` (`bsums`-Paarsummen für alle `NT × nb` Blöcke) **auf jedem Band in jedem Worker-Thread neu** (`~76×` pro Expert, `>1.000×` pro Layer!) statt 1× bei `iq_cpu_quant`!
   - Disassembly (`0x5d5f65..0x5d605a`): AVX2 schreibt `p[]` auf den Stack und liest per skalarem `movzwl` zurück (Store-to-Load-Forwarding-Stall) + `24` Port-5-Shuffles (`vpinsrq` + `vinserti128`) pro Block!
2. **`iq_few.cpp` ([iq_few.cpp:111-206](file:///home/coding/projekte/voltaseek/engine/src/kernels/cpu/iq_few.cpp#L111-L206)):**
   - **3× Port-5-Engpass bei `IQ2_XS`/`IQ2_S`:** `6` Port-5-Uops (`2× vpinsrq + vinserti128 + 2× vpshufb + vpsignb`) gegen nur `2` Port-0-MADD-Uops je Chunk! Vor-Expandieren der Scales auf `uint32_t` ersetzt `vpshufb(Z, wctl[c])` (Port 5) durch `vpbroadcastd` (Load-Port 2/3, 0 Port-5-Uops — wie `IQ2_XXS`!).
   - **`sizeof(B) > 66`-Prefetch-Bug ([iq_few.cpp:175](file:///home/coding/projekte/voltaseek/engine/src/kernels/cpu/iq_few.cpp#L175)):** `sizeof(block_iq2_xxs) == 66 > 64`, verpasst aber `> 66` → fehlender 2.-Cacheline-Prefetch bei `IQ2_XXS`!
   - **1-Row-at-a-Time (`iq_few.cpp:130`):** Bei `nt=1..2` bleiben `8+` YMM-Register frei — **2-Row-Tiling (`r` und `r+1` zusammen)** halbiert die `y`-L1D-Loads und verdoppelt DDR4-Memory-Level-Parallelism!
   - **Unsigned-Offset-Trick (`u = y ^ 0x80`):** Zieht `vpsignb` aus der inneren `for (t = 0..NT-1)`-Schleife auf `g` heraus (`1×` statt `NT×` `vpsignb` bei `nt=3..4`, 100 % bit-exakt ohne `int16`-Überlauf da `255 × 15 × 2 = 7.650 << 32.767`)!

### Durchbruch #17: 3-User-Engram-Lock-Stau (`engram_ms = 9,78 ms` bei nur `3,61 ms` IO!) + `ar2` PCIe-Backoff + `190 ms` Turn-Start-Steuer `[gemessen/Code]`
- **Engram 3U-Multiplikator (`w122` `rid=118–120`):** Bei 3 gleichzeitigen Usern betrug die reine SSD-Zeit nur `eg_io_ms = 3,37–3,61 ms`, aber `engram_ms` (Wartezeit der GPU-Launch-Threads) sprang auf **`9,21–9,78 ms` (`2,7×`!)** wegen Queueing hinter den anderen Requests im globalen `EgReader` + `eg_cache_mu` + `eg_finish`! Mit Wave 8's `7 GiB` Flat-Hash-Cache + `io_uring` (1 Syscall statt 140 `pread`-KPTI-Syscalls!) bricht dieser Stau zusammen.
- **`ar2_kernel` `wait_piece` ([ds4_kernels.cu:5337](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L5337)):** Festes `__nanosleep(100)` von 15 Blöcken = `150 Mio.` PCIe-x8-Reads/s während GPU 0 `10–42 ms` wartet → exponentieller Backoff (`100 → 200 → 400 → 800 ns`) senkt PCIe-x8-Read-TLPs um `8×` bei `<0,4 µs` Zusatzlatenz.
- **`190 ms` TTFT-Steuer pro Agent-Turn (`live_tune.env`):** `DS4_SETTLE_MS=150` + `DS4_SESSION_SWAP_MS=40` bremsen **jeden einzelnen Turn** um bis zu `190 ms`, selbst bei 100 % KV-Hit (`rid=253/254`: `burst before request: 29,9–30,0 ms` für nur 1 Expert-Move!).

---

## 3. Ehrliche Gesamtrechnung: Wo führt Wave 8 + Tier-0-Schläfer + Wave 9 hin?

| Stufe | Solo Verify (`3+3` → `6+0`) | Real-World T3 (`wall_ms/R`) | Solo Thinking (`tok/s`) | Solo Code (`tok/s`) | 3 User (`ms/R`) | 13.3K / 98K Prefill |
|---|---:|---:|---:|---:|---:|---|
| **Wave 7 Live (heute) `[gemessen]`** | `57,6 ms` | `61,5 ms` (`63,0 t/s`) | `~58–68` | `~85–95` | `114,8 ms` | `1.809 / 1.385 t/s` |
| **Wave 8 + Tier-0-Schläfer (`w123` heute Nacht) `[geschätzt]`** | `~42–48 ms` | `~40–46 ms` | **`~75–88`** | **`~115–140`** (`CHAIN=2`) | **`~68–80 ms`** | **`~2.150–2.400 t/s`** (`AR_SLAB2` + `ATTN_W16` + `TP_SHARES`) |
| **Wave 9 (TP2 `eg_wkv` + `hc_msn` 1-Blk + TP2 DSpark + Sharded Head + `Q6_K_R` WMMA + `6+0` + `umzug`/AVX2) `[geschätzt]`** | **`~24–30 ms`** | **`~26–32 ms`** | **`~105–130+`** | **`~160–220+`** | **`~45–55 ms`** | **`~2.500–2.900 t/s`** |
| **Physik-Floor (2× V100 @ 1053 MHz HBM2, 1-Pass) `[gerechnet]`** | `~13,5 ms` | `~15 ms` | `~220+` | `~350+` | `~28 ms` | `~4.000 t/s` |

> **Fazit:** Selbst **`100+ tok/s` Solo-Thinking** ist auf genau diesen beiden V100-16GB + Dual-Broadwell **physikalisch absolut in Reichweite** — ohne Quant-Downgrade und ohne neue Hardware (und mit `Q4/Q8`-DSpark oder 2400-MT/s-BIOS-Takt kommt nochmal Luft obendrauf!).

---

## 4. Tiefenbohrung Runde 3 — 10 weitere Bare-Metal-, IRQ-, Thread- & Kernel-Funde (#18–#27)

### Fund #18: `energy_perf_bias = 7` bremst Broadwell-EP-Turbo selbst unter `governor=performance` `[gemessen]`
- Direkt auf `dl380` abgelesen: `/sys/devices/system/cpu/cpu0/power/energy_perf_bias = 7` (Skala `0 = Max Performance` bis `15 = Power Save`, `7` = Balanced Power-Save!).
- Selbst wenn `scaling_governor=performance` gesetzt wird, drosselt `IA32_ENERGY_PERF_BIAS=7` Broadwells Hardware-Turbo-Hysterese.
- **Fix (Zero Code, in `w123-wave8` `host_tune` aufgenommen mit Restore in `finish()`):** `epb=0` auf allen CPUs.

### Fund #19: `nvidia` GPU-IRQs (`30`, `47`) + `hpsa0` Engram-SSD-IRQs (`155+ Mio.`!) feuern direkt in die `19+19` CPU-Lane-Worker-Kerne `[gemessen]`
- **Direkt aus `/proc/interrupts` + `/proc/irq/*/effective_affinity_list` auf `dl380`:**
  - `IRQ 150 (nvidia GPU 0)`: `eff=30` (**CPU 30 = aktiver CPU-Lane-Worker!**)
  - `IRQ 151 (nvidia GPU 1)`: `eff=47` (**CPU 47 = aktiver CPU-Lane-Worker!**)
  - `IRQ 97 (hpsa0-msix39)`: `eff=35` — **`40.653.045` IRQs** (SMT-Sibling von Worker-Kern `7` + GPU-Launch-Thread!)
  - `IRQ 95 (hpsa0-msix37)`: `eff=34` — **`35.855.065` IRQs** (SMT-Sibling von Worker-Kern `6` + GPU-Launch-Thread!)
  - `IRQ 69 (hpsa0-msix11)`: `eff=49` — **`31.245.761` IRQs** (SMT-Sibling von Worker-Kern `21` + GPU-Launch-Thread!)
  - `IRQ 67 (hpsa0-msix9)`: `eff=48` — **`28.110.932` IRQs** (SMT-Sibling von Worker-Kern `20` + GPU-Launch-Thread!)
  - `IRQ 112 (hpsa0-msix54)`: `eff=0` — **`19.903.296` IRQs** (**CPU 0 = physischer Worker #0!**)
- **Auswirkung:** In einem Barrier-synchronisierten `19+19`-Thread-Pool zwingt eine einzige 15–40-µs-Hard-IRQ-Preemption auf einem Worker-Kern **alle 18 anderen Threads zum Warten an `Pool::wait()`** (`19 × 30 µs` Straggler-Verlust × 80 Halb-Layer!).
- **Fix (Host-IRQ-Pinning):** `IRQ 150` auf freien NUMA-0-Kern (`13`/`36`/`41`), `IRQ 151` auf freien NUMA-1-Kern (`27`/`50`/`54`/`55` — **CPU `54` ist aktuell in KEINEM einzigen Container-`cpuset` belegt!**), und `hpsa0-msix` weg von den `19+19`-Worker-Kernen!

### Fund #20: `tllx-strata` `cpuset` (`38` CPUs) pfercht `77+` aktive Threads + `32` Engram-Threads + `2` GPU-Launch-Threads auf nur `4` SMT-Siblings (`34, 35, 48, 49`) `[gemessen]`
- **Direkt aus `/proc/54/task/*/status` & `stat` im laufenden `tllx-strata`:**
  - `cg/cpuset.cpus = 0-12,14-26,28-35,42-49` (`38` CPUs). Davon sind `34` CPUs (`0-12, 28-33` & `14-26, 42-47`? exakt `19+19=38`, minus die 4 Launch-CPUs `34-35, 48-49`!) an die CPU-Lane-Worker gepinnt.
  - Die 2 GPU-Launch-Threads (`tid=1945` auf `aff=34-35`, `tid=1946` auf `aff=48-49`) brennen **`20 %` reine Kernel-Syscall-Zeit (`stime=23.223 / 26.839` ticks = ~500 CPU-Sekunden KPTI + `ioctl` + `futex`!)** genau auf den SMT-Siblings der Worker-Kerne `6, 7, 20, 21`!
  - Gleichzeitig stapeln sich **`62` ungepinnte Threads** (`32` Engram-Threads + CUDA-Driver + Serve-Thread) auf denselben CPUs (`13` auf CPU `35`, `13` auf CPU `49`, `5` auf `34`, `5` auf `48`, plus `4` auf `30`, `4` auf `29`, `3` auf `44`, `3` auf `32`, `3` auf `31` — **direkte Kollision mit aktiven CPU-Lane-Workern!**).
  - Außerdem liegt `/sys/block/sdc/device/queue_depth = 25` (HPE Smart Array SATA-NCQ-Limit!), während `DS4_ENGRAM_THREADS=32` die Hardware-Queue permanent überläuft!
- **Fix:** `DS4_ENGRAM_THREADS=24` (passt exakt in NCQ `25`!), `CPU 54` (völlig unbenutzt!) + ggf. `40`/`41` für Launch/Engram nutzen oder dediziertes Housekeeping-Pinning, plus `TLLX_LIVE_head_poll_us=50`.

### Fund #21: Engram liest auf Linux **buffered** (`pread` OHNE `O_DIRECT`) → doppeltes Caching + Page-Cache-Reclaim + `2,70 %` TLB-Shootdown-IPIs `[gemessen/Code]`
- **Code-Beweis ([ds4_engram_io.hpp:254](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_engram_io.hpp#L254)):** Unbuffered IO (`O_DIRECT`) wird aktuell nur auf Windows aktiviert (`direct[i]`), auf Linux geht jeder `210 B`-Engram-Read durch den Linux-Page-Cache!
- Bei nur `2,3 GiB` freiem RAM auf `dl380` erzeugt jeder Engram-Miss eine 4-KiB-Page-Cache-Allokation (19× mehr RAM pro Zeile als `EgRowCache` mit `210 B`!) → treibt `kswapd`, Page-Reclaim und Cross-CPU-TLB-Shootdowns (`2,70 %` aller 56 CPU-Zyklen in `w6fast.sym.txt`!).
- **Fix (Wave 9):** `O_DIRECT` + 4-KiB-aligned Thread-Bounce-Buffer (und `io_uring` Batch-Submit) auf Linux für die `151 GB` Engram-GGUF!

### Fund #22: `topk_share_kernel` ([ds4_kernels.cu:4380-4450](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L4380-L4450)) läuft auf **`1` von `80` SMs** mit `64.640` SMEM-Atomics + `O(1024²)`-Sort — `5×` seriell pro Draft! `[Code]`
- In `draft()` laufen `5` serielle Markov-Schritte: `markov_share_q8_kernel` (skalar `int8→float` FMA mit uncoalesced `uint16_t`-Loads statt `__dp4a`, liest `17,6 MB` × 5 = `88 MB`!) schreibt `64.640` Floats nach HBM2 → dann liest **`topk_share_kernel` auf EINEM EINZIGEN SM (`1/80` = `98,75 %` GPU idle!)** alle `64.640` Floats zurück, feuert `64.640` `atomicAdd`s ins Histogramm + `20` `__syncthreads()` + einen **`O(nc²)`-Vergleichsloop (`1024 × 1024`)**!
- **Fix (Wave 9):** Block-lokales Top-K direkt in `markov_share_q8_dp4a` einfalten (alle 80 SMs aktiv, 0 HBM2-Roundtrip für `64.640` Logits, kleiner 512-Element-Final-Merge) → spart **`~0,6–1,0 ms` PURE SERIAL** in `draft_ms`!

### Fund #23: `index_score_dp4a_v7_kernel` ([ds4_kernels.cu:2447-2475](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L2447-L2475)) dekodiert jeden KV-Key **2×** über 512-B-SMEM-`pair_lut` (Bank-Konflikte!) `[Code]`
- Der Wave-7-Split `for (int hb = 0; hb < 32; hb += 16)` liegt **außen** um `for (int b = 0; b < NB; ++b)` → jeder gepackte FP4p-Key wird **zweimal komplett** durch `pair_lut[256]` (512 B = 16 SMEM-Bänke → 4–8× Bank-Konflikte bei 32 Random-Lanes!) gejagt (`64` SMEM-Lookups/Key)!
- **Auswirkung:** Besonders brutal bei `115K`-Kontext (`28.961` komprimierte KV-Zeilen × `8` Sparse-Layer bei jedem Decode-Schritt UND jedem Prefill!).
- **Fix (Wave 9):** `b`-Schleife nach außen ziehen (1× Dekodierung statt 2×) + reines Register-E2M1-Decode (`__shfl_sync`/Bit-Arithmetik statt `pair_lut` SMEM-Bank-Konflikte)!

### Fund #24: `serve_lane()` summiert `rp.part[t]` **1-threaded** + Write-Allocate (`_mm256_storeu_ps`) statt parallel über die Pools + Streaming-Stores `[gemessen/Code]`
- **Code-Beweis ([ds4_model.cu:23540-23560](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L23540-L23560)):** `serve_lane()` liest `c_yd` beider NUMA-Sockets single-threaded (QPI-Traffic für Socket 1!) und schreibt `rp.part[t]` mit normalem `_mm256_storeu_ps` (Write-Allocate RFO-Traffic!).
- **Bereits auf `dl380` gemessen (`ds4_lane_flow_bench`):** `sum: caller 13,6 µs (ne=4) / 24,3 µs (ne=6)` vs. **`over the pools 6,6 µs / 8,6 µs` (`2,1–2,8×` schneller!)**!
- **Fix (Wave 9):** Parallele Reduktion über beide Pools (jeder Socket summiert seine Hälfte lokal aus L1/L2) + `_mm256_stream_ps` (Non-Temporal Streaming Store direkt ins RAM für GPU-DMA, 0 RFO-Cache-Traffic) → spart **`~0,5–1,5 ms`** in 2U/3U!

### Fund #25: `TLLX_LIVE_read_spin=0` + `TLLX_LIVE_reader_free=0` → `38` CPU-Lane-Worker brennen bei Prefill `20 ms` Spin gegen Prefill-Reader `[Code]`
- **Code-Beweis ([ds4_model.cu:2967-2980](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L2967-L2980)):** Ohne `TLLX_LIVE_read_spin` (z. B. `50 µs`) drehen alle `38` CPU-Lane-Worker nach dem letzten Decode-Call volle **`20 ms`** im Spin, während ein Prefill-Chunk startet — und konkurrieren direkt mit den Prefill-Readern/Launch-Threads um die CPUs!
- **Fix (Zero Code!):** `TLLX_LIVE_read_spin=50` + `TLLX_LIVE_reader_free=1` direkt im `w123-wave8` `pp-w8-turbo`-Lauf mitgetestet!

### Fund #26: `server.py` `DsPromptMemo` & `join_ids_memo` sind aktiv (gut!), ABER `slot_save` + `750 KB` Pipe-CSV bei `115K` Kontext `[Code]`
- Positiv verifiziert ([server.py:3158,3345,3787](file:///home/coding/projekte/voltaseek/engine/serve/server.py#L3158)): `MAYA_PROMPT_MEMO=1` + `DsPromptMemo` (keep=8) + `join_ids_memo` sind **aktiv** — `server.py` re-tokenisiert die 115K-History also **nicht** komplett neu (sauber gelöst!).
- **Rest-Overhead bei `115K`-Turns:** `GEN` schiebt trotzdem `~750 KB` ASCII-CSV über eine 64-KB-Linux-Pipe + `strtol` über `115.000` IDs + `slot_save` (synchrones Serialisieren eines 115K-KV-States bei Konversationswechsel / Spill auf ZFS-HDD `/data`). Ein `GEN_DELTA <rid> <prefix_len> <new_ids...>`-Protokoll + asynchroner Background-Spill nach ZFS drückt diesen Turn-Start-Overhead auf `<1 ms`.

### Fund #27: PCIe `ACS` aktiv auf allen 7 Root-Bridges (`SrcValid+ ReqRedir+ CmpltRedir+ UpstreamFwd+`) `[gemessen]`
- `lspci -vv` auf `dl380` zeigt: `MaxPayload=256 B` und `MaxReadReq=4096 B` sind bereits optimal auf beiden V100s — aber `ACS` ist auf allen 7 Root-Bridges an. Da GPU 0 (`NUMA 0`) und GPU 1 (`NUMA 1`) auf getrennten Sockets sitzen, bleibt der Traffic ohnehin über QPI; für zukünftige Dual-GPU-auf-gleichem-Socket-Slots wäre `ACS=off` zwingend für echtes PCIe-P2P.

---

## 5. Tiefenbohrung Runde 4 — Pure GPU-Silizium (SM70-Cubin-ELF-Audit) & VRAM-`wait`-Eliminierung (#28–#35)

> **Methodik:** Direkter ELF-`.nv_fatbin`/`.nv.info`-Parser auf dem echten kompilierten SM70-Binary (`wave7` live + `wave8-4fb1ffa748ee` gestaged) für exakte `ptxas`-Registerzahl, SMEM, Codegröße und **`EIATTR_FRAME_SIZE` (Local-Memory-Spills!)** aller `1.738` DS4-GPU-Kernels + exakte Byte-Aufschlüsselung aller `4,42 / 4,46 GB` GPU-Weights aus `tensors.txt`.

### Fund #28 (GPU-SERIAL, `9,6 ms` Dense): `q6r_pair_kernel<3..6, true>` spillt bis zu **`248 BYTES/Thread`** nach Local Memory wegen **einer einzigen Zahl (`4` → `2`)** `[gemessen im Wave-8-SM70-Cubin]`
- **Direkt aus dem Wave-8-SM70-Cubin (`tllx-ds4-bridge:wave8-4fb1ffa748ee`):**
  - `q6r_pair_kernel<2, true>`: `frame = 0 B`, `regs = 64`, `smem = 20.736 B`
  - `q6r_pair_kernel<3, true>` (Solo `3+3`!): **`frame = 32 B`**, `regs = 64`, `smem = 20.736 B`
  - `q6r_pair_kernel<4, true>`: **`frame = 88 B`**, `regs = 64`, `smem = 23.040 B`
  - `q6r_pair_kernel<5, true>`: **`frame = 120 B`**, `regs = 64`, `smem = 28.800 B`
  - `q6r_pair_kernel<6, true>` (2U `6+6`, 3U `6+10`, Solo `6+0`, `head`!): **`frame = 248 B` (`62` Register gespillt!!)**, `regs = 64`, `smem = 34.560 B`
- **Ursache ([ds4_q6k_repack.cuh:363](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.cuh#L363)):** `__launch_bounds__(kThreads, 4)` zwingt `ptxas` auf `64` Register/Thread (`1.024` Threads/SM), obwohl `34.560 B` SMEM (`NC=6`) auf Voltas `96 KiB` ohnehin physikalisch nur **`2` Blöcke/SM** zulässt (`512` Threads/SM → **`128` Register/Thread völlig kostenlos!**). Obendrauf bleiben bei `69,1 KiB` SMEM nur `32 KiB` L1-Cache pro SM, während `512 × 248 B = 127 KiB` Local-Memory-Spills L1 ins L2/HBM2 durchbrechen!
- **Fix (1 Zeile!):** `__launch_bounds__(kThreads, (STAGE && NC >= 5) ? 2 : (STAGE && NC == 4) ? 3 : 4)` (oder `2` ab `NC >= 4`) → **`248 B → 0 B` Spill bei 0 % Occupancy-Verlust**!

### Fund #29 (GPU-`experts`, `15,02 / 30,07 ms`): Alle drei `gate_up_planes_kernel<*, NE=2>` spillen **`40–72 BYTES/Thread`** mitten im inneren `K`-Loop `[gemessen im Wave-8-SM70-Cubin]`
- **Direkt aus dem Wave-8-SM70-Cubin:**
  - `gate_up_planes_kernel<IQ2_XSR (117), NE=2>`: **`frame = 72 B`**, `regs = 64`, `smem = 40.960 B`
  - `gate_up_planes_kernel<IQ1_SR  (119), NE=2>`: **`frame = 64 B`**, `regs = 64`, `smem = 12.288 B`
  - `gate_up_planes_kernel<IQ2_XXSR(116), NE=2>`: **`frame = 40 B`**, `regs = 64`, `smem = 40.960 B`
  - (`down_planes_kernel` hat dagegen überall `frame = 0 B`!)
- **Ursache ([ds4_iq_planes.cuh:223,269-271](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L269-L271)):** `gate_up_planes_kernel` hält `Code cg` (`11` Regs), `Code cu` (`11` Regs) und `Raw1 pg, pu, ng, nu` (`16` Regs) gleichzeitig lebendig innerhalb `__launch_bounds__(512, 2)` (`64` Regs max). Bei `2 × 40,96 KiB = 81,92 KiB` SMEM bleiben nur `32 KiB` L1-Cache für `1.024 × 72 B = 73,7 KiB` Spills/SM!
- **Fix (10 Zeilen):** `cg` dekodieren + `ag`-Dots rechnen, erst danach `cu` dekodieren + `au`-Dots rechnen (wie `gate_up_kernel:1178` es schon tut!) → spart 11 Live-Register → **`72/64/40 B → 0 B` Spill** bei vollen 2 Blöcken/SM + `kPreload<2>`!

### Fund #30 (GPU-SERIAL, `attn_sparse = 2,89 / 5,0 ms`): `sparse_v7/v8_fp16_ring_kernel` spillen **`128 B/Thread`** durch By-Value-`AttnCkv`-Struct + `S=16` Tail-Wave `[gemessen im Wave-8-SM70-Cubin]`
- **Direkter Vergleich im Wave-8-SM70-Cubin:**
  - `sparse_v8_fp16_kernel` (`const uint8_t* ckv`): **`frame = 0 B`**, `regs = 127`
  - `sparse_v8_fp16_ring_kernel` (`AttnCkv c`): **`frame = 128 B`**, `regs = 127`
  - `sparse_v7_fp16_kernel` (`const uint8_t* ckv`): **`frame = 0 B`**, `regs = 121`
  - `sparse_v7_fp16_ring_kernel` (`AttnCkv c`): **`frame = 128 B`**, `regs = 123`
- **Ursache:** `AttnCkv c` (`const void* ckv[16] = 128 B`) wird per Value übergeben und mit dynamischem `c.ckv[blockIdx.z]` indiziert → NVCC legt eine 128-B-Kopie im Local-Memory-Stack jedes einzelnen Threads ab (`64 KiB` Local Memory/SM gegen nur `32 KiB` L1!). **Derselbe By-Value-Struct-Bug** trifft `copy_regions_kernel` (`104 B`), `xfer_get`/`xfer_put` (`104 B`), `unpack_sel_rows` (`128 B`) und `index_score_kernel` (`128 B`)!
- **Plus in `sparse_v7/v8`:**
  1. Prod `DS4_SPARSE_V2_SPLITS=16` startet im Solo `6 × 16 = 96` Blöcke auf `80` SMs (**Tail-Wave `80 + 16` → 80 % SMs idle!**) und in 2U `12 × 16 = 192` (`160 + 32` Tail-Wave). (`TLLX_LIVE_v2_splits=12/14/20` wird in `w123` bereits getestet; optimal für Solo wäre `S=13` (`78` Blöcke = 1 Wave) bzw. `S=26` (`156` Blöcke = exact 2 blk/SM)!).
  2. `4 × __syncthreads()` je 16 KV-Rows + `e2m1_h[16]` SMEM-Bank-Konflikte + `32,9 KiB`/Split Partial-HBM2-Roundtrip (`~126–168 MB`/Runde).

### Fund #31 (GPU-SERIAL, `attn_win = 1,50 ms`): `kv_rows_kernel<32, false>` hat **`1,17 MB` SASS-Code** (9× Voltas I-Cache!) + Spills in `finish_rows` (`160 B`) & `markov_sample_pick` (`512 B`) `[gemessen im Wave-8-SM70-Cubin]`
- **Direkt aus dem Wave-8-SM70-Cubin:**
  - `kv_rows_kernel<32, false>`: **`code = 1.172.096 B` (`~73.250` SASS-Instruktionen!)**, `frame = 32 B`, `regs = 64`
  - `kv_rows_runs_kernel<32, false>`: **`code = 595.072 B`**, `frame = 32 B`, `regs = 64`
  - `kv_rows_kernel<2, true>` (aktiv mit `direct_ring=1`): `code = 88.960 B`, **`frame = 32 B`**
  - `finish_rows_kernel<2/5/32>`: **`frame = 160 B`**, `markov_sample_pick_kernel`: **`frame = 512 B`**, `hc_split`/`hc_mix_split`: **`frame = 256 B`**
- **Ursache:** `finish_vec<false, kMaxJ>` wird zweimal voll ausgerollt (`fq` + `f`) → sprengt Voltas `16–32 KB` L1- und `128 KB` L1.5-Instruction-Cache auf jedem der 80 Halb-Layer (`attn_win = 1,50 ms` = `10×` über HBM2-Physik!).

### Fund #32 (GPU-SERIAL, `route = 6,42 / 8,08 ms`): `gemv_f32_nt` nutzt nur **`48 / 80` SMs (`40 %` V100 idle!)** + `240` `__threadfence_system()`/Runde `[gemessen/Code]`
- **Beweis ([ds4_kernels.cu:1343,4976-4990](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L1343)):**
  - `ffn.gate.weight` hat `384` Zeilen; `gemv_f32_nt_kernel` rechnet `8` Zeilen/Block (`256` Threads) → nur **`48` Blöcke auf einer 80-SM-V100** (`32` SMs komplett leer!). Umstellung auf `128` Threads (`4` Zeilen/Block → **`96` Blöcke**) oder `TP2`-Sharding (`192` Zeilen/GPU à `2` Zeilen/Block → `96` Blöcke + `+75 MiB` VRAM!) sättigt alle 80 SMs.
  - `route_pair_arrive()` ruft **`3 × __threadfence_system()`** pro Halb-Layer (`240` PCIe-Flush-Fences/Runde!) auf.

### Fund #33 (`CPU-wait`-KILLER — Exakte VRAM-Rechnung aus `tensors.txt`): **`+661 MiB/GPU`** aus Dense-Weights/Reserve (+ weitere **`+467–683 MiB/GPU`** aus `#36` DSpark-Cap = **`+1,13 bis +1,34 GiB/GPU` = `+280 bis +335` permanente Trunk-Experts!!**) `[gemessen/gerechnet]`
- Aus `/data/UD-IQ1_M/maya-ds4/tensors.txt` & Live-Startup-Log (exakte Größen aller `4,42 / 4,46 GB` GPU-Weights; `embed.weight` `670,7 MiB` liegt im Host-RAM; `DS4_MARKOV_Q8` ist laut Live-Log bereits aktiv, d. h. der Markov-Head liegt schon in `Q8_0` statt `BF16`!):
  - **Wave 8 (schon aktiv im Nachtfenster):** `layers.ffn.gate.weight` `F32→BF16` (`300 → 150 MiB`, **`+150 MiB/GPU`**) + `layers.hc_attn_fn`/`hc_ffn_fn` `F32→FP16` (`150 → 75 MiB`, **`+75 MiB/GPU`**) = **`+225 MiB/GPU`**.
  - **Wave 9 obendrauf (`+436 MiB/GPU` aus Dense/Reserve):**
    1. `layers.engram.wkv.weight` (`246,1 MiB` repliziert) `TP2`-sharden → **`+123 MiB/GPU`** (`#8`).
    2. `layers.ffn.gate.weight` (`150 MiB` `BF16` repliziert) `TP2`-sharden → **`+75 MiB/GPU`**.
    3. **DSpark `mtp.*` Dense-Weights (`~490 MiB` `Q8_0`-Blöcke + `Q8_0`-Markov-Head) auf `Q4_0`/`Q4_K` quantisieren** → **`+110 MiB/GPU`** UND **`draft()` (`4,23 ms`) ~1,6× schneller** — bei **0 Bit Änderung an verifizierten Tokens** (DSpark schlägt nur vor!).
    4. `--reserve-mib 128` (statt `256 + 64 = 320 MiB`, wo heute `272 MiB` real leer stehen) → **`+128 MiB/GPU`**.
- **Effekt auf `CPU-wait` (zusammen mit `#36`):** Ein TP2-Trunk-Expert belegt im Mittel nur **`4,0 MiB/GPU`** (`3,30–4,88 MiB/GPU`). `+1,13 bis +1,34 GiB/GPU` = **`+280 bis +335` zusätzliche permanente Hot-Trunk-Experts** (`~+4,3 bis +5,0 Prozentpunkte` statische Trunk-VRAM-Abdeckung!) → drückt Solo-`wait` (`7,24 ms`) sicher auf **`0,0 ms`** und halbiert 2U-/3U-`wait` massiv!

### Fund #34 (Prefill GPU-Silizium): `set_tc_kernel` (`RM=4`) braucht **`218–234` Register** → nur **`1` Block/SM (`12,5 %` V100-Occupancy!)** `[gemessen im Wave-8-SM70-Cubin]`
- **Beweis (`ds4_iq.cu:1436,1472` + SM70-Cubin):** `set_tc_kernel<..., RM=4>` kompiliert auf `218–234` Register (`59.904 / 65.536` Regs/SM) → streng **`1` Block/SM (`8/64` Warps = `12,5 %` Occupancy)** UND schaltet über `NB = 2*sizeof(Tiles)+... <= 48 KB` Double-Buffering ab (`NB=1`, `2× __syncthreads()` pro 32-K-Step). `RM=2` halbiert die Accumulator-Register (`<= 128` Regs) → **`2×` Occupancy + `NB=2` Overlap** zwischen Dequant und WMMA!

### Fund #35 (GPU-Compiler-weit): `maya-ds4` baut als einziges CUDA-Target **OHNE `--use_fast_math`** `[Code]`
- **Beweis ([CMakeLists.txt:1192,1330,2616](file:///home/coding/projekte/voltaseek/engine/CMakeLists.txt#L1192)):** `maya` (GLM) und `maya_mmq` setzen `--use_fast_math`, `maya-ds4` nicht. Dadurch werden `expf`, `log1pf`, `sqrtf`, `rsqrtf`, `sinf`/`cosf` und `/` in `sparse_v7/v8`, `route`, `hc_msn` (Sinkhorn), `kv_rows` (RoPE) und `SiLU` als ~15–30-Instruktionen-IEEE-Software-Polynome statt Voltas 1-Takt-SFU (`MUFU.EX2`/`RSQ`/`RCP`/`SIN`/`COS`) kompiliert. Gezielte Intrinsics (`exp2f`, `__fdividef`, `__sincosf`) an den Nicht-GEMV-Stellen holen den vollen SFU-Gewinn, ohne die bit-exakten GEMV-Twin-Checks zu berühren.

---

## Runde 5 (2026-12-25): VRAM-Allokations-Lecks, Live-Prod-Telemetrie (`317` Requests) & Single-Stream-GPU-Kernel-Lücken (`#36–#41`)

### Fund #36 (`CPU-wait`-KILLER #1 — MASSIVE VRAM-FEHLALLOKATION): DSpark `99 %`-Vorrecht klaut **`1,12 GiB` auf GPU 1 + `1,12 GiB` auf GPU 0** — jeder verdrängte Trunk-Expert hat **`15–155×` mehr Hits/MiB**! `[gemessen aus tensors.txt + expert-profile.bin]`
- **Beweis ([ds4_model.cu:12736-12767](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L12736-L12767)):**
  - Ein **DSpark-Expert** (`mtp.0..2`, un-sharded auf einer einzelnen GPU) belegt **`8,98 MiB` VRAM** (`IQ2_XXS` + `Q8_0`), ein **TP2-Trunk-Expert** dagegen nur **`3,30–4,88 MiB/GPU`** (Mittel **`4,0 MiB/GPU`** — weniger als halb so groß!).
  - `place_experts` gibt DSpark blind **`c < 0.99` (`99 %`) VORRANG**, bevor Trunk ein einziges Byte bekommt:
    - **GPU 1 (Engpass, trägt Block 1 + 2):** `79 + 46 = 125` DSpark-Experts = **`1.123 MiB` (`1,10 GiB`)**!
    - **GPU 0 (trägt Block 0):** `103` Experts (`925 MiB`) + **`22` Extra-Experts (`198 MiB`)** aus der `while (!pq)`-Schleife (`ds4_model.cu:12758`), weil GPU 0 mehr Platz hat als GPU 1 — **5 davon haben `0` Hits**, und alle `22` zusammen haben nur **`476` Hits/MiB**!
  - **Exakte Gegenüberstellung aus `expert-profile.bin` (`43 × 384` Layer):**
    - Die nächsten `+150` bis `+200` Trunk-Experts, die heute im RAM liegen und `CPU-wait` erzeugen: **`74.084 – 74.496` Hits/MiB** (`+2,22 %` bis `+2,97 %` statische Trunk-VRAM-Abdeckung!).
    - DSpark `95%..99%`-Tail (`171 MiB` GPU 0, `278 MiB` GPU 1): nur **`2.801` Hits/MiB** (**26,5× schlechter!**).
    - DSpark `90%..99%`-Tail (`305 MiB` GPU 0, `467 MiB` GPU 1): nur **`3.707` Hits/MiB** (**20,1× schlechter!**).
    - DSpark `80%..99%`-Tail (`485 MiB` GPU 0, `683 MiB` GPU 1): nur **`5.143` Hits/MiB** (**14,5× schlechter!**).
    - **Wall-Time-Hebel ist sogar ~100× höher für Trunk**, weil ein DSpark-Miss nur `1` Token (`draft = 4,23 ms`) betrifft, während ein Trunk-Miss `6–16` Verify-Tokens auf dem kritischen `CPU-wait`-Pfad blockiert!
- **SOFORT-HEBEL (Zero-Code — existiert bereits in [ds4_model.cu:12357,12729](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L12357)!):**
  - `DS4_DRAFT_VRAM=69,50,23` (`90 %` DSpark): gibt **`+503 MiB` GPU 0 / `+467 MiB` GPU 1** frei → **`+115` permanente Trunk-Experts** (`+1,7 %` Trunk-Abdeckung, ~`+0,2 ms` auf `draft`).
  - `DS4_DRAFT_VRAM=49,34,15` (`80 %` DSpark, exakt balanciert `49 / 49` Experts): gibt **`+682 MiB` GPU 0 / `+683 MiB` GPU 1** frei → **`+170` permanente Trunk-Experts** (`+2,5 %` Trunk-Abdeckung)! Zusammen mit Wave 8 (`+225 MiB/GPU`) sind das **`+907 MiB/GPU` = `+225` permanente Trunk-Experts** ohne eine einzige Zeile Wave-9-Code!
- **Wave-9-Architektur-Fix:** Globaler `ms_saved / MiB`-Knapsack über Trunk + DSpark statt hartem `c < 0.99`-Vorrecht + DSpark `mtp.*` Experts von `IQ2_XXS` (`8,98 MiB`) → `IQ1_S` (`6,59 MiB`, `-27 %` VRAM, 0 Bit Änderung an verifizierten Tokens).

### Fund #37 (`CPU-wait`-KILLER #2 — LIVE-PROD-BUG): `recoded_gu = 0,0 %` & `recoded_dn < 1 %` bei **`93,1 %` (`295 / 317`)** aller Live-Requests — `NtGate` nutzt Haswell-EP-Daten statt Broadwell! `[gemessen in Prod-Log + Code]`
- **Beweis (`tllx-strata` Log + [ds4_recode_plan.hpp:220-237,350-436](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_recode_plan.hpp#L350-L436)):**
  - Startup lädt **`1.069` heißeste CPU-Experts (`4,25 GiB` RAM, `353 ms`)** in den Recode-Cache — aber in `295 von 317` realen Prod-Requests (`93,1 %`) ist `recoded_gu = 0,0 %` und `recoded_dn < 1 %`!
  - **Ursache:** `TLLX_LIVE_q4x_nt_gate=1` (Default) liest `GainTable::builtin()`, und dort steht wörtlich: *"Measured ... on 2x Xeon E5-2699 v3 (Haswell-EP ... not the maintainer's Broadwell box) ... The Broadwell box's raw IQ1_S path differs: drop in its own numbers with `MAYA_DS4_Q4X_GAIN=<file>`"*.
  - Die Haswell-Tabelle sperrt `q4x`, `q4x16` und `iq1_lut` für **alle `nt = 1..6`** (`raw < rc`) und `iq1x` für `nt = 1..2` komplett aus! Damit laufen Solo (`nt = 1..2`) und 2U (`nt = 1..4`) zu `99,9 %` un-recoded — **entweder** verschenkt Prod hier 20–35 % Broadwell-CPU-Lane-Speed, **oder** die `4,25 GiB` Recode-RAM sind toter Ballast!
- **Sofort-Check im Messfenster:** Einmal `ds4_lane_bench --gain-calibrate` auf `dl380` (Broadwell `E5-2699 v4`) ausführen → echte `MAYA_DS4_Q4X_GAIN`-CSV erzeugen (mit `--q4x-gain` testen).

### Fund #38 (`CPU-wait` & PCIe-KILLER #3 — LIVE-PROD-BEFUND): `room_cache` (`3,82 GB` VRAM, `501` Experts) wurde in Prod **`160`-mal komplett gelöscht** und je `1,2–1,7 s` über PCIe neu gestreamt! `[gemessen in Prod-Log + Code]`
- **Beweis (`tllx-strata` Log + [ds4_model.cu:19240-19290,30758](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L30758)):**
  - In `317` Live-Decode-Requests feuerte `room_cache` **`160` vollständige Rebuilds** (`1.100–1.675 ms` pro Rebuild, je `~500` Experts = `~3,82 GB` H2D über PCIe **während des laufenden Decodes**!).
  - **Ursache:** `ds4_model.cu:30758` ruft am Anfang jedes `forward_prompt()` **bedingungslos `room_shut()`** auf — selbst bei einem **1-Token- oder 50-Token-Prompt nach KV-Prefix-Reuse** (der real `< 50 MiB` Workspace braucht, nicht `1.910 MiB`!).
  - **Messbarer Schaden im Prod-Log:** Solange `room_cache` leer ist / neu füllt (`~25–30` Decode-Runden nach jedem Prefill!), steigen die CPU-Misses von `13,1 %` auf **`16,3–21,6 %`** (`verify_ms`: **`44,73 ms → 53,50 ms`, `+8,77 ms/Runde`!**) UND 3 Host-Threads sättigen gleichzeitig GPU 0s **PCIe 3.0 x8** (`~6 GB/s`) mitten im `AR2`/CPU-Lane-Traffic!
- **Wave-9-Fix:** Partielles `room_shut(need_bytes)` nach echtem Prefill-Workspace-Bedarf: Bei kurzen Agentic-Turns (`<= 512` neue Tokens) nur die obersten ~150 MiB der Arena räumen und **`~450` von `501` `room_cache`-Experts dauerhaft im VRAM behalten** → kein PCIe-Sturm, kein 25-Runden-Miss-Spike!

### Fund #39 (PURE GPU-SERIAL — `shared_experts` + DSpark): **`Q5_K` (`13/40` `shared_experts`)** fällt auf 1-Row/Warp-Kernel zurück & **ignoriert `PreQ8` (`26` Extra-Launches/Runde)** + **`q8r_mv_kernel`** ohne Double-Buffering/SMEM/WMMA `[gemessen/Code]`
- **Beweis (`tensors.txt` + [ds4_gguf.cu:753-850,2203-2245](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_gguf.cu#L2203-L2245) + [ds4_iq.cu:2843](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq.cu#L2843)):**
  - `tensors.txt`: `39` `shared_experts`-Tensoren (`13/40` Layer, `301,6 MiB`) sind **`Q5_K`**, `90` Tensoren (`27/40` Layer + `3` DSpark-Blöcke, `1.075,8 MiB`) sind **`Q8_0` (`Q8_0_R`)**.
  - **`Q5_K` (13/40 Layer):**
    1. `ds4_iq.cu:2843`: `mv_rows_kernel` existiert NUR für `kQ6_K || kQ8_0` → `Q5_K` nutzt den alten 1-Row/Warp-Kernel `mv_kernel<kQ5_K>` und ist nicht repacked (`Q5_K_R`).
    2. `ds4_gguf.cu:2204`: `m.fmt == kFmtGG` (`kQ5_K`) **prüft `pre != nullptr` gar nicht** (anders als `Q8_0`/`Q8_0_R` in Zeile 2242!) → ignoriert das von `hc_msn` & `swiglu_q8` (`DS4_DECODE_TRIM=15`) bereits berechnete `d.xq8`/`d.xd8` und startet **`26` überflüssige `q8_quant_kernel`-Launches/Runde**!
  - **`q8r_mv_kernel` (27/40 `shared_experts` + alle `3` DSpark-Blöcke):**
    1. **0 Double-Buffering:** synchroner HBM2-Load (`wa/wb`) direkt vor `__dp4a` → ~300-Takt-Stall jeden K-Step.
    2. **0 B SMEM:** jeder Warp lädt `xa/xb/xd` für alle `NC` Spalten neu aus L1/L2; plus strided `2*kb / 2*kb+1` 16-B-Loads (50 % L2-Sektor-Verschnitt).
    3. **Grobe `NC`-Templates (`1, 2, 4, 8, 16`):** Solo (`NC=3`) verschwendet `NC=4`; 2U (`NC=6`) verschwendet `NC=8`; 3U (`NC=10`) fällt auf `q8r_mv_kernel<16, 2>` mit **`94` Regs** (`Occupancy 4 → 2` Blöcke/SM). `q8_mv_tc_kernel` ist `#if __CUDA_ARCH__ >= 800`, obwohl `int8` `-128..127` exakt in Voltas 125-TFLOPS FP16-WMMA passt!

### Fund #40 (V100 SINGLE-STREAM-PHYSIK — Bestätigt aus `ds4_model.cu:2919-2923` + Live-Log): Warum `TLLX_LIVE_one_stream=2` an ist — und warum Single-Stream-Fusion auf V100 doppelt zählt `[Code/Log]`
- **Wichtige Klarstellung (kein Ghost-Chasing):** Im Live-Log steht zwar `TLLX_LIVE_shared_side=1` neben `TLLX_LIVE_one_stream=2` (sodass `shared_side` tot ist), **aber `one_stream=2` ist auf V100 bewusst gesetzt**, weil laut `ds4_model.cu:2921-2922` (`ds4_launch_probe`) ein Event-Wait auf einem zweiten V100-Stream jeden Kernel des Hauptstreams um **`5–11 µs`** verzögert!
- **Strategische Konsequenz:** Weil V100 keine billigen Side-Streams erlaubt, hat **Kernel-Fusion auf dem einen Hauptstream** (`#41`, `#39`) auf V100 doppelten Hebel: Jeder gesparte Kernel-Launch spart nicht nur HBM2-Traffic, sondern echte Volta-Command-Processor-Latenz!

### Fund #41 (GPU-EXPERTS & PURE GPU-SERIAL — Single-Stream-Fusion): `win_experts()` feuert **`160` extra `q8k_quant`-Launches/Runde** + FP32 `a.h` HBM2-Roundtrip + `draft()` extra D2D-Copy & `q8_quant` `[Code]`
- **Beweis ([ds4_gguf.cu:507-549,2469-2488](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_gguf.cu#L2469-L2488), [ds4_model.cu:25395-25408](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L25395-L25408)):**
  1. **`win_experts()` Launch #1 (`80×/Runde`):** `q8k_quant(a.x)` liest `d.x` (`T × 5120`) erneut aus HBM2, unmittelbar nachdem `hc_msn` genau dieselben `5120 = 20 × 256` Werte in Registern/SMEM berechnet hat. Fusionierter Dual-Quant (`Q8_0` für `shared` + `Q8_K` für `routed`) in `hc_msn` spart **`80` Launches/Runde** + HBM2-Traffic!
  2. **`win_experts()` Launch #3 (`80×/Runde`):** `gate_up_planes` schreibt FP32 `a.h` nach HBM2, dann liest `q8k_quant(a.h)` es komplett zurück — und quantisiert dabei mangels `plan_ptr`-Check **auch alle toten CPU-Lane-Misses (`plan_ptr[e] == 0`)**! Da `n_ff = 1024 = 4 × 256` (exakt 4 Q8_K-Superblöcke/Expert), kann eine 256-Row-CTA in `gate_up_planes` die Quantisierung direkt in SMEM machen und `int8 hq + float hd` rausschreiben → **eliminert `80` Launches/Runde + 100 % des FP32-`a.h`-HBM2-Roundtrips!**
  3. **`draft()` (`ds4_model.cu:25395-25408`):** Macht einen extra `cudaMemcpyAsync D2D` (`dl.x → e.ao`), ruft `finish(e.ao)` mit `fn.q8 = nullptr` auf und zwingt `head_share()` in einen separaten `q8_quant`-Launch vor dem `120 B` spillenden `q6r_pair_kernel<5, true>` (`#28`).

---

## Runde 6 (2026-12-25): Live-Prod-Engram-Schock (`342` Requests / ZFS), `AR2`-PCIe-Lawine, `hc_msn_wide`, Multi-Indexer & Zero-Graph-Eager-Overhead (`#42–#47`)

### Fund #42 (REAL-WORLD-PROD-MONSTER — **`mean = 7,76 ms/Runde`**, **`p90 = 9,22 ms`**, **`p95 = 13,74 ms`**, **`max = 509,55 ms`**!): **`624×` ZFS-Read-Amplification auf der `151 GiB` Engram-Datei (`recordsize=128K` + `lz4`!)** + GPU-Side `eg_joint=0` `[gemessen auf dl380]`
- **Direkt gemessen aus `342` echten Prod-Decode-Requests in `/tmp/maya-ds4-engine.log` + `zfs get rpool/docker` + `tensors.txt`:**
  - **Echte Prod-Stalls (in synthetischen Benches unsichtbar, weil der 2-GB-Cache dort warm ist!):**
    - `engram_ms/Runde` *(laut `ds4_main.cpp:3439` Summe beider GPU-Threads → realer Wall-Stall pro GPU ≈ Hälfte!)*: **`mean = 7,76 ms` (`~3,9 ms`/GPU)**, `p50 = 4,61 ms` (`~2,3 ms`/GPU), `p90 = 9,22 ms` (`~4,6 ms`/GPU), `p95 = 13,74 ms` (`~6,9 ms`/GPU), **`max = 509,55 ms` (`~255 ms`/GPU)**!
    - `eg_io_ms/Runde` *(echte Disk-Read-Dauer von Issue bis Finish)*: **`mean = 8,55 ms`**, `p50 = 6,36 ms`, `p90 = 10,40 ms`.
    - **`90,1 %` (`308 / 342`)** der Live-Requests verlieren `> 2 ms/Runde`, **`44,2 %` (`151 / 342`)** verlieren **`> 5 ms/Runde`**!
    - Miss-Rate im `DS4_ENGRAM_CACHE_MB=2048`: **`98,2 / 322,2` Rows/Runde = `30,5 %` gehen auf Disk!**
  - **Exakte ZFS-Ursache (`624×` Read-Amplification!):**
    - `tensors.txt`: `layers.1.engram.embed.weight` und `layers.14.engram.embed.weight` (`151 GiB` `Q6_K`) haben **`384.006.168` Zeilen à exakt `210 Bytes`** (`1` Q6_K-Block)!
    - `zfs get rpool/docker`: **`recordsize=128K` (`131.072 B`)**, **`compression=lz4`**, `primarycache=all`, `secondarycache=all`!
    - `131.072 / 210` = **`624×` Read-Amplification**: Jeder 210-B-Random-Read liest **128 KiB** aus ZFS, dekomprimiert 128 KiB unkomprimierbares Q6_K mit LZ4, prüft 128 KiB Checksum und flutet den ARC (`98,2 × 128 KiB = 12,6 MB/Runde` statt `20,6 KB/Runde`!).
  - **3-fach-Fix:**
    1. **ZFS-Dataset `rpool/engram`** mit `recordsize=4K`, `compression=off`, `atime=off`, `primarycache=metadata` (Datei einmalig neu schreiben!) → **`32×` weniger ZFS-I/O, 0 % LZ4-CPU, kein ARC-Thrashing!**
    2. **`DS4_ENGRAM_CACHE_MB=6144` oder `8192`** (statt `2048`): finanziert aus den `4,25 GiB` ungenutztem Q4X-RAM (`#37`) + `8,0 GiB` freiem RAM → `3–4×` größerer RAM-Cache (`30–40 Mio.` Rows).
    3. **GPU-Seite ([ds4_model.cu:34418-34436](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L34418-L34436), [ds4_kernels.cu:4750-4775](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L4750-L4775)):** `eg_joint=0` liest die `246,1 MiB` `eg_wkv`-Gewichte **2× pro Runde (`492 MiB`)** auf beiden GPUs (mit `eg_joint=1` + TP2-Sharding nur noch **`123 MiB`/Runde = `4×` weniger HBM2-Traffic!**); und `engram_gate_kernel` startet nur `12` Blöcke auf `80` SMs und liest `hk` doppelt.

### Fund #43 (PURE GPU-SERIAL — `AR2 = 3,48 ms` Solo / `5,15 ms` 2U): **`TLLX_LIVE_ar2_one` ist `0` (AUS) in Prod** — `ar2_kernel` feuert **`2.400–4.800` PCIe-Fences/Flags/Spin-Waits pro Runde** + Doppel-Read/Doppel-Rundung! `[gemessen in live_tune.env + Code]`
- **Beweis (`live_tune.env` + [ds4_kernels.cu:5722-5847,7894-7927](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L5722-L5847)):**
  - `nvidia-smi topo -m` + `lspci`: `GPU 0` (`NUMA 0`, `PCIe 3.0 x8`, `MaxPayload 256 B`) ↔ `GPU 1` (`NUMA 1`, `PCIe 3.0 x16`, `MaxPayload 256 B`) läuft über `SYS` (PCIe + QPI, Host-Mapped RAM via `near_map`).
  - Weil `TLLX_LIVE_ar2_one` in `live_tune.env` fehlt (`=0`), startet `ar2_kernel<true, kPost>` **`15` Blöcke** (Solo `T=3`) bzw. **`30` Blöcke** (2U `T=6`) **× `160` All-Reduces/Runde** = **`2.400` (Solo) / `4.800` (2U) separate `__threadfence_system()` + `2.400–4.800` PCIe-Flag-Writes + `2.400–4.800` Host-Mapped-Spin-Waits/Runde!**
  - Obendrauf liest `ar2_kernel:5737,5749` `x4[q]` **zweimal** aus HBM2 und führt `to_h4(sat4(x4[q]))` **zweimal** aus!
- **ZERO-CODE-SOFORT-HEBEL:** `TLLX_LIVE_ar2_one=1` (oder `2` / `4`) liegt bereits **fertig & bit-exakt verifiziert (`ar2_one_check`) im Binary** — drückt PCIe-Fences/Flags um **`4–15×`** und eliminiert den Doppel-Read!
- **Wave-9-Turbo in `ar2_one_kernel<true>`:** Aktuell starten die `hc_post`-Blöcke (`b >= nx`) separat, spinnen auf `sig[0..nx-1]` und lesen `x4` nach `__threadfence()` erneut aus HBM2 (`ds4_kernels.cu:5781-5791`). Inline-`hc_post4` direkt auf den Register-Summen der Exchange-Blöcke spart den kompletten `x4`-Roundtrip + `sig`-Spin!

### Fund #44 (PURE GPU-SERIAL — `hc_msn_wide_kernel`, `160×`/Runde aktiv in Prod!): **Doppel-Read + Doppel-Compute von `80 KB` `d.h` + `5.120×` IEEE-FP32-Division `v / sc` pro Token!** `[gemessen in live_tune.env + Code]`
- **Beweis (`live_tune.env` `TLLX_LIVE_hc_msn=2` + [ds4_kernels.cu:965-1135](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L965-L1135)):**
  1. Im Norm-Block (`m == a.n_mix`, Zeilen `983–1036`) liest Pass 1 alle `4 × 5120 × 4 B = 80 KB` von `h`, berechnet `v = sum_s mix[s] * h[s]`, wirft `v` weg, und Pass 2 liest alle `80 KB` **ein zweites Mal** und rechnet `r` **nochmal** (`38,4 MB` unnötiger Read + `2×` FMA/Runde), obwohl `5120` Floats (`20 KB`) locker in SMEM oder `20` Register/Thread passen!
  2. Zeilen `833` & `1034`: `q[at] = __float2int_rn(v / sc)` führt ohne `--use_fast_math` (`#35`) **`5.120` volle ~20-Takt-IEEE-Divisionen pro Token** aus statt `1× inv_sc = 127.0f / am` pro Warp + 1-Takt-Multiplikation `v * inv_sc`!
  3. Die `24` Mix-Blöcke lesen `h` (`80 KB`) `24×` getrennt aus L2 (`~920 MB` L2-Traffic/Runde) und enden in `1` Warp mit `20+` seriellen IEEE-Sinkhorn-Divisionen.

### Fund #45 (PURE GPU-SERIAL — **2U / 3U MULTI-USER INDEXER**): **`index_score_rows()` ignoriert `TLLX_LIVE_index_v7=2` (`__dp4a`) KOMPLETT** — 2U/3U läuft auf skalarem FP32 mit **`128 B/Thread` Spill**! `[gemessen + Code]`
- **Beweis (`live_tune.env` `TLLX_LIVE_index_v7=2` + [ds4_kernels.cu:6831-6850](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L6831-L6850)):**
  - Im Solo greift `index_score()` → `index_score_dp4a_v7_kernel` (Volta INT8 `__dp4a`).
  - Bei **2U & 3U** (`multi_pipe_attn=1` → `index_score_rows()`) wird `g_index_v7` **komplett umgangen** und hardcoded der alte skalare FP32-`index_score_kernel<128, kKvFp4p>` gestartet — der laut Wave-8-Cubin-Scan zusätzlich **`128 B/Thread` Local-Memory-Spill** durch by-value `KeyRows` hat (`#30`)!
  - **Wave-9-Fix:** `index_score_dp4a_v7_rows_kernel` (mit Device-Pointer statt by-value `KeyRows`) bringt 2U/3U sofort Volta-INT8-`__dp4a` + `0 B` Spill.

### Fund #46 (PURE GPU-SERIAL — `draft = 4,23 ms`): **`TLLX_LIVE_markov_dp4a` ist `0` (AUS) in Prod** — obwohl `DS4_MARKOV_Q8=1` AN ist! `[gemessen in live_tune.env + Code]`
- **Beweis (`live_tune.env` + [ds4_kernels.cu:7772-7797](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L7772-L7797) + [ds4_model.cu:3688](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L3688)):**
  - `DS4_MARKOV_Q8=1` ist im Container-Env aktiv, aber `TLLX_LIVE_markov_dp4a` fehlt in `live_tune.env` → bleibt `0`.
  - Jeder der `5` Draft-Schritte/Runde rechnet den `64.640`-Zeilen-Markov-Head pro GPU über FP32-Dequant (`markov_share_q8_kernel`) statt über Voltas **`__dp4a` (`markov_share_q8_dp4a_kernel`)**.
  - **ZERO-CODE-SOFORT-HEBEL:** `TLLX_LIVE_mk_dp4a=1` (exakter Name in `ds4_model.cu:3476`) existiert bereits fertig im Binary!

### Fund #47 (HOST-LAUNCH-OVERHEAD — **ZERO CUDA GRAPHS IN PROD!**): Prod läuft komplett **EAGER (`MAYA_DS4_GRAPHS=0`, `TLLX_LIVE_solo_eager=1`, `TLLX_LIVE_multi_graphs=0`)** — `~1.600–2.000` Einzel-Launches/Runde! `[gemessen in Env/live_tune.env + Code]`
- **Beweis (Container-Env + `live_tune.env` + [ds4_model.cu:32763,33093](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L32763)):**
  - `TLLX_LIVE_lane_pipefill=1` in `live_tune.env` ist aktuell wirkungslos, weil `MAYA_DS4_GRAPHS=0`, `MAYA_DS4_LANE_PIPE_GRAPHS=0`, `TLLX_LIVE_solo_eager=1` und `TLLX_LIVE_multi_graphs=0` **100 % aller CUDA Graphs für Solo, 2U und 3U abschalten**!
  - Jeder Decode-Schritt feuert damit `~1.600–2.000` einzelne Host-`cudaLaunchKernel`-Calls von Broadwell (`2,6–3,0 GHz`) an beide V100s. In der Live-Prod-Anatomie (`287` Solo-Requests) dauert allein die Host-Enqueue-Phase `layers_ms` **`32,23 ms` Mean (`31,80 ms` Median)**, bevor `head_wait` (`24,16 ms`) startet!
  - **Wave-9-Architektur-Ziel (Zero-Refill-CUDA-Graphs):** Statt fragiler Host-Graph-Refills (`cudaGraphExecKernelNodeSetParams`, die bei wechselndem `pos`/`seq` Re-Captures triggern) ein kleiner **Device-Side-Param-Buffer** (Indirect-Args in VRAM, 1× `cudaMemcpyAsync` vor `cudaGraphLaunch`!). Das kollabiert `~1.600` Host-Launches auf **1–2 Graph-Launches** für Solo, 2U **und** 3U (spart `~3–6 ms` GPU-Gap-Latenz `[geschätzt]`)!

---

## Runde 7 (2026-12-25): `head_share`-PCIe-Transfer, `verify()`-Doppel-Sync, `draft()`/`local_tap`/`lazy_tp`, `1280/1024`-Straggler-Steuer & Voll-Diff aller ungenutzten Live-Schalter (`#48–#52`)

### Fund #48 (PURE GPU-SERIAL — `head_share()`): Schaufelt **`1,55–4,14 MB` FP32-Logits/Runde** über PCIe+QPI + 2× `xfer` (`104 B` Spill) + extra `D2D`-`cudaMemcpy2DAsync` + extra `q8_quant`! `[Code/gerechnet]`
- **Beweis ([ds4_model.cu:31428-31488](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L31428-L31488)):**
  1. `head_rows_dev()` ruft `hc_pre_norm` **ohne** `q8_planes`-Output auf → `head_share()` feuert extra `q8_quant_planes` vor `head.weight` (`543 MiB` `Q6_K_R`, das zudem in `#28` `248 B/Thread` spillt!).
  2. Danach kopiert GPU 1 **alle `64.640` FP32-Logits pro Token** (`T × 64.640 × 4 B` = **`1,55 MB`** Solo `T=6`, **`3,10 MB`** 2U `T=12`, **`4,14 MB`** 3U `T=16`) via `xfer_put` (`104 B` Spill `#30`) in Host-RAM `G.lg_stage` → GPU 0 liest sie via `xfer_get` (`104 B` Spill) über **PCIe 3.0 x8** (`~6 GB/s`) nach `d.logits_part` → **und kopiert `d.logits_part` per `cudaMemcpy2DAsync(D2D)` nochmal nach `d.logits`!** (Bei 3U ~`1,2–1,5 ms` reine Transfer-Latenz/Runde!).
- **Wave-9-Fix (2 Stufen):**
  1. **Distributed Top-K / Partial-Verify pro GPU** (genau wie `draft()` es mit `mk_split` + `topk_share` schon tut!): jede GPU reduziert ihre `64.640` Logits lokal und tauscht nur `~4 KB` statt **`4,14 MB`** (`1.000×` weniger PCIe+QPI-Traffic!).
  2. **Schnell-Fix:** `xfer_get` direkt mit Stride `V` nach `d.logits + m0` schreiben (spart die komplette `D2D`-`cudaMemcpy2DAsync`) + FP16-Logits auf der PCIe-Leitung (`2×` weniger PCIe-Bytes).

### Fund #49 (PURE GPU-SERIAL — `verify()`-DOPPEL-SYNC): `forward()` macht `cudaStreamSynchronize`, BEVOR `sample_verify_window` überhaupt gequeued ist — beide GPUs laufen **`2×` pro Runde leer**! `[Code]`
- **Beweis ([ds4_model.cu:26188-26306,31604-31616](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L26188-L26306), [sampler.cu:601-621](file:///home/coding/projekte/voltaseek/engine/src/kernels/cuda/sampler.cu#L601-L621)):**
  1. Am Ende von `forward()` wartet **Sync #1 (`head_wait(d.st)`)** → beide V100s gehen **100 % idle**, während der Host `prof_collect`, `lane_finish`, `cache_tick` und `pen_rows` ausführt.
  2. Erst danach startet `verify()` `H2D(drafts)` + `sample_verify_window` + `D2H(h_idx)` + **Sync #2 (`cudaStreamSynchronize(hd.st)`)** → zweite Idle-Bubble, bevor `rollback()` + `seed_drafter()` starten!
- **Wave-9-Fix:** Die Draft-Tokens sind VOR `forward()` längst bekannt → `sample_verify_window` + `D2H(h_idx)` direkt am Ende von `head_rows_dev()` **vor einem einzigen `head_wait()`** einreihen → eliminiert **Sync #1 komplett** und spart **`~0,5–1,2 ms` Idle-Bubble/Runde** `[geschätzt]`.

### Fund #50 (PURE GPU-SERIAL — `draft = 4,31 ms` & `seed_drafter()`): **`TLLX_LIVE_local_tap=0`** + **`TLLX_LIVE_draft_lazy_tp=0`** + **5× `1`-SM `topk_share` & 5× PCIe-Handshake** + redundantes `79,7 MiB` `d_proj`! `[gemessen + Code]`
- **Beweis (`live_tune.env` + Live-Solo-Stats `287` Requests + [ds4_model.cu:25003-25068,25393-25488,31490-31515](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L25393-L25488)):**
  1. **`TLLX_LIVE_local_tap=0` (AUS in Prod!):** `tap()` macht auf allen `3` Target-Layern (`15360/5120 = 3`) `wait_seed(d.st)` (Cross-Stream-Event-Wait auf `d.st`!) + `D2H` nach `h_taps`, und `seed_drafter()` kopiert alle `360–960 KB` direkt per H2D über PCIe+QPI wieder auf beide GPUs zurück! **ZERO-CODE-HEBEL:** `TLLX_LIVE_local_tap=1` eliminiert PCIe-Bounce & `wait_seed` komplett!
  2. **`TLLX_LIVE_draft_lazy_tp=0` (AUS in Prod!):** `ds4_model.cu:25393` schaltet `lazy` bei `TP=2` ab, solange `draft_lazy_tp=0`! Bei real gemessenen **`48,4 %` Thinking-Acceptance (`87.464 / 180.742`)** berechnet Prod IMMER alle `5` Zeilen der `543 MiB` `head.weight` + alle `5` Markov+TopK+PCIe-Schritte, selbst wenn `conf < 0.20` schon bei Token 0 oder 2 abbrechen könnte! **ZERO-CODE-HEBEL:** `TLLX_LIVE_draft_lazy_tp=1`!
  3. **Wave-9 in `draft()` + `seed_drafter()`:**
     - `topk_share` ([ds4_kernels.cu:7799](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L7799)) startet **nur `1` einzigen Block** (`1/80` SMs = `98,75 %` GPU idle!) über `64.640` Logits × `5` Draft-Schritte × `2` GPUs (parallel 2-Stage-TopK auf `64` Blöcken ist ~`10×` schneller!).
     - `mk_run_steps` macht `5` sequentielle Cross-GPU-PCIe+QPI-Roundtrips (`topk_share` → `markov_sample_pick` (`512 B` Spill `#31`) → `markov_follow` → Host-Mapped `h_mk_embed`-Read).
     - `seed_drafter()` rechnet `d.d_proj` (`mtp.0.main_proj.weight`, **`79,7 MiB` `Q8_0`**) redundant auf **beiden** GPUs (`Q4_0`/`Q4_K` spart `+40 MiB/GPU` VRAM + `~1,8×` Speed).

### Fund #51 (PURE GPU-SERIAL — `DS4_TP_SHARES = 4,5 / 5,4` STRAGGLER-TAX): Auf **jedem der 40 Layer** wartet die `1024`-GPU am `AR2`-Barrier `25 %` auf die `1280`-GPU (`+11,1 %` Straggler-Steuer!) `[gemessen/gerechnet]`
- **Beweis (Live-Env `DS4_TP_SHARES=4,5:5,4:...` + [ds4_model.cu:11969-11978](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L11969-L11978)):**
  - Weil `n_ff = 2304 = 9 × 256` ungerade ist, bekommt eine GPU `1280` (`5/9`) und die andere `1024` (`4/9`). Da `AR2` nach **jedem der 80 Halb-Layer** eine harte Lockstep-Barriere ist, setzt immer die `1280`-GPU das Tempo (`+11,1 %` langsamer als `1152/1152`), während die `1024`-GPU am `AR2`-Spin-Wait wartet!
  - **2 konkrete Hebel:**
    1. **`shared_experts` (`s1, s3, s2`) auf den `27/40` `Q8_0`-Layern** nutzen **32er-Blöcke** (`1152 = 36 × 32` — **perfekt 50/50 teilbar!**), sind aber in `ds4_model.cu:11974` starr an die `1280/1024`-MoE-Teilung gekettet. Entkoppeln auf `1152/1152` killt die `+11,1 %` Straggler-Steuer auf `27/40` `shared_experts` sofort!
    2. **Lead-/PCIe-x8-Ausgleich:** Auf jedem Layer der `lead`-GPU (die zusätzlich `route` + `combine` + `GPU 0 PCIe x8` trägt) gezielt die `1024`-Hälfte (`4/9`) und der Nicht-Lead-GPU die `1280`-Hälfte (`5/9`) zuweisen → der freie `25 %`-Slot der `1024`-GPU schluckt die `route`/`combine`-Zusatzarbeit!

### Fund #52 (VOLLSTÄNDIGER PROD-DIFF): **6 fertige `TLLX_LIVE_*`-Schalter** liegen im Binary, sind aber in `live_tune.env` aktuell **`0` (AUS)**! `[gemessen]`
Exakter Diff zwischen [ds4_model.cu:3400-3525](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L3400-L3525) und live `/data/UD-IQ1_M/maya-ds4/slots/live_tune.env`:
1. `TLLX_LIVE_ar2_one=1|2|4` (`#43`: `4–15×` weniger AR2-PCIe-Fences/Flags)
2. `TLLX_LIVE_mk_dp4a=1` (`#46`: Volta-`__dp4a` für DSpark Q8_0 Markov-Head)
3. `TLLX_LIVE_local_tap=1` (`#50`: 0 PCIe-Bounce + kein `wait_seed` auf `d.st`)
4. `TLLX_LIVE_draft_lazy_tp=1` (`#50`: Frühabbruch im TP2-Drafter bei `conf < 0.20`)
5. `TLLX_LIVE_q8r_rows=1|2` (`ds4_gguf.cu:2115`: `Q8_0_R` Rows/Warp-Override für V100)
6. `TLLX_LIVE_head_poll_us=20|50` (`ds4_model.cu:2364`: `cudaStreamQuery`-Poll statt OS-Futex in `head_wait`) & `TLLX_LIVE_eg_early=2` (blocking reap Layer 0)
7. **`TLLX_LIVE_moe_skinny=1`** (`#56` — **REAKTIVIERT WAVE 7s `kPreload` DOUBLE-BUFFERING + `kRowsWarp=2` AUF SOLO `T=3`!!**) & `TLLX_LIVE_q6r_v5=2` (sobald `#28` den Spill in `q6r_pair_kernel<3..6>` fixt!).

---

## Runde 8 (2026-12-25): **WAVE-7-`kPreload`-DEAD-CODE-BOMBE (`#56`)**, Agent-Small-Prefill-TTFT (`#53`), Multi-Spec-Verlust (`#54`) & `sampler.cu` (`#55`)

### Fund #56 (GPU-EXPERTS BOMBSHELL — **`15,02 ms` Solo / `20,74 ms` 2U / `24,20 ms` 3U**!): **Wave 7s Double-Buffering (`kPreload = NE <= 2`) & `kRowsWarp = 2` laufen auf Solo `T=3`, 2U `T=6` und 3U `T=6/10` NIE — weil `TLLX_LIVE_moe_skinny=0` immer `NE=4` startet!!** `[Code + live_tune.env bewiesen]`
- **Beweis ([ds4_iq_planes.cuh:218-223,378-380](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L218-L223) + [ds4_gguf.cu:2472-2475](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_gguf.cu#L2472-L2475)):**
  - `ds4_iq_planes.cuh:218,223`:
    - `template <int NE> constexpr int kRowsWarp = NE <= 2 ? 2 : 1;`
    - `template <int NE> constexpr bool kPreload = NE <= 2; // Wave 7: also NE=2!`
  - `ds4_iq_planes.cuh:378-380`: `if (ne_max <= 1) NE=1; else if (ne_max <= 2) NE=2; else NE=4;`
  - `ds4_gguf.cu:2473`: `const int entries = compact ? 1 : a.T;` — wobei `compact` NUR mit **`TLLX_LIVE_moe_skinny=1`** aktiv wird!
  - **In Live-Prod steht `TLLX_LIVE_moe_skinny` NICHT in `live_tune.env` (`= 0`)!**
  - Damit ist `entries = a.T = 3` (Solo `3+3`), `6` (2U `6+6`) bzw. `6/10` (3U `6+10`) → **`launch_planes_t` ruft auf JEDEM EINZELNEN DECODE-STEP `NE = 4` auf!**
  - **Schaden von `NE = 4` (obwohl >90 % der Solo-Gruppen real `m1 - m0 == 1` haben!):**
    1. **`kPreload<4> == false`:** **0 Weight-Double-Buffering** → 300-Takt-HBM2-Stall auf jedem einzelnen Sub-Block jedes GPU-Experts (`gate_up` UND `down`)!
    2. **`kRowsWarp<4> == 1` (statt `2`):** **2× so viele Blöcke** und **2× so viele Codebook-SMEM-Loads (`Book<T>::load(tab)`)**!
    3. `q8k_quant_kernel<false, 6>` startet 25 % Dummy-Padding-Blöcke statt `q8k_quant_kernel<true>`!
- **ZERO-CODE-SOFORT-HEBEL:** **`TLLX_LIVE_moe_skinny=1`** liegt fertig im Binary (`ds4_model.cu:3415`) und schaltet im Solo sofort auf **`NE = 1`** (`kPreload=true`, `kRowsWarp=2`, `0 B` Spill, halbe CTA-Zahl, kompaktes `q8k_quant`)!
- **Wave-9-Fix (auch für 2U/3U!):** In `launch_planes_t` (oder `win_experts`) für Solo/2U/3U `NE = 2` (zusammen mit `#29` 0-Spill-Fix!) statt `NE = 4` wählen — der Loop `for (int mm = m0; mm < m1; mm += NE)` behandelt ohnehin beliebig viele Entries pro Gruppe, sodass `kPreload=true` + `kRowsWarp=2` auch für 2U/3U immer greifen! Plus in `down_planes_kernel` (`ds4_iq_planes.cuh:345`) `a.hq` (`1–1,25 KB`/Expert!) einmal pro `mm`-Step in SMEM stagen statt `32×` aus L1/L2 zu laden.
- **Verbindung zu `#28` (`TLLX_LIVE_q6r_v5=1` in Prod!):** Genau dasselbe Muster bei `q6r_v5`: Prod läuft auf `TLLX_LIVE_q6r_v5=1` (`NC=2` only!), weil `TLLX_LIVE_q6r_v5=2` (`NC=2..6`) wegen `#28` (`__launch_bounds__(kThreads, 4)` → `32–248 B` Spill!) ausgebremst war — mit dem 1-Zeilen-Fix `4 → 2` in `ds4_q6k_repack.cuh:363` wird `q6r_v5=2` für Solo `NC=3`, `draft` `NC=5` und `head`/2U `NC=6` voll nutzbar!

### Fund #53 (REAL-PROD AGENT-TTFT-KILLER — `392` LIVE-PROMPTS!): **`39 %` (`152 / 392`) aller Prod-Prompts haben `<= 64` neue Tokens (`p50 = 17`), brauchen aber `491 ms` Mean (`p90 = 959 ms`, `1`-Token-Prompt `400–2.331 ms`!)** `[gemessen auf dl380]`
- **Direkt gemessen aus `392` Live-Prod-Requests (`tllx-strata`):**
  - `<= 64` neue Tokens (`n=152`, `p50=17` tok): **`mean = 491 ms`**, `p50 = 375 ms`, `p90 = 959 ms`, `max = 2.391 ms` (`39,0 tok/s`).
  - `65..1024` neue Tokens (`n=171`, `p50=254` tok): **`mean = 1.415 ms`**, `p50 = 1.326 ms` (`181,2 tok/s`).
  - `> 1024` neue Tokens (`n=69`, `p50=2.226` tok): **`mean = 8.233 ms`**, `p50 = 3.684 ms` (`651,9 tok/s`).
- **Die 3 exakt gemessenen TTFT-Bremsen:**
  1. **`DS4_SETTLE_MS=150` ([ds4_model.cu:19752](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L19752)):** Blockierte in Prod **`256`-mal je `150–151 ms`** (`103–118` Sleep-Runden!) nach jedem Chunked Prompt (`>= 64` Tokens) → **`38,4` Sekunden reiner TTFT-Wait** für 9–15 Expert-Swaps, die während Decode ohnehin asynchron passieren!
  2. **`MAYA_DS4_SLOT_RAM_GB=2` (`136 / 392 = 35 %` Disk-Slot-Restores!):** Jeder 3. Turn liest seinen KV-Slot von Disk (`mean = 100 ms`, `p90 = 200 ms`, `max = 600 ms`), obwohl `8 GiB` RAM frei sind (+ `4,25 GiB` ungenutzter Q4X-RAM `#37`)!
  3. **`DS4_SESSION_SWAP_MS=40`:** Blockiert vor dem Request weitere **`40 ms`** (`burst ... in 40.2 ms`).
- **ZERO-CODE-SOFORT-HEBEL:** `DS4_SETTLE_MS=0` (oder `25`) + `MAYA_DS4_SLOT_RAM_GB=6` spart **`150–600 ms` TTFT auf fast jedem Agent-Turn!**

### Fund #54 (MULTI-USER `2U/3U` SPECULATIVE-DECODE-ANALYSE): Bei normalen `T=1.0`-Requests (`sampled > 0`) wirft `verify_multi` wegen Point-Mass-Argmax (`draft_multi`) Akzeptanz weg + Multi-Planner kappt **`60–65 %` der berechneten Drafts**! `[gemessen in multi_stats + Code]`
- **Beweis (`ds4: multi_stats` aus Live-Prod + [ds4_main.cpp:391,4195](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_main.cpp#L391)):**
  - Während `sampled=0` (Greedy) in 2U/3U `96–98 %` Accept erreicht, fallen `sampled > 0` (`temperature = 1.0`) Requests auf **`36,6–59,5 %` Accept** ab, weil `draft_multi` **nie** aus `q(d)` sampelt (`verify_multi` nimmt immer Point-Mass `q = 1` am Argmax → Akzeptanz nur `p(argmax)` statt `min(1, p(d)/q(d))` wie im Solo!).
  - Gleichzeitig wirft der Multi-Planner wegen hohem `CPU-wait` **60–65 % der bereits berechneten DSpark-Drafts weg** (z. B. `predicted=505 → offered=198` trotz `81,3 %` Accept; `predicted=135 → offered=47`)!
- **Doppel-Hebel (Wave 9):**
  1. `sample_draft` (`q`-Verteilung wie Solo!) auch für `draft_multi` / `verify_multi` freischalten → **`+15–25 %` mehr akzeptierte Tokens/Runde bei `T=1.0` in 2U/3U** `[geschätzt]`.
  2. Sobald `#33 + #36` (`+1,1–1,3 GiB/GPU` VRAM) `CPU-wait` senkt, gibt der Planner automatisch wieder `4–5` statt `2` Drafts/User frei → **doppelter Multiplikator auf 2U/3U tok/s!**

### Fund #55 (PURE GPU-SERIAL — `sampler.cu:273-425`): **`sampler_kernel`** auf V100: SMEM-Atomic-Kollisionen (`129.280` `atomicAdd`s), `20× __syncthreads()` Hillis-Steele, `O(nc²)` Rank-Sort, `1`-Thread-FP64-`exp()` & nur `6/80` SMs! `[Code]`
- **Beweis ([sampler.cu:270-425](file:///home/coding/projekte/voltaseek/engine/src/kernels/cuda/sampler.cu#L270-L425)):**
  - Nur `rows = 6` Blöcke auf `80` SMs (`92,5 %` GPU idle!).
  - `129.280` `atomicAdd`s auf `coarse[2048]` (99 % der Logits kollidieren auf ~30–50 Bins → schwere SMEM-Atomic-Serialisierung!), `20× __syncthreads()` im 10-Step Hillis-Steele-Scan (statt 2 Warp-Shuffles), 2× voller HBM2-Read der `3,1–8,3 MB` Logits, `O(nc²)` Rank-Sort (`nc <= 1024`) und `threadIdx.x == 0` rechnet `128×` seriell `exp(double)` (~40 Takte/Op auf V100).
  - **Fix (Wave 9):** Zusammen mit `#48` (Distributed Top-K pro GPU) 2-Stage-Parallel-TopK auf `64` Blöcken/Token (FP32 `exp2f` oder Warp-paralleles FP64-Softmax) → eliminiert `~0,4–0,8 ms` Sampler-Latenz + `4,14 MB` Logits-PCIe-Transfer!

---

## Runde 9 (2026-12-25): `L20–29` `IQ2_S` Un-Repacked (`25 %` aller `down`-Layer!), Active Prod Indexer `dp4a_v7`, Flagship `v8_fp16_attention` & Hidden Broadwell AVX2 Switches (`#57–#60`)

### Fund #57 (GPU-EXPERTS & CPU-LANE — `25 %` ALLER TRUNK-`down`-MATRIZEN!): Layers `20–29` (`10 / 40` Layer!) sind `down = IQ2_S` (`82 B`/Block — das größte Format!) und haben **ZERO Planar-Repack (`kIQ2_SR` fehlt komplett!)** `[gemessen in tensors.txt + Code]`
- **Exakte 40-Layer-Aufschlüsselung aus `/data/UD-IQ1_M/maya-ds4/tensors.txt`:**
  - `L0–4` (`5` Layer): `gate/up = IQ1_S`, `down = IQ1_S` (planar)
  - `L5–19` (`15` Layer): `gate/up = IQ1_S`, `down = IQ2_XXS` (planar)
  - **`L20–29` (`10` Layer = `25 %` des gesamten Trunks!):** `gate/up = IQ2_XXS` (planar), **`down = IQ2_S` (NICHT PLANAR!)**
  - `L30–37` (`8` Layer): `gate/up = IQ2_XXS`, `down = IQ2_XS` (planar)
  - `L38–39` (`2` Layer): `gate/up = IQ2_XS`, `down = IQ2_XS` (planar)
- **Beweis ([ds4_iq_planes.cuh:386-388](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_planes.cuh#L386-L388), Live-Log `down of 30`):**
  - `ds4_iq_repack.hpp` / `ds4_iq_planes.cuh` unterstützen nur `kIQ1_SR`, `kIQ2_XXSR`, `kIQ2_XSR` — **`kIQ2_SR` existiert nicht!**
  - Alle `10` Layer `L20–29` `down` (ausgerechnet das schwerste `82 B`-Format, `64 %` größer als `IQ1_S`!) fallen damit auf den alten un-repacked `down_kernel<kIQ2_S>` mit gestreuten 82-Byte-Block-Loads statt koaleszierter 16-Byte-Planes zurück!
  - **Plus auf der CPU-Lane ([ds4_iq_cpu.cpp:3580-3585](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_cpu.cpp#L3580-L3585)):** `MAYA_DS4_IQ2_SELECTIVE=1` (aktiv in Prod!) lässt `fast_down` nur für `IQ2_XXS` & `IQ2_XS` zu — `IQ2_S` (`L20–29`) fällt auf der CPU-Lane komplett aus `fast_down` raus!
- **Wave-9-Fix:** `kIQ2_SR` in `ds4_iq_repack.hpp` + `Book<kIQ2_SR>` in `ds4_iq_planes.cuh` ergänzen → `40 / 40` Trunk-`down`-Layer laufen koalesziert in Planes (zusammen mit `#56` `NE=2` + `kPreload=true`)!

### Fund #58 (PURE GPU-SERIAL — AKTIVER PROD-INDEXER `index_score_dp4a_v7_kernel`!): **`2×` redundante Key-Dekodierung** + `pair_lut` SMEM-Bank-Konflikte + `ldexpf` IEEE-Software-Call + divergenter 4-B-Scale-Load! `[Code]`
- **Beweis ([ds4_kernels.cu:2373-2485](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L2373-L2485), aktiv via `TLLX_LIVE_index_v7=2`):**
  1. **2× Key-Decode + SMEM-Bank-Konflikte:** Die äußere Schleife `for (int hb = 0; hb < 32; hb += 16)` läuft **zweimal** und dekodiert in **beiden** Durchgängen alle `128` E2M1-Nibbles jedes Keys erneut über `64` zufällige 16-Bit-`pair_lut[256]`-SMEM-Lookups (4–8-way SMEM-Bank-Konflikte!).
     - **Fix:** (a) `pair_lut` komplett ersetzen durch 4-Instruktionen-Register-Only **`__byte_perm` (`PRMT`)** (wie `e2m1_x8` in `ds4_gguf.cu:583` → **0 SMEM-Lookups, 0 Bank-Konflikte!**), (b) Schleife drehen (`for (int b = 0; b < 4; ++b)` außen, `#pragma unroll 1`, `float acc[32]` + `int32_t k_i32[8]` ≈ `~64` Regs) → **jeder Key nur 1× statt 2× dekodiert!**
  2. **`ldexpf(1.0f, 5 - e)` (Zeilen `2415, 2421`):** ~25-Takt-IEEE-Library-Call ohne `--use_fast_math` (`#35`) statt 1-Takt-Bit-Shift `__int_as_float((132 - e) << 23)`.
  3. **Divergenter 4-B-Scale-Load (`Zeile 2434`):** `if (col == 0) keys_raw[row][16] = src[16]` lässt `15/16` Threads (`93,75 %`) auf jeder Key-Zeile für einen einzelnen 4-Byte-Read divergieren.

### Fund #59 (PURE GPU-SERIAL — FLAGSHIP `v8_fp16_attention` / `sparse_v2=5`!): `expf` statt 1-Takt-`exp2f` auf `10.240` Tiles/Runde + `e2m1_h[16]` SMEM-Bank-Sturm + `16` tote Register (`c2, c3`) im `Ring`-Pfad! `[Code]`
- **Beweis ([ds4_sparse_v2.cuh:1262-1552](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_sparse_v2.cuh#L1262-L1552)):**
  1. **IEEE-`expf` statt 1-Takt-Volta-SFU `exp2f` (`Zeilen 1515, 1520`):** Läuft auf **jedem 16-Row-KV-Tile** (~`10.240` Tiles/Runde!) ohne `--use_fast_math`. Durch einmaliges `qf[hh] *= 1.44269504f` im Prolog (`Zeile 1349`) lassen sich beide `expf(...)` mit **0 Extra-Instruktionen** durch 1-Takt-`exp2f(...)` (`MUFU.EX2`) ersetzen! Plus `ldexpf(1.0f, 12 - e)` (`Zeile 1346`) → `__int_as_float((139 - e) << 23)`.
  2. **`e2m1_h[16]` SMEM-Bank-Konflikt-Sturm (`Zeile 1471`):** Auf **80–90 % aller KV-Rows** (komprimierte FP4-Rows!) macht jeder Thread `32` zufällige 16-Bit-Loads in nur `16` Einträge (`8` SMEM-Bänke → bis zu 16-way Bank-Konflikte!) + `16× __halves2half2`. Ersetzen durch `uint32_t pair_h2[256]` (1 Load = 2 Nibbles = 1 `__half2`, 2× weniger Loads & 4× weniger Konflikte) oder register-only `PRMT`.
  3. **`16` komplett tote Register in `sparse_v8_fp16_ring_kernel` (`Zeilen 1263, 1281-1288`):** Mit `TLLX_LIVE_direct_ring=1` (`W = RingWin`) ist `cur.kind == 1` (BF16 window) **compile-time unmöglich** — trotzdem reservieren `V8Raw cur, nxt` `16` tote 32-Bit-Register (`c2, c3` × 2) bei einem Kernel, der auf `127 / 128` Registern hängt (`#30`)! `template <bool kRing>` auf `V8Raw` + `if constexpr (!kRing)` gibt sofort `16` Register frei (und erlaubt z. B. `Qh`-Fragment-Caching statt Reload auf jedem Tile!).

### Fund #60 (CPU-LANE BROADWELL — VERSTECKTE LIVE-SCHALTER IN `ds4_iq_cpu.cpp`): `4` fertige Broadwell-AVX2-Kernel-Schalter liegen im Binary, sind in `live_tune.env` aber nicht aktiviert (`iq2_fast2`, `iq2_one`, `iq1_fast8`, `iq1_one`)! `[Code + live_tune.env]`
- **Beweis ([ds4_iq_cpu.cpp:91-130,3550-3609](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_cpu.cpp#L91-L130)):**
  - `tllx_live_poll()` in `ds4_iq_cpu.cpp` liest `11` CPU-Lane-Live-Schalter aus `live_tune.env`: `iq1_fast`, `iq1_pf`, `iq1x_pf`, `iq1_fast8`, `iq2_fast2`, `iq1_one`, `iq2_one`, `iq1x_direct`, `iq1x_pair`, `q8k_fast`, `rows_few`.
  - In Live-Prod sind nur `q8k_fast=1` und `rows_few=1` gesetzt (plus `MAYA_DS4_IQ1_PF=1`, `MAYA_DS4_IQ2_FAST=1`, `MAYA_DS4_IQ2_SELECTIVE=1` im Env) — **`TLLX_LIVE_iq2_fast2=1`** (`fast_down2` AVX2+F16C, bit-exakt verifiziert durch `iq_cpu_iq2_fast2_ok`!), **`TLLX_LIVE_iq2_one=1`** (`xxs_one` für `nt=1` `IQ2_XXS`, der häufigste Solo-Fall!), **`TLLX_LIVE_iq1_one=1`** und **`TLLX_LIVE_iq1_fast8=1`** sind in Prod **alle aus** und lassen sich zero-code mit `ds4_lane_bench` auf Broadwell A/B-testen!

---

## Runde 10 (2026-12-25): Kritischer Wave-8-Prefill-Regression-Catch (`DS4_ROUTER_BF16=2`), `123,87 GB` `0 kB` Huge Pages auf Broadwell, fehlendes `DS4_ACT_COPY` + Cross-NUMA-Stall in `cpu_experts_iq`, Engram `32`-Thread-`pread`-Sturm & `3U`-`Q6_K_R`-Klippe (`#61–#65`)

### Fund #61 (KRITISCHER WAVE-8-REGRESSION-CATCH + PREFILL-HEBEL): **`DS4_ROUTER_BF16=2` schaltet `TLLX_LIVE_pp_router_blas=1` lautlos AUS!** Plus `DS4_W4_LANE_MEMBER=0` routet Prefill über PCIe x8 statt x16 (`1,70×` langsamer)! `[Code + live dl380]`
- **Wave-8-Regression-Beweis ([ds4_model.cu:5991-6013](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L5991-L6013), [ds4_model.cu:27556-27564](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L27556-L27564), `/root/claude24/w123-wave8-261225.sh`):**
  - Das vorbereitete Wave-8-Fenster bootet mit **`DS4_ROUTER_BF16=2`** (`-157 MB` VRAM/GPU) und nutzt in `BASE_W7` **`TLLX_LIVE_pp_router_blas=1`**.
  - `gate()` rundet bei `DS4_ROUTER_BF16=2` alle `F32`-Router-Weights nach `BF16` in **`l.gate_w.h`** und lässt **`l.gate_w.f == nullptr`**!
  - In `chunk_layer` (`ds4_model.cu:27556`) steht jedoch:
    `if (pp_router_blas && c.blas != nullptr && l.gate_w.f != nullptr && T >= 64)`
  - **Folge:** Auf **allen `40 / 40` Layern** ist `l.gate_w.f == nullptr` → `TLLX_LIVE_pp_router_blas=1` greift in Wave 8 **NIE** und fällt still auf `gemv_f32_rows_kernel<uint16_t>` ([ds4_kernels.cu:1461](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_kernels.cu#L1461), `kGemvT=8`, `34,2 GFLOP`/Layer × `40` = `1,37 TFLOP` pro `8704`-Token-Chunk!) zurück!
  - **Wave-9-Fix (5 Zeilen):** Bei `l.gate_w.h != nullptr` die winzige `3,9 MB` `gate_w.h` in Scratch nach FP16 konvertieren + `cublasGemmEx(CUDA_R_16F, CUBLAS_COMPUTE_32F)` (**`125 TFLOPS` Volta Tensor Cores** — `8×` schneller als selbst Wave-7-FP32-`cublasSgemm`!).
- **Zweiter Prefill-Fund (`dl380` Live-Log + `nvidia-smi topo -m`):**
  - Live-Messung auf `dl380`: **`GPU 0` = PCIe Gen3 `x8` (`5,69 GB/s`, NUMA 0)**, **`GPU 1` = PCIe Gen3 `x16` (`9,68 GB/s`, NUMA 1 — `1,70×` schneller!)**.
  - Live-Log zeigt `lane_member=0` (`DS4_W4_LANE_MEMBER=0`, Default!) → der gesamte Prefill-CPU-Lane-Verkehr läuft über die **`5,69 GB/s`-x8-Karte** statt über **`GPU 1` (`9,68 GB/s`)**! Zero-Code-Hebel: **`DS4_W4_LANE_MEMBER=1`**.
  - Zusätzlich sind in Live-Prod `DS4_ATTN_W16=0` (dequantisiert `wq_b`/`wo_a`/`wo_b` pro Attention-Slab neu!), `DS4_INDEX_W16=0`, `DS4_AR_SLAB2=0`, `DS4_W4_LANE_EARLY=0` und `DS4_FLOW_COPY_DMA=0` (3× DDR4-Kopie pro gestreamtem CPU-Experten; und [ds4_model.cu:10035](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L10035) sperrt Direct-DMA aktuell bei `l.nm == 2`).

### Fund #62 (`CPU-wait` / BROADWELL-TLB-BOMBE): **`123,87 GB` CPU-Lane-Experten (`tmpfs`) + `11,67 GB` Anon/Engram-Cache laufen zu `100,0 %` auf `4 KB`-Pages (`ShmemPmdMapped = 0 kB`, `AnonHugePages = 0 kB`)!** `[gemessen live auf dl380]`
- **Live-Beweis aus `/proc/3270060/smaps_rollup` + `mount` auf `dl380` (`2× Xeon E5-2680 v4`):**
  - `tmpfs` `/var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data` (`123,87 GB` `RssShmem` = alle `13.994` CPU-Lane-Experten!) ist **ohne `huge=...`-Option** gemountet → **`ShmemPmdMapped: 0 kB`**, **`AnonHugePages: 0 kB`**, **`FilePmdMapped: 0 kB`**!
  - **Exakte Broadwell-EP-Rechnung `[gerechnet]`:**
    - `123,87 GB` in `4 KB`-Pages = **`32,47 Millionen` PTEs = `247 MB` Page Tables** (`7,1×` größer als der gesamte `35 MB` L3-Cache einer E5-2680-v4-CPU!).
    - L2 STLB (`1.536` Einträge) deckt mit `4 KB`-Pages nur **`6,0 MB`** ab — **kleiner als EIN EINZIGER CPU-Experte (`~8,6 MB`)!**
    - Jeder CPU-Experte triggert `~2.200` 4-Level-Page-Walks (mit PTE-L3-Miss auf DDR4!); genauso jeder zufällige 210-B-Engram-Cache-Lookup in `RssAnon` (`2–7 GB` Hash-Table auf `4 KB`-Pages)!
- **Zero-Code-Fix (Mount/Config):** `tmpfs`-Volume `tllx_ds4_1214_ram_h` mit **`huge=within_size`** (oder `huge=advise` + `MAYA_DS4_ARENA_THP=1`) mounten + im Code gezielt `madvise(MADV_HUGEPAGE)` auf `EgRowCache` → Page Tables schrumpfen **`512×`** (`247 MB → 0,48 MB`), STLB-Reach steigt **`512×`** (`6 MB → 3,0 GB`!), `0` Compaction-Stalls während Decode weil `DS4_COPY_MODE=reuse` das `tmpfs` einmalig beim Boot füllt! `[geschätzt: -5 bis -15 % cpu_lane_ms + niedrigere Engram-Cache-Latenz]`

### Fund #63 (`CPU-wait` — `cpu_experts_iq` IN `ds4_model.cu:17473-17777`): **Fehlendes `DS4_ACT_COPY` (`2,7×`-Xeon-Fix fehlt im IQ-Pfad!) + unnötiger Cross-NUMA-Barrier `fc[j].gu` + `c_xhd`-FP32-Roundtrip + `xq` nur auf NUMA 0!** `[Code]`
- **Beweis 1 (Fehlender Stack-Copy `DS4_ACT_COPY` in `cpu_experts_iq` vs `cpu_experts_mx`):**
  - In `cpu_experts_mx` ([ds4_model.cu:17266-17278](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L17266-L17278)) dokumentiert der Autor exakt auf einem **2-Socket-Xeon**: Lesen von `hq` direkt in-place über 40 Down-Jobs direkt nach dem Schreiben durch beide Sockets dauerte **`200+ µs` pro Down-Job statt `15 µs`** mit Stack-Copy (`0,67 ms → 0,25 ms` pro Call = **`2,7×` schneller!**).
  - Im **tatsächlich aktiven Prod-Pfad `cpu_experts_iq`** ([ds4_model.cu:17640-17656](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L17640-L17656) + [ds4_iq_cpu.cpp:3593](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_iq_cpu.cpp#L3593)) **fehlt dieser Stack-Copy komplett!** Alle `38` Threads auf beiden Broadwell-Sockets lesen `hp[i]` (`FF = 2048` → `8` Q8_K-Blöcke = nur **`2.336 B`**!) direkt aus dem auf NUMA 0 liegenden `aq` (`c_xh`) — maximaler QPI-MESI-Snoop-Sturm auf allen 19 NUMA-1-Threads!
- **Beweis 2 (Unnötiger Cross-NUMA-Barrier + `c_xhd`-Roundtrip, [ds4_model.cu:17748-17768](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L17748-L17768)):**
  - Selbst mit aktivem `MAYA_DS4_NUMA_HQ=1` (`writers = 2`), wo Node `X` **nur seine eigene Hälfte** (`1024` Rows = `4 × 256` `Q8_K`-Blöcke!) quantisiert, wartet `flow_until(fc[j].gu, NH * gu_b.bands(j))` (`Zeile 17751`) auf **BEIDE NUMA-Sockets** statt nur auf Node `X`'s lokale Bänder!
  - Da `FFh = 1024` ein exaktes Vielfaches von `256` (`Q8_K`) ist, lässt sich `step1` (`iq_cpu_quant`) bei `256`-aligned Bändern **direkt in `step0` fusen** (wie `cpu_experts_mx:17253`) → eliminiert `8 KB` `c_xhd`-Roundtrip, `ne × 2` `HQ`-Tickets und den zweiten Spin-Barrier `fc[j].q`!
- **Beweis 3 (`xq_n` nur auf `X == 0`, [ds4_model.cu:17722-17740](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_model.cu#L17722-L17740)):** Alle 19 Threads auf NUMA 1 verbrennen `xq_n` No-Op-Tickets, blockieren dann im `flow_until(xq_flag[...], 1)` auf NUMA 0 und lesen `x_act` für jeden Gate/Up-Job über QPI statt NUMA-lokal (`NUMA-Mirror` von `x_act` pro Node!).
- **Wave-9-Fix:** Stack-Copy (`abuf`, `2.336 B`/Token!) in `cpu_experts_iq::step2` (10 Zeilen!) + per-Node `fc[j].gu[X]` / inline `Q8_K`-Quant in `step0` + NUMA-lokaler `x_act`-Mirror → greift **direkt auf `CPU-wait` (`+7,24 / +13,57 / +36,47 ms`!)**!

### Fund #64 (`ENGRAM I/O` — `ds4_engram_io.hpp:272-520`): **`32` Pthread-Wakeups + `75–210` unsortierte blocking `pread()`s pro Decode-Runde statt `1` `io_uring_submit()`-Batch!** `[Code + live dl380]`
- **Beweis ([ds4_engram_io.hpp:252,272-310](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_engram_io.hpp#L272-L310)):**
  - `submit_zones()` (Radix-Sort + Offset-Coalescing, `Zeile 300`) greift **erst ab `b.reads.size() >= 4096`** (`Zeile 303`, nur großer Prefill!).
  - Auf **jeder einzelnen Decode-Runde** (`75–210` Misses/Runde in Prod) pusht `EgReader::submit()` (`Zeile 272`) einzelne unsortierte `210 B`-Jobs unter globalem `std::mutex mu_` + `std::deque<Job>` + `cv_.notify_all()` an **`32` schlafende OS-Threads (`DS4_ENGRAM_THREADS=32`)**, die einzeln blockierende `pread()`-Syscalls ausführen (kein `O_DIRECT` auf Linux — `direct` in `Zeile 252` ist `#ifdef _WIN32`!) und anschließend beim Cache-Insert einzeln den globalen `eg_cache_mu` locken!
- **Wave-9-Fix (zusammen mit `#42` `rpool/engram` `recordsize=4K`):** `EgReader` auf Linux mit `io_uring` (1 einzelner `io_uring_submit()`-Syscall für alle `75–210` Misses pro Runde, 0 Pthread-Wakeups, 0 `mu_`/`cv_`-Contention, Kernel/NVMe-Queue-Reordering + 1 Bulk-Insert in den Flat-Hash-Cache)!

### Fund #65 (PURE GPU-SERIAL — `3U 6+10` / `NC > 6` DENSE-GEMV-KLIPPE IN `Q6_K_R`!): **`q6r_qb8_kernel` (`wq_b`, #1 größtes Dense GEMV!) schaltet ab `NC > 8` SMEM-Staging UND Loop-Unroll/Prefetch AUS; `wq_a/wo_a/wo_b/head` fallen ab `NC = 7..10` aus `STAGE` + `q6r_pair_kernel`!** `[Code + tensors.txt]`
- **Beweis ([ds4_q6k_repack.cuh:276-327,564-623](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.cuh#L276-L327), [ds4_q6k_repack.hpp:68-106](file:///home/coding/projekte/voltaseek/engine/src/ds4/ds4_q6k_repack.hpp#L68-L106)):**
  1. **`q6r_qb8_kernel` (`wq_b` `16384×1280`, `3,79 ms` Solo / `5,19 ms` 2U / `6,34 ms` 3U):** `static_assert(!STAGE || (NC >= 2 && NC <= 8))` (`Zeile 284`) sperrt SMEM-Staging für **`NC = 9..16`** (`3U 6+10` = `NC=10`!), obwohl `10 × 40 × 36 B = 14,4 KB` (selbst `NC=16` nur `23,0 KB`!) locker in `48 KB` SMEM passen! Gleichzeitig deaktiviert `#pragma unroll (NC <= 8 ? 5 : 1)` (`Zeile 301`) das Unrolling — damit entfällt das implizite ptxas-Weight-Prefetching und `q6r_load` stallt direkt vor `q6r_dec` auf jedem Step! Zudem blockiert `odd[NC]` permanent `NC` Extra-Register, obwohl `odd` erst in `step 3..4` lebt.
  2. **`stage_entries(nc)` & `can_pair` (`ds4_q6k_repack.hpp:69,102`):** Für `K = 5120` (`wq_a`, `wkv`, `head`, `nsb = 160`) fällt `can_stage` bereits ab **`NC = 7`** raus (`nc * 128 < nc * 160`, obwohl `8 × 160 × 36 B = 46 KB` problemlos in Voltas `96 KB` SMEM passen!). Ab **`NC = 9..16`** (`3U NC=10`!) fallen `wq_a`, `wo_a`, `wo_b`, `head` komplett aus `STAGE` UND `q6r_pair_kernel` (`R=2`) raus und laufen auf unstaged `R=1` `q6r_kernel<10, 1, false, true, false>`!
- **Wave-9-Fix:** (a) `q6r_qb8_kernel` `STAGE` bis `NC <= 16` + explizites `cur/nxt` Weight-Double-Buffering ab `NC > 8`, (b) `stage_entries(7..8)` für `K=5120` auf `nc * 160` (mit `iq_max_shared`) und `q6r_pair_kernel` (nach `#28` `4 → 2` Fix!) bis `NC = 10` (oder 2-Pass `6 + 4`) → schließt die gesamte `3U`-Dense-GEMV-Klippe!








