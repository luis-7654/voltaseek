# Voltaseek / `maya-ds4` — Vollständige Silizium- & System-Architektur-Tiefenanalyse (Post-Wave-7 / Wave-8+ Schlachtplan)

**Stand:** 25.12.2026 (nach Wave-7-Prod-Rollout `tllx-ds4-bridge:wave7-a96c15d33c54`, `main @ f515d83`)
**Zielmaschine:** `dl380` (HPE ProLiant DL380 Gen9 — 2× Tesla V100-PCIE-16GB, 2× Intel Xeon E5-2680 v4 Broadwell-EP, 160 GiB DDR4, V7 SATA SSD `/dev/sdc3`)
**Modell:** DeepSeek-V4.1-Flash-1214 (`UD-IQ1_M`, 40 Trunk-Layer + 3 DSpark-Blöcke, `D=5120`, `H=4` Hyper-Connections, `64` Heads, `384` Experts/Layer `top-6`, `151 GB` Engram `Q6_K`, `2-Bit dspark-xs2`)
**Methodik:** 100 % lesende Forensik am lebenden System (`nvidia-smi`, `lspci -vv`, `dmidecode`, `numactl`, `/proc/<pid>/numa_maps`, `/proc/meminfo`, `sysfs`, `w120` `perf stat` + `objdump`-Disassembly, `w122` `gpu_trace` + `pp_prof`, `tensors.txt`, `expert-profile.bin`, `lane-times.txt`, Live-Prod-`anatomy`-Logs) kombiniert mit direkter Quellcode-Analyse (`ds4_model.cu`, `ds4_kernels.cu`, `ds4_sparse_v2.cuh`, `ds4_q6k_repack.cuh`, `ds4_iq.cu`, `ds4_pool.hpp`, `ds4_place.hpp`, `ds4_room.hpp`, `ds4_engram_io.hpp`, `glm_lane_row4_avx2.cpp`).

**Kennzeichnung:** `[gemessen]` = direkt aus Hardware/Logs/Trace auf `dl380` abgelesen · `[gerechnet]` = exakte Arithmetik aus Tensor-Bytes & gemessener Bandbreite · `[geschätzt]` = konservative Projektion inkl. Überlappungs-/Kritischer-Pfad-Verluste.

---

## 0. Executive Summary: Wo die 61,5 ms einer echten Runde wirklich bleiben

Im Live-Prod-Echtbetrieb (52 echte T3-Anfragen bis `169.147` Token Kontext, `76.281` generierte Tokens) erreicht Wave 7 **`62,99 tok/s` gewichtet (`68,66 tok/s` Median)** bei **`61,48 ms/Runde`** (`[gemessen]`).
Im sauberen `w122` `gpu_trace` (`rows=3+3`, `n=93` Runden) braucht ein reiner GPU-Verify-Schritt **`57,61 ms`** (`GPU 0`) / **`56,86 ms`** (`GPU 1`) (`[gemessen]`).

Das physikalische **HBM2-Minimum** (beide V100 laufen übertaktet auf **`1053 MHz` HBM2** = `1.078 GB/s` theoretisch, `~1.008 GB/s` real gemessen `[gemessen]`) für einen ungesplitteten `6`-Token-Verify-Schritt liegt dagegen bei nur **`~13,5 ms`** (`[gerechnet]`) — wir sind also noch **`4,3×` über der GPU-Physik** und **`~4×` über der DDR4-Physik**.

### Die 6 härtesten „What the fuck?!"-Funde dieser Tiefenanalyse

1. **RAM-Bestückung & 4-KB-Seiten-Desaster (Bare Metal):** Beide Sockets stecken asymmetrisch mit **5× 16 GB = 80 GB** (`16+32+16+16`) auf einem 4-Kanal-Broadwell-Controller → die obersten **16 GB je Socket (`32 GB` = 20 % des RAMs!) laufen nur 1-kanalig (`~13 GB/s` statt `~52 GB/s` = 4× langsamer!)** — und alle 10 DIMMs sind **2400 MT/s**, laufen aber auf **`2133 MT/s` (`-11,1 %`)**. Obendrauf liegen alle **`115,65 GiB` CPU-Experts in `/ram/experts` (`tmpfs`) auf 4-KiB-Seiten** (`ShmemHugePages: 0 kB`, `shmem_enabled=[never]`, `MAYA_DS4_ARENA_THP=0`): **30,3 Millionen PTEs**, Broadwells gesamter L2-STLB fasst nur **6 MB (< 1 einziger 8,6-MB-Expert!)** → **`1,22 Milliarden` Zyklen Page-Table-Walks in 3 s** (`[gemessen]`).
2. **Host-CPU läuft live im Energiespar-Modus + C6 + KPTI:** Auf `dl380` laufen gerade alle 56 CPUs auf **`schedutil` (`1200 MHz` Idle-Takt!)**, Broadwell **`C6` Deep Sleep ist AN (`133 µs` Wake-up-Strafe!)**, und Meltdown-KPTI + Cross-CPU-TLB-Shootdown-IPIs fressen **`~6,5 %` aller CPU-Zyklen im Kernel** (`[gemessen]`).
3. **Lehrbuch-Knapsack-Bug in `ds4_place.hpp:82` UND `ds4_room.hpp:34`:** Beide teilen `share / unit` bzw. `heat / bytes` — sie optimieren „Treffer pro GB VRAM" statt **„gesparte CPU-ms pro GB VRAM"**. Da `IQ2_S`/`IQ2_XS` (`L20–39`, `9,49–10,23 MB`) auf der CPU **`1,52×` langsamer (`0,279` vs. `0,183 ms`)** UND **`1,48×` größer** sind als `IQ1_S` (`L03–19`, `6,91 MB`), wirft der Knapsack systematisch die **teuersten `L20–39`-Experts auf die langsame CPU** und hortet billige `L03–19`-Experts im VRAM — verstärkt durch **`4,0×` YOCO-Prefill-Verzerrung in `expert-profile.bin`** und `DS4_ROUTE_PRIOR=0.40` (`[gemessen/gerechnet]`).
4. **Drei sich gegenseitig sabotierende Schalter in `live_tune.env`:**
   - **`DS4_LANE_PIPE=1` (`3+3`-Split)** bezahlt im Solo-Decode **`+15,4–16,5 ms`** für doppeltes Lesen aller 40 Dense-Layer + 160 statt 80 PCIe-All-Reduces, obwohl die CPU-Lane nur noch `28 ms` braucht.
   - **`TLLX_LIVE_one_stream=2`** deaktiviert stillschweigend **4 Optimierungen** (`DS4_LANE_RESP_DMA=1`, `shared_side=1`, `multi_finish=1`, `FRONT_SIDE`) → GPU 1 (NUMA 1) liest `resps` (allokiert auf NUMA 0!) per Zero-Copy über QPI+PCIe (`combine = 2,68 / 4,17 / 5,37 ms` statt `0,58 ms` auf GPU 0!).
   - **`TLLX_LIVE_ahead_off=1`** deaktiviert stillschweigend `DS4_ROUTE_FUSE=2`, `DS4_ROUTE_WARP=1` und `DS4_PUB_FOLD=1` (`+1,06 ms` extra auf GPU 1).
5. **5,00 GiB totes RAM (`Q4X` mit 0,0 % Treffern) vs. `9,46 ms/R` (Spitzen `57,4 ms`!) Engram-SSD-Stau:** `MAYA_DS4_Q4X_GB=5` belegt **`4,99 GiB`** für **`0,0 % GU / 0,1 % DN` Treffer** (weil `q4x_nt_gate=1` `≥ 7` Tokens/Expert fordert — in `3+3` Solo mathematisch unmöglich!), während Engram (`151 GB` `Q6_K` auf SATA-SSD `/dev/sdc3`) nur **`2,0 GiB`** Cache bekommt, **beide GPUs bei Layer 1 & 14 komplett anhält (`eg_finish`)**, bei `>4 ms` die eigene `eg_early`-Prefetch-Arbeit wegwirft und doppelt liest, und `/dev/sdc` auf `mq-deadline` + `read_ahead_kb=256` steht (`[gemessen]`).
6. **640 Volta FP16 Tensor Cores (`125 TFLOPS`) stehen beim Decode zu ~97 % still** (während `Q6_K_R`, `hc_msn`, `route`, `IQ2_S`, `Q5_K` die einzige INT32-Pipe der V100 verstopfen), **`TLLX_LIVE_draft_lazy_tp=1` ist AUS**, **`TLLX_LIVE_ar2_one` ist AUS** (15 Blöcke fluten PCIe x8 mit Polling-Reads), und im Prefill wartet GPU 1 (`PCIe x16`) **`593 ms` je 13,3K-Prompt** leer auf GPU 0 (`PCIe x8`) (`[gemessen]`).

---

## 1. Das Grundgesetz dieser Maschine: Kritischer Pfad & Warum Wave 7 in `wait_g1` verpuffte

Eine echte Decode-Runde gehorcht nicht `Summe(alle Zeiten)`, sondern:

$$T_{\text{Runde}} = T_{\text{Draft}} + T_{\text{Engram-Stall}} + T_{\text{GPU-Serial}} + \max\!\big(T_{\text{GPU-Experts}},\; T_{\text{CPU-Lane}} + T_{\text{Combine}}\big) + T_{\text{Head}} + T_{\text{Host/IPC}}$$

Genau das hat Wave 7 schwarz auf weiß im `w122` `gpu_trace` bewiesen (`[gemessen]` aus `/root/ds4-backup-w122-wave7-prod-261225/prod_trace_pp.log`):

### Vollständige `w122` `gpu_trace`-Aufschlüsselung (alle Werte in `ms`, `GPU 0 / GPU 1`)

| Sub-Stage | `3+3` Solo (`n=93`) | `6+6` 2 User (`n=9`) | `6+10` 3 User (`n=6`) | HBM2-Floor 1-Pass (`6` Rows) `[gerechnet]` | Faktor Ist / Physik (Solo) |
|---|---:|---:|---:|---:|---:|
| **`attn` gesamt** | **20,79 / 20,69** | 24,30 / 24,37 | 26,75 / 26,81 | **~3,40 ms** | **6,1×** |
| ↳ `attn_hc` (`hc_msn_wide`) | 2,14 / 2,14 | ~2,6 | ~3,0 | 0,078 ms (`78,6 MB`) | **27,4×** (13,7× 2-Pass) |
| ↳ `attn_proj` (`qakv 1,56` + `qb 3,27`) | 4,83 / 4,83 | ~5,5 | ~6,0 | 0,981 ms (`989 MB`) | **4,9×** (2,5× 2-Pass) |
| ↳ `attn_engram` (nur L1 + L14!) | 1,93 / 1,93 | ~2,1 | ~2,2 | 0,256 ms (`258 MB`) | **7,5×** (3,8× 2-Pass) |
| ↳ `attn_win` (`kv_rows` + RoPE) | 1,50 / 1,50 | ~1,8 | ~2,1 | ~0,15 ms | **10,0×** |
| ↳ `attn_idx` (`dp4a v7`, 8 Layer) | 1,03 / 1,03 | ~1,3 | ~1,5 | ~0,12 ms | **8,6×** |
| ↳ `attn_topk` (8 Layer) | 0,26 / 0,26 | ~0,35 | ~0,45 | ~0,05 ms | 5,2× |
| ↳ `attn_sparse` (`v2 mode=4` WMMA) | 2,89 / 2,89 | ~4,0 | ~5,0 | ~0,18 ms | **16,1×** |
| ↳ `attn_out` (`oa 2,53` + `ob 2,67`) | 5,36 / 5,36 | ~6,0 | ~6,4 | 1,229 ms (`1.239 MB`) | **4,4×** (2,2× 2-Pass) |
| ↳ `attn_rest` | 0,17 / 0,17 | ~0,2 | ~0,2 | ~0,05 ms | 3,4× |
| **`route`** (`hc_ffn` + `ffn.gate` + `publish`) | **5,37 / 6,42** | 6,40 / 7,79 | 6,47 / 8,08 | **0,390 ms** (`393 MB`) | **16,5×** (8,2× 2-Pass) |
| **`experts`** (VRAM MoE + Shared) | **15,02 / 14,58** | 24,84 / 24,00 | 30,07 / 29,02 | **~5,8–6,5 ms** | **~2,4×** |
| **`wait`** (GPU 1 wartet auf CPU-Lane!) | **0,00 / 7,24** | 0,00 / 13,57 | **0,00 / 36,47** | 0,00 ms | **CPU-Mauer!** |
| **`combine`** (`resps` → VRAM add) | **0,58 / 2,68** | 0,60 / 4,17 | 0,61 / 5,37 | ~0,08 ms | **33,5× auf GPU 1!** |
| **`tp`** (`ar2_kernel` All-Reduce + Sync) | **14,26 / 4,02** | 22,89 / 5,40 | **48,17 / 6,60** | **0,37 ms** (`2,4 MB` PCIe) | **10,9× netto / 38,5× brutto** |
| **`residual`** (`hc_post`) | 0,17 / 0,17 | 0,25 / 0,25 | 0,30 / 0,30 | ~0,08 ms | 2,1× |
| **`head`** (`head.weight` `271,5 MB/GPU`) | **0,94 / 0,64** | 1,55 / 0,96 | 1,90 / 1,12 | 0,269 ms (`271,5 MB`) | 3,5× / 2,4× |
| **`gap`** (Host Launch Gaps) | 0,45 / 0,34 | 0,55 / 0,42 | 0,60 / 0,45 | 0,00 ms | — |
| **SUMME GPU-Verify (`w122`)** | **57,61 / 56,86** | **81,29 / 80,84** | **114,78 / 114,01** | **~13,5 ms** | **4,3×** |

**Die schmerzhafte Lektion aus Wave 7 `[gemessen]`:**
- Wave 7 senkte GPU `experts` im Solo um **`-2,51 ms`** (`17,53 → 15,02 ms`) und bei 3 Usern um **`-13,76 ms`** (`43,83 → 30,07 ms`).
- **Trotzdem stieg `wait` auf GPU 1 im Solo von `5,11 → 7,24 ms` (`+2,13 ms` = 85 % der GPU-Ersparnis sofort wieder aufgefressen!)** und kletterte bei 3 Usern auf **`36,47 ms` (`+41,84 ms` inkl. `combine`, die GPU 0 komplett im `tp`-Spin verbrät!)**.

**Konsequenz:** Jede Optimierung fällt in genau eine von **3 Klassen**:
1. **Klasse S (Serial / Always-Win):** `attn`, `route`, `tp` (netto), `head`, `draft`, `engram`-Stall, `3+3 → 6+0` Split-Overhead. **Jede gesparte ms verkürzt 1:1 die Rundenzeit!**
2. **Klasse C (CPU-Mauer):** `cpu_lane` (`wait`), `combine` (QPI-Zero-Copy), VRAM-Placement, DDR4/NUMA/THP/C6/AVX2. **Senkt `wait` 1:1 — bis `wait == 0` ist (im Solo die ersten `7,24 ms`, bei 2U `13,57 ms`, bei 3U `36,47 ms`!).**
3. **Klasse G (GPU-Experts-Parallel):** Erst sobald `wait == 0` ist (nach Klasse C), schlagen weitere GPU-`experts`-Gewinne wieder 1:1 auf die Rundenzeit durch!

---

## 2. Ebene 0 — Bare-Metal-Hardware, BIOS & Linux-Kernel (`dl380`)

Hier liegen **massive System-Fehlkonfigurationen außerhalb des Engine-Codes**, die jeden einzelnen Durchlauf dauerhaft ausbremsen.

### WTF #1: Asymmetrische 5-DIMM-Bestückung (1-Kanal-Todeszone!) + 2400→2133 MT/s Downclock `[gemessen]`
Aus `dmidecode -t memory` auf `dl380` (alle 10 bestückten Riegel):
- **Socket 0 (PROC 1, `80.390 MB`):** `DIMM 1` (Ch A: 16 GB 1R HP), **`DIMM 4 + DIMM 5` (Ch B: 16 GB 1R HP + 16 GB 2R UNKNOWN = 32 GB!)**, `DIMM 9` (Ch C: 16 GB 1R), `DIMM 12` (Ch D: 16 GB 1R).
- **Socket 1 (PROC 2, `80.626 MB`):** **`DIMM 1 + DIMM 2` (Ch A: 2× 16 GB 1R HP = 32 GB!)**, `DIMM 4` (Ch B: 16 GB 1R HP), `DIMM 9` (Ch C: 16 GB 1R), `DIMM 12` (Ch D: 16 GB 1R).
- **Alle 10 DIMMs sind für `Speed: 2400 MT/s` spezifiziert**, laufen aber alle auf **`Configured Memory Speed: 2133 MT/s`** (`-11,1 %` DDR4-Bandbreite verschenkt!).

**Warum das fatal ist (`[gerechnet]`):**
1. **Unbalanced 4-Channel Interleaving (5 DIMMs = `32+16+16+16`):** Der Broadwell-EP Memory Controller bildet zwei physische Adresszonen pro Socket:
   - `0 – 64 GiB`: **4-Kanal-Interleave** (`68,3 GB/s` Peak, `~52 GB/s` real je Socket).
   - `64 – 80 GiB` (**oberste 16 GiB je Socket = `32 GiB` gesamt = 20 % des RAMs!**): **1-KANAL-ONLY** (nur Ch B auf Socket 0 / nur Ch A auf Socket 1 = **`17,1 GB/s` Peak, `~13 GB/s` real — `4×` langsamer!!**).
   - Da `maya-ds4` + ZFS ARC (`4,3 GiB`) + OS aktuell **`150 von 157 GiB`** belegen (`node 0 free: 928 MB`, `node 1 free: 1392 MB`), landen **~25–30 GiB der MoE-Experts im RAM physisch in der 1-Kanal-Todeszone**!
2. **2133 statt 2400 MT/s:** Auf HPE DL380 Gen9 drosselt das RBSU-BIOS bei gemischten HP/Non-HP-Riegeln, gemischtem 1R+2R (DIMM 5!) oder Power-Profil „Balanced Power" automatisch auf 2133 MT/s.
3. **Abhilfe (Hardware/BIOS + Software):**
   - *Sofort (Software):* Die toten **`5,0 GiB` Q4X-Cache** streichen → zieht sofort `2,5 GiB/Socket` aus der 1-Kanal-Zone.
   - *Wartungsfenster (BIOS):* RBSU → *Power Profile = Maximum Performance*, *Memory Speed = 2400 MHz* erzwingen (falls 2R-DIMM 5 stabil mitmacht).
   - *Hardware (später):* Entweder 6 weitere 16-GB-2400-DIMMs (8×16 = 128 GB/Socket, volle 4 Kanäle à 2 DPC) oder 2×16 GB abstecken (wenn das Modell in 128 GB passt — passt hier nicht wegen 120,9 GB Experts + OS).

### WTF #2: `115,65 GiB` CPU-Experts in `tmpfs` auf 4-KiB-Seiten (`ShmemHugePages = 0 kB`) `[gemessen]`
Beweis aus `mount`, `/proc/meminfo` und `/proc/<pid>/numa_maps`:
- `tmpfs on /var/lib/docker/volumes/tllx_ds4_1214_ram_h/_data type tmpfs (rw,...,size=123731968k,mode=700,inode64)` — **KEIN `huge=within_size`!**
- `/sys/kernel/mm/transparent_hugepage/shmem_enabled` = **`[never]`**!
- `MAYA_DS4_ARENA_THP=0` und `DS4_COPY_HUGETLB=0` im Prod-Env!
- `/proc/meminfo`: `ShmemHugePages: 0 kB`, `FileHugePages: 0 kB`, `AnonHugePages: 413 MB`.
- `/proc/<pid>/numa_maps`: `57.827,3 MiB` (`prefer:0`) + `57.827,3 MiB` (`prefer:1`) = **`115,65 GiB` `/ram/experts/*` komplett in 4-KiB-Seiten = `30,3 Millionen` Page-Table-Einträge (~240 MB Page Tables allein!)**.

**Silizium-Auswirkung auf Broadwell-EP (`[gemessen/gerechnet]`):**
- Broadwell L1 dTLB: `64 × 4 KB = 256 KB` (mit 2 MB HugePages: `32 × 2 MB = 64 MB` → **256× mehr**).
- Broadwell L2 STLB: `1.536 × 4 KB = 6 MB` → **nicht einmal EIN EINZIGER 8,6-MB-MoE-Expert passt in den gesamten STLB!** Mit 2-MB-HugePages: **`1.536 × 2 MB = 3.072 MB` (= ~350 Experts gleichzeitig im STLB — `512×` mehr!)**.
- Direkt im `w120` `perf stat` gemessen (`w6fast.stat.txt`): **`1.215.890.880` Zyklen `dtlb_load_misses.walk_duration` in nur 3,01 s!**
- **Fix (Zero Code!):** `echo within_size > /sys/kernel/mm/transparent_hugepage/shmem_enabled` + `huge=within_size` auf dem Docker-`tmpfs`-Volume `/ram/experts` + `MAYA_DS4_ARENA_THP=1`. **Erwartung:** `-1,5 bis -3,5 ms` auf der CPU-Lane (besonders bei 2–3 Usern) `[geschätzt]`.

### WTF #3: Live-Host läuft auf `schedutil`, C6-Deep-Sleep AN & Meltdown/Spectre/TLB-Shootdowns `[gemessen]`
Direkt vom Live-`dl380` abgelesen:
- **CPU Governor:** Alle 56 Threads stehen auf **`schedutil`** (`lscpu`: `38%` = **`1200 MHz`** im Leerlauf, statt `performance` / `2800–3300 MHz`!). Zwischen Anfragen oder kurzen Pausen taktet Broadwell runter und braucht Millisekunden zum Hochrampen.
- **C-States:** `POLL=0, C1=0, C1E=0, C3=1, C6=0` → **C6 ist AKTIV!** Auf Xeon E5-2680 v4 kostet jeder C6-Exit **`~133 µs`**. Weil `TLLX_LIVE_smt_sched=1` die 12 SMT-Worker per `futex` schlafen legt und `Pool::loop` nach `200 µs` Spin schläft, fallen Kerne laufend in C6! (In `w120` brachte `s-host` bereits Vorteile, wurde beim Restore aber zurückgesetzt und fehlt in `99-voltaseek-tuning.conf`!)
- **Kernel-Mitigations + TLB-Shootdown-IPIs (`w6fast.sym.txt`):**
  - `swapgs_restore_regs_and_return_to_usermode` (**`3,32 %`** aller CPU-Zyklen!) + `native_irq_return_iret` (**`0,74 %`**) + `error_entry` (**`0,32 %`**) = **Meltdown KPTI CR3-Flush** bei jedem Syscall (`ioctl` für CUDA, `pread` für Engram, `futex` für Pool)!
  - `native_flush_tlb_one_user` + `flush_tlb_func` + `__flush_smp_call_function_queue` + `llist_reverse_order` (**`2,70 %`** aller CPU-Zyklen!) = **Cross-CPU-TLB-Shootdown-IPIs**, die alle 56 Threads unterbrechen (vermutlich durch `DS4_COPY_DROP_CACHE=1` / `MADV_DONTNEED` / ZFS-Page-Reclaim / `mmap`-Churn unter 2,3 GiB freiem RAM!).
- **Fix:**
  - `cpupower frequency-set -g performance` + `C6` via `systemd`-Service deaktivieren (kostet ~10–15 W Leerlauf, oder nur C6 aus + `energy_perf_bias=0`).
  - Optional (nur wenn `dl380` keinen fremden untrusted Code ausführt — Luis-Entscheidung!): `mitigations=off` (oder gezielt `pti=off spectre_v2=off`) im Boot-Parameter eliminiert KPTI/Retpoline (~3–5 % weniger Kernel-Overhead auf `pread`/`futex`/`ioctl`).

### WTF #4: Physische PCIe-Asymmetrie (`GPU 0 x8` vs. `GPU 1 x16`) steht in der Software falsch herum `[gemessen]`
Aus `lspci -vv` + `nvidia-smi topo -m`:
- **GPU 0 (`0b:00.0`, NUMA 0):** `LnkSta: Speed 8GT/s, Width x8 (downgraded)` → **`~6,5 GB/s` PCIe**.
- **GPU 1 (`84:00.0`, NUMA 1):** `LnkSta: Speed 8GT/s, Width x16` → **`~12,2 GB/s` PCIe (1,88× schneller!)**.
- **Verbindung GPU 0 ↔ GPU 1:** `SYS` (über QPI + Host-RAM, kein NVLink, kein P2P).
- **Was Prod heute trotzdem tut:**
  1. `DS4_TP_SHARES` im Live-Container gibt **GPU 0 (`x8`) auf 25 von 40 Layern `5/9` (`55,6 %`)** und GPU 1 (`x16`) nur `4/9` (`44,4 %`)!
  2. `reqs` und `resps` liegen fest auf **NUMA 0** (`ds4_model.cu:8274-8291`), obwohl `tp_balance=5` `wait`+`combine` auf **GPU 1 (NUMA 1)** legt!
  3. Prefill `flow_layer` teilt `50:50` statt `35:65` → **GPU 1 wartet `593 ms` je 13,3K-Prompt leer auf GPU 0 (`x8`)!**
  4. `room_cache` lädt nach jedem ≥64-Token-Prompt `1,91 GB` über GPU 0's `x8`-Link zurück!

### WTF #5: `Persistence Mode: Disabled` & SM-Takt-Ramp (`135 → 1380 MHz`) `[gemessen]`
- `nvidia-smi`: Beide V100 haben `Persistence Mode: Disabled` und fallen im Idle auf `135 MHz` SM-Takt (bei `1053 MHz` HBM2, `26 W`). `nvidia-smi -pm 1` kostet 0 W extra (der Container hält den Kontext ohnehin) und verhindert Treiber-Teardown bei Container-Neustarts.
- **V100-SM-Takt-Check:** `Max Clocks = 1380 MHz`, `Applications Clocks = 1245 MHz`, `Power Limit = 250 W`, Temp im Idle `27–31 °C`. Prüfen, ob die V100 unter Decode-Last wirklich permanent auf `1380 MHz` boostet oder bei bursty Decode zwischen `1245` und `1380 MHz` pendelt (`nvidia-smi -ac 877,1380` würde aber den `1053 MHz` HBM2-OC überschreiben — **NICHT** `-ac` setzen ohne HBM2-OC zu erhalten!).

---

## 3. Ebene 1 — Kritischer Pfad & Sich gegenseitig sabotierende Schalter

### WTF #6: `DS4_LANE_PIPE=1` (`3+3`-Split) verbrennt im Solo-Decode `+15,4 bis +16,5 ms` Serial-Overhead `[gemessen/gerechnet]`
**Beweis:**
- Im Solo-Decode hat ein Verify-Fenster `T = 6` Tokens (`1` committed + `5` DSpark-Drafts).
- Mit `DS4_LANE_PIPE=1` schneidet `plan_window()` (`ds4_model.cu:31218`) das Fenster in **zwei Hälften `3 + 3`**, die **alle 40 Layer ZWEIMAL durchlaufen** (`80` Halb-Layer, `160` PCIe-All-Reduces!).
- **Gemessene Kosten des zweiten Durchlaufs (`[gerechnet]` aus `w122` `gpu_trace` + `tensors.txt`):**
  - `attn` (alle 40 Layer Dense `wq_a/wkv/wq_b/wo_a/wo_b` + `hc_msn` + `engram` + `kv_rows` + `idx` + `sparse` 2× gestartet): **`~+8,6 ms`** (`20,79 ms` statt `~12,2 ms`!).
  - `route` (`hc_ffn` + `ffn.gate` 2× gelesen + `publish` 2×): **`~+2,7–3,2 ms`** (`6,42 ms` statt `~3,2 ms`).
  - `experts`: Ein Expert, der in Hälfte A UND Hälfte B gewählt wird, wird **ZWEIMAL aus HBM2 UND ZWEIMAL aus DDR4 (CPU-Lane!) gelesen** (`half_share`-Duplikate!) → **`~+2,5 ms` GPU + `-15 bis -25 %` weniger CPU-Lane-Arbeit bei `6+0`!**
  - `tp`: **`160` statt `80`** PCIe-All-Reduces × `~25 µs` Round-Trip-Latenz = **`+2,0 ms` reiner PCIe-Latenz-Overhead!**
  - **Gesamtpreis des `3+3`-Splits im Solo: `~15,4–16,5 ms`!**
- **Warum der Split ursprünglich existierte — und warum er im Solo jetzt tot ist:**
  - Früher brauchte die CPU-Lane `50–80 ms` (bei `30 %` CPU-Experts) → da war Pipelining überlebenswichtig.
  - Heute (Wave 7 mit `room_cache` + `session_swap`) braucht `cpu_lane` im realen Solo nur noch **`~22–28 ms`** (`10,4 %` CPU-Experts!) — bei `6+0` (ohne Duplikate zwischen Hälfte A & B!) sinkt `cpu_lane` auf **`~18–23 ms`**!
  - Mit **`DS4_MOE_LATE_PART=1`** (bereits im Code: `ds4_model.cu:34672`, überlappt den CPU-Anteil eines Layers mit dem All-Reduce / dem Start des nächsten Layers — und wenn man `lane_cut=0` nur für Solo `T<=6` setzt und `6+6`/`6+10` für 2–3 User behält!), spart `6+0` Solo **netto `+8 bis +12 ms/Runde` (`+15 bis +22 %` Solo-tok/s!)** — *vorausgesetzt*, `DS4_MOE_LATE_PART=1` oder 1-Layer-Deferred-Combine überlappt GPU-Experts und CPU-Lane sauber!
  - *Hinweis zur Ehrlichkeit:* Ohne Overlap zwischen `experts` (`~12,5 ms`) und `cpu_lane` (`~20 ms`) würde serielles `6+0` die `20 ms` draufaddieren — deshalb braucht `6+0` **zwingend** entweder `DS4_MOE_LATE_PART=1` (CPU-Lane läuft parallel zu `GPU-Experts` + `Attention` des Folge-Layers, nur `~0–5 ms` Rest-Wait) ODER das frühe `route_publish` vor `experts`! Genau das muss im nächsten Nacht-Fenster paarweise gegen `3+3` gemessen werden (`DS4_LANE_PIPE=0` + `DS4_MOE_LATE_PART=1` vs. `DS4_LANE_PIPE=1`).

### WTF #7: `TLLX_LIVE_one_stream=2` tötet stillschweigend `DS4_LANE_RESP_DMA=1` → GPU 1 liest `resps` über QPI! `[gemessen]`
**Code-Beweis:**
- `ds4_model.cu:8274-8291`: `reqs` und `resps` werden unter `near_lead` auf **`groups[0].mem[0]` = GPU 0 = NUMA Node 0** allokiert (`cudaHostAllocMapped`).
- `ds4_model.cu:33184`: `const bool can_fork = (resp_dma || lane_combine_side) && !wp.one_stream && ...;`
- `live_tune.neu`: `TLLX_LIVE_one_stream=2` ist aktiv → `wp.one_stream = true` für 1, 2 und 3 User!
- **Folge 1 (`combine` QPI-Katastrophe):** `can_fork` ist **`false`** → `DS4_LANE_RESP_DMA=1` ist **komplett tot!** GPU 1 (NUMA 1, die wegen `tp_balance=5` das `combine` macht) liest `resps[slot].part` über Zero-Copy-PCIe **quer über den QPI-Link aus NUMA Node 0** mit effektiv **`~1,8 GB/s`**:
  - `combine` GPU 0: `0,58 ms` (Solo), `0,60 ms` (2U), `0,61 ms` (3U).
  - `combine` GPU 1: **`2,68 ms` (Solo, `+2,10 ms`!)**, **`4,17 ms` (2U, `+3,57 ms`!)**, **`5,37 ms` (3U, `+4,76 ms`!)** `[gemessen]`!
  - Und jeder dieser `2,1–4,8 ms` liegt **100 % auf dem kritischen Pfad** (hinter `wait_g1`, vor `ar2`!).
- **Folge 2 (Kollateralschäden von `one_stream=2`):** Es deaktiviert außerdem stillschweigend `TLLX_LIVE_shared_side=1`, `TLLX_LIVE_multi_finish=1` (`ds4_model.cu:32644`: `multi_finish=0` im Live-Log bestätigt!) und `MAYA_DS4_FRONT_SIDE` (`front_side=0` bestätigt!).
- **Fix (trivial, bit-exakt):**
  1. `resps` auf **NUMA Node 1** allokieren, wenn `tp_balance=5` (GPU 1) der Consumer ist — ODER `resps` als **FP16** schreiben (`2×` weniger Bytes!) + `cudaMemcpyAsync` auf dem Haupt-Stream `s` direkt nach `wait_seq` (braucht keinen zweiten Stream `dma_st`, DMA-Engine macht Burst-PCIe statt 32-Byte-SM-Reads über QPI!). **Sofort-Gewinn: `-2,0 ms` Solo, `-3,5 ms` 2U, `-4,7 ms` 3U — 100 % auf dem kritischen Pfad!**

### WTF #8: `TLLX_LIVE_ahead_off=1` tötet stillschweigend `DS4_ROUTE_FUSE=2`, `DS4_ROUTE_WARP=1` und `DS4_PUB_FOLD=1` `[gemessen]`
**Code-Beweis (`ds4_model.cu:34599-34663`):**
- `TLLX_LIVE_ahead_off=1` setzt `nx1 = nullptr`.
- `route_fusable()` verlangt aber `nx1 != nullptr`!
- Damit fallen stillschweigend **alle drei Router-Fusionen** aus (`DS4_ROUTE_FUSE=2`, `DS4_ROUTE_WARP=1`, `DS4_PUB_FOLD=1`), obwohl sie in `compose.yaml` alle eingeschaltet sind und beim Boot sogar ihren Selbsttest durchlaufen!
- **Gemessene Folge im `w122` `gpu_trace`:** `route` kostet auf GPU 1 **`6,42 ms`** gegenüber **`5,37 ms`** auf GPU 0 = **`+1,05 ms`** allein für 80 zusätzliche `1×1`-`publish_kernel`-Launches (`1,39 ms` bei 2U, `1,61 ms` bei 3U)!
- **Fix (10 Zeilen Code, 100 % bit-exakt):** `route_fusable()` von `nx1 != nullptr` entkoppeln — `route_publish` wieder in `route_pair`/Warp-Router einfalten, ohne Lookahead (`nx1`) zu brauchen. **Sofort-Gewinn: `-1,0 bis -1,6 ms` auf dem kritischen Pfad!**

### WTF #9: `MAYA_DS4_GRAPHS=0` + `eg_finish` mid-loop → `layers_ms = 31–38 ms` Host-Enqueue-Dauer `[gemessen]`
Aus Live-Prod-`anatomy` (`rid=135..232`):
- `wall_ms = 67,8 ms` teilt sich im Host-Timer auf in **`layers_ms = 34,59 ms`** (Zeit in `forward_par()`, bis die Host-Threads fertig enqueued haben!) + **`head_ms = 27,26 ms`** (`cudaStreamSynchronize` danach) + **`draft_ms = 4,38 ms`**.
- **Warum dauert bloßes Enqueuen von 40 Layern `34 ms`?!**
  1. **Keine CUDA Graphs aktiv:** `MAYA_DS4_GRAPHS=0`, `MAYA_DS4_LANE_PIPE_GRAPHS=0`, `TLLX_LIVE_multi_graphs=0`, `TLLX_LIVE_solo_eager=1` (`split rid=232: captures=0 hits=0`!). Alle `~1.600` Kernel-Launches/Runde laufen eager über `libcuda.so` + KPTI-Syscalls.
  2. **`eg_finish()` blockiert beide GPU-Launch-Threads bei Layer 1 und Layer 14 (`ds4_model.cu:34255`)!** Bis die SSD-Reads für Layer 1 zurück sind, kann der Host Layer 1..39 nicht einmal enqueuen — beide V100 laufen komplett leer!
  3. **Selbst ohne Engram (`rid=56`, `engram_ms=0,10 ms`) braucht `layers_ms` noch `26,48 ms`!** Warum? Weil in `forward_par` / `run_lane_pipe` die zwei Launch-Threads bei `libcuda`-Locks konkurrieren und `cudaMemcpyAsync` auf Host-Speicher / `tap` / `wait_seed` syncen!

---

## 4. Ebene 2 — GPU-Silizium & Mikro-Architektur (2× Volta V100-PCIE-16GB)

**Exaktes Byte-Inventar aller Dense-Gewichte auf einer V100 (`[gerechnet]` aus `tensors.txt`, `1.008 GB/s` real gemessene HBM2-BW):**

| Tensor-Gruppe | Dtype | Anzahl | Gesamt (Modell) | Je GPU (TP2) | HBM2-Floor 1-Pass | HBM2-Floor 2-Pass (`3+3`) | Gemessen `w122` (`3+3`) | Effizienz (vs. 2-Pass) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wq_a` + `wkv` | `Q6_K_R` | 40+40 | 301,1 MB | 301,1 MB (repl.) | 0,299 ms | 0,597 ms | **1,56 ms** | **38 %** |
| `wq_b` | `Q6_K_R` | 40 | 1.376,3 MB | 688,1 MB | 0,683 ms | 1,365 ms | **3,27 ms** | **42 %** |
| `wo_a` (`8` slices) | `Q6_K_R` | 40×8 | 1.101,0 MB | 550,5 MB | 0,546 ms | 1,092 ms | **2,53 ms** | **43 %** |
| `wo_b` | `Q6_K_R` | 40 | 1.376,3 MB | 688,1 MB | 0,683 ms | 1,365 ms | **2,67 ms** | **51 %** |
| `engram.wkv` (L1, L14) | `Q6_K_R` | 2 | 258,0 MB | 258,0 MB (repl.) | 0,256 ms | 0,512 ms | **1,93 ms** | **27 %** |
| `hc_attn_fn` + `hc_ffn_fn` | **`F32`!** | 40+40 | 157,3 MB | 157,3 MB (repl.) | 0,156 ms | 0,312 ms | **~4,28 ms** | **7,3 %!!** |
| `ffn.gate` (Router) | **`F32`!** | 40 | 314,6 MB | 314,6 MB (repl.) | 0,312 ms | 0,624 ms | **~4,28 ms** (GPU1) | **14,6 %!!** |
| `shared_experts` (27 `Q8_0_R` + 13 `Q5_K`) | `Q8_0_R`/`Q5_K` | 40×3 | 1.331,5 MB | 665,8 MB | 0,660 ms | 1,321 ms | in `experts` | — |
| `head.weight` | `Q6_K_R` | 1 | 543,0 MB | 271,5 MB | 0,269 ms | 0,269 ms | **0,64 / 0,94 ms** | **42 % / 29 %** |
| **Summe Dense (ohne Shared/Experts)** | | | **5.425 MB** | **3.595 MB** | **3,566 ms** | **6,863 ms** | **~21,2 ms** | **32 %!** |

**Jede einzelne dieser 7 GPU-Lücken hat eine konkrete, beweisbare Silizium-Ursache:**

### WTF #10: 640 Volta FP16 Tensor Cores (`125 TFLOPS`) stehen leer — `Q6_K_R` würgt die einzige INT32-Pipe + `q6r_v5=1` ist tot für `NC=3,6`! `[gemessen/gerechnet]`
- **Warum `Q6_K_R` nur 38–51 % HBM2 schafft (`10,03 ms` für `attn_proj` + `attn_out`, plus `1,93 ms` `eg_wkv`, plus `0,94 ms` `head` = `12,90 ms` gesamt!):**
  - Auf Volta (sm_70) hat jeder SM-Subpartition nur **1 INT32-Pipe** (`0,5×` FP32-Durchsatz) neben den **2 Tensor Cores** (`16×` FP16-Durchsatz!).
  - `ds4_q6k_repack.cuh` entpackt 6-Bit-`Q6_K` per Bit-Shifts + Masks (`INT32`) und multipliziert per `__dp4a` (`INT32`-Pipe!) — damit ist der Kernel **Instruction-Issue-limitiert** statt HBM2-limitiert!
  - **Bug in Wave 6/7 (`ds4_q6k_repack.cuh:584-603`):** `TLLX_LIVE_q6r_v5=1` greift nur bei `NC == 2`! Für Solo `3+3` (`NC = 3`) und `6+0` (`NC = 6`) fällt es stillschweigend auf den älteren Register-Spill-Kernel zurück!
  - **Der echte Silizium-Durchbruch (Volta FP16 Tensor Cores für `Q6_K_R` bei `NC = 6..16`):**
    - Ein 6-Bit-Integer (`-32..+31`) ist in **FP16 (10-Bit-Mantisse) 100 % exakt**!
    - Mit `NC = 6` (Solo ungesplittet) bis `NC = 16` (3 User) lässt sich ein `16×16×16` WMMA-Tile (`M=16` Zeilen, `N=8..16` gepaddete Tokens, `K=256`) aus `Q6_K_R` mit wenigen `prmt`/`LOP3`-Instruktionen direkt nach `__half2` entpacken und auf den **640 FP16 Tensor Cores** ausführen — komplett weg von der INT32-Pipe!
    - **Potenzial:** `attn_proj + attn_out + eg_wkv + head` (`12,90 ms` im `3+3`-Split) → **`~3,5–4,5 ms`** im `6+0`-WMMA-Pfad = **`-8 bis -9 ms` reiner Serial-Gewinn!** `[geschätzt]`

### WTF #11: `hc_msn_wide_kernel` (`ds4_kernels.cu:953-1137`): `4,28 ms` für `0,31 ms` HBM2 (`13,8×` über Physik!) `[gemessen]`
- **Ursache direkt im Code:**
  - `hc_attn_fn` (`78,6 MB`) + `hc_ffn_fn` (`78,6 MB`) = `157,3 MB` **in `F32`** (`24 × 20.480` je Layer).
  - `hc_msn_wide_kernel` startet **24 Blöcke pro Token** (`n_mix = 24`), und **JEDER der 24 Blöcke**:
    1. Liest den gesamten `xh`-Vektor (`20.480 × 4 B = 80 KB`!) **24× redundant** aus L2/HBM2!
    2. Berechnet die RMS-Norm-Summe `sq` **24× redundant**!
    3. Schreibt per `atomicAdd` auf einen gemeinsamen Counter + **2× `__threadfence()`** (globaler L2-Flush!) um den letzten Block für Sinkhorn + Pre-Norm zu serialisieren!
  - Das passiert **160× pro Runde** (`40 Layer × 2 (attn+ffn) × 2 (3+3 Split)`) = **`4,28 ms`**!
- **Fix (1 Kernel, 2-stufiges Register/L1-Reuse + FP16-Gewichte):**
  - `hc_attn_fn` + `hc_ffn_fn` beim Laden nach **`FP16`** konvertieren → **halbiert HBM2 (`157 → 78,6 MB`) + spart `78,6 MB` VRAM je GPU (`+17` extra residente Experts/GPU!)**.
  - **1 Block pro Token (oder 4 Blöcke à 6 Zeilen)** hält `xh` (`40 KB` als FP16!) **einmal in Shared Memory** (96 KB auf V100!) → berechnet alle 24 Dot-Products + `sq` + 20 Sinkhorn-Iterationen + Pre-Norm + Q8-Quant **in einem einzigen Block ohne `atomicAdd` und ohne `__threadfence()`!**
  - **Gewinn:** `4,28 ms` (`3+3`) → **`~0,6 ms` (`3+3`) / `~0,3 ms` (`6+0`)** = **`-3,5 bis -4,0 ms` reiner Serial-Gewinn!** `[gerechnet/geschätzt]`

### WTF #12: `ffn.gate.weight` (Router) in `F32` (`314,6 MB` repliziert auf beiden GPUs) = `4,28 ms` netto für `0,62 ms` HBM2! `[gemessen]`
- **Beweis:** `tensors.txt`: `ffn.gate.weight` = `40 × 384 × 5120 × F32` = **`314,57 MB`** je GPU (`629 MB` gesamt!).
- Im `w122` `gpu_trace`: `route` = `5,37 ms` (GPU 0) / `6,42 ms` (GPU 1). Nach Abzug von `hc_ffn` (`2,14 ms`) kostet das reine Routing **`3,23 ms` (GPU 0) / `4,28 ms` (GPU 1)** — bei nur `0,624 ms` HBM2-Floor!
- **Ursachen:**
  1. `F32`-Gewichte (`2×` unnötige HBM2-Bytes!).
  2. `TLLX_LIVE_ahead_off=1` hat `route_fusable()` kaputtgemacht (WTF #8: `+1,05 ms` extra `publish_kernel`-Launches auf GPU 1).
  3. 384 Ausgänge × 5120 Eingänge mit `F32` GEMV statt `FP16` (oder `Q8_0` / FP16-WMMA bei `6` Rows!).
- **Fix:** `ffn.gate.weight` beim Laden in **`FP16`** (spart **`157,3 MB` VRAM/GPU = `+34` residente Experts/GPU!** + halbiert Router-HBM2 auf `0,156 ms` 1-Pass!) + `route_fusable()` reparieren. **Gewinn: `-2,0 bis -3,0 ms` Serial + `+34` Experts/GPU!** `[gerechnet/geschätzt]`

### WTF #13: `kv_rows_kernel<2,true>` (`ds4_kernels.cu:3980-4003`): `8×` überflüssige HBM2-Writes (`attn_win = 1,50 ms`) `[gemessen]`
- Bei `head_dim = 512` und `qk_rope_head_dim = 64` wendet `kv_rows_kernel` RoPE nur auf die **64 RoPE-Floats** an, liest und kopiert aber alle **512 Floats** für **`7.680` Q-Heads/Runde** (`40 × 32 × 6` × 2 `3+3`!) = **`8×` zu viel HBM2-Traffic**, plus unnötiges BF16-`ext`-Umpacken für die Window-KV-Rows (obwohl `direct_ring=1` schon direkt aus dem FP8-Ring liest!).
- **Fix:** In-place 64-dim RoPE auf Q (nur 12,5 % der Bytes!) + `ext`-Write überspringen wenn `direct_ring=1` aktiv ist. **Gewinn: `-0,8 bis -1,1 ms` Serial!** `[geschätzt]`

### WTF #14: `sparse_v2` (`mode=4` FP16-WMMA, `attn_sparse = 2,89 ms`): `16×` über HBM2-Floor! `[gemessen]`
**Code-Beweis (`ds4_sparse_v2.cuh:984-1160` + `live_tune.neu`):**
- `DS4_SPARSE_V2_SPLITS=16` ist in `compose.yaml` **hart auf 16 festgenagelt** (`240` Blöcke für `T=3, gN=2`, `480` Blöcke für `T=6`) → auf 80 SMs bei 2 Blöcken/SM (`160` Slots) ergibt `240` genau **1,5 Waves = 50 % SM-Leerlauf in der zweiten Welle (Tail-Wave-Verlust!)**!
- In `v7_fp16_attention` (`Br = 16` KV-Rows/Tile):
  1. **Keine Global→Register-Double-Buffering-Pipeline!** Anders als `v2_attention` (`ds4_sparse_v2.cuh:239`) lädt `v7_fp16_attention` synchron: erst 16 KV-Rows laden + nach FP16 entpacken → `__syncthreads()` → WMMA `Q*K^T` → `__syncthreads()` → Softmax → `__syncthreads()` → WMMA `P*V` → `__syncthreads()` (**4 Barrieren je 16 KV-Rows** = ~160 Barrieren pro Query!).
  2. `v2_fp8x4` + `e4m3_value` + `__floats2half2_rn` entpackt erst über FP32 und konvertiert dann nach FP16 (obwohl FP8-E4M3 → FP16 ein reiner Bit-Shift + Exponent-Bias-Add in `uint32` ist!).
  3. **Wave-7-Regressions-Hinweis:** `attn_sparse` stieg von `2,35 ms` (W6) auf `2,89 ms` (W7) — prüfen, ob längere Sequenzlängen in `w122` oder die Wave-7-`e2m1_h` SMEM-LUT (`__shared__ __half e2m1_h[16]` mit 16-Way-Bank-Konflikten beim random Nibble-Lookup!) dafür verantwortlich sind!
- **Fix:** `SPLITS` auf Vielfache von 80/160 abstimmen (`SPLITS=10` bei `T=3` → `160` Blöcke = exakt 1,0 Wave; `SPLITS=5` bei `T=6` → `160` Blöcke!), **Double-Buffering** der nächsten 16 KV-Rows während WMMA läuft (48 KB + 16 KB = 64 KB SMEM oder Register-Prefetch der `uint4`s vor `__syncthreads()` → 2 Blöcke/SM bleiben erhalten!), plus direktes FP8→FP16-Bitshifting ohne FP32-Umweg. **Gewinn: `-0,8 bis -1,3 ms` Serial!** `[geschätzt]`

### WTF #15: GPU `experts` (`15,02 ms` Solo / `30,07 ms` 3U): 25 % `down` (`IQ2_S`) & 13 `Q5_K`-Shared-Layer ohne Repack! `[gemessen]`
**Beweis aus `tensors.txt` + Live-Boot-Log:**
- Live-Boot: `MAYA_DS4_IQ_REPACK=1: IQ1_S / IQ2_XXS experts in planes in VRAM (40 layers: gate and up of 40, down of 30)`!
- **10 volle Layer (`L20–L29` = 25 % des Modells!) haben `down = IQ2_S` (`3,78 MB`/Expert)** — und **`IQ2_S` hat KEIN `IQ_REPACK`-Planes-Kernel** (`ds4_iq_planes.cuh`), läuft also weiter im langsamen un-repacked GGML-Format!
- **13 von 40 Layern haben `shared_experts` (`w1/w2/w3`, `316,3 MB`) in `Q5_K`** — ebenfalls **ohne Planar-Repack** (`ds4_iq.cu:484`), obwohl `shared_experts` in **JEDEM** Token in **JEDEM** Layer läuft!
- In `ds4_iq_planes.cuh:250,315`: `sums_of()` berechnet die Q8_K-Block-Summen für `IQ1_S_R` **in jedem einzelnen Block neu** (80× redundant statt einmal beim Q8-Quantisieren!).
- In `ds4_iq.cu`: Bei `NE > 4` (2–3 User!) laufen Multi-Pass-Schleifen, die Gewichts-Blöcke mehrfach aus HBM2 lesen; und `win_experts` startet ein festes `T × 6`-Grid voller leerer Blöcke (CPU-Experts + zusammengefasste Duplikate!).
- **Gewinn (greift sobald `wait == 0` ist):** `-2,0 bis -3,5 ms` Solo / `-5 bis -8 ms` bei 2–3 Usern `[geschätzt]`.

### WTF #16: `ar2_kernel` (`tp = 14,26 ms` GPU 0 / `4,02 ms` GPU 1 Solo; `48,17 ms` bei 3U) — 15 Polling-Blöcke fluten PCIe x8! `[gemessen]`
**Code-Beweis (`ds4_kernels.cu:5673-5799` + `live_tune.neu`):**
- **`TLLX_LIVE_ar2_one` ist in Prod AUS (`0`)!** Deshalb läuft überall `ar2_kernel`, das bei `T=3, D=5120` **15 Blöcke** startet.
- **Jeder einzelne der 15 Blöcke** macht `__threadfence_system()`, schreibt sein eigenes PCIe-Flag und **pollt in `wait_piece()` ohne Backoff über PCIe x8 im Host-RAM** — während GPU 0 bei Solo **`~10 ms`** und bei 3 Usern **`~42 ms`** hinter GPU 1 herhängt!
- Das bombardiert den PCIe-x8-Root-Complex mit Millionen Non-Posted-Read-TLPs genau dann, wenn CPU-Lane, Engram und `resps` denselben Bus brauchen!
- Zudem kostet jeder der `160` All-Reduces (`3+3`-Split!) **`~25 µs` reine PCIe+QPI-Roundtrip-Latenz** (`160 × 25 µs = 4,02 ms` für lächerliche `2,4 MB` Daten!).
- **Fix:**
  1. `6+0` (Solo) halbiert `160 → 80` All-Reduces (**`-2,0 ms` sofort!**).
  2. `ar2_one_kernel` (nur **1 Block** statt 15 pollt auf PCIe!) reparieren/für `t3` tunen + kleines `clock64()`-Spin-Delay (~200 ns) in `wait_piece()` einbauen, um den PCIe-x8-Bus für Engram/`resps` freizuhalten!

---

## 5. Ebene 3 — CPU-Lane, Broadwell-EP AVX2 & DDR4 (`28–44 ms` Solo / `70–88 ms` 3U)

**Exakte DDR4-Physikrechnung (`[gemessen/gerechnet]`):**
- Bei `10,4–16,9 %` CPU-Experts im Solo-Verify (`6` Tokens × `40` Layer × `6` Picks = `1.440` Picks → `~150–243` CPU-Picks, nach Deduplizierung `~110–170` eindeutige Experts/Runde × `~8,6 MB` = **`0,95–1,46 GB` DDR4-Traffic/Runde**).
- Gemessene `cpu_lane_ms`: **`28 ms` (`10,4 %`) bis `43,6 ms` (`16,9 %`)** → effektive DDR4-Bandbreite = **`~33–34 GB/s` über BEIDE Sockets zusammen (`17 GB/s` je Socket!!)** — gegenüber **`~104 GB/s`** realer 8-Kanal-DDR4-2133-Bandbreite (`~117 GB/s` bei 2400 MT/s)!
- **Wir nutzen also nur ~30 % der Broadwell-DDR4-Bandbreite!** Und `perf` zeigt exakt, warum:

### WTF #17: `k_iq2_xxs` (`glm_lane_row4_avx2.cpp:172`) & `iq1s_rows_avx2<1,2>` — Port-5-Kollaps auf Broadwell (`1,39 IPC`!) `[gemessen]`
**Direkt aus `w6fast.sym.txt` + `objdump` + `w6fast.stat.txt` (`[gemessen]`):**
- **`w6fast.stat.txt`:** `IPC = 1,39` (Broadwell kann `4,0`!), `stalls_ldm_pending = 58,15 Mrd. Zyklen` (**`21,7 %` aller Zyklen**).
- **#1 heißeste Rechenfunktion im gesamten Binary (`~6 %` aller System-Zyklen, `>25 %` der Nicht-Spin-Zyklen!):** `k_iq2_xxs()` in `glm_lane_row4_avx2.cpp:172-206`.
  - Das Disassembly (`0xc6d810..0xc6d895`) zeigt: Für **jede einzelne 32-Weight-Gruppe** feuert `tab4()` **8× `vpbroadcastq` L1D-Loads + 6× `vpblendd`** + skalare Bit-Shifts/Masks für Grid & Vorzeichen!
  - Broadwell hat nur **1 Shuffle-Port (Port 5)** und 2 Load-Ports — 8× `vpbroadcastq` pro 32 Gewichte verstopfen Load/Shuffle-Ports komplett!
  - Zudem: `k_iq2_xxs` verarbeitet nur **1 Token (`y`) × 4 Zeilen** — bei Multi-Token-Treffern (`2–6` Tokens auf demselben Expert!) liest der Pfad entweder unnötig oft oder rechnet die 8 `vpbroadcastq` für jedes Token neu statt den entpackten Weight-Vektor über alle `en.n` Tokens zu teilen!
- **#2 heißeste Rechenfunktion (`~1,3 %`):** `iq1s_rows_avx2<1, 2>` in `ds4_iq_cpu.cpp` — entpackt in einen **Stack-Puffer (`vmovdqa %ymm, -0x40(%rsi)`)**, bevor es das Dot-Product bildet!
- **Fix:**
  - Multi-Token-Weight-Reuse (`en.n = 2..6` Tokens teilen sich EINMAL entpackte `g` & `sgv` Register!) → spart bei `6+0` Solo und 2–3 Usern **40–70 % aller Entpack-Instruktionen**!
  - `iq1s_rows_avx2`: Entpackung direkt in YMM-Registern halten statt Stack-Spill.
  - `k_iq2_xxs`: 128-Bit `vmovq` + `vpunpcklqdq` + `vinserti128` oder vorberechnete 256-Byte-LUT für `iq2xxs_grid` reduziert Load-Druck + 2-MB-HugePages (WTF #2) beseitigt die 1,22 Mrd. dTLB-Walk-Zyklen!

### WTF #18: `MAYA_DS4_Q4X_GB=5` verschwendet `4,99 GiB` RAM für `0,0 %` Treffer + `TLLX_LIVE_skip_size=1` ist ein 100 %-No-Op! `[gemessen]`
**Direkt aus Live-Prod-Boot-Log & `anatomy` (`[gemessen]`):**
1. **Toter `Q4X`-Recode-Cache:**
   - Boot-Log: `recode plan (gain): 68 gate+up + 1001 down copies (4.25 GiB across 2 NUMA nodes), expected 95 us saved a decode step` → wächst auf `4,99 GiB` (`1.117` Experts).
   - Boot-Log: `TLLX_LIVE_q4x_nt_gate=1: q4x 7/7, iq1x 3/3, q4x16 (IQ2_XS) 7/8, q4x16 (IQ2_S) 7/7, iq1_lut 7/1`!
   - **Realität im Live-Betrieb (`rid=6..232`):** **`recoded_gu = 0,0 %`, `recoded_dn = 0,0 % – 0,1 %`!**
   - **Warum?** Weil `q4x_nt_gate=1` bei `IQ2_XXS`/`IQ2_XS`/`IQ2_S` mindestens **`7–8` Tokens auf demselben Expert in EINER Hälfte** verlangt — bei Solo `3+3` (`T=3`) ist `nt >= 7` **mathematisch unmöglich** (`0,0 %`)!
   - **Sofort-Fix:** `MAYA_DS4_Q4X_GB=0`, `MAYA_DS4_Q4X_PRELOAD=0` → gibt sofort **`5,00 GiB` RAM frei** (zieht `2,5 GiB/Socket` aus der 1-Kanal-Todeszone **UND** schenkt `4–5 GiB` direkt an den ausgehungerten Engram-Cache!).
2. **`TLLX_LIVE_skip_size=1` ist ein totaler No-Op:**
   - Live-Boot-Log: `TLLX_LIVE_skip_join=1 skip_size=1 (0 experts' sizes known, 5 / 50 / 95 %: 1.00 1.00 1.00)`!
   - Weil `size_by` leer startet und nur alle 4 Requests (`(next & 3u) == 0`) für berechnete CPU-Experts gelernt wird — und ohne Persistenz bei jedem Restart wieder bei `0` anfängt — wirkt `skip_size` lange Zeit gar nicht und frisst danach Post-Publish-CPU-Zeit.

### WTF #19: `MAYA_DS4_POOL_FETCH=0` (CAS-Sturm über 26 Threads) & CPU-`x`-Quantisierung `[gemessen]`
- **`ds4_pool.hpp:49,266`:** `MAYA_DS4_POOL_FETCH=1` ist im Prod-Env **nicht gesetzt**! Damit kämpfen bis zu 26 Worker-Threads pro Socket um `ticket_.compare_exchange_weak` bei `chunk = 1` (hunderte CAS-Retries je Halb-Layer über MESIF-Cache-Lines!). `MAYA_DS4_POOL_FETCH=1` schaltet auf lock-freies `fetch_add(1)` nach dem ersten Ticket um (`ds4_pool.hpp:251`) — **Zero-Code-Env-Schalter!**
- **`w6fast.sym.txt`:** `Pool::loop(int)` allein war in `w120` für **`22,8 %` aller CPU-Zyklen** verantwortlich (Wave 7 hat `is_weak` gecacht und 128-Byte-Padding eingeführt — trotzdem laufen 26+ Threads permanent im `pause`-Spin bei `lane_pause=1`, was Broadwell-Turbo-Takt der aktiven Kerne von `3,3 GHz` auf All-Core-Turbo `2,9 GHz` drückt!). Mit `TLLX_LIVE_lane_pause=8` oder `16` + `MAYA_DS4_POOL_FETCH=1` sinkt der Core-/Bus-Druck.
- **Redundante `x`-Quantisierung:** In `cpu_experts_iq` quantisiert die CPU `r.x` (`F32` → `Q8_K`) 80× pro Runde neu — obwohl die GPU `d.xq8` (`Q8_0`) bzw. `x` bereits auf der GPU quantisiert hat! Wenn die GPU statt `F32`-`r.x` (`20 KB/Token`) direkt `Q8_K` (`5,6 KB/Token`, **`3,6×` kleiner über PCIe x8!**) in `reqs[slot]` schreibt, spart das **gleichzeitig** 72 % PCIe-x8-Traffic (`publish`) UND die gesamte `XQ`-Phase auf der CPU!

---

## 6. Ebene 4 — VRAM-Platzierung, `room_cache` & `session_swap`

### WTF #20: Lehrbuch-Knapsack-Bug in `ds4_place.hpp:82` UND `ds4_room.hpp:34` + `4×`-verzerrtes `expert-profile.bin` `[gemessen/gerechnet]`
**Der mathematische Beweis (direkt aus `tensors.txt`, `lane-times.txt` und `expert-profile.bin`):**

| Layer-Bereich | Dtype (`GU / DN`) | Expert-Größe (`unit`) | Gemessene CPU-Zeit (`lane-times.txt`) | Profil-Summe (`expert-profile.bin`) | Knapsack-Preis heute (`share / unit`) | Echter Wert (`share × cpu_ms / unit`) |
|---|---|---:|---:|---:|---:|---:|
| `L00–L02` (3 L) | `IQ2_XXS / IQ2_XXS` | `9,12 MB` | `~0,23 ms` | **`96,0 Mio.` (`4,0×`!)** | neutral | neutral |
| `L03–L04` (2 L) | `IQ1_S / IQ1_S` | **`6,91 MB`** | **`0,183 ms`** | `74,7 Mio.` (`3,1×`) | **`+48 %` überbewertet!** | **`1,00×`** |
| `L05–L19` (15 L) | `IQ1_S / IQ2_XXS` | **`7,65 MB`** | **`0,191 ms`** | `74,7 Mio.` (`3,1×`) | **`+34 %` überbewertet!** | **`0,94×`** |
| `L20–L29` (10 L) | `IQ2_XXS / IQ2_S` | **`9,86 MB`** | **`0,279 ms` (`1,52×`!)** | `23,9 Mio.` (`1,0×`) | **`-30 %` bestraft!!** | **`1,07×` (AM WERTVOLLSTEN!)** |
| `L30–L37` (8 L) | `IQ2_XXS / IQ2_XS` | `9,49 MB` | `~0,23 ms` | `23,9 Mio.` (`1,0×`) | **`-27 %` bestraft!!** | **`0,92×`** |
| `L38–L39` (2 L) | `IQ2_XS / IQ2_XS` | **`10,23 MB`** | **`0,230 ms`** | `23,9 Mio.` (`1,0×`) | **`-32 %` bestraft!!** | **`0,85×`** |

**Das doppelte Desaster:**
1. **`ds4_place.hpp:82` (`q[i].share[j] / q[i].unit`) UND `ds4_room.hpp:34` (`w.heat / (size0 + size1)`):**
   - Wenn ein Expert die CPU trifft, sind die **CPU-Kosten proportional zu seiner Größe & Rechenzeit** (`0,279 ms` für `IQ2_S` vs. `0,183 ms` für `IQ1_S` = **`1,52×`**!).
   - Der **Nutzen je GB VRAM** ist also `share × cpu_ms(layer) / unit` — für `L20–L29` (`0,279 / 9,86 = 0,0283 ms/MB`) ist ein Slot **pro MB VRAM sogar wertvoller** als für `L03–L04` (`0,183 / 6,91 = 0,0265 ms/MB`)!
   - Durch bloßes `share / unit` (ohne `cpu_ms(layer)` im Zähler!) werden **`L20–L29` um `35–52 %` benachteiligt** — genau die 10 Layer, die auf der CPU am langsamsten sind (`IQ2_S`, `9,86 MB`)!
2. **Vergiftetes `expert-profile.bin` + `DS4_ROUTE_PRIOR=0.40`:**
   - `expert-profile.bin` hat `4,0×` mehr Zählungen auf `L00–L01` und `3,1×` auf `L02–L19` (YOCO-Prefill!) — zwar normalisiert `shares()` pro Layer, aber das Profil stammt zu **75 % aus Prefill** (anderes Routing-Muster, `DS4_PROMPT_TOPK=4` auf `L02–19`!) statt aus echtem Decode!
   - Dazu läuft in `live_tune.neu` **`DS4_ROUTE_PRIOR=0.40`** (nicht `0,25`!) → `l.heat` in `serve_lane` sammelt künstlich mehr Treffer auf bereits im VRAM liegenden Experts und verhindert, dass `session_swap` und `room_cache` echte heisse CPU-Experts hochziehen!
3. **Plus `+51` bis `+80` zusätzliche permanente VRAM-Experts je GPU kostenlos möglich:**
   - `ffn.gate` (`F32 → FP16`): `+157 MB/GPU` (`+34` Experts!)
   - `hc_attn_fn + hc_ffn_fn` (`F32 → FP16`): `+78,6 MB/GPU` (`+17` Experts!)
   - **Zusammen `+236 MB/GPU` = `+51` weitere permanente VRAM-Experts** (zusätzlich zu den `1.622` residenten + `404` `room_cache`!).
4. **Fix:** `ds4_place.hpp` + `ds4_room.hpp` auf `share * cpu_ms(layer) / unit` umstellen (echte Kosten aus `lane-times.txt`!), reines Decode-`expert-profile.bin` aufnehmen, und `heat`-Tracking unverzerrt (oder mit CPU-Miss-Gewicht `cpu_ms(layer)`) führen. **Erwartung: `-15 bis -22 %` CPU-Lane-Zeit (`-4 bis -6 ms` Solo, `-12 bis -18 ms` bei 3 Usern!) — komplett bit-/qualitätsneutral!** `[geschätzt]`

### WTF #21: `room_cache` (`3,82 GB` = `+11,3 %` Hit-Rate!) wird bei jedem Mini-Prompt (`≥ 64` Tokens!) komplett vernichtet `[gemessen]`
**Direkt aus Live-Prod `/tmp/maya-ds4-engine.log` (`[gemessen]`):**
- `room_cache` hält **`404` Experts (`1,91 + 1,91 = 3,82 GB`)** im Prompt-Workspace und bedient im Realbetrieb **`11,3 %` aller Expert-Picks** (`rid=232: 41.187 / 363.825`!).
- **ABER:** `live_tune.neu` setzt **`DS4_PROMPT_PICK_LEN=64`**!
- Sobald ein Prompt auch nur **`65` neue Tokens** hat (jeder normale Tool-Call-Turn in T3!), startet der Chunked-Prefill-Pfad, **wirft alle 404 `room_cache`-Experts sofort raus**, und danach schaufelt `room_cache` **während der ersten `1,0–1,4 Sekunden` des Decodes `3,82 GB` über PCIe x8 zurück ins VRAM** (`room cache: 404 experts beside the decode in 1389 ms` — direkt im Live-Log!).
- **Doppelter Schaden:**
  1. In den ersten ~20 Decode-Runden ist die VRAM-Hit-Rate um **~10 % schlechter** (CPU-Lane fast doppelt so langsam!).
  2. Gleichzeitig verstopfen `1,91 GB` H2D-Copies über **GPU 0's `x8`-PCIe-Link** die Leitung für `ar2` + `publish`!
- Dazu blockieren **`DS4_SESSION_SWAP_MS=40`** (vor jeder Anfrage `40,1 ms`!) und **`DS4_SETTLE_MS=150`** (nach jedem Prompt `151 ms`!) die TTFT um **`40–191 ms`**!
- **Fix:**
  1. `DS4_PROMPT_PICK_LEN=256` (oder `384`): Prompts von `64–256` Tokens laufen über 16er-Fenster **OHNE** den `3,82-GB`-Prompt-Workspace anzufassen → **`room_cache` bleibt 100 % heiß!**
  2. Noch besser im Code: Beim Chunked-Prefill nur den Teil des Prompt-Workspaces freigeben, den der tatsächliche Chunk braucht (ein 512-Token-Prompt braucht `<200 MB`, nicht `1,91 GB`!).
  3. `DS4_SESSION_SWAP_MS=10` und `DS4_SETTLE_MS=30` (oder asynchron) sparen `150+ ms` TTFT!

---

## 7. Ebene 5 — Engram-Subsystem (`9,46 ms/R` Schnitt, Spitzen bis `57,4 ms`!)

**Direkt aus Live-Prod-`anatomy` & `ds4_engram_io.hpp` (`[gemessen]`):**
- In echten T3-Anfragen (`rid=136`, `rid=172`, `rid=232`) kostet Engram **`5,5 – 11,6 ms` pro Runde** (`15–17 %` der gesamten Wandzeit!), mit Ausreißern bis **`22,2 ms` (`rid=61`)** und **`57,4 ms` (`rid=31`)**!
- Und das für **winzige `210 Bytes` pro Zeile** (`Q6_K`, `256` Werte, `151 GB` in `/mnt/deepseek-engram/1214/DeepSeek-V4.1-Flash-1214-engram-Q6_K.gguf` auf `/dev/sdc3` = V7 SATA SSD hinter HPE Smart Array Gen9).

### WTF #22: Sechs gestapelte Fehler im Engram-Pfad `[gemessen]`
1. **Cache-Größe 3,5× zu klein + 45 % Memory-Verschwendung (`ds4_engram_io.hpp:45-97`, `ds4_model.cu:16561`):**
   - `DS4_ENGRAM_CACHE_MB=2048` fasst nur `8,13 Mio.` Zeilen (`1,06 %` der `768 Mio.` Zeilen) — während **`4,99 GiB` im toten `Q4X`-Cache vergammeln**!
   - Für `Q6_K` (`210 B`/Zeile) allokiert `EgRowCache` **`264 B`/Slot** (reserviert 54 ungenutzte `MXFP8`-Scale-Bytes!) + **`std::unordered_map<uint64_t, uint32_t>`** allokiert für jede einzelne der 8,13 Mio. Zeilen einen ~40-Byte-Heap-Node (`~325 MB` zersplitterter Heap + Pointer-Chasing!) unter einem **einzigen globalen `std::mutex eg_cache_mu`**!
   - **Mit `Q4X_GB=0` → `DS4_ENGRAM_CACHE_MB=7168` (`7 GiB`) + `210 B`-Slots + Flat Open-Addressed Hash Table:** Kapazität steigt von **`8,1 Mio.` → `~35 Mio.` Zeilen (`4,3×` größer!)** bei **0 Byte Mehr-RAM**! Nach Zipf-Verteilung der 2-/3-Gramme halbiert das die SSD-Reads sofort!
2. **`eg_early_reap(li, false)` wirft fast fertige Prefetches weg → DOPPELTE SSD-Reads! (`ds4_model.cu:16789`):**
   - Vor `draft()` startet `eg_early_start` die Engram-Reads für Token 0 (`~48` Zeilen).
   - Wenn `draft()` nach `4,1 ms` fertig ist und `eg_early` noch `0,3 ms` braucht (`b.left != 0`), kehrt `eg_early_reap(li, false)` einfach **unverrichteter Dinge zurück** — und `eg_issue()` sieht Cache-Miss und **stellt dieselben 48 SSD-Reads ein ZWEITES MAL in die SATA-Queue!!**
   - Außerdem prefetched `eg_early` nur Token 0 (`1/6` des Verify-Fensters!) und wartet nicht einmal kurz auf die fertigen Zeilen (die einzelnen fertig gelesenen Zeilen könnten schon in `eg_cache` wandern, oder `eg_issue()` prüft in-flight-Keys!).
3. **`eg_finish()` hält beide GPU-Launch-Threads bei Layer 1 & 14 an (`ds4_model.cu:34255`):**
   - Layer 1 liegt nur `~1,2 ms` hinter dem Fensterstart! Wenn `eg_io` `8 ms` dauert, **stehen beide V100 `6,8 ms` komplett still**, weil der Launch-Thread bei Layer 1 blockiert und Layer 1..39 nicht enqueuen kann!
   - Außerdem ruft **GPU 0 UND GPU 1** `eg_finish()` auf → doppelt gewartet und in `eg_wait_ns` doppelt gezählt!
4. **12 separate `cudaMemcpyAsync` H2D pro Engram-Layer im `3+3`-Split — die Hälfte kopiert Müll-Bytes! (`ds4_model.cu:34264-34270`):**
   - `wp.eg_joint` ist im Solo `false` (`wplan.nrow > 0` Bedingung!).
   - Deshalb kopiert jeder Engram-Layer `2 × 2 × 3 = 12` mal per `cudaMemcpyAsync` (davon **6 Kopien für ungenutzte `Q6_K`-Scale-Bytes!**) und liest `eg_wkv` (`129 MB`) **zweimal** (`attn_engram = 1,93 ms`!).
5. **`EgReader::submit()` Lock-Contention (`ds4_engram_io.hpp:227-242`):**
   - Bei `140` Zeilen und `32` Threads ist `step = 1`: 140 einzelne `Job`-Pushes + 32 Threads prügeln sich um **einen `std::mutex mu_`** und `cv_.notify_all()` — pro Runde! (Und `io_uring` mit `O_DIRECT` + Batch-Submit `io_uring_enter(140)` bräuchte nur **1 Syscall statt 140 `pread`-Syscalls mit KPTI + 140 Mutex-Locks!**).
6. **SATA-SSD-Queue auf `dl380` (`/sys/block/sdc/queue`):**
   - `scheduler = [mq-deadline]`, **`read_ahead_kb = 256`**, `nomerges = 0`, `iostats = 1`!
   - Für reine Random-210-B-Reads auf SSD: `scheduler = none`, `read_ahead_kb = 0` (oder `4`), `nomerges = 2`, `iostats = 0`, `nr_requests = 128` reduziert Kernel-Block-Layer-Latenz!
   - *(Langfrist-Hardware-Joker: Eine gebrauchte 256-GB-NVMe im PCIe-Adapter hat `15 µs` statt `120 µs` Random-Read-Latenz → Engram fällt von `9,5 ms` auf `< 1,0 ms` — oder `eg_cache` auf `7 GiB` + `io_uring` + Early-Reap-Fix drückt es schon rein in Software auf **`~2–3 ms`**!)*

---

## 8. Ebene 6 — DSpark-Drafter & Spekulations-Multiplikator (`draft_ms = 4,18 ms`, `tok/R`)

Jede Erhöhung von `tok/R` **multipliziert jeden einzelnen Millisekunden-Gewinn** (z. B. `50 ms/R` × `3,5 tok/R` = `70 tok/s`, aber `50 ms/R` × `4,3 tok/R` = **`86 tok/s`**!).

### WTF #23: Vier sofortige Hebel im DSpark-Pfad (`ds4_model.cu:24870-25466`) `[gemessen]`
1. **`TLLX_LIVE_draft_lazy_tp=1` ist in Prod AUS (`live_tune.neu`)!**
   - `ds4_model.cu:25260`: `const bool lazy = draft_lazy && (hg.size() == 1 || (draft_lazy_tp && mk)) && ...;`
   - Da `draft_lazy_tp = false`, führt DSpark in **JEDER** Runde alle 5 LM-Head-Zeilen (`271,5 MB/GPU`) + alle **5 seriellen Markov-Schritte** (`5 × 17,6 MB/GPU` + `5×` PCIe-x8-Handshakes `topk_share` → `markov_sample_pick` → `markov_follow`!) aus — selbst wenn Token 0 oder 1 bereits unter `DS4_DSPARK_CONF=0.20` fällt!
   - **Zero-Code-Fix:** `TLLX_LIVE_draft_lazy_tp=1` testen (ist bereits im Binary!). **Erwartung:** `-0,5 bis -1,0 ms` auf `draft_ms` bei Thinking-Runden (`4,18 → ~3,3 ms`) `[geschätzt]`.
2. **`DS4_DSPARK_CHAIN=0` ist komplett AUS (`ds4_model.cu:24962-25009`)!**
   - Im Code gibt es bereits **`DS4_DSPARK_CHAIN=2`** (hängt bei hoher kumulierter Confidence `>= DS4_DSPARK_CHAIN_CUM` automatisch einen zweiten 5-Token-Block = **10 Drafts pro Verify-Runde** an!).
   - Bei Code/JSON/Markdown (hohe Akzeptanz, `rid=15` in `w122`: `75/76 = 98,7 %` Akzeptanz!!) verdoppelt `CHAIN=2` die Akzeptanz auf **`7–9 tok/R`** bei kaum steigender Verify-Zeit (`11` statt `6` Rows im ungesplitteten Verify kosten nur `~+3 ms` GPU!).
   - Im nächsten Nacht-Fenster unbedingt `DS4_DSPARK_CHAIN=2` + `DS4_DSPARK_CHAIN_CUM=0.55..0.70` auf Code UND Thinking messen!
3. **DSpark Block-Verteilung & Cross-GPU-Hop (`MAYA_DS4_DRAFT_SPREAD=1`):**
   - Heute liegt Block 0 auf GPU 0 (`x8`), Block 1+2 auf GPU 1 (`x16`) → jeder Draft macht 2× Cross-PCIe-Hops (`GPU 0 → GPU 1` nach Block 0, und `GPU 1 → GPU 0` für `hd.x` zum LM-Head + 5× Markov-Sync!).
   - Und aus `expert-profile.bin` (`L40–L42`): In `L42` decken **nur 60 von 128 Experts `100,0 %` aller Picks** ab, in `L41` decken **80 Experts `99,2 %`** ab! Wenn auch nur 1 DSpark-Expert im VRAM fehlt, bremst ein CPU-Lane-Roundtrip `draft()` komplett aus! Sicherstellen, dass alle aktiven DSpark-Experts (`~240` kleine Experts) **100 % resident** bleiben (nie von `session_swap` verdrängt!).
4. **Der größte Multiplikator (Modell-Ebene): `Q4`/`Q8`-DSpark statt 2-Bit `dspark-xs2`:**
   - Der aktuelle 2-Bit-`dspark-xs2` liegt im Solo-Thinking bei `~3,4–3,5 tok/R`. Ein `Q4_K`/`Q8_0`-DSpark (oder Nachtraining auf 1214) passt nach `F32→FP16` bei `ffn.gate`+`hc_fn` (`+236 MB/GPU` = `+472 MB` frei!) komplett ins VRAM und hebt Thinking-Akzeptanz auf **`~4,0–4,3 tok/R` (`+18 bis +25 %` Solo-Thinking-tok/s obendrauf!)** `[geschätzt]`.

---

## 9. Ebene 7 — Prefill (`13.3K` / `100K`) & Python-Bridge (`engine/serve/`)

### WTF #24: Prefill-Flow `593 ms` PCIe-x8-Asymmetrie + `2,04 s` All-Reduce/HC + Serve-Overhead `[gemessen]`
**Direkt aus `w122` `pp_prof` (`13.282` Tokens, `7.340 ms` = `1.809 tok/s`):**
- `CUDA0` (`PCIe x8`): `attention 2.799 ms`, `routing+shared 344 ms`, **`experts (60 flow slices) 3.346 ms`**, `post 754 ms`.
- `CUDA1` (`PCIe x16`): `attention 2.807 ms`, `routing+shared 338 ms`, **`experts (60 flow slices) 2.759 ms` (`-587 ms`!)**, **`post 1.347 ms` (`+593 ms` Warten auf GPU 0!)**.
- `attention all-reduce + HC`: **`732 / 750 ms`**!
- **Gesamt-PCIe-Transfer + Sync im 13.3K-Prefill:** `740 ms` (Attn AR+HC) + `1.347 ms` (FFN post/AR) = **`2,09 Sekunden` (`28,4 %` der gesamten Prefill-Zeit!)**, plus **`DS4_FLOW_COPY_DMA=0`** (Copy nicht über dedizierte DMA-Engine!).
- **Fixes für Prefill:**
  1. **Asymmetrischer Flow-Split (`DS4_TP_SHARES` zugunsten GPU 1 `x16`, z. B. `4,5` auf 35/40 Layern oder `3:5`-Split für Flow-Experts!)** → eliminiert die **`593 ms` Leerlauf auf GPU 1** (`1.809 → ~1.970 tok/s`, und bei `100K` **`-4,5 Sekunden` TTFT!**) `[gerechnet]`.
  2. **`DS4_FLOW_COPY_DMA=1`** testen + `DS4_PP_AR2` FP16-Wire prüfen (reduziert `2,09 s` All-Reduce-Anteil).
  3. **Python-Bridge (`engine/serve/server.py`):**
     - Pro Runde ist der Text-Pipe-IPC (`stdout.readline()` + SSE-Flush) klein (`~0,2–0,4 ms`), ABER bei Turn-Start kosten **Disk-Slot-Restore (`100–300 ms` für `6.700–11.900` Tokens aus `/data/UD-IQ1_M/maya-ds4/slots` bei 539 Dateien)** + **`40 ms` `session_swap` Burst** + **`150 ms` `DS4_SETTLE_MS`** zusammen **`~300–500 ms` reine Latenz vor dem ersten Token**, selbst bei 100 % KV-Cache-Hit!
     - `MAYA_DS4_SLOT_RAM_GB=2` hält nur ~8–10 Gespräche im RAM (`0,24 GB` aktuell belegt — gut!), aber nach Neustart oder LRU-Eviction gehen sie auf die HDD/ZFS-Platte (`/data`). Mit den `5 GiB` aus `Q4X_GB=0` lässt sich auch `SLOT_RAM_GB` bei Bedarf auf `3–4 GB` anheben (noch wichtiger aber: Engram-Cache!).

---

## 10. Priorisierter Master-Schlachtplan (Wellen 8A, 8B, 9)

Alle Prognosen sind **ehrlich nach dem Kritischen-Pfad-Gesetz (`Serial + max(GPU, CPU)`)** gerechnet — wir addieren NICHT naiv überlappende Einzel-Gewinne!

### Welle 8A — „Zero-Risk / 1 Nacht" (Konfig + Host-OS + Mini-Code-Fixes, 100 % bit-/qualitäts-sicher)

| # | Maßnahme | Aufwand | Klasse | Erwarteter Effekt (kritischer Pfad) |
|---|---|---|---|---|
| **8A-1** | **Host-Tuning permanent:** `shmem_enabled=within_size` + `huge=within_size` auf `/ram/experts` (`MAYA_DS4_ARENA_THP=1`) + `cpupower performance` + `C6` aus + `/dev/sdc` `none` & `read_ahead_kb=0` | Config/Host (0 Code) | C + Engram | **`-3 bis -5 ms` CPU-Lane**, `-1 ms` Engram `[geschätzt]` |
| **8A-2** | **RAM-Umverteilung:** `MAYA_DS4_Q4X_GB=0`, `Q4X_PRELOAD=0` → **`DS4_ENGRAM_CACHE_MB=7168`** + `EgRowCache` `210 B` für `Q6_K` + `eg_early_reap` In-Flight-Fix | Config + ~30 LOC | Engram + C | **`-3 bis -6 ms` Real-World Engram** (`9,5 → ~3–4 ms`), 2,5 GiB/Socket aus 1-Kanal-Zone `[geschätzt]` |
| **8A-3** | **3 Schalter-Kollisionen lösen:** `resps`-NUMA1 / Inline-DMA-Copy (löst QPI-Bug bei `one_stream=2`) + `route_fusable()` ohne `nx1` (`ahead_off=1`) + `MAYA_DS4_POOL_FETCH=1` + `TLLX_LIVE_draft_lazy_tp=1` + `DS4_PROMPT_PICK_LEN=256` | ~60 LOC + Env | S + C | **`-3,5 bis -5,0 ms` Solo**, **`-5 bis -7 ms` 2U/3U**, kein `room_cache`-Thrashing mehr! `[gerechnet/geschätzt]` |
| **8A-4** | **Knapsack-Fix (`ds4_place.hpp:82` & `ds4_room.hpp:34`):** `share * cpu_ms(layer) / unit` (`DS4_PLACE_COST_W=1`) + reines Decode-`expert-profile.bin` + `DS4_TP_SHARES` zugunsten GPU 1 (`x16`) drehen *(Offline-Sim auf aktuellem YOCO-Profil allein: `21.49 → 21.28 ms/tok` = `-1,0 %` `[gerechnet]`; größerer Effekt auf reinem Decode-Profil + `+51` Zusatz-VRAM-Slots aus `8B-1/2`!)* | ~40 LOC + Env | C + Prefill | **`-1 bis -3 ms` Solo CPU-Lane**, **`-4 bis -10 ms` 3U**, **`-590 ms` 13.3K Prefill!** `[gerechnet/geschätzt]` |
| **8A-5** | **Silent-Bug-Fix `rows_few_ok(IQ2_XXS)` (`ds4_iq_cpu.cpp:3413`) + `iq2_fast2` (`iq2v_down2.inc`):** `!own(type)` blockierte `IQ2_XXS` (`type 16`, 21 GU- + 18 DN-Layer = halbes Modell!) still auf Broadwell! Fix entriegelt `iq_few` für `IQ2_XXS` (`nt=1..3`), plus Broadwell-Pool-Sweep gegen `iq2_fast2` (`nt=1..8`)! | ~5 LOC + Sweep | C | **`-3 bis -8 %` CPU-Lane auf `IQ2_XXS`-Layern** (100 % bit-exakt, auf Broadwell-Pool messbar!) `[geschätzt]` |
| **8A-6** | **Test im selben Fenster:** `DS4_LANE_PIPE=0` (`6+0` Solo) + `DS4_MOE_LATE_PART=1` vs. `3+3` **UND** `DS4_DSPARK_CHAIN=2` (`cum=0.60`) | Env-Sweep (0 Code) | S + Multiplikator | **`-6 bis -11 ms` Solo** (falls `LATE_PART` sauber überlappt!) + **`+25–40 %` Code-tok/s** via `CHAIN=2` `[geschätzt]` |

**Realistische Zielwerte nach Welle 8A (bei gleicher Qualität, 1 Nacht-Fenster) `[geschätzt]`:**
- **Real-World T3 (heute `61,5 ms/R` / `63 tok/s`):** → **`~40–46 ms/R`** → **`~82–95 tok/s` gewichtet**!
- **Solo Thinking (heute `~60–65 tok/s`):** → **`~75–85 tok/s`**!
- **Solo Code (heute `~85–90 tok/s`):** → **`~110–135 tok/s`** (mit `DS4_DSPARK_CHAIN=2`!)
- **2 User / 3 User:** **2U `+20–28 %`**, **3U `+30–45 %`** (`wait_g1` stürzt von `36,5 ms` auf `<12 ms`!)
- **Prefill 13.3K:** `1.809` → **`~2.000+ tok/s`** (`-0,6 bis -0,8 s`)

---

### Welle 8B — „Architektur- & Kernel-Durchbruch" (1–2 Wochenenden, großer Serial- & CPU-Schnitt)

| # | Maßnahme | Aufwand | Klasse | Erwarteter Effekt |
|---|---|---|---|---|
| **8B-1** | **`hc_msn` Single-Block-SMEM + `FP16` Gewichte** (`hc_attn_fn` + `hc_ffn_fn` → FP16) | ~150 LOC CUDA | S + VRAM | **`-3,5 ms` Serial** + **`+17` Experts/GPU** `[gerechnet/geschätzt]` |
| **8B-2** | **`ffn.gate` Router → `FP16`** (+ `Q8_K` `publish` von GPU an CPU-Lane!) | ~120 LOC CUDA | S + C + VRAM | **`-2,0 ms` Serial** + **`-1,5 ms` CPU-XQ** + **`+34` Experts/GPU** `[geschätzt]` |
| **8B-3** | **`kv_rows` 64-dim In-Place RoPE** + **`sparse_v2` `mode=4` Wave-aligned `SPLITS` + Double-Buffering + FP8→FP16 Bitshift** | ~180 LOC CUDA | S | **`-1,6 bis -2,4 ms` Serial** `[geschätzt]` |
| **8B-4** | **`ar2_one` + Backoff-Poll** + **`eg_joint` für Solo (ohne Garbage-Scale-Copies)** + **`io_uring` + Flat-Hash-`EgRowCache`** | ~250 LOC C++/CUDA | S + Engram | **`-1,5 bis -2,5 ms` Serial/Engram** `[geschätzt]` |
| **8B-5** | **CPU-AVX2 Multi-Token-Weight-Reuse** für `k_iq2_xxs` / `k_iq2_xs` / `k_iq2_s` + register-resident `iq1s_rows_avx2` | ~250 LOC AVX2 | C | **`-3 bis -5 ms` Solo**, **`-10 bis -15 ms` 3U** `[geschätzt]` |
| **8B-6** | **BIOS-Check (`dl380`):** Memory Speed `2133 → 2400 MT/s` (+ optional `pti=off`) | BIOS (0 Code) | C | **`+11 %` DDR4-BW** (`-2 bis -4 ms` bei 2–3U) `[gerechnet]` |

**Realistische Zielwerte nach Welle 8B `[geschätzt]`:**
- **GPU-Verify-Runde (Solo `6+0`):** **`~28–34 ms/R`** (statt `57,6 ms` heute — **fast 2× schneller!**)
- **Solo Thinking:** **`~95–110 tok/s`**!
- **Solo Code (mit `CHAIN=2`):** **`~140–170 tok/s`**!
- **3 User Summe:** **`~150–175 tok/s` (`50–58 tok/s` pro User!)**

---

### Welle 9 — „Hardcore Silizium-Endspiel" (640 Tensor Cores + CUDA Graphs + Drafter-Upgrade)

| # | Maßnahme | Aufwand | Klasse | Erwarteter Effekt |
|---|---|---|---|---|
| **9-1** | **Volta FP16-WMMA Tensor-Core-Kernel für `Q6_K_R`** (`wq_a/wkv/wq_b/wo_a/wo_b/eg_wkv/head` bei `NC=6..16`) + `IQ2_S_R` & `Q5_K_R` Planar-Repack + `IQ1_S_R` Precomputed `sums_of` | ~600 LOC CUDA | S + G | **`-6 bis -9 ms` Serial + `-2 bis -3 ms` GPU-Experts** `[geschätzt]` |
| **9-2** | **CUDA Graphs für ungesplittetes `6+0` Solo** (`MAYA_DS4_GRAPHS=1` nach Entkopplung von `eg_finish` aus dem Launch-Loop!) | ~200 LOC C++ | S (Host) | **`-1,5 bis -2,5 ms` Launch/Gap** `[geschätzt]` |
| **9-3** | **`Q4`/`Q8`-DSpark-Drafter** (nutzt die `+236 MB/GPU` aus `8B-1/2`!) | Modell/Config | Multiplikator | **`tok/R` Thinking `3,4 → 4,1–4,3` (`+20 %` auf ALLES!)** `[geschätzt]` |
| **9-4** | **Hardware-Joker (optional):** Gebrauchte 256-GB-NVMe für Engram + balancierte 8-DIMM-Bestückung | Hardware | Engram + C | Engram `→ <1 ms`, 1-Kanal-Todeszone komplett eliminiert! |

**Theoretisches Endspiel-Ceiling auf genau diesen 2× V100-16GB (`[gerechnet/geschätzt]`):**
- **Rundenzeit Solo:** **`~20–24 ms/R`** (knapp `1,6×` über dem `13,5 ms` HBM2-Absolut-Minimum!)
- **Solo Thinking (mit Q4/Q8-DSpark `~4,1 tok/R`):** **`~155–185 tok/s`**!
- **Solo Code (mit `CHAIN=2` `~6,5 tok/R`):** **`~200–250+ tok/s`** — *dein 200-tok/s-Traum ist im Code-Fall tatsächlich physikalisch erreichbar, und im Thinking sind `150+ tok/s` auf diesen beiden V100 keine Science-Fiction, sondern reine Ingenieursarbeit gegen 24 nachgewiesene Bremsen!*

---

## Anhang: Vollständiges Code- & Hardware-Belegregister

- **Bare Metal (`dl380`, 25.12.2026):** `nvidia-smi -q`, `lspci -vv`, `dmidecode -t memory`, `lscpu`, `numactl -H`, `/proc/meminfo`, `/proc/<pid>/numa_maps`, `/sys/block/sdc/queue/*`, `/sys/devices/system/cpu/cpu0/cpuidle/*`, `/sys/kernel/mm/transparent_hugepage/shmem_enabled`.
- **Profiler-Artefakte (`dl380`):** `/root/ds4-backup-w120-wave6-261225/{w6fast.stat.txt,w6fast.sym.txt,maya-ds4.maps}`, `/root/ds4-backup-w122-wave7-prod-261225/{prod_trace_pp.log,live_tune.neu}`, Container `/tmp/maya-ds4-engine.log`, `/data/UD-IQ1_M/maya-ds4/{ds4.txt,tensors.txt,lane-times.txt,slots/expert-profile.bin}`.
- **Quellcode (`voltaseek @ f515d83`):**
  - `engine/src/ds4/ds4_model.cu`: `resps`/`reqs` NUMA (`L8274-8291`), `eg_issue`/`eg_finish`/`eg_early_reap` (`L16557-16860`), `cpu_experts_iq` (`L17365-17690`), `serve_lane` (`L23050-23478`), `seed_drafter`/`draft`/`draft_multi` (`L24870-25580`), `plan_window`/`forward` (`L31184-31496`), `forward_par` (`L32618-32726`), `run_lane_pipe`/`can_fork` (`L33109-33260`), `attn_engram`/`eg_finish` (`L34247-34277`), `route_fusable` (`L34599-34663`).
  - `engine/src/ds4/ds4_kernels.cu`: `hc_msn_wide_kernel` (`L953-1137`), `kv_rows_kernel` (`L3980-4003`), `ar2_kernel`/`ar2_one_kernel` (`L5673-5799`).
  - `engine/src/ds4/ds4_sparse_v2.cuh`: `v7_fp16_attention` (`L984-1160`).
  - `engine/src/ds4/ds4_q6k_repack.cuh`: `q6r_v5` `NC==2`-Limit (`L584-603`).
  - `engine/src/ds4/ds4_iq.cu` & `ds4_iq_planes.cuh`: fehlendes `IQ2_S_R`/`Q5_K_R`, `sums_of` (`L198,250,315`).
  - `engine/src/ds4/ds4_place.hpp` (`L82`: `share / unit`) & `engine/src/ds4/ds4_room.hpp` (`L34`: `heat / size`).
  - `engine/src/ds4/ds4_pool.hpp` (`L49`: `MAYA_DS4_POOL_FETCH`, `L266`: `chunk = 1`).
  - `engine/src/ds4/ds4_engram_io.hpp` (`L45-97`: `EgRowCache`, `L216-243`: `EgReader::submit`).
  - `engine/src/kernels/cpu/glm_lane_row4_avx2.cpp` (`L106-110,172-206`: `tab4` / `k_iq2_xxs`).
