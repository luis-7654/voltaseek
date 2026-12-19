# w10lane – CPU-Expert-Lane: schneller und kürzerer Tail (claude24, 19.12.2026)

Basis: `/cl3-src` (= Produktion, `/cl3-build/maya-ds4` sha256 9b37ff05… = `/opt/maya/build/maya-ds4` in tllx-strata).
Baum: `ds4-ref-build:/w10lane-src`, Build `/w10lane-build/maya-ds4`
**sha256 a00aa7c07178d3786073ef0a34b4de194d3d4c0b6b10886b0d05c3c2f8fe676f** (Build ok, `build-log-tail.txt`).
Patch: `w10lane.patch` (-p1 gegen /cl3-src, nur `src/ds4/ds4_model.cu`, `src/ds4/ds4_pool.hpp`; geprüft mit
`patch -p1 --dry-run` + cmp). Alle Schalter Default aus, alle live über `DS4_LIVE_TUNE`. Nichts an der Produktion
geändert, nichts auf GPUs/Port 8080 ausgeführt.

## Kurzfassung

| Hebel (live) | Bench-Ergebnis (echte Experten, Produktions-Pinning, ruhiger Host) | Empfehlung |
|---|---|---|
| `TLLX_LIVE_lane_small=24,64` | Aufruf mit 1 Experte p50 **319 → 261–263 µs (−17 %)**, 2 Experten **468–499 → 414–422 µs (−10…−15 %)**, ≥3 unverändert (gilt nur bis ne≤2) | im GPU-Fenster testen, Hauptkandidat |
| `TLLX_LIVE_reader_free=1` | Prompt-Reader liegen heute **auf Lane-CPUs** (6-12, 20-26). Mit Reader-Last dort: 1 Experte p50 312 → 512 µs (mittlere Last) bzw. → 952 µs (hohe Last); dieselbe Last auf freien SMT-Geschwistern (34-40, 48-54): 352 bzw. 454 µs. Leichte Last: kein Unterschied | testen bei gleichzeitigem Prompt-Lesen + Decode und im Prefill |
| `TLLX_LIVE_lane_steal=k` | bitgleich, neutral bei kleinen Aufrufen, 8 Experten −2…−4 % (nicht durchgehend) | optional |
| `TLLX_LIVE_lane_pause=n` | ≤3 %, im Rauschen | optional |
| `TLLX_LIVE_lane_workers=n` | n=12 (ohne SMT-Geschwister): ≥3 Experten +5…8 % langsamer | nur als Diagnose (könnte Dispatch-Threads Kerne freigeben) |

Alle Varianten bit-identisch: `--verify` 5 × 125 Aufrufe (Formen 1x1, 2x1, 3x2, 8x1, 4x3; mit steal/small/pause/
workers) gegen serielle Referenz, 0 Abweichungen (`verify.txt`).

## Befunde (Ist-Zustand, nur lesend erhoben)

1. **Gewichte**: alle 14.173 CPU-Experten (122,3 GB) liegen im tmpfs `/ram/experts` (Host-Volume
   `tllx_ds4_1214_ram_h`, 4-KiB-Seiten, kein `huge=`, `DS4_COPY_HUGETLB=0`, Arena-THP aus), Datei `<layer>.<part>`.
   Teil 0 eines Experten = Gate/Up-Zeilen [0,1152) + Down-Zeilen [0,2560) auf Node 0, Teil 1 die andere Hälfte auf
   Node 1. Gelesen in place über `MAP_SHARED` (keine anon-Kopien; AnonPages ~7 GB/Node). `move_pages` auf 48 Slots ×
   5 Layer × 2 Teile: Teil 0 100 % Node 0, Teil 1 98–100 % Node 1. `kernel.numa_balancing=0`. Die Lane ist damit
   bereits NUMA-lokal (jeder Node rechnet nur seinen Teil aus lokalem RAM); NUMA-Zuordnung ist kein Hebel mehr.
2. **Threads** (`/proc/<pid>/task/*`): `--cpu-threads 38`, `MAYA_DS4_CPU_LANE=smt`, cpuset 0-12,14-26,28-40,42-54.
   Pool 0: 18 Worker auf 1-12 + 28-33, dazu Service-Thread auf CPU 0 (hilft Pool 0, 28 ist sein SMT-Geschwister);
   Pool 1: 19 Worker auf 14-26 + 42-47. Also teilen sich 12 von 38 Lane-Threads paarweise einen Kern.
   SMT-Geschwister auf dl380 sind N und N+28; die Env-Liste `MAYA_DS4_CPU_LANE_CPUS` (0,14,1,15,…) nimmt N+14 an,
   wird aber bei 2 Pools ignoriert (`pools_for`: nur bei einem Pool) – harmlos, aber irreführend.
3. **Prompt-Reader auf Lane-CPUs**: die 2 × 7 Reader-Worker (`cp->readers`, `reader_core_order`) sind auf 12…6 und
   26…20 gepinnt – genau auf Lane-Worker-CPUs (die Annahme „hintere Kerne sind frei“ gilt bei smt/38 nicht).
   Frei sind nur 34-40 und 48-54. Wenn Reader arbeiten (Prompt neben Decode bei `--parallel 4`/READ_SHARE, Prefill mit
   CPU-Experten), teilen sie sich per Zeitscheibe die CPU mit einem Lane-Worker, der dabei ein Ticket hält.
4. **Kernel**: Single-Thread nt=1 (`kern.txt`): IQ1_S 1,8 GB/s, IQ1_S/IQ2_XXS 2,0–2,6, IQ2_XXS/IQ2_S 1,9–2,9,
   IQ2_XS 2,3–3,0 GB/s – heiß (Cache) und kalt (RAM) fast gleich ⇒ pro Kern rechengebunden. 19 Threads × ~2 GB/s
   ≈ Socket-Bandbreite (31–37 GB/s): Kerne und Speicher sind beide nahe am Limit, große Aufrufe laufen mit
   ~47–49 GB/s Gesamt (8 Experten). Keine Kernel-Änderung gemacht (andere Worker arbeiten an den IQ-Kerneln;
   Software-Prefetch `MAYA_DS4_IQ1_PF=1` ist bereits an).
5. **Wo die Zeit eines kleinen Aufrufs bleibt** (Bench-Phasen, 1 Experte, Produktions-Setup): erster Gate/Up-Job
   startet nach ~13 µs (XQ-Quant seriell), Gate/Up-Phase endet bei ~185–195 µs (18 Jobs à 64 Zeilen auf 19
   Threads – jeder Thread genau ein Job, die Jobs auf SMT-geteilten Kernen enden zuletzt), HQ +12–20 µs, Down-Phase
   ~85–140 µs. Der Wellen-Modus (`MAYA_DS4_LANE_WAVE=1`) wählt für ne≤2 Blöcke unter der Annahme gleich schneller
   Worker: ne=1 64/8, ne=2 **4**/16 Zeilen (576 Gate/Up-Tickets pro Node für 2 Experten). Kleinere Gate/Up-Blöcke
   (16–32) mit größeren Down-Blöcken (32–64) lassen die dynamischen Tickets die SMT-Asymmetrie ausgleichen.
6. Produktionsbezug: Lane ~38 ms/Schritt bei ~80 Aufrufen (A/B-Hälften × 40 Layer) ≈ 0,48 ms/Aufruf, 176 CPU-Picks
   pro Schritt ≈ 2,2 pro Aufruf – das sind genau die 1–2-Experten-Aufrufe, die `lane_small` beschleunigt; die Bench
   misst für 2x1 ~470–500 µs, passend zur Produktion.
7. Governor schedutil (nur berichtet). Host-Zeitscheiben-Ausreißer (max bis 20+ ms) in der Bench kommen von nice-19
   gegen Fremdlast; Tails (p99/max) der Bench sind deshalb nicht belastbar, p50/p90 über mehrere Runden schon.

## Änderungen (w10lane.patch)

Alle im Live-Tune-File (`/var/lib/docker/volumes/tllx_ds4_1214_slots/_data/live_tune.env`), Zeile entfernen = alter
Zustand; jede Änderung schreibt eine Logzeile `ds4: TLLX_LIVE_…`.

- `TLLX_LIVE_lane_small=<gu>,<down>[,<ne>]` (ds4_model.cu `cpu_experts_iq`): Aufrufe mit ≤ne Einträgen (Default 2)
  nehmen <gu> Gate/Up-Zeilen (Vielfaches von 4) und <down> Down-Zeilen (Vielfaches von 8) je Job statt der
  `lane_rows`-Wahl. Jede Zeile bleibt ihre eigene Summe ⇒ bitgleich. Empfehlung **24,64**.
- `TLLX_LIVE_reader_free=1`: Prompt-Reader-Pools werden live auf die CPUs ihres Nodes umgepinnt, die kein
  Lane-Worker/Service-Thread nutzt (berechnet beim Laden; hier dev0 → 40…34, dev1 → 54…48, sofern GPU0 an Node 0,
  GPU1 an Node 1 hängt), `=0` pinnt zurück. `Pool::repin()`. Reihenfolge/Inhalt der Jobs unverändert.
- `TLLX_LIVE_lane_steal=k` (ds4_pool.hpp): ein Lane-Pool-Thread ohne eigene Tickets nimmt Tickets der anderen Nodes,
  solange dort ≥k unvergeben sind (gleicher generationsgeprüfter CAS; Deadlock-frei, da nur nach Erschöpfung der
  eigenen Tickets und Jobs nur auf früher vergebene warten).
- `TLLX_LIVE_lane_pause=n`: idle Poll der Pool-Worker und `flow_until` machen n PAUSE statt 1.
- `TLLX_LIVE_lane_workers=n`: nur die ersten n Worker je Lane-Pool ziehen Tickets (Rest schläft; bei smt sind das
  zuerst die SMT-Geschwister); `lane_rows` rechnet mit der aktiven Zahl.
- Verworfen nach Messung: Wellenmodell mit Job-Overhead (Effekt war ein First-Touch-Artefakt der Bench), gesplittete
  Quant-Tickets (`qsplit`, +60 µs: mehr spinnende Threads auf SMT-Geschwistern). Nicht im Patch.

## Microbench `bench/lanebench.cpp`

Bildet den Flow-Pfad von `cpu_experts_iq` (DS4_LANE_XQ=1, LPT, WAVE wie Produktion; ohne q4x/iq1x-Recode-Cache) nach,
mit dem **Produktions-Kernelobjekt** `/cl3-build/.../ds4_iq_cpu.cpp.o` + `libmaya_kernels_cpu.a` + ggml-cpu aus
/cl3-build und dem `Pool` aus `/w10lane-src/src/ds4/ds4_pool.hpp`. Gewichte: echte Expert-Teile read-only aus dem
Produktions-tmpfs (`-v …/experts:/experts:ro`, `mmap PROT_READ`; vor dem Messen einmal pro Seite angefasst, da die
Engine ihre Seitentabellen längst gefüllt hat), 48 Slots × Layer 2/9/25/33/39 (alle Typkombinationen). Wegwerf-
Container mit Produktions-cpuset, `nice 19`, Produktions-Kernel-Env (`bench/kernel.env`). `bench/run.sh` verweigert bei
WINDOW.lock; `bench/ab.sh` läuft Konfigurationen verschränkt, nur ohne WINDOW.lock, ohne laufenden Compiler und mit
idle Engine. Optionen: `--cfg prod|nosmt|smtall|list:…`, `--small`, `--steal`, `--pause`, `--workers`, `--rb/--rd`,
`--rload <cpus> --rload-kb --rload-idle` (synthetische Reader-Last), `--verify`, `--kern`.
Bench-Binary sha256 61695b0e…7569 (`/w10lane-bench/lanebench`, Kopie `dl380:/root/claude24/w10lane/lanebench`).

Ergebnisse: `ab-summary.txt` (Mediane über 3–4 verschränkte Runden), Rohdaten `ab2.txt`…`ab6.txt`, `kern.txt`,
`verify.txt`. Auszug (µs, mean/p50/p90, prod = heutiges Verhalten):

```
ab4  prod           1x1 327.8/327.4/371.6 | 2x1 508.2/498.8/583.8 | 3x1 601.5/602.4/717.8 | 8x1 1488.8/1550.5/1763.1
ab4  small 24,64    1x1 274.1/263.1/349.5 | 2x1 422.4/421.9/521.6 | 3x1 584.5/607.9/707.0 | 8x1 1476.7/1559.0/1756.4
ab6  prod                             1x1 315.9/311.2/371.0 | 2x1 484.6/472.4/567.0 | 8x1 1460.2/1516.8/1770.3
ab6  Reader-Last auf 6-12,20-26 (1MB/1ms)  1x1 518.5/511.7/642.9 | 2x1 707.0/668.0/844.8 | 8x1 1748.3/1850.0/2154.0
ab6  dieselbe Last auf 34-40,48-54         1x1 357.4/351.9/409.8 | 2x1 541.8/521.6/638.9 | 8x1 1678.8/1773.7/2040.2
```

## Erwarteter Gewinn (Schätzung, nicht gemessen in Produktion)

`lane_small=24,64`: −55…−75 µs pro 1–2-Experten-Aufruf; bei ~80 Aufrufen/Schritt überwiegend dieser Größe
≈ −4…−6 ms Lane-Zeit pro Schritt (−10…−15 % von 38 ms). Wie viel davon als GPU-Wartezeit (heute 4,8 ms Mittel,
p90 ~11 ms) wegfällt, hängt davon ab, wie oft die Lane auf dem kritischen Pfad liegt – Obergrenze die volle Ersparnis
an späten Aufrufen. `reader_free`: nur wirksam, wenn Reader parallel zur Lane arbeiten; dann kann es die großen
Ausreißer (Ticket-Halter in fremder Zeitscheibe) entfernen – plausible Teilursache des p90 von ~11 ms, unbewiesen.

## Testplan GPU-Fenster (Integrator)

1. Binary a00aa7c0… mit unverändertem live_tune starten: Parität wie üblich (alle Schalter aus ⇒ identischer Pfad).
2. Warm, dann ABAB je ≥10 min: A ohne, B mit `TLLX_LIVE_lane_small=24,64`. Messen: anatomy `cpu_lane_ms`, GPU-Wait
   auf die Lane (Mittel/p90), tok/s, verify-Token identisch. Optional parallel `DS4_IQ_STATS_EVERY=128` (live) –
   `iq_wall … pool_us` nach `ne` getrennt vergleichen (erwartet ne=1/2 ~−15 %).
3. `TLLX_LIVE_reader_free=1`: Logzeile prüfen (`dev0: 40 39 … 34 dev1: 54 … 48`); Szenario lange Prompt-Lesung
   neben laufender Antwort (`--parallel`), Lane-Wait-p90 und Prefill-tok/s A/B. Danach `=0` (Rückpinnen).
4. Optional einzeln: `lane_steal=1`, `lane_pause=16`, `lane_workers=12` (Letzteres: beobachten, ob layers_ms/head_ms
   sinken, weil Dispatch-Threads freie Kerne bekommen; Lane selbst wird bei ≥3 Experten langsamer).
Rückweg: Zeilen aus dem Live-Tune-File löschen (wirkt nach ≤2 s), oder altes Binary.

## Risiken / Grenzen

- Bench ist ein Nachbau des Flow-Pfads (Ticketreihenfolge 1:1 aus `cpu_experts_iq` übernommen), nicht die
  Engine-Funktion selbst; Kernel sind die Produktionsobjekte. q4x/iq1x-Recode-Zeilen (2 GiB Cache, 161 Experten)
  nicht abgedeckt – sie sehen in Produktion über den Wellenmodus bereits beliebige 4er/8er-Zeilenbereiche.
- `lane_small` ändert nur die Jobgröße. Bei anderen Thread-Zahlen/Hosts kann 24,64 schlechter sein (live prüfen).
- `reader_free` berechnet die freien CPUs aus der Lane-Konfiguration beim Laden; nach `tune_lane`-Wechsel (nur ohne
  `MAYA_DS4_CPU_LANE`) veraltet. Reader teilen dann Kerne (nicht CPUs) mit Lane-Workern.
- `lane_steal`: Fremd-Node-Jobs lesen remote (QPI); laut Bench kein Gewinn bei kleinen Aufrufen.
- Bench-Tails (p99/max) durch nice-19-Zeitscheiben verfälscht; Aussagen stützen sich auf p50/p90.
