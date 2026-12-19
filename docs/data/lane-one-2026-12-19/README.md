# Ein Token auf Broadwell, 19.12.2026

CPU-Build auf Xeon E5-2680 v4 mit GCC 13, Release, jeweils drei Threads für Build und Messung. Der Testcontainer hatte 6 GiB und drei CPUs. Andere Last lief weiter. Aus dem Verzeichnis `engine` mit einem lokalen llama.cpp-Checkout unter `/llama.cpp`:

```sh
cmake -S . -B b -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=OFF \
  -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON -DMAYA_PORTABLE=OFF \
  -DMAYA_GGML_DIR=/llama.cpp -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_C_FLAGS=-march=broadwell -DCMAKE_CXX_FLAGS=-march=broadwell
nice -n 19 ninja -C b -j3 ds4_lane_bench ds4_iq1_fast_test ds4_iq2_rows_test
nice -n 19 b/ds4_iq1_fast_test
MAYA_DS4_IQ2_FAST=1 MAYA_DS4_IQ2_SELECTIVE=1 MAYA_DS4_IQ2_ONE=1 nice -n 19 b/ds4_iq2_rows_test
bash ../docs/data/lane-one-2026-12-19/replay.sh
```

[Ausgangsdaten](../night-2026-12-19/census-261219-015709.csv) aus 5.141 Schritten. Census v1 liefert Summen, aus denen das Werkzeug die Histogramme schätzt. Das Replay erzeugt mit Seed 19 eine feste Folge und synthetische Gewichte. Ein Teil, kein Recode-Cache, keine GPU. Die 379 MiB Gewichte passen nicht in den L3-Cache. Die Namen iq1, iq2 und both bezeichnen jeweils die zusätzlich aktivierten Schalter in B. Die Logs enthalten die einzelnen Paarverhältnisse und Zeiten nach Format. JSONL enthält die Segmentzeiten, Ausgabe-Hashes und Zusammenfassungen. Der Quotient je Paar vergleicht die Mediane der Schrittzeiten in benachbarten Segmenten. Sein Median kann vom Quotienten der beiden Gesamtmediane abweichen.

## Verworfener Vorversuch

In [exploratory](exploratory/) bezeichnet `iq1_one` noch den Versuch, in den bisherigen IQ1_PF-Zeilen vier Grid-Werte mit Broadcasts und Blends zusammenzusetzen. Bei fünf Schritten und zwei Runden lag das mediane Verhältnis B/A bei 0,999. Der Code ist verworfen. Die [Einzelmessungen](exploratory/micro.txt) zeigen pro Durchgang den besten Wert und den Median für einen Token. Der vorhandene `iq1_fast` packte Q8 einmal je Zeilenjob und brauchte 7,56–7,68 ns/Block gegenüber 7,93–8,12 bei `iq1_s_pf`. Daher verwendet die endgültige Variante diesen Kern nur bei einem Token und Breite 5120. Für IQ2_XXS ist `fast` der bisherige Down-Kern und `def` der Aufruf über den Dispatch mit IQ2_ONE. Die direkten Messungen liefen dreimal mit denselben Umgebungsvariablen wie im Replay.

```sh
nice -n 19 b/ds4_iq1_fast_test --bench --threads 3 --k 5120 --nts 1 --kinds iq1_s_pf,iq1_fast --reps 15
MAYA_DS4_IQ2_ONE=1 nice -n 19 b/ds4_iq2_rows_test --bench --threads 3 --formats xxs --nt 1 --kernels fast,def --width 2304
```
