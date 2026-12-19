#!/usr/bin/env bash
# Aus engine/ starten. Die Benchmarks liegen in b/.
set -eu
python3 tools/ds4_lane_census.py ../docs/data/night-2026-12-19/census-261219-015709.csv --export-profile profile.txt
set -- iq1 iq2 both
export MAYA_IQ1S_MULTI=1 MAYA_DS4_IQ1_PF=1 MAYA_DS4_IQ2_FAST=1 MAYA_DS4_IQ2_SELECTIVE=1 MAYA_IQ2S_V1=1 OMP_NUM_THREADS=1
a=iq1s_rows=0,iq1_one=0,iq2_one=0
for arm in "$@"; do
    case "$arm" in
        iq1) b=iq1s_rows=0,iq1_one=1,iq2_one=0 ;;
        iq2) b=iq1s_rows=0,iq1_one=0,iq2_one=1 ;;
        both) b=iq1s_rows=0,iq1_one=1,iq2_one=1 ;;
    esac
    timeout 240 nice -n 19 b/ds4_lane_bench --replay profile.txt --threads 3 --parts 1 --steps 9 --seed 19 --warmup-s 4 --rounds 3 --abba "$a;$b" --json "$arm.jsonl" >"$arm.log"
    grep -E '^  total |^  median |^    n 1 |^    iq1_s.*xxs|^replay:' "$arm.log" |head -12
done
