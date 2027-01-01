#!/usr/bin/env bash
# Run from a clean environment with four available cores on one socket.
# Pass the Wave 20 and candidate ds4_lane_bench paths and a new output directory.
# To run the follow-up, also pass the first candidate (fda72c1) as argument 4.
set -euo pipefail
control=${1:?Wave 20 ds4_lane_bench}
candidate=${2:?candidate ds4_lane_bench}
out=${3:?output directory}
data=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"

export MAYA_IQ1S_MULTI=1 MAYA_DS4_LANE_WAVE=1 MAYA_DS4_ROWS_FEW=1
export MAYA_DS4_IQ1_FAST=1 MAYA_DS4_IQ1_PF=1 MAYA_DS4_IQ1_FAST8=1 MAYA_DS4_Q8K_FAST=1
export MAYA_DS4_IQ1_ONE=1 MAYA_DS4_IQ2_ONE=1 MAYA_DS4_IQ2_FAST=1
export MAYA_DS4_IQ2_SELECTIVE=1 MAYA_DS4_IQ1_LUT=1

replay() (
    local exe=$1 mode=$2 seed=$3 mb=$4 name=$5
    shift 5
    export MAYA_DS4_ROWS_WIDE=1 MAYA_DS4_IQ1X_PF=1 MAYA_DS4_IQ1X_PAIR=1
    local args=(--replay "$data/ds4_8slot_40L.txt" --seed "$seed" --steps 2 --threads 4
                --warmup-s 0.1 --experts-per-layer 7 --nt-gate --recode-mb "$mb")
    case "$mode" in
        base)
            export MAYA_DS4_ROWS_WIDE=0 MAYA_DS4_IQ1X_PF=0 MAYA_DS4_IQ1X_PAIR=0
            args+=(--recode only_q3x --recode-policy prof) ;;
        prof)
            args+=(--recode only_q3x --recode-policy prof --w15 lane_q3x=2,lane_pack=1) ;;
        gain)
            args+=(--recode q3x_iq1x --recode-policy gain --recode-gain "$data/calibrated.csv"
                   --w15 lane_q3x=2,lane_pack=1) ;;
        raw) args+=(--recode none --w15 lane_pack=1) ;;
        *) exit 2 ;;
    esac
    "$exe" "${args[@]}" --json "$out/$name.jsonl" "$@" > "$out/$name.txt"
)

compare() {
    local group=$1 first=$2 seed=$3 mb=$4 a=$5 b=$6 reference=${7:-$control} arm
    for arm in A B B A; do
        if [[ $arm == A ]]; then
            replay "$reference" "$a" "$seed" "$mb" "$group-$first-A"
        else
            replay "$candidate" "$b" "$seed" "$mb" "$group-$first-B"
        fi
        first=$((first+1))
    done
}

if [[ $# == 4 ]]; then
    replay "$candidate" gain 1 246 final-check --check
    compare final-base 1 1 246 base base
    compare final-gain 1 1 246 gain gain
    compare final-incremental 1 1 246 prof prof "$4"
    compare final-tuned 1 1 246 base gain
    compare final-prof 1 29 246 prof prof
    replay "$candidate" base 1 246 final-switch --abba 'lane_q3x=0;lane_q3x=2'
    exit 0
fi

replay "$control" base 1 246 control-check --check
replay "$candidate" gain 1 246 candidate-check --check
compare abba-80 1 1 80 base gain
compare abba-246 5 1 246 base gain
replay "$candidate" gain 1 246 pack-compare --abba 'lane_pack=0;lane_pack=1'
replay "$candidate" prof 1 246 same-plan
replay "$candidate" raw 1 246 raw-wide
compare matched 1 1 246 gain gain
compare prof 1 29 246 prof prof
compare asis 1 1 246 base base
replay "$candidate" base 1 246 q3-compare --abba 'lane_q3x=0;lane_q3x=2'
replay "$control" base 1 246 q3-old --abba 'lane_q3x=0;lane_q3x=2'
