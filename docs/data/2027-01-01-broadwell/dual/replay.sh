#!/usr/bin/env bash
# For an idle, dedicated dual-socket benchmark machine. Set affinity externally.
set -euo pipefail
a=${1:?Wave 20 CPU benchmark}
b=${2:?candidate benchmark}
out=${3:?new output directory}
data=$(cd "$(dirname "$0")/.." && pwd)
mkdir "$out"
export MAYA_IQ1S_MULTI=1 MAYA_DS4_LANE_WAVE=1 MAYA_DS4_POOL_FETCH=1
export MAYA_DS4_IQ1_FAST=1 MAYA_DS4_IQ1_PF=1 MAYA_DS4_IQ1_FAST8=1 MAYA_DS4_Q8K_FAST=1
export MAYA_DS4_IQ1_ONE=1 MAYA_DS4_IQ2_ONE=1 MAYA_DS4_IQ2_FAST=1
export MAYA_DS4_IQ2_SELECTIVE=1 MAYA_DS4_IQ1_LUT=1 MAYA_DS4_ROWS_FEW=1
run() (
    local key=$1 arm=$2 seed=$3 steps=$4 mode=$5 exe=$a
    shift 5
    if [[ $arm == B ]]; then exe=$b; fi
    local args=(--replay "$data/ds4_8slot_40L.txt" --steps "$steps" --threads 38 --parts 2
                --smt --first-touch --act-local --warmup-s 0.8 --seed "$seed"
                --experts-per-layer 7 --nt-gate --recode-mb 246 --json "$out/$key.jsonl")
    if [[ $mode == gain ]]; then
        export MAYA_DS4_ROWS_WIDE=1 MAYA_DS4_IQ1X_PF=1 MAYA_DS4_IQ1X_PAIR=1
        args+=(--recode q3x_iq1x --recode-policy gain --recode-gain "$data/calibrated.csv"
               --w15 lane_q3x=2,lane_pack=1)
    else
        export MAYA_DS4_ROWS_WIDE=0 MAYA_DS4_IQ1X_PF=0 MAYA_DS4_IQ1X_PAIR=0
        args+=(--recode only_q3x --recode-policy prof)
    fi
    "$exe" "${args[@]}" "$@" > "$out/$key.txt"
)
group() {
    local name=$1 order=$2 seed=$3 steps=$4 mode=$5 i arm
    for i in 0 1 2 3; do
        arm=${order:i:1}
        run "$name-$((i+1))-$arm" "$arm" "$seed" "$steps" "$mode"
    done
}
run A-check A 1 2 base --check
run B-check B 1 2 base --check
group base01 ABBA 1 2 base
group base02 BAAB 29 4 base
group gain01 ABBA 1 2 gain
python3 "$data/limits/summary.py" "$out"
