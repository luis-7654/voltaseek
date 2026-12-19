#!/usr/bin/env bash
# cpu_lane_campaign.sh - reproducible offline timing campaign for the CPU expert lane.
#
# Runs on the Broadwell box (2 sockets x 14 cores, NUMA nodes 0/1). No GPU and
# no model are needed: the lane is replayed from a recorded profile.
#
# Usage:
#   engine/tools/ds4/cpu_lane_campaign.sh <bin-dir> <out-dir> [--profile FILE] [--quick] [--dry-run]
#
#   <bin-dir>   Directory holding ds4_lane_bench, ds4_iq1_fast_test and
#               ds4_iq2_rows_test (a CPU build dir, or the unpacked CI artifact
#               ds4-cpu-benches).
#   <out-dir>   Created if missing. All raw output goes here: one NAME.txt and
#               (for replay runs) one NAME.jsonl per run, plus env.txt,
#               exit_codes.txt, gain14.csv and summary.txt.
#   --profile   Replay profile. Default: engine/tests/data/ds4_lane_profile_ci.txt.
#               A real profile comes from:
#               python3 engine/tools/ds4_lane_census.py census.csv --export-profile prof.txt
#   --quick     Smoke test: warm-up 5 s and 1 round (default: warm-up 65 s, 2 rounds).
#   --dry-run   Print every command instead of running it.
#
# Steps:
#   1. Correctness (aborts with exit 2 before any timing if one fails).
#   2. Replay ABBA comparisons, pinned with numactl (one socket, both sockets, one thread).
#   3. Kernel microbenchmarks (informational).
#   4. Gain table for MAYA_DS4_Q4X_GAIN (gain14.csv).
#   5. Summary of the B/A median per replay run.
#
# Exit codes: 0 all good, 1 one or more timing runs failed, 2 correctness failed,
#             64 usage error, 66 missing binary or profile.
#
# Full timing takes about 40 minutes; use --dry-run to inspect the commands first.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROFILE="$SCRIPT_DIR/../../tests/data/ds4_lane_profile_ci.txt"

usage() {
    sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# --- Argument parsing -------------------------------------------------------

BIN_ARG=""
OUT=""
PROF="$DEFAULT_PROFILE"
QUICK=0
DRY_RUN=0

while (( $# > 0 )); do
    case "$1" in
        --profile)
            if (( $# < 2 )); then
                echo "error: --profile needs a file argument" >&2
                exit 64
            fi
            PROF="$2"
            shift 2
            ;;
        --quick)   QUICK=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 64
            ;;
        *)
            if [[ -z "$BIN_ARG" ]]; then
                BIN_ARG="$1"
            elif [[ -z "$OUT" ]]; then
                OUT="$1"
            else
                echo "error: unexpected argument: $1" >&2
                usage >&2
                exit 64
            fi
            shift
            ;;
    esac
done

if [[ -z "$BIN_ARG" || -z "$OUT" ]]; then
    echo "error: <bin-dir> and <out-dir> are required" >&2
    usage >&2
    exit 64
fi

# --- Checks -----------------------------------------------------------------

BIN="${BIN_ARG%/}"
if [[ ! -d "$BIN" ]]; then
    echo "error: bin dir not found: $BIN" >&2
    exit 66
fi
for exe in ds4_lane_bench ds4_iq1_fast_test ds4_iq2_rows_test; do
    if [[ ! -f "$BIN/$exe" ]]; then
        echo "error: missing binary in bin dir: $BIN/$exe" >&2
        echo "       expected ds4_lane_bench, ds4_iq1_fast_test and ds4_iq2_rows_test" >&2
        exit 66
    fi
done
if [[ ! -f "$PROF" ]]; then
    echo "error: replay profile not found: $PROF" >&2
    exit 66
fi
if ! command -v numactl >/dev/null 2>&1; then
    if (( DRY_RUN == 0 )); then
        echo "error: numactl not found in PATH (required for NUMA-pinned runs)" >&2
        exit 66
    fi
    echo "warning: numactl not found in PATH (a real run would fail here)" >&2
fi

# --- Run settings -----------------------------------------------------------

if (( QUICK )); then
    WARMUP=5
    ROUNDS=1
else
    WARMUP=65
    ROUNDS=2
fi

# Environment shared by all runs. No bench lock is taken.
export MAYA_DS4_IQ2_SELECT='xxs:5-16|xs:2-16|s:5,7-16'

# Live switch sets for ds4_lane_bench --abba.
Z="iq1_lut=0,iq2_fast=0,iq1_pf=0,iq1x_pf=0"
OWN="$Z,iq1s_rows=1,iq1_fast=0,iq1_fast8=0,iq2_fast2=0"
GGML="$Z,iq1s_rows=0,iq1_fast=0,iq1_fast8=0,iq2_fast2=0"
CAND="$Z,iq1s_rows=1,iq1_fast=1,iq1_fast8=1,iq2_fast2=1"
IQ1="$Z,iq1s_rows=1,iq1_fast=1,iq1_fast8=1,iq2_fast2=0"
IQ2="$Z,iq1s_rows=1,iq1_fast=0,iq1_fast8=0,iq2_fast2=1"
PF="$Z,iq1s_rows=1,iq1_fast=1,iq1_fast8=1,iq2_fast2=1,iq1_pf=1"

# --- Helpers ----------------------------------------------------------------

FAILED=()
RUN_NAMES=()   # replay run names, in order, for the summary

# run_t NAME CMD [ARGS...]
# Runs the command, tees stdout+stderr to $OUT/NAME.txt, records the exit code
# and continues on failure. In dry-run mode it only prints the command.
run_t() {
    local name="$1"
    shift
    if (( DRY_RUN )); then
        printf '[%s]' "$name"
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    echo ">>> $name"
    local rc=0
    "$@" 2>&1 | tee "$OUT/$name.txt" || rc=$?
    echo "$name $rc" >> "$OUT/exit_codes.txt"
    if (( rc != 0 )); then
        echo "!!! FAIL: $name (exit $rc)" >&2
        FAILED+=("$name")
    fi
    return 0
}

# Print a line in dry-run mode, or nothing otherwise, for non-timed actions.
note() {
    if (( DRY_RUN )); then
        printf '%s\n' "$*"
    fi
}

# Count of failures so far (used to stop after correctness).
fail_count() {
    echo "${#FAILED[@]}"
}

# --- Output directory and environment record --------------------------------

if (( DRY_RUN )); then
    note "# dry run: no output is written; would create $OUT"
else
    mkdir -p "$OUT"
    : > "$OUT/exit_codes.txt"
    {
        echo "== campaign"
        echo "script: $SCRIPT_DIR/cpu_lane_campaign.sh"
        echo "bin_dir: $BIN"
        echo "out_dir: $OUT"
        echo "profile: $PROF"
        echo "mode: $( (( QUICK )) && echo quick || echo full ) warmup_s=$WARMUP rounds=$ROUNDS"
        echo "bench_lock: none"
        echo
        echo "== exported environment"
        echo "MAYA_DS4_IQ2_SELECT=$MAYA_DS4_IQ2_SELECT"
        echo "== per-command environment (set only where the step needs it)"
        echo "MAYA_FORCE_AVX2=1 (ds4_iq1_fast_test correctness)"
        echo "MAYA_DS4_IQ2_FAST2=1 (ds4_iq2_rows_test correctness)"
        echo "MAYA_DS4_IQ1_LUT=1 (ds4_iq1_fast_test --bench)"
        echo
        echo "== uname -a"
        uname -a
        echo
        echo "== lscpu"
        lscpu 2>&1 || echo "lscpu unavailable"
        echo
        echo "== numactl -H"
        numactl -H 2>&1 || echo "numactl unavailable"
        echo
        echo "== git"
        git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo "not inside a git repo"
        echo
        echo "== date -u"
        date -u
    } > "$OUT/env.txt"
fi

# --- Step 1: correctness ----------------------------------------------------

note "# step 1: correctness"
run_t check_ggml_cand numactl -N0 -m0 "$BIN/ds4_lane_bench" --replay "$PROF" --threads 4 --steps 5 \
    --warmup-s 0 --check --abba "$GGML;$CAND" --rounds 1
run_t check_own_pf numactl -N0 -m0 "$BIN/ds4_lane_bench" --replay "$PROF" --threads 4 --steps 5 \
    --warmup-s 0 --check --abba "$OWN;$PF" --rounds 1
run_t check_iq1_fast env MAYA_FORCE_AVX2=1 "$BIN/ds4_iq1_fast_test"
run_t check_iq2_rows env MAYA_DS4_IQ2_FAST2=1 "$BIN/ds4_iq2_rows_test"

if (( DRY_RUN == 0 )) && (( ${#FAILED[@]} > 0 )); then
    echo "correctness failed; no timing was run. See $OUT/check_*.txt" >&2
    exit 2
fi

# --- Step 2: replay ABBA comparisons ----------------------------------------

# replay NAME "A;B" NUMACTL_ARGS... -- BENCH_THREADS PARTS STEPS
# Each run is an --abba comparison of two arm sets, written to NAME.txt and NAME.jsonl.
replay() {
    local name="$1" arms="$2"
    shift 2
    local -a pin=()
    while (( $# > 0 )) && [[ "$1" != "--" ]]; do
        pin+=("$1")
        shift
    done
    shift   # drop "--"
    local threads="$1" parts="$2" steps="$3"
    RUN_NAMES+=("$name")
    run_t "$name" numactl "${pin[@]}" "$BIN/ds4_lane_bench" --replay "$PROF" \
        --threads "$threads" --parts "$parts" --steps "$steps" \
        --seed 1 --warmup-s "$WARMUP" --rounds "$ROUNDS" \
        --abba "$arms" --json "$OUT/$name.jsonl"
}

note "# step 2: replay ABBA/BAAB, one socket (node 0)"
S1=(-N0 -m0 --)
replay s14_ggml_cand "$GGML;$CAND" "${S1[@]}" 14 1 100
replay s14_own_cand  "$OWN;$CAND"  "${S1[@]}" 14 1 100
replay s14_own_iq1   "$OWN;$IQ1"   "${S1[@]}" 14 1 100
replay s14_own_iq2   "$OWN;$IQ2"   "${S1[@]}" 14 1 100
replay s14_cand_pf   "$CAND;$PF"   "${S1[@]}" 14 1 100

note "# step 2: replay ABBA/BAAB, both sockets (nodes 0,1)"
S2=(-N0,1 -m0,1 --)
replay s28_ggml_cand "$GGML;$CAND" "${S2[@]}" 28 2 100
replay s28_own_cand  "$OWN;$CAND"  "${S2[@]}" 28 2 100

note "# step 2: replay ABBA/BAAB, one thread (core 2)"
T1=(-C 2 -m0 --)
replay t1_ggml_cand "$GGML;$CAND" "${T1[@]}" 1 1 20
replay t1_own_cand  "$OWN;$CAND"  "${T1[@]}" 1 1 20

# --- Step 3: kernel microbenchmarks (informational) -------------------------

note "# step 3: kernel microbenchmarks"
run_t bench_iq1_fast_lut env MAYA_DS4_IQ1_LUT=1 numactl -N0 -m0 "$BIN/ds4_iq1_fast_test" --bench --threads 14
run_t bench_iq2_rows numactl -N0 -m0 "$BIN/ds4_iq2_rows_test" --bench --threads 14

# --- Step 4: gain table -----------------------------------------------------

note "# step 4: gain table"
run_t gain14 numactl -N0 -m0 "$BIN/ds4_lane_bench" --gain-calibrate "$OUT/gain14.csv" --threads 14

# --- Step 5: summary --------------------------------------------------------

note "# step 5: summary"
if (( DRY_RUN )); then
    note "# would write $OUT/summary.txt with the last '  median' line of each replay run"
else
    {
        echo "B/A median per replay run (last '  median' line in NAME.txt)"
        for name in "${RUN_NAMES[@]}"; do
            line="$(grep '^  median' "$OUT/$name.txt" 2>/dev/null | tail -n 1 || true)"
            if [[ -z "$line" ]]; then
                line="(no median line; see $OUT/$name.txt)"
            fi
            printf '%-16s %s\n' "$name" "$line"
        done
    } | tee "$OUT/summary.txt"
fi

# --- Result -----------------------------------------------------------------

if (( DRY_RUN )); then
    exit 0
fi

if (( $(fail_count) > 0 )); then
    echo
    echo "FAILED timing runs (${#FAILED[@]}):"
    for name in "${FAILED[@]}"; do
        echo "  - $name"
    done
    exit 1
fi

echo "campaign complete: $OUT"
exit 0
