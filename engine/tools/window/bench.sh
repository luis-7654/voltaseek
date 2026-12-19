#!/usr/bin/env bash
# claude24 bench toolkit wrapper on dl380 (run as root on the host: dl380 'LABEL=x bash /root/claude24/bench/bench.sh ...').
# Everything runs in throwaway python:3.14-slim containers; the host only cuts the engine log slice.
#
#   bench.sh agentrun  [agentrun.py args]        one real agent client           -> results/$LABEL-agentrun.json (+ engine)
#   bench.sh multiload [multiload.py run args]   N concurrent clients (--clients) -> results/$LABEL-ml.json (+ engine merge)
#   bench.sh sweep "1 2 4 6" [multiload args]    one multiload a client count, PAUSE s between -> $LABEL-n<N>-ml.json
#   bench.sh trace summarize|compare [args]      trace.py (paths: /b = this dir, /w = /root/ds4-bench read-only)
#   bench.sh charts timeline|steps|slots [args]  charts.py -> PNG (paths as above)
#   bench.sh enginelog FILE                      per-request engine summary of a log slice
#   bench.sh mocktest                            offline self-test (sandbox, mock server, multiload, trace, charts)
# Env: LABEL (required for agentrun/multiload/sweep), CSV (default results/timeline.csv), PAUSE (sweep, default 60),
#      CHECK_LOCK=1 (refuse while /root/claude24/WINDOW.lock exists - for worker test calls),
#      CPUSET (default 13,27, the bench cores of /root/ds4-bench/.run_bench.sh), KEY (API key file).
set -euo pipefail
B=/root/claude24/bench
W=/root/ds4-bench
KEY=${KEY:-/root/.config/homelab/tllx-container-candidate/strata/api-key}
CPUSET=${CPUSET:-13,27}
mkdir -p "$B/results"
log(){ printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
img=python:3.14-slim
off(){ docker run --rm --network none --cpus 2 -v "$B:/b" -v "$W:/w:ro" -e PYTHONPATH=/b/.pylib -w /b "$img" "$@"; }
eng_lines(){ docker exec tllx-strata sh -c 'tr "\r" "\n" < /tmp/maya-ds4-engine.log | wc -l'; }
eng_slice(){ docker exec tllx-strata sh -c 'tr "\r" "\n" < /tmp/maya-ds4-engine.log' | tail -n +"$(($1 + 1))" > "$2"; }
live(){  # live client container against the engine (same network/limits as .run_bench.sh)
  if [[ ${CHECK_LOCK:-0} == 1 && -e /root/claude24/WINDOW.lock ]]; then log "ABBRUCH: WINDOW.lock existiert"; exit 3; fi
  [[ $(docker inspect -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' tllx-strata) == "running healthy" ]] \
    || { log "ABBRUCH: tllx-strata nicht healthy"; exit 1; }
  docker run --rm --network container:tllx-inference-net --cpuset-cpus "$CPUSET" --memory 2g \
    -v "$B:/b" -v "$W:/w:ro" -v "$KEY:/run/key:ro" -w /b "$img" python3 -I "$@"
}
cmd=${1:?subcommand}; shift
case $cmd in
  agentrun)
    : "${LABEL:?LABEL=<name>}"
    n0=$(eng_lines); log "agentrun $LABEL auf $(docker inspect -f '{{.Config.Image}}' tllx-strata)"
    live /b/agentrun.py --url http://127.0.0.1:8080/v1 --api-key-file /run/key --label "$LABEL" \
      --csv "/b/results/${CSV:-timeline.csv}" --out "/b/results/$LABEL-agentrun.json" "$@" | tail -1
    eng_slice "$n0" "$B/results/$LABEL-agentrun-engine.log"
    off python3 -I /b/enginelog.py "/b/results/$LABEL-agentrun-engine.log" ;;
  multiload)
    : "${LABEL:?LABEL=<name>}"
    n0=$(eng_lines); log "multiload $LABEL auf $(docker inspect -f '{{.Config.Image}}' tllx-strata)"
    live /b/multiload.py run --url http://127.0.0.1:8080/v1 --api-key-file /run/key --label "$LABEL" \
      --csv "/b/results/${CSV:-timeline.csv}" --out "/b/results/$LABEL-ml.json" --quiet "$@" | tail -1
    eng_slice "$n0" "$B/results/$LABEL-ml-engine.log"
    off python3 -I /b/multiload.py merge --result "/b/results/$LABEL-ml.json" --engine-log "/b/results/$LABEL-ml-engine.log" ;;
  sweep)
    : "${LABEL:?LABEL=<name>}"; ns=${1:?"client counts, e.g. \"1 2 4\""}; shift
    base=$LABEL
    for n in $ns; do
      LABEL="$base-n$n" bash "$0" multiload --clients "$n" "$@"
      [[ $n == "${ns##* }" ]] || sleep "${PAUSE:-60}"
    done
    files=(); for n in $ns; do files+=("/b/results/$base-n$n-ml.json"); done
    log "slots chart"; off python3 -I /b/charts.py slots "${files[@]}" --out "/b/results/$base-slots.png" ;;
  trace)  off python3 -I /b/trace.py "$@" ;;
  charts) off python3 -I /b/charts.py "$@" ;;
  enginelog) off python3 -I /b/enginelog.py "$@" ;;
  mocktest)
    off sh -c 'set -e; cd /b/test; mkdir -p out; python3 -I test_sandbox.py >/tmp/sb.log; tail -1 /tmp/sb.log
      python3 -I /b/mockserver.py --port 18080 --log /tmp/mock.log --speed 4 & sleep 1
      for n in 1 2 4; do : > /tmp/mock.log; python3 -I /b/multiload.py run --url http://127.0.0.1:18080/v1 --no-receipts --clients $n \
        --duration 5 --label mock-n$n --out /tmp/ml$n.json --csv /tmp/tl.csv --quiet >/dev/null
        python3 -I /b/multiload.py merge --result /tmp/ml$n.json --engine-log /tmp/mock.log | cut -c1-160; done
      python3 -I /b/trace.py compare --a synth-a.log --b synth-b.log --group mode --json /tmp/tc.json >/dev/null
      python3 -I /b/charts.py slots /tmp/ml1.json /tmp/ml2.json /tmp/ml4.json --out /b/test/out/slots.png
      python3 -I /b/charts.py timeline /tmp/tl.csv --by client --window 0.1 --out /b/test/out/timeline.png
      python3 -I /b/charts.py steps /tmp/tc.json --out /b/test/out/steps.png
      python3 -I /b/charts.py steps /tmp/tc.json --parts --out /b/test/out/steps-parts.png
      echo MOCKTEST OK' ;;
  *) echo "unknown: $cmd" >&2; exit 2 ;;
esac
