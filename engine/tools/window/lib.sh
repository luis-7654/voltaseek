# claude24 window library (sourced after ../common.sh on dl380).  24-h optimisation run, Go Luis 19.12.2026 12:32 UTC.
# Fence/drain/dump/backup like gate-window2.sh; adds: image deploy, live-tune overlays, parity probe, traced benches.
C=/srv/stacks/tllx-deepseek/compose.gitops.yaml
LC=/etc/tllx/engine-lifecycle.json
LT=/var/lib/docker/volumes/tllx_ds4_1214_slots/_data/live_tune.env
R=/root/ds4-bench/results
BK=/root/ds4-backup-${W:?}
CL=/root/claude24
wait_healthy(){
  for i in $(seq 1 180); do
    [[ $(health tllx-strata) == "running healthy" ]] && return 0
    [[ $(docker inspect -f '{{.State.Running}}' tllx-strata 2>/dev/null) == true ]] || { log "Engine beendet"; docker logs --tail 30 tllx-strata 2>&1 | cut -c1-200; return 2; }
    sleep 5; done; return 1; }
drain(){
  local quiet=0
  for i in $(seq 1 1800); do
    a=$(state | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["active_jobs"]+d["active_holds"])')
    if [[ $a == 0 ]]; then quiet=$((quiet+1)); else quiet=0; fi
    (( i % 30 == 1 )) && log "drain: $a aktiv"
    (( quiet >= 2 )) && return 0
    sleep 2
  done; return 1; }
settle(){ wait_healthy || return 1; for i in $(seq 1 60); do docker exec tllx-strata test -s /tmp/tllx-prewarm.json 2>/dev/null && break; sleep 5; done; sleep 20; }
swap(){ install -m 644 "$1" "$C.next"; install -m 600 "$2" "$LC.next"; mv -f "$C.next" "$C"; mv -f "$LC.next" "$LC"
  docker compose -f "$C" up -d --no-deps --pull never --force-recreate deepseek 2>&1 | tail -1; }
backup(){ mkdir -m 700 "$BK"; cp -a "$C" "$BK/compose.gitops.yaml"; cp -a "$LC" "$BK/engine-lifecycle.json"; cp -a "$LT" "$BK/live_tune.env"
  state > "$BK/before.json"; docker inspect -f '{{.Config.Image}} {{.Image}}' tllx-strata > "$BK/image.before"; }
dump(){ docker exec -u postgres postgres-core pg_dump -Fc -d tllx_console > "$BK/console.dump"
  docker exec -i -u postgres postgres-core pg_restore --list < "$BK/console.dump" > /dev/null; log "Dump geprüft"; }
# release <image-tag> [env-json]: compose + lifecycle with this image (and env changes) -> $BK/release.{yaml,json}
release(){
  local id; id=$(docker image inspect -f '{{.Id}}' "$1")
  python3 - "$BK" "$1" "$id" "${2:-{\}}" <<'PY'
import json, sys, pathlib
b = pathlib.Path(sys.argv[1]); s = json.loads((b / 'compose.gitops.yaml').read_text())
d = s['services']['deepseek']; d['image'] = sys.argv[2]; d['environment'].update(json.loads(sys.argv[4]))
(b / 'release.yaml').write_text(json.dumps(s, indent=2) + '\n')
lc = json.loads((b / 'engine-lifecycle.json').read_text())
[x] = [x for x in lc['strata'] if x['name'] == 'tllx-strata']; x['imageId'] = sys.argv[3]
(b / 'release.json').write_text(json.dumps(lc, indent=2) + '\n')
PY
  docker compose -f "$BK/release.yaml" config -q; }
deploy(){ release "$@"; swap "$BK/release.yaml" "$BK/release.json"; log "Neustart mit $1 ${2:-}"; settle; }
back(){ cp -a "$BK/live_tune.env" "$LT"; swap "$BK/compose.gitops.yaml" "$BK/engine-lifecycle.json"; settle || log "ESKALATION: Rückweg nicht healthy"; }
# lt k=v ... : live-tune = the backed-up base file with these keys replaced/added (k= removes); read within 2 s
lt(){ python3 - "$BK/live_tune.env" "$LT" "$@" <<'PY'
import sys
base, out, kv = sys.argv[1], sys.argv[2], sys.argv[3:]
lines = open(base).read().splitlines()
for x in kv:
    k, v = x.split('=', 1)
    lines = [l for l in lines if not l.startswith(k + '=')]
    if v: lines.append(f'{k}={v}')
open(out + '.cl', 'w').write('\n'.join(lines) + '\n')
import os; os.replace(out + '.cl', out)
PY
  sleep 5; }
lt_base(){ cp -a "$BK/live_tune.env" "$LT.cl"; mv -f "$LT.cl" "$LT"; sleep 5; }
# bench label only reps : agent_bench (greedy, seeds) -> $R/label.json + -engine.{log,json}
bench(){ (cat /root/ds4-bench/.common.sh /root/ds4-bench/.run_bench.sh) | LABEL=$1 ONLY=${2:-short,long,agent} REPS=${3:-1} SEED=1000 TEMP=0 bash -s 2>&1 | tail -1; }
parity(){
  docker run --rm --network container:tllx-inference-net --cpuset-cpus 13,27 --memory 1g \
    -v $CL:/c:ro -v $R:/r -v /root/.config/homelab/tllx-container-candidate/strata/api-key:/run/key:ro \
    python:3.14-slim python3 -I /c/parity.py --api-key-file /run/key --label "$1" --out "/r/$1-parity.json" 2>&1 | tail -4; }
pcmp(){ python3 $CL/parity.py --compare "$R/$1-parity.json" "$R/$2-parity.json"; }
