# Window 2b (claude24): the cross-restart parity difference. Hypothesis: the prompt ring's slot count comes from a link
# speed measured at load (CUDA1: 80 slots at 10.9 GB/s before, 72 at 9.3 GB/s in window 2) -> other batches -> other
# summation order in prefill.  Fix the ring with DS4_RING_MB=26,389 (CUDA0 4 x 6.5 MB, CUDA1 80 x 4.9 MB) and compare:
#  arm 1: cl3 without the Q6_K repack, ring fixed at window 2's 72 slots -> parity vs window 2 (repack): repack exact?
#  arm 2: cl3 with the repack (FINAL_ENV), ring fixed -> parity vs arm 1 and window 1; stays live.
NEW=${NEW:?}; FINAL_ENV=${FINAL_ENV:?}
W1=w1-261219-1422; W2=w2-261219-1633
set -E
FENCED=0
trap 'rc=$?; if (( FENCED )); then log "ENDE rc=$rc"; lt_base || true; [[ $(health tllx-strata) == "running healthy" ]] || { log "nicht healthy: Rückweg"; back || true; }; unfence || true; fi; rm -f /root/claude24/WINDOW.lock' EXIT
[[ $(health tllx-strata) == "running healthy" ]] || { log "ABBRUCH: nicht healthy"; exit 1; }
touch /root/claude24/WINDOW.lock
backup; fence; FENCED=1; log "Fence gesetzt"
drain || { log "ABBRUCH: kein Leerlauf"; exit 1; }
deploy "$NEW" '{"DS4_FLOW_STATS":"1","DS4_Q6K_REPACK":"0","DS4_RING_MB":"26,352"}' || { log "ESKALATION"; back; exit 2; }
docker exec tllx-strata sh -c 'tr "\r" "\n" < /tmp/maya-ds4-engine.log | grep -E "prompt ring|Q6K_REPACK" | head -4'
lt MAYA_DS4_FLY_WINDOW=0 TLLX_LIVE_index_tile128=0 TLLX_LIVE_n8_hc=0; parity "$W-p-norp-off"
echo "== Arm 1 (ohne Repack, Ring 72 wie Fenster 2, Schalter aus) vs cl1 aus (Fenster 1)"; pcmp "$W1-p-off" "$W-p-norp-off"
lt MAYA_DS4_FLY_WINDOW=0; parity "$W-p-norp-base"
echo "== Arm 1 Basis vs Fenster 2 Basis (Repack, Ring 72 gemessen)"; pcmp "$W2-p-on0" "$W-p-norp-base"
lt_base
deploy "$NEW" "$FINAL_ENV" || { log "ESKALATION final"; back; exit 2; }
docker exec tllx-strata sh -c 'tr "\r" "\n" < /tmp/maya-ds4-engine.log | grep -E "prompt ring|Q6K_REPACK" | head -4'
lt MAYA_DS4_FLY_WINDOW=0; parity "$W-p-rp-base"
echo "== Arm 2 (Repack, Ring 80 fest) vs Fenster 2 Basis (Ring 72)"; pcmp "$W2-p-on0" "$W-p-rp-base"
echo "== Arm 2 vs cl1 aus"; pcmp "$W1-p-off" "$W-p-rp-base"
lt_base
log "Aufwärmen final"; bench "$W-final-warm" short,agent 1
unfence; FENCED=0; rm -f /root/claude24/WINDOW.lock; log "offen: $(state)"
docker inspect -f '{{.Config.Image}} {{.State.Health.Status}}' tllx-strata
log "FERTIG"
