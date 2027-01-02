# Voltaseek Final Lossless Benchmark Window · January 2, 2027

Isolated drained benchmark window (`final-270102`) on the production HPE DL380 Gen9 (`2× Tesla V100-PCIE-16GB @ 250 W`, dual Xeon E5-2680 v4, 38 pinned CPU workers, `5 slots × 524,288`, `UD-IQ1_M-abliterated` weights).

- **Baseline (`A0`):** live production `tllx-ds4-bridge:flow-2766eba3c8e9` (`2766eba`), already warm.
- **Candidate (`0415ae9`, merged as `cff3d68`, PR #100 + PR #101):**
  - `B0`: new Broadwell AVX2 CPU lane (74-B `BlockIq1x`, `q3x` `lut1`, 2-row `gate+up`/`down`, bit-exact AVX2 SwiGLU) + clean Wave 22 rescue (P0 stability + Block 5a/5b + `F53` SWA fix; excluding AR2-split, Broadwell `width=4`, and CUDA Graphs), `TLLX_LIVE_trace_denom=1`.
  - `L1`: `+ sparse_v2=5` (FP32-verified, F53 SWA active) `+ verify_multi=1 + verify_head=1 + index_tp2=2` (bit-exact GPU self-test passed on both V100s).
  - `L2a` / `L2b`: `+ lane_l3_pf=1|2` (preemptible `glog_a` CPU L3 prefetch).
  - `L3`: `+ vram_vmm_lend=1` (dynamic KV↔expert VMM VRAM lending pool: **276–292 extra VRAM experts live** in `1,264 + 1,178 MiB` idle KV VRAM, 0 OOM on live 105K KV reclaim).
  - `L4a` / `L4b`: `+ engram_cut=0/row/first/pp_cache + DS4_LOOKUP_THINK=1 + verify_suffix=1 + vram_rank/heat + lane_swiglu_avx2=1` (+ `vram_room=2` tested & dropped for prod).
  - `B0-drift`: `vmm_lend` turned back off on the same warm engine (`think4` immediately reverted from `48.1–48.4 ms/R` to `56.5 ms/R` — causal proof of −8.4 ms/R).
  - `L4c-pause`: `MAYA_DS4_DECODE_FIRST=1` reduced stream freeze (`3.8 s → 1.0 s`) at the cost of concurrent 18.8K TTFT (`13.9 s → 26.0 s`) and +49% total active server time (`18.8 s → 28.1 s`) → dropped.
  - `C0` / `C1`: `MAYA_DS4_Q4X_INPLACE=1` (`FRAC=65`, `1,454` experts pinned = `18.1 GiB` recode, `10.07 GiB` tmpfs punched; cleanly restored on stop) cut 4U CPU-lane time by −19.3% (`94.1 → 75.9 ms`) and 5U to `83.8 ms` (`126.7 ms/R`) and hit `103.6 tok/s` solo code, but disk-backed prefill fell to `88.8 tok/s` → dropped in favor of pure-RAM `MAYA_DS4_Q4X_GB=11`.
  - `PROD-speed` (partial cold acceptance before early reopen on user order): deployed `final-0415ae99ba67` (`MAYA_DS4_Q4X_GB=11`, `1,770/1,773` fixed + `279` dynamic VMM VRAM experts, `DS4_PREFILL_ONLINE=1`, lossless winners only, `0` errors, `7.3 GiB` free RAM).

## Summary (`summary.csv`)

Counters and aggregates only (no prompt or generated text). See [`summary.csv`](summary.csv).
