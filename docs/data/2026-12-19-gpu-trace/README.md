# GPU time per decode step, production box, Dec 19, 2026

Window `combo-261219-101429` (10:14–10:48 UTC, admission closed, benchmark traffic only, greedy with fixed seeds).
Production image `trace-draft-1a964c7adc7b`: the Dec 19 production build plus the GPU step trace (#20,
`TLLX_LIVE_gpu_trace=N`) and `DS4_DSPARK_CUM_LIVE` (this branch), both off unless set in the live-tune file.

- `gpu_trace_lines.txt`: every `ds4: gpu_trace` line of the traced gate (N=64, one line per 64th split solo step).
  Field format in [docs/BENCHMARKS.md](../../BENCHMARKS.md) (GPU time in the TP2 split path).
- `summary.txt`: mean per section, by graph mode (34 captures, 6 warm replays).
- `raw/`: client and engine JSON of the warm-up, the traced gate and the four draft-window runs (`cum-a1/b1/a2/b2`).
  Timings and token counts only.
