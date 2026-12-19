# Production-box measurements, night of Dec 19, 2026

Raw data behind "Production A/B on the Broadwell box (Dec 19, 2026)" in [docs/BENCHMARKS.md](../../BENCHMARKS.md).

- Machine: the production box (2× Xeon E5-2680 v4 Broadwell, 2× V100, see [docs/HARDWARE.md](../../HARDWARE.md)), engine serving DeepSeek-V4.1-Flash-1214
  behind the TLLX bridge. Admission was closed and the engine idle during every window. Only benchmark traffic ran.
- Load: `agent_bench.py --only short,long,agent --seed 1000 --temperature 0` (greedy, fixed seeds). The JSON files hold
  timings and token counts only: no prompt, answer or expert-id data.
- `raw/<label>.json`: client side (TTFT, tok/s, wall time per request). `raw/<label>-engine.json`: engine side
  (median round ms, median CPU-lane ms per decode step, prefill tok/s, thinking/other tok/s and draft acceptance).
- `summary.csv`: one line per engine file.
- `census-261219-015709.csv`: lane census v1 (`DS4_LANE_CENSUS`) over 5,141 decode steps of window `census`.

## Windows (UTC)

| Window | Kind | Change |
|---|---|---|
| `iq1-…-002125`, `iq1b-…-004357`, `iq1c-…-010901` | restart A/B | `DS4_IQ1S_ROWS=1` + `MAYA_DS4_IQ1_FAST=1` (Gate A cold, candidate cold) |
| `q4x-…-013305` | restart A/B | `MAYA_DS4_Q4X_MODE=iq1x` |
| `census-…-015709` | A/A | census on, two identical greedy gates |
| `iq1d-…-022217` | restart A/B, both arms recreated + discarded warm-up | IQ1_S rows + IQ1_FAST |
| `cores-…-031217` | same | `MAYA_DS4_CPU_LANE=cores` |
| `abab-iq2-…-035205` | ABAB in one process | `DS4_IQ2_FAST` 1/0/1/0 via live tune |
| `pr14-…-044347` | ABAB in one process | `TLLX_LIVE_iq2_fast2`, `TLLX_LIVE_iq1_pf` (A = 0, B = 1), 2 pairs each |
| `pr14pf-…-053116` | ABAB in one process | `TLLX_LIVE_iq1_pf`, 3 pairs |
| `iq1pf-…-080432` | smoke test | production restart with `MAYA_DS4_IQ1_PF=1` (cold) |
| `warmpf-…-082453` | warm run, no restart | production with `iq1_pf`: discarded warm-up, then three repeats |

Windows `pr14*`, `iq1pf` and `warmpf` ran the image `pr14live-57e4305`: engine binary `57e43058…`, built from the production
source plus this branch's CPU changes (`perf/iq1-pf-live`). Its `.nv_fatbin` is byte-identical to the previous
production binary `e170d2a3…`.
