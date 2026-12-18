# opt15: eleven changes behind switches

Every change is off by default; with all switches unset the engine behaves as on `main`. Each needs exactly `1` at process start. Several switches have been screened on two V100s. See the [current measurement status](docs/ROADMAP.md#open-tasks). Expected effects are estimates and overlap.

| # | Area | Switch | Bit-exact vs. off | Check | Expected effect / risk |
|---|---|---|---|---|---|
| 1 | YOCO sliding-window mask (bug B5) | `DS4_OPT15_YOCO_SWA=1` | no (mask fix) | cuts before/at/after chunk borders, keep 128/129, `--parts-check`, `--marks-check`, save/restore | ~0 % speed; correctness of long reads |
| 2 | Causal DraftCost under sampling (B6) | `DS4_OPT15_CAUSAL_DRAFT=1` | no (target distribution) | `--sampler-test 2000` with sampled DSpark, several seeds | −3 to +1 % solo decode |
| 3 | Shared TP prefetch (fast variant of the B2 fix) | `DS4_OPT15_TP_PREFETCH=1` | no (placement/sum order) | both ranks' mask/prefix hashes: `tools/ds4/check_opt15.py --masks LOG` | restores I/O overlap lost by the B2 fix |
| 4 | Indexer `i_wq_b` reconstructed once per chunk | `DS4_OPT15_INDEX_W16=1` | yes | projection compare + logit dump over several score slabs | 0–2 % prefill |
| 5 | IQ experts by actual group size (1–4, 5–8, 9–16, occupied WMMA tiles above) | `DS4_OPT15_EXPERT_ROWS=1` | yes | per bucket a whole expert vs. reference, edges 4/5, 8/9, 16/17, 32/33, 63/64 | 0–5 % prefill |
| 6 | Attention weights (qb/ob/oa) in FP16 once per layer, kept in idle FFN workspace | `DS4_OPT15_ATTN_W16=1` | yes | projection compare with small slabs, borrowed buffers | fewer FP16 reconstructions per prompt |
| 7 | Session-swap heat only from cold prompts | `DS4_OPT15_COLD_HEAT=1` | no (cache history) | `check_opt15.py --heat-log LOG` | tool outputs no longer evict the decode working set |
| 8 | Prompt pieces sized by a time budget while another answer runs | `DS4_OPT15_READ_TIME=1`, `DS4_OPT15_PAUSE_MS` (2500) | no (piece borders) | `check_opt15.py --read-log LOG` (p95/max piece time, overruns) | shorter pauses for the other user, −5 to +2 % total |
| 9 | Long indexer top-k rows filtered with a rolling threshold | `DS4_OPT15_TOPK=1` | yes | all selected ids incl. order vs. radix | 0–1 % agent prefill, 0–3 % long reads |
| 10 | Paired verification of both slots in one transfer | `DS4_OPT15_PAIR_VERIFY=1` | yes | `--multi-check` and `--opt15-check` with DSpark | 0–2 % two-user decode |
| 11 | Batch-invariance diagnostic | `--opt15-check` | — | A+B vs. solo, B+A, slot swap, B leaving | finds silent pair/solo differences |

`DS4_OPT15_CHECK=1` turns on expensive reference comparisons for the enabled paths; remove it (and `DS4_OPT15_POISON`) for timing runs.

## Measuring

1. Same pack, profile, TP layout and token stream for every run; fresh process per change.
2. First compare the base and opt15-with-all-switches-off (greedy ids and full logit dumps).
3. One switch per run, then measure warm requests as off, on, on, off: prefill rows/s, TTFT, decode tok/s per user and total, p95/max token gaps, minimum free VRAM.
4. Only then combine winners (notably 4+5+6+9 and 1+8).
