# 150 W per Tesla V100 on Wave 19.1

Dec 30, 2026 · Single-client Flex traffic on the running [b2d8131 build](https://github.com/luis-7654/voltaseek/commit/b2d81311a48c901b417066d5e4b0d98a7c7e5089). This was a temporary hardware test. The two 16 GB V100 PCIe cards returned to their 250 W defaults after each capped request. The service remained open. No restart, new binary, or engine setting change.

## Results

Keep 250 W for now. At 150 W, the 15 short requests show no clear saving. Each arm generated 2,720 tokens from 2,310 input tokens. Combined GPU power over the measured intervals was almost unchanged (174.2 vs 174.1 W). The six prefill-heavy pairs used less GPU energy in aggregate, at the cost of longer waits for the first token.

| Single client | 250 W/card | 150 W/card | Paired change (95% interval) |
|---|---:|---:|---:|
| Short · mean measured J/request | 1,367.5 | 1,384.2 | +1.2% (−1.6 to +4.3%) |
| Short · decode tok/s | 79.67 | 78.19 | −1.9% (−6.2 to +2.8%) |
| Short · ms/round | 54.71 | 54.52 | −0.3% (−3.9 to +3.1%) |
| Short · emitted tokens/round | 4.36 | 4.26 | −2.2% (−6.2 to +2.1%) |
| Short · draft acceptance | 67.1% | 65.4% | −2.5% relative (−7.2 to +2.6%) |
| Cold · mean measured J/request | 1,367.2 | 1,280.1 | −6.4% (−9.9 to −3.2%) |
| Cold · GPU energy, six requests (J) | 5,209.2 | 4,648.4 | −10.8% (−11.5 to −9.7%) |
| Cold · prefill tok/s | 1,867 | 1,766 | −5.4% (−9.0 to −2.2%) |
| Cold · mean time to first token (s) | 3.49 | 3.71 | +6.5% (+3.2 to +10.3%) |

The six cold pairs had matching output fingerprints. The configured cap is a power target. Individual draw samples peaked at 197.6 W on one card under the 150 W setting. For the short tasks, peak sampled draw at the original 250 W setting was 128.7 and 151.9 W. There is too little evidence to infer monthly electricity savings or multi-client behavior.

## Experimental design

A 250 W warm-up followed two short connectivity and rollback checks. The first connectivity attempt had timed out waiting for Flex admission and was excluded. The client waited for a quiet server and submitted one synthetic request at a time through the ordinary streaming API. The controller sampled both power limits, restored the defaults in cleanup, and left the pre-existing one-minute reset timer active. All accepted runs held the requested limits.

- **Short prompts** · Five groups of four prompts ran at both limits. First-arm order alternated by group. Python tasks, scheduling problems with low reasoning effort and module rewrites used 192, 160 and 192 output tokens respectively. All 15 pairs had matching input counts and zero cached tokens. The rewrite tests measured a bounded prefix. No correctness or completed-edit score was collected.
- **Excluded** · Each group's fourth task (inventory, 2,829 tokens) had 2,828 cached tokens on the repeat. All five pairs remain in the CSV, outside both comparisons.
- **Cold input** · Six more pairs with 560 synthetic stock records and a one-letter prefix varied between arms to prevent reuse. Each arm read 5,623 fresh tokens and generated three. The first arm alternated across pairs. This measures prefill-heavy requests with the same length and record content within a pair.
- The API received temperature zero without an explicit seed. The 15 short output fingerprints differed within each pair, so the draft workloads differed too. This test cannot establish bit parity or attribute small speed differences to the cap. A single client never exercises full multi-user load.

## How to read the data

- [Runs](runs.csv) are in execution order. [Samples](samples.csv) use per-request offsets, with NVML energy in mJ per device and Linux RAPL energy in µJ for each CPU package and its DRAM. Both NVML device limits were checked throughout each request at approximately 90 ms intervals. Draw and clock readings are instantaneous samples. GPU joules come from hardware counter differences.
- The energy interval starts just before the streaming client submits a request and ends just after the response. `measured_s` includes the control handshake. `wall_s`, time to first streamed content and maximum gap use the client clock. GPU, package and DRAM sums include background load and idle time in those domains. They exclude fans, disks, PSU losses and the rest of the system. There was no wall meter measurement at this resolution.
- The engine reports `read_ms` and `ms` for prefill and generation. Divide total output by total generation seconds for pooled decode speed. The client end-to-end rate includes prefill. The engine's `wall_ms`, `cpu_lane_ms`, `draft_ms` and `verify_ms` are per-round averages. Accepted and offered draft counts come from request summaries. We did not measure verified rows separately. A short fingerprint covers the concatenated streamed reasoning or response text. No payloads are included.
- [Recalculate](stats.py) with Python and NumPy from this directory. [Full results](results.txt) include per-task data, mean round duration weighted by round count, median and p90 of per-request round times, and 95% percentile intervals from 10,000 paired resamples of the prompt IDs. These intervals describe variation between examples and do not capture all background activity or timing drift.
