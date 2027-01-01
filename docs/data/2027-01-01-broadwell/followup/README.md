# Broadwell CPU lane after changing the Q3x sign layout

[The third report](../limits/) measures shared packing on top of this build.

[0e73b33](https://github.com/luis-7654/voltaseek/commit/0e73b333c9141ace1a38f4da40267024fe4fdd3e)
reduced CPU time by **20.2% with the base settings**. This is the comparison
closest to the switches used by Wave 20. Production still uses 38 workers on
two sockets and a much larger cache. The test only measures four workers on
one Xeon E5-2680 v4. It does not measure overlap with the V100s or tokens/s.

## Results

The [eight-slot profile](../ds4_8slot_40L.txt) replays 40 layers. Each row
uses four independent processes in A B B A order. Each process warms up,
then records four two-step segments. Times are medians of eight segment
times per arm divided by two. They include output hashing and exclude cache
construction. The cache cap is 246 MiB throughout.

| Run | Seed | Reference | Candidate | A ms/step | B ms/step | Change |
|---|---:|---|---|---:|---:|---:|
| final-base | 1 | Wave 20 base | base | 754.4 | 602.2 | −20.2% |
| final-prof | 29 | Wave 20 prof | prof | 735.4 | 516.1 | −29.8% |
| final-gain | 1 | Wave 20 gain | gain | 646.6 | 470.3 | −27.3% |
| final-tuned | 1 | Wave 20 base | gain | 763.1 | 476.9 | −37.5% |
| final-incremental | 1 | fda72c1 prof | prof | 520.8 | 513.4 | −1.4% |

The [first report](../README.md#results) defines base, prof and gain.
Base and prof share the Q3x-only cache. The latter enables wide rows,
packing and Q3x mode 2 (v2 on Wave 20, v3 on both candidates). Gain uses
the [same mixed IQ1x/Q3x calibration](../calibrated.csv) on both sides.
Only final-tuned changes both the settings and the code. The small
incremental result in mode 2 needs longer runs to distinguish it from
timing variation. The main benefit of the new layout is in the base path.

Within the final build, switching only `lane_q3x` from 0 to 2 with the base
settings reduced the median from 617.8 to 532.9 ms per step (−13.7%).
This comparison uses four segments per arm in one process, in A B B A
then B A A B order. Treat each comparison separately.

[All 88 segments](segments.csv) match the original sequence and output
hashes for their seed. The mixed-cache `--check` also matched raw execution.
The new tests compare the computed rows with ggml for every eight-bit sign
pattern in IQ2_S and exercise packed and unpacked 5,376-value rows with up
to 17 tokens in caller-provided buffers. The normal pool limits are unchanged.

All 149 DS4 CPU tests passed in the Broadwell build and 27 targeted tests
passed in the portable build. A separate gain run with
`--parts 2 --act-local --check` matched raw execution (`fb8158503ba9dddf`).
The container denied NUMA memory binding, so we excluded that run from
all timing comparisons.

## Why the base path improved

Each cached block still takes 106 bytes for 256 weights. At cache fill,
each sign byte now holds the signs at one position across all eight
32-weight chunks. Both AVX2 kernels read the 32 sign bytes once and shift
to the next sign. The base kernel also reuses the scale table and unrolls
both inner loops. This layout is private to the in-memory cache.

[Block timings](blocks.csv) compare the base kernel in the first and final
candidates for IQ2_XXS. The recoded gate/up time fell by 26.8% at widths
1–4 and 27.0% at widths 5–8. Down time fell by 29.9% and 29.3%. Each cell
uses the mean of two process medians, then the geometric mean of the four
candidate/reference ratios in each width range. The process numbers keep
the order of the screen. Processes 2 and 5 tested a different loop variant
and are outside this comparison. These timings cover just one format.

## Reproduce

Follow the [build instructions](../README.md#reproduce) for Wave 20 and
fda72c1. Build a third copy at 0e73b33 with identical flags, then run

```bash
bash docs/data/2027-01-01-broadwell/replay.sh \
    "$tmp/build-control/ds4_lane_bench" "$tmp/build-final/ds4_lane_bench" \
    "$tmp/followup" "$tmp/build-candidate/ds4_lane_bench"
```

The [script](../replay.sh) selects the follow-up with the fourth argument.
Use four idle cores on the same socket. We applied the [original SMT load
limits](../README.md#checks-and-data) to every run, including the last sample.
For the block screen use the base environment from the script and run
`--gain-calibrate out.csv --only gu:6,dn:6 --w15 lane_q3x=0,lane_pack=0,lane_lines=0 --mb 16 --reps 5 --threads 4 --iq1s-rows 1`.
