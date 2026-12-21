# Before and after in a pull request

Put the visual near the top of the description. State what changed in one
sentence and link the data. Use the same workload and unit for both arms.
Distinguish measurements, simulations and estimates. For a change without
numbers, a diagram of the two paths or a pair of screenshots works too.

## Make a chart

1. Copy [preflight.json](preflight.json) next to the new benchmark data.
   Each row supplies a label, a before value and an after value. Keep full
   precision in the input. All bars share one zero-based scale, so use a
   separate chart for different units. Set `lower_is_better` for latency
   and clear it for throughput. The percentage is relative to the before
   value. A zero baseline gets a dash.
2. Run `python3 docs/pr-charts/render.py path/to/comparison.json` with
   `rsvg-convert` on PATH and Liberation Sans installed. Inspect both
   2× PNGs and keep labels short enough for a phone. Commit and push the
   images with the data.
3. Paste this block into the PR body. Replace the revision, path and alt
   text. Use a full commit SHA so the graphic survives branch cleanup.
   Update both URLs and the summary after a new benchmark.

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/luis-7654/voltaseek/REVISION/path/to/comparison-dark.png">
  <img width="720" src="https://raw.githubusercontent.com/luis-7654/voltaseek/REVISION/path/to/comparison-light.png" alt="Workload, before and after values, units and direction of change.">
</picture>
```

## Examples

### Bridge CPU time · #64

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="preflight-dark.png">
  <img width="720" src="preflight-light.png" alt="Median CPU count plus start time fell from 48.5 to 40.3, 90.8 to 62.2 and 156.5 to 98.2 ms across the three input lengths.">
</picture>

[Two raw runs and the report at 107a2d4](https://github.com/luis-7654/voltaseek/tree/107a2d4c2be5e0449d462eb897462a501963c5e3/docs/data/2026-12-21-preflight)
supply the pooled medians. Sum the count and start times per request before
taking the median. Both arms use a mock engine. These timings exclude GPU
prefill and decode.

### Solo edit simulation · #65

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="solo-edit-dark.png">
  <img width="720" src="solo-edit-light.png" alt="In an 80-edit CPU simulation, rounds fell from 1,134 to 621 and proposed verification rows rose from 6,596 to 6,876.">
</picture>

The [replay](solo-edit.cpp) instruments the
[synthetic edit fixture at 82ba083](https://github.com/luis-7654/voltaseek/blob/82ba083453f1995a1e6f86a739f2a64177be5401/engine/tests/ds4_serve_turn_test.cpp#L66).
Each case changes one of 80 token IDs. Proposals follow the original sequence
and exact picks follow the edited one. The extension cap is zero or eight.
Each round counts all proposal rows plus one correction or bonus row, even
on an early rejection. Both arms reproduce the expected output for all 80
edits. The [counts](solo-edit.csv) describe a copy-heavy simulation. Actual
V100 throughput and competing prefill delays require a separate benchmark.

To reproduce, use the engine sources at that revision. Run from a clone
containing the commit with a C++20 compiler available.

```sh
d=$(mktemp -d)
git archive 82ba083453f1995a1e6f86a739f2a64177be5401 engine/include/maya/spec \
  engine/src/spec/suffix_drafter.cpp engine/src/ds4/ds4_fly.hpp \
  engine/src/ds4/ds4_full_suffix.hpp | tar -xf - -C "$d"
c++ -std=c++20 -O2 -I"$d/engine/include" -I"$d/engine/src/ds4" \
  docs/pr-charts/solo-edit.cpp "$d/engine/src/spec/suffix_drafter.cpp" -o "$d/edit"
"$d/edit" | diff -u docs/pr-charts/solo-edit.csv -
```
