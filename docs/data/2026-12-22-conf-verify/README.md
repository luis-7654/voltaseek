# Verify as far as the drafter is sure · Dec 22, 2026

[Runs](runs.jsonl) · [Recompute](report.py) · [Simulation from before](sim.py) · [Change](https://github.com/luis-7654/voltaseek/pull/77)

`MAYA_DS4_VERIFY_CONF=1` is on in production since 05:49 UTC. Two users
together get 6.9 % more tokens per second, three users 2.5 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="decode-dark.png">
  <img width="720" src="decode-light.png" alt="Tokens per second of all users together. Two users 65.5 before and 70.0 after, three users 72.5 before and 74.3 after.">
</picture>

| | Before | After | Change |
|---|---:|---:|---:|
| **Two users, tokens/s together** | **65.5** | **70.0** | **+6.9 %** (+1.1 to +11.2) |
| ms per round | 99.8 | 89.4 | −10.4 % |
| Rows per round | 9.8 | 7.6 | −23.1 % |
| Tokens per round | 6.53 | 6.25 | −4.3 % |
| **Three users, tokens/s together** | **72.5** | **74.3** | **+2.5 %** (−3.0 to +8.1) |
| ms per round | 131.7 | 110.1 | −16.4 % |
| Rows per round | 13.9 | 10.3 | −26.1 % |
| Tokens per round | 9.55 | 8.18 | −14.4 % |

Four groups each of two and three users, reasoning, code and mixed, 160 tokens
per user, three passes alternated in one process. The ranges resample the
groups. **The gain with three users is within the noise.** One two-user group
with a disk stall is left out. 23 of 24 checkable tasks were right, edits kept
their speed.

## Less than simulated

The simulation expected 4 to 15 %. Two things differ.

- **FLy.** It keeps a rejected proposal only if the next one fits, so it needs
  one more checked row behind it. The new rule stops at just those uncertain
  positions. With three users the rows it saved would still have brought 0.38
  tokens each, close to the 0.43 a row has to earn. This explanation is likely
  but not tested.
- **The confidences are good but modest.** Proposals at 0.57 were accepted 64 %
  of the time, at 0.73 82 %, at 0.85 94 %, at 0.99 all of them (answers).

## Next

Count FLy's part when deciding whether to go on. The decision may only use
confidences up to that position, otherwise the output would no longer be exact
apart from FLy.
