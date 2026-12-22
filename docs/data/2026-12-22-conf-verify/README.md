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

The simulation expected 4 to 15 %. Its round model was too kind. It took 34 and
36 ms of a round as independent of the rows. Fitted on this window it is 52 ms
with two users and 41 ms with three, plus 4.8 and 6.6 ms per row. Cutting rows
saves less then. With three users the rows left out would still have brought
0.38 tokens each, close to the 0.43 a row has to earn, so the earlier planner
was already near the best length.

The confidences themselves are good. Answers were accepted 64 % of the time at
a confidence of 0.57, 82 % at 0.73, 94 % at 0.85 and always at 0.99.

FLy keeps a rejected proposal only if the next one is checked and fits, so
shorter blocks lose some of its gain. Counting that in the rule would add at
most 1 %, by a second simulation with the measured confidences. Not worth a
change.

## Next

The part of a round that does not depend on the rows is the larger lever now.
It holds the draft (8 and 11 ms), the wait for the
[Engram disk](../2026-12-22-engram-ssd/) (4 and 6 ms) and GPU work that takes
the same time for few rows as for many. Letting the users' rounds overlap would
hide much of it, but needs two windows in flight at once.
