# Command memory of two GPUs on two sockets · Dec 22, 2026

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="placement-dark.png">
  <img width="720" src="placement-light.png" alt="Before, the command memory of both GPUs lies on node 1 and GPU 0 fetches across the sockets. After, each GPU's lies on its own node.">
</picture>

GPU 0 of the production server hangs off CPU 1, GPU 1 off CPU 2. The engine opens both from one thread. The driver puts a
context's command buffers and semaphores on the node that thread runs on, so one of the two GPUs always reads them across
the socket link. Which one is up to the scheduler at each start.

## Observed

- [driver_numa.py](../../../engine/tools/window/driver_numa.py) on the running engine, read-only, on the morning of Dec 22: both 88 MB
  command buffers and every other driver mapping on node 1.
- The traces of [configuration C](../2026-12-21-profile-c/) show the same kernels taking longer on GPU 0 by an amount that
  depends on the kind of step, not on the size of the kernel. Median per half layer, from
  `rank_gap.py docs/data/2026-12-21-profile-c/runs.jsonl`:

| Step | Rows | Attention GPU 0 / GPU 1 | Gap | Q-B (2 kernels) | Output A | Output B | Window |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two users | 9.4 | 44.7 / 30.4 ms | 179 µs | 36 µs | 16 µs | 19 µs | 18 µs |
| Three users | 12.5 | 48.2 / 34.2 ms | 175 µs | – | – | – | – |
| One user, graphs | 6.0 | 34.4 / 28.7 ms | 72 µs | 6 µs | 5 µs | 6 µs | 4 µs |
| One user, eager | 6.0 | 29.7 / 24.9 ms | 60 µs | 12 µs | 7 µs | 7 µs | 7 µs |

With two users the gap is the same at 3+3 and at 6+6 rows. The wait for the CPU lane differs by a factor of eight between
those two, so the kernel that polls for its answer does not explain the gap by itself.

## The probe

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="side-stream-dark.png">
  <img width="720" src="side-stream-light.png" alt="In the decode step's launch pattern a kernel takes 33.3 us on GPU 0 with the driver's memory on node 1, 31.8 us with it on node 0 and 28.0 us on GPU 1, against 22.6 us on either without a second stream.">
</picture>

[ds4_launch_probe](../../../engine/tests/ds4_launch_probe.cu) on the empty cards, 06:48 UTC, [all lines](launch-probe.jsonl).
A chain of 22.4 µs kernels, 8 of them a half layer, with the CPU lane's answer 700 µs after its request:

| µs per kernel | GPU 0, node 0 | GPU 0, node 1 | GPU 1, node 0 | GPU 1, node 1 |
|---|---:|---:|---:|---:|
| No second stream | 22.7 | 22.7 | 22.7 | 22.7 |
| Side stream with the polling kernel, as in production | 31.7 | 33.3 | 29.4 | 28.0 |
| Side stream with a hardware wait | 30.5 | 32.8 | 28.9 | 27.3 |

- **The second stream is the cost, not what it does.** Any wait queued on it, an event, the polling kernel or a hardware
  wait, makes every kernel of the main stream 5–11 µs longer.
- The node adds 1.4–1.5 µs a kernel, on both cards. GPU 0 stays 3.7 µs behind GPU 1 with both at home. It hangs on 8 PCIe
  lanes instead of 16, the likely reason.
- Without a second stream neither the node nor the card matters.

A step of two or three users keeps waits queued on up to four side streams, half a window ahead: the HC mixes, the shared
expert, the early combine and the KV side.

## In the engine

Window `w102`, 06:44–07:07 UTC, production's settings, temperature as served, the same prompts before and after the restart.

- Trace: GPU 0's attention fell from 43.6 to 40.1 ms with two users and from 50.2 to 43.0 ms with three (fewer rows there,
  11.5 instead of 12.2).
- Rounds: 89.4 → 89.5 ms with two users, 109.9 → 107.0 ms with three. With the hardware wait on top 86.1 and 107.6 ms. Two
  passes before, three after, 2–3 % of noise. One pass of three users is left out, its CPU lane took twice its usual time.
- Less than the attention alone suggests: the rest of the round waits for other things.

## Switches

All off by default, the answers are the same. See [SETTINGS.md](../../../engine/docs/SETTINGS.md).

| Setting | Effect |
|---|---|
| `MAYA_DS4_GPU_NEAR=1` | Each context, its streams and its launching thread on the GPU's node |
| `MAYA_DS4_GPU_NEAR=2` | The CPU lane's requests and answers on the node of the GPU that waits for them |
| `MAYA_DS4_GPU_NEAR=4` | The all-reduce rows and progress words on the node of the GPU that reads them |
| `TLLX_LIVE_wait_hw=1` | A hardware wait instead of the polling kernel |
| `TLLX_LIVE_side_prio=1` | The side stream at the layers' priority |
| `TLLX_LIVE_one_stream=1` | Steps of several users and their drafts keep a layer's work on one stream. `2`: every decode window |

The first three add up, `7` is all of them. See the [subsequent single-stream measurements](../2026-12-22-v100-decode/).

## Why not staggered rounds

The idea before this one was to let one user's drafting overlap the other's verification. An event model of the current
schedule with the section times above reproduces four measured round times (two and three users, before and after
[`VERIFY_CONF`](../2026-12-22-conf-verify/)) within 3 %. In it, staggering changes throughput by −5 to −2 % when the
drafter shares the layers' stream, and by +6 to +7 % at best when it costs the other user nothing. While one user drafts,
the other runs alone and its wait for the CPU lane is exposed again. The model puts closing GPU 0's gap at +8 % for two users
and +6 % for three. These are estimates.
