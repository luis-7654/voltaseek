# CPU replay on 38 workers, 1 January 2027

With the same base switches the new kernels used **19.2–21.8% less time**
per synthetic eight-slot step on the two Xeon E5-2680 v4 sockets. This is
**23.7–27.9% more CPU steps/s**. The [four-worker gain](../limits/) was
larger. The tests use different NUMA layouts and inputs, so these numbers
cannot be used to calculate parallel scaling.

| Run | Order | Seed | Steps per segment | Wave 20 ms/step | Candidate ms/step | Change |
|---|---|---:|---:|---:|---:|---:|
| base01 | ABBA | 1 | 2 | 142.15 | 114.88 | −19.2% |
| base02 | BAAB | 29 | 4 | 144.14 | 112.71 | −21.8% |
| gain01 | ABBA | 1 | 2 | 127.15 | 101.58 | −20.1% |

A uses the Wave 20 IQ kernels from cfaf707. B uses the kernels at 6697263.
Both use [the same benchmark](https://github.com/luis-7654/voltaseek/commit/b6fb8e183add4d0a79297633cde0583a59df5a5b).
Each run launches four processes. Each process warms up for at least 0.8 s
and records four segments. The table shows the median of eight segment times
per arm divided by the number of steps. All [48 segments](segments.csv)
are included. In base02 one A segment took 221.8 ms/step and one B segment
took 147.5 ms/step. This is a short idle-time experiment with a shorter
warm-up than the [full benchmark protocol](../../../CPU-WORK.md#acceptance).

## Workload and checks

- The [profile](../ds4_8slot_40L.txt) uses synthetic data for 40 layers and
  seven experts per format pair. Each arm uses 355.7 MiB of raw weights and
  a 246 MiB cap. Base recodes Q3x by profile. Gain uses the same [mixed
  calibration](../calibrated.csv) on both binaries, with packing, wide rows
  and Q3x mode 2. That calibration came from four workers. It has not been
  retuned for 38. Both configurations use local activation copies and pool fetch.
- Output hashes matched across arms for every sequence. For seed 1 the
  base and mixed runs also matched the raw control on both builds
  (`fb8158503ba9dddf`). For seed 29 both base arms returned `286aba0ba5cf8c29`.
- Each part has 13 physical cores plus six SMT siblings. The caller counts
  as one of the 19 workers on node 0. We sampled the affinity of all 38
  threads and verified 38 distinct singleton masks. The [per-process sample
  counts](runs.csv) include a final snapshot of anonymous memory per node
  from Linux numa_maps and the medians of selected phases. Phase medians
  need not sum to the median segment time.
- The i7 build host passed all 153 DS4 CPU tests with Broadwell flags and
  31 focused tests in the portable build. The candidate matched the regular
  CMake benchmark binary byte for byte.
- The CPU-only benchmark ran at idle scheduling priority in a temporary
  container with no network or GPUs. An external guard checked the live
  service and its pinned threads, ending the test on activity or loss of
  monitoring. An initial correctness run was discarded when the affinity
  check mistook pool teardown for a change of CPU placement. The repeated
  check and all three timed runs completed. No requests were held back.
- No production settings changed. Neither model tokens/s, GPU overlap, nor
  the physical limit of the CPU lane can be derived from this fixture.

## Reproduce on a dedicated test host

Use the [original build recipe](../README.md#reproduce) with both source
trees at b6fb8e1 and the same GCC 15.3 Broadwell flags for C and C++.
For the control, use only the two implementation files
`engine/src/ds4/ds4_iq_cpu.cpp` and `engine/src/kernels/cpu/iq_few.cpp`
from cfaf707. Keep the current headers and insert the read-only dispatch
helper before `iq_cpu_gate_up` in the control so it can report the same counters.
The following prepares those two trees.

```bash
tmp=$(mktemp -d)
for v in control candidate; do
    mkdir "$tmp/$v"
    git archive b6fb8e1 engine | tar -xf - -C "$tmp/$v"
done
git archive cfaf707 engine/src/ds4/ds4_iq_cpu.cpp engine/src/kernels/cpu/iq_few.cpp |
    tar -xf - -C "$tmp/control"
python3 - "$tmp" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
file = "engine/src/ds4/ds4_iq_cpu.cpp"
dst = root / "control" / file
s = (root / "candidate" / file).read_text()
i, j = s.index("bool iq_cpu_uses_few_rows("), s.index("void iq_cpu_gate_up(")
dst.write_text(dst.read_text().replace("void iq_cpu_gate_up(", s[i:j] + "void iq_cpu_gate_up(", 1))
PY
```

The benchmark defaults to physical cores. `--smt` adds eligible siblings
after the first thread of each core and rejects an oversubscribed layout.
`--first-touch` populates each node's pages while the allocating thread is
pinned there. This avoids requiring permission for mbind. Verify actual page
placement independently. Run the [script](replay.sh) with two equal NUMA
parts and an appropriate affinity mask. Use the CPU numbers below only on
a host with the same topology and all of those CPUs available.

```bash
data=docs/data/2027-01-01-broadwell
taskset -c 0-12,14-26,28-33,42-47 chrt --idle 0 bash "$data/dual/replay.sh" \
    "$tmp/build-control/ds4_lane_bench" "$tmp/build-candidate/ds4_lane_bench" "$tmp/results"
python3 "$data/limits/summary.py" "$data/dual/segments.csv"
```

The last command recalculates the published medians without running a benchmark.
