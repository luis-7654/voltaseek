# CPU-lane replay campaign, Dec 18, 2026

The raw output behind the table "Offline lane results (Dec 18, 2026, development box)" in [docs/BENCHMARKS.md](../../BENCHMARKS.md).

- Machine: development box, 2× Xeon E5-2699 v3 (Haswell-EP, 18 cores per socket), not the production Broadwell box.
- Profile: `engine/tests/data/ds4_lane_profile_ci.txt`, which is synthetic. The files hold no prompt, token or expert-id data.
- Build: `perf/cpu-expert-lane`, Release, `-DMAYA_PORTABLE=ON`, CPU only.

Each pair `NAME.txt` (human-readable) / `NAME.jsonl` (machine-readable) is one process:

```bash
export MAYA_DS4_IQ2_SELECT='xxs:5-16|xs:2-16|s:5,7-16'
Z="iq1_lut=0,iq2_fast=0,iq1_pf=0,iq1x_pf=0"
OWN="$Z,iq1s_rows=1,iq1_fast=0,iq1_fast8=0,iq2_fast2=0"
GGML="$Z,iq1s_rows=0,iq1_fast=0,iq1_fast8=0,iq2_fast2=0"
CAND="$Z,iq1s_rows=1,iq1_fast=1,iq1_fast8=1,iq2_fast2=1"
IQ1="$Z,iq1s_rows=1,iq1_fast=1,iq1_fast8=1,iq2_fast2=0"
IQ2="$Z,iq1s_rows=1,iq1_fast=0,iq1_fast8=0,iq2_fast2=1"
# NAME = <A>_<B>_<threads>; numactl -N0 -m0 for 14/18 threads, -N0,1 -m0,1 with --parts 2 for 28, -C 2 -m0 for 1 (20 steps)
numactl -N0 -m0 ds4_lane_bench --replay engine/tests/data/ds4_lane_profile_ci.txt --seed 1 --steps 100 --threads 14 \
  --parts 1 --warmup-s 65 --abba "$OWN;$CAND" --rounds 2 --json own_cand_14a.jsonl > own_cand_14a.txt
```

The runs were made in this order, one at a time under a bench lock:

1. own_cand_14a
2. ggml_cand_14
3. own_iq1_14
4. own_iq2_14
5. own_cand_28
6. ggml_cand_28
7. own_cand_1
8. ggml_cand_1
9. own_cand_14b
10. own_cand_18

`campaign.log` is the driver's log. The JSONL record types are:

- `config` (one)
- `segment` (16, with the arm, the segment's total ms and the output hash)
- `arm` (one per arm and phase: median, min, max and IQR in ms per step)
- `ratio` (the B/A pairs)
