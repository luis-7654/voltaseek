# Measurement windows

How a change gets from an idea to production on the dl380 box. Agreed with Luis on 19 Dec 2026.

## Rules

1. **There is only `main`.** `main` is what runs on dl380. The production binary is built by GitHub Actions from
   `main` (`.github/workflows/prod-sm70.yml`: sm_70, `g++-13`, `-march=broadwell`, artifact
   `maya-ds4-sm70-broadwell-<sha>` with its sha256). No local builds on dl380: they slow production down.
2. **A candidate is a switch, default off.** A new kernel, schedule or policy lands on `main` through a short-lived
   PR, behind a switch that is off by default, ideally a live switch (`TLLX_LIVE_<name>` in the live-tune file, which
   the engine re-reads within ~2 s and which re-captures the CUDA graphs through `live_tune_gen`). With the switch off,
   the binary must give the same output as before (checked in the window, step 4).
3. **Measure in a window, switch live.** The window opens on the production binary from `main`, switches candidates
   on and off without a restart (ABAB in one process) and compares.
4. **Adopt by changing the default.** A candidate that wins is turned on in the live-tune file at once and, in a
   follow-up PR, by changing its default on `main`. A candidate that loses stays off or is removed.
5. **Lossy changes need a quality check.** Anything that is not bit-identical is reported as such and is measured
   with the parity probe and the quality harness before it is adopted (the rule: within the difference between two
   restarts of the unchanged engine, with FLy approximate verify off).

## Paired workloads and decode rates

From Dec 21, use **the same 20–30 distinct prompts per configuration** for
performance comparisons. Keep a prompt ID across runs. Vary tasks within the
set and report solo Python, complete edits and reasoning separately. Include
solo reasoning. Split all results by concurrent client count and by cold or
reused prefix. Match input, sampling settings, seeds, token limits, warm-up
and starting cache state. Record any mismatch. Give edit requests enough
tokens to reach the change and finish, then report exact completion.

For each paired workload report elapsed **ms per round**, **accepted draft
tokens per round** and **actual output tokens/s per client**. Also show
verified rows and total emitted tokens per round. Corrections and bonus
tokens contribute to output even when a proposal fails. Use the engine's
round counters when available. Mark estimates separately. Keep the ratio
accepted/offered distinct from accepted/round when verifier width changes.

Compare complete request rates and time with all slots active separately.
Record output fingerprints, first-token delay and gaps for existing streams
when another request arrives. Keep short rollout checks separate from the
performance set. Resample paired prompts for uncertainty, preserving all
concurrent clients in a group.

## Milliseconds per round

tok/s is not a stable measure of the engine: between runs of the same build it moved by about ±20 % on 19 Dec 2026,
because the draft acceptance moved (0.53–0.83 per run). Every report therefore shows, per request kind
(`thinking` / `other`):

- **ms per decode round**: median, p90, round-weighted mean and its 95 % interval (bootstrap over requests);
- then tok/s, always with the **tokens per round** and the **draft acceptance** next to it;
- CPU lane and draft time per round, prefill tok/s, agent TTFT (median and sum) as the prefill numbers.

`engine/tools/window/roundstat.py` prints exactly this from a bench's `<label>-engine.json`, and with `--ab` the
difference B − A in ms and % and whether the two 95 % intervals overlap. The round time is not perfectly stable either
(one thinking run spread 59–83 ms per round), so a change counts only when:

- the same seeds, prompts and window widths run in A and B (the agent bench: greedy, `TEMP=0`, `SEED=1000`);
- it shows in **both** pairs of an ABAB (A1 B1 A2 B2) in one process, warm (the engine is slow for a while after a
  start: always one warm-up bench first);
- it is larger than the interval of the other arm, or the GPU step trace (`TLLX_LIVE_gpu_trace=N`) shows the
  section it targets moving by more than its own run-to-run spread.

For a kernel comparison, match tokens per round. When testing a change in
verification width, report how both round time and tokens per round change.
For different output fingerprints, flag the changed draft workload.

## A window, step by step

The kit is in `engine/tools/window/` (`lib.sh` is sourced on dl380 after the homelab's `common.sh`, which provides
`fence`, `unfence`, `state` and `health`; no secrets are in these files, the API key is read from a file path).

1. **Check:** engine healthy, no other window (`/root/claude24/WINDOW.lock`), no builds running.
2. **Fence and drain:** `backup; fence; drain` stops new jobs through the database grants and waits until no job and
   no priority hold is active. `dump` saves the console database first when the window may restart the engine.
3. **Warm up:** one `bench <label>-warm short,agent 1` before any number counts.
4. **Parity:** `parity <label>` (greedy, temp 0, seed 4242, streaming, top-5 logprobs, FLy off via
   `MAYA_DS4_FLY_WINDOW=0`) with the candidate off and on; `pcmp a b` prints the common prefix, max |Δlogprob| and the
   mean total variation. Bit-identical means the same tokens and Δ = 0.
5. **ABAB:** `lt TLLX_LIVE_<x>=0` / `=1` alternately, `bench` after each switch, plus a traced run
   (`lt TLLX_LIVE_gpu_trace=50`) for the per-section times. `lt` writes the backed-up base file with the given keys
   replaced, so a window never leaves stray keys behind; `lt_base` restores it.
6. **Report each step at once:** ms per round first (before → after, Δ ms and %, inside or outside the interval),
   then tok/s with tokens per round and acceptance, TTFT and prefill.
7. **Close:** `lt_base` (or the adopted keys), `unfence`, remove the lock. The scripts' `EXIT` trap does this even on
   an error, and switches back to the backed-up compose file if the engine is not healthy.

A restart inside a window (a new image or a start-up flag such as `--parallel`) uses `deploy <image> [env-json]` and
`back`; it costs ~3–15 min of warm-up and is the exception. `example-window.sh` is window 2b of 19 Dec 2026 as a
complete example.

## Build id and the prompt cache

`maya-ds4` writes its build id into the identity of the prompt cache on disk (saved conversations, prefix tiers).
A binary with another id treats every saved conversation as foreign, so users lose their caches. `engine/BUILD_ID`
therefore holds the id of the numerics in production (`ee53614-sf3`), and a `main` build that only adds default-off
switches keeps it. Change it only together with a default that changes the numbers (and say so in the PR).

The production binary is built with `-DMAYA_PORTABLE=ON`: without it ggml-cpu is compiled for the GitHub runner's own
CPU (AVX-512), and the binary dies silently at load on the Broadwell box (found on 19 Dec 2026). The workflow fails
when it finds AVX-512 instructions outside Maya's run-time-dispatched kernels.

## Rolling out a new `main`

1. PR to `main`, CI green (`build` and `prod-sm70`).
2. On dl380: `gh run download` the `prod-sm70` artifact of that `main` commit, check its sha256, make an image from the
   running one with only the binary replaced (`FROM <running image>` + `COPY maya-ds4`), tag it
   `tllx-ds4-bridge:main-<sha12>`.
3. Window: `deploy` that image with the production environment, parity against the running binary (must be
   bit-identical when only default-off switches were added), warm-up bench, then unfence.
4. Update `docs/PRODUCTION.md` (image, binary sha256, environment, live-tune file) in the same PR or right after.
