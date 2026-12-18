# Bugs found

Correctness and cache bugs found since Dec 15, 2026. Several also exist in upstream Project Maya.

| # | Bug | Effect | Fix | Status |
|---|---|---|---|---|
| B1 | **Indexer race with two conversations** (upstream #1743). `attn_indexer_multi` refilled a pinned host array (`h_ikrow`) for the next layer before the async upload of the previous one had run, so a row could score against another layer's keys. | With `--parallel 2`, multi-attention and long contexts, answers differ from the same conversation alone. | Backport of upstream `1e5b51f`: key pointers passed by value as a kernel argument. | live since Dec 17 (`opt14q`) |
| B2 | **TP hybrid prefill CPU mask.** Each GPU caps its expert prefetch by its own ring size (4 vs 80 slots here), but only GPU0 builds the CPU-lane mask from its prefix. An expert can be computed twice (CPU in full + GPU1's part) or lose GPU1's part. | Corrupted state on nearly every agent turn with a cache hit; all 16 profiled prefills show the asymmetry (+1,353 parts net on GPU1). | No prefetch for TP slices whose thin experts go to the CPU lane, so both GPUs decide from the routing alone. Faster variant (shared prefetch decision): `DS4_OPT15_TP_PREFETCH`. | live since Dec 17 (`opt14q`), likely also upstream |
| B3 | **Loop guard blind for DeepSeek.** DeepSeek over the Anthropic API gets tool results as `content_blocks` in a user message. The cross-turn guard only counted `role=tool` and reset on every user message. A Claude Code `<system-reminder>` beside tool results also reset it for every model. | 14 identical tool calls in a row without a nudge. | Tool results in `content_blocks` count as results. Reminder-only text does not reset, the user's own words still do. | live since Dec 17 (`opt14q`) |
| B4 | **Cache falls back to the anchor.** When the next prompt diverges a few tokens before the old end (cancel, appended text), the end-of-prompt checkpoints lie past the divergence and marks/tail points were disabled. | Random full re-reads of long prompts (minutes). | `MAYA_DS4_RESTORE_SHARED_ONLY=1` + `MAYA_DS4_RESTORE_TAIL=16` | live since Dec 17 (`opt14q`) |
| B5 | **YOCO sliding window without a mask.** In the truncated replay, the first rows of layers 20–39 see ring slots that were never computed (zeros or values from an earlier conversation in the same slot). DeepInfer masks them. | Every long read; size of the effect unknown. | `DS4_OPT15_YOCO_SWA=1` | implemented, untested |
| B6 | **DraftCost under sampling not distribution-exact.** The window size could depend on later random draws. | Slight bias of the output distribution (analytical). | `DS4_OPT15_CAUSAL_DRAFT=1` | implemented, untested |
| B7 | **Client system prompt churn** (suspected). The coding client's system prompt contains a git status snapshot that changes after commits; the cache then misses from ~13.6K tokens on. | Full re-read of a 183K-token conversation (~2.5 min). | Client setting (`includeGitInstructions: false`) | open |

## Why the built-in checks did not catch B1/B2

`--parts-check`, `--marks-check` and `--multi-check` compare two runs of the same engine. Both runs make the same assignment error, so they agree. Countermeasures: a per-pick coverage counter (`(CPU, GPU0, GPU1)` must be `(1,0,0)` or `(0,1,1)`) and a batch-invariance test (pair vs. solo, swapped slots, reversed order: `--opt15-check`).

## Greedy divergence

Two separate open investigations from [Dec 18](results/2026-12-18/README.md#correctness-and-recovery).

* **B8 · Restore vs full read.** A 1,168-token restore plus one prompt
  token changed greedy output at index 2 before any swaps, even without
  speculation. Compare state after the final prompt token, KV ring cursor,
  compressor snapshots and first disagreeing logits. Require parity on
  repeated full reads and restores with both single and paired slots.
* **B9 · Placement changes.** Two full reads with migration active diverged
  at index 2 without drafting. Repeated reads within each frozen state
  matched. Keep FLy and routing priors off, then isolate RAM skipping,
  CPU/GPU arithmetic and publication order. Record expert IDs and logits
  around a single forced move. Require the no-move control and the
  move-back control to agree. Byte checks alone cannot prove this.

No causal assignment to graph replay follows from these checks.
