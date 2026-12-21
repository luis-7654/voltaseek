"""DeepSeek-V4.1-1214 prompts by increment (MAYA_PROMPT_MEMO, TLLX): the same ids as
`tok.encode(prompt, parse_special=True, plain=plain_spans_for_prompt(prompt))`, with the part a recent prompt shares
taken from that prompt's ids instead of running the tokenizer's loop over the whole conversation again.

Why the ids are the same: the tokenizer's loop (strata_tokenizer.Tokenizer._encode_matching) walks the special-token
regex's matches left to right, emits a match outside the plain spans as one token and encodes the text between two
emitted ones alone (`_encode_segment`; BPE never crosses a special token).  A cut is a position right after an emitted
special token.  Up to a cut `pos` the loop's decisions depend only on the text before `pos + longest` (a match at a
start s < pos looks at most `longest` characters on) and on the plain spans that start before `pos`; so where a new
prompt equals a recent one up to `l >= pos + longest` and both have the same plain spans before `pos` (none of them
crossing it), the loop emits the same ids up to `pos` and then continues from `pos` exactly as a run over the tail
does.  The cut used is the last such one."""
from __future__ import annotations

import bisect
import hashlib
import json
import threading
import time


class PreflightIds:
    """Single-use text encodings between a bridge preflight and a registered run.

    Only the encoder's output is transferable. Never retain messages, receipts,
    generation settings, image paths or a mutable list owned by another request.
    """

    def __init__(self, keep=4, ttl=10.0):
        if keep < 1:
            raise ValueError("preflight cache capacity must be positive")
        self.keep, self.ttl = keep, ttl
        self.entries = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(boot, inputs, suffix):
        # Preserve dict order: tool schemas and arguments can render in that order.
        try:
            data = json.dumps((inputs, suffix), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            return boot, hashlib.sha256(data.encode("utf-8")).digest()
        except (ValueError, TypeError, RecursionError):
            return None

    def _expire(self, now):
        # Called under the lock. Abandoned preflights should not sit behind active slots.
        while self.entries:
            oldest = next(iter(self.entries))
            if self.entries[oldest][0] > now:
                break
            del self.entries[oldest]

    def put(self, key, ids):
        if key is None or len(ids) > 262144:
            return
        snapshot = tuple(ids)
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            self.entries.pop(key, None)
            if len(self.entries) >= self.keep:
                self.entries.pop(next(iter(self.entries)))
            self.entries[key] = now + self.ttl, snapshot

    def take(self, key):
        with self.lock:
            self._expire(time.monotonic())
            entry = self.entries.pop(key, None)
        return list(entry[1]) if entry is not None else None


def _common_prefix(a: str, b: str, block: int = 1 << 16) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i:i + block] == b[i:i + block]:
        i += block
    if i >= n:
        return n
    lo, hi = i, min(i + block, n)
    while hi - lo > 1:
        m = (lo + hi) // 2
        if a[lo:m] == b[lo:m]:
            lo = m
        else:
            hi = m
    return lo + (1 if lo < n and a[lo] == b[lo] else 0)


class DsPromptMemo:
    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep
        self.pat = getattr(tok, "_special_re", None)
        self.longest = max((len(s) for s in getattr(tok, "special_tokens", None) or ()), default=0)
        self.entries: list[dict] = []   # the newest last: text, plain, ids, cuts [(pos, n_ids)]
        self.lock = threading.Lock()
        self.stats = {"calls": 0, "reused_chars": 0, "total_chars": 0}

    def usable(self) -> bool:
        return self.pat is not None and hasattr(self.tok, "_encode_segment") and hasattr(self.tok, "special_tokens")

    def _encode(self, text: str, at: int, spans):
        """the tokenizer's loop over text[at:] (spans: the whole text's plain spans with start >= at, absolute)."""
        tok, out, cuts = self.tok, [], []
        pos = at
        it = iter(spans)
        upcoming = next(it, None)
        plain_end = 0
        for m in self.pat.finditer(text, at):
            start = m.start()
            while upcoming is not None and upcoming[0] <= start:
                plain_end = max(plain_end, upcoming[1])
                upcoming = next(it, None)
            if start < plain_end:
                continue
            if start > pos:
                out.extend(tok._encode_segment(text[pos:start]))
            out.append(tok.special_tokens[m.group(0)])
            pos = m.end()
            cuts.append((pos, len(out)))
        if pos < len(text):
            out.extend(tok._encode_segment(text[pos:]))
        return out, cuts

    def encode(self, text: str, plain) -> list[int]:
        plain = sorted(plain)
        with self.lock:
            entries = list(self.entries)
        best, best_cut = None, None
        for e in entries:
            l = _common_prefix(e["text"], text)
            lim = l - self.longest
            if lim <= 0:
                continue
            cuts = e["cuts"]
            i = bisect.bisect_right(cuts, (lim, float("inf"))) - 1
            while i >= 0:
                pos, n = cuts[i]
                # the plain spans before pos: the same in both, none crossing pos
                k_old = bisect.bisect_left(e["plain"], (pos, -1))
                k_new = bisect.bisect_left(plain, (pos, -1))
                if (k_old == k_new and e["plain"][:k_old] == plain[:k_new]
                        and (k_new == 0 or plain[k_new - 1][1] <= pos)):
                    break
                i -= 1
            if i >= 0 and (best_cut is None or cuts[i][0] > best_cut[0]):
                best, best_cut = e, (cuts[i][0], cuts[i][1], i)
        if best is None:
            ids, cuts = self._encode(text, 0, plain)
            head_cuts = []
        else:
            pos, n, i = best_cut
            k = bisect.bisect_left(plain, (pos, -1))
            tail, tcuts = self._encode(text, pos, plain[k:])
            ids = best["ids"][:n] + tail
            cuts = best["cuts"][:i + 1] + [(p, n + c) for p, c in tcuts]
            self.stats["reused_chars"] += pos
        self.stats["calls"] += 1
        self.stats["total_chars"] += len(text)
        with self.lock:
            self.entries.append({"text": text, "plain": plain, "ids": ids, "cuts": cuts})
            del self.entries[:-self.keep]
        return list(ids)
