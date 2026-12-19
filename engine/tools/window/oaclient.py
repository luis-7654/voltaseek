#!/usr/bin/env python3
"""Shared streaming client for the claude24 bench tools (OpenAI chat completions, stdlib only).

One call = one streamed request.  Measured on the client:
  ttft      - request sent -> first streamed token of any kind (reasoning, content or tool call)
  decode_s  - first -> last streamed token;  tps = (completion_tokens - 1) / decode_s
  wall      - request sent -> stream closed
Server side: usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens, usage.completion_tokens.
Tool calls are assembled from their streamed deltas (by index).  Like /root/ds4-bench/agent_bench.py every call
registers a TLLX receipt nonce first (disable with receipts=False, e.g. against mockserver.py without them)."""
import json
import secrets
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, url, key, model="TLLX/DeepSeek-V4.1-Flash-1214", receipts=True, timeout=1800):
        self.url, self.model, self.receipts, self.timeout = url.rstrip("/"), model, receipts, timeout
        self.h = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def _rq(self, method, path):
        r = urllib.request.Request(self.url + path, data=(b"{}" if method == "POST" else None), headers=self.h,
                                   method=method)
        return urllib.request.urlopen(r, timeout=15).read()

    def chat(self, messages, max_tokens=1500, tools=None, effort=None, temperature=0.0, seed=None, extra=None):
        """Stream one chat completion.  Returns a dict (never raises for HTTP/stream errors: see 'error')."""
        nonce = secrets.token_urlsafe(32)
        hdr = dict(self.h)
        if self.receipts:
            try:
                self._rq("POST", f"/tllx/receipts/{nonce}/register")
                hdr["X-TLLX-Receipt"] = nonce
            except Exception as e:  # (a server without receipts: go on without)
                self.receipts = False
        body = dict(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True,
                    stream_options={"include_usage": True})
        if effort is not None:
            body["reasoning_effort"] = effort
        if tools:
            body["tools"] = tools
        if seed is not None:
            body["seed"] = seed
        if extra:
            body.update(extra)
        out = dict(content="", reasoning="", tool_calls=[], usage={}, finish_reason=None, error=None,
                   t_start=time.time())
        t0 = time.perf_counter()
        first = last = None
        calls = {}
        chunks = 0
        try:
            req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(), headers=hdr)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                for raw in r:
                    if not raw.startswith(b"data:"):
                        continue
                    b = raw[5:].strip()
                    if b == b"[DONE]":
                        break
                    ev = json.loads(b)
                    if ev.get("error"):
                        out["error"] = str(ev["error"])[:300]
                        break
                    out["usage"] = ev.get("usage") or out["usage"]
                    ch = (ev.get("choices") or [{}])[0]
                    if ch.get("finish_reason"):
                        out["finish_reason"] = ch["finish_reason"]
                    d = ch.get("delta") or {}
                    got = False
                    if d.get("reasoning_content"):
                        out["reasoning"] += d["reasoning_content"]; got = True
                    if d.get("content"):
                        out["content"] += d["content"]; got = True
                    for tc in d.get("tool_calls") or []:
                        got = True
                        c = calls.setdefault(tc.get("index", len(calls)), dict(id=None, name="", arguments=""))
                        c["id"] = tc.get("id") or c["id"]
                        fn = tc.get("function") or {}
                        c["name"] += fn.get("name") or ""
                        c["arguments"] += fn.get("arguments") or ""
                    if got:
                        chunks += 1
                        now = time.perf_counter()
                        first = first or now
                        last = now
        except urllib.error.HTTPError as e:
            out["error"] = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            if self.receipts and "X-TLLX-Receipt" in hdr:
                try:
                    self._rq("DELETE", f"/tllx/receipts/{nonce}")
                except Exception:
                    pass
        t_end = time.perf_counter()
        out["tool_calls"] = [calls[k] for k in sorted(calls)]
        u = out["usage"]
        n = u.get("completion_tokens") or 0
        prompt = u.get("prompt_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        dec = (last - first) if first and last and last > first else None
        out.update(prompt=prompt, cached=cached,
                   new=(prompt - (cached or 0)) if prompt is not None else None, n=n, chunks=chunks,
                   ttft=round(first - t0, 4) if first else None,
                   decode_s=round(dec, 4) if dec else None,
                   tps=round((n - 1) / dec, 2) if dec and n > 1 else None,
                   wall=round(t_end - t0, 4),
                   t_first=(out["t_start"] + (first - t0)) if first else None,
                   t_last=(out["t_start"] + (last - t0)) if last else None,
                   t_end=out["t_start"] + (t_end - t0))
        return out


def pct(xs, q):
    """Percentile q (0..100) of a list, linear interpolation; None for an empty list."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def r(x, nd=3):
    return None if x is None else round(x, nd)
