#!/usr/bin/env python3
"""mockserver.py - a fake OpenAI chat-completions server for testing the bench tools without the engine.

Streams SSE like the engine's server (reasoning_content, content, tool_calls deltas, a final usage chunk with
prompt_tokens_details.cached_tokens), accepts the TLLX receipt calls, and writes an engine-style log
(`maya ds4 serve: request N: prompt P tokens = R reused + X read in T ms (...), G generated in U ms (S tok/s,
K conversations running; ...)`) so multiload's engine merge can be tested end to end.
Timing model: prefill 1500 tok/s on the new tokens, decode 40 tok/s alone, shared by the running conversations
(aggregate = 40 * k**0.6).  Tool script: two tool calls (grep, read_file) then an answer.
Usage: python3 mockserver.py --port 18080 --log /tmp/mock-engine.log [--speed 10]   (speed: time compression)"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
STATE = dict(rid=0, running=0, prompts=[])
A = None


def ntok(s):
    return max(1, len(s) // 4)


def render(body):
    return json.dumps(body.get("messages", []), sort_keys=True) + json.dumps(body.get("tools") or [], sort_keys=True)


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_DELETE(self):
        self._json(200, {"ok": True})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        if "/tllx/receipts/" in self.path:
            return self._json(200, {"ok": True})
        if not self.path.endswith("/chat/completions"):
            return self._json(404, {"error": "not found"})
        body = json.loads(raw)
        text = render(body)
        with LOCK:
            best = max((common_prefix(text, p) for p in STATE["prompts"]), default=0)
            STATE["prompts"] = (STATE["prompts"] + [text])[-64:]
            STATE["rid"] += 1
            rid = STATE["rid"]
            STATE["running"] += 1
        prompt = ntok(text)
        cached = min(prompt - 1, best // 4) if best else 0
        new = prompt - cached
        sp = A.speed
        msgs = body.get("messages", [])
        tool_turns = sum(1 for m in msgs if m.get("role") == "assistant")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        t0 = time.time()
        time.sleep((0.05 + new / 1500.0) / sp)
        read_ms = (time.time() - t0) * 1000

        def ev(delta=None, finish=None, usage=None):
            d = {"id": f"mock-{rid}", "object": "chat.completion.chunk", "model": body.get("model"),
                 "choices": [] if usage else [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
            if usage:
                d["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
            self.wfile.flush()

        pieces = []
        if body.get("reasoning_effort") not in (None, "none"):
            pieces += [("reasoning_content", "Let me look. ")] * 8
        tools = body.get("tools")
        if tools and tool_turns < 2:
            name, args = (("grep", {"pattern": "ring_slots", "path": "engine/src/ds4"}) if tool_turns == 0 else
                          ("read_file", {"path": "engine/src/ds4/ds4_prompt_mem.hpp", "start_line": 60,
                                         "end_line": 80}))
            pieces.append(("tool", (name, json.dumps(args))))
        else:
            ans = ("ring_slots in engine/src/ds4/ds4_prompt_mem.hpp caps the ring at 400 MB; DS4_RING_MB overrides "
                   "it. " + "More words follow here. " * 10)
            pieces += [("content", w + " ") for w in ans.split()]
        gen = 0
        t1 = time.time()
        for kind, val in pieces:
            with LOCK:
                k = max(1, STATE["running"])
            rate = 40.0 * k ** 0.6 / k
            time.sleep(1.0 / rate / sp)
            if kind == "tool":
                ev({"tool_calls": [{"index": 0, "id": f"call_{rid}", "type": "function",
                                    "function": {"name": val[0], "arguments": ""}}]})
                for i in range(0, len(val[1]), 12):
                    ev({"tool_calls": [{"index": 0, "function": {"arguments": val[1][i:i + 12]}}]})
                gen += 1 + len(val[1]) // 4
            else:
                ev({kind: val})
                gen += 1
        ev({}, finish="tool_calls" if any(k == "tool" for k, _ in pieces) else "stop")
        ev(usage={"prompt_tokens": prompt, "completion_tokens": gen, "total_tokens": prompt + gen,
                  "prompt_tokens_details": {"cached_tokens": cached}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        gen_ms = (time.time() - t1) * 1000
        with LOCK:
            STATE["running"] -= 1
            others = STATE["running"]
            if A.log:
                with open(A.log, "a") as f:
                    f.write(f"maya ds4 serve: request {rid}: prompt {prompt} tokens = {cached} reused + {new} read in "
                            f"{read_ms:.0f} ms ({new / max(read_ms, 1) * 1000:.1f} tok/s), {gen} generated in "
                            f"{gen_ms:.0f} ms ({gen / max(gen_ms, 1) * 1000:.2f} tok/s, {others} conversations "
                            f"running; drafts 0 of 0 kept)\n")
        self.close_connection = True


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--log", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    A = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", A.port), H)
    srv.daemon_threads = True
    print(f"mock on 127.0.0.1:{A.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
