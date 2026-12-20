"""Fixed concurrent generations against an isolated TLLX bridge.

Run inside the bridge container, only in a drained measurement window. Writes
counts and output fingerprints. Reads only the log slice for this group.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Write an extensive practical guide to maintaining a heritage apple orchard through four seasons. "
    "Include detailed advice on pruning, soil, pests and varieties. Use at least 2000 words.",
    "Implement an in-memory library catalogue in Python with classes, validation, search, import, export, "
    "and a complete unittest suite. Include at least 200 lines. Start with code.",
    "Erkläre ausführlich, wie ein großes Orchester eine Sinfonie vom ersten Lesen bis zum Konzert "
    "einstudiert. Beschreibe alle Instrumentengruppen und die Arbeit des Dirigenten in mindestens 2000 Wörtern.",
]


CODE = [
    PROMPTS[1],
    "Implement an in-memory train timetable in Python with classes, validation, journey planning, import, "
    "export and a complete unittest suite. Include at least 200 lines. Start with code.",
    "Implement an in-memory inventory manager in Python with classes, validation, reporting, import, "
    "export and a complete unittest suite. Include at least 200 lines. Start with code.",
]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def probe(a):
    key = Path(a.key_file).read_text().strip()
    url = "http://127.0.0.1:8080/v1"
    base = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    barrier = threading.Barrier(a.clients, timeout=30)

    def send(i):
        receipt = secrets.token_urlsafe(32)
        path = url + "/tllx/receipts/" + receipt
        prompt = (CODE if a.code else PROMPTS)[(i + a.offset) % len(PROMPTS)]
        if a.think:
            prompt = [
                "Design a thread-safe disk-backed task scheduler in Rust. Analyze races, starvation and crashes carefully, then supply a complete implementation with property tests.",
                "Investigate the correctness of a lock-free multi-producer bounded ring queue under the C++ memory model. Analyze ABA, overflow and torn reads. Give a robust implementation and prove the invariants.",
                "Develop a Python query optimizer for nested SQL joins using dynamic programming. Work through tricky selectivity estimates and present a full implementation with examples and tests."
            ][i]
        if a.stagger and i == a.clients - 1:
            prompt = ("Notes on rehearsal, tempo and dynamics. " * 480) + "\n" + prompt
        data = dict(model="TLLX/DeepSeek-V4.1-Flash-1214", stream=True,
                    temperature=1.0 if a.think else 0, seed=4242 + i if a.think else 4242,
                    reasoning_effort="high" if a.think else "none", max_tokens=a.tokens, messages=[dict(role="user", content=prompt)])
        if a.prefill:
            # Fresh leading tag keeps the body out of cross-arm prefix reuse.
            body = "".join(f"Item {i:04d} for review. Status open, category hardware.\n" for i in range(320))
            data["messages"] = [dict(role="user", content=a.prefill + "\n" + body + "Reply with OK.")]
            if a.follow:
                data["messages"].extend([dict(role="assistant", content="OK"),
                                         dict(role="user", content="New records from a tool.\n" +
                                              body[:1450] + "Summarize these records.")])
        if a.parity:
            data.update(logprobs=True, top_logprobs=5)
        text, thinking, probs = [], [], []
        with urllib.request.urlopen(urllib.request.Request(path + "/register", b"{}", base), timeout=15):
            pass
        try:
            req = urllib.request.Request(url + "/chat/completions", json.dumps(data).encode(),
                                         dict(base, **{"X-TLLX-Receipt": receipt}))
            barrier.wait()
            if a.stagger and i == a.clients - 1:
                time.sleep(a.stagger)
            start = time.monotonic()
            first = None
            with urllib.request.urlopen(req, timeout=150) as response:
                for raw in response:
                    if not raw.startswith(b"data:"):
                        continue
                    payload = raw[5:].strip()
                    if payload == b"[DONE]":
                        break
                    event = json.loads(payload)
                    if event.get("error"):
                        raise RuntimeError("stream error")
                    if not event.get("choices"):
                        continue
                    ch = event["choices"][0]
                    delta = ch.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        first = first or time.monotonic()
                    text.append(delta.get("content") or "")
                    thinking.append(delta.get("reasoning_content") or "")
                    probs.extend((ch.get("logprobs") or {}).get("content") or [])
                else:
                    raise RuntimeError("incomplete stream")
            if first is None:
                raise RuntimeError("empty response")
            body = "".join(thinking) + "".join(text)
            if not body.strip() or "\x00" in body:
                raise RuntimeError("empty or invalid stream")
            result = dict(client=i, reasoning_chars=sum(map(len, thinking)), answer_chars=sum(map(len, text)),
                          ttft_ms=round((first-start)*1000), wall_ms=round((time.monotonic()-start)*1000),
                          output=fingerprint(["".join(thinking), "".join(text)]))
            if a.parity:
                if not probs or any(len(p.get("top_logprobs") or []) != 5 for p in probs):
                    raise RuntimeError("missing probabilities")
                result.update(lp=fingerprint(probs), count=len(probs))
            return result
        finally:
            with urllib.request.urlopen(urllib.request.Request(path, headers=base, method="DELETE"), timeout=15):
                pass

    with open(a.log, "rb") as f:
        f.seek(0, os.SEEK_END)
        with concurrent.futures.ThreadPoolExecutor(a.clients) as pool:
            clients = list(pool.map(send, range(a.clients)))
        time.sleep(.25)
        log = f.read().decode(errors="replace")
    anatomy = {}
    for match in re.finditer(r"anatomy rid=(\d+) ((?:[a-z_]+=[\d.]+ )+)", log):
        anatomy[int(match[1])] = {k: float(v) for k, v in re.findall(r"([a-z_]+)=([\d.]+)", match[2])
                                  if k in ("rounds", "wall_ms", "cpu_lane_ms", "routing_wait_ms",
                                           "layers_ms", "head_ms", "draft_ms", "verify_ms")}
    reqs = []
    for m in re.finditer(r"request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, "
                         r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s, (\d+) conversations running"
                         r"(?:; drafts (\d+) of (\d+) kept)?", log):
        rid, prompt, reused, read, read_ms, gen, ms, _, running, kept, offered = map(float, m.groups("0"))
        reqs.append(dict(prompt=int(prompt), reused=int(reused), read_ms=int(read_ms), gen=int(gen), ms=int(ms),
                         tps=round(1000*gen/ms, 2), running=int(running), kept=int(kept), offered=int(offered),
                         anatomy=anatomy.get(int(rid))))
    if len(reqs) != a.clients:
        raise RuntimeError("incomplete or overlapping log slice")
    windows = [dict((k, int(v)) for k, v in re.findall(r"(s\d+)=(\d+)", row))
               for row in re.findall(r"ds4: slot_rates ms=5000((?: s\d+=\d+)+)", log)]
    schedules = [dict((k, int(v)) for k, v in re.findall(r"(pipe3|multi_finish|pipe_attn)=(\d+)", row))
                 for row in re.findall(r"ds4: multi rid=[^\r\n]+", log)]
    fair = [list(map(int, x)) for x in re.findall(
        r"ds4: draft_fair slot=(\d+) rounds=(\d+) probes=(\d+) committed=(\d+)", log)]

    def stats(name):
        return [dict((k, float(v)) for k,v in re.findall(r"([a-z0-9_]+)=([0-9.]+)", row))
                for row in re.findall(r"ds4: "+name+r" [^\r\n]+", log)]
    if re.search(r"opt15 verify mismatch|failed to verify|CUDA error|illegal memory|out of memory", log, re.I):
        raise RuntimeError("engine error in group")
    print(json.dumps(dict(label=a.label, steps=stats("multi_stats"), slow=stats("slow_multi"),
                          clients=clients, requests=reqs, windows=windows, schedules=schedules, fair=fair)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--clients", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--stagger", type=float, default=0)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--code", action="store_true")
    parser.add_argument("--offset", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--prefill")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--log", default="/tmp/maya-ds4-engine.log")
    parser.add_argument("--key-file", default="/run/secrets/strata-api-key")
    try:
        probe(parser.parse_args())
    except Exception as exc:
        if type(exc) is RuntimeError:
            sys.exit(str(exc))
        sys.exit(f"Probe failure {type(exc).__name__} {getattr(exc, 'code', '')}")
