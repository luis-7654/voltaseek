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


def read_group(stream, clients, timeout=5.0):
    deadline = time.monotonic() + timeout
    data = bytearray()
    while True:
        data.extend(stream.read())
        finished = re.findall(rb"anatomy rid=(\d+) [^\r\n]*[\r\n]", data)
        if re.search(rb"opt15 verify mismatch|failed to verify|CUDA error|illegal memory|out of memory", data, re.I):
            raise RuntimeError("engine error in group")
        if len(set(finished)) >= clients:
            if len(finished) != clients:
                raise MissingCounters("duplicate or overlapping anatomy counters")
            return data.decode(errors="replace")
        if time.monotonic() >= deadline:
            raise MissingCounters(f"expected {clients} anatomy counters, found {len(set(finished))}")
        time.sleep(.05)


class MissingCounters(Exception):
    pass


def stream_gaps(timestamps):
    """Gaps between non-empty SSE deltas. One delta may contain several tokens."""
    gaps = sorted((b - a) * 1000 for a, b in zip(timestamps, timestamps[1:]))
    return dict(events=len(timestamps),
                gap_max_ms=round(gaps[-1], 2) if gaps else None,
                gap_p95_ms=round(gaps[(95 * len(gaps) - 1) // 100], 2) if gaps else None,
                gaps_over_750ms=sum(ms > 750 for ms in gaps))


def edit_code():
    lines = ["def fields(record):", "    return {"]
    lines += [f'        "field_{i:03d}": record.get("field_{i:03d}"),' for i in range(80)]
    return "\n".join(lines + ["    }"])


def edit_prompt():
    return ("Return the entire Python function below, changing only the output key field_040 to "
            "renamed_040. Preserve all other characters. Output only code.\n\n" + edit_code())


def edit_exact(output):
    expected = edit_code().replace('"field_040":', '"renamed_040":', 1)
    return output.removesuffix("\n") == expected


def request_counters(log, clients):
    anatomy = {}
    lookup = {}
    for m in re.finditer(r"ds4 serve: lookup rid=(\d+) ([^\r\n]+)", log):
        lookup[int(m[1])] = {k: int(v) for k, v in re.findall(r"\b(ext_[a-z]+)=(\d+)", m[2])}
    for match in re.finditer(r"anatomy rid=(\d+) ((?:[a-z_]+=[\d.]+ )+)", log):
        anatomy[int(match[1])] = {k: float(v) for k, v in re.findall(r"([a-z_]+)=([\d.]+)", match[2])
                                  if k in ("rounds", "wall_ms", "cpu_lane_ms", "routing_wait_ms",
                                           "layers_ms", "head_ms", "draft_ms", "verify_ms")}
    reqs = []
    request_ids = set()
    for m in re.finditer(r"request (\d+): prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, "
                         r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s, (\d+) conversations running"
                         r"(?:; drafts (\d+) of (\d+) kept)?", log):
        rid = int(m[1])
        prompt, reused, read, read_ms, gen, ms, _, running, kept, offered = map(float, m.groups("0")[1:])
        request_ids.add(rid)
        reqs.append(dict(prompt=int(prompt), reused=int(reused), read=int(read), read_ms=int(read_ms), gen=int(gen), ms=int(ms),
                         tps=round(1000*gen/ms, 2) if ms else None, running=int(running), kept=int(kept), offered=int(offered),
                         anatomy=anatomy.get(rid), lookup=lookup.get(rid)))
    if len(reqs) != clients:
        raise MissingCounters(f"expected {clients} request counters, found {len(reqs)}")
    if len(request_ids) != clients or request_ids != anatomy.keys():
        raise MissingCounters("request and anatomy IDs disagree")
    return reqs


def step_stats(log, name):
    return [dict((k, float(v)) for k, v in re.findall(r"([a-z0-9_]+)=([0-9.]+)", row))
            for row in re.findall(r"ds4: " + re.escape(name) + r" [^\r\n]+", log)]


def probe(a):
    if a.edit and (a.code or a.think or a.prefill or a.stagger or a.clients != 1):
        raise RuntimeError("--edit requires one client and no other prompt mode")
    if a.stagger_tag and (a.stagger <= 0 or a.prefill or a.clients < 2):
        raise RuntimeError("--stagger-tag requires a staggered group without --prefill")
    if a.temperature is not None and not 0 <= a.temperature <= 2:
        raise RuntimeError("--temperature must be between 0 and 2")
    if a.lines is not None and (a.lines < 1 or not a.prefill):
        raise RuntimeError("--lines requires a positive count and --prefill")
    key = Path(a.key_file).read_text().strip()
    url = "http://127.0.0.1:8080/v1"
    base = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    barrier = threading.Barrier(a.clients, timeout=30)

    def send(i):
        receipt = secrets.token_urlsafe(32)
        path = url + "/tllx/receipts/" + receipt
        prompt = (CODE if a.code else PROMPTS)[(i + a.offset) % len(PROMPTS)]
        if a.edit:
            prompt = edit_prompt()
        if a.think:
            prompt = [
                "Design a thread-safe disk-backed task scheduler in Rust. Analyze races, starvation and crashes carefully, then supply a complete implementation with property tests.",
                "Investigate the correctness of a lock-free multi-producer bounded ring queue under the C++ memory model. Analyze ABA, overflow and torn reads. Give a robust implementation and prove the invariants.",
                "Develop a Python query optimizer for nested SQL joins using dynamic programming. Work through tricky selectivity estimates and present a full implementation with examples and tests."
            ][i]
        if a.stagger and i == a.clients - 1:
            prompt = ("Notes on rehearsal, tempo and dynamics. " * 480) + "\n" + prompt
            if a.stagger_tag:
                prompt = a.stagger_tag + "\n" + prompt
        temperature = a.temperature if a.temperature is not None else (1.0 if a.think else 0)
        data = dict(model="TLLX/DeepSeek-V4.1-Flash-1214", stream=True,
                    temperature=temperature, seed=a.seed + i if a.think else a.seed,
                    reasoning_effort="high" if a.think else "none", max_tokens=a.tokens, messages=[dict(role="user", content=prompt)])
        if a.prefill:
            # Fresh leading tag keeps the body out of cross-arm prefix reuse.
            tag = a.prefill if a.lines is None else f"{a.prefill} batch {i}"
            body = "".join(f"Item {line:04d} for review. Status open, category hardware.\n"
                           for line in range(320 if a.lines is None else a.lines))
            data["messages"] = [dict(role="user", content=tag + "\n" + body + "Reply with OK.")]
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
            timestamps = []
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
                        timestamps.append(time.monotonic())
                    text.append(delta.get("content") or "")
                    thinking.append(delta.get("reasoning_content") or "")
                    probs.extend((ch.get("logprobs") or {}).get("content") or [])
                else:
                    raise RuntimeError("incomplete stream")
            if not timestamps:
                raise RuntimeError("empty response")
            body = "".join(thinking) + "".join(text)
            if not body.strip() or "\x00" in body:
                raise RuntimeError("empty or invalid stream")
            result = dict(client=i, reasoning_chars=sum(map(len, thinking)), answer_chars=sum(map(len, text)),
                          ttft_ms=round((timestamps[0]-start)*1000), wall_ms=round((time.monotonic()-start)*1000),
                          **stream_gaps(timestamps),
                          output=fingerprint(["".join(thinking), "".join(text)]))
            if a.edit:
                result["edit_exact"] = edit_exact("".join(text))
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
        # DONE reaches the bridge before the engine writes request and anatomy
        # counters on stderr. Wait for the complete group before parsing.
        log = read_group(f, a.clients)
    reqs = request_counters(log, a.clients)
    windows = [dict((k, int(v)) for k, v in re.findall(r"(s\d+)=(\d+)", row))
               for row in re.findall(r"ds4: slot_rates ms=5000((?: s\d+=\d+)+)", log)]
    schedules = [dict((k, int(v)) for k, v in re.findall(r"(pipe3|multi_finish|pipe_attn)=(\d+)", row))
                 for row in re.findall(r"ds4: multi rid=[^\r\n]+", log)]
    fair = [list(map(int, x)) for x in re.findall(
        r"ds4: draft_fair slot=(\d+) rounds=(\d+) probes=(\d+) committed=(\d+)", log)]

    trace = re.findall(r"ds4: gpu_trace step=[a-zA-Z0-9._=:+/ -]+", log)
    print(json.dumps(dict(label=a.label, trace=trace, steps=step_stats(log, "multi_stats"),
                          busy_reads=step_stats(log, "busy_read"),
                          slow=step_stats(log, "slow_multi"), hints=step_stats(log, "decode_hint"),
                          clients=clients, requests=reqs, windows=windows, schedules=schedules, fair=fair)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--clients", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--stagger", type=float, default=0)
    parser.add_argument("--stagger-tag", help="fresh prefix for the delayed client's long input")
    parser.add_argument("--temperature", type=float, help="override the prompt mode's default sampling temperature")
    parser.add_argument("--seed", type=int, default=4242, help="base sampling seed")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--code", action="store_true")
    parser.add_argument("--edit", action="store_true", help="solo Python edit with a long reusable suffix")
    parser.add_argument("--offset", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--prefill")
    parser.add_argument("--lines", type=int, help="prefill records per client, with a client-specific leading tag")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--log", default="/tmp/maya-ds4-engine.log")
    parser.add_argument("--key-file", default="/run/secrets/strata-api-key")
    try:
        probe(parser.parse_args())
    except MissingCounters as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(75)
    except Exception as exc:
        if type(exc) is RuntimeError:
            sys.exit(str(exc))
        sys.exit(f"Probe failure {type(exc).__name__} {getattr(exc, 'code', '')}")
