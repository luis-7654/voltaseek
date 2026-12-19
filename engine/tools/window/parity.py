#!/usr/bin/env python3
"""Greedy parity probe: fixed prompts, temperature 0, fixed seed, logprobs (top 5) of every generated token.
Writes --out JSON: per prompt the token list and the logprob rows.  compare: parity.py --compare A.json B.json
prints per prompt the common prefix length and the max |dlogprob| of the chosen token over that prefix and the
mean total-variation over the top-5 lists (a KLD proxy).  Runs in python:3.14-slim next to agent_bench.py."""
import argparse, json, secrets, sys, urllib.request, urllib.error

PROMPTS = [
    ("think", "high", 400, "A train leaves at 14:05 and travels 312 km at 104 km/h, then waits 17 minutes and travels "
     "another 95 km at 76 km/h. At what time does it arrive? Think step by step."),
    ("code", "none", 300, "Write a C function that parses an IPv4 address string into a uint32_t, returning -1 on "
     "malformed input. Only code."),
    ("de", "none", 250, "Erkläre in fünf Sätzen, warum ein Mixture-of-Experts-Modell beim Decodieren weniger "
     "Speicherbandbreite pro Token braucht als ein dichtes Modell gleicher Größe."),
    ("tool", "low", 200, "You have a tool read_file(path). The user says: 'the build fails in src/main.rs line 40'. "
     "Answer with the exact JSON of the single tool call you would make first, nothing else."),
]


def call(url, key, messages, effort, max_tokens, seed):
    h = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    nonce = secrets.token_urlsafe(32)
    urllib.request.urlopen(urllib.request.Request(f"{url}/tllx/receipts/{nonce}/register", data=b"{}", headers=h,
                                                  method="POST"), timeout=15).read()
    try:
        body = dict(model="TLLX/DeepSeek-V4.1-Flash-1214", messages=messages, max_tokens=max_tokens,
                    reasoning_effort=effort, temperature=0, seed=seed, logprobs=True, top_logprobs=5, stream=True)
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(),
                                                              headers=dict(h, **{"X-TLLX-Receipt": nonce})), timeout=900)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"HTTP {e.code}: {e.read()[:500]!r}")
        text, reason, lps = "", "", []
        for raw in r:
            if not raw.startswith(b"data:"):
                continue
            b = raw[5:].strip()
            if b == b"[DONE]":
                break
            ev = json.loads(b)
            ch = (ev.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            text += d.get("content") or ""; reason += d.get("reasoning_content") or ""
            lps += ((ch.get("logprobs") or {}).get("content") or [])
        return {"choices": [{"message": {"content": text, "reasoning_content": reason}, "logprobs": {"content": lps}}]}
    finally:
        try:
            urllib.request.urlopen(urllib.request.Request(f"{url}/tllx/receipts/{nonce}", headers=h, method="DELETE"),
                                   timeout=15).read()
        except Exception:
            pass


def run(a):
    key = open(a.api_key_file).read().strip()
    tag = "cl24"   # (fixed: every arm after the first restores the same cached prompt, one path for all)
    out = []
    for name, eff, mx, p in PROMPTS:
        msgs = [{"role": "system", "content": f"[parity {tag}] You are a precise assistant."},
                {"role": "user", "content": p}]
        r = call(a.url, key, msgs, eff, mx, 4242)
        ch = r["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        out.append(dict(name=name, text=(ch["message"].get("reasoning_content") or "") + "\n---\n" +
                        (ch["message"].get("content") or ""),
                        toks=[x.get("token") for x in lp], lp=[x.get("logprob") for x in lp],
                        top=[{t["token"]: t["logprob"] for t in (x.get("top_logprobs") or [])} for x in lp]))
        print(name, len(lp), "tokens", flush=True)
    json.dump(dict(label=a.label, rows=out), open(a.out, "w"))


def compare(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb))
    tot = dict(prefix=0, n=0, maxd=0.0)
    for ra, rb in zip(A["rows"], B["rows"]):
        n = 0
        while n < min(len(ra["toks"]), len(rb["toks"])) and ra["toks"][n] == rb["toks"][n]:
            n += 1
        maxd = max([abs(ra["lp"][i] - rb["lp"][i]) for i in range(n) if ra["lp"][i] is not None] or [0])
        tv = []
        for i in range(n):
            ta, tb = ra["top"][i], rb["top"][i]
            import math
            keys = set(ta) | set(tb)
            tv.append(0.5 * sum(abs(math.exp(ta.get(k, -99)) - math.exp(tb.get(k, -99))) for k in keys))
        mtv = sum(tv) / len(tv) if tv else 0
        print(f"{ra['name']:6} common {n:4}/{len(ra['toks'])}/{len(rb['toks'])}  max|dlp| {maxd:.4f}  mean TV(top5) {mtv:.5f}")
        tot["prefix"] += n; tot["n"] += max(len(ra["toks"]), len(rb["toks"])); tot["maxd"] = max(tot["maxd"], maxd)
    print(f"ALL common {tot['prefix']}/{tot['n']} max|dlp| {tot['maxd']:.4f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(sys.argv[2], sys.argv[3]); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
