#!/usr/bin/env python3
"""multiload.py - N concurrent agent clients against the engine, synchronized start; client + engine numbers.

  run    N clients (threads) start together (barrier).  Each runs agentrun's real tool loop (--mode agentrun, own
         sandbox per task, client i starts at task i so the clients do different work) or the fixed scripted loop of
         /root/ds4-bench/agent_bench.py --only agent (--mode agentbench, one subprocess a client).  Stops after
         --rounds passes over the task list or at --duration seconds (the running task is finished, no new turn
         starts after the deadline).
  merge  adds the engine's own numbers from the engine-log slice cut during the run (run_multiload.sh cuts it):
         the `request N: prompt P tokens = R reused + X read in T ms ..., G generated in U ms (S tok/s,
         K conversations running` lines, matched to the client calls by (prompt, generated) tokens in order.

Client-side output (JSON):
  per client: calls, out tokens, decode tok/s median/p10, TTFT median/p90, wall
  aggregate: out tokens / makespan, decode tok/s summed over clients while k are decoding (by k), TTFT p50/p90/p99
  per call: k_eff = mean number of calls decoding at the same time during this call's decode
Usage:
  python3 -I multiload.py run --clients 4 --duration 120 --url ... --api-key-file /run/key --out /b/results/x.json
  python3 -I multiload.py merge --result /b/results/x.json --engine-log /b/results/x-engine.log
"""
import argparse
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentrun  # noqa: E402
from oaclient import pct, r  # noqa: E402
from enginelog import lines, parse_requests  # noqa: E402


def client_agentrun(cid, client, a, run, start, deadline, rows_out, tasks_out):
    tl = a.task_list
    k = 0
    for rnd in range(a.rounds if a.duration is None else 10 ** 6):
        for j in range(len(tl)):
            if deadline and time.time() > deadline:
                return
            t = tl[(cid + j) % len(tl)]
            nonce = {"run": run, "task": f"{run}-{cid}-{k}", "none": "", "client": f"{run}-c{cid}"}[a.nonce]
            res = agentrun.run_task(client, t, a, agentrun.TASKS.index(t) + 100 * cid, label=a.label, cid=cid,
                                    nonce=nonce, log=(lambda s: None) if a.quiet else print, system=a.system,
                                    deadline=deadline)
            res["round"] = rnd
            tasks_out.append({kk: v for kk, v in res.items() if kk != "rows"})
            rows_out.extend(res["rows"])
            k += 1


def client_agentbench(cid, a, run, rows_out, tasks_out):
    out = f"/tmp/multiload-{run}-{cid}.json"
    cmd = [sys.executable, "-I", a.agentbench, "--url", a.url, "--api-key-file", a.api_key_file, "--docs", a.docs,
           "--code", a.code, "--label", f"{a.label}-c{cid}", "--only", "agent", "--out", out,
           "--agent-turns", str(a.agent_turns), "--temperature", str(a.temperature)]
    if a.seed is not None:
        cmd += ["--seed", str(a.seed + 1000 * cid)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        tasks_out.append(dict(client=cid, error=p.stderr[-500:]))
        return
    d = json.load(open(out))
    os.unlink(out)
    ts = t0 + 0.2          # (agent_bench keeps no timestamps: its calls run back to back from the process start;
    for row in d["rows"]:  #  start = previous call's end, interpreter start ~0.2 s - approximate, ts_approx=True)
        row.update(client=cid, task="agent_bench", error=row.get("error"), label=a.label, ts=round(ts, 3),
                   ts_approx=True, new=(row["prompt"] - (row.get("cached") or 0)) if row.get("prompt") else None)
        if row.get("ttft") is not None:
            row["t_first"] = ts + row["ttft"]
            if row.get("decode_s"):
                row["t_last"] = row["t_first"] + row["decode_s"]
        row["t_end"] = ts + (row.get("wall") or 0)
        ts = row["t_end"]
        rows_out.append(row)
        agentrun.csv_append(a.csv, row)
    tasks_out.append(dict(client=cid, task="agent_bench", wall=round(time.time() - t0, 2), turns=len(d["rows"])))


def overlap_stats(rows):
    """k_eff per call: mean number of calls decoding while this call decodes (itself included)."""
    iv = [(x["t_first"], x["t_last"]) for x in rows if x.get("t_first") and x.get("t_last") and x["t_last"] > x["t_first"]]
    for x in rows:
        if not (x.get("t_first") and x.get("t_last") and x["t_last"] > x["t_first"]):
            continue
        a, b = x["t_first"], x["t_last"]
        tot = sum(max(0.0, min(b, e) - max(a, s)) for s, e in iv)
        x["k_eff"] = round(tot / (b - a), 2)
    # time-weighted concurrency: piecewise-constant count of decoding calls
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])
    busy = {}
    k, prev = 0, None
    for t, d in ev:
        if prev is not None and k > 0:
            busy[k] = busy.get(k, 0.0) + (t - prev)
        k += d
        prev = t
    return {str(k): round(v, 2) for k, v in sorted(busy.items())}


def summarize(rows, tasks, t_start, t_end, n_clients):
    ok = [x for x in rows if not x.get("error")]
    med = lambda xs: r(statistics.median(xs), 3) if xs else None
    per = {}
    for c in range(n_clients):
        cr = [x for x in ok if x["client"] == c]
        per[str(c)] = dict(calls=len(cr), out_tokens=sum(x.get("n") or 0 for x in cr),
                           tps_med=med([x["tps"] for x in cr if x.get("tps")]),
                           tps_p10=r(pct([x.get("tps") for x in cr], 10)),
                           ttft_med=med([x["ttft"] for x in cr if x.get("ttft")]),
                           ttft_p90=r(pct([x.get("ttft") for x in cr], 90)),
                           tasks=len([t for t in tasks if t.get("client") == c]),
                           success=sum(1 for t in tasks if t.get("client") == c and t.get("success")))
    busy = overlap_stats(ok)
    by_k = {}
    for x in ok:
        if x.get("k_eff") and x.get("tps"):
            by_k.setdefault(str(max(1, round(x["k_eff"]))), []).append(x)
    k_tab = {k: dict(calls=len(v), tps_med=med([x["tps"] for x in v]),
                     agg_tps_est=r(statistics.median([x["tps"] for x in v]) * int(k), 2))
             for k, v in sorted(by_k.items(), key=lambda kv: int(kv[0]))}
    span = max(1e-9, t_end - t_start)
    out_tok = sum(x.get("n") or 0 for x in ok)
    dec_union = sum(busy.values()) if busy else None
    ttfts = [x.get("ttft") for x in ok]
    first = [x.get("ttft") for x in ok if x.get("turn") == 0]
    later = [x.get("ttft") for x in ok if (x.get("turn") or 0) > 0]
    tps_all = [x.get("tps") for x in ok if x.get("tps")]
    return dict(clients=n_clients, calls=len(rows), errors=len(rows) - len(ok), makespan_s=round(span, 2),
                out_tokens=out_tok, agg_out_tok_s=round(out_tok / span, 2),
                agg_decode_tok_s=round(out_tok / dec_union, 2) if dec_union else None,
                decode_busy_s_by_k=busy,
                tps_med=med(tps_all), tps_p10=r(pct(tps_all, 10)),
                ttft_p50=r(pct(ttfts, 50)), ttft_p90=r(pct(ttfts, 90)), ttft_p99=r(pct(ttfts, 99)),
                ttft_max=r(max([t for t in ttfts if t is not None], default=None)),
                ttft_first_p50=r(pct(first, 50)), ttft_later_p50=r(pct(later, 50)), ttft_later_p90=r(pct(later, 90)),
                new_tokens_p50=r(pct([x.get("new") for x in ok if (x.get("turn") or 0) > 0], 50)),
                cache_hit=r(sum(x.get("cached") or 0 for x in ok) / max(1, sum(x.get("prompt") or 0 for x in ok)), 4),
                tasks=len(tasks), tasks_cut=sum(1 for t in tasks if t.get("cut")),
                success=sum(1 for t in tasks if t.get("success")),
                tool_validity=r(sum(x.get("valid_calls") or 0 for x in ok) / max(1, sum(x.get("tool_calls") or 0 for x in ok)), 4)
                if any("tool_calls" in x for x in ok) else None,
                by_k=k_tab, per_client=per)


def cmd_run(a):
    if a.mode == "agentrun":
        client = agentrun.finish_args(a)
    else:
        a.system = None
        if a.seed is not None and a.seed < 0:
            a.seed = None
    run = secrets.token_hex(4)
    n = a.clients
    rows, tasks = [], []
    barrier = threading.Barrier(n + 1)
    marks = {}

    def worker(cid):
        barrier.wait()
        if a.stagger:
            time.sleep(a.stagger * cid)
        if a.mode == "agentrun":
            client_agentrun(cid, client, a, run, marks["start"], marks["deadline"], rows, tasks)
        else:
            client_agentbench(cid, a, run, rows, tasks)

    th = [threading.Thread(target=worker, args=(c,), daemon=True) for c in range(n)]
    for t in th:
        t.start()
    marks["start"] = time.time()
    marks["deadline"] = marks["start"] + a.duration if a.duration else None
    barrier.wait()
    for t in th:
        t.join()
    t_end = time.time()
    summ = summarize(rows, tasks, marks["start"], t_end, n)
    print(json.dumps(dict(label=a.label, run=run, summary={k: v for k, v in summ.items() if k != "per_client"})),
          flush=True)
    if a.out:
        args = {k: v for k, v in vars(a).items() if k not in ("task_list", "system", "func")}
        json.dump(dict(tool="multiload", label=a.label, run=run, t_start=marks["start"], t_end=t_end, args=args,
                       summary=summ, tasks=tasks, rows=rows), open(a.out, "w"), indent=1)


def slot_rates(log_lines):
    """Only complete, simultaneous decode windows. One slow slot fails the whole window."""
    groups = {}
    for line in log_lines:
        if "ds4: slot_rates " not in line:
            continue
        match = re.search(r"ds4: slot_rates ms=5000((?: s[0-7]=[0-9]+){2,8})\s*$", line)
        if not match:
            raise ValueError("malformed slot_rates window")
        fields = match[1].split()
        counts = {field[:2]: int(field[3:]) for field in fields}
        if len(counts) != len(fields):
            raise ValueError("duplicate slot in slot_rates window")
        key = ",".join(sorted(counts))
        groups.setdefault(key, []).append(counts)
    result = {}
    for key, windows in groups.items():
        per_slot = {}
        for slot in windows[0]:
            rates = [w[slot] / 5 for w in windows]
            per_slot[slot] = dict(min=min(rates), p10=r(pct(rates, 10)), median=statistics.median(rates))
        floors = [min(w.values()) for w in windows]
        result[key] = dict(windows=len(windows), seconds=5 * len(windows), per_slot_tps=per_slot,
                           all_ge_40=sum(x >= 200 for x in floors), all_ge_50=sum(x >= 250 for x in floors))
    return result


def coverage(log_lines):
    """Request summaries can overlap. Never sum their shared pipe3 counters."""
    fair = {}
    triples = complete = 0
    for line in log_lines:
        if "ds4: draft_fair " in line:
            m = re.search(r"ds4: draft_fair slot=([0-7]) rounds=(\d+) probes=(\d+) committed=(\d+)\s*$", line)
            if not m:
                raise ValueError("malformed draft_fair counters")
            slot, rounds, probes, committed = map(int, m.groups())
            if not rounds or probes > rounds or committed < rounds:
                raise ValueError("inconsistent draft_fair counters")
            d = fair.setdefault(f"s{slot}", dict(rounds=0, probes=0, committed=0))
            d["rounds"] += rounds
            d["probes"] += probes
            d["committed"] += committed
        elif "ds4: multi " in line and "pipe_attn=" in line:
            m = re.search(r"\bpipe3=(\d+) .*\bpipe_attn=(\d+)\s*$", line)
            if not m or int(m[2]) > int(m[1]):
                raise ValueError("invalid multi attention counters")
            if int(m[1]):
                triples += 1
                complete += int(m[1]) == int(m[2])
    for d in fair.values():
        d["tokens_per_round"] = round(d["committed"] / d["rounds"], 3)
    if not fair and not triples:
        return {}
    return dict(draft_fair=fair, requests_with_triples=triples, requests_with_full_pipe_attn=complete)


def cmd_merge(a):
    d = json.load(open(a.result))
    reqs = parse_requests(a.engine_log)
    pool = list(reqs)
    matched = 0
    for x in sorted(d["rows"], key=lambda x: x.get("t_end") or x.get("ts") or 0):
        if x.get("error"):
            continue
        for i, q in enumerate(pool):
            if q["prompt"] == x.get("prompt") and q["gen"] == x.get("n"):
                x["engine"] = {k: q[k] for k in ("rid", "reused", "read", "read_ms", "gen_ms", "tps", "running")
                               if k in q}
                pool.pop(i)
                matched += 1
                break
    med = lambda xs: r(statistics.median(xs), 2) if xs else None
    by_run = {}
    for q in reqs:
        by_run.setdefault(q["running"] + 1, []).append(q)
    dec = [q for q in reqs if q["gen"] > 1]
    eng = dict(requests=len(reqs), matched=matched, unmatched_engine=len(pool),
               prefill_tok_s=r(sum(q["read"] for q in reqs) / max(1e-9, sum(q["read_ms"] for q in reqs) / 1e3), 1),
               read_ms_p50=r(pct([q["read_ms"] for q in reqs], 50)), read_ms_p90=r(pct([q["read_ms"] for q in reqs], 90)),
               reused_share=r(sum(q["reused"] for q in reqs) / max(1, sum(q["prompt"] for q in reqs)), 4),
               engine_tps_med=med([q["tps"] for q in dec]),
               engine_tps_by_running={str(k): dict(n=len(v), tps_med=med([q["tps"] for q in v if q["gen"] > 1]))
                                      for k, v in sorted(by_run.items())},
               drafts_kept=r(sum(q.get("kept", 0) for q in reqs) / max(1, sum(q.get("offered", 0) for q in reqs)), 4)
               if any("offered" in q for q in reqs) else None)
    windows = slot_rates(lines(a.engine_log))
    if windows:
        eng["slot_rates"] = windows
    eng.update(coverage(lines(a.engine_log)))
    d["engine"] = eng
    json.dump(d, open(a.out or a.result, "w"), indent=1)
    print(json.dumps(dict(label=d.get("label"), engine=eng)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r_ = sub.add_parser("run")
    agentrun.add_common_args(r_)
    r_.set_defaults(nonce="run")
    r_.add_argument("--clients", type=int, default=2)
    r_.add_argument("--mode", default="agentrun", choices=["agentrun", "agentbench"])
    r_.add_argument("--rounds", type=int, default=1, help="passes over the task list a client (without --duration)")
    r_.add_argument("--duration", type=float, default=None, help="seconds; no new turn starts after it")
    r_.add_argument("--stagger", type=float, default=0.0, help="seconds between client starts (0: all at once)")
    r_.add_argument("--agentbench", default="/w/agent_bench.py")
    r_.add_argument("--docs", default="/w/corpus_docs.txt")
    r_.add_argument("--code", default="/w/corpus_code.txt")
    r_.add_argument("--agent-turns", type=int, default=12)
    r_.add_argument("--out", default=None)
    r_.add_argument("--quiet", action="store_true")
    m_ = sub.add_parser("merge")
    m_.add_argument("--result", required=True)
    m_.add_argument("--engine-log", required=True)
    m_.add_argument("--out", default=None, help="default: update --result in place")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    else:
        cmd_merge(a)


if __name__ == "__main__":
    main()
