#!/usr/bin/env python3
"""agentrun.py - a REAL coding-agent loop against the engine (OpenAI chat completions, streaming, tools).

The model gets 4 tools (read_file, grep, list_dir, run) that are executed for real inside a throwaway sandbox: the
frozen voltaseek snapshot (snapshot-<commit>.tar.gz: engine/serve, engine/src/ds4, docs, engine/docs) is extracted
into a fresh temp dir per task; tools only read inside it (path checks, no shell, a whitelisted command set, timeouts,
output caps) and the dir is deleted afterwards.  Fixed tasks with known answers (TASKS below); turn cap per task.

Per turn (row):  prompt / cached / new prompt tokens, TTFT, decode tok/s, output tokens, reasoning chars,
                 tool calls and their validity (known tool, JSON args, required args, executed without error)
Per task:        wall time, turns, sum of new prompt tokens, sum TTFT, success (answer regex checks), answer excerpt
Deterministic:   temperature 0 (default) and seed = --seed + 1000*task + turn.

Usage (in the bench container, see run_agentrun.sh):
  python3 -I agentrun.py --url http://127.0.0.1:8080/v1 --api-key-file /run/key --snapshot /b/snapshot-0389f14.tar.gz \
      --tasks all --max-turns 15 --label base --out /b/results/base-agentrun.json --csv /b/results/timeline.csv
List tasks:  python3 agentrun.py --list-tasks
"""
import argparse
import csv
import json
import os
import re
import secrets
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oaclient import Client, pct, r  # noqa: E402

# ---------------------------------------------------------------- tasks (answers verified against snapshot 0389f14)
TASKS = [
    dict(id="ring", prompt=(
        "Find where the engine decides how many ring slots the prompt read uses to stream experts. Name the function "
        "and the file it is defined in, explain in a few sentences how the number is chosen, give the maximum ring "
        "size in MB, and name the environment variable that overrides it."),
        checks=[r"\bring_slots\b", r"ds4_prompt_mem\.hpp", r"\b400\b", r"DS4_RING_MB"]),
    dict(id="livetune", prompt=(
        "How can kernels be switched at runtime without restarting the engine? Find the function that re-reads the "
        "live-tune file, the file it is in, the environment variable that names the file, and the prefix of the "
        "lines in that file."),
        checks=[r"live_tune_reload", r"ds4_model\.cu", r"DS4_LIVE_TUNE", r"TLLX_LIVE_"]),
    dict(id="getenv", prompt=(
        "Count the lines in engine/src/ds4/ds4_iq_cpu.cpp that call getenv, and how many distinct environment "
        "variable names are read there through getenv(\"...\") string literals. Use the tools to count exactly; "
        "give both numbers."),
        checks=[r"\b41\b", r"\b25\b"]),
    dict(id="trace", prompt=(
        "The engine prints lines starting with 'ds4: gpu_trace'. Which sections of a decode step does such a line "
        "report (list all section names in order), and what are the four attention sub-parts with the most compute? "
        "Name the header that defines the section names."),
        checks=[r"\bembed\b", r"\battn\b", r"\broute\b", r"\bexperts\b", r"\bwait\b", r"\bcombine\b", r"\btp\b",
                r"\bresidual\b", r"\bhead\b", r"\bgap\b", r"\boutside\b", r"ds4_step_trace\.hpp"], need=10),
    dict(id="hardware", prompt=(
        "From the documentation: which GPUs does the production server have, on which PCIe links is each attached, "
        "and at what HBM memory clock do they run? Answer briefly."),
        checks=[r"V100", r"x8", r"x16", r"1053"]),
    dict(id="marks", prompt=(
        "How does the engine choose the restore point (mark) a new prompt goes back to? Find the header that "
        "implements it, the function that picks the point, and the maximum number of extra restore points "
        "(constant and environment variable)."),
        checks=[r"ds4_marks\.hpp", r"latest_point", r"kMarksMax|\b16\b", r"MAYA_DS4_RESTORE_POINTS"]),
    dict(id="thinking", prompt=(
        "In the Python server, which function drops the reasoning_content (thinking) of earlier turns when the "
        "prompt is encoded for DeepSeek V4.1, in which file, and which messages does it keep untouched?"),
        checks=[r"_drop_thinking_messages", r"ds41_encoding\.py", r"last user"]),
]
TASK_BY_ID = {t["id"]: t for t in TASKS}

SYSTEM = """You are a coding agent working in a read-only checkout of the voltaseek inference engine (C++/CUDA engine \
under engine/src/ds4, Python server under engine/serve, documentation under docs and engine/docs).

Tools:
- list_dir(path): list a directory.
- read_file(path, start_line, end_line): read lines of a file (at most 400 lines a call).
- grep(pattern, path, max_results): search files with an extended regular expression (grep -rnE).
- run(command): run a read-only command (wc, head, tail, sed -n, grep, ls, cat, find, sort, uniq, nl, cut, tr; \
joined with |, ; or &&; no redirection).

Rules:
- Never guess what a file contains: find it with grep, then read the relevant lines.
- Prefer several small, targeted tool calls over reading whole large files.
- Quote file paths exactly as they appear in the repository and cite line numbers.
- When you counted something, say how you counted it.
- When you have the answer, reply without calling tools: a short, precise answer in plain text.
"""

TOOLS = [
    {"type": "function", "function": {"name": "list_dir", "description": "List the entries of a directory in the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Directory, relative to the repository root ('.' for the root)."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read lines of a text file (at most 400 lines a call).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "File path relative to the repository root."},
            "start_line": {"type": "integer", "description": "First line, 1-based (default 1)."},
            "end_line": {"type": "integer", "description": "Last line, inclusive (default start_line+199)."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search files recursively for an extended regular expression; returns path:line:text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Extended regular expression (grep -E)."},
            "path": {"type": "string", "description": "File or directory to search (default '.')."},
            "max_results": {"type": "integer", "description": "Maximum matching lines returned (default 60, max 200)."}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run", "description": "Run a read-only shell command in the repository root. Allowed: wc, head, tail, sed -n, grep, ls, cat, find, sort, uniq, nl, cut, tr; join with |, ; or &&.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command line."}}, "required": ["command"]}}},
]
REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}

# ---------------------------------------------------------------- sandbox
OUT_CAP = 12000          # characters of one tool result
ALLOWED = {"wc", "head", "tail", "sed", "grep", "egrep", "ls", "cat", "find", "sort", "uniq", "nl", "cut", "tr"}
FIND_BAD = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"}


class ToolError(Exception):
    pass


class Sandbox:
    """A fresh extraction of the snapshot.  Everything the tools touch must resolve inside self.root."""

    def __init__(self, tarball):
        self.tmp = tempfile.mkdtemp(prefix="agentrun-")
        with tarfile.open(tarball) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(self.tmp, filter="data")
            else:                                  # (old Python: regular files and dirs only, no absolute / ..)
                ms = [m for m in tf.getmembers() if (m.isfile() or m.isdir()) and not m.name.startswith("/")
                      and ".." not in m.name.split("/")]
                tf.extractall(self.tmp, members=ms)
        tops = os.listdir(self.tmp)
        self.root = os.path.realpath(os.path.join(self.tmp, tops[0]) if len(tops) == 1 else self.tmp)
        for dp, dn, fn in os.walk(self.root):      # read-only tree (tools never write anyway)
            for f in fn:
                os.chmod(os.path.join(dp, f), 0o444)

    def close(self):
        for dp, dn, fn in os.walk(self.tmp):
            os.chmod(dp, 0o755)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, p, must_exist=True):
        p = (p or ".").strip()
        if p == self.root or p.startswith(self.root + "/"):
            p = os.path.relpath(p, self.root)
        elif p.startswith("/"):                   # '/docs' means the repository's docs
            p = p.lstrip("/") or "."
        full = os.path.realpath(os.path.join(self.root, p))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise ToolError(f"path outside the repository: {p}")
        if must_exist and not os.path.exists(full):
            raise ToolError(f"no such file or directory: {p}")
        return full

    def rel(self, full):
        return os.path.relpath(full, self.root)

    # -- tools
    def list_dir(self, path="."):
        d = self.path(path)
        if not os.path.isdir(d):
            raise ToolError(f"not a directory: {path}")
        ents = sorted(os.listdir(d))
        return "\n".join(e + ("/" if os.path.isdir(os.path.join(d, e)) else f"  ({os.path.getsize(os.path.join(d, e))} B)")
                         for e in ents) or "(empty)"

    def read_file(self, path, start_line=1, end_line=None):
        f = self.path(path)
        if os.path.isdir(f):
            raise ToolError(f"is a directory: {path}")
        s = max(1, int(start_line or 1))
        e = int(end_line) if end_line else s + 199
        e = min(e, s + 399)
        out = []
        with open(f, errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                if i > e:
                    break
                if i >= s:
                    out.append(f"{i:6}\t{line.rstrip()}")
        total = sum(1 for _ in open(f, errors="replace"))
        hdr = f"{self.rel(f)} lines {s}-{min(e, total)} of {total}\n"
        return hdr + ("\n".join(out) if out else "(no lines in this range)")

    def grep(self, pattern, path=".", max_results=60):
        mx = max(1, min(int(max_results or 60), 200))
        t = self.path(path)
        p = subprocess.run(["grep", "-rnEI", "--", pattern, self.rel(t)], cwd=self.root, capture_output=True,
                           text=True, timeout=15, errors="replace")
        if p.returncode > 1:
            raise ToolError(p.stderr.strip()[:300] or "grep failed")
        lines = p.stdout.splitlines()
        more = len(lines) - mx
        return "\n".join(x[:300] for x in lines[:mx]) + (f"\n... {more} more matches" if more > 0 else "") \
            if lines else "(no matches)"

    def _stage(self, argv):
        if not argv:
            raise ToolError("empty command")
        cmd = argv[0]
        if cmd not in ALLOWED:
            raise ToolError(f"command not allowed: {cmd} (allowed: {', '.join(sorted(ALLOWED))})")
        if cmd == "sed":
            if argv[1:2] != ["-n"] or len(argv) < 3 or not re.fullmatch(r"\d+(,\d+)?p(;\d+(,\d+)?p)*", argv[2]):
                raise ToolError("only 'sed -n <N>p' / 'sed -n <N>,<M>p FILE' is allowed")
        if cmd == "find" and FIND_BAD.intersection(argv):
            raise ToolError("find actions are not allowed")
        if cmd == "sort" and any(a.startswith("-o") or a.startswith("--output") for a in argv):
            raise ToolError("sort -o is not allowed")
        if cmd == "tr":                          # (reads stdin only; its arguments are character sets)
            return argv
        out = [cmd]
        for a in argv[1:]:
            if a.startswith("-"):
                # a path behind --opt=... or a short flag (-f/x) must stay inside the repository
                for piece in (a.split("=", 1)[1] if "=" in a else "", a[2:] if re.match(r"^-[^-]", a) else ""):
                    if piece.startswith(("/", "~")) or ".." in piece.split("/"):
                        self.inside(os.path.join(self.root, piece) if not piece.startswith("/") else piece)
                out.append(a)
                continue
            if a.startswith("~"):
                raise ToolError(f"path outside the repository: {a}")
            if a == self.root or a.startswith(self.root + "/"):
                a = self.rel(a)
            elif a.startswith("/"):
                a = a.lstrip("/") or "."          # '/engine/src' means the repository's engine/src
            if ".." in a.split("/"):
                self.inside(os.path.join(self.root, a))
            out.append(a)
        return out

    def inside(self, p):
        full = os.path.realpath(p)
        if full != self.root and not full.startswith(self.root + os.sep):
            raise ToolError(f"path outside the repository: {p}")

    def run(self, command):
        """Pipelines of whitelisted commands; '|' pipes, ';' and '&&' run pipelines one after another (their outputs
        concatenated; '&&' stops after a failing one).  '2>/dev/null' is dropped; no other redirection."""
        command = re.sub(r"\s2>\s*/dev/null", "", command)
        try:
            lex = shlex.shlex(command, posix=True, punctuation_chars="|&;<>()")
            lex.whitespace_split = True
            toks = list(lex)
        except ValueError as e:
            raise ToolError(f"cannot parse: {e}")
        seq, stages, cur = [], [], []          # seq: [(pipeline argvs, joiner before it)]
        joiner = None
        for t in toks:
            if t == "|":
                stages.append(cur); cur = []
            elif t in (";", "&&"):
                stages.append(cur); seq.append((stages, joiner)); stages, cur, joiner = [], [], t
            elif set(t) <= set("|&;<>()") or "`" in t or "$(" in t:
                raise ToolError(f"only plain commands joined with |, ; or && are allowed (got {t!r})")
            else:
                cur.append(t)
        stages.append(cur)
        seq.append((stages, joiner))
        seq = [(st, j) for st, j in seq if any(st)]
        if len(seq) > 6:
            raise ToolError("at most 6 commands in one call")
        plans = [([self._stage(x) for x in st], j) for st, j in seq]   # (validate everything before running)
        texts, ok = [], True
        for argvs, j in plans:
            if j == "&&" and not ok:
                break
            text, rc = self._pipeline(argvs)
            ok = rc == 0
            texts.append(text)
        return "\n".join(t for t in texts if t) or "(no output)"

    def _pipeline(self, argvs):
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "HOME": self.tmp}
        procs, prev = [], None
        try:
            for i, a in enumerate(argvs):
                last = i == len(argvs) - 1
                p = subprocess.Popen(a, cwd=self.root, env=env, stdin=prev if prev else subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE if last else subprocess.DEVNULL)
                if prev:
                    prev.close()
                prev = p.stdout
                procs.append(p)
            out, err = procs[-1].communicate(timeout=15)
            for p in procs[:-1]:
                p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            raise ToolError("command timed out (15 s)")
        text = out.decode(errors="replace")
        rc = procs[-1].returncode
        if rc not in (0, 1) or (not text and err):
            text += ("\n" if text else "") + err.decode(errors="replace")[:500]
        return text, rc

    def call(self, name, args):
        if name == "list_dir":
            return self.list_dir(args.get("path", "."))
        if name == "read_file":
            return self.read_file(args["path"], args.get("start_line"), args.get("end_line"))
        if name == "grep":
            return self.grep(args["pattern"], args.get("path", "."), args.get("max_results", 60))
        if name == "run":
            return self.run(args["command"])
        raise ToolError(f"unknown tool: {name}")


def exec_tool(sb, call):
    """-> (result text, valid flag, problem or None)."""
    name = call.get("name") or ""
    try:
        args = json.loads(call.get("arguments") or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments are not an object")
    except Exception as e:
        return f"error: tool arguments are not valid JSON ({e})", False, "bad_json"
    if name not in REQUIRED:
        return f"error: unknown tool {name!r}", False, "unknown_tool"
    miss = [k for k in REQUIRED[name] if k not in args]
    if miss:
        return f"error: missing argument(s): {', '.join(miss)}", False, "missing_args"
    try:
        res = sb.call(name, args)
    except ToolError as e:
        return f"error: {e}", True, "tool_error"
    except (ValueError, TypeError, OSError, subprocess.SubprocessError) as e:
        return f"error: {type(e).__name__}: {e}", True, "tool_error"
    if len(res) > OUT_CAP:
        res = res[:OUT_CAP] + f"\n... (cut, {len(res) - OUT_CAP} more characters)"
    return res, True, None


# ---------------------------------------------------------------- the loop
CSV_FIELDS = ["ts", "label", "client", "task", "turn", "prompt", "cached", "new", "ttft", "tps", "n", "decode_s",
              "wall", "tool_calls", "valid_calls", "error"]
_csv_lock = threading.Lock()


def csv_append(path, row):
    if not path:
        return
    with _csv_lock:
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def check_answer(task, text):
    hits = [bool(re.search(c, text or "", re.I)) for c in task["checks"]]
    need = task.get("need", len(task["checks"]))
    return sum(hits), len(hits), sum(hits) >= need


def run_task(client, task, a, tid, label="run", cid=0, nonce="", log=print, system=SYSTEM, deadline=None):
    sb = Sandbox(a.snapshot)
    sysmsg = (f"[agentrun {nonce}]\n" if nonce else "") + system
    msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": task["prompt"]}]
    turns, answer, t0 = [], "", time.time()
    cap_note = cut = False
    try:
        for turn in range(a.max_turns + 1):
            if deadline and time.time() > deadline:
                cut = True
                break
            seed = None if a.seed is None else a.seed + 1000 * tid + turn
            res = client.chat(msgs, max_tokens=a.max_tokens, tools=TOOLS, effort=a.effort,
                              temperature=a.temperature, seed=seed)
            calls = res["tool_calls"]
            row = dict(label=label, client=cid, task=task["id"], turn=turn, ts=round(res["t_start"], 3),
                       prompt=res["prompt"], cached=res["cached"], new=res["new"], ttft=res["ttft"], tps=res["tps"],
                       n=res["n"], decode_s=res["decode_s"], wall=res["wall"], t_first=r(res["t_first"]),
                       t_last=r(res["t_last"]), t_end=r(res["t_end"]), finish=res["finish_reason"],
                       reasoning_chars=len(res["reasoning"]), content_chars=len(res["content"]),
                       tool_calls=len(calls), valid_calls=0, problems=[], error=res["error"])
            if res["error"]:
                turns.append(row); csv_append(a.csv, row)
                log(json.dumps(row))
                break
            asst = {"role": "assistant", "content": res["content"] or ""}
            if res["reasoning"] and a.keep_reasoning:
                asst["reasoning_content"] = res["reasoning"]
            if calls:
                ids = []
                for i, c in enumerate(calls):
                    ids.append(c["id"] or f"call_{tid}_{turn}_{i}")
                asst["tool_calls"] = [{"id": ids[i], "type": "function",
                                       "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                      for i, c in enumerate(calls)]
                msgs.append(asst)
                t1 = time.perf_counter()
                for i, c in enumerate(calls):
                    text, valid, prob = exec_tool(sb, c)
                    row["valid_calls"] += int(valid and prob is None)
                    if prob:
                        row["problems"].append(f"{c['name']}:{prob}")
                    msgs.append({"role": "tool", "tool_call_id": ids[i], "content": text})
                row["tool_ms"] = round(1000 * (time.perf_counter() - t1), 1)
                row["calls"] = [f"{c['name']}({(c['arguments'] or '')[:120]})" for c in calls]
                turns.append(row); csv_append(a.csv, row)
                log(json.dumps({k: v for k, v in row.items() if k not in ("t_first", "t_last", "t_end")}))
                if turn == a.max_turns - 1 and not cap_note:
                    msgs.append({"role": "user", "content": "Turn limit reached. Answer now from what you found, "
                                                            "without calling tools."})
                    cap_note = True
                continue
            answer = res["content"] or ""
            turns.append(row); csv_append(a.csv, row)
            log(json.dumps({k: v for k, v in row.items() if k not in ("t_first", "t_last", "t_end")}))
            break
    finally:
        sb.close()
    hits, total, ok = check_answer(task, answer)
    calls = sum(t["tool_calls"] for t in turns)
    valid = sum(t["valid_calls"] for t in turns)
    return dict(task=task["id"], client=cid, label=label, wall=round(time.time() - t0, 2), turns=len(turns),
                finished=bool(answer), capped=cap_note, cut=cut, success=ok, checks=f"{hits}/{total}",
                new_tokens=sum(t["new"] or 0 for t in turns), prompt_last=turns[-1]["prompt"] if turns else None,
                cached_sum=sum(t["cached"] or 0 for t in turns), prompt_sum=sum(t["prompt"] or 0 for t in turns),
                ttft_sum=round(sum(t["ttft"] or 0 for t in turns), 2), out_tokens=sum(t["n"] or 0 for t in turns),
                tool_calls=calls, valid_calls=valid, errors=[t["error"] for t in turns if t["error"]],
                answer=answer[:1500], rows=turns)


def summarize(results):
    rows = [t for res in results for t in res["rows"]]
    ok = [t for t in rows if not t["error"]]
    later = [t for t in ok if t["turn"] > 0]
    med = lambda xs: r(statistics.median(xs), 3) if xs else None
    tot_prompt = sum(t["prompt"] or 0 for t in ok)
    return dict(tasks=len(results), success=sum(x["success"] for x in results),
                finished=sum(x["finished"] for x in results), turns=len(rows), errors=len(rows) - len(ok),
                ttft_med=med([t["ttft"] for t in ok if t["ttft"]]),
                ttft_p90=r(pct([t["ttft"] for t in ok], 90)),
                ttft_first_turn_med=med([t["ttft"] for t in ok if t["turn"] == 0 and t["ttft"]]),
                ttft_later_med=med([t["ttft"] for t in later if t["ttft"]]),
                tps_med=med([t["tps"] for t in ok if t["tps"]]),
                tps_p10=r(pct([t["tps"] for t in ok if t["tps"]], 10)),
                new_tokens_med=med([t["new"] for t in later if t["new"] is not None]),
                cache_hit=r(sum(t["cached"] or 0 for t in ok) / tot_prompt, 4) if tot_prompt else None,
                out_tokens=sum(t["n"] or 0 for t in ok),
                tool_calls=sum(t["tool_calls"] for t in ok), valid_calls=sum(t["valid_calls"] for t in ok),
                tool_validity=r(sum(t["valid_calls"] for t in ok) / max(1, sum(t["tool_calls"] for t in ok)), 4),
                wall_total=round(sum(x["wall"] for x in results), 1),
                ttft_total=round(sum(x["ttft_sum"] for x in results), 1))


def add_common_args(ap):
    here = os.path.dirname(os.path.abspath(__file__))
    snaps = sorted(f for f in os.listdir(here) if f.startswith("snapshot-") and f.endswith(".tar.gz"))
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key-file", default=None, help="file with the API key (default: none, for mockserver)")
    ap.add_argument("--model", default="TLLX/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--snapshot", default=os.path.join(here, snaps[-1]) if snaps else None)
    ap.add_argument("--tasks", default="all", help="comma list of task ids, or 'all'")
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=1500, help="max_tokens of each turn")
    ap.add_argument("--effort", default="low", help="reasoning_effort (none|low|medium|high; 'omit' = not sent)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234, help="base seed (request: seed + 1000*task + turn); -1 = none")
    ap.add_argument("--nonce", default="run", choices=["run", "task", "none", "client"],
                    help="cache isolation: run = one nonce for the run (tasks share the system prompt prefix), "
                         "task = fresh per task (all cold), none = fixed prompt (reuses earlier runs' cache)")
    ap.add_argument("--system-file", default=None, help="replace the built-in system prompt (e.g. a real harness's)")
    ap.add_argument("--no-keep-reasoning", dest="keep_reasoning", action="store_false",
                    help="do not send reasoning_content back with the assistant turns")
    ap.add_argument("--no-receipts", dest="receipts", action="store_false")
    ap.add_argument("--csv", default=None, help="append one row a turn to this CSV (charts.py timeline)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--request-timeout", type=float, default=1800, help="seconds a request may take")


def finish_args(a):
    if a.seed is not None and a.seed < 0:
        a.seed = None
    if a.effort == "omit":
        a.effort = None
    a.task_list = TASKS if a.tasks == "all" else [TASK_BY_ID[t] for t in a.tasks.split(",")]
    a.system = open(a.system_file).read() if a.system_file else SYSTEM
    key = open(a.api_key_file).read().strip() if a.api_key_file else "none"
    return Client(a.url, key, a.model, receipts=a.receipts, timeout=a.request_timeout)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_common_args(ap)
    ap.add_argument("--out", default=None, help="JSON result file")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--max-wall", type=float, default=None, help="seconds; no new turn or task starts after it")
    ap.add_argument("--list-tasks", action="store_true")
    a = ap.parse_args()
    if a.list_tasks:
        for t in TASKS:
            print(f"{t['id']:10} {t['prompt']}")
        return
    client = finish_args(a)
    run = secrets.token_hex(4)
    log = (lambda s: None) if a.quiet else (lambda s: print(s, flush=True))
    results = []
    deadline = time.time() + a.max_wall if a.max_wall else None
    for t in a.task_list:
        if deadline and time.time() > deadline:
            break
        nonce = {"run": run, "client": run, "task": run + "-" + t["id"], "none": ""}[a.nonce]
        res = run_task(client, t, a, TASKS.index(t), label=a.label, nonce=nonce, log=log, system=a.system,
                       deadline=deadline)
        results.append(res)
        print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "answer")}), flush=True)
    summ = summarize(results)
    print(json.dumps(dict(label=a.label, run=run, summary=summ)), flush=True)
    if a.out:
        args = {k: v for k, v in vars(a).items() if k not in ("task_list", "system")}
        with open(a.out, "w") as f:
            json.dump(dict(tool="agentrun", label=a.label, run=run, args=args, summary=summ, tasks=results), f, indent=1)


if __name__ == "__main__":
    main()
