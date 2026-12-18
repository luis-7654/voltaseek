"""Offline diagnostic. Synthetic DSML continuations through the DeepSeek/Anthropic server.
No tool is executed. Run from engine with python tools/ds4/replay_loops.py.
"""
import contextlib
import io
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import loop_guard as guard
from serve.frontend import ChatTemplate, anthropic_to_messages
from serve.server import Service, anthropic_collect, anthropic_events
from serve.test_deepseek_tool_block import DsmlEngine
from serve.test_loop_guard import DeepTok, DS_EOS

OLD = "grep needle file"
TOK = DeepTok()
TEMPLATE = ChatTemplate(ROOT / "tools/ds4/chat_template.jinja")


def request():
    return {"messages": [{"role": "user", "content": "Inspect the fixture."}],
            "tools": [{"name": "Bash", "input_schema": {"type": "object", "properties": {
                k: {"type": "string"} for k in ("command", "description")}}}],
            "max_tokens": 4096}


def script(args):
    def invoke(a):
        params = '\n'.join(f'<｜DSML｜ parameter name="{k}" string="true">{v}</｜DSML｜ parameter>'
                           for k, v in a.items())
        return f'<｜DSML｜ invoke name="Bash">\n{params}\n</｜DSML｜ invoke>'
    return '<｜DSML｜ calls>\n' + '\n'.join(map(invoke, args)) + '\n</｜DSML｜ calls>'


def response(req, args, parallel, thinking=False):
    messages, tools, kw = anthropic_to_messages(req, deepseek=True)
    kw.update(reasoning_effort="medium" if thinking else "none", enable_thinking=thinking)
    seqs = [TOK.encode(("</think>\n" if thinking else "") + s + DS_EOS, parse_special=True)
            for s in (script(args), "Done.")]
    svc = Service(DsmlEngine(TOK, seqs), TOK, TEMPLATE)
    svc.guard_parallel = parallel
    ids, mode, budget = svc.prepare(messages, tools, kw, req["max_tokens"])
    assert bool(mode) == thinking
    sampling = dict(req, _api="anthropic", _blocked=kw.get("_blocked"), _think_resume=kw.get("_think_resume"))
    msg = anthropic_collect(anthropic_events(svc, sampling, ids, mode, tools, budget, threading.Event()))
    uses = [b for b in msg["content"] if b["type"] == "tool_use"]
    assert bool(uses) == (msg["stop_reason"] == "tool_use")
    return uses


def feed(req, uses, outputs, reverse=False):
    assert len(uses) == len(outputs)
    results = [{"type": "tool_result", "tool_use_id": b["id"], "content": output}
               for b, output in zip(uses, outputs)]
    req["messages"].extend([{"role": "assistant", "content": uses},
                            {"role": "user", "content": results[::-1] if reverse else results}])


def run(case, parallel, thinking, turns=10):
    req = request()
    counts = []
    for i in range(turns):
        copies = 2 if case == "twins" else 1
        fresh = {"pair": 1, "triple": 2, "reversed": 1, "alternating": 1}.get(case, 0)
        args = [{"command": f"read file-{i}-{j}"} for j in range(fresh)]
        args += [{"command": OLD} for _ in range(copies)]
        if case == "description":
            args[-1]["description"] = f"inspection {i}"
        if case == "space":
            args[-1]["command"] += " " * i
        uses = response(req, args, parallel, thinking)
        commands = [u["input"]["command"] for u in uses]
        assert all(a["command"] in commands for a in args[:fresh])
        counts.append(sum(c.strip() == OLD for c in commands))
        if not uses:
            break
        outputs = [("same" if case != "progress" else f"progress {i*10}%")
                   if c.strip() == OLD else f"result for {c}" for c in commands]
        feed(req, uses, outputs, case == "reversed" or (case == "alternating" and i % 2 == 1))
    return counts


def cycle(width):
    req = request()
    for i in range(6 * width):
        cmd = f"read fixture-{i % width}"
        feed(req, [{"type": "tool_use", "name": "Bash", "id": f"id{i}", "input": {"command": cmd}}], [cmd])
    msgs, _, _ = anthropic_to_messages(req, deepseek=True)
    return len(guard.tool_blocked(msgs)), len(guard.parallel_state(msgs)[0])


if __name__ == "__main__":
    print("case  plain/off  plain/on  thinking/off  thinking/on (calls per turn)")
    for case in ("solo", "pair", "triple", "reversed", "alternating", "twins", "description", "space", "progress"):
        with contextlib.redirect_stdout(io.StringIO()):
            data = [run(case, p, t) for t in (False, True) for p in (False, True)]
        print(case, *("".join(map(str, row)) for row in data), flush=True)
        assert data[:2] == data[2:], case
        if case == "progress":
            assert data[1] == [1] * 10
        elif case == "twins":
            assert data[1] == [2, 2, 2, 0]
        else:
            assert data[1][:5] == [1] * 5 and len(data[1]) >= 6 and not any(data[1][5:]), case
    cycles = {w: cycle(w) for w in range(1, 17)}
    print("Blocked keys after six cycles (legacy, protected)", cycles)
    assert all(protected == w for w, (_, protected) in cycles.items())
