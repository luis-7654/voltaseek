"""Measure count + admitted text preparation on CPU. No model or HTTP server."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.server import ChatTemplate, MockEngine, Service, anthropic_to_messages
from tools.strata_tokenizer import Tokenizer


def payload(turns, suffix):
    messages = [{"role": "user", "content": "Review the files in the project."}]
    for i in range(turns):
        code = "".join(f"def task_{i}_{k}(source):\n    return source.get({k}, None)\n" for k in range(47))
        messages.extend([
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Read the source and find the next function. " * 7},
                {"type": "tool_use", "id": f"t{i}", "name": f"inspect_{i % 24}",
                 "input": {"file": f"service_{i}.py", "line": i}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}",
                                          "content": [{"type": "text", "text": code}]}]},
        ])
    messages[-1]["content"][0]["content"][0]["text"] += f"# suffix {suffix}"
    tools = [{"name": f"inspect_{i}", "description": f"Inspect part {i} of the project. " * 18,
              "input_schema": {"type": "object", "properties": {
                  "file": {"type": "string"}, "line": {"type": "integer"}}}} for i in range(24)]
    return json.dumps({"model": "DeepSeek-V4.1-Flash-1214", "max_tokens": 2304, "stream": True,
                       "system": "You are a coding agent, provide clear answers.\n" * 48,
                       "tools": tools, "messages": messages, "output_config": {"effort": "low"}}).encode()


def service(path, enabled):
    tok = Tokenizer.from_dir(path)
    with patch.dict(os.environ, MAYA_DS4_PREFLIGHT_REUSE=str(enabled)):
        svc = Service(MockEngine(tok, "", max_context=262144), tok, ChatTemplate(path / "chat_template.jinja"),
                      model_name="DeepSeek-V4.1-Flash-1214")
    svc.tllx_bridge = SimpleNamespace(boot="bench", local=threading.local())
    return svc


def pair(svc, raw):
    local = svc.tllx_bridge.local
    times = []
    for count in (True, False):
        local.preparing = count
        local.record = None if count else dict(bootId="bench", started=True, released=False, cancel=threading.Event())
        start = time.perf_counter_ns()
        req = json.loads(raw)
        messages, tools, kw = anthropic_to_messages(req, deepseek=True)
        result = svc.prepare(messages, tools, kw, req["max_tokens"], guard=svc._loop_guard_on(req))
        times.append(time.perf_counter_ns() - start)
        if svc._ds_preflight is not None and bool(svc._ds_preflight.entries) != count:
            raise RuntimeError("Preflight ids were not published and consumed exactly once")
        if count:
            reference = result, kw
        elif reference != (result, kw):
            raise RuntimeError("Count pass and run disagree")
    return reference, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["turns", "tokens", "block", "position", "reuse", "count_ns", "run_ns"])
    with tempfile.TemporaryDirectory() as root, patch.dict(
            os.environ, MAYA_DS4_PREFIX_LEARNING_DIR=root, MAYA_DS4_PREFIX_PIN_CACHE="1",
            MAYA_DS4_PREFIX_TIERS="1", MAYA_DS4_STATIC_FIRST="1", MAYA_DS4_STRIP_BILLING="1",
            MAYA_DS4_EFFORT_AFTER_SYSTEM="1", MAYA_LOOP_GUARD_PARALLEL="1", MAYA_PROMPT_MEMO="1"):
        arms = [service(args.tokenizer, flag) for flag in (0, 1)]
        if arms[0]._ds_preflight is not None or arms[1]._ds_preflight is None:
            raise RuntimeError("Invalid benchmark arms")
        for turns in (20, 60, 100):
            for svc in arms:
                pair(svc, payload(turns, 0))
            for block in range(6):
                raw = payload(turns, block + 1)
                expected = None
                for pos, flag in enumerate((0, 1, 1, 0) if block % 2 == 0 else (1, 0, 0, 1)):
                    result, times = pair(arms[flag], raw)
                    if expected is not None and result != expected:
                        raise RuntimeError("Switched and original paths disagree")
                    expected = result
                    writer.writerow([turns, len(result[0][0]), block, pos, flag, *times])


if __name__ == "__main__":
    main()
