"""DeepSeek text preflight and admitted generation, with no external bridge or GPU."""
import copy
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve import ds41_encoding as ds, ds4_vision
from serve import test_ds41_conformance as fixtures
from serve.ds_prompt_memo import PreflightIds
from serve.frontend import anthropic_to_messages, deepseek_only_text, openai_to_messages
from serve.server import ContextOverflow


def request(text="a <think> and a <｜User｜> in the tool result"):
    return {
        "system": "Use the tools.",
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": "Look it up"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Check the index."},
                {"type": "tool_use", "name": "lookup", "id": "t1", "input": {"a": 1, "b": 2}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}],
        "output_config": {"effort": "low"},
    }


def service():
    svc = fixtures.DeepSeek1214Tokenization()._service("DeepSeek-V4.1-Flash-1214")
    svc.tllx_bridge = SimpleNamespace(boot="a", local=threading.local())
    return svc


def prepare(svc, req, count=False, limit=120, convert=anthropic_to_messages):
    bridge = svc.tllx_bridge
    bridge.local.preparing = count
    bridge.local.record = None if count else dict(bootId=bridge.boot, started=True, released=False,
                                                  cancel=threading.Event())
    try:
        messages, tools, kw = convert(copy.deepcopy(req), deepseek=True)
        return svc.prepare(messages, tools, kw, limit), kw
    finally:
        bridge.local.preparing = False
        bridge.local.record = None


class Preflight(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"MAYA_DS4_PREFLIGHT_REUSE": "1", "MAYA_PROMPT_MEMO": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.svc = service()
        self.cache = self.svc._ds_preflight

    def test_opt_in_and_env_precedence(self):
        with patch.dict(os.environ, {"MAYA_DS4_PREFLIGHT_REUSE": "0", "DS4_PREFLIGHT_REUSE": "1"}):
            self.assertIsNone(service()._ds_preflight)
            del os.environ["MAYA_DS4_PREFLIGHT_REUSE"]
            self.assertIsNotNone(service()._ds_preflight)
            del os.environ["DS4_PREFLIGHT_REUSE"]
            self.assertIsNone(service()._ds_preflight)

    def test_exact_handoff_runs_encoder_once_and_is_single_use(self):
        for req in (request(), dict(request(), tool_choice={"type": "tool", "name": "lookup"}),
                    dict(request(), thinking={"type": "disabled"}), dict(request(), output_config={"effort": "auto"})):
            with self.subTest(keys=list(req)), patch.object(self.svc, "_encode_ds4", wraps=self.svc._encode_ds4) as enc:
                expected = prepare(self.svc, req)
                checked = prepare(self.svc, req, count=True)
                self.assertEqual(expected, checked)
                checked[0][0].clear()
                self.assertEqual(expected, prepare(self.svc, req))
                self.assertEqual(enc.call_count, 2)
                self.assertEqual(expected, prepare(self.svc, req))
                self.assertEqual(enc.call_count, 3)

    def test_changed_input_misses_even_for_reordered_arguments(self):
        order = request()
        order["messages"][1]["content"][1]["input"] = {"b": 2, "a": 1}
        for other in (request("edited"), order, dict(request(), output_config={"effort": "high"}),
                      dict(request(), system="Updated"), dict(request(), tools=[{"name": "different"}]),
                      dict(request(), tool_choice={"type": "any"})):
            prepare(self.svc, request(), count=True)
            with patch.object(self.svc, "_encode_ds4", wraps=self.svc._encode_ds4) as enc:
                prepare(self.svc, other)
                self.assertEqual(enc.call_count, 1)
            self.assertEqual(len(self.cache.entries), 1)
        self.svc.tllx_bridge.boot = "b"
        prepare(self.svc, request())
        self.assertEqual(len(self.cache.entries), 1)

    def test_limits_and_reply_substitution_remain_per_call(self):
        req = request()
        first, _ = prepare(self.svc, req, count=True)
        with patch.object(self.svc, "_as_written", side_effect=lambda ids: ids + [7]):
            second, _ = prepare(self.svc, req, limit=31)
        self.assertEqual(second, (first[0] + [7], first[1], 31))
        self.assertFalse(self.cache.entries)
        prepare(self.svc, req, count=True)
        with self.assertRaises(ContextOverflow):
            prepare(self.svc, req, limit=self.svc.engine.max_context)
        with self.assertRaises(ContextOverflow):
            prepare(self.svc, req, count=True, limit=self.svc.engine.max_context)
        self.assertFalse(self.cache.entries)

    def test_live_layout_changes_and_verification_bypass(self):
        with patch.dict(os.environ, {"MAYA_DS4_STATIC_FIRST": "1", "MAYA_DS4_PREFIX_TIERS": "1"}):
            req = request()
            with patch("serve.ds_prefix_learning.classify", return_value=(set(), set())):
                a = prepare(self.svc, req, count=True)
            with patch("serve.ds_prefix_learning.classify", return_value=({0}, set())):
                b = prepare(self.svc, req)
            self.assertNotEqual(a[0][0], b[0][0])
            self.assertEqual(len(self.cache.entries), 1)
            for mode in ("verify", "0"):
                with patch.dict(os.environ, {"MAYA_PROMPT_MEMO": mode}):
                    prepare(self.svc, req)
                    self.assertEqual(len(self.cache.entries), 1)

    def test_no_bridge_record_no_reuse(self):
        prepare(self.svc, request(), count=True)
        args = anthropic_to_messages(request(), deepseek=True)
        self.svc.prepare(*args)
        self.assertEqual(len(self.cache.entries), 1)
        cancel = threading.Event()
        cancel.set()
        self.svc.tllx_bridge.local.record = dict(bootId="a", started=True, cancel=cancel)
        self.svc.prepare(*anthropic_to_messages(request(), deepseek=True))
        self.assertEqual(len(self.cache.entries), 1)

    def test_text_fast_path_requires_known_content(self):
        for kind in ("image", "image_url", "video", "input_image", "unknown"):
            item = {"type": kind, "source": "a"}
            for key in ("content", "content_blocks"):
                msg = {"role": "user", "content": "text", "content_blocks": []}
                msg[key] = [{"type": "tool_result", "content": [item]}]
                self.assertFalse(deepseek_only_text([msg]))
        self.assertFalse(deepseek_only_text([{"role": "tool", "content": [None]}]))
        self.assertTrue(deepseek_only_text(anthropic_to_messages(request(), deepseek=True)[0]))

    def test_stale_admission_cannot_consume(self):
        prepare(self.svc, request(), count=True)
        event = threading.Event()
        local = self.svc.tllx_bridge.local
        for update in (dict(bootId="old"), dict(started=False), dict(released=True), dict(cancel=None), {}):
            if not update:
                event.set()
            local.record = dict(bootId="a", started=True, released=False, cancel=event)
            local.record.update(update)
            self.svc.prepare(*anthropic_to_messages(request(), deepseek=True))
            self.assertEqual(len(self.cache.entries), 1)

    def test_nested_tool_image_uses_normal_vision_path(self):
        req = request([{"type": "image", "source": "data:image/png;base64,AA=="}])
        self.svc.vision = Mock(spec=ds4_vision.Vision)
        self.svc.vision.picture.side_effect = ValueError("vision called")
        with patch.object(self.cache, "key", side_effect=AssertionError("image entered text cache")):
            for count in (True, False):
                with self.assertRaisesRegex(ValueError, "vision called"):
                    prepare(self.svc, req, count=count)
        self.assertEqual(self.svc.vision.picture.call_count, 2)
        self.assertFalse(self.cache.entries)

    def test_three_interleaved_requests(self):
        reqs = [{"messages": [{"role": "user", "content": f"prompt {i}"}]} for i in range(3)]
        gate = threading.Barrier(3)

        def pair(req):
            first = prepare(self.svc, req, count=True, convert=openai_to_messages)
            gate.wait(timeout=10)
            second = prepare(self.svc, req, convert=openai_to_messages)
            self.assertEqual(first, second)
            return tuple(second[0][0])

        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(len(set(pool.map(pair, reqs))), 3)
        self.assertFalse(self.cache.entries)

    def test_eviction_expiry_and_unserializable_keys(self):
        cache = PreflightIds(keep=1, ttl=2)
        cache.put("x", [1])
        cache.put("y", [2])
        self.assertIsNone(cache.take("x"))
        with patch("serve.ds_prompt_memo.time.monotonic", return_value=float("inf")):
            self.assertIsNone(cache.take("y"))
        self.assertIsNone(cache.key("a", {"content": object()}, ""))

    def test_last_user_scan_preserves_text_and_special_spans(self):
        history, _, _ = anthropic_to_messages(request(), deepseek=True)
        for messages in (history, history + [{"role": "system", "content": "Update"}],
                         history + [{"role": "user", "content": "Continue"}]):
            for mode in ("chat", "thinking"):
                old = ds.encode_messages(messages, mode)
                new = ds.encode_messages(messages, mode, reuse_last_user=True)
                self.assertEqual((old, old.special_spans), (new, new.special_spans))
