"""Log collection for the bridge probe, with no server or GPU."""
import io
import unittest
from unittest.mock import Mock, patch

import probe_slots


class CounterTest(unittest.TestCase):
    def test_prefetch_and_verification_counters_are_separate(self):
        log = ("ds4: decode_hint slot=1 lookups=1800 reads=12 issue_ms=0.25 lead_ms=36.40 ready=1 join_ms=0.20\n"
               "ds4: multi_stats slot=1 users=3 full=1 rounds=12 offered=48 accepted=26 predicted=60 verify_rows=55\n")
        hint, = probe_slots.step_stats(log, "decode_hint")
        self.assertEqual((hint["ready"], hint["lead_ms"], hint["join_ms"]), (1, 36.4, 0.2))
        step, = probe_slots.step_stats(log, "multi_stats")
        self.assertEqual((step["predicted"], step["offered"], step["verify_rows"]), (60, 48, 55))
        self.assertNotIn("reads", step)
        self.assertEqual(probe_slots.step_stats(log, "slow_multi"), [])

    def test_waits_for_unique_complete_records(self):
        chunks = [b'maya ds4 serve: anatomy rid=1 rounds=1\n',
                  b'',
                  b'anatomy rid=2 rounds=1\nana', b'tomy rid=3 rounds=1', b'\n']
        stream = Mock()
        stream.read.side_effect = chunks
        with patch.object(probe_slots.time, 'sleep'):
            self.assertEqual(probe_slots.read_group(stream, 3), b''.join(chunks).decode())
        self.assertEqual(stream.read.call_count, len(chunks))

    def test_rejects_missing_incomplete_duplicate_and_extra_records(self):
        row = b'anatomy rid=1 rounds=2\n'
        second = b'anatomy rid=2 rounds=2\n'
        for data in (row, row + second[:-1], row * 2, row * 2 + second, row + second * 2):
            with self.subTest(data=data), self.assertRaises(probe_slots.MissingCounters):
                probe_slots.read_group(io.BytesIO(data), 2, timeout=0)

    def test_counters_must_match_by_request_id(self):
        rid = 2**53 + 1
        line = (f"request {rid}: prompt 10 tokens = 9 reused + 1 read in 2 ms (500.0 tok/s), "
                "2 generated in 0 ms (0.00 tok/s, 1 conversations running; drafts 0 of 0 kept)\n")
        anatomy = f"anatomy rid={rid} rounds=2 wall_ms=2.0 experts=3\n"
        row, = probe_slots.request_counters(line + anatomy, 1)
        self.assertEqual(row["read"], 1)
        self.assertEqual(row["anatomy"]["rounds"], 2)
        self.assertIsNone(row["tps"])
        with self.assertRaises(probe_slots.MissingCounters):
            probe_slots.request_counters(line + anatomy.replace(str(rid), str(rid+1)), 1)

    def test_engine_error_cannot_be_retried_as_missing_counters(self):
        with self.assertRaisesRegex(RuntimeError, 'engine error'):
            probe_slots.read_group(io.BytesIO(b'CUDA error'), 2, timeout=0)


if __name__ == '__main__':
    unittest.main()
