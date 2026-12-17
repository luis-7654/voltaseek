import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import lane_bench


class DriverTest(unittest.TestCase):
    def run_script(self, commands, results):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("READY slots=2\n" + results))
        log = io.StringIO()
        with redirect_stdout(log):
            status = lane_bench.drive(proc, ["0,1", "0,2"], commands.splitlines())
        return status, proc.stdin.getvalue(), [json.loads(row) for row in log.getvalue().splitlines()]

    def test_solo_mismatch(self):
        status, sent, rows = self.run_script(
            "SOLO 1 4 0.30 0,2\nQUIT\nSOLO 2 4 0 2",
            "SOLO tps=10\nIDS 42 17\nDONE min_rows=0 solo_splits=0 pair_splits=0\n"
            "SOLO tps=14\nIDS 42 18\nDONE min_rows=2 solo_splits=1 pair_splits=0\n")
        self.assertEqual(status, 1)
        self.assertEqual(sent, "SOLO 0 4 0.30 0,1\nSOLO 2 4 0.30 0,1\n")
        self.assertTrue(rows[1]["same"])
        self.assertFalse(rows[2]["same"])
        self.assertNotIn("IDS", str(rows))

    def test_pair(self):
        status, _, rows = self.run_script(
            "PAIR 2 4 0 3",
            "IDS 12\nIDS 13\nreport\nDONE min_rows=3 solo_splits=4 pair_splits=3\n")
        self.assertEqual(status, 0)
        self.assertEqual(rows[1]["details"], ["report"])

    def test_bad_input_and_recovery(self):
        status, sent, rows = self.run_script(
            "SOLO 3 4 0 2\nPAIR 1 4 0 1\nSOLO 2 4 0 0",
            "ERROR invalid mode\nSOLO tps=1\nIDS 5\nDONE min_rows=0 solo_splits=0 pair_splits=0\n")
        self.assertEqual(status, 1)
        self.assertEqual(sent.count("\n"), 2)
        self.assertEqual([row["event"] for row in rows], ["ready", "error", "error", "SOLO"])

    def test_eof(self):
        with self.assertRaises(RuntimeError):
            self.run_script("SOLO 1 4 0 2", "SOLO tps=2\n")


if __name__ == "__main__":
    unittest.main()
