import copy
import unittest

from multiload import coverage, slot_rates
from parity import PROMPTS, exact


class SlotRateTests(unittest.TestCase):
    def test_schedule_coverage(self):
        data = coverage(["ds4: multi rid=1 pipe3=10 multi_finish=0 pipe_attn=10",
                         "ds4: multi rid=2 pipe3=10 multi_finish=0 pipe_attn=9",
                         "ds4: draft_fair slot=1 rounds=12 probes=0 committed=32",
                         "ds4: draft_fair slot=1 rounds=4 probes=1 committed=4"])
        self.assertEqual(data["requests_with_triples"], 2)
        self.assertEqual(data["requests_with_full_pipe_attn"], 1)
        self.assertEqual(data["draft_fair"]["s1"]["tokens_per_round"], 2.25)
        self.assertEqual(coverage(["ds4: multi rid=1 pipe3=10 multi_finish=0"]), {})
        for line in ("ds4: multi rid=1 pipe3=1 multi_finish=0 pipe_attn=4",
                     "ds4: draft_fair slot=0 rounds=3 probes=4 committed=8"):
            with self.assertRaises(ValueError):
                coverage([line])

    def test_exact_parity(self):
        ref = dict(rows=[dict(name=p[0], text="a", toks=["a"], lp=[-.1],
                              top=[{t: -float(i) for i, t in enumerate("abcde")}]) for p in PROMPTS])
        self.assertTrue(exact(ref, copy.deepcopy(ref)))
        other = copy.deepcopy(ref)
        other["rows"][2]["top"][0]["e"] -= .000001
        self.assertFalse(exact(ref, other))
        for field in ("lp", "toks", "top"):
            other = copy.deepcopy(ref)
            other["rows"][0][field] = []
            self.assertFalse(exact(other, other))
        other["rows"].pop(0)
        self.assertFalse(exact(other, other))

    def test_slow_slot_stalls_and_boundaries(self):
        result = slot_rates([
            "ds4: slot_rates ms=5000 s0=211 s1=204 s2=172",
            "ds4: slot_rates ms=5000 s0=0 s1=0 s2=0",
            "ds4: slot_rates ms=5000 s0=200 s1=249 s2=201",
            "ds4: slot_rates ms=5000 s0=250 s1=251 s2=252",
            "prefix ds4: slot_rates ms=5000 s1=0 s2=201",
        ])
        triple = result["s0,s1,s2"]
        self.assertEqual((triple["windows"], triple["seconds"]), (4, 20))
        self.assertEqual((triple["all_ge_40"], triple["all_ge_50"]), (2, 1))
        self.assertEqual(triple["per_slot_tps"]["s0"], dict(min=0, p10=12, median=41.1))
        self.assertEqual(result["s1,s2"]["all_ge_40"], 0)

    def test_no_full_window_and_corrupt_logs(self):
        self.assertEqual(slot_rates(["unrelated line"]), {})
        for fields in ("s0=1 s0=1", "s0=10", "s1=21 s2=1 s3="):
            with self.assertRaises(ValueError):
                slot_rates(["ds4: slot_rates ms=5000 " + fields])


if __name__ == "__main__":
    unittest.main()
