import unittest

from multiload import slot_rates


class SlotRateTests(unittest.TestCase):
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
