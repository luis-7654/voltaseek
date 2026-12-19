"""Tests for tools/ds4_lane_census.py's lane profile (--export-profile / --synthetic): the synthetic profile is
deterministic and coherent, a v1 census gives estimated histograms, a v2 census its counted ones, and nothing in a
profile names an expert.  Run: python engine/tools/ds4/test_lane_profile.py (CI, ctest ds4_lane_profile_tool)."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ds4_lane_census as lc  # noqa: E402

V1 = """# ds4 lane census v1
L,0,IQ1_S,IQ2_XXS,2,1,4608000,3041280,7372800,6082560,100
E,0,3,1,1,1,0,100,150,0,0
E,0,7,1,0,0,0,50,50,0,0
E,0,9,1,0,0,0,50,100,0,0
L,1,IQ1_S,IQ2_S,2,4,4608000,3500000,7372800,7000000,0
"""
V2 = V1.replace("v1", "v2") + """G,0,100,50,50,0,0,0,0,0,0,0,0,0,0,0,0,0,0
C,0,0,100,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
R,0,100,50,30,17,3
"""


class ProfileTest(unittest.TestCase):
    def write(self, text, name="c.csv"):
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def export(self, text):
        out = os.path.join(self.dir, "p.txt")
        with redirect_stdout(io.StringIO()):   # (the report too)
            self.assertEqual(lc.main([self.write(text), "--export-profile", out, "--bw", "iq2_s=30,q4x16=40"]), 0)
        return lc.read_profile(out), out

    def test_synthetic_deterministic(self):
        a, b, c = (os.path.join(self.dir, n) for n in "abc")
        for path, seed in ((a, 5), (b, 5), (c, 6)):
            self.assertEqual(lc.main(["--synthetic", "--seed", str(seed), "--layers", "5", "--export-profile", path]), 0)
        self.assertEqual(open(a).read(), open(b).read())
        self.assertNotEqual(open(a).read(), open(c).read())

    def test_synthetic_coherent(self):
        out = os.path.join(self.dir, "s.txt")
        lc.main(["--synthetic", "--seed", "3", "--layers", "12", "--experts", "64", "--export-profile", out])
        prof = lc.read_profile(out)
        self.assertEqual(len(prof["layers"]), 12)
        self.assertEqual({l["gu"] for l in prof["layers"]}, {"iq1_s"})
        self.assertGreaterEqual(len({l["dn"] for l in prof["layers"]}), 2)   # (mixed down types)
        for l in prof["layers"]:
            entries = sum((i + 1) * c for i, c in enumerate(l["K"]))
            self.assertEqual(sum(l["K"]), l["calls"])
            self.assertEqual(sum(l["G"]), entries)
            self.assertEqual(sum(l["R"]), entries)
            self.assertEqual(sum(l["H"]), entries)
            self.assertEqual(l["H"], sorted(l["H"], reverse=True))
            self.assertLessEqual(len(l["H"]), 64)
            mean_n = sum((i + 1) * c for i, c in enumerate(l["G"])) / entries
            self.assertTrue(1.5 < mean_n < 4.0, mean_n)
            self.assertTrue(sum(l["G"][8:]) > 0)   # (a tail past 8)
            self.assertTrue(2.0 <= entries / l["calls"] <= 4.0)

    def test_committed_ci_profile(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "data",
                            "ds4_lane_profile_ci.txt")
        prof = lc.read_profile(path)
        self.assertEqual(prof["source"], "synthetic")
        self.assertGreaterEqual(len(prof["layers"]), 4)
        self.assertLess(os.path.getsize(path), 32 * 1024)

    def test_v1_estimated(self):
        prof, out = self.export(V1)
        self.assertEqual([l["il"] for l in prof["layers"]], [0])   # (layer 1 never called)
        l = prof["layers"][0]
        self.assertEqual(l["est"], 1)
        self.assertEqual(sum(l["K"]), 100)
        self.assertEqual(sum(l["G"]), 200)
        self.assertEqual(sum(l["R"]), 200)
        self.assertEqual(l["H"], [100, 50, 50])
        self.assertEqual(sum((i + 1) * c for i, c in enumerate(l["K"])), 200)   # (mean 2 entries a call)
        self.assertEqual(sum((i + 1) * c for i, c in enumerate(l["G"])), 300)   # (mean 1.5 tokens, as rows / entries)
        self.assertEqual(l["R"][4], 3)

    def test_v2_counted_and_anonymous(self):
        prof, out = self.export(V2)
        l = prof["layers"][0]
        self.assertEqual(l["est"], 0)
        self.assertEqual((l["K"][1], l["G"][:3], l["R"]), (100, [100, 50, 50], [100, 50, 30, 17, 3]))
        text = open(out).read()
        self.assertTrue(text.startswith("# ds4 lane profile v1\n"))
        for e in ("E,", ",3,", "e3"):
            self.assertNotIn(e, text)

    def test_bad_header(self):
        with self.assertRaises(SystemExit):
            lc.parse(self.write("# ds4 lane census v9\n"))


if __name__ == "__main__":
    unittest.main()
