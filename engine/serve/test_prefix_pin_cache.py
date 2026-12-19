"""serve/test_prefix_pin_cache.py - MAYA_DS4_PREFIX_PIN_CACHE=1: a busy fields.db must not change a conversation's
pinned system-prompt layout (the default layout would render its system text differently and the engine would read
the whole conversation again).  Off (the default): as before.

    python -m unittest serve.test_prefix_pin_cache
"""
from __future__ import annotations

import importlib
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

USER = {"role": "user", "content": "hi"}


def paras(v):
    return ["You are a coding agent.", "Platform: linux\nShell: bash", f"Workspace: /srv/{v}", "Be brief."]


class PinCache(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.chmod(self.root, 0o700)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def run_busy(self, cache: str):
        env = {"MAYA_DS4_PREFIX_LEARNING_DIR": self.root, "MAYA_DS4_PREFIX_PIN_CACHE": cache}
        with patch.dict(os.environ, env):
            import serve.ds_prefix_learning as L
            L = importlib.reload(L)
            L.classify(paras("a1"), USER, True)            # conversation A, first turn
            pinned = L.classify(paras("b2"), USER, True)   # conversation B: the workspace field seen changing
            self.assertTrue(pinned[1], "the changing field should move")
            self.assertEqual(L.classify(paras("b2"), USER, False), pinned)   # B's next turn: its pin
            hold = sqlite3.connect(os.path.join(self.root, "fields.db"))
            hold.execute("BEGIN IMMEDIATE")                # another request holds the database
            try:
                busy = L.classify(paras("b2"), USER, False)
            finally:
                hold.rollback()
                hold.close()
            return pinned, busy

    def test_off_flips_on_busy_database(self):
        pinned, busy = self.run_busy("0")
        self.assertNotEqual(busy, pinned)   # (the behaviour the switch fixes)

    def test_on_keeps_the_pin(self):
        pinned, busy = self.run_busy("1")
        self.assertEqual(busy, pinned)


if __name__ == "__main__":
    unittest.main()
