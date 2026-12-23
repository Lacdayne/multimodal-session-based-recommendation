"""Exercise the public comparison UI without a model or catalog."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def test_group_and_cutoff_change_the_conclusion(self):
        ui = AppTest.from_file(str(ROOT / "demo" / "comparison.py"), default_timeout=15).run()
        self.assertFalse(ui.exception)
        self.assertIn("260 more", ui.info[0].value)
        ui.slider[0].set_value(10).run()
        self.assertIn("31 more", ui.info[0].value)
        self.assertEqual([row.value for row in ui.metric], ["43.06%", "43.32%"])
        ui.selectbox[0].select("Each distinct pattern once").run()
        self.assertEqual([row.value for row in ui.metric], ["12.79%", "12.99%"])
        self.assertFalse(ui.exception)
        self.assertFalse(ui.error)
        self.assertFalse(ui.table)
