"""Check the offline explorer and timing summaries with the standard library."""

from itertools import product
import json
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


def embedded(page, key):
    source = (ROOT / "demo" / page).read_text(encoding="utf-8")
    body = source.split(f'<script id="{key}" type="application/json">', 1)[1]
    return json.loads(body.split("</script>", 1)[0])


class OfflineDemoTests(unittest.TestCase):
    def test_all_possible_sessions_can_show_ten_unseen_products(self):
        choices = (2062, 6241, 4945, 5109, 3630, 7007, 2267, 7301)
        rows = embedded("explorer.html", "rankings")
        names = embedded("explorer.html", "names")
        self.assertEqual(len(rows), 584)
        for length in (1, 2, 3):
            for items in product(choices, repeat=length):
                ranked = rows[",".join(map(str, items))]
                self.assertEqual(len(ranked), 10 + length)
                self.assertEqual(len(set(ranked)), len(ranked))
                self.assertGreaterEqual(len(set(ranked).difference(items)), 10)
                for item in (*items, *ranked):
                    self.assertTrue(1 <= item <= 8844 and names[str(item)].strip())

    def test_original_five_recordings_match(self):
        rows = embedded("explorer.html", "rankings")
        for case in embedded("index.html", "recordings")["cases"]:
            self.assertEqual(rows[",".join(map(str, case["prefix"]))], case["ordered"])

    def test_latency_percentiles_match_published_samples(self):
        data = json.loads((ROOT / "results/checks/latency.json").read_text(encoding="utf-8"))
        for key in ("original", "cached"):
            row = data[key]
            times = row["samples_ms"]
            self.assertEqual(len(times), data["requests_per_path"])
            self.assertGreater(min(times), 0)
            self.assertEqual(row["p50_ms"], round(statistics.median(times), 3))
            p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
            self.assertEqual(row["p95_ms"], round(p95, 3))
