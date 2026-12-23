"""Verify the public figures, session order check and result summaries."""

import csv
import json
from pathlib import Path
import unittest
from xml.etree import ElementTree

from experiments.basket import read_basket
from experiments.report import scores

ROOT = Path(__file__).resolve().parents[1]


class PortfolioTests(unittest.TestCase):
    def test_research_graph_uses_the_logged_curve_and_separate_ablation(self):
        plot = ElementTree.parse(ROOT / "docs/research.svg")
        with (ROOT / "results/runs/late_fusion_epoch_metrics.csv").open(newline="") as src:
            mrr = [float(row["mrr10"]) for row in csv.DictReader(src)]
        points = plot.find(".//{*}polyline").get("points").split()
        self.assertEqual(len(points), len(mrr))
        for i, (point, value) in enumerate(zip(points, mrr, strict=True)):
            x, y = map(float, point.split(","))
            self.assertEqual(x, 75 + 31 * i)
            self.assertAlmostEqual(34 + (268 - y) / 41, value, places=3)
        with (ROOT / "results/tables/ablation_reported.csv").open(newline="") as src:
            table = {r["configuration"]: float(r["mrr10"]) for r in csv.DictReader(src)}
        bars = plot.findall(".//{*}g/{*}rect")
        for bar, name in zip(bars, ("text", "image", "price"), strict=True):
            drop = table["Full model"] - table["Without " + name]
            self.assertAlmostEqual(float(bar.get("width")) / 385, drop)

    def test_order_sensitivity_for_recorded_inputs(self):
        html = (ROOT / "demo/explorer.html").read_text(encoding="utf-8")
        raw = html.split('<script id="rankings" type="application/json">')[1].split("</script>")[0]
        rows = {tuple(map(int, key.split(","))): ids[:10] for key, ids in json.loads(raw).items()}
        for swap, changes in [(lambda x: (x[1], x[0], x[2]), 0), (lambda x: x[::-1], 137)]:
            pairs = [(x, swap(x)) for x in rows if len(x) == 3 and x < swap(x)]
            self.assertEqual(len(pairs), 224)
            self.assertEqual(sum(rows[x] != rows[y] for x, y in pairs), changes)

    def test_comparison_summary_uses_the_same_cutoff_and_population(self):
        bins, _ = read_basket()
        hits, hit, mrr, ndcg = scores(bins["all", "basket"])
        overview = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"| Basket co-occurrence | {hits:,} | {hit:.2%} | {mrr:.2%} | {ndcg:.2%} |", overview)
        for group, leader in (("all", "demo"), ("distinct", "basket")):
            best = max(("demo", "basket"), key=lambda m: scores(bins[group, m])[2])
            self.assertEqual(best, leader)
