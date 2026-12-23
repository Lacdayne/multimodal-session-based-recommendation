"""Verify published comparisons without running a model or loading private data."""

import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.report import CHECKS, read_counts, scores


class EvidenceTests(unittest.TestCase):
    def test_aggregated_metrics_include_misses(self):
        hits, hit, mrr, ndcg = scores([1, 1, 0, 1, 1])
        self.assertEqual((hits, hit, mrr), (3, 0.75, 1.75 / 4))
        self.assertAlmostEqual(ndcg, (1 + 1 / math.log2(3) + 1 / math.log2(5)) / 4)

    def test_every_method_matches_its_table_and_both_segments(self):
        rows = read_counts()
        page = (CHECKS / "README.md").read_text(encoding="utf-8")
        for method, name in (("demo", "Frozen demo"), ("popularity", "Global popularity"),
                             ("transition", "Last-item frequency")):
            row = rows["all", method]
            self.assertEqual(sum(row), 11809)
            hits, hit, mrr, ndcg = scores(row)
            self.assertIn(f"| {name} | {hits:,} | {hit:.2%} | {mrr:.2%} | {ndcg:.2%} |", page)
        for g, difference in (("matched", -42), ("unmatched", 305), ("all", 263)):
            self.assertEqual(scores(rows[g, "demo"])[0] - scores(rows[g, "transition"])[0], difference)

    def test_corrupt_partition_fails_even_with_correct_total(self):
        with (CHECKS / "rank_counts.csv").open(newline="") as src:
            rows = list(csv.reader(src))
        rows[1][3] = str(int(rows[1][3]) - 1)
        rows[1][4] = str(int(rows[1][4]) + 1)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "counts.csv"
            with path.open("w", newline="") as dst:
                csv.writer(dst).writerows(rows)
            with self.assertRaisesRegex(ValueError, "Partition mismatch"):
                read_counts(path)
