"""Use tiny sessions and published counts to check the basket comparison."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from experiments.basket import Basket, aggregate, read_basket
from experiments.report import CHECKS, scores


def split(prefixes, targets):
    return SimpleNamespace(prefixes=prefixes, targets=targets, catalog=SimpleNamespace(size=12))


class BasketTests(unittest.TestCase):
    def test_distinct_positions_include_repeats_and_both_directions(self):
        basket = Basket(split([[1, 1], [4]], [2, 3]))
        self.assertEqual(basket.cooccurrence[1], {1: 2, 2: 2})
        self.assertEqual(basket.cooccurrence[2], {1: 2})
        self.assertEqual(basket.cooccurrence[4], {3: 1})
        self.assertFalse(basket.known_pair([4], 4))
        self.assertTrue(basket.known_pair([12, 3], 4))

    def test_sum_all_positions_and_break_ties_by_popularity_then_id(self):
        basket = Basket(split([[1], [4], [5]], [8, 6, 6]))
        self.assertEqual(basket.recommend([1, 4])[:2], [6, 8])
        self.assertEqual(basket.recommend([4, 1, 1])[:2], [8, 6])
        self.assertEqual(basket.recommend([12]), [6, 8, 1, 2, 3, 4, 5, 7, 9, 10])
        self.assertEqual(basket.recommend([4, 1]), basket.recommend([1, 4]))

    def test_grouping_uses_the_full_ordered_input_and_target(self):
        train = split([[1, 2]], [3])
        test = split([[1, 2], [1, 2], [2, 1], [1, 2], [7]], [3, 3, 3, 12, 12])
        bins, both = aggregate(train, test, [1, 1, 5, 4, 11])
        self.assertEqual(sum(bins["distinct", "demo"]), 4)
        self.assertEqual(sum(bins["known_pair", "demo"]), 3)
        self.assertEqual(sum(bins["matched", "demo"]), 2)
        self.assertEqual(both["all"], 3)
        self.assertEqual(both["distinct"], 2)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            aggregate(train, test, [1, 3, 5, 4, 11])

    def test_disagreements_and_top_three_are_reproducible(self):
        bins, overlap = read_basket()
        self.assertEqual(overlap["all"], 4881)
        for method, unique_hits, top_three in (("demo", 204, 4775), ("basket", 235, 4515)):
            row = bins["all", method]
            self.assertEqual(scores(row)[0] - overlap["all"], unique_hits)
            self.assertEqual(sum(row[:3]), top_three)
            self.assertEqual(sum(bins["distinct", method]), 7429)

    def test_impossible_intersection_is_rejected(self):
        with (CHECKS / "basket.csv").open(newline="") as source:
            rows = list(csv.reader(source))
        rows[1][3] = rows[2][3] = "11809"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.csv"
            with path.open("w", newline="") as dest:
                csv.writer(dest).writerows(rows)
            with self.assertRaisesRegex(ValueError, "Impossible overlap"):
                read_basket(path)
