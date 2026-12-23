"""The two counting rules have access only to training prefixes and targets."""

import unittest

from experiments.compare import frequency_lists, histograms
from grocery.data.batches import Catalog, Split


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        catalog = Catalog((0, 1, 2, 1, 3, 1), (0, 1, 1, 1, 1, 1))
        self.train = Split([[1, 2], [2], [3], [4], [4]], [2, 3, 3, 5, 5], catalog)

    def test_ties_repeats_and_backfill(self):
        popular, pairs = frequency_lists(self.train, k=4)
        self.assertEqual(popular, [3, 5, 2, 1])
        self.assertEqual(pairs[2], [3, 2, 5, 1])
        self.assertEqual(pairs[4], [5, 3, 2, 1])
        self.assertNotIn(1, pairs)  # Only the last input contributes.
        self.assertNotIn(5, pairs)

    def test_exact_membership_is_not_last_item_membership(self):
        test = Split([[1, 2], [3, 2], [5]], [2, 2, 3], self.train.catalog)
        bins = histograms(self.train, test, [1, 11, 2])
        self.assertEqual(bins["matched", "demo"], {1: 1})
        self.assertEqual(bins["unmatched", "demo"], {11: 1, 2: 1})
        self.assertEqual(bins["single", "transition"], {1: 1})
        self.assertEqual(bins["repeat", "transition"], {2: 2})
        self.assertEqual(bins["all", "transition"], {1: 1, 2: 2})
        with self.assertRaises(ValueError):
            histograms(self.train, test, [1, 11])
