"""Offline checks for the public extracts. All records here are test fixtures."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from grocery.data import catalog, sessions


def write_records(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")


class GroceryPipelineTests(unittest.TestCase):
    def test_raw_records_to_next_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            products = Path(tmp) / "catalog.json.gz"
            reviews = Path(tmp) / "events.json.gz"
            write_records(products, [
                {"asin": sku, "title": f"<b>Product {sku}</b>", "price": price,
                 "imageURL": [f"{sku}.jpg"]}
                for sku, price in [("tea", "$4.25"), ("rice", "$2"), ("skip", "$0")]
            ])
            write_records(reviews, [
                {"reviewerID": "fixture", "asin": sku, "unixReviewTime": time}
                for sku, time in [("rice", 20), ("skip", 15), ("tea", 10), ("tea", 86400)]
            ])
            products_df = catalog.load_catalog(products)
            events = sessions.read_interactions(reviews, products_df)

        self.assertEqual(products_df.title_clean.tolist(), ["Product tea", "Product rice"])
        self.assertEqual(len(events), 3)
        grouped = sessions.group_reviews(events)
        self.assertEqual(grouped.asin.tolist(), [["tea", "rice"]])
        indexed = sessions.map_sessions_to_ids(grouped, {"rice": 1, "tea": 2})
        examples = sessions.build_examples(indexed)
        self.assertEqual(examples.input_seq.tolist(), [[2]])
        self.assertEqual(examples.target.tolist(), [1])

    def test_filter_repeats_when_session_removal_makes_an_item_rare(self):
        frame = pd.DataFrame({"asin": [["x", "a"], ["a", "b"], ["b", "c"], ["c", "b"]]})
        result = sessions.iterative_kcore_filter(frame, min_item_freq=2)
        self.assertEqual(result.asin.tolist(), [["b", "c"], ["c", "b"]])
        self.assertEqual(len(frame), 4)

    def test_time_split_and_unseen_items(self):
        frame = pd.DataFrame({"unixReviewTime": list(reversed(range(10))),
                              "asin": [["x", "b", "a"]] * 10})
        train, val, test = sessions.chronological_split(frame)
        self.assertEqual(train.unixReviewTime.tolist(), list(range(7)))
        self.assertEqual(val.unixReviewTime.tolist(), [7, 8])
        self.assertEqual(test.unixReviewTime.tolist(), [9])
        known = {"a", "b"}
        self.assertEqual(sessions.remove_oov_items(val, known).asin.tolist(), [["b", "a"]] * 2)
        self.assertTrue(sessions.remove_oov_items(test, {"a"}).empty)

    def test_filter_preserves_target_then_remaps_ids_and_features(self):
        frame = pd.DataFrame({
            "session_id": ["valid", "lost_target", "empty_prefix"],
            "input_seq": [[7, 9], [7], [9]],
            "target": [4, 9, 4],
            "unixReviewTime": [1, 2, 3],
        })
        keep = sessions.filter_examples_by_usable_items(frame, {4, 7})
        self.assertEqual(keep.session_id.tolist(), ["valid"])
        mapped = sessions.remap_examples(keep, {7: "tea", 4: "rice"}, {"rice": 1, "tea": 2})
        packed = sessions.convert_examples_to_model_tuple(
            mapped, {1: 10, 2: 20}, {1: 3, 2: 4}, [10, 20], [3, 4]
        )
        self.assertEqual(packed, ([[2]], [[20]], [[4]], [10, 20], [3, 4], [1]))

    def test_price_statistics_only_use_training_products(self):
        frame = pd.DataFrame({"asin": ["a", "b", "c"], "price_raw": [2., 5., 500.]})
        out = catalog.normalize_prices(frame, {"a", "b"})
        np.testing.assert_allclose(out.price_norm[:2], [-np.sqrt(0.5), np.sqrt(0.5)])
        self.assertGreater(out.price_norm.iloc[2], 5)

    def test_price_level_for_constant_category(self):
        frame = pd.DataFrame({"item_id": [2, 3, 1], "price_raw": [5, 9, 2],
                              "cat_clean": ["A", "B", "A"]})
        levels = catalog.assign_price_levels(frame)
        self.assertEqual(levels.price_level.tolist(), [1, 100, 1])
