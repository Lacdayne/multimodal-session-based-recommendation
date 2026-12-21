"""Check selection, split alignment, batch coverage and exact metric definitions."""

import math
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from grocery.data.batches import Catalog, Split, batch_indices, read_split
from grocery.evaluation import metrics, target_ranks
from grocery.train import fit


class ProtocolTests(unittest.TestCase):
    def test_each_index_once_including_the_last_33(self):
        for n in (0, 1, 128, 129, 11809, 25356, 90049):
            with self.subTest(n=n):
                batches = list(batch_indices(n, 128))
                self.assertEqual([i for batch in batches for i in batch], list(range(n)))
                if n == 11809:
                    self.assertEqual([len(batches), len(batches[-1])], [93, 33])
        shuffled = [i for batch in batch_indices(17, 4, shuffle=True) for i in batch]
        self.assertEqual(sorted(shuffled), list(range(17)))

    def test_validation_padding_is_in_memory_only(self):
        catalog = Catalog((0, 2, 1), (0, 1, 1))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "val.txt"
            original = pickle.dumps(([[2, 1]], [[1, 2]], [[1, 1]], [2, 1], [1, 1], [2]))
            path.write_bytes(original)
            split = read_split(path, catalog, unpadded=True)
            self.assertEqual(split.catalog, catalog)
            self.assertEqual(split.prefixes, [[2, 1]])
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(ValueError):
                read_split(path, Catalog((0, 1, 2), (0, 1, 1)), unpadded=True)
            with self.assertRaises(ValueError):
                read_split(path, catalog)

    def test_one_based_targets_and_stable_ties(self):
        scores = torch.tensor([[1., 2., 3.], [3., 3., 1.], [5., 7., 8.]])
        ranks = target_ranks(scores, torch.tensor([3, 2, 1]))
        self.assertEqual(ranks.tolist(), [1, 2, 3])
        with self.assertRaises(ValueError):
            target_ranks(scores, torch.tensor([3, 2, 0]))
        with self.assertRaises(ValueError):
            target_ranks(scores * float("nan"), torch.tensor([3, 2, 1]))

    def test_hand_calculated_metrics_include_misses(self):
        result = metrics([1, 2, 4, 11])
        self.assertEqual(result["hit1"], 0.25)
        self.assertEqual(result["hit10"], 0.75)
        self.assertAlmostEqual(result["mrr10"], (1 + 1/2 + 1/4) / 4)
        self.assertAlmostEqual(result["ndcg10"], (1 + 1/math.log2(3) + 1/math.log2(5)) / 4)
        self.assertEqual(result["hit20"], 1.0)

    def test_only_validation_improvement_selects_weights(self):
        # Simulate the control flow. No training, saved weights or research scores.
        catalog = Catalog((0, 1, 2), (0, 1, 1))
        train = Split([[1]], [2], catalog)
        validation = Split([[2]], [1], catalog)
        model = torch.nn.Linear(2, 2)
        model.fusion_mode = "late"
        curve = [{"mrr10": value} for value in (0.2, 0.5, 0.5, 0.4)]
        with (
            TemporaryDirectory() as directory,
            patch("grocery.train.train_epoch", return_value=0),
            patch("grocery.train.evaluate", side_effect=curve) as evaluate,
            patch("torch.save") as save,
            patch("builtins.print"),
        ):
            run = Path(directory) / "trial"
            fit(model, train, validation, run, epochs=4, batch_size=2, seed=42)
            self.assertEqual(len(evaluate.call_args_list), 4)
            self.assertTrue(all(call.args[1] is validation for call in evaluate.call_args_list))
            self.assertEqual([call.args[0]["epoch"] for call in save.call_args_list], [0, 1])
            with self.assertRaises(FileExistsError):
                fit(model, train, validation, run, epochs=1, batch_size=2, seed=42)
