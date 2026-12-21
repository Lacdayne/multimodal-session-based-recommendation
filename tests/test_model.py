"""Run the public ranker on a six-product catalog, without optimizing weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from grocery.data.batches import Catalog, Split
from grocery.evaluation import evaluate
from grocery.inference import load_selected, recommend
from grocery.model import FEATURES, FUSION_MODES, GroceryRanker


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.catalog = Catalog((0, 2, 1, 2, 3, 1, 1), (0, 1, 1, 1, 1, 1, 1))
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(23)
        rng = np.random.default_rng(23)
        for stem in FEATURES:
            values = rng.normal(size=(6, 128)).astype(np.float32)
            np.save(self.folder / f"{stem}.npy", values)

    def model(self, mode="baseline"):
        return GroceryRanker(self.catalog, self.folder, fusion=mode).eval()

    def test_initialization_preserves_all_four_tables(self):
        model = self.model()
        for stem, attr in FEATURES.items():
            expected = np.load(self.folder / f"{stem}.npy")
            np.testing.assert_array_equal(getattr(model, attr).weight.detach().numpy(), expected)

    def test_invalid_matrix_rejected(self):
        np.save(self.folder / "textMatrixpca.npy", np.full((6, 128), np.nan))
        with self.assertRaisesRegex(ValueError, "textMatrixpca"):
            self.model()

    def test_all_modes_score_padded_and_single_sessions_consistently(self):
        for mode in FUSION_MODES:
            with self.subTest(mode=mode), torch.inference_mode():
                model = self.model(mode)
                with patch.object(model, "contrastive", side_effect=AssertionError):
                    scores, loss = model(torch.tensor([[1, 3], [5, 0]]))
                    single, _ = model(torch.tensor([[5]]))
                    again, _ = model(torch.tensor([[1, 3], [5, 0]]))
                    self.assertEqual(tuple(scores.shape), (2, 6))
                    self.assertTrue(torch.isfinite(scores).all())
                    self.assertEqual(loss.item(), 0)
                    torch.testing.assert_close(scores, again)
                    torch.testing.assert_close(scores[1], single[0], atol=1e-5, rtol=1e-5)

    def test_inference_and_evaluation_agree_on_every_target(self):
        for mode in FUSION_MODES:
            with self.subTest(mode=mode):
                model = self.model(mode)
                ordered = recommend(model, [2, 6], 6)
                self.assertEqual(sorted(i for i, _ in ordered), list(range(1, 7)))
                # Choose an asymmetric subset so a reversed ranking cannot pass.
                targets = [ordered[i][0] for i in (0, 0, 1, 3, 5)]
                data = Split([[2, 6]] * 5, targets, self.catalog)
                model.train()
                scores = evaluate(model, data, batch_size=4)
                self.assertTrue(model.training)
                self.assertAlmostEqual(scores["hit1"], 2 / 5)
                self.assertAlmostEqual(scores["hit5"], 4 / 5)
                self.assertAlmostEqual(scores["mrr10"], (1 + 1 + 1/2 + 1/4 + 1/6) / 5)

    def test_seen_filter_never_backfills_with_an_excluded_item(self):
        model = self.model()
        prefix = [2, 4, 2]
        full = recommend(model, prefix, 6)
        self.assertEqual(recommend(model, prefix, 6, hide_seen=True),
                         [pair for pair in full if pair[0] not in prefix])
        self.assertEqual(recommend(model, [], 5), [])
        self.assertEqual(recommend(model, list(range(1, 7)), 5, hide_seen=True), [])
        for invalid in ([0], [7], [-1]):
            with self.assertRaises(ValueError):
                recommend(model, invalid)

    def test_selected_run_restores_fusion_and_checks_keys(self):
        source = self.model("late")
        bundle = {"state": source.state_dict(), "fusion": "late", "selection": "validation_mrr10",
                  "prices": self.catalog.prices, "categories": self.catalog.categories}
        with patch("grocery.inference.DATA", self.folder), patch("torch.load", return_value=bundle):
            restored = load_selected("fixture", self.catalog)
            self.assertEqual(restored.fusion_mode, "late")
            self.assertEqual(recommend(source, [3]), recommend(restored, [3]))
            bundle["state"].pop("modal_weight")
            with self.assertRaises(RuntimeError):
                load_selected("fixture", self.catalog)
        with patch("torch.load", return_value=source.state_dict()), self.assertRaises(ValueError):
            load_selected("raw", self.catalog)
