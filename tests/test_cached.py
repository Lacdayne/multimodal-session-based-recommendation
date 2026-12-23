"""Check that caching the frozen catalog preserves the baseline scoring path."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.cached import CachedDemo
from grocery.data.batches import Catalog
from grocery.inference import recommend
from grocery.model import FEATURES, GroceryRanker


class CachedDemoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(17)
        folder = Path(self.enterContext(TemporaryDirectory()))
        rng = np.random.default_rng(17)
        for stem in FEATURES:
            np.save(folder / f"{stem}.npy", rng.normal(size=(6, 128)).astype(np.float32))
        self.folder = folder
        self.catalog = Catalog((0, 2, 1, 2, 3, 1, 1), (0, 1, 1, 1, 1, 1, 1))
        self.model = GroceryRanker(self.catalog, folder, fusion="baseline").eval()

    @torch.inference_mode()
    def test_repeated_calls_reuse_one_table_and_match_all_scores(self):
        items = torch.tensor([[1, 3, 0], [2, 2, 5], [6, 0, 0]])
        scores = self.model(items)[0]
        filtered = recommend(self.model, [3, 1], 4, hide_seen=True)
        with patch.object(self.model, "fusion_img_text", wraps=self.model.fusion_img_text) as fuse:
            cached = CachedDemo(self.model)
            torch.testing.assert_close(cached(items)[0], scores, atol=0, rtol=0)
            self.assertEqual(recommend(cached, [3, 1], 4, hide_seen=True), filtered)
            fuse.assert_called_once()

    def test_reject_incompatible_models_and_invalid_prefixes(self):
        for mode in ("early", "late"):
            with self.assertRaises(ValueError):
                CachedDemo(GroceryRanker(self.catalog, self.folder, fusion=mode).eval())
        cached = CachedDemo(self.model)
        for invalid in ([1, 0, 2], [0], [-1], [7], []):
            with self.assertRaises(ValueError):
                cached(torch.tensor([invalid], dtype=torch.long))
        self.model.train()
        with self.assertRaises(ValueError):
            cached(torch.tensor([[1]]))
        with self.assertRaises(ValueError):
            CachedDemo(self.model)
