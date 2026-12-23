"""Check the isolated alternatives without training or real catalog data."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.probes import aligned_prices, contrastive_term, price_penalty, recency_pool
from grocery.data.batches import Catalog
from grocery.fusion import price_adjustment
from grocery.model import FEATURES, GroceryRanker


class ModelProbeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(42)
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for stem in FEATURES:
            np.save(path / f"{stem}.npy", np.zeros((4, 128), dtype=np.float32))
        catalog = Catalog((0, 2, 2, 1, 3), (0, 1, 1, 1, 1))
        self.model = GroceryRanker(catalog, path, fusion="early").eval()

    def test_price_level_rather_than_item_row(self):
        values = aligned_prices(self.model)
        source = self.model.pri_mlp(self.model.price_mean_embedding.weight)
        torch.testing.assert_close(values, source[[1, 1, 0, 2]])
        self.assertFalse(torch.equal(source[0], source[1]))

    def test_positive_excluded_even_at_chunk_boundary(self):
        x = torch.eye(4)
        for k in (1, 3):
            result = contrastive_term(x, x, negatives=k, chunk=2)
            expected = 4 * math.log10(1 + k * math.exp(-1))
            self.assertAlmostEqual(float(result), expected, places=6)
        with self.assertRaises(ValueError):
            contrastive_term(x, x, negatives=4)
        self.assertTrue(torch.isfinite(contrastive_term(x * 1000, -x * 1000)))

    def test_recency_changes_order_but_ignores_padding(self):
        items = torch.tensor([[1, 2], [2, 1], [1, 0]])
        table = self.model.embedding.weight
        original = self.model.generate_sess_emb(table, items, items.ne(0))[0]
        weighted = recency_pool(self.model, table, items)
        torch.testing.assert_close(original[0], original[1])
        self.assertFalse(torch.allclose(weighted[0], weighted[1]))
        torch.testing.assert_close(weighted[2], original[2])
        torch.testing.assert_close(weighted, recency_pool(self.model, table, torch.nn.functional.pad(items, (0, 2))))

    def test_distance_control_for_both_signs(self):
        interest = torch.tensor([[1., 1.], [-1., -1.]])
        mean = cov = torch.zeros(2, 1)
        prices = torch.tensor([[0.], [0.], [2.]])
        params = (interest, mean, cov, prices, torch.zeros_like(prices))
        original = price_adjustment(*params)
        self.assertGreater(original[0, 1], original[0, 0])
        adjusted = price_penalty(*params, strength=0.5)
        torch.testing.assert_close(adjusted, torch.tensor([[1., -1.], [-1., -3.]]))
        torch.testing.assert_close(price_penalty(*params, strength=0), interest)
        with self.assertRaises(ValueError):
            price_penalty(*params, strength=-1)
