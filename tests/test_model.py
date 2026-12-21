"""Exercise the original ranking path on a tiny, untrained catalog."""

import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from model import Beyond, perform
from util import Data


class RankingTests(unittest.TestCase):
    def setUp(self):
        # Item IDs start at one. Row zero of each lookup holds padding.
        self.prices = [0, 2, 1, 2, 3, 1, 1]
        self.categories = [0, 1, 1, 1, 1, 1, 1]
        self.prefixes = [[1, 3], [5]]
        rows = (
            self.prefixes, [[2, 2], [1]], [[1, 1], [1]],
            self.prices, self.categories, [4, 2],
        )
        self.data = Data(rows, shuffle=False, n_node=6, n_price=6)
        temp = self.enterContext(TemporaryDirectory())
        # The model resolves matrix paths relative to the working directory.
        self.enterContext(chdir(temp))
        self.enterContext(patch.dict(os.environ, {
            "FUSION_MODE": "baseline", "MODALITY_DROPOUT": "0",
            "USE_ENTITY": "0", "MISS_IMG": "0", "MISS_TEXT": "0",
        }))
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(23)
        folder = Path("datasets/tiny")
        folder.mkdir(parents=True)
        rng = np.random.default_rng(23)
        for name in ("img", "text", "imgText", "textImg"):
            matrix = rng.normal(size=(6, 8)).astype(np.float32)
            np.save(folder / f"{name}Matrixpca.npy", matrix)

    def check_forward(self, mode):
        with patch.dict(os.environ, FUSION_MODE=mode):
            model = Beyond(
                price_list=self.prices, category_list=self.categories,
                n_node=6, n_price=6, n_category=2, lr=0.0005, layers=2,
                feature_num=4, l2=1e-5, lam=0.005, dataset="tiny",
                num_heads=2, emb_size=4, img_emb_size=8, text_emb_size=8,
                feature_emb_size=8, batch_size=2, num_negatives=1,
            ).cpu().eval()
            # The original batch function automatically chooses CUDA when present.
            with patch("torch.cuda.is_available", return_value=False), torch.inference_mode():
                targets, scores, loss = perform(model, np.array([0, 1]), self.data)
                self.assertEqual(targets.tolist(), [3, 1])
                self.assertEqual(tuple(scores.shape), (2, 6))
                self.assertTrue(torch.isfinite(scores).all())
                self.assertTrue(torch.isfinite(loss).all())
                self.assertFalse(scores.requires_grad)
                _, again, _ = perform(model, np.array([0, 1]), self.data)
                torch.testing.assert_close(again, scores)

    def test_default_ranking(self):
        self.check_forward("baseline")

    def test_early_ranking(self):
        self.check_forward("early")

    def test_late_ranking(self):
        self.check_forward("late")
