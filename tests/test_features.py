"""Check shapes, item ordering and score arithmetic without training a model."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from grocery.data.catalog import verify_image_file
from grocery.data.features import encode_images_clip, encode_text, reduce_features
from grocery.fusion import early_fusion, late_fusion, price_adjustment


class FeatureTests(unittest.TestCase):
    def test_text_is_encoded_in_item_order(self):
        model = Mock()
        rows = pd.DataFrame({"item_id": [2, 1], "text": ["second", "first"]})
        encode_text(rows, model)
        self.assertEqual(model.encode.call_args.args[0], ["first", "second"])

    def test_image_validation_and_batch_order(self):
        def processor(images, **kwargs):
            values = [im.getpixel((0, 0))[0] for im in images]
            return {"pixel_values": torch.tensor(values).reshape(-1, 1)}

        encoder = Mock()
        encoder.get_image_features.side_effect = lambda pixel_values: SimpleNamespace(
            image_embeds=pixel_values
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(3)]
            for i, path in enumerate(paths):
                Image.new("RGB", (32, 32), (i, 0, 0)).save(path)
            self.assertTrue(verify_image_file(paths[0])[0])
            self.assertFalse(verify_image_file(paths[0], min_w=33)[0])
            self.assertFalse(verify_image_file(Path(tmp) / "missing.png")[0])
            encoded = encode_images_clip(paths, encoder, processor, device="cpu", batch_size=2)
        self.assertEqual(encoder.get_image_features.call_count, 2)
        np.testing.assert_array_equal(encoded, [[0], [1], [2]])

    def test_pca_preserves_rows(self):
        rng = np.random.default_rng(42)
        text, image = reduce_features(rng.normal(size=(132, 140)), rng.normal(size=(132, 144)))
        for matrix in (text, image):
            self.assertEqual(matrix.shape, (132, 128))
            self.assertTrue(np.isfinite(matrix).all())


class FusionTests(unittest.TestCase):
    def test_early_fusion_equal_initial_weights(self):
        x = torch.ones(2, 4)
        torch.testing.assert_close(early_fusion(torch.ones(3), x, 2 * x, 6 * x), 3 * x)

    def test_late_fusion_combines_scores_in_id_then_content_order(self):
        scores = late_fusion(
            torch.log(torch.tensor([3., 1.])),
            session_content=torch.tensor([[1., 0.]]),
            items_content=torch.tensor([[0., 0.], [4., 1.]]),
            session_id=torch.tensor([[2.]]),
            items_id=torch.tensor([[2.], [0.]]),
        )
        torch.testing.assert_close(scores, torch.tensor([[3., 1.]]))

    def test_price_padding_and_shape_guard(self):
        interest = torch.tensor([[2., 3.]])
        session = torch.zeros(1, 1)
        prices = torch.tensor([[10.], [0.], [1.]])
        result = price_adjustment(interest, session, session, prices, prices * 0)
        torch.testing.assert_close(result, torch.tensor([[2., 6.]]))
        with self.assertRaises(ValueError):
            price_adjustment(interest, session, session, prices[1:], prices[1:])
