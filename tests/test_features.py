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

from grocery.catalog import verify_image_file
from grocery.features import encode_images_clip, encode_text, reduce_features
from grocery.fusion import FusionWeights, late_fusion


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
        w = FusionWeights()
        x = torch.ones(2, 4)
        torch.testing.assert_close(w.early(x, 2 * x, 6 * x), 3 * x)

    def test_late_fusion_combines_scores_in_id_then_content_order(self):
        model = FusionWeights()
        with torch.no_grad():
            model.late_fusion_logits.copy_(torch.log(torch.tensor([3., 1.])))
        scores = late_fusion(
            model,
            sess_emb_mm=torch.tensor([[1., 0.]]),
            item_emb_mm=torch.tensor([[0., 0.], [4., 1.]]),
            sess_emb_id=torch.tensor([[2.]]),
            item_emb_id=torch.tensor([[2.], [0.]]),
        )
        torch.testing.assert_close(scores, torch.tensor([[3., 1.]]))
