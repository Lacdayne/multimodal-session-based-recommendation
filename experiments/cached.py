"""CPU inference for one frozen baseline checkpoint with a fixed catalog."""

import argparse

import torch

from grocery.fusion import price_adjustment
from grocery.inference import load_demo, recommend


class CachedDemo:
    """Reuse catalog content across sessions. Build a new instance for new weights."""

    @torch.inference_mode()
    def __init__(self, model):
        if (model.training or model.fusion_mode != "baseline" or model.use_entity or
                model.miss_image or model.miss_text or model.price_list.device.type != "cpu"):
            raise ValueError("Expected the complete frozen CPU demo in baseline mode")
        self._model = model
        self.n_node = model.n_node
        self.price_list = model.price_list
        self.fusion_mode = model.fusion_mode
        self._content = model.fusion_img_text(model.image_embedding.weight, model.text_embedding.weight)

    @property
    def training(self):
        return self._model.training

    @torch.inference_mode()
    def __call__(self, items):
        if self.training:
            raise ValueError("The cached ranker is inference-only")
        if items.ndim != 2 or not items.shape[0] or not items.shape[1]:
            raise ValueError("Expected nonempty prefixes")
        mask = items.ne(0)
        if ((items < 0).any() or (items > self.n_node).any() or not mask[:, 0].all()
                or (mask[:, 1:] & ~mask[:, :-1]).any()):
            raise ValueError("Invalid product ID or padding")
        session, *prices = self._model.generate_sess_emb(self._content, items, mask)
        scores = price_adjustment(session @ self._content.T, *prices)
        return scores, scores.new_zeros(())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=int, nargs="+", help="One-based product IDs in order")
    args = parser.parse_args()
    ranker = CachedDemo(load_demo())
    for item, score in recommend(ranker, args.items, k=10):
        print(item, f"{score:.5f}")
