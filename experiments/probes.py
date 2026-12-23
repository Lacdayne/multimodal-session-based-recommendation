"""Isolated tensor checks. The original ranker, trainer and storefront never import this file."""

import json
import math

import torch
from torch.nn import functional as F

from grocery.data.batches import DATA, read_split
from grocery.fusion import early_fusion, price_adjustment, wasserstein_distance_matmul
from grocery.inference import load_demo
from grocery.model import GroceryRanker


def aligned_prices(model):
    """In early fusion, row i-1 is for product i, whose level is price_list[i]."""
    levels = model.price_list[1:]
    if (levels < 1).any() or (levels > model.price_mean_embedding.num_embeddings).any():
        raise ValueError("Unknown price level")
    return model.pri_mlp(model.price_mean_embedding(levels - 1))


def contrastive_term(left, right, negatives=1, chunk=256):
    """Exclude the positive when mining negatives, include it once in the denominator."""
    if left.shape != right.shape or left.ndim != 2 or not 1 <= negatives < len(left) or chunk < 1:
        raise ValueError("Need aligned feature tables and 1 to N-1 negatives")
    total = left.new_zeros(())
    for start in range(0, len(left), chunk):
        logits = left[start:start + chunk] @ right.T
        row = torch.arange(len(logits), device=left.device)
        positive = logits[row, row + start]
        logits[row, row + start] = -torch.inf
        hard = logits.topk(negatives, dim=1).values
        # log(1 + sum(exp(negative - positive))) with a stable reduction.
        delta = hard - positive[:, None]
        total = total + torch.logsumexp(F.pad(delta, (1, 0)), dim=1).sum()
    return total / math.log(10)


def recency_pool(model, table, items):
    """Diagnostic alternative to gated pooling. Later items get larger relative weight."""
    mask = items.ne(0)
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Expected nonempty, right-padded prefixes")
    history = F.pad(table, (0, 0, 1, 0))[items]
    lengths = mask.sum(1, keepdim=True)
    mean = history.sum(1, keepdim=True) / lengths.unsqueeze(-1)
    gates = model.w_2(torch.sigmoid(model.glu1(history) + model.glu2(mean)))
    position = mask.cumsum(1)
    factors = 2 * position / (lengths + 1)  # Mean factor of one on valid positions.
    return (gates * history * (mask * factors).unsqueeze(-1)).sum(1)


def price_penalty(interest, mean, cov, item_mean, item_cov, strength):
    """Sensitivity check only. A larger distance cannot raise a fixed interest score."""
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Expected nonnegative finite strength")
    distance = wasserstein_distance_matmul(
        mean, F.elu(cov) + 1, item_mean, F.elu(item_cov) + 1
    )
    if distance.shape != (len(interest), interest.shape[1] + 1):
        raise ValueError("Expected one padding column")
    return interest - strength * distance[:, 1:].clamp_min(0)


@torch.inference_mode()
def inspect_features(model):
    image = model.image_embedding.weight
    text = model.text_embedding.weight
    old = model.pri_mlp(model.price_mean_embedding.weight)
    fixed = aligned_prices(model)
    merged = early_fusion(model.modal_weight, model.text_mlp(text), model.img_mlp(image), fixed)
    if not torch.isfinite(merged).all():
        raise ValueError("Invalid early-fusion features")
    counts = {}
    for name, left, right in (("image", image, model.img_text_embedding.weight),
                              ("text", text, model.text_img_embedding.weight)):
        hits = 0
        for i in range(0, len(left), 256):
            scores = left[i:i + 256] @ right.T
            idx = torch.arange(len(scores)) + i
            hits += (scores.argmax(1) == idx).sum().item()
        revised = contrastive_term(left, right, model.num_negatives)
        if not torch.isfinite(revised):
            raise ValueError("Non-finite contrastive term")
        counts[name] = hits
    return {"catalog_size": len(image), "price_levels": len(model.price_list[1:].unique()),
            "early_price_rows_changed": (old != fixed).any(1).sum().item(),
            "diagonal_top1_before_masking": counts}


@torch.inference_mode()
def inspect_order(model):
    if model.training or model.fusion_mode != "baseline":
        raise ValueError("This probe uses the frozen demo path")
    items = torch.tensor([[3, 6], [6, 3]])
    if model.price_list[3] != model.price_list[6] or model.category_list[3] != model.category_list[6]:
        raise ValueError("Order control requires the same price level and category")
    content = model.fusion_img_text(model.image_embedding.weight, model.text_embedding.weight)
    session, *price = model.generate_sess_emb(content, items, items.ne(0))
    reference, _ = model(items)
    torch.testing.assert_close(reference, price_adjustment(session @ content.T, *price))
    alternative = price_adjustment(recency_pool(model, content, items) @ content.T, *price)
    return {"original_equal": torch.equal(*reference.unbind()),
            "recency_equal": torch.equal(*alternative.unbind())}


def main():
    torch.manual_seed(42)
    train = read_split(DATA / "train.txt")
    fresh = GroceryRanker(train.catalog, DATA, fusion="early").eval()
    print(json.dumps({"before_loading_weights": inspect_features(fresh),
                      "demo_order_check": inspect_order(load_demo())}, indent=2))


if __name__ == "__main__":
    main()
