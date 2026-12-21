"""Load Grocery weights explicitly and rank products in a session."""

from hashlib import sha256
from pathlib import Path

import torch

from .data.batches import DATA, ROOT, read_split
from .model import GroceryRanker

DEMO_WEIGHTS = ROOT / "models" / "best_model_gorcery.pth"
DEMO_SHA256 = "1ecfa65e4a186185fad8ad791a2d59fa7bf229f162649c9d23985d561f6fbaf8"


def load_demo(device="cpu"):
    """The original raw state has no fusion metadata. Use the verified demo path."""
    if sha256(DEMO_WEIGHTS.read_bytes()).hexdigest() != DEMO_SHA256:
        raise ValueError("This is not the archived Grocery demo checkpoint")
    catalog = read_split(DATA / "train.txt").catalog
    model = GroceryRanker(catalog, DATA, fusion="baseline")
    state = torch.load(DEMO_WEIGHTS, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_selected(path, catalog, device="cpu"):
    """Load a new validation-selected run, never infer its mode from a filename."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("selection") != "validation_mrr10":
        raise ValueError("Expected a validation-selected checkpoint with fusion metadata")
    if checkpoint["prices"] != catalog.prices or checkpoint["categories"] != catalog.categories:
        raise ValueError("Checkpoint and dataset lookups disagree")
    model = GroceryRanker(catalog, DATA, fusion=checkpoint["fusion"])
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.to(device).eval()


def ranked_ids(scores):
    """Use ascending product ID to break ties. Return one-based IDs."""
    if scores.ndim != 2 or not torch.isfinite(scores).all():
        raise ValueError("Expected a finite score matrix")
    return scores.argsort(dim=1, descending=True, stable=True) + 1


@torch.inference_mode()
def recommend(model, prefix, k=5, *, hide_seen=False):
    """Return (product ID, raw score) pairs. Filtering happens after scoring."""
    if model.training:
        raise ValueError("Switch the model to evaluation mode before inference")
    if not prefix or k < 1:
        return []
    if min(prefix) < 1 or max(prefix) > model.n_node:
        raise ValueError("Product ID outside the catalog")
    items = torch.tensor([prefix], dtype=torch.long, device=model.price_list.device)
    scores, _ = model(items)
    ordered = ranked_ids(scores)[0]
    if hide_seen:
        ordered = ordered[~torch.isin(ordered, items[0])]
    top = ordered[:k]
    return list(zip(top.tolist(), scores[0, top - 1].tolist(), strict=True))
