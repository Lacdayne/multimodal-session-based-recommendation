"""Compute Hit, MRR and nDCG for one next product per session."""

import argparse
import json

import torch

from .data.batches import DATA, read_split
from .inference import load_selected, ranked_ids

CUTOFFS = (1, 5, 10, 20)


def target_ranks(scores, targets):
    """Resolve ties exactly as the app does, without filtering repeat purchases."""
    if targets.shape != (len(scores),) or (targets < 1).any() or (targets > scores.size(1)).any():
        raise ValueError("Expected one valid product ID per row")
    matches = ranked_ids(scores).eq(targets[:, None])
    return matches.long().argmax(1) + 1


def metrics(ranks, cutoffs=CUTOFFS):
    """Average per example, not per batch. Values stay in [0, 1]."""
    ranks = torch.as_tensor(ranks, dtype=torch.float64)
    if ranks.ndim != 1 or not len(ranks) or not torch.isfinite(ranks).all() or (ranks < 1).any():
        raise ValueError("Expected a nonempty vector of positive ranks")
    result = {}
    for k in cutoffs:
        hit = (ranks <= k).double()
        result[f"hit{k}"] = hit.mean().item()
        result[f"mrr{k}"] = (hit / ranks).mean().item()
        result[f"ndcg{k}"] = (hit / torch.log2(ranks + 1)).mean().item()
    return result


@torch.inference_mode()
def evaluate(model, split, batch_size=128):
    previous_mode = model.training
    model.eval()
    try:
        ranks = []
        for items, targets in split.batches(batch_size, model.price_list.device):
            scores, _ = model(items)
            ranks.append(target_ranks(scores, targets).cpu())
        ranks = torch.cat(ranks)
        if ranks.numel() != len(split.targets):
            raise RuntimeError("Unexpected evaluation count")
        return metrics(ranks)
    finally:
        model.train(previous_mode)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a fixed validation-selected Grocery run")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    catalog = read_split(DATA / "train.txt").catalog
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_selected(args.checkpoint, catalog, device)
    test = read_split(DATA / "test.txt", catalog)
    print(json.dumps({"count": len(test.targets), "fusion": model.fusion_mode,
                      "metrics": evaluate(model, test)}, indent=2))


if __name__ == "__main__":
    main()
