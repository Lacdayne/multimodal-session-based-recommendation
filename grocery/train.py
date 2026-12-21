"""Grocery training for future runs. Selection uses validation MRR@10 only."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .data.batches import DATA, ROOT, VALIDATION, read_split
from .evaluation import evaluate
from .model import FUSION_MODES, GroceryRanker


def train_epoch(model, train, optimizer, batch_size):
    model.train()
    total = 0.0
    for items, targets in train.batches(batch_size, model.price_list.device, shuffle=True):
        optimizer.zero_grad(set_to_none=True)
        scores, auxiliary_loss = model(items)
        loss = F.cross_entropy(scores, targets - 1) + auxiliary_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(targets)
    return total / len(train.targets)


def fit(model, train, validation, run_dir, *, epochs, batch_size, seed):
    """Create a fresh run directory to protect existing research checkpoints."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epoch and batch counts must be positive")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    best = -1.0
    for epoch in range(epochs):
        loss = train_epoch(model, train, optimizer, batch_size)
        scores = evaluate(model, validation, batch_size)
        record = {"epoch": epoch, "loss": loss, "validation": scores}
        print(json.dumps(record), flush=True)
        with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(record) + "\n")
        if scores["mrr10"] > best:
            best = scores["mrr10"]
            torch.save({
                "state": model.state_dict(), "fusion": model.fusion_mode,
                "epoch": epoch, "seed": seed, "batch_size": batch_size,
                "selection": "validation_mrr10", "validation_mrr10": best,
                "prices": train.catalog.prices, "categories": train.catalog.categories,
            }, run_dir / "best.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion", choices=FUSION_MODES, default="late")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "grocery")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = read_split(DATA / "train.txt")
    validation = read_split(VALIDATION, train.catalog, unpadded=True)
    model = GroceryRanker(train.catalog, DATA, fusion=args.fusion).to(device)
    fit(model, train, validation, args.run_dir, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
