"""Compare two training-set frequency rules and the archived demo on one test split."""

import argparse
from collections import Counter, defaultdict
import csv
import sys

import torch

from grocery.data.batches import DATA, read_split
from grocery.evaluation import target_ranks
from grocery.inference import load_demo

K = 10


def frequency_lists(train, k=K):
    """Count one (last observed product, target) pair per training example."""
    popularity = Counter(train.targets)
    transitions = defaultdict(Counter)
    for prefix, target in zip(train.prefixes, train.targets, strict=True):
        transitions[prefix[-1]][target] += 1

    products = range(1, train.catalog.size + 1)
    popular = sorted(products, key=lambda item: (-popularity[item], item))[:k]
    by_item = {}
    for item, successors in transitions.items():
        ordered = sorted(successors, key=lambda i: (-successors[i], -popularity[i], i))
        if len(ordered) < k:
            ordered.extend(i for i in popular if i not in successors)
        by_item[item] = ordered[:k]
    return popular, by_item


def rank(top, target):
    """The last bin collects all misses, regardless of catalog position."""
    return top.index(target) + 1 if target in top else K + 1


@torch.inference_mode()
def checkpoint_ranks(model, test, batch_size=256, *, reference=None):
    if model.training or model.fusion_mode != "baseline":
        raise ValueError("Expected the archived demo in evaluation mode")
    ranks = []
    for items, targets in test.batches(batch_size, "cpu"):
        scores, _ = model(items)
        if reference is not None:
            expected, _ = reference(items)
            torch.testing.assert_close(scores, expected, atol=0, rtol=0)
        ranks.extend(target_ranks(scores, targets).clamp_max(K + 1).tolist())
    return ranks


def histograms(train, test, demo_ranks):
    """Keep only aggregate counts. Segment labels never enter the scoring rules."""
    popular, by_item = frequency_lists(train)
    known = {(tuple(p), y) for p, y in zip(train.prefixes, train.targets, strict=True)}
    counts = defaultdict(Counter)
    for p, y, demo in zip(test.prefixes, test.targets, demo_ranks, strict=True):
        if not 1 <= demo <= K + 1:
            raise ValueError("Unexpected rank bin")
        transition = by_item.get(p[-1], popular)
        methods = {"popularity": rank(popular, y), "transition": rank(transition, y),
                   "demo": demo}
        groups = ("all", "matched" if (tuple(p), y) in known else "unmatched",
                  "single" if len(p) == 1 else "multiple",
                  "repeat" if y in p else "new_to_session")
        for group in groups:
            for method, position in methods.items():
                counts[group, method][position] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-cache", action="store_true",
                      help="Require exact agreement on every CPU score before reporting ranks")
    mode.add_argument("--cached", action="store_true", help="Reuse the frozen catalog across batches")
    args = parser.parse_args()
    train = read_split(DATA / "train.txt")
    test = read_split(DATA / "test.txt", train.catalog)
    demo = load_demo(device="cpu")
    reference = demo if args.verify_cache else None
    if args.cached or args.verify_cache:
        from .cached import CachedDemo
        demo = CachedDemo(demo)
    ranks = checkpoint_ranks(demo, test, reference=reference)
    counts = histograms(train, test, ranks)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["group", "method", "examples", *[f"rank{i}" for i in range(1, K+1)], "miss"])
    for (group, method), bins in sorted(counts.items()):
        writer.writerow([group, method, bins.total(), *[bins[i] for i in range(1, K+2)]])


if __name__ == "__main__":
    main()
