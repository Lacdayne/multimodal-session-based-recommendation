"""Compare the frozen demo with training-session co-occurrence at rank 10.

Run without arguments to inspect public counts. With --with-assets, use trusted
local files for inference and write aggregate counts to standard output.
"""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import permutations
import sys

from .report import CHECKS, read_counts, scores, verify_inputs

K = 10
PARTITIONS = (("single", "multiple"), ("matched", "unmatched"), ("known_pair", "no_pair"))
GROUPS = ("all", *(name for pair in PARTITIONS for name in pair), "distinct")
METHODS = ("basket", "demo")
BINS = [f"rank{i}" for i in range(1, K + 1)] + ["miss"]
FIELDS = ["group", "method", "examples", "both_hit", *BINS]


class Basket:
    """Count ordered pairs of distinct positions, in both directions."""

    def __init__(self, train):
        self.cooccurrence = defaultdict(Counter)
        self.popularity = Counter(train.targets)
        for prefix, target in zip(train.prefixes, train.targets, strict=True):
            for left, right in permutations([*prefix, target], 2):
                self.cooccurrence[left][right] += 1
        self.popular = sorted(range(1, train.catalog.size + 1),
                              key=lambda i: (-self.popularity[i], i))[:K]

    def recommend(self, prefix):
        weights = Counter()
        for item in prefix:
            weights.update(self.cooccurrence.get(item, {}))
        # Only the K most popular items can be needed to fill zero-score places.
        candidates = set(weights).union(self.popular)
        return sorted(candidates, key=lambda i: (-weights[i], -self.popularity[i], i))[:K]

    def known_pair(self, prefix, target):
        return any(target in self.cooccurrence.get(item, {}) for item in prefix)


def aggregate(train, test, demo_ranks):
    """Test labels define ranks and evaluation groups only."""
    model = Basket(train)
    seen = {(tuple(x), y) for x, y in zip(train.prefixes, train.targets, strict=True)}
    bins = {(g, m): [0] * (K + 1) for g in GROUPS for m in METHODS}
    both = Counter()
    first = {}
    for x, y, demo in zip(test.prefixes, test.targets, demo_ranks, strict=True):
        if not 1 <= demo <= K + 1:
            raise ValueError("Expected a rank from 1 to 10 or the miss bin 11")
        top = model.recommend(x)
        basket = top.index(y) + 1 if y in top else K + 1
        groups = ("all", "single" if len(x) == 1 else "multiple",
                  "matched" if (tuple(x), y) in seen else "unmatched",
                  "known_pair" if model.known_pair(x, y) else "no_pair")
        # A sensitivity check gives each distinct input/target combination one vote.
        key = (tuple(x), y)
        if key not in first:
            first[key] = (basket, demo)
            groups += ("distinct",)
        elif first[key] != (basket, demo):
            raise ValueError("Repeated input and target had inconsistent rank bins")
        for group in groups:
            bins[group, "basket"][basket - 1] += 1
            bins[group, "demo"][demo - 1] += 1
            both[group] += int(basket <= K and demo <= K)
    return bins, both


def read_basket(path=CHECKS / "basket.csv"):
    """Check the partitions and paired hit totals against the public data."""
    bins, both = {}, {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected basket table schema")
        for row in reader:
            g, m = row["group"], row["method"]
            values = [int(row[col]) for col in BINS]
            if ((g, m) in bins or min(values) < 0 or sum(values) != int(row["examples"])
                    or not sum(values) or g not in GROUPS or m not in METHODS):
                raise ValueError(f"Invalid row for {g}, {m}")
            bins[g, m] = values
            shared = int(row["both_hit"])
            if both.setdefault(g, shared) != shared:
                raise ValueError(f"Inconsistent overlap for {g}")
    if len(bins) != len(GROUPS) * len(METHODS):
        raise ValueError("Missing basket rows")
    original = read_counts()
    for g in GROUPS:
        a, b = (bins[g, m] for m in METHODS)
        n = sum(a)
        x, y = sum(a[:-1]), sum(b[:-1])
        if n != sum(b) or not max(0, x + y - n) <= both[g] <= min(x, y):
            raise ValueError(f"Impossible overlap for {g}")
        if (g, "demo") in original and original[g, "demo"] != b:
            raise ValueError(f"Frozen demo ranks changed for {g}")
    if both["distinct"] > both["all"] or any(
        d > a for method in METHODS
        for d, a in zip(bins["distinct", method], bins["all", method], strict=True)
    ):
        raise ValueError("Distinct counts exceed the full sample")
    for left, right in PARTITIONS:
        if both[left] + both[right] != both["all"]:
            raise ValueError("Overlap partition mismatch")
        for method in METHODS:
            totals = [a + b for a, b in zip(bins[left, method], bins[right, method], strict=True)]
            if totals != bins["all", method]:
                raise ValueError("Rank partition mismatch")
    return bins, both


def reproduce():
    verify_inputs()
    from grocery.data.batches import DATA, read_split
    from grocery.inference import load_demo
    from .cached import CachedDemo
    from .compare import checkpoint_ranks

    train = read_split(DATA / "train.txt")
    test = read_split(DATA / "test.txt", train.catalog)
    ranks = checkpoint_ranks(CachedDemo(load_demo()), test)
    bins, both = aggregate(train, test, ranks)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)
    for (group, method), values in bins.items():
        writer.writerow([group, method, sum(values), both[group], *values])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-assets", action="store_true", help="Recompute CSV using private assets")
    if parser.parse_args().with_assets:
        reproduce()
        return
    bins, both = read_basket()
    print(f"{'Group':13} {'Method':10} {'N':>6} {'Hits':>6} {'Hit@10':>9} {'MRR@10':>9} {'nDCG@10':>9}")
    for g in GROUPS:
        for m in METHODS:
            row = bins[g, m]
            hits, hit, mrr, ndcg = scores(row)
            print(f"{g:13} {m:10} {sum(row):6} {hits:6} {hit:9.2%} {mrr:9.2%} {ndcg:9.2%}")
    a, b = (sum(bins["all", m][:-1]) for m in METHODS)
    n, joint = sum(bins["all", "basket"]), both["all"]
    print(f"Both hit {joint} | Basket only {a-joint} | Demo only {b-joint} | Neither {n-a-b+joint}")


if __name__ == "__main__":
    main()
