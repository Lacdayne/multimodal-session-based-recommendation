"""Recompute the comparison from public rank counts using the standard library."""

import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "results" / "checks"
PAIRS = (("matched", "unmatched"), ("single", "multiple"), ("repeat", "new_to_session"))
METHODS = ("popularity", "transition", "demo")


def verify_inputs():
    """Compare local assets to the files used in the published CPU run."""
    for entry in (CHECKS / "inputs.sha256").read_text().splitlines():
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or changed input: {name}")


def read_counts(path=CHECKS / "rank_counts.csv"):
    data = {}
    groups = {"all", *(key for pair in PAIRS for key in pair)}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["group"], row["method"]
            bins = [int(row[f"rank{i}"]) for i in range(1, 11)] + [int(row["miss"])]
            if key in data or min(bins) < 0 or sum(bins) != int(row["examples"]) or not sum(bins):
                raise ValueError(f"Invalid or duplicate row {key}")
            data[key] = bins
    if set(data) != {(g, m) for g in groups for m in METHODS}:
        raise ValueError("Missing or unexpected method or group")
    for group in groups:
        if len({sum(data[group, m]) for m in METHODS}) != 1:
            raise ValueError(f"Method denominators differ in {group}")
    for method in METHODS:
        for a, b in PAIRS:
            combined = [x + y for x, y in zip(data[a, method], data[b, method], strict=True)]
            if combined != data["all", method]:
                raise ValueError(f"Partition mismatch: {method} {a} {b}")
    return data


def scores(bins):
    """The final bin counts misses. Each successful rank contributes once."""
    hits, n = sum(bins[:-1]), sum(bins)
    mrr = sum(v / rank for rank, v in enumerate(bins[:-1], 1)) / n
    ndcg = sum(v / math.log2(1 + rank) for rank, v in enumerate(bins[:-1], 1)) / n
    return hits, hits / n, mrr, ndcg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true", help="Also check the private files")
    if parser.parse_args().verify_inputs:
        verify_inputs()
    data = read_counts()
    print(f"{'Group':16} {'Method':12} {'N':>6} {'Hits':>6} {'Hit@10':>9} {'MRR@10':>9} {'nDCG@10':>9}")
    for group in ("all", *(s for pair in PAIRS for s in pair)):
        for method in METHODS:
            bins = data[group, method]
            hits, hit, mrr, ndcg = scores(bins)
            print(f"{group:16} {method:12} {sum(bins):6} {hits:6} {hit:9.2%} {mrr:9.2%} {ndcg:9.2%}")


if __name__ == "__main__":
    main()
