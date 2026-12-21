"""Read the local six-part Grocery tuples. Product IDs start at one."""

from dataclasses import dataclass
from pathlib import Path
import pickle

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "Amazon_Grocery_Custom"
VALIDATION = ROOT / "datasets" / "validation_archive" / "val.txt"


@dataclass(frozen=True)
class Catalog:
    prices: tuple[int, ...]
    categories: tuple[int, ...]

    def __post_init__(self):
        if len(self.prices) != len(self.categories) or len(self.prices) < 2:
            raise ValueError("Price and category tables must cover the same products")
        if self.prices[0] != 0 or self.categories[0] != 0:
            raise ValueError("Catalog row zero must be padding")
        if min(self.prices[1:]) < 1 or max(self.prices) > self.size or min(self.categories[1:]) < 1:
            raise ValueError("Catalog contains an invalid price or category index")

    @property
    def size(self):
        return len(self.prices) - 1


def batch_indices(size, batch_size, *, shuffle=False):
    """Keep the short final batch, including when the whole split fits in it."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    order = torch.randperm(size).tolist() if shuffle else range(size)
    for start in range(0, size, batch_size):
        yield order[start:start + batch_size]


@dataclass
class Split:
    prefixes: list[list[int]]
    targets: list[int]
    catalog: Catalog

    def batches(self, batch_size, device, *, shuffle=False):
        for ids in batch_indices(len(self.targets), batch_size, shuffle=shuffle):
            sequences = [torch.tensor(self.prefixes[i], dtype=torch.long) for i in ids]
            items = pad_sequence(sequences, batch_first=True, padding_value=0)
            targets = torch.tensor([self.targets[i] for i in ids], dtype=torch.long)
            yield items.to(device), targets.to(device)


def read_split(path, reference=None, *, unpadded=False):
    """Only open trusted local files. Never rewrite a lookup table on disk."""
    with Path(path).open("rb") as source:
        prefixes, prices, categories, price_table, category_table, targets = pickle.load(source)
    if unpadded and reference is None:
        raise ValueError("The unpadded validation export needs a training catalog")
    pad = (0,) if unpadded else ()
    catalog = Catalog(pad + tuple(price_table), pad + tuple(category_table))
    if reference is not None and catalog != reference:
        raise ValueError("Catalog order or padding differs from training")
    if not targets or not (len(prefixes) == len(prices) == len(categories) == len(targets)):
        raise ValueError("Expected nonempty aligned sessions and targets")
    for prefix, p, c, target in zip(prefixes, prices, categories, targets, strict=True):
        if not prefix or not 1 <= target <= catalog.size or min(prefix) < 1 or max(prefix) > catalog.size:
            raise ValueError("Missing prefix or out-of-catalog product")
        if p != [catalog.prices[i] for i in prefix] or c != [catalog.categories[i] for i in prefix]:
            raise ValueError("Session features disagree with the product catalog")
    return Split(prefixes, targets, catalog)
