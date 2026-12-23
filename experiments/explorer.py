"""Rebuild or verify all recorded lists for the standalone session explorer."""

import argparse
from itertools import product
import json

import torch

from grocery.data.batches import ROOT
from grocery.inference import load_demo, ranked_ids

CHOICES = (2062, 6241, 4945, 5109, 3630, 7007, 2267, 7301)
DEPTH = 3


@torch.inference_mode()
def record(model):
    rows = {}
    for length in range(1, DEPTH + 1):
        prefixes = list(product(CHOICES, repeat=length))
        for batch in torch.tensor(prefixes).split(128):
            scores, _ = model(batch)
            ids = ranked_ids(scores)[:, :10 + length]
            for prefix, top in zip(batch.tolist(), ids.tolist(), strict=True):
                rows[",".join(map(str, prefix))] = top
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the bundled HTML")
    args = parser.parse_args()
    rows = record(load_demo())
    if not args.check:
        print(json.dumps(rows, separators=(",", ":")))
        return
    source = (ROOT / "demo" / "explorer.html").read_text(encoding="utf-8")
    saved = source.split('<script id="rankings" type="application/json">')[1].split("</script>")[0]
    if json.loads(saved) != rows:
        raise SystemExit("The ranking lists differ")
    print(f"Verified {len(rows)} session rankings")


if __name__ == "__main__":
    main()
