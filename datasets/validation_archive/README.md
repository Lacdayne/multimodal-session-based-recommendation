# Validation split

The original validation file has 25,356 examples. Its catalog arrays start at the first real product. The training and test arrays reserve position zero for padding.

| Lookup for product ID `i` | Catalog length | Price lookup | Category lookup |
| --- | ---: | --- | --- |
| Training and test | 8,845 | `prices[i]` | `categories[i]` |
| Archived validation | 8,844 | `prices[i - 1]` | `categories[i - 1]` |

Both validation arrays exactly match the training arrays after the initial padding entry. This offset applies only to the two lookup arrays. The stored item IDs remain one-based.

The training script used the test split for model selection. The validation file remains separate and unchanged. [Evaluation protocol](../../docs/methodology.md) · [All three splits](../README.md)
