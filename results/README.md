# Grocery experiments

[Project overview](../README.md) · [Training history](runs/index.csv) · [Evaluation protocol](../docs/methodology.md) · [Thesis figures](figures/README.md)

This page preserves the thesis results. The [separate inference report](checks/README.md) compares the archived demo checkpoint with popularity, last-item frequency and basket co-occurrence and includes the counts needed to recalculate the metrics.

[![MRR@10 across the late-fusion run and changes from the separate full ablation configuration](../docs/research.svg)](runs/late_fusion_epoch_metrics.csv)

The left panel uses the [late-fusion log](runs/late_fusion_epoch_metrics.csv). The right panel uses [Table 3](tables/ablation_reported.csv), which has its own reference model. The [original plots](figures/README.md) retain their thesis labels.

## Training history

The [run index](runs/index.csv) summarizes **11 saved runs across 74 epochs**. Each indexed run has a recorded configuration plus a training loss and 12 ranking metrics for every epoch. The index covers the logs available for inspection. The thesis also reports configurations for which only summary values or plots remain.

| Stage | Runs | Epochs | What I investigated |
| --- | ---: | ---: | --- |
| Sports exploration | 9 | 44 | Smaller subsets, image masking, embedding size, learning rate, fusion, attention and negative sampling |
| Grocery late fusion | 1 | 15 | How the combined ranking changed over training |
| Grocery without images | 1 | 15 | How a model trained without the image input ranked products in the separate ablation study |

The Sports trials informed the implementation. All scores below use Grocery. The trial names in the index describe the experiments recorded in the notebooks. Some exploratory commands used the same arguments with different working files, so their precise code revisions are unknown. Losses are the totals printed by each training run and depend on the number of batches.

## Late fusion

Training loss and ranking quality diverged in the [late-fusion log](runs/late_fusion_epoch_metrics.csv). Between epoch indices **6 and 14**, loss fell from 1,676.724 to 1,380.953 while MRR@10 fell from **38.10% to 37.83%**. The table uses the row with the highest MRR@10, index 6.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 1 | 35.12% | 35.12% | 35.12% |
| 5 | 42.23% | 37.95% | 39.03% |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

Expanding the list from 10 to 20 added 1.12 percentage points to Hit@K and 0.08 points to MRR@K. The extra hits appeared lower in the list. Peak Hit@20 occurred one epoch earlier, at index 5.

<details>
<summary>Recompute the table from the saved CSV</summary>

Run from the repository root with Python 3. This reads a single row for every cutoff.

```python
import csv
from pathlib import Path

with Path("results/runs/late_fusion_epoch_metrics.csv").open(newline="") as log:
    best = max(csv.DictReader(log), key=lambda row: float(row["mrr10"]))

print("Epoch index", best["epoch_index"])
for k in (1, 5, 10, 20):
    values = (float(best[f"{name}{k}"]) for name in ("hit", "mrr", "ndcg"))
    print(k, *(f"{value:.2f}%" for value in values))
```

</details>

The archived training script selected weights using test metrics. Its final batch repeated 95 examples and its constructor reset feature values after loading them. The exact training revision is unknown. These historical measurements cannot establish the benefit of pretrained weights or the performance of the [revised implementation](../docs/methodology.md#historical-evidence-and-current-code).

## Modality ablation

I removed one input at a time from a full configuration **without late fusion**. Every difference below uses the 37.50% reference in [thesis Table 3](tables/ablation_reported.csv).

| Configuration | MRR@10 | Change in percentage points | nDCG@10 | MRR@20 | nDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 37.50% | — | 38.65% | 37.59% | 39.00% |
| Without text | 36.84% | −0.66 | 38.12% | 36.92% | 38.43% |
| Without image | 37.36% | −0.14 | 38.51% | 37.45% | 38.84% |
| Without price | 37.45% | −0.05 | 38.64% | 37.54% | 38.95% |

Removing text gave the largest observed decrease on all four metrics. The price difference was as small as 0.01 point on nDCG@10. Without repeated seeds, the smaller differences are difficult to interpret.

![MRR at 10 for each ablation configuration over 15 epochs](figures/mrr_by_epoch.png)

[Training loss](figures/training_loss.png) · [Four-metric comparison](figures/ablation_comparison.png) · [MRR by cutoff](figures/mrr_by_topk.png)

## Evidence and scope

| File | Where the numbers came from |
| --- | --- |
| [Late fusion](runs/late_fusion_epoch_metrics.csv) | Comparison notebook, cell 4 (zero-based). The command set `FUSION_MODE=late` despite a conflicting output filename. |
| [Without image](runs/without_image_epoch_metrics.csv) | Ablation notebook, cell 4. The command set `--fusion baseline --use_image 0 --use_text 1 --use_price 1`. Epoch index 6 matches the corresponding row in Table 3 after rounding. |
| [Ablation summary](tables/ablation_reported.csv) | Thesis Table 3, printed page 38. The full, no-text and no-price rows are available as summary metrics. |
| [Published comparisons](tables/literature_comparison_reported.csv) | Thesis Table 4, printed page 52. Other papers may use different splits, candidate sets and evaluation protocols. |
| [Dataset statistics](dataset/) | Original counts before and after image filtering and the embedding dimensions. [Data checks](../docs/dataset.md) describe the resulting sessions. |

The two Grocery logs contain 15 epochs × 12 metrics each. All 360 values match the saved notebook outputs. The [public checks](../tests/test_results.py) independently verify consistency between the published files. Source notebooks remain private because saved outputs include reviewer identifiers and local paths.

Table 4 uses the labels `Prec@10` and `Prec@20` for the thesis row. Each example has one relevant product, and the logged quantity is a hit indicator. I use **Hit@K** here and preserve the original column labels in the CSV. A controlled comparison would require evaluating every model on the same examples with the same metric implementation.
