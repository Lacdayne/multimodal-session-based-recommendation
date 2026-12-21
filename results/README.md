# Experimental results

[Project](../README.md) · [Evaluation protocol](../docs/methodology.md) · [Figure index](figures/README.md)

The two epoch logs contain 15 epochs each and 12 metrics per epoch. All 360 metric entries match the saved notebook outputs. The two summary tables retain the thesis values and column labels. No training was run to prepare these files.

| Data | Source and interpretation |
| --- | --- |
| [Late fusion](late_fusion_epoch_metrics.csv) | `So_sánh_tinh_chỉnh.ipynb`, cell index 4. The command sets `FUSION_MODE=late`. |
| [Without images](without_image_epoch_metrics.csv) | `ablution study.ipynb`, cell index 4. This run belongs to the separate ablation study. |
| [Modality ablations](ablation_reported.csv) | Thesis Table 3, printed page 38. Four configurations without late fusion. |
| [Literature comparison](literature_comparison_reported.csv) | Thesis Table 4, printed page 52. Previously reported Grocery scores and the thesis row. |

The recorded late-fusion command set `FUSION_MODE=late` even though the log filename said early fusion. The without-image command used separate ablation switches. Four earlier exploratory notebooks covered setup, image features and experiments on Sports subsets. They are excluded from the Grocery results.

## Late fusion

At epoch index 6, the late-fusion run reached its highest logged MRR@10. The table keeps all values from that same epoch. Percentages are rounded to two decimal places.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 1 | 35.12 | 35.12 | 35.12 |
| 5 | 42.23 | 37.95 | 39.03 |
| 10 | 43.36 | 38.10 | 39.40 |
| 20 | 44.48 | 38.18 | 39.68 |

At rank 1 all three metrics agree because each example has a single target. Moving from one to five recommendations added 7.11 percentage points of hit rate. Moving from ten to twenty added 1.12 points. The later hits carry less weight in MRR.

### Verify the reported epoch

Run this snippet from the repository root with Python 3. It only reads the saved CSV. The maximum Hit@20 occurred at index 5, while MRR@10 peaked at index 6. Selecting a single row keeps the metrics comparable.

```python
import csv
from pathlib import Path

with Path("results/late_fusion_epoch_metrics.csv").open(newline="") as log:
    epochs = list(csv.DictReader(log))

best = max(epochs, key=lambda row: float(row["mrr10"]))
print("Epoch index", best["epoch_index"])
for k in (1, 5, 10, 20):
    values = (float(best[f"{name}{k}"]) for name in ("hit", "mrr", "ndcg"))
    print(k, *(f"{value:.2f}%" for value in values))
```

The [archived constructor](../docs/methodology.md#feature-initialization) reset the loaded feature values. The historical run revision is unverified. The original training script selected weights on test performance and repeated 95 rows in its last batch. The [revised evaluation code](../grocery/evaluation.py) has not been used to replace any result on this page.

### Figure 1 · Model design

![Three branches for interaction history, product descriptions and price](figures/architecture.png)

The figure shows the conceptual fusion of three signals. The implementation weights ID and content scores before applying the price term.

## Modality ablation

The reference here is the full **non-late-fusion** configuration, with MRR@10 of 37.50%. The change column is calculated from the displayed thesis values.

| Configuration | MRR@10 | Change in points | nDCG@10 | MRR@20 | nDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 37.50 | — | 38.65 | 37.59 | 39.00 |
| Without text | 36.84 | −0.66 | 38.12 | 36.92 | 38.43 |
| Without images | 37.36 | −0.14 | 38.51 | 37.45 | 38.84 |
| Without price | 37.45 | −0.05 | 38.64 | 37.54 | 38.95 |

The without-image row also matches epoch index 6 of its saved log after rounding. The remaining rows come from the thesis. Repeated-seed intervals are unavailable, so small differences should be read descriptively.

### Figure 2 · MRR@10 by epoch

![MRR at 10 for four ablation configurations from epoch 0 to 14](figures/mrr_by_epoch.png)

Most of the rise occurs in the first two epochs. Later values fluctuate, and the curves cross several times.

### Figure 3 · Removing each modality

![Grouped comparison of the four ranking measures](figures/ablation_comparison.png)

Removing text produced the largest decrease on each of the four reported measures. The difference between the full and no-price models is only 0.01 point on nDCG@10.

### Figure 4 · Sensitivity to the cutoff

![MRR at 5, 10 and 20 for all four configurations](figures/mrr_by_topk.png)

The full configuration gains 0.09 point in MRR between K = 10 and K = 20. The ordering of the four configurations stays the same at the three plotted cutoffs.

## Data and feature checks

### Figure 5 · Filtering stages

![Counts of raw sessions, filtered sessions and final examples by split](figures/data_preprocessing.png)

Only 353,734 of 2,434,705 reviewer-day groups have at least two events. The last three bars count prediction examples after further catalog filtering. [Data construction](../docs/dataset.md) explains this change of unit.

### Figure 6 · Query and candidate similarities

![Cosine similarities for five query items across eight candidate items](figures/similarity_heatmap.png)

The first row ranges from 0.47 to 0.53. The second row is negative across all eight candidates. These examples illustrate how content similarity depends on the query. They do not measure next-item accuracy.

### Figure 7 · Brand mix

![Counts for the fifteen most frequent brands](figures/brand_distribution.png)

Frontier and Bob’s Red Mill have the highest counts among the displayed brands. Brand counts describe the catalog and reveal nothing about which products buyers preferred.

### Figure 8 · Log prices

![Distribution of log-transformed product prices](figures/price_distribution.png)

Most observations fall between 2 and 4 on the log scale. The model uses discrete price levels, so the histogram and the model's price input describe different transformations.

### Figure 9 · Training loss

![Loss traces across fifteen epochs for four experimental configurations](figures/training_loss.png)

Loss keeps falling after MRR@10 begins to flatten. Selecting the last epoch by training loss alone would miss that distinction.

## Prototype and comparison notes

Figures 10 and 11 in the thesis show the catalog and a product-detail view with ranked recommendations. The screenshots contain third-party product photography and remain private. The [offline session replay](../demo/index.html) uses checkpoint output with short grocery labels. The [five recorded recommendation lists](../docs/demo.md#recorded-sessions) show how the application ranked candidates for the built-in sessions. See [prototype checks](../docs/demo.md) for the setup.

Table 4 calls its columns `Prec@10` and `Prec@20`. The thesis describes success as finding the one target inside the list, and the notebook records that event as `Hit@K`. Conventional Precision@K divides the number of relevant results by K. The literature CSV preserves the original labels. The main results use the log's Hit@K labels. The source protocols differ or remain unverified, so the table cannot establish an improvement on a common benchmark.
