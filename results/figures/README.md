# Thesis figures

[Results](../README.md) · [Data preparation](../../docs/dataset.md) · [Scoring code](../../grocery/fusion.py)

These nine figures preserve the original labels and axes. Page numbers count from the first page of the PDF. The [scoring notes](../../docs/methodology.md) describe the difference between the conceptual architecture and the implemented price adjustment.

| Figure | PDF page | Original image | Interpretation |
| ---: | ---: | --- | --- |
| 1 | 35 | [Model architecture](architecture.png) | The session, product content and price branches all contribute to candidate scores. |
| 2 | 52 | [MRR by epoch](mrr_by_epoch.png) | Most of the initial ranking gains occur in the first two epochs. The four ablation curves cross later. |
| 3 | 54 | [Ablation comparison](ablation_comparison.png) | Removing text gives the largest observed decrease across the four reported metrics. |
| 4 | 55 | [MRR by cutoff](mrr_by_topk.png) | The full ablation configuration gains 0.09 percentage points from K = 10 to K = 20. |
| 5 | 57 | [Dataset filtering](data_preprocessing.png) | The early bars count reviewer-day groups and sessions. The final three count examples after filtering by split. |
| 6 | 58 | [Similarity heatmap](similarity_heatmap.png) | The five queries illustrate how candidate similarities vary by product. They provide a feature check, separate from ranking evaluation. |
| 7 | 60 | [Brand distribution](brand_distribution.png) | Frontier and Bob’s Red Mill are the two most frequent brands shown. These counts describe catalog composition. |
| 8 | 61 | [Log-price distribution](price_distribution.png) | Most values fall between 2 and 4 on the log scale. The model takes discrete price levels. |
| 9 | 62 | [Training loss](training_loss.png) | Loss continues to fall after the early MRR gains flatten. Compare with Figure 2. |

The [session replay](../../demo/index.html) illustrates the application using the recorded rankings. The original storefront screenshots on PDF pages 66 and 67 include third-party product photographs and remain private.
