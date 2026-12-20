# Experiment records

[Code and results](../README.md) · [Data construction](../docs/dataset_construction.md) · [Epoch tables](../results/README.md)

Three notebooks document the Grocery study. The other four cover exploratory work. Cell numbers below start at zero in the original notebooks. The original files remain local because their saved outputs and workspace metadata contain identifiers.

## Grocery preprocessing

| Original cells | What to inspect | Public evidence |
| --- | --- | --- |
| 3–9 | Read compressed records, clean descriptions and prices, retain reviews with usable metadata | [Catalog functions](../grocery/catalog.py) |
| 10–23 | Group by reviewer and day, filter rare items, split by time, encode the last item as the target | [Session functions](../grocery/sessions.py) · [Initial counts](../docs/statistics/stats.json) |
| 24–43 | Validate images, retain examples with a usable target and prefix, rebuild ID maps | [Filtering checks](../tests/test_pipeline.py) · [Final counts](../docs/statistics/stats_after_image_filter.json) |
| 44–65 | Extract text and image vectors, align rows and reduce feature dimensions | [Feature code](../grocery/features.py) · [Dimensions](../docs/statistics/embedding_stats.json) |
| 66–88 | Inspect matrices, assign price and category levels, export the six-part tuples | [Runtime formats](../datasets/README.md) |

The preprocessing notebook is named `Train_Gorcery.ipynb` in the research archive. The runtime files preserve the original spelling where the application depends on it.

## Two archived runs

Both experiment notebooks recorded NumPy 1.26.4, PyTorch 2.2.2+cu121 and DGL 2.4.0+cu121. Each saved output in cell 4 contains 15 epochs and 12 ranking metrics per epoch.

| Notebook | Run identifier | Recorded output |
| --- | --- | --- |
| `So_sánh_tinh_chỉnh.ipynb` | `FUSION_MODE=late` | [Late fusion](../results/late_fusion_epoch_metrics.csv) |
| `ablution study.ipynb` | `--fusion baseline --use_image 0 --use_text 1 --use_price 1` | [Without images](../results/without_image_epoch_metrics.csv) |

Both runs used a batch size of 128, a learning rate of 0.0005 and two attention heads. The command for late fusion wrote to a log whose name says early fusion. The command identifies the experiment. The archived ablation switches are absent from the current training parser.

The 360 values in the two CSVs match the metric dictionaries in the saved outputs. The other ablation configurations come from the thesis. [Verify the selected row](../results/README.md#verify-the-reported-epoch) using only the public files.

## Exploratory work

Four earlier notebooks cover environment setup, image feature extraction with ResNet-50, fusion trials on smaller Sports subsets and a short tuning run on Sports and Outdoors. They use different catalogs or feature dimensions. The Grocery tables exclude these runs.
