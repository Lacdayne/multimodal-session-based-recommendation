# Multimodal Session-Based Recommendation

Can a model predict the next grocery item when **81.7% of test examples have only one product in the input**? I built a PyTorch ranker that combines shopping history, catalog text, product photos and price to rank **8,844 products**.

On 11,809 test examples, the frozen demo placed the next product in the top ten **263 more times** than a rule based on the last product alone. The advantage came from input and target combinations absent from training.

**[Download the interactive demo](https://github.com/Lacdayne/multimodal-session-based-recommendation/raw/main/demo/explorer.html)** · [Check the numbers](results/checks/README.md) · [Explore the data pipeline](docs/dataset.md) · [Read the model](grocery/model.py)

[![Grocery demo with a two-product session and five recommendations](demo/explorer.png)](docs/demo.md#build-a-session)

Open the downloaded HTML file in a browser. Choose up to three products, reverse their order or hide products already in the session. The page uses **584 precomputed rankings**. The [Streamlit app](docs/demo.md#setup) runs live inference with the local checkpoint and catalog.

## What the model adds

I computed two simple rankings from training targets and evaluated all three methods on the same test rows. Each method could recommend any product, including repeats. Hiding products already in the session would rule out **1,959 correct answers**.

| Method | Top-10 hits | Hit@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Global popularity | 1,445 | 12.24% | 4.99% | 6.67% |
| Frequency after the last product | 4,822 | 40.83% | 37.02% | 37.97% |
| Frozen demo checkpoint | 5,085 | 43.06% | 38.08% | 39.30% |

The overall gain of **2.23 percentage points** hides a trade-off. When the entire ordered input and next product appeared together in training, the demo had **42 fewer hits** than the last-item rule. Across the other 7,136 examples, it recorded **305 more hits**. Its hit rate in that group was still only **7.71%**. Individual products could already be familiar.

[Comparison code](experiments/compare.py) · [Results by session type](results/checks/README.md#where-the-gain-comes-from) · [Rank counts](results/checks/rank_counts.csv)

## What I built

| Stage | Work | Implementation |
| --- | --- | --- |
| Data | I processed **5,074,160 Amazon Grocery reviews**, grouped reviews by shopper and day, split sessions by time and retained **127,214** examples after filtering. | [Catalog](grocery/data/catalog.py) · [Sessions](grocery/data/sessions.py) |
| Features | I checked product photos, reduced MiniLM and CLIP features to 128 dimensions with PCA and aligned the tables by product ID. | [Feature pipeline](grocery/data/features.py) |
| Modeling | I implemented early and late fusion and studied the effects of removing text, images or price. | [Fusion](grocery/fusion.py) · [Training](grocery/train.py) |
| Inference | I connected the ranker to a storefront and measured the cost of encoding the same catalog for each request. | [Streamlit](demo/app.py) · [Catalog cache](experiments/cached.py) |

In a [CPU benchmark](docs/demo.md#cpu-inference) of 30 requests per path, reusing catalog features reduced median inference time from **1,891 ms to 12.4 ms** after a one-time 2.96 s setup. I compared all 8,844 scores for each test example and found no differences. The benchmark excludes the storefront and network.

### How late fusion ranks products

```mermaid
flowchart TD
    S["Session items"] --> I["ID scores"]
    S --> C["Content scores"]
    T["Text and images"] --> E["Multimodal Transformer"]
    E --> C
    I --> W["Learned weighted sum"]
    C --> W
    S --> P["Price attention"]
    A["Prices and categories"] --> P
    P --> R["Price adjustment"]
    W --> R
    R --> K["Rank 8,844 products"]
```

The late-fusion model scores IDs and content separately. The demo uses the content branch and price adjustment. Its saved weights carry no epoch or fusion metadata, so I report the demo evaluation separately from the late-fusion training log.

[Architecture and evaluation protocol](docs/methodology.md) · [Checks on price, negatives and order](results/checks/README.md#model-checks)

## Original research results

The [training archive](results/runs/index.csv) contains **11 runs across 74 epochs**. Nine explored Sports data. The two complete Grocery logs cover late fusion and training without images. Both rows below come from [late-fusion epoch index 6](results/runs/late_fusion_epoch_metrics.csv), which had the highest MRR@10.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

In a [separate ablation study](results/README.md#modality-ablation) without late fusion, removing text produced the largest MRR@10 drop, from 37.50% to 36.84%. Removing images or price reduced MRR@10 by 0.14 and 0.05 percentage points respectively.

<details>
<summary>View the original ablation figure</summary>

![Ranking metrics with and without each modality](results/figures/ablation_comparison.png)

</details>

**Evaluation limits.** Same-day reviews approximate shopping sessions. Frequency filtering preceded the time split. The historical workflow consulted test scores during model selection and its batching repeated 95 rows. The [current training code](docs/methodology.md#historical-evidence-and-current-code) selects on validation MRR@10. I have not retrained the model with it.

## Verify the evidence

From the repository root with Python 3.12, recalculate the comparison from public counts and check the original tables and demo. These commands use the standard library and require no private data or weights.

```bash
python -m experiments.report
python -m unittest discover -s tests -p "test_evidence.py" -v
python -m unittest discover -s tests -p "test_results.py" -v
python -m unittest discover -s tests -p "test_explorer.py" -v
```

[Full test suite](docs/demo.md#setup) · [Repeat inference with local files](results/checks/README.md#repeat-the-inference-pass-with-local-assets) · [Research credits](docs/methodology.md#research-credits) · [Request a walkthrough](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project)
