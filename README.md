# Multimodal Session-Based Recommendation

How do you rank the next grocery product when a shopper has viewed just one item? In the test set, **9,644 of 11,809 examples** have only one product in the input. I used Amazon reviews to approximate sessions and studied how product descriptions, photos and prices complement item history.

I built the Grocery dataset, compared feature-level and score-level fusion in PyTorch, and connected the trained model to a Streamlit catalog. In a separate ablation study, removing text reduced MRR@10 by **0.66 percentage points**, the largest drop of the three signals.

| Catalog | Next-item examples | Hit@10 | MRR@10 | nDCG@10 |
| ---: | ---: | ---: | ---: | ---: |
| 8,844 products | 127,214 | 43.36% | 38.10% | 39.40% |

The scores come from epoch index 6 of the late-fusion run. The training script selected checkpoints using test metrics. [Evaluation protocol](docs/methodology.md) · [Experiment records](notebooks/README.md) · [Five example rankings](demo_assets/README.md)

## Code

| Start here | What to look for |
| --- | --- |
| [Catalog preparation](grocery/catalog.py) | Parse prices and metadata, validate images and derive price levels. |
| [Session construction](grocery/sessions.py) | Group dated events, filter rare items, split by time and keep targets aligned when remapping IDs. |
| [Feature extraction](grocery/features.py) | Batch CLIP inference, preserve product order and reduce each modality to 128 dimensions. |
| [PyTorch fusion](grocery/fusion.py) | Compare weighted feature fusion with a learned combination of two candidate score matrices. [Model excerpts](models/README.md) show how the two branches align. |
| [Inference](predict.py) · [Streamlit UI](app.py) | Load a checkpoint, map the current session to tensors, exclude seen items and display ranked products. |

The [public tests](tests/) run offline. The full Streamlit app also needs the local model, checkpoint, feature matrices and catalog assets. [Prototype setup](docs/prototype.md)

<details>
<summary>Run the 11 offline tests</summary>

Use Python 3.12 in a fresh virtual environment. The first command installs the CPU build of PyTorch on Linux.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use small fixtures, so they need no Amazon files or pretrained weights. One [end-to-end data test](tests/test_pipeline.py) starts with gzipped records and checks which product becomes the target. The [feature tests](tests/test_features.py) check batch order, projection dimensions and the weights assigned to the two score branches.

</details>

## From reviews to sessions

I processed 5,074,160 reviews and grouped events by reviewer and calendar day. Each sequence supplies one target, the last reviewed product. This approximates shopping sessions using review activity. The dataset contains no browsing logs.

I split the sessions by time, excluded unseen items from validation and test, then checked image availability. Of 16,649 training-catalog products, 8,844 had usable images. If a target lacked an image, I dropped the example to avoid changing what the model had to predict.

| Split | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Examples | 90,049 | 25,356 | 11,809 |
| Single-item prefixes | 71,275 | 20,412 | 9,644 |

<details>
<summary>Filtering stages and feature similarities</summary>

![Session counts followed by the final example counts](results/figures/data_preprocessing.png)

The first three bars count sessions. The last three count next-item examples after filtering.

![Cosine similarities for five query products and eight candidates](results/figures/similarity_heatmap.png)

The same candidates are close to the first query but much less similar to the second. Ranking also depends on session context and price.

</details>

[Dataset construction](docs/dataset_construction.md) · [Split and feature checks](datasets/README.md) · [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

## Model

![Item history, text and image, and price branches of the recommendation model](results/figures/architecture.png)

I encoded product descriptions with MiniLM (384 dimensions) and images with CLIP ViT-B/32 (512 dimensions). I used separate PCA projections to reduce each to 128 dimensions. A Transformer combines product content, while a separate branch learns from item IDs.

In late fusion, each branch scores all candidates. Two learned weights combine those scores before a price-dependent adjustment. The figure shows the conceptual design. [Implementation details and research credits](docs/methodology.md) explain how the scoring code differs from the diagram.

## Results

### Late fusion

| Epoch index 6 | Hit@K | MRR@K | nDCG@K |
| --- | ---: | ---: | ---: |
| K = 10 | 43.36% | 38.10% | 39.40% |
| K = 20 | 44.48% | 38.18% | 39.68% |

Doubling the list length added **1.12 percentage points** to Hit@K and **0.08 points** to MRR. The extra hits occurred further down the list, where reciprocal rank gives them less weight. [Check the reported scores](results/README.md#verify-the-reported-epoch) · [Full epoch log](results/late_fusion_epoch_metrics.csv)

### Which signals mattered?

This was a separate experiment without late fusion. All changes below use its full model as the reference.

| Configuration | MRR@10 | Change in points | nDCG@10 |
| --- | ---: | ---: | ---: |
| Full model | **37.50%** | — | **38.65%** |
| Without text | 36.84% | −0.66 | 38.12% |
| Without images | 37.36% | −0.14 | 38.51% |
| Without price | 37.45% | −0.05 | 38.64% |

![MRR and nDCG at 10 and 20 for four modality configurations](results/figures/ablation_comparison.png)

Text removal produced the largest drop. The price ablation changed MRR@10 by just 0.05 points. In the final catalog, 84.1% of products share the first three price levels. Testing finer bins on validation data could help distinguish a weak signal from a coarse encoding.

<details>
<summary>MRR@10 over 15 epochs</summary>

![The four ablation curves rise quickly and converge to a narrow range](results/figures/mrr_by_epoch.png)

The curves cross several times. No repeated-seed confidence intervals are available.

</details>

## What changes in the demo?

For session `[2267]`, the local app ranked the held-out product `5723` fifth. A three-slot display would miss it. [See all five example sessions](demo_assets/README.md) and their ranked outputs.

The demo hides previously seen products by default. The offline evaluation allows repeats. In **1,959 of 11,809 test examples (16.6%)**, the target already occurs in the input. A recommendation list for discovering new products therefore serves a different purpose from one that also allows repeat purchases.

The original evaluation counted 95 examples twice in its final batch. The tables retain the logged scores. The demo checkpoint loads successfully, but its training epoch is unverified.

[Full results and nine figures](results/README.md) · [Methodology and sources](docs/methodology.md) · [Local demo checks](docs/prototype.md)
