# Multimodal Session-Based Recommendation

I built a next-item recommender for Amazon Grocery. In **81.7% of test examples**, the model sees just one product before it has to rank the next one. I wanted to know which information helps most when the interaction history is that short.

I reconstructed sessions from reviews, encoded product text and images, implemented alternative ways to combine item and content scores, and connected a trained checkpoint to a Streamlit catalog. In the ablation study, removing text had the largest effect on MRR@10.

| Catalog | Next-item examples | Hit@10 | MRR@10 | nDCG@10 |
| ---: | ---: | ---: | ---: | ---: |
| 8,844 products | 127,214 | 43.36% | 38.10% | 39.40% |

Scores come from the same late-fusion epoch. The experiment used test-based checkpoint selection. [Evaluation details and limitations](docs/methodology.md)

## Code

| Start here | What to look for |
| --- | --- |
| [Catalog preparation](grocery/catalog.py) | Parse prices and metadata, validate images and derive price levels. |
| [Session construction](grocery/sessions.py) | Group dated events, filter rare items, split by time and keep targets aligned when remapping IDs. |
| [Feature extraction](grocery/features.py) | Batch CLIP inference, preserve product order and reduce each modality to 128 dimensions. |
| [PyTorch fusion](grocery/fusion.py) | Compare weighted feature fusion with a learned combination of two candidate score matrices. |
| [Inference](predict.py) · [Streamlit UI](app.py) | Load a checkpoint, map the current session to tensors, exclude seen items and display ranked products. |

The [public tests](tests/) exercise the data and fusion code offline. The original app and inference files are available for code review. Running the full prototype also requires the local model implementation, checkpoint and product assets. [Prototype setup and verification](docs/prototype.md)

### Run the checks

Use Python 3.12 in a fresh virtual environment. On CPU-only Linux, install the PyTorch CPU wheel first.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use small fixtures, so they need no Amazon files or pretrained weights. One [end-to-end data test](tests/test_pipeline.py) starts with gzipped records and checks which product becomes the target. The [feature tests](tests/test_features.py) check batch order, projection dimensions and the weights assigned to the two score branches.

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

[Dataset construction](docs/dataset_construction.md) · [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)

## Model

![Item history, text and image, and price branches of the recommendation model](results/figures/architecture.png)

The text encoder produces 384-dimensional vectors and CLIP produces 512-dimensional image vectors. I used separate PCA projections to reduce each to 128 dimensions. A Transformer combines product content, while a separate branch learns from item IDs.

In late fusion, each branch scores all candidates. Two learned weights combine those scores before a price-dependent adjustment. The figure shows the conceptual design. [Implementation details and research credits](docs/methodology.md) explain how the scoring code differs from the diagram.

## Results

### Late fusion

| Epoch index 6 | Hit@K | MRR@K | nDCG@K |
| --- | ---: | ---: | ---: |
| K = 10 | 43.36% | 38.10% | 39.40% |
| K = 20 | 44.48% | 38.18% | 39.68% |

Doubling the list length added **1.12 percentage points** to Hit@K and **0.08 points** to MRR. The extra hits occurred further down the list, where reciprocal rank gives them less weight. [Full epoch log](results/late_fusion_epoch_metrics.csv)

### Which signals mattered?

This was a separate experiment without late fusion. All changes below use its full model as the reference.

| Configuration | MRR@10 | Change in points | nDCG@10 |
| --- | ---: | ---: | ---: |
| Full model | **37.50%** | — | **38.65%** |
| Without text | 36.84% | −0.66 | 38.12% |
| Without images | 37.36% | −0.14 | 38.51% |
| Without price | 37.45% | −0.05 | 38.64% |

![MRR and nDCG at 10 and 20 for four modality configurations](results/figures/ablation_comparison.png)

Text removal produced the largest drop. The price difference was small, but 84.1% of products occupied just the first three price levels. A useful follow-up would compare alternative price bins on the validation split.

<details>
<summary>MRR@10 over 15 epochs</summary>

![The four ablation curves rise quickly and converge to a narrow range](results/figures/mrr_by_epoch.png)

The curves cross several times. No repeated-seed confidence intervals are available.

</details>

### Evaluation limits

The original script selected checkpoints on test scores. Its last batch repeated 95 of the 11,809 test examples. The tables preserve the logged values, and the prototype checkpoint has no verified link to epoch 6.

[Full results and nine figures](results/README.md) · [Methodology and sources](docs/methodology.md) · [Local demo checks](docs/prototype.md)
