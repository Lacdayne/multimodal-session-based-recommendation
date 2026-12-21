# Multimodal Session-Based Recommendation

I built a next-item recommender for Amazon Grocery. In **81.7% of test examples**, the model sees just one product before it has to rank the next one. My thesis explored how item history, descriptions, images and price contribute to that ranking.

I reconstructed sessions from reviews, built the feature pipeline, adapted the PyTorch model to the Grocery catalog, compared fusion strategies and connected a trained checkpoint to a Streamlit storefront.

[Model](model.py) · [Training](main.py) · [Inference](predict.py) · [Streamlit app](app.py) · [Tests](tests/test_model.py) · [Results](results/README.md) · [Request access](#data-and-checkpoint-access)

## Try a session

[Download the replay](demo/index.html) using **Download raw file** on GitHub, then open it in your browser. It works offline. The five rankings come from the demo checkpoint. The browser filters saved candidates without running the neural network.

[![Grocery replay showing the held-out lemon pepper seasoning at rank five](demo/preview.png)](demo/index.html)

Try the fifth session. With previously seen items included, the target ranks sixth. Hiding the item already in the basket moves it to fifth. The same model scores now produce a hit at five. This distinction matters because 1,959 of 11,809 test targets also appear in the input.

[Recorded rankings](docs/rankings.md) · [Run live inference with the checkpoint](docs/prototype.md#local-runtime)

## How it works

I grouped reviews by reviewer and day, filtered rare items, split sessions by time and held out the last product in each sequence. These sessions approximate shopping activity. Review timestamps cannot reliably establish the order of purchases within a day.

| Source reviews | Products with usable images | Train | Validation | Test |
| ---: | ---: | ---: | ---: | ---: |
| 5,074,160 | 8,844 | 90,049 | 25,356 | 11,809 |

The feature pipeline encodes product descriptions with MiniLM and images with CLIP ViT-B/32, then projects each modality to 128 dimensions with PCA. Early fusion combines projected features. Late fusion combines scores from item IDs and product content before applying the price term.

![Thesis diagram of the interaction, product content and price branches](results/figures/architecture.png)

| Follow the code | Files |
| --- | --- |
| Prepare products and sessions | [Catalog cleaning](grocery/catalog.py) · [Session construction](grocery/sessions.py) · [Feature extraction](grocery/features.py) |
| Train and rank candidates | [Training loop](main.py) · [Batching](util.py) · [Full model](model.py) · [Isolated fusion operations](grocery/fusion.py) |
| Serve recommendations | [Score and filter items](predict.py) · [Update the session](app.py) |

[Dataset construction](docs/dataset_construction.md) · [Model implementation](docs/implementation.md) · [Research credits](docs/methodology.md#code-provenance-and-research-credits)

## What the experiments showed

The archived **late-fusion** run reached its highest MRR@10 at epoch index 6. Both rows below use that epoch. The original training loop selected checkpoints on test metrics and counted 95 examples twice in its last batch. These are historical measurements with those limitations.

| Cutoff | Hit@K | MRR@K | nDCG@K |
| --- | ---: | ---: | ---: |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

Extending the list from 10 to 20 added 1.12 percentage points to the hit rate and 0.08 points to MRR. The extra hits came at lower ranks.

A **separate ablation** used a configuration without late fusion. Removing text produced the largest recorded drop. The study did not include repeated-seed uncertainty estimates.

| Configuration | MRR@10 | Change in percentage points | nDCG@10 |
| --- | ---: | ---: | ---: |
| Full configuration | 37.50% | — | 38.65% |
| Without text | 36.84% | −0.66 | 38.12% |
| Without images | 37.36% | −0.14 | 38.51% |
| Without price | 37.45% | −0.05 | 38.64% |

**Reproducibility note.** The published constructor resets the four feature tables after loading them. The historical training revision is unverified, so the logs alone cannot establish how much pretrained features contributed. The demo loads its checkpoint after initialization. Its training epoch is unknown.

[Nine thesis figures and results](results/README.md) · [Check the logged values](results/README.md#verify-the-reported-epoch) · [Experiment records](docs/experiments.md) · [Initialization audit](docs/methodology.md#feature-initialization)

## Run the model checks

Use a fresh Python 3.12 environment. The first installation command selects the CPU build for Linux.

```bash
git clone https://github.com/Lacdayne/multimodal-session-based-recommendation.git
cd multimodal-session-based-recommendation
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The [model tests](tests/test_model.py) run baseline, early and late fusion on a temporary six-item catalog with untrained weights. They check candidate dimensions, target indexing, finite scores and repeatability in evaluation mode. The [pipeline](tests/test_pipeline.py) and [feature tests](tests/test_features.py) cover session filtering, ID alignment, image batches, PCA and score fusion. All 14 tests work without private files.

## Data and checkpoint access

For a walkthrough or to request the full processed dataset, checkpoint or sample images, email [chuhoalac@gmail.com](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project) with your intended use. I can share materials where redistribution is permitted or help you obtain the source data.

[Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) · [Required files](docs/data_layout.md) · [Local Streamlit setup](docs/prototype.md#local-runtime)
