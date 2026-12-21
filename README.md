# Multimodal Session-Based Recommendation for E-commerce

Undergraduate thesis project · Information Systems · 2026

A grocery recommendation system that ranks the next product from a user's current session, combining item history with product descriptions, images and price information. I constructed the dataset from Amazon reviews, developed a multimodal feature pipeline, investigated fusion strategies and integrated the trained model into a Streamlit shopping interface.

| Source reviews | Final catalog | Next-item examples | Hit@10 | MRR@10 |
| ---: | ---: | ---: | ---: | ---: |
| 5,074,160 | 8,844 | 127,214 | 43.36% | 38.10% |

[Data pipeline](#dataset-construction) · [Model](#model) · [Results](#experimental-results) · [Application](#recommendation-prototype) · [Code and tests](#code-and-tests) · [Data access](#data-and-model-availability)

## Research question and contributions

Can product content improve next-item recommendation when the interaction history is short? This is particularly relevant to Grocery, where descriptions convey ingredients, brands and product variants. In the constructed test set, 81.7% of input sequences contain a single item.

The project covers four main areas:

- **Dataset construction.** Processed the original review and metadata files, constructed dated sessions, applied iterative k-core filtering, split sequences chronologically and verified product images. Remapped catalog IDs consistently across the dataset and feature matrices.
- **Multimodal learning.** Extracted text and visual embeddings with Sentence-BERT and CLIP, reduced their dimensions with PCA, and encoded price levels. Adapted a session-based architecture to the Grocery catalog and investigated feature-level and score-level fusion.
- **Experimental analysis.** Evaluated next-item ranking with Hit@K, MRR@K and nDCG@K; conducted modality ablations and analyzed learning curves, embedding similarities and product distributions.
- **Application.** Connected a trained checkpoint to a Streamlit catalog that updates Top-K recommendations as the user's session changes.

## Dataset construction

**Amazon_Grocery_Custom** was derived from the Grocery and Gourmet Food subset of [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/). Reviews were used as dated interaction events; product descriptions, images and prices came from metadata. The sessions approximate shopping activity rather than actual browsing logs.

```text
Amazon reviews + product metadata
    → Metadata cleaning and interaction matching
    → Reviewer-day session construction and k-core filtering
    → Chronological split and next-item examples
    → Image validation and catalog remapping
    → Text, image and price features
```

| Processing stage | Retained data |
| --- | ---: |
| Eligible products after metadata cleaning | 71,486 |
| Matched review interactions | 2,956,988 |
| Reviewer-day sequences with at least two items | 353,734 |
| Sessions after k-core filtering | 321,045 |
| Training-catalog products before image validation | 16,649 |
| Products with valid images | **8,844** |

| Final dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Next-item examples | 90,049 | 25,356 | 11,809 |

![Original dataset preprocessing figure](results/figures/data_preprocessing.png)

The final dataset contains one target per example. Image filtering preserves the target and removes examples that no longer have a usable prefix. The four runtime feature matrices each have 8,844 rows and 128 dimensions.

[Detailed construction and feature checks](docs/dataset_construction.md) · [Data formats](datasets/README.md) · [Preprocessing code](grocery/) · [Original experiment record](notebooks/README.md)

## Model

![Multimodal recommendation architecture](results/figures/architecture.png)

| Signal | Representation |
| --- | --- |
| Interaction history | Learned item embeddings and session attention |
| Product text | Sentence-BERT (all-MiniLM-L6-v2), 384 → 128 dimensions |
| Product image | CLIP ViT-B/32, 512 → 128 dimensions |
| Price | Discrete price levels and Gaussian representations |

A multimodal Transformer exchanges information between text and image features. Contrastive learning supplements the next-item prediction objective, while session attention pools the observed items. The price branch uses Wasserstein-based attention to represent price preferences.

Early fusion combines projected features before session encoding. In the late-fusion experiment, the item-ID and content branches score candidates separately; learned weights combine their scores before the price-dependent adjustment.

[Full model implementation](model.py) · [Training entry point](main.py) · [Architecture and scoring details](docs/methodology.md) · [Fusion implementation](grocery/fusion.py)

## Experimental results

### Next-item ranking

The following values are from epoch index 6 of the archived late-fusion run, selected by MRR@10. All metrics are reported from the same epoch.

| Cutoff | Hit@K (%) | MRR@K (%) | nDCG@K (%) |
| --- | ---: | ---: | ---: |
| 1 | 35.12 | 35.12 | 35.12 |
| 5 | 42.23 | 37.95 | 39.03 |
| 10 | **43.36** | **38.10** | **39.40** |
| 20 | 44.48 | 38.18 | 39.68 |

Increasing K from 10 to 20 adds 1.12 percentage points to the hit rate but only 0.08 points to MRR: most of the reciprocal-rank contribution comes from the first few recommendations.

[15-epoch training record](results/late_fusion_epoch_metrics.csv) · [Metric definitions and verification](results/README.md#verify-the-reported-epoch)

### Modality ablation

This is a separate experiment with late fusion disabled. Changes are measured against the full configuration of that experiment.

| Configuration | MRR@10 (%) | nDCG@10 (%) | Δ MRR@10 (pp) |
| --- | ---: | ---: | ---: |
| Full model | **37.50** | **38.65** | — |
| Without text | 36.84 | 38.12 | −0.66 |
| Without images | 37.36 | 38.51 | −0.14 |
| Without price | 37.45 | 38.64 | −0.05 |

![Original modality ablation comparison](results/figures/ablation_comparison.png)

Text removal produces the largest observed reduction in ranking quality. Images and price provide smaller gains in these runs. The differences should be interpreted descriptively: repeated-seed confidence intervals are not available.

<details>
<summary>Training behavior and feature analysis</summary>

![MRR@10 over training epochs for the ablation configurations](results/figures/mrr_by_epoch.png)

The curves rise rapidly in the early epochs, then fluctuate within a narrower range.

![Training loss across the experimental configurations](results/figures/training_loss.png)

Loss continues to decrease after ranking performance begins to flatten.

![Original cosine similarity heatmap](results/figures/similarity_heatmap.png)

The heatmap illustrates differences in content similarity across query products and candidates; it is not a ranking-accuracy measure.

[All nine original research figures, experiment tables and interpretations](results/README.md)

</details>

### Evaluation scope

The tables preserve the original logged and thesis results. The historical training script selected checkpoints using test metrics and counted 95 test examples twice in its final batch. Previously published baseline scores are provided as literature context, not as a controlled comparison on the same split. The complete [evaluation protocol](docs/methodology.md#what-limits-reproducibility) documents these limitations.

## Recommendation prototype

The Streamlit prototype connects the catalog to the ranking model. A user can open products, add items to a session, change the recommendation cutoff and filter previously seen products. The interface maps ranked internal IDs back to product cards.

Recorded local verification included:

| Check | Result |
| --- | --- |
| Catalog and images | 8,844 consistent catalog IDs and decodable product images |
| Checkpoint loading | All 119 state entries matched |
| CPU inference | Five built-in sessions returned distinct, finite, score-ordered Top-5 results |
| Browser interaction | Catalog images, session updates, product selection and Top-K display verified |

For example, the recorded local inference for session `[2267]` returned `[5104, 4515, 6062, 3531, 5723]`, placing the held-out target `5723` at rank 5.

[Five recorded recommendation cases](demo_assets/README.md) · [Prototype implementation and verification](docs/prototype.md)

The prototype checkpoint's training epoch is unverified; these interface checks are separate from the late-fusion benchmark. The full application uses separately maintained data assets and trained weights. Its complete model and application source are available in this repository.

## Code and tests

| Component | Location |
| --- | --- |
| Metadata processing, image checks and price features | [grocery/catalog.py](grocery/catalog.py) |
| Sessionization, temporal split and item alignment | [grocery/sessions.py](grocery/sessions.py) |
| Text/image feature extraction and PCA | [grocery/features.py](grocery/features.py) |
| Early and late fusion | [grocery/fusion.py](grocery/fusion.py) |
| Full neural architecture and training/evaluation | [model.py](model.py), [main.py](main.py) |
| Session batching and tensor preparation | [util.py](util.py) |
| Inference and interface | [predict.py](predict.py), [app.py](app.py) |
| Automated offline checks | [tests/](tests/) |
| Research documentation and outputs | [docs/](docs/), [results/](results/), [notebooks/](notebooks/) |

The public suite contains 11 tests covering metadata preparation, session construction, filtering, ID alignment, image validation, PCA dimensions and fusion arithmetic. Encoder tests use fixtures and do not need pretrained weights.

Run the public tests with Python 3.12 in a fresh environment (CPU PyTorch installation shown for Linux):

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Run the application

Clone the repository and install the dependencies above. Obtain the runtime assets described in [Data and model availability](#data-and-model-availability), then place them at the paths listed in the [setup guide](docs/prototype.md#local-runtime). From the repository root, with the default fusion setting:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

The original model, training entry point, batching utilities, inference code and application are included without algorithm changes. The historical training entry point retains its original Colab checkpoint paths; see the [evaluation protocol](docs/methodology.md) before reproducing training.

## Data and model availability

The processed Grocery dataset, trained checkpoint, product metadata and image collection are maintained separately to keep the repository lightweight and respect the original data usage terms. Researchers and recruiters interested in running the application or reproducing the experiments can [contact me through GitHub](https://github.com/Lacdayne) to request the available research artifacts. Raw reviews and product metadata are also available from the [original dataset provider](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).

[Required files and directory layout](docs/prototype.md#local-runtime) · [Checkpoint details](models/README.md) · [Dataset format](datasets/README.md)

## Research references

This project is my undergraduate research on multimodal recommendation for the Grocery domain. The model builds on the encoder and price-aware modeling approach of Zhang et al.; the project-specific data pipeline, catalog adaptation, fusion experiments, analysis and application are described above.

- Zhang et al. *Beyond Co-Occurrence: Multi-Modal Session-Based Recommendation*. IEEE TKDE, 2024. [Paper](https://doi.org/10.1109/TKDE.2023.3309995).
- Ni, Li and McAuley. *Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects*. EMNLP-IJCNLP, 2019. [Paper](https://aclanthology.org/D19-1018/).

[Research credits and implementation provenance](docs/methodology.md#code-provenance-and-research-credits)
