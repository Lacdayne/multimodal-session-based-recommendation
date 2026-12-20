# Multimodal session-based recommendation

**What can a recommender learn from a single product?** In my Grocery test split, 9,644 of 11,809 examples (81.7%) give the model just one item before it has to rank the next one. I studied how much product text, images and price help in these short sessions.

I built a dataset from Amazon reviews, adapted [MMSBR](https://github.com/Zhang-xiaokun/MMSBR) to it and integrated a trained checkpoint into a Streamlit prototype. Each session groups one reviewer's activity on one day. The prediction target is the last reviewed item, so the study measures a proxy for shopping behavior.

| Products | Next-item examples | Hit@10 | MRR@10 | nDCG@10 |
| ---: | ---: | ---: | ---: | ---: |
| 8,844 | 127,214 | 43.36% | 38.10% | 39.40% |

These are historical late-fusion scores at epoch index 6. The script selected checkpoints on test scores, and the last test batch repeated 95 examples. See the [evaluation audit](docs/methodology.md) for how these choices limit interpretation.

[Results and original figures](results/README.md) · [Dataset construction](docs/dataset_construction.md) · [Model and evaluation](docs/methodology.md) · [Demo checks](docs/prototype.md)

## What I built

- **Data pipeline.** I filtered 5,074,160 review records, built sessions, split them by time and aligned the product IDs across the interaction sequences, feature matrices and demo catalog.
- **Multimodal features.** I encoded product text with Sentence-BERT and images with CLIP. I reduced each embedding to 128 dimensions with PCA and prepared discrete price levels for the model.
- **Experiments.** I adapted the existing PyTorch implementation, examined fusion strategies and measured how rankings changed when I removed one modality at a time.
- **Prototype.** I connected the catalog, session controls and model in Streamlit so that a user can add items, filter previously seen products and inspect the next recommendations.

## Which signals mattered?

In a separate experiment without late fusion, **removing text reduced MRR@10 by 0.66 percentage points**. Removing images reduced it by 0.14 points and removing price by 0.05. Each difference uses the full model in this experiment as the reference.

| Configuration | MRR@10 | nDCG@10 | MRR@20 | nDCG@20 |
| --- | ---: | ---: | ---: | ---: |
| Full model | **37.50** | **38.65** | **37.59** | **39.00** |
| Without text | 36.84 | 38.12 | 36.92 | 38.43 |
| Without images | 37.36 | 38.51 | 37.45 | 38.84 |
| Without price | 37.45 | 38.64 | 37.54 | 38.95 |

![Original ablation chart comparing MRR and nDCG at ranks 10 and 20](results/figures/ablation_comparison.png)

One reason to be cautious about the small price difference is the encoding. In the final catalog, 84.1% of products fall into just the first three price levels. A useful follow-up would be to compare alternative price bins on a validation split. The study did not measure variation across random seeds.

<details>
<summary>How the ablation runs changed over 15 epochs</summary>

![MRR at 10 rises rapidly in the first few epochs and then fluctuates within a narrow range](results/figures/mrr_by_epoch.png)

The curves are close after the first few epochs. The [original table](results/ablation_reported.csv) gives the exact differences.

</details>

## How the model ranks products

![Thesis diagram of the item ID, text and image, and price branches feeding next-item ranking](results/figures/architecture.png)

The architecture builds on the work of Zhang et al. A Transformer combines text and image features, while a separate branch learns from product IDs. The model pools the observed items into a session representation and uses Gaussian embeddings and Wasserstein attention to represent price preferences.

The diagram shows the conceptual design. In the [late-fusion implementation](docs/methodology.md), two learned weights combine the ID and content scores. A price-dependent term then adjusts the combined score.

| Late fusion, epoch index 6 | Hit@K | MRR@K | nDCG@K |
| --- | ---: | ---: | ---: |
| K = 10 | 43.36% | 38.10% | 39.40% |
| K = 20 | 44.48% | 38.18% | 39.68% |

Extending the list from 10 to 20 added **1.12 percentage points** to the hit rate and just **0.08 points** to MRR. Those additional hits occur lower in the ranking, where reciprocal rank gives them less weight. [All 15 epochs](results/late_fusion_epoch_metrics.csv) are available at the original precision.

## Building the Grocery split

I grouped reviews by reviewer and day, removed short sessions and rare items, then split sessions chronologically. I excluded unseen products from validation and test. Image validation retained 8,844 of 16,649 training-catalog products (53.1%). The results therefore describe the subset with usable images.

| Split | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Next-item examples | 90,049 | 25,356 | 11,809 | **127,214** |

<details>
<summary>Inspect the filtering stages and product similarities</summary>

![Session counts before and after filtering followed by example counts for each split](results/figures/data_preprocessing.png)

The first three bars count sessions. The last three count examples after filtering.

![Five query products and eight candidates with their pairwise cosine similarities](results/figures/similarity_heatmap.png)

The same candidates are close to the first query and much less similar to the second. This illustrates the feature space. Ranking also depends on the session and price.

</details>

## Streamlit prototype

The local demo returned five ranked products for each of its five built-in sessions. I also checked product selection, session updates and changing the list length. The demo uses the baseline output interface. The checkpoint's link to the reported late-fusion epoch is unverified.

This repository contains the research write-up, aggregate results and original charts. The runtime, notebooks, weights, product metadata and photos remain private. See [prototype verification](docs/prototype.md) for the tested environment and [evaluation notes](docs/methodology.md) for the limitations of the experiment.

## References

- X. Zhang et al., [Beyond Co-Occurrence: Multi-Modal Session-Based Recommendation](https://doi.org/10.1109/TKDE.2023.3309995), IEEE Transactions on Knowledge and Data Engineering. [Authors' implementation](https://github.com/Zhang-xiaokun/MMSBR).
- J. Ni, J. Li and J. McAuley, [Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects](https://aclanthology.org/D19-1018/), EMNLP-IJCNLP 2019. [Amazon Review Data (2018), Grocery and Gourmet Food](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
