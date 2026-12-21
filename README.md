# Multimodal Session-Based Recommendation

I built a next-item recommender for Amazon Grocery. In **81.7% of test sessions**, the model has just one product to go on. My thesis examined how much product descriptions, photos and price could add to that short history.

[Data pipeline](grocery/data/) · [Model](grocery/model.py) · [Evaluation](grocery/evaluation.py) · [Results](results/README.md) · [Demo](#try-a-session)

## What I built

| Stage | My work | Evidence |
| --- | --- | --- |
| Prepare the catalog | I processed **5,074,160 reviews** and matched them against 71,486 eligible products. I retained **2,956,988 interactions** with usable records. | [Catalog cleaning](grocery/data/catalog.py) |
| Build sessions | I grouped reviews by reviewer and day. Six filtering passes left **321,045 sessions** before the time split. | [Session construction](grocery/data/sessions.py) |
| Align product features | I checked photos, remapped product IDs and aligned text, image and price features across **8,844 products**. | [Feature extraction](grocery/data/features.py) |
| Compare models | I adapted a PyTorch recommender to Grocery, implemented fusion variants and studied what changed when I removed individual inputs. | [Fusion code](grocery/fusion.py) · [Experiment logs](results/README.md) |
| Serve recommendations | I connected a trained checkpoint to a Streamlit storefront and checked rankings against held-out products. | [Inference](grocery/inference.py) · [Storefront](demo/app.py) |

## Data and model

Each retained session supplies one example. The last product is the target and the preceding products form the input. Same-day reviews approximate a shopping session. Their timestamps cannot reliably recover purchase order.

| Training | Validation | Test | Total examples |
| ---: | ---: | ---: | ---: |
| 90,049 | 25,356 | 11,809 | **127,214** |

Only 8,844 of 16,649 training products passed the image checks. When a photo was missing, I removed the affected input item. If the **target** lacked an image, I dropped the example to avoid changing the question the model had to answer. [Filtering stages and split checks](docs/dataset.md)

### Late fusion

```mermaid
flowchart TD
    A["Session product IDs"] --> B["ID-based session scores"]
    C["MiniLM text · 384 to 128"] --> E["Multimodal Transformer"]
    D["CLIP images · 512 to 128"] --> E
    E --> F["Content-based session scores"]
    A --> F
    B --> G["Learned weighted sum"]
    F --> G
    A --> I["Wasserstein attention"]
    H["Price levels and categories"] --> I
    G --> J["Price adjustment"]
    I --> J
    J --> K["Top-K products"]
```

Early fusion combines features before the session encoder. Late fusion combines scores after encoding. In the late-fusion path, the model learns separate weights for interaction and content scores, then applies a price term. [Architecture and research credits](docs/methodology.md)

## Thesis results

The [late-fusion log](results/late_fusion_epoch_metrics.csv) reached its highest MRR@10 at epoch index 6. Both rows use that epoch.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

Doubling the list from 10 to 20 products added **1.12 percentage points** to the hit rate and only **0.08 points** to MRR. The additional hits appeared low in the list.

**Evaluation limits** · The original evaluation selected checkpoints on test metrics and counted 95 test rows twice. The archived code also reset the loaded feature tables during initialization. The exact training revision is unknown. These historical figures cannot establish the contribution of pretrained features or the performance of the revised code.

### Which inputs mattered?

In a **separate ablation without late fusion**, MRR@10 was 37.50% with all inputs. Removing text gave the largest observed decrease, 0.66 points. The decreases for images and price were 0.14 and 0.05 points. The study used no repeated-seed estimates, so the smaller differences are hard to interpret.

![Four configurations compared on MRR and nDCG at 10 and 20](results/figures/ablation_comparison.png)

<details>
<summary>Why training loss alone was a poor guide to ranking quality</summary>

Loss continued to fall after most of the early gains in MRR. The curves below belong to the ablation study.

![MRR at 10 across the four ablation runs](results/figures/mrr_by_epoch.png)

![Training loss across the four ablation runs](results/figures/training_loss.png)

</details>

[All nine thesis figures, four result tables and a check of the selected epoch](results/README.md)

## Try a session

Download [the offline replay](demo/index.html) with GitHub’s **Download raw file** button and open it in a browser. It contains five recorded rankings. The [Streamlit app](demo/app.py) can score new sessions when the local assets are available.

In example five, the target ranks sixth. Hide previously seen items and it moves to fifth without any change in model scores. That filter would exclude the correct answer in **1,959 of 11,809** test examples, so both interfaces start with the full catalog.

[![Example five with the repeat product at rank two and the target outside the top five](demo/preview.png)](demo/index.html)

The archived checkpoint runs through the baseline scoring path. Its training epoch is unknown. [Demo setup and recorded rankings](docs/demo.md)

## Verify the implementation

The post-thesis implementation separates [training](grocery/train.py) from [test evaluation](grocery/evaluation.py). The revised code selects weights on validation MRR@10, preserves the four feature tables at initialization and scores each example once. Training, evaluation and the storefront share the same ranking model. The original measurements are unchanged. No retraining was performed.

Use Python 3.12. These commands install the CPU build on Linux, run the public tests and open Streamlit. Without the private assets, Streamlit shows the recorded sessions.

```bash
git clone https://github.com/Lacdayne/multimodal-session-based-recommendation.git
cd multimodal-session-based-recommendation
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run demo/app.py
```

[Protocol and verification](docs/methodology.md) · [Public tests](tests/) · [Local file layout](docs/dataset.md#local-files)

## Data access

For a walkthrough or to request the processed dataset, checkpoint or sample images, email [chuhoalac@gmail.com](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project) with your intended use. I can share materials where permitted or help you obtain the [original Amazon Review Data](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
