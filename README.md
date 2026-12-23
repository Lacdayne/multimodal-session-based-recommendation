# Multimodal Session-Based Recommendation

In **81.7% of test sessions**, the shopping history contains just one product. I built and trained a PyTorch model that ranks **8,844 Amazon Grocery products** to predict the next item. It combines session history with catalog text, photos and price.

[Download the offline demo](https://github.com/Lacdayne/multimodal-session-based-recommendation/raw/main/demo/index.html) · [Data pipeline](docs/dataset.md) · [Model](grocery/model.py) · [Experiment logs](results/) · [Tests](tests/)

## What I built

| Stage | Engineering decision | Code |
| --- | --- | --- |
| Dataset | I processed **5,074,160 reviews**, grouped events by reviewer and day, and split sessions by time. After filtering, **127,214** examples remained. | [Catalog](grocery/data/catalog.py) · [Sessions](grocery/data/sessions.py) |
| Features | I verified photos, reduced MiniLM and CLIP features to 128 dimensions with PCA and aligned them with price levels by product ID. | [Feature extraction](grocery/data/features.py) |
| Ranking | I implemented early and late fusion and tested what changed when I removed text, images or price. | [Fusion](grocery/fusion.py) · [Training](grocery/train.py) |
| Application | I connected a trained checkpoint to a Streamlit storefront. Adding a product updates the session and ranks the catalog again. | [Inference](grocery/inference.py) · [Storefront](demo/app.py) |

## Thesis results

The [training records](results/runs/index.csv) document **11 runs over 74 epochs**. Nine explored Sports data. The two Grocery runs with complete logs cover late fusion and training without images.

Both rows come from [epoch index 6](results/runs/late_fusion_epoch_metrics.csv), where late fusion reached its highest MRR@10. Hit@K measures how often the held-out product appeared in the first K positions.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

In a separate ablation without late fusion, **removing text produced the largest MRR@10 drop**, from 37.50% to 36.84%. The drops for images and price were 0.14 and 0.05 percentage points. [Ablation table and learning curves](results/README.md#modality-ablation)

These are historical offline results. Same-day reviews approximate shopping sessions. The archived training script used test scores for model selection and repeated 95 rows. The [current code](docs/methodology.md#historical-evidence-and-current-code) selects checkpoints on validation MRR@10. I have not retrained it.

## Why the demo allows repeat items

Open the downloaded [HTML file](demo/index.html) in a browser. In example 5, toggle **Hide previously seen items**. The lemon pepper twin pack moves from sixth to fifth because the filter removes one product above it. The model scores stay the same.

[![Session replay with lemon seasoning ranked second and the target outside the top five](demo/preview.png)](docs/demo.md)

That filter would exclude the correct answer in **1,959 of 11,809** test sessions. I kept repeats eligible in both the app and [offline evaluation](grocery/evaluation.py).

The replay contains five recorded sessions from the baseline demo checkpoint. [Run Streamlit locally](docs/demo.md) to score new sessions with the original assets.

## Check the published numbers

Run these checks from the repository root with Python 3.12. They verify the result tables, dataset counts and example rankings using only the standard library.

```bash
python -m unittest discover -s tests -p "test_results.py" -v
```

[Full test suite and setup](docs/demo.md#setup) · [Model design and references](docs/methodology.md) · [Request a walkthrough or data access](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project)
