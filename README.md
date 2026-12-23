# Multimodal Session-Based Recommendation

Given the products a shopper has already viewed, which grocery item should appear next? I built a PyTorch ranker for **8,844 products**, from processing **5,074,160 Amazon reviews** to serving recommendations in a Streamlit storefront.

My undergraduate thesis combined session history, product descriptions, images and price. The late-fusion run placed the next product in the first ten results in **43.36%** of evaluated cases. The largest drop in a separate ablation study came from removing text.

**[Download the offline demo](https://github.com/Lacdayne/multimodal-session-based-recommendation/raw/main/demo/explorer.html)** · [Architecture](docs/methodology.md#late-fusion) · [Training logs](results/README.md) · [Run the checks](#verify-the-results)

[![Late fusion peaked at 38.10% MRR@10. In a separate ablation, removing text, images and price lowered MRR@10 by 0.66, 0.14 and 0.05 percentage points respectively.](docs/research.svg)](results/README.md#late-fusion)

## What I built

| Stage | Implementation |
| --- | --- |
| [Dataset](docs/dataset.md) | I joined reviews to product metadata, grouped each shopper's reviews by day, filtered sparse sessions and split by time. Verifying photos reduced the catalog from 16,649 to 8,844 products. The final dataset contains **127,214 next-item examples**. |
| [Features](grocery/data/features.py) | I encoded catalog text with MiniLM and photos with CLIP ViT-B/32, reduced each to 128 dimensions with PCA and aligned both tables with product IDs and price levels. |
| [Model](grocery/model.py) | Four learned tokens exchange information between text and image Transformer layers. Gated attention pools the session. Late fusion combines ID and content scores, then [adjusts them for price](grocery/fusion.py). |
| [Storefront](docs/demo.md#original-storefront) | I connected a trained checkpoint to Streamlit. Adding an item updates the session and ranks the catalog again. The public HTML demo lets you explore 584 recorded inputs without downloading weights. |

## Thesis results

Both rows come from [epoch index 6](results/runs/late_fusion_epoch_metrics.csv), the peak MRR@10 in the 15-epoch late-fusion run. The [archive](results/runs/index.csv) covers 11 documented runs over 74 epochs, including nine exploratory Sports runs and two Grocery logs.

| K | Hit@K | MRR@K | nDCG@K |
| ---: | ---: | ---: | ---: |
| 10 | 43.36% | 38.10% | 39.40% |
| 20 | 44.48% | 38.18% | 39.68% |

For the [modality study](results/README.md#modality-ablation), I kept late fusion off and removed one input at a time. MRR@10 fell from **37.50% to 36.84%** without text. Removing images or price changed it by 0.14 and 0.05 percentage points, respectively. The smaller gaps need repeated runs to assess stability.

**Evaluation limits.** Same-day reviews approximate sessions. Frequency filtering preceded the time split. The archived training workflow used test scores for selection and repeated 95 rows during batching. The [current code](docs/methodology.md#historical-evidence-and-current-code) selects on validation MRR@10 and scores each row once. The historical results predate those changes.

## Try a session

Open the [downloaded HTML file](demo/explorer.html) in a browser. Start with the two chocolate bars and hide previously seen products. One bar drops out of the list. In the test split, that filter would also exclude the correct answer in **1,959 of 11,809** cases.

<details>
<summary>Preview the offline session explorer</summary>

[![Two chocolate bars in a session and five ranked products](demo/explorer.png)](docs/demo.md)

</details>

[Run Streamlit](docs/demo.md#setup) · [Inspect five held-out examples](docs/demo.md#recorded-sessions) · [CPU inference benchmark](docs/demo.md#cpu-inference)

## Follow-up evaluation

How many recommendations fit on the page? With three slots, the frozen demo found **260 more targets** than basket co-occurrence. At ten slots, the basket rule found **31 more**. The demo checkpoint has no recorded training epoch or fusion metadata, so this comparison is separate from the thesis run.

| Method | Hits | Hit@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Global popularity | 1,445 | 12.24% | 4.99% | 6.67% |
| Last-item frequency | 4,822 | 40.83% | 37.02% | 37.97% |
| Basket co-occurrence | 5,116 | 43.32% | 36.93% | 38.48% |
| Frozen demo | 5,085 | 43.06% | 38.08% | 39.30% |

The demo gained 2.23 percentage points in Hit@10 over last-item frequency. Its MRR lead over basket co-occurrence reversed when each distinct input and target received equal weight. [Inspect the counts and weighting](results/checks/README.md) or [change the cutoff in Streamlit](docs/demo.md#compare-rankers).

## Verify the results

From the project root with Python 3.12, run the following checks using only the standard library. They read the original logs and public counts. [Repeating inference](results/checks/README.md#repeat-the-inference-pass-with-local-assets) requires the local model and data.

```bash
python -m unittest discover -s tests -p "test_results.py"
python -m experiments.report
python -m experiments.basket
```

[Full test suite](docs/demo.md#setup) · [Research credits](docs/methodology.md#research-credits) · [Request a walkthrough](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project)
