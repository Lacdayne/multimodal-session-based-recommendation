# Model and evaluation

[Overview](../README.md) · [Data](dataset.md) · [Thesis results](../results/README.md) · [Demo](demo.md)

## Which result belongs to which model?

| Evidence | Model and question | How to read the number |
| --- | --- | --- |
| [Thesis, Table 4](../results/README.md#late-fusion) | Late fusion. How did the best logged epoch rank the target? | 43.36% Hit@10 and 38.10% MRR@10 at index 6. Historical selection used test metrics. |
| [Thesis, Table 3](../results/README.md#modality-ablation) | A separate run family without late fusion. What changed when one input was removed? | The reference is 37.50% MRR@10. Each difference is measured within this family. |
| [Demo evaluation](../results/checks/README.md) | Archived weights loaded in baseline mode. How does the saved demo compare with counting rules? | 43.06% Hit@10 and 38.08% MRR@10, one pass over 11,809 examples. The training epoch is unknown. |
| [Current trainer](../grocery/train.py) | Validation-based selection for a future experiment | No new training result has been claimed. |

## What the ranker computes

The [PyTorch ranker](../grocery/model.py) maps a batch of right-padded sessions to one score per candidate. [Training](../grocery/train.py), [evaluation](../grocery/evaluation.py) and [inference](../grocery/inference.py) use the same [fusion functions](../grocery/fusion.py).

### Late fusion

```mermaid
flowchart TD
    S["Session product IDs"] --> I["ID-based session scores"]
    S --> M["Content-based session scores"]
    T["MiniLM text · 128 PCA features"] --> E["Multimodal Transformer"]
    V["CLIP images · 128 PCA features"] --> E
    E --> M
    I --> F["Learned weighted sum"]
    M --> F
    S --> A["Wasserstein attention"]
    P["Price levels and categories"] --> A
    F --> R["Price adjustment"]
    A --> R
    R --> K["Rank all 8,844 candidates"]
```

### Scoring modes

- **Early fusion** combines projected text, image and price representations with three learned weights before encoding the session.
- **Baseline** passes image and text tokens through paired Transformer layers. Four shared tokens exchange information between modalities. Gated attention aggregates the products in the session. This is the path used by the archived demo.
- **Late fusion** encodes the same session using product IDs and multimodal content separately. Each representation scores the full catalog. A softmax over two logits weights the ID and content scores.

The price branch represents price levels as Gaussian parameters, incorporates the category and applies Wasserstein attention. It uses the last valid session position. For late fusion the final calculation is

```text
interest = w_id × score_id + w_content × score_content
score    = interest + interest × price_term
```

The price term is the squared Wasserstein distance returned by the model. Holding a positive interest score fixed, a larger distance increases the result. The [thesis diagram](../results/figures/architecture.png) shows the three signals conceptually. Equation 30 describes an additive three-weight design. In the archived and public scoring code, only ID and content have independent learned weights. Price scales the combined score.

Product IDs start at one. The price lookup has a padding row, which is removed before scoring. The code rejects any other mismatch in candidate dimensions. During training the loss combines next-item cross-entropy with a contrastive term. During inference the model skips the contrastive calculation.

### From the thesis design to the implementation

The [thesis architecture](../results/figures/architecture.png) illustrates the three signals. The equations below refer to the printed page numbers. For behavior of the public implementation, follow the code links.

| Component | Thesis formulation | Code path |
| --- | --- | --- |
| Product content, pp. 23–24 | Projected tokens and four shared tokens | [The encoder](../grocery/model.py) updates the shared tokens first with text and then with images. Each product has its own trainable shared-token rows. |
| Contrastive term, pp. 24–25, eqs. 13–14 | Temperature-scaled cosine similarity between text and image | `contrastive` uses dot products against two additional feature tables and a top-k log ratio. The diagonal can enter the top-k. [Separate tests](../results/checks/README.md#model-checks) cover a masked alternative. |
| Session interest, p. 25, eq. 17 | Normalized attention using tanh | `generate_sess_emb` applies sigmoid gates and a linear weight to each item conditioned on the session mean. The sum is invariant to permutations in exact arithmetic. |
| Price, pp. 26–27, eqs. 20–30 | A negative distance score with its own learned weight | [The scoring implementation](../grocery/fusion.py) applies distance after combining the ID and content scores. Price attention reads the last valid position. |

The Transformer exchanges information between **product features**. It does not encode the entire browsing sequence with positional attention. Reversing a session can change the last product's price context. Holding the last product fixed while permuting earlier items preserves more of the computation.

**Order check.** In the [offline explorer](../demo/explorer.html), I compared distinct pairs of three-item inputs of the form `[A, B, C]` and `[B, A, C]`. All 224 pairs returned the same ordered top ten. Reversing all three items instead changed the ordered top ten for 137 of 224 pairs. These are examples from eight selected products. Agreement on a displayed list need not imply identical raw scores.

## Historical evidence and current code

The [archived GitHub snapshot](https://github.com/Lacdayne/multimodal-session-based-recommendation/tree/692c25a082a7e528d57aa8479825fb90f8e83055) is the reference for these code comparisons. The exact revision used for the thesis runs is unknown. The revised implementation has not been retrained.

| Step | Historical snapshot | Current implementation |
| --- | --- | --- |
| Feature initialization | Copied four tables, then reset every parameter | Initializes parameters first and copies validated tables last |
| Model selection | Read test metrics at each epoch | [Training](../grocery/train.py) reads train and validation only. It saves the first best validation MRR@10 |
| Validation | Catalog arrays lacked the zero entry | [Split reader](../grocery/data/batches.py) verifies an in-memory padded copy against the training catalog |
| Batching | 11,904 positions for 11,809 test examples | 92 full batches and a final batch of 33. Each row appears once |
| Model state | Evaluation mode could persist into the next epoch | Each training epoch calls `train()`. Evaluation restores the previous mode |
| Reporting | Repeated metric conversion and best-score updates | [Evaluation](../grocery/evaluation.py) returns fractions once. The results pages display percentages |
| Serving | Separate unpacking for seven and nine outputs | One score matrix and auxiliary loss for every mode. New checkpoints carry the selected fusion mode |

### Feature initialization

On CPU, none of the 8,844 rows in each of the four archived input tables matched the corresponding layer after constructing a fresh model with the earlier code. In the revised code, **all 8,844 rows matched in each table** before checkpoint loading. This check cannot tell us which initialization the historic runs used.

Loading a saved state replaces those initial values. The existing checkpoint matched all 119 tensors. For an additional software check, I passed the same five example sessions and the same weights through both implementations. All 8,844 scores per example matched exactly on CPU in each of the three modes. This comparison checks implementation consistency. It does not establish which mode produced the checkpoint or measure predictive quality.

### Ranking metrics

Each example has a single target. With rank `r` within cutoff `K`, the contributions are 1 for Hit@K, `1/r` for MRR@K and `1/log₂(r + 1)` for nDCG@K. Outside the cutoff all three contributions are zero. Each example has equal weight, including examples in the short final batch. Score ties use ascending product ID. Previously seen products stay eligible.

The [protocol tests](../tests/test_evaluation.py) include hand-calculated ranks, duplicate coverage checks and simulated validation scores. The [model tests](../tests/test_model.py) use a six-product fixture to check table initialization, right padding, inference, checkpoint loading and evaluation agreement. The [result checks](../tests/test_results.py) read the archived CSV files independently.

## Experiment settings

| Setting | Thesis record |
| --- | --- |
| Runtime | Colab, PyTorch 2.2.2, NumPy 1.26.4 |
| Training | 15 epochs, batch size 128, learning rate 0.0005, L2 coefficient 0.00001 |
| Dimensions | 64 for IDs, 128 for text, images and multimodal features |
| Encoder | 2 layers and 2 attention heads |
| Contrastive objective | Weight 0.005 with one negative sample configured |
| Ranking cutoffs | 1, 5, 10 and 20 |

The original GPU, full package lock and random seed are unverified. The ablation notebooks used switches absent from the archived parser. The [two saved Grocery logs](../results/README.md#evidence-and-scope) contain 360 values checked against notebook output.

## Running a new experiment

These commands require the [trusted local files](dataset.md#local-files). The first command starts a new training run. The second loads the selected checkpoint for one test pass. Neither command is needed for the public tests or demo replay.

```bash
python -m grocery.train --fusion late --epochs 15 --batch-size 128 --seed 42 --run-dir runs/grocery
python -m grocery.evaluation --checkpoint runs/grocery/best.pt
```

The trainer refuses to reuse an existing run directory. The run stores an epoch log, the selected weights, fusion mode, seed, batch size, epoch and validation score. The evaluation command rejects the raw demo checkpoint. The historical test set has already informed past model selection. Reusing it cannot create a fresh independent holdout.

## Follow-up checks

In 81.7% of test examples the input contains a single product. I compared the frozen demo with popularity, a last-item frequency rule and full-session co-occurrence on the [same test split](../results/checks/README.md#same-split-comparison). For single-item inputs the demo recorded 4,307 hits at 10 against 4,087 for the last-item rule. For longer inputs it recorded 778 against 735. The two methods differ in several ways, so these results cannot isolate the effect of sequence length or item order.

I also checked [price lookup, contrastive negatives, input order and price distance](../results/checks/README.md#model-checks). The alternative functions live in [experiments](../experiments/probes.py). Neither the training code nor the demo imports them. Evaluating their effect on ranking quality would require separately trained models and a fresh holdout.

The [literature comparison](../results/tables/literature_comparison_reported.csv) uses figures reported by other authors. No repeat-seed intervals or online conversion data are available.

## Research credits

I built the Grocery dataset, aligned the feature tables, implemented and tested fusion variants, analyzed the rankings and connected the checkpoint to Streamlit. The public data functions come from my preprocessing notebook. The shared scoring interface, validation safeguards and tests were added after the thesis.

The multimodal encoder, contrastive objective and Wasserstein computation draw on the paper and implementation by Zhang et al. (reference revision `b640ff4`).

- X. Zhang et al., [IEEE Transactions on Knowledge and Data Engineering, 2024](https://doi.org/10.1109/TKDE.2023.3309995).
- J. Ni, J. Li and J. McAuley, [Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects](https://aclanthology.org/D19-1018/), EMNLP-IJCNLP 2019. [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
