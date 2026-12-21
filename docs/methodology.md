# Model and evaluation protocol

[Overview](../README.md) · [Data](dataset_construction.md) · [Logged results](../results/README.md) · [Demo](prototype.md)

## From item features to a ranking

My experiments compare two places to combine signals. [Early fusion](../grocery/fusion.py) weights projected text, image and price features before session encoding. Late fusion combines scores after the item ID and content branches have each scored candidates.

1. **Content.** Separate projections turn image and text features into tokens. A multimodal Transformer exchanges information between the two sets through learned tokens. A contrastive objective supplements next-item cross-entropy.
2. **Session interest.** Gated attention pools item representations over the observed prefix. The late-fusion path computes two session vectors, one from item IDs and one from content.
3. **Price.** The price branch represents discrete price levels with means and covariances, incorporates category embeddings and applies Wasserstein attention. The last valid position supplies the session's price representation.
4. **Ranking.** The model computes session-to-candidate scores and sorts candidates in descending order.

The [original diagram](../results/figures/architecture.png) summarizes three signals entering late fusion. In the archived training implementation, a softmax over two learned weights combines the ID and content scores. The price term then scales that combined score.

```text
interest = w_id × score_id + w_content × score_content
score    = interest + interest × price_term
```

Here `price_term` is the value returned by the Wasserstein distance routine. For a positive interest score, a larger distance increases the score. The experiment does not establish that closer prices are always preferred. The scoring code uses the expression above, so the diagram's three incoming arrows should not be interpreted as three independently learned additive weights.

## Feature initialization

The current [model constructor](../model.py) copies four PCA matrices into embedding layers. It then calls `init_parameters()`, which samples **every** parameter from a uniform distribution, including those four layers. A CPU check with the archived Grocery matrices found zero matching rows in each layer immediately after construction, before loading a checkpoint or taking any training step.

This matters when interpreting the ablations. The pipeline produced text and image features, but the current constructor does not retain those values at the start of training. The exact code revision used for the historical runs is unverified. The archived results alone cannot establish how much the pretrained features contributed.

The [inference loader](../predict.py) restores weights after construction. All 119 entries matched the saved state. That verifies the load, without identifying the original training run. A new experiment would need to verify feature preservation after initialization and evaluate a fixed checkpoint on an untouched test split.

## Historical experiment

| Setting | Value |
| --- | --- |
| Environment recorded in the thesis | Google Colab, NumPy 1.26.4, PyTorch 2.2.2 |
| Epochs and batch size | 15 epochs, 128 examples per batch |
| ID and content dimensions | 64 for IDs, 128 for text, image and multimodal features |
| Layers and attention heads | 2 layers, 2 heads |
| Learning rate and L2 coefficient | 0.0005 and 0.00001 |
| Contrastive objective | Weight 0.005, one negative sample |
| Ranking cutoffs | 1, 5, 10 and 20 |

The saved command sets `FUSION_MODE=late`. The log filename contains `early_fusion`, so the command determines the run label. The exact GPU, full package lock and random seed for the historical training run are unverified.

## Interpreting the scores

Each example has one target. If the target appears at rank *r* within the first *K* positions, Hit@K contributes 1, MRR@K contributes 1/*r*, and nDCG@K contributes 1/log₂(*r* + 1). All three contribute zero outside the cutoff. The logs report averages multiplied by 100.

For example, a target at rank 4 contributes 1 to Hit@10 and 0.25 to MRR@10. Increasing K can add hits without changing any of the ranks already in the first ten.

## What limits reproducibility

- **Selection.** The training script checks test metrics each epoch and saves checkpoints on improvement. It does not use the archived validation split. Selection on the test set can produce optimistic estimates.
- **Batch overlap.** Calling the original batch generator with 11,809 test examples and a batch size of 128 produced 93 full batches. The final batch overlaps its predecessor by 95 examples, so 11,904 positions represent 11,809 distinct rows. The recorded scores remain unchanged. A future evaluation should count each test example once.
- **Candidate filtering.** The evaluation loop ranks the full catalog. The interface hides seen products by default. In [1,959 test examples](data_layout.md) the target already appears in the prefix, so the default interface would exclude that target.
- **Training state.** The archived loop enters evaluation mode after training, with no explicit return to training mode before the next epoch. That can affect dropout. The script also repeats the best-metric update block and imports a seed helper without calling it. These observations apply to the archived snapshot.
- **File conventions.** Training and test catalog arrays have 8,845 entries including padding. The validation arrays contain 8,844 entries and match the training arrays after excluding padding. Validation remains a separate archive.
- **Experiment versions.** The current argument parser lacks the historical ablation switches for fusion, text, images and price. The public training entry point writes to the project’s `models/` directory. The archived source used fixed Drive paths. The saved logs document previous runs, and the snapshot alone cannot reproduce every command.
- **Comparisons.** The [literature table](../results/literature_comparison_reported.csv) lists previously reported values. Its baseline splits, preprocessing and evaluation protocols have not been matched to this dataset.

A stronger follow-up would select checkpoints using validation only, evaluate once on a non-overlapping test pass and repeat the ablations across multiple seeds. No such rerun is included here.

## Code provenance and research credits

The public [catalog](../grocery/catalog.py), [session](../grocery/sessions.py) and [feature](../grocery/features.py) modules extract code from the original Grocery preprocessing notebook. Notebook-level statements have function boundaries and return values for independent use. The [fusion module](../grocery/fusion.py) isolates the project's early and late fusion calculations in a small testable wrapper. These exports and the [tests](../tests/) were packaged after the experiments. The [app](../app.py), [inference file](../predict.py), [model](../model.py) and [batching utilities](../util.py) retain their original source. The public [training entry point](../main.py) changes only comments and checkpoint output paths, including creating the local output directory.

I adapted the implementation accompanying the paper by Zhang et al. (reference revision `b640ff4`). Its multimodal encoder components, contrastive objective and Wasserstein distance routine remain in the published model. My work covered the Grocery data pipeline, [fusion and catalog alignment](implementation.md), experiments and Streamlit integration. The complete [model](../model.py), [training entry point](../main.py) and [batching utilities](../util.py) are included for technical review.

- X. Zhang et al., [Beyond Co-Occurrence: Multi-Modal Session-Based Recommendation](https://doi.org/10.1109/TKDE.2023.3309995), IEEE Transactions on Knowledge and Data Engineering, 2024.
- J. Ni, J. Li and J. McAuley, [Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects](https://aclanthology.org/D19-1018/), EMNLP-IJCNLP 2019. [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/).
