# Model and evaluation protocol

[Overview](../README.md) · [Data](dataset_construction.md) · [Logged results](../results/README.md) · [Demo](prototype.md)

## From item features to a ranking

I adapted the [MMSBR research implementation](https://github.com/Zhang-xiaokun/MMSBR) to a custom Grocery catalog. Zhang et al. introduced the underlying multimodal framework. My work covered building and aligning the dataset, adapting the implementation, investigating fusion and ablations, and connecting a trained model to the catalog interface.

1. **Content.** Separate projections turn image and text features into tokens. A multimodal Transformer exchanges information between the two sets through learned tokens. A contrastive objective supplements next-item cross-entropy.
2. **Session interest.** Gated attention pools item representations over the observed prefix. The late-fusion path computes two session vectors, one from item IDs and one from content.
3. **Price.** The price branch represents discrete price levels with means and covariances, incorporates category embeddings and applies Wasserstein attention. The last valid position supplies the session's price representation.
4. **Ranking.** The model computes session-to-candidate scores and sorts candidates in descending order.

The [original diagram](../results/figures/architecture.png) summarizes three signals entering late fusion. In the archived training implementation, a softmax over two learned weights combines the ID and content scores. The price term then scales that combined score.

```text
interest = w_id × score_id + w_content × score_content
score    = interest + interest × price_term
```

Here `price_term` is the value returned by the Wasserstein distance routine. The scoring code uses the expression above, so the diagram's three incoming arrows should not be interpreted as three independently learned additive weights.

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
- **Training state.** The archived loop enters evaluation mode after training, with no explicit return to training mode before the next epoch. That can affect dropout. The script also repeats the best-metric update block and imports a seed helper without calling it. These observations apply to the archived snapshot.
- **File conventions.** Training and test catalog arrays have 8,845 entries including padding. The validation arrays contain 8,844 entries and match the training arrays after excluding padding. Validation remains a separate archive.
- **Experiment versions.** The current argument parser lacks the historical ablation switches for fusion, text, images and price. Output paths also depend on the original Drive workspace. The saved logs document previous runs, and the snapshot alone cannot reproduce every command.
- **Comparisons.** The [literature table](../results/literature_comparison_reported.csv) lists previously reported values. Its baseline splits, preprocessing and evaluation protocols have not been matched to this dataset.

A stronger follow-up would select checkpoints using validation only, evaluate once on a non-overlapping test pass and repeat the ablations across multiple seeds. No such rerun is included here.
