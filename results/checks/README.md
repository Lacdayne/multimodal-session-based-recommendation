# How much does the session ranker add?

[Project](../../README.md) · [Training results](../README.md) · [Evaluation code](../../experiments/compare.py) · [Rank counts](rank_counts.csv)

I compared the frozen demo checkpoint with two frequency rules on the same 11,809 test examples. The model placed the target in the first ten positions **263 more times** than the last-item rule. The gain came from sessions whose complete input and target had no exact training match.

## Same-split comparison

| Method | Hits | Hit@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Global popularity | 1,445 | 12.24% | 4.99% | 6.67% |
| Last-item frequency | 4,822 | 40.83% | 37.02% | 37.97% |
| Frozen demo | 5,085 | 43.06% | 38.08% | 39.30% |

**Popularity** ranks products by their frequency as training targets. **Last-item frequency** counts one pair per training example, from the last observed item to the target. It breaks ties by global popularity, then ascending product ID. Unseen contexts fall back to popularity. **Frozen demo** uses the [baseline scoring path](../../grocery/inference.py) with ties resolved by ascending product ID. The label “baseline” in the Python model identifies its fusion setting.

Each method can recommend any of the 8,844 products, including repeats. I scored each test row once and kept the short final batch. The model ran on CPU with batch size 256. The counting rules read training rows only. I used test labels to measure ranks and assign analysis groups after defining the rules.

## Where the gain comes from

| Full prefix and target in training | Examples | Last-item hits | Demo hits | Net change |
| --- | ---: | ---: | ---: | ---: |
| Exact match | 4,673 | 4,577 (97.95%) | 4,535 (97.05%) | −42 |
| No exact match | 7,136 | 245 (3.43%) | 550 (7.71%) | +305 |

A match means the entire ordered prefix and the same target occur together in training. The second group can contain familiar products or last-item transitions. The grouping ignores shopper identity. It does not measure cold-start behavior.

The demo misses **6,586 of the 7,136** unmatched examples. Familiar patterns still account for 4,535 of its 5,085 hits. With only one observed product, the hit rates are 42.38% for the frequency rule and 44.66% for the demo. With multiple products they are 33.95% and 35.94%. These are descriptive differences on the archived split.

## What the scores support

The [thesis late-fusion row](../README.md#late-fusion) reports Hit@10 of 43.36%. The **43.06%** above comes from a separate pass with the demo checkpoint. Its training epoch and selection history are unknown. The original workflow consulted the test set during model selection, and frequency filtering preceded the time split. These limitations still apply to interpretation.

The comparison tests two complete ranking approaches. It cannot isolate the contribution of a specific modality. A stronger evaluation needs a fresh temporal holdout, training-only frequency filters and checkpoints selected on validation across multiple seeds.

## Recompute the metrics

From a clean checkout with Python 3.12, run these commands without model weights or dependencies.

```bash
python -m experiments.report
python -m unittest discover -s tests -p "test_evidence.py" -v
```

The [report](../../experiments/report.py) reads the ten rank bins and one miss bin in each row. It validates the denominators and all three partitions. For a hit at rank r, Hit@10 contributes 1, MRR@10 contributes 1/r and nDCG@10 contributes 1/log₂(1+r). Misses stay in the denominator. The public CSV contains no session sequences or reviewer identifiers.

### Repeat the inference pass with local assets

Use the [project requirements](../../requirements.txt) and the seven trusted local files named in [inputs.sha256](inputs.sha256). The code snapshot is [6424c64](https://github.com/Lacdayne/multimodal-session-based-recommendation/tree/6424c64541ffb290727bf9b4de6fba8e88135fb3). The CPU run used Python 3.12, PyTorch 2.8.0+cpu and three intra-op threads on Linux. Run these commands in a POSIX shell from the repository root.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m experiments.report --verify-inputs
python -m experiments.compare > /tmp/grocery-ranks.csv
diff -u results/checks/rank_counts.csv /tmp/grocery-ranks.csv
python -m experiments.probes
```

Only load trusted files. Compare the digests before loading the binary splits. These commands leave model weights and archived results untouched. Exact floating-point ties can vary across CPU or library builds.

## Model checks

The [probe functions](../../experiments/probes.py) and [tests](../../tests/test_probes.py) run independently of the training and serving code. [Probe output](probes.json) separates fresh initialization from the loaded demo. None of these alternative formulas contributed to the scores above.

| Check | Observed behavior | Isolated alternative |
| --- | --- | --- |
| Price alignment | Early fusion uses the product row directly in a price-level table. On fresh initialization the aligned projection changed all 8,844 rows. There are 24 observed price levels. | Look up the product's level, subtract one for the unpadded weights, then apply the same projection. Products at the same level now share its projected vector. |
| Negative selection | The maximum dot product was on the diagonal for 8,481 image rows and one text row before checkpoint loading. With one negative, the original term can cancel when it selects the positive. | Mask the diagonal during hard-negative selection, include the positive once in the denominator and compute the loss in log space. |
| Session order | With the frozen demo, swapping products 3 and 6 at the same price level and category left all scores unchanged. | Multiply the original gates by position weights with mean one. Swapping the same pair now changes scores. Single-item prefixes stay unchanged. |
| Price direction | The current score multiplies interest by one plus distance. Larger distances can raise positive scores. | Test subtracting a nonnegative multiple of distance on controlled tensors. The result cannot increase with distance at fixed interest. |

The price and negative checks address indexing and selection. The order and distance alternatives are modeling hypotheses. No weights were updated. Changing sensitivity alone gives no evidence of improved ranking.
