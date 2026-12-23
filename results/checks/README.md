# How much does the session ranker add?

[Project](../../README.md) · [Training results](../README.md) · [Evaluation code](../../experiments/compare.py) · [Rank counts](rank_counts.csv)

This follow-up compares a **frozen demo checkpoint** with three rules on the same 11,809 Grocery test examples. It answers a practical question. If a storefront can show only a few results, does the choice of ranker matter?

The demo puts the target in the first three slots **260 more times** than basket co-occurrence. With ten slots the basket rule finds **31 more targets**. Repeated sessions affect this comparison. [Giving each distinct input and target equal weight](#how-repeated-patterns-affect-the-result) reverses the MRR ordering.

## Same-split comparison

| Method | Hits | Hit@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Global popularity | 1,445 | 12.24% | 4.99% | 6.67% |
| Last-item frequency | 4,822 | 40.83% | 37.02% | 37.97% |
| Basket co-occurrence | 5,116 | 43.32% | 36.93% | 38.48% |
| Frozen demo | 5,085 | 43.06% | 38.08% | 39.30% |

The demo has the highest MRR@10 and nDCG@10 on this split. The basket rule has the highest Hit@10. Of the 11,809 examples, both methods hit 4,881, the demo alone hit 204, the basket rule alone hit 235 and both missed 6,489.

| Available slots | Demo hits | Basket hits | Demo minus basket |
| ---: | ---: | ---: | ---: |
| 1 | 4,164 | 3,986 | +178 |
| 3 | 4,775 | 4,515 | +260 |
| 4 | 4,848 | 4,906 | −58 |
| 5 | 4,908 | 4,953 | −45 |
| 10 | 5,085 | 5,116 | −31 |

Rank four accounts for the crossover. The basket rule adds 391 hits there and the demo adds 73. Of those 391 basket hits, 337 have more than one item in the input. The cutoffs were examined after the evaluation. These results do not identify an optimal number of storefront slots.

### How the methods rank candidates

- **Global popularity** counts each training target once.
- **Last-item frequency** counts one directed pair per training example, from the last observed product to the target.
- **[Basket co-occurrence](../../experiments/basket.py)** uses every pair of distinct positions in a complete training session, including the target, in both directions. For a new input it adds the counts for each observed position. For example, a training session with A, B and C contributes A → C and C → A even though B separates them. Two occurrences of A can contribute a repeat pair.
- **Frozen demo** uses the [baseline fusion setting](../../grocery/inference.py) of the saved model. This name refers to an architecture option. It is separate from the three counting rules.

All counting rules use training rows only. The two context rules break ties by training target popularity and then ascending product ID. The model and the popularity rule break ties by ascending ID. All 8,844 candidates remain eligible, including repeats. I processed each test row once with a final short batch, using a CPU batch size of 256. Test targets are used only for evaluation and grouping.

## How repeated patterns affect the result

I compared two ways to weight the [same observations](basket.csv). A pattern consists of the full ordered prefix and the target. Multiple shoppers can produce the same pattern.

| Weighting | Examples | Demo Hit@10 | Basket Hit@10 | Demo MRR@10 | Basket MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Each test row once | 11,809 | 43.06% | 43.32% | 38.08% | 36.93% |
| Each distinct pattern once | 7,429 | 12.79% | 12.99% | 8.21% | 8.63% |

The first row reflects the observed frequency of each pattern. The second asks how the methods compare when frequent patterns lose their extra weight. It uses the same scores and changes no model parameters. The demo's MRR advantage depends on this weighting. Neither estimate establishes that a model will improve sales.

## Where the gain comes from

Relative to the last-item rule, the demo has 263 more hits overall. Comparing a second rule changes the interpretation.

| Full prefix and target in training | Examples | Last-item hits | Basket hits | Demo hits |
| --- | ---: | ---: | ---: | ---: |
| Exact match | 4,673 | 4,577 | 4,497 | 4,535 |
| No exact match | 7,136 | 245 | 619 | 550 |

For unmatched examples the demo gains 305 hits over the last-item rule but trails the basket rule by 69. For exact matches the demo trails the last-item rule by 42. Overall, 4,535 of its 5,085 hits come from exact matches.

A different question is whether **any input product ever occurred with the target** in a training session. On the 6,230 examples with no such pair, the demo hit 105 times (1.69%) and the basket rule once (0.02%) through popularity backfill. All products still belong to the training catalog. This analysis measures new combinations of known products. It cannot establish a cold-start benefit or isolate text and image effects.

## What the scores support

The [thesis late-fusion row](../README.md#late-fusion) reports Hit@10 of 43.36%. The **43.06%** above comes from a separate pass with the demo checkpoint. Its training epoch and selection history are unknown. The original workflow consulted the test set during model selection, and frequency filtering preceded the time split. These limitations still apply to interpretation.

The co-occurrence rule and subgroup analyses were added after the first comparison. These are exploratory checks on a reused test split. A stronger evaluation needs a fresh temporal holdout, training-only frequency filters and checkpoints selected on validation across multiple seeds.

## Recompute the metrics

From a clean checkout with Python 3.12, run these commands without model weights or dependencies.

```bash
python -m experiments.report
python -m experiments.basket
python -m unittest discover -s tests -p "test_evidence.py" -v
```

The [original report](../../experiments/report.py) reads ten rank bins and one miss bin per row. The [basket report](../../experiments/basket.py) cross-checks the shared demo counts, validates paired hits and checks three partitions. The distinct-pattern rows are a separate weighting. The two files retain aggregate counts only. For a hit at rank r, Hit@10 contributes 1, MRR@10 contributes 1/r and nDCG@10 contributes 1/log₂(1+r). Misses stay in the denominator. The public CSV contains no session sequences or reviewer identifiers.

### Repeat the inference pass with local assets

Use the [project requirements](../../requirements.txt) and the seven trusted local files named in [inputs.sha256](inputs.sha256). The model and scoring code used for these checks are unchanged since [6424c64](https://github.com/Lacdayne/multimodal-session-based-recommendation/tree/6424c64541ffb290727bf9b4de6fba8e88135fb3). The CPU run used Python 3.12, PyTorch 2.8.0+cpu and three intra-op threads on Linux. Run these commands in a POSIX shell from the repository root.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m experiments.report --verify-inputs
python -m experiments.compare > /tmp/grocery-ranks.csv
diff -u results/checks/rank_counts.csv /tmp/grocery-ranks.csv
python -m experiments.basket --with-assets > /tmp/grocery-basket.csv
diff -u results/checks/basket.csv /tmp/grocery-basket.csv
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
