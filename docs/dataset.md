# From reviews to next-item examples

[Project overview](../README.md) · [Evaluation protocol](methodology.md)

The input was the Grocery and Gourmet Food category of [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/). I joined review events to product metadata by product ID. The review text itself was not a model input. Text features came from the product catalog.

[Catalog code](../grocery/data/catalog.py) · [Session code](../grocery/data/sessions.py) · [Feature code](../grocery/data/features.py) · [Split and matrix checks](#local-files)

## Selection and ordering

| Stage | Count | What survives |
| --- | ---: | --- |
| Reviews processed | 5,074,160 | Source events read |
| Eligible products | 71,486 | At least 10 characters of product text, a positive price and an image URL |
| Retained interactions | 2,956,988 | Eligible product with reviewer and timestamp |
| Reviewer-day groups | 2,434,705 | One sequence per reviewer per date |
| Sessions of length ≥ 2 | 353,734 | At least one input and one possible target |
| Sessions after iterative filtering | 321,045 | 792,114 interactions across 17,114 products |
| Training catalog | 16,649 | Products observed in the training partition |
| Image-verified catalog | 8,844 | Decodable images of at least 32 × 32 pixels |

I sorted each reviewer's events by timestamp and grouped events on the same calendar date. I repeatedly discarded items with fewer than five occurrences and sessions left with fewer than two items. The retained counts stabilized on the sixth pass.

Within-day reviews can share a timestamp. Their recorded order is an imperfect proxy for what a shopper viewed or purchased first. The initial frequency filter also uses the full corpus before the time split, so later interactions can affect which products qualify.

## From a session to one target

I sorted sessions by their last timestamp and applied a 70/20/10 split. I removed products unseen in training from the validation and test sequences and dropped sequences shorter than two. Each retained sequence contributes one example. Its last item is the target and its preceding items form the prefix.

During image filtering, I kept the original target only if it had a usable image. I removed unavailable products from the prefix and discarded the example if the prefix became empty. I then remapped item IDs consistently across all splits, reserving zero for padding.

| Stage | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Initial sessions | 224,731 | 64,209 | 32,105 |
| After excluding unseen products | 224,731 | 62,243 | 30,081 |
| Final examples | **90,049** | **25,356** | **11,809** |
| Prefixes with a single item | 71,275 | 20,412 | 9,644 |
| Mean prefix length | 1.294 | 1.283 | 1.246 |

The image verification log records **8,844 passes** and **7,805 missing files**. That leaves 53.1% of the training catalog. This filter limits any conclusions about products with missing images. [Filtering figure](../results/figures/data_preprocessing.png)

The order of filtering matters. If the original sequence is `[tea, rice, oats]` and oats never appeared in training, the unseen-item filter runs **before** label construction. The resulting example uses tea to predict rice. The task therefore predicts the last retained item. The archived examples cannot tell us how often this changed the raw last item.

The image filter runs **after** label construction. For example, take the sequence `[tea, rice, oats]` with oats as the target. If only the rice photo is missing, the input becomes `[tea]` and the target stays oats. If the oats photo is missing, the example is discarded. Promoting rice to the target would change the task. [Test for this rule](../tests/test_pipeline.py)

## Feature alignment

| Signal | Construction | Model input |
| --- | --- | --- |
| Text | Clean title, features, description, brand and categories. Encode with `all-MiniLM-L6-v2`. | 384 dimensions reduced to 128 by PCA |
| Image | Encode product photos with CLIP ViT-B/32. | 512 dimensions reduced to 128 by PCA |
| Price | Compute `log1p(price)` and standardize using the training catalog for the continuous feature. Separately map raw prices to discrete levels using category minima and maxima. | Discrete price IDs for the price branch |
| Category | Assign an integer to each cleaned category. | One non-padding category in the final files |

[Model initialization](methodology.md#feature-initialization) is a separate step. The archived feature dimensions here describe the data pipeline.

The model receives price levels, so the distribution of the normalized continuous feature alone cannot explain the price ablation. Of 8,844 products, 7,437 map to levels 1–3. Only 24 distinct non-padding price levels occur. All products have the same category ID in the exported data, so the category embedding cannot distinguish products. This limits how much we can infer about category-specific price preferences.

The text and image tables match the archived 128-dimensional PCA exports exactly after dropping the padding row. The notebook also exported two concatenations in opposite column orders. The archived intermediate tables have 256 columns, while each runtime table has 128. The two combined runtime tables differ by at most 0.00000382 per entry. Their full conversion history is incomplete, so I treat them as two inputs with nearly identical values.

### Using the feature functions

The text function accepts a loaded SentenceTransformer and sorts metadata by item ID. Pass image paths in the same order to the CLIP function along with a loaded model and processor. The image function defaults to CUDA. Select `device="cpu"` on a CPU host. It uses a blank fallback for unreadable files, which is why the data pipeline validates images before encoding.

The PCA step expects at least 128 rows and 128 columns per modality. The public tests use small stand-ins for the two encoder APIs and run PCA on generated test matrices. Actual extraction also requires the external `sentence-transformers` and `transformers` packages and their model weights.

## Local files

Only the aggregate counts and preparation code are public. The two runtime lookup tables store price and category for each product. The archived validation export omits their padding entries.

Each split stores six Python objects in one pickled tuple despite the `.txt` suffix. Only load trusted files. The first three elements contain aligned lists of item IDs, price levels and category IDs for each prefix. The next two are catalog lookups. The last contains one target ID per example.

| Under `datasets/` | Examples | Longest prefix | Distinct targets | Target already in prefix |
| --- | ---: | ---: | ---: | ---: |
| `Amazon_Grocery_Custom/train.txt` | 90,049 | 16 | 7,465 | 33,453 |
| `validation_archive/val.txt` | 25,356 | 16 | 5,075 | 7,148 |
| `Amazon_Grocery_Custom/test.txt` | 11,809 | 9 | 3,815 | 1,959 |

These counts come from the archived splits before batching. I checked that every price and category sequence has the same length as its item sequence and that each entry matches its catalog lookup. All 127,214 examples passed after accounting for the validation file's indexing convention.

### How much history is available?

I grouped the stored test rows by prefix length and checked two properties. A repeat means the target is already in the prefix. A training match means the entire ordered prefix **and** its target appear together in at least one training row. These columns can overlap.

| Observed products | Test rows | Repeat target | Exact training match |
| --- | ---: | ---: | ---: |
| One | 9,644 | 1,858 | 4,112 |
| Two or more | 2,165 | 101 | 561 |
| **Total** | **11,809** | **1,959** | **4,673** |

The [demo](demo.md#recorded-sessions) keeps seen products eligible because hiding them rules out 16.6% of targets. The 39.6% training overlap compares only item IDs. Different shoppers can produce the same sequence. I split the [ranking comparison](../results/checks/README.md#where-the-gain-comes-from) by exact matches of the ordered input and target. The demo recorded 4,535 hits in 4,673 matched examples and 550 in 7,136 unmatched examples at a cutoff of ten.

<details>
<summary>Check the counts with the local splits</summary>

```python
from grocery.data.batches import DATA, read_split

train = read_split(DATA / "train.txt")
test = read_split(DATA / "test.txt", train.catalog)
known = {(tuple(x), y) for x, y in zip(train.prefixes, train.targets, strict=True)}
for single in (True, False):
    rows = [(tuple(x), y) for x, y in zip(test.prefixes, test.targets, strict=True)
            if (len(x) == 1) == single]
    print(len(rows), sum(y in x for x, y in rows), sum(row in known for row in rows))
```

</details>

## Feature matrices

Four local NumPy files in `datasets/Amazon_Grocery_Custom/` supply model inputs. Each contains 8,844 rows and 128 columns of finite `float32` values. Item IDs start at 1, while the first feature row has index 0.

| File | Destination of the file copy |
| --- | --- |
| `imgMatrixpca.npy` | `image_embedding` |
| `textMatrixpca.npy` | `text_embedding` |
| `imgTextMatrixpca.npy` | `text_img_embedding` |
| `textImgMatrixpca.npy` | `img_text_embedding` |

The last two layer names reverse the order of the modality labels in their filenames. The table follows the loader. The [initialization check](methodology.md#feature-initialization) verifies the four feature matrices after construction.

### Validation indexing

The original validation file has 25,356 examples. Its catalog arrays start at the first real product. The training and test arrays reserve position zero for padding.

| Lookup for product ID `i` | Catalog length | Price lookup | Category lookup |
| --- | ---: | --- | --- |
| Training and test | 8,845 | `prices[i]` | `categories[i]` |
| Archived validation | 8,844 | `prices[i - 1]` | `categories[i - 1]` |

Both validation arrays exactly match the training arrays after the initial padding entry. This offset applies only to the two lookup arrays. The stored item IDs remain one-based.

The [split reader](../grocery/data/batches.py) adds padding to the validation lookups in memory, compares them with the training catalog and verifies every price and category sequence. It rejects mismatches before batching. All three stored tuples stay unchanged.

## Preprocessing record

| Original cells | What to inspect | Public evidence |
| --- | --- | --- |
| 3–9 | Read compressed records, clean descriptions and prices, retain reviews with usable metadata | [Catalog functions](../grocery/data/catalog.py) |
| 10–23 | Group by reviewer and day, filter rare items, split by time, encode the last item as the target | [Session functions](../grocery/data/sessions.py) · [Initial counts](../results/dataset/before_image_filter.json) |
| 24–43 | Validate images, retain examples with a usable target and prefix, rebuild ID maps | [Filtering checks](../tests/test_pipeline.py) · [Final counts](../results/dataset/after_image_filter.json) |
| 44–65 | Extract text and image vectors, align rows and reduce feature dimensions | [Feature code](../grocery/data/features.py) · [Dimensions](../results/dataset/feature_dimensions.json) |
| 66–88 | Inspect matrices, assign price and category levels, export the six-part tuples | [Runtime formats](#local-files) |

Cell numbers are zero-based. The private notebook contains saved reviewer identifiers. The linked functions expose the preparation logic without publishing individual records. [Original thesis figures](../results/figures/README.md) show the filtering stages, brand counts and price distribution.
