# From reviews to next-item examples

[Project overview](../README.md) · [Evaluation protocol](methodology.md)

The input was the Grocery and Gourmet Food category of [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/). I joined review events to product metadata by product ID. The review text itself was not a model input. Text features came from the product catalog.

[Catalog code](../grocery/catalog.py) · [Session code](../grocery/sessions.py) · [Feature code](../grocery/features.py) · [Split and matrix checks](data_layout.md)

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

Only 53.1% of the initial training catalog passed the image requirement. The evaluation excludes unseen products and products missing images. These choices limit conclusions about new or sparsely documented products.

## Feature alignment

| Signal | Construction | Model input |
| --- | --- | --- |
| Text | Clean title, features, description, brand and categories. Encode with `all-MiniLM-L6-v2`. | 384 dimensions reduced to 128 by PCA |
| Image | Encode product photos with CLIP ViT-B/32. | 512 dimensions reduced to 128 by PCA |
| Price | Compute `log1p(price)` and standardize using the training catalog for the continuous feature. Separately map raw prices to discrete levels using category minima and maxima. | Discrete price IDs for the price branch |
| Category | Assign an integer to each cleaned category. | One non-padding category in the final files |

[Model initialization](methodology.md#feature-initialization) is a separate step. The archived feature dimensions here describe the data pipeline.

The model receives price levels, so the distribution of the normalized continuous feature alone cannot explain the price ablation. Of 8,844 products, 7,437 map to levels 1–3. Only 24 distinct non-padding price levels occur.

Each of the four runtime feature matrices contains 8,844 rows of 128 finite `float32` values. An intermediate notebook cell saved concatenated matrices with a padding row and 256 columns. The archived runtime matrices differ from that intermediate export. Their full conversion history is incomplete.

### Using the feature functions

The text function accepts a loaded SentenceTransformer and sorts metadata by item ID. Pass image paths in the same order to the CLIP function along with a loaded model and processor. The original image function defaults to CUDA. Select `device="cpu"` on a CPU host. It uses a blank fallback for unreadable files, which is why the data pipeline validates images before encoding.

The PCA step expects at least 128 rows and 128 columns per modality. The public tests use small stand-ins for the two encoder APIs and run PCA on generated test matrices. Actual extraction also requires the external `sentence-transformers` and `transformers` packages and their model weights.

## Evidence

The original aggregate snapshots cover [the pre-image split](statistics/stats.json), [the final examples](statistics/stats_after_image_filter.json) and [embedding dimensions](statistics/embedding_stats.json). Single-item prefix counts and price-level frequencies come from read-only checks of the archived inputs. The [original charts](../results/README.md) show the filtering stages, brand counts and log prices.
