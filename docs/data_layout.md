# Grocery data layout

[How I built the dataset](dataset_construction.md) · [Session code](../grocery/sessions.py) · [Checkpoint and model inputs](implementation.md)

The [Amazon Review Data archive](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) describes the Grocery and Gourmet Food reviews and metadata. The raw records, processed splits and product features stay local. The [aggregate snapshots](statistics/stats_after_image_filter.json) and [offline tests](../tests/test_pipeline.py) are public.

## Splits

Each split stores six Python objects in one pickled tuple despite the `.txt` suffix. Only load trusted files. The first three elements contain aligned lists of item IDs, price levels and category IDs for each prefix. The next two are catalog lookups. The last contains one target ID per example.

| Under `datasets/` | Examples | Longest prefix | Distinct targets | Target already in prefix |
| --- | ---: | ---: | ---: | ---: |
| `Amazon_Grocery_Custom/train.txt` | 90,049 | 16 | 7,465 | 33,453 |
| [`validation_archive/val.txt`](validation.md) | 25,356 | 16 | 5,075 | 7,148 |
| `Amazon_Grocery_Custom/test.txt` | 11,809 | 9 | 3,815 | 1,959 |

These counts come from the archived splits before batching. I checked that every price and category sequence has the same length as its item sequence and that each entry matches its catalog lookup. All 127,214 examples passed after accounting for the validation file's indexing convention.

Of 11,809 test rows, 4,673 (39.6%) have an exact prefix and target combination that also occurs in training. These counts compare ordered product IDs, without reviewer IDs. Recurring combinations can belong to different people. This overlap alone does not establish leakage. A useful follow-up would report results separately for familiar and unseen transitions.

## Feature matrices

Four local NumPy files in `datasets/Amazon_Grocery_Custom/` supply model inputs. Each contains 8,844 rows and 128 columns of finite `float32` values. Item IDs start at 1, while the first feature row has index 0.

| File | Destination of the file copy |
| --- | --- |
| `imgMatrixpca.npy` | `image_embedding` |
| `textMatrixpca.npy` | `text_embedding` |
| `imgTextMatrixpca.npy` | `text_img_embedding` |
| `textImgMatrixpca.npy` | `img_text_embedding` |

**Initialization check.** The constructor initially copies each file into the layer shown here. Its final parameter reset overwrites all four copies. [The audit](methodology.md#feature-initialization) explains the distinction between a fresh model and a loaded checkpoint.

The last two names reverse the order of the modality labels in the corresponding layer names. The table follows the actual loader. The [feature notes](dataset_construction.md) explain how the final arrays differ from the intermediate notebook exports.
