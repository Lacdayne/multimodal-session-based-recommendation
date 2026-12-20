# Grocery data layout

[How I built the dataset](../docs/dataset_construction.md) · [Session code](../grocery/sessions.py) · [Checkpoint and model inputs](../models/README.md)

The [Amazon Review Data archive](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) describes the Grocery and Gourmet Food reviews and metadata. The raw records, processed splits and product features stay local. The [aggregate snapshots](../docs/statistics/stats_after_image_filter.json) and [offline tests](../tests/test_pipeline.py) are public.

## Splits

Each split stores six Python objects in one pickled tuple despite the `.txt` suffix. Only load trusted files. The first three elements contain aligned lists of item IDs, price levels and category IDs for each prefix. The next two are catalog lookups. The last contains one target ID per example.

| Relative to this directory | Examples | Longest prefix | Distinct targets | Target already in prefix |
| --- | ---: | ---: | ---: | ---: |
| `Amazon_Grocery_Custom/train.txt` | 90,049 | 16 | 7,465 | 33,453 |
| [`validation_archive/val.txt`](validation_archive/README.md) | 25,356 | 16 | 5,075 | 7,148 |
| `Amazon_Grocery_Custom/test.txt` | 11,809 | 9 | 3,815 | 1,959 |

These counts come from the archived splits before batching. I checked that every price and category sequence has the same length as its item sequence and that each entry matches its catalog lookup. All 127,214 examples passed after accounting for the validation file's indexing convention.

## Feature matrices

Four local NumPy files in `Amazon_Grocery_Custom/` supply model inputs. Each contains 8,844 rows and 128 columns of finite `float32` values. Item IDs start at 1, while the first feature row has index 0.

| File | Embedding initialized by the local model |
| --- | --- |
| `imgMatrixpca.npy` | `image_embedding` |
| `textMatrixpca.npy` | `text_embedding` |
| `imgTextMatrixpca.npy` | `text_img_embedding` |
| `textImgMatrixpca.npy` | `img_text_embedding` |

The last two names reverse the order of the modality labels in the corresponding layer names. The table follows the actual loader. The [feature notes](../docs/dataset_construction.md) explain how the final arrays differ from the intermediate notebook exports.
