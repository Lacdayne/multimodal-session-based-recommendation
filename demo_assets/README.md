# From a session to five recommendations

[Streamlit interface](../app.py) · [Ranking code](../predict.py) · [Local setup](../docs/prototype.md)

These are the five example sessions built into the app. I loaded the archived checkpoint on CPU and recorded the product IDs returned by the default interface with seen items excluded. The table uses internal numeric IDs. It contains no customer identifiers or product descriptions.

| Session in order | First | Second | Third | Fourth | Fifth | Target rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2062 | **3737** | 6017 | 7676 | 6739 | 7301 | 1 |
| 6241 | **8711** | 7487 | 6993 | 6947 | 5375 | 1 |
| 4945 → 5109 | **6739** | 6017 | 8192 | 7301 | 7327 | 1 |
| 3630 → 7007 | **7267** | 8782 | 6017 | 7301 | 6739 | 1 |
| 2267 | 5104 | 4515 | 6062 | 3531 | **5723** | 5 |

Bold marks the held-out product. For the last example, the first three suggestions miss the target. Extending the list to five makes it visible. These handpicked examples illustrate the interface. The [experiment tables](../results/README.md) come from separate runs.

## Catalog lookups

The local app reads three files from this directory. It looks up each product by its Amazon catalog identifier, converts it to an integer before inference and resolves the output back to a product card.

| Local file | Check |
| --- | --- |
| `demo_meta.csv` | 8,844 rows with consistent product and item IDs |
| `demo_item2id.json` | Product identifiers map to the integers 1 through 8,844 |
| `demo_id2item.json` | Exact inverse of the first map for every ID |

The images live beside this directory in `images_grocery/`. Each of the 8,844 catalog entries has a corresponding JPEG. The catalog, lookup tables and photographs are excluded from this repository.
