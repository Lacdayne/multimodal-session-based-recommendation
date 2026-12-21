# Model inputs and fusion code

[PyTorch implementation of the two fusion operations](../grocery/fusion.py) · [Training and evaluation](methodology.md) · [Inference](../predict.py)

I used the same item order for two score matrices. One comes from interaction history, the other from product content. Combining the matrices requires both branches to agree on which column represents each product.

The excerpts below illustrate catalog sizing and score alignment. See the [initialization audit](methodology.md#feature-initialization) before reusing the training code. The complete [encoder and ranking implementation](../model.py) and [training entry point](../main.py) are available in the repository.

## Aligning the catalog

The training script infers the number of candidates from the catalog stored in the training tuple. The first entry is padding. The price branch produces one score per product even though many products share a price level.

```python
def infer_n_node_n_price_from_pickle(train_tuple):
    price_list = train_tuple[3]
    cate_list = train_tuple[4]

    n_node = len(price_list) - 1

    n_price = len(price_list) - 1

    n_category = max(cate_list) + 1 if len(cate_list) > 0 else 0

    return n_node, n_price, n_category
```

For Grocery this gives 8,844 item positions, 8,844 price score positions and two category indices including padding. The [inference loader](../predict.py) applies the same convention.

## Encoding two views of the same prefix

The late-fusion branch feeds the same prefix and mask to the session encoder twice. The first pass uses multimodal features. The second uses projected item IDs.

```python
if fusion_mode == "late":
    item_emb_id_proj = self.id_mlp(item_emb_id)

    sess_emb_mm, sess_price_mean, sess_price_cov, price_item_mean, price_item_cov = self.generate_sess_emb(
        item_emb_final, price_mean_emb, price_cov_emb, category_emb,
        session_item, sess_price, sess_category, session_len, reversed_sess_item, mask
    )

    sess_emb_id, _, _, _, _ = self.generate_sess_emb(
        item_emb_id_proj, price_mean_emb, price_cov_emb, category_emb,
        session_item, sess_price, sess_category, session_len, reversed_sess_item, mask
    )
```

The [fusion function](../grocery/fusion.py) computes the two session-to-catalog matrix products. A softmax turns the two trainable logits into weights that sum to one. The [feature tests](../tests/test_features.py) check the arithmetic without loading the encoder.

## Matching score columns

The training code handles one extra padding column before applying the price term. The last branch below trims larger mismatches. It cannot verify product identity, so checking catalog order separately matters.

```python
if scores_price.size(1) == scores_interest.size(1) + 1:
    scores_price = scores_price[:, 1:]
elif scores_interest.size(1) == scores_price.size(1) + 1:
    scores_interest = scores_interest[:, 1:]
elif scores_price.size(1) != scores_interest.size(1):
    min_dim = min(scores_price.size(1), scores_interest.size(1))
    scores_price = scores_price[:, :min_dim]
    scores_interest = scores_interest[:, :min_dim]
```

## Local checkpoint

The Streamlit app loads `models/best_model_gorcery.pth`. The file has 119 tensors and 11,809,478 float32 values. A CPU check matched all 119 tensors after loading. The [prototype notes](prototype.md) describe the seven-output interface and the separate nine-output training path.

| Property | Value |
| --- | --- |
| Bytes | 47,281,711 |
| SHA-256 | `1ecfa65e4a186185fad8ad791a2d59fa7bf229f162649c9d23985d561f6fbaf8` |

This checksum identifies the local demo weights. Their training epoch is unknown. No checkpoint is distributed with the repository.
