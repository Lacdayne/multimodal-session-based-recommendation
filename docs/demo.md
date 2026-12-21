# From a session to a ranked list

[Project](../README.md) · [Storefront](../demo/app.py) · [Scoring](../grocery/inference.py) · [Evaluation protocol](methodology.md)

## Run the demo

Download [the single HTML file](../demo/index.html) with **Download raw file** and open it locally. Or install the [project requirements](../requirements.txt) and run this command from the repository root.

```bash
python -m streamlit run demo/app.py
```

With a public checkout, Streamlit displays the same five recorded sessions. The browser filters and truncates stored rankings. Each list contains the first ten candidates plus one extra place for every input item. The short labels describe product types without distributing catalog photos.

With the local assets below, Streamlit loads the trained model. View a product for a one-item preview or add items to extend the session. The model ranks 8,844 candidates and returns raw scores. The UI displays the highest-scoring products. These scores are specific to the current session and have no probability interpretation.

## Recorded sessions

I ran the archived demo checkpoint on CPU and recorded the ranked product IDs. The target represents the held-out product. Both interfaces include repeat purchases by default, just as offline evaluation does.

| Prefix | Target | Full catalog, first five IDs | Rank with repeats | Rank hiding repeats |
| --- | ---: | --- | ---: | ---: |
| 2062 | 3737 | **3737**, 2062, 6017, 7676, 6739 | 1 | 1 |
| 6241 | 8711 | **8711**, 6241, 7487, 6993, 6947 | 1 | 1 |
| 4945 → 5109 | 6739 | **6739**, 6017, 8192, 5109, 7301 | 1 | 1 |
| 3630 → 7007 | 7267 | **7267**, 7007, 8782, 6017, 7301 | 1 | 1 |
| 2267 | 5723 | 5104, 2267, 4515, 6062, 3531 | 6 | 5 |

In the fifth example, product 2267 appears in the input and at rank two. Hiding it moves product 5723 into the first five places. This changes the displayed result without changing the score. Across the [test split](dataset.md#local-files), 1,959 targets already occur in the input. Hiding seen items makes those targets ineligible.

The examples were selected to exercise the interface. Aggregate results come from [separate historical experiments](../results/README.md).

## Local assets

| Project-relative path | Role |
| --- | --- |
| `datasets/Amazon_Grocery_Custom/train.txt` | Catalog size, price and category lookups |
| [Four PCA matrices](dataset.md#feature-matrices) | Model initialization |
| `models/best_model_gorcery.pth` | Original demo weights, with the archived filename |
| `demo_assets/demo_meta.csv` | One product row per item ID with the matching catalog identifier |
| `images_grocery/` | Optional product photos. Cards still work without photos |

Load only trusted local research files. The UI checks the metadata against the model catalog and uses the numeric product ID directly. The two historical ID maps were verified as inverses. The revised UI no longer requires them.

The original demo state has 119 entries, 11,809,478 float32 values and a file size of 47,281,711 bytes. Its SHA-256 is `1ecfa65e4a186185fad8ad791a2d59fa7bf229f162649c9d23985d561f6fbaf8`. The loader verifies the file digest and requires every state key to match. The demo uses the original baseline scoring path. The saved file does not identify its training epoch or establish a link to the headline late-fusion run.

For a future validation-selected checkpoint, set `GROCERY_CHECKPOINT` to its path before starting the app. The app uses its recorded fusion mode. This requires the same Grocery data files. The offline examples remain the original reference cases.

## Verification

The public replay was checked for all 30 combinations of five sessions, three cutoffs and two filtering policies. With the private CPU checkpoint, the five full and filtered rankings agreed with the recordings. The storefront checks covered nine initial cards, a change from five to three recommendations, switching the seen-item filter, clearing the session and adding a product.

For a walkthrough or an access request, [email the author](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project) with your intended use. Availability depends on redistribution permissions.
