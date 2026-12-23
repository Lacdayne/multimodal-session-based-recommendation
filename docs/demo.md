# From a session to a ranked list

[Project](../README.md) · [Storefront](../demo/app.py) · [Scoring](../grocery/inference.py) · [Evaluation protocol](methodology.md)

## Choose a demo

| Goal | Entry point | What runs |
| --- | --- | --- |
| Explore a shopping session without installing anything | [Offline explorer](#build-a-session) | 584 recorded inputs with local filtering |
| See how many recommendations to show | [Ranking comparison](#compare-rankers) | Public rank counts and optional live scoring for both methods |
| Browse products and update a session | [Streamlit storefront](#setup) | Five reference sessions on a public checkout or live predictions with the catalog and weights |

### Original storefront

I built a Streamlit storefront for the thesis (section 4.3.12, pp. 53–57). A shopper could inspect a product, add it to the session and see the ranked list update. The app kept a recent history and mapped external product codes to model IDs. The current [storefront](../demo/app.py) tracks IDs directly. It uses metadata to display products and ranks the full catalog again after a session change.

For example, the two bars in [example 3](#recorded-sessions) map to IDs 4945 and 5109. The session encoder pools their representations, the price branch adjusts the scores and the ranker places caramel almond bars (6739) first. That is the actual next product in this example.

## Build a session

[Download the session explorer](https://github.com/Lacdayne/multimodal-session-based-recommendation/raw/main/demo/explorer.html) and open it in a browser. If GitHub shows the [source](../demo/explorer.html), select **Download raw file**. The page works offline and requires no installation.

Start with the two chocolate bars. The chili almond bar appears at rank four even though it is already in the basket. Turn on **Hide previously seen products** to see the replacement. Try **Reverse order** to compare the two lists or **Clear** to start over.

![Build a two-item session and inspect the top five](../demo/explorer.png)

The explorer covers all 584 ordered inputs of one to three products chosen from eight items, with repetition allowed. I [scored these combinations](../experiments/explorer.py) against the full catalog with the frozen demo checkpoint and saved the top 10 plus one extra candidate per input position. The browser filters these saved lists. The combinations illustrate model behavior and have no assigned test targets.

The [five held-out examples](#recorded-sessions) below include the actual next product. For live predictions on arbitrary products, use Streamlit with the [local assets](#local-assets).

## Setup

**Offline replay.** Download [the single HTML file](../demo/index.html) with **Download raw file** and open it locally. Try the fifth session at Top 5, then toggle **Hide previously seen items**. No installation or account is required.

**Streamlit and tests.** Use Python 3.12 in a fresh environment. The commands below install the CPU build on Linux. The [requirements](../requirements.txt) pin the dependencies used by the public code.

```bash
git clone https://github.com/Lacdayne/multimodal-session-based-recommendation.git
cd multimodal-session-based-recommendation
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run demo/app.py
```

The tests use small local fixtures and the published results. They run without a GPU, an Amazon data download or a trained checkpoint.

With a public checkout, Streamlit displays the same five recorded sessions. The browser filters and truncates stored rankings. Each list contains the first ten candidates plus one extra place for every input item. The short labels describe product types without distributing catalog photos.

With the local assets below, Streamlit loads the trained model. View a product for a one-item preview or add items to extend the session. The model ranks 8,844 candidates and returns raw scores. The UI displays the highest-scoring products. These scores are specific to the current session and have no probability interpretation.

## Compare rankers

After [setup](#setup), run the following command from the project root.

```bash
python -m streamlit run demo/comparison.py
```

This [companion app](../demo/comparison.py) uses the [published counts](../results/checks/basket.csv) on a clean checkout. Move the slider from three slots to ten, then switch to **Each distinct pattern once**. The metrics update with every change. The [analysis](../results/checks/README.md) explains how the weighting changes the comparison.

If all seven [verified input files](../results/checks/inputs.sha256) are present, an opt-in control also enables live CPU inference. Enter product IDs in order, such as `4945 5109`. The app scores this input with the cached demo and a co-occurrence table built from training sessions. It compares the two lists without needing product photos or display metadata. The test file is checked for consistency with the archived evaluation inputs. No test labels enter the scoring rules.

Restart the process if the local assets change. The cache uses the [fixed CPU catalog](#cpu-inference). Timing measurements below refer only to the scoring call.

## Recorded sessions

I ran the archived demo checkpoint on CPU and recorded the ranked product IDs. The target represents the held-out product. Both interfaces allow repeated items by default, as in offline evaluation.

| Prefix | Target | Full catalog, first five IDs | Rank with repeats | Rank hiding repeats |
| --- | ---: | --- | ---: | ---: |
| 2062 | 3737 | **3737**, 2062, 6017, 7676, 6739 | 1 | 1 |
| 6241 | 8711 | **8711**, 6241, 7487, 6993, 6947 | 1 | 1 |
| 4945 → 5109 | 6739 | **6739**, 6017, 8192, 5109, 7301 | 1 | 1 |
| 3630 → 7007 | 7267 | **7267**, 7007, 8782, 6017, 7301 | 1 | 1 |
| 2267 | 5723 | 5104, 2267, 4515, 6062, 3531 | 6 | 5 |

In the fifth example, product 2267 appears in the input and at rank two. Hiding it moves product 5723 into the first five places. This changes the displayed result without changing the score. Across the [test split](dataset.md#local-files), 1,959 targets already occur in the input. Hiding seen items makes those targets ineligible.

All five prefix–target pairs occur in the test export. Four also occur in training. Example 4 is the exception. The training set contains no exact match for its two-item prefix and target. These five cases illustrate interface behavior. [Aggregate metrics](../results/README.md) come from separate thesis experiments.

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

## CPU inference

The original demo encodes the catalog on every request. For a fixed model and catalog, the image and text encoding is identical across sessions. The [optional CPU wrapper](../experiments/cached.py) computes that table once. The session representation, price adjustment, ranking and repeat filter still use each new input.

| CPU top 10, batch size 1 | Median | 95th percentile |
| --- | ---: | ---: |
| Original demo | 1,891.1 ms | 3,001.1 ms |
| Reuse catalog features | 12.4 ms | 46.7 ms |

The [benchmark](../experiments/latency.py) ran in one shared Linux environment on an AMD EPYC 9V74 with three PyTorch threads. After five warm-up calls per path, it timed six passes through the five examples, alternating the execution order each pass. Each of the 30 calls per path included ranking all 8,844 products and returning ten IDs and scores. All lists matched the recorded top ten.

On the full test split, all **104,438,796** CPU scores matched exactly between the two paths (11,809 examples × 8,844 products, batch size 256). The aggregate rank counts also matched.

The timings exclude model loading, the one-time **2.96 s** catalog computation, network traffic and UI rendering. The combined process peaked at 739 MiB of resident memory. [Individual measurements](../results/checks/latency.json) describe this run only. The original Streamlit app still uses its existing scoring path.

With the [local assets](#local-assets), reuse one instance across requests. Rebuild it whenever the weights, features or catalog change. It supports the baseline CPU demo with both modalities present.

```python
from experiments.cached import CachedDemo
from grocery.inference import load_demo, recommend

ranker = CachedDemo(load_demo())
print(recommend(ranker, [4945, 5109], k=5))
print(recommend(ranker, [2267], k=5, hide_seen=True))
```

### Reproduce the checks

Follow the [CPU setup](../results/checks/README.md#repeat-the-inference-pass-with-local-assets) including the test split and input digest check. The verification pass compares the two full score matrices in each batch with zero tolerance. The final command checks the aggregate ranks against the original inference pass.

```bash
python -m experiments.explorer --check
python -m experiments.latency
python -m experiments.compare --verify-cache > /tmp/grocery-verified.csv
diff -u results/checks/rank_counts.csv /tmp/grocery-verified.csv
```

## Verification

I checked the session explorer at 375 and 1,180 pixels wide. At each width, all 3,504 combinations of session, cutoff and repeat policy matched their recorded lists after filtering. The [public checks](../tests/test_explorer.py) verify the available sessions, labels, backfill candidates, timing summaries and agreement with the original examples.

The original replay was checked for all 30 combinations of five sessions, three cutoffs and two filtering policies. With the private CPU checkpoint, the five full and filtered rankings agreed with the recordings. The storefront checks covered nine initial cards, a change from five to three recommendations, switching the seen-item filter, clearing the session and adding a product.

For a walkthrough or an access request, [email me](mailto:chuhoalac@gmail.com?subject=Grocery%20recommendation%20project) with your intended use. Availability depends on redistribution permissions.
