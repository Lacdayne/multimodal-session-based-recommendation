# Streamlit prototype and verification

[Overview](../README.md) · [Model](methodology.md) · [Results](../results/README.md)

[Streamlit source](../app.py) · [Inference code](../predict.py) · [Public tests](../tests/) · [Five real rankings](../demo_assets/README.md)

The prototype connects a product catalog to a PyTorch ranking model. Opening a product provides a one-item context when the session is empty. Adding products extends the session. The interface supports 3–10 recommendations and can exclude items already in the session.

## What the interface shows

The catalog uses local images and metadata. The recommender maps product identifiers to internal IDs, scores candidates using the session, removes seen items when requested and maps the highest-ranked results back to product cards.

The app hides seen products by default. Users can turn that filter off to include repeat items. This matters for groceries, where the same product can recur in a sequence.

The percentage displayed on each card blends rank with rescaled scores within the returned list. It changes with the list and should not be interpreted as purchase probability, calibrated confidence or cosine similarity.

## Local verification

| Check | Observed result |
| --- | --- |
| Catalog alignment | 8,844 metadata rows and two inverse ID maps. All 8,844 corresponding JPEGs decoded at or above 32 × 32 pixels. |
| Feature inputs | Four finite float32 matrices, each 8,844 × 128. |
| Checkpoint | All 119 state entries matched the loaded tensors. No missing or unexpected keys. |
| Inference | All five built-in sessions returned five distinct, score-ordered candidates with finite scores and no seen items. Empty input returned an empty list. |
| Interface | Loaded nine product cards from the catalog and one- and two-item cases, switched from five to three results, cleared the session, opened a product and added it. |
| Browser | Chromium loaded all nine catalog images and displayed ranks 1–5 after loading a session. |

The five built-in cases are selected examples for exercising the interface. They do not measure ranking quality. The [historical metrics](../results/README.md) come from separate research runs.

### Environment

The CPU check ran in an isolated Linux environment with Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 1.26.4, SciPy 1.13.1, pandas 2.2.3, Pillow 11.3.0 and Streamlit 1.50.0. Dependency checks passed. A second environment with PyTorch 2.2.2+cpu and Streamlit 1.68.0 returned the same Top-5 IDs on all five cases. Streamlit warned about the older `use_container_width` argument.

### Scope

The prototype uses the default baseline interface, which expects seven model outputs. The late-fusion training path returns nine. Matching checkpoint keys establishes loading compatibility only. The exact training run that produced these weights is unverified.

## Local runtime

The original files are published for review. Importing `predict.py` immediately loads the model and assets. A public checkout can run the [independent checks](../README.md) but cannot launch the full UI. The original local environment also needs the following files.

| Path from project root | Purpose |
| --- | --- |
| `model.py` | The matching local model class and distance function |
| [`datasets/Amazon_Grocery_Custom/`](../datasets/README.md) | Training tuple and four precomputed feature matrices |
| [`models/best_model_gorcery.pth`](../models/README.md) | The original trained weights and their recorded checksum |
| [`demo_assets/`](../demo_assets/README.md) | Catalog CSV and the two product ID maps |
| `images_grocery/` | Product photos for the UI |

With these trusted assets and [dependencies](../requirements.txt) in place, start from the project root with the default fusion setting and run `python -m streamlit run app.py --server.address 127.0.0.1`. The app displays local product text as HTML. Only use trusted local files. The prototype is intended for local demonstration.
