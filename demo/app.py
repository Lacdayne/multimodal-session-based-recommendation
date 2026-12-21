"""Local storefront. Run from the project root with python -m streamlit run demo/app.py."""

import json
import os
from pathlib import Path
import random

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

from grocery.data.batches import DATA, ROOT, read_split
from grocery.inference import DEMO_WEIGHTS, load_demo, load_selected, recommend

ASSETS = ROOT / "demo_assets"
IMAGES = ROOT / "images_grocery"
REPLAY = Path(__file__).with_name("index.html")
st.set_page_config(page_title="Amazon Grocery | Next-item ranking", layout="wide")


def examples():
    """Use the same five prefixes and targets as the portable replay."""
    html = REPLAY.read_text(encoding="utf-8")
    block = html.split('<script id="recordings" type="application/json">', 1)[1]
    return json.loads(block.split("</script>", 1)[0])["cases"]


@st.cache_resource
def load_store(checkpoint):
    if checkpoint:
        catalog = read_split(DATA / "train.txt").catalog
        model = load_selected(checkpoint, catalog)
    else:
        model = load_demo()
    rows = pd.read_csv(ASSETS / "demo_meta.csv", dtype={"asin": str}).set_index("item_id").sort_index()
    if rows.index.tolist() != list(range(1, model.n_node + 1)) or not rows.asin.is_unique:
        raise ValueError("Expected one metadata record for each product ID")
    if rows.price_level.tolist() != model.price_list[1:].tolist():
        raise ValueError("Price levels disagree with the model catalog")
    if rows.cate_id.tolist() != model.category_list[1:].tolist():
        raise ValueError("Category IDs disagree with the model catalog")
    return model, rows


def product_title(row):
    for key in ("title_clean", "title", "text"):
        if pd.notna(row.get(key)) and str(row[key]).strip():
            return str(row[key]).strip().removesuffix('" />')[:120]
    return str(row.asin)


def photo(asin, size):
    if not asin.isalnum():
        return None
    for suffix in (".jpg", ".png", ".jpeg", ".webp"):
        path = IMAGES / (asin + suffix)
        if path.is_file():
            with Image.open(path) as image:
                return ImageOps.pad(image.convert("RGB"), (size, size), color="white")
    return None


def choose(item_id):
    st.session_state.selected = item_id


def add(item_id):
    choose(item_id)
    st.session_state.prefix.append(item_id)
    st.session_state.target = None


def show_product(item_id, key, rank=None, score=None):
    row = products.loc[item_id]
    with st.container(border=True):
        if rank is not None:
            st.markdown(f"**Rank {rank}** · #{item_id}")
        image = photo(row.asin, 200)
        if image:
            st.image(image, width="stretch")
        st.write(product_title(row)[:62])
        st.caption(f"${row.price_raw:.2f}")
        if score is not None:
            st.caption(f"Raw score {score:.4f}")
        left, right = st.columns(2)
        left.button("View", key=f"{key}_view_{item_id}", on_click=choose, args=(item_id,), width="stretch")
        right.button("Add", key=f"{key}_add_{item_id}", on_click=add, args=(item_id,), width="stretch")


st.title("What comes next in the basket?")
checkpoint = os.environ.get("GROCERY_CHECKPOINT")
if not DEMO_WEIGHTS.exists() and not checkpoint:
    st.info("Recorded sessions · The local weights are absent. These five rankings were saved in advance.")
    st.components.v1.html(REPLAY.read_text(encoding="utf-8"), height=840, scrolling=True)
    st.stop()

try:
    ranker, products = load_store(checkpoint)
except (FileNotFoundError, ValueError, RuntimeError) as error:
    st.error(f"Cannot load the local Grocery assets. {error}")
    st.stop()

st.caption(f"Live inference · {ranker.fusion_mode} fusion setting · {len(products):,} products")
state = st.session_state
state.setdefault("prefix", [])
state.setdefault("selected", None)
state.setdefault("target", None)
state.setdefault("seed", 42)
cases = examples()

with st.sidebar:
    st.header("Ranking")
    hide_seen = st.checkbox("Hide previously seen items", value=False)
    k = st.slider("Recommendations", 3, 10, 5)
    if hide_seen:
        st.caption("Seen items are hidden after scoring. The evaluation keeps them.")
    else:
        st.caption("Full catalog, including repeat purchases. This matches evaluation.")
    st.subheader("Recorded examples")
    example = st.selectbox("Example", range(len(cases)), format_func=lambda i: cases[i]["name"])
    if st.button("Load session"):
        case = cases[example]
        state.prefix = case["prefix"].copy()
        state.selected = state.prefix[-1]
        state.target = case["target"]
    if st.button("Clear session"):
        state.prefix, state.selected, state.target = [], None, None
    st.subheader("Catalog")
    count = st.slider("Products on display", 6, 18, 9)
    if st.button("Refresh catalog"):
        state.seed = random.randrange(10_000)

if state.selected is not None:
    selected = products.loc[state.selected]
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Product details")
        image = photo(selected.asin, 270)
        if image:
            st.image(image, width=230)
        st.write(product_title(selected))
        st.caption(f"${selected.price_raw:.2f}")
        st.button("Add to session", on_click=add, args=(state.selected,))
    with right:
        st.subheader("Session history")
        if state.prefix:
            for position, item in enumerate(state.prefix, 1):
                st.write(f"{position}. {product_title(products.loc[item])}")
        else:
            st.write("Previewing the selected product as a one-item session.")
    prefix = state.prefix or [state.selected]
    recommendations = recommend(ranker, prefix, k=k, hide_seen=hide_seen)
    st.subheader("Ranked products")
    st.caption("Higher scores rank first. These values are model outputs in this session.")
    if state.target is not None:
        ids = [item for item, _ in recommendations]
        outcome = f"Rank {ids.index(state.target) + 1}" if state.target in ids else f"Outside the top {k}"
        st.write(f"Held-out product #{state.target} · {product_title(products.loc[state.target])} · {outcome}")
    columns = st.columns(3)
    for i, (item, score) in enumerate(recommendations):
        with columns[i % 3]:
            show_product(item, "rank", i + 1, score)
else:
    st.write("View a product to preview its recommendations, add products to build a session or load an example.")

st.subheader("Explore the catalog")
columns = st.columns(3)
for i, item in enumerate(products.sample(n=min(count, len(products)), random_state=state.seed).index):
    with columns[i % 3]:
        show_product(item, "catalog")
