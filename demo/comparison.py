"""Explore published ranks, then optionally compare two rankers on a local session."""

import streamlit as st

from experiments.basket import Basket, read_basket
from experiments.report import CHECKS, ROOT, scores, verify_inputs

GROUPS = {
    "All test sessions": ("all", "Every test row has the same weight."),
    "One observed product": ("single", "The prefix has exactly one item."),
    "Two or more observed products": ("multiple", "The prefix has at least two items."),
    "Exact training match": ("matched", "The full ordered prefix and target occurred together in training."),
    "No exact training match": ("unmatched", "This prefix and target never occurred together in training."),
    "Pair seen in training": ("known_pair", "At least one input item occurred with the target in training."),
    "No pair seen in training": ("no_pair", "No input product occurred with the target in any training session."),
    "Each distinct pattern once": ("distinct", "Repeated copies of an ordered prefix and target count once."),
}


def at_cutoff(row, k):
    """Keep every miss in the denominator, including hits below the new cutoff."""
    return scores([*row[:k], sum(row[k:])])


@st.cache_resource
def local_models():
    # The resource belongs to one verified, fixed set of weights and catalog files.
    try:
        verify_inputs()
    except SystemExit as error:
        raise ValueError(str(error)) from error
    from experiments.cached import CachedDemo
    from grocery.data.batches import DATA, read_split
    from grocery.inference import load_demo

    return CachedDemo(load_demo()), Basket(read_split(DATA / "train.txt"))


def live_comparison(k):
    from grocery.inference import recommend

    demo, basket = local_models()
    st.subheader("Score a new session")
    st.caption(f"Local CPU inference · {demo.n_node:,} candidates · repeated items allowed")
    with st.form("session"):
        raw = st.text_input("Product IDs in order, separated by spaces", "4945 5109", max_chars=160)
        st.form_submit_button("Compare rankings")
    try:
        prefix = [int(x) for x in raw.split()]
    except ValueError:
        prefix = []
    if not prefix or not all(1 <= i <= demo.n_node for i in prefix):
        st.warning(f"Enter one or more product IDs from 1 to {demo.n_node}.")
        return
    predicted = recommend(demo, prefix, k=k)
    counts = basket.recommend(prefix)
    st.table([{"Rank": i, "Frozen demo": f"#{item}", "Basket rule": f"#{counts[i - 1]}"}
              for i, (item, _) in enumerate(predicted, 1)])
    st.caption("These are product IDs. A new input has no known target, so it cannot change the test results.")


def main():
    st.set_page_config(page_title="Grocery ranking comparison")
    st.title("How many recommendations fit?")
    st.write("Compare the frozen Grocery demo with a rule that counts products seen together in training.")
    bins, both = read_basket()
    label = st.selectbox("Evaluation group", list(GROUPS))
    group, note = GROUPS[label]
    k = st.slider("Recommendation slots", 1, 10, 3)
    n = sum(bins[group, "demo"])
    st.caption(f"{n:,} examples · {note}")
    columns = st.columns(2)
    results = {}
    for col, method, title in zip(columns, ("demo", "basket"), ("Frozen demo", "Basket co-occurrence")):
        hits, hit, mrr, ndcg = at_cutoff(bins[group, method], k)
        results[method] = hits
        with col:
            st.metric(f"{title} · Hit@{k}", f"{hit:.2%}")
            st.write(f"**{hits:,}** hits")
            st.caption(f"MRR@{k} {mrr:.2%} · nDCG@{k} {ndcg:.2%}")
    diff = results["demo"] - results["basket"]
    if diff:
        leader = "Frozen demo" if diff > 0 else "Basket co-occurrence"
        st.info(f"{leader} finds {abs(diff):,} more {'target' if abs(diff) == 1 else 'targets'} in the top {k}.")
    else:
        st.info("The two methods have the same hit count.")
    if k == 10:
        joint = both[group]
        st.write(f"Both methods hit in {joint:,} cases. The demo alone hits in "
                 f"{results['demo']-joint:,} and the basket rule alone in {results['basket']-joint:,}.")
    with st.expander("How to read the comparison"):
        st.write("Hit counts a target anywhere in the list. MRR gives more credit to high ranks. "
                 "nDCG discounts lower positions logarithmically. All three include misses.")
        st.write("Try three slots, then ten. Switch to distinct patterns to see how repeats affect the result. "
                 "These are exploratory measurements from saved test ranks. The thesis used a different run.")
    st.divider()
    files = [ROOT / entry.split("  ", 1)[1]
             for entry in (CHECKS / "inputs.sha256").read_text().splitlines()]
    if all(f.is_file() for f in files):
        if st.checkbox("Enable inference with my trusted local files"):
            try:
                live_comparison(k)
            except (FileNotFoundError, ValueError, RuntimeError) as error:
                st.error(f"Local inference unavailable. {error}")
    else:
        st.caption("Public mode uses aggregate rank counts. See docs/demo.md for optional local CPU inference.")


if __name__ == "__main__":
    main()
