"""From dated reviews to a prefix, target and aligned feature sequences."""

from collections import Counter

import pandas as pd
from tqdm import tqdm

from .catalog import parse_gz_json


def read_interactions(REVIEW_PATH, meta_keep):
    """Read only events with a known product, reviewer and timestamp."""
    #Đọc review Grocery và chỉ giữ các interaction có item hợp lệ
    valid_asins_stage1 = set(meta_keep["asin"].tolist())

    review_rows = []

    for x in tqdm(parse_gz_json(REVIEW_PATH)):
        asin = x.get("asin")
        reviewer = x.get("reviewerID")
        ts = x.get("unixReviewTime")

        if asin not in valid_asins_stage1:
            continue
        if reviewer is None or ts is None:
            continue

        review_rows.append({
            "reviewerID": reviewer,
            "asin": asin,
            "unixReviewTime": int(ts)
        })

    reviews_df = pd.DataFrame(review_rows)
    return reviews_df


def group_reviews(reviews_df):
    """Group each reviewer by day and retain sequences with at least two events."""
    #Session hóa theo 1 ngày
    reviews_df["date"] = pd.to_datetime(reviews_df["unixReviewTime"], unit="s").dt.date
    reviews_df = reviews_df.sort_values(["reviewerID", "unixReviewTime"]).reset_index(drop=True)

    reviews_df["session_id"] = (
        reviews_df["reviewerID"].astype(str) + "_" + reviews_df["date"].astype(str)
    )

    sessions = reviews_df.groupby("session_id").agg({
        "asin": list,
        "unixReviewTime": "max",
        "reviewerID": "first",
        "date": "first"
    }).reset_index()

    sessions["session_len"] = sessions["asin"].map(len)

    #Bỏ session dài 1
    sessions = sessions[sessions["session_len"] >= 2].copy()
    sessions = sessions.reset_index(drop=True)
    return sessions


def iterative_kcore_filter(session_df, min_item_freq=5, min_session_len=2, max_iter=10):
    cur = session_df.copy()

    for it in range(max_iter):
        item_counter = Counter()
        for seq in cur["asin"]:
            item_counter.update(seq)

        before_sessions = len(cur)
        before_items = len(set([i for seq in cur["asin"] for i in seq]))

        cur["asin"] = cur["asin"].apply(
            lambda seq: [x for x in seq if item_counter[x] >= min_item_freq]
        )
        cur["session_len"] = cur["asin"].map(len)
        cur = cur[cur["session_len"] >= min_session_len].copy().reset_index(drop=True)

        after_items = len(set([i for seq in cur["asin"] for i in seq]))
        after_sessions = len(cur)

        print(f"Iter {it+1}: sessions {before_sessions} -> {after_sessions}, items {before_items} -> {after_items}")

        if before_sessions == after_sessions and before_items == after_items:
            break

    return cur


def chronological_split(sessions):
    """Split sessions by their last recorded event before removing unseen items."""
    #Chia train/val/test theo thời gian 7:2:1
    sessions = sessions.sort_values("unixReviewTime").reset_index(drop=True)

    n = len(sessions)
    train_end = int(n * 0.7)
    val_end = int(n * 0.9)

    train_sessions = sessions.iloc[:train_end].copy().reset_index(drop=True)
    val_sessions   = sessions.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_sessions  = sessions.iloc[val_end:].copy().reset_index(drop=True)
    return train_sessions, val_sessions, test_sessions


def remove_oov_items(session_df, known_items, min_session_len=2):
    df = session_df.copy()
    df["asin"] = df["asin"].apply(lambda seq: [x for x in seq if x in known_items])
    df["session_len"] = df["asin"].map(len)
    df = df[df["session_len"] >= min_session_len].copy().reset_index(drop=True)
    return df


def map_sessions_to_ids(session_df, item2id):
    rows = []
    for _, r in tqdm(session_df.iterrows(), total=len(session_df)):
        seq = [item2id[x] for x in r["asin"] if x in item2id]
        if len(seq) < 2:
            continue
        rows.append({
            "session_id": r["session_id"],
            "item_seq": seq,
            "session_len": len(seq),
            "unixReviewTime": int(r["unixReviewTime"])
        })
    return pd.DataFrame(rows)


def build_examples(session_df):
    out = []
    for _, r in tqdm(session_df.iterrows(), total=len(session_df)):
        seq = r["item_seq"]
        if len(seq) < 2:
            continue
        out.append({
            "session_id": r["session_id"],
            "input_seq": seq[:-1],
            "target": seq[-1],
            "input_len": len(seq) - 1,
            "unixReviewTime": r["unixReviewTime"]
        })
    return pd.DataFrame(out)


def filter_examples_by_usable_items(df, usable_item_ids):
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        input_seq = [x for x in r["input_seq"] if x in usable_item_ids]
        target = r["target"]

        if target not in usable_item_ids:
            continue
        if len(input_seq) < 1:
            continue

        rows.append({
            "session_id": r["session_id"],
            "input_seq": input_seq,
            "target": target,
            "input_len": len(input_seq),
            "unixReviewTime": r["unixReviewTime"]
        })
    return pd.DataFrame(rows)


def remap_examples(df, oldid_to_asin, new_item2id):
    rows = []
    for _, r in tqdm(df.iterrows(), total=len(df)):
        new_input = []
        ok = True

        for old_id in r["input_seq"]:
            asin = oldid_to_asin.get(old_id)
            if asin is None or asin not in new_item2id:
                ok = False
                break
            new_input.append(new_item2id[asin])

        target_asin = oldid_to_asin.get(r["target"])
        if target_asin is None or target_asin not in new_item2id:
            continue

        new_target = new_item2id[target_asin]

        if not ok or len(new_input) < 1:
            continue

        rows.append({
            "session_id": r["session_id"],
            "input_seq": new_input,
            "target": new_target,
            "input_len": len(new_input),
            "unixReviewTime": r["unixReviewTime"]
        })

    return pd.DataFrame(rows)


def convert_examples_to_model_tuple(df, itemid_to_price, itemid_to_cate, price_list, cate_list):
    id_seq = []
    price_seq = []
    cate_seq = []
    targets = []

    for _, r in df.iterrows():
        seq = list(r["input_seq"])
        tgt = int(r["target"])

        # đảm bảo target có trong entity map
        if tgt not in itemid_to_price or tgt not in itemid_to_cate:
            continue

        seq_price = []
        seq_cate = []
        ok = True

        for iid in seq:
            iid = int(iid)
            if iid not in itemid_to_price or iid not in itemid_to_cate:
                ok = False
                break
            seq_price.append(int(itemid_to_price[iid]))
            seq_cate.append(int(itemid_to_cate[iid]))

        if not ok or len(seq) == 0:
            continue

        id_seq.append([int(x) for x in seq])
        price_seq.append(seq_price)
        cate_seq.append(seq_cate)
        targets.append(tgt)

    return (id_seq, price_seq, cate_seq, price_list, cate_list, targets)
