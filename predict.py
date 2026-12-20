import os
import json
import pickle
import numpy as np
import pandas as pd
import torch

from model import Beyond, wasserstein_distance_matmul

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "best_model_gorcery.pth")

DATASET_DIR = os.path.join(ROOT, "datasets", "Amazon_Grocery_Custom")
DEMO_DIR = os.path.join(ROOT, "demo_assets")

TRAIN_PATH = os.path.join(DATASET_DIR, "train.txt")
TEST_PATH = os.path.join(DATASET_DIR, "test.txt")

META_PATH = os.path.join(DEMO_DIR, "demo_meta.csv")
ITEM2ID_PATH = os.path.join(DEMO_DIR, "demo_item2id.json")
ID2ITEM_PATH = os.path.join(DEMO_DIR, "demo_id2item.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_demo_resources():
    meta = pd.read_csv(META_PATH, dtype={"asin": str})
    with open(ITEM2ID_PATH, "r", encoding="utf-8") as f:
        item2id = {str(k): int(v) for k, v in json.load(f).items()}
    with open(ID2ITEM_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
        id2item = {int(k): str(v) for k, v in raw.items()}
    return meta, item2id, id2item


def infer_from_train():
    with open(TRAIN_PATH, "rb") as f:
        train_tuple = pickle.load(f)
    train_id_seq, train_price_seq, train_cate_seq, train_price_list, train_cate_list, train_targets = train_tuple

    n_node = len(train_price_list) - 1
    n_price = len(train_price_list) - 1
    n_category = max(train_cate_list) + 1 if len(train_cate_list) > 0 else 0

    return {
        "train_tuple": train_tuple,
        "n_node": n_node,
        "n_price": n_price,
        "n_category": n_category,
        "price_list": train_price_list,
        "cate_list": train_cate_list,
    }


def load_model():
    cfg = infer_from_train()

    model = Beyond(
        price_list=cfg["price_list"],
        category_list=cfg["cate_list"],
        n_node=cfg["n_node"],
        n_price=cfg["n_price"],
        n_category=cfg["n_category"],
        lr=0.0005,
        layers=2,
        feature_num=4,
        l2=1e-5,
        lam=0.005,
        dataset="Amazon_Grocery_Custom",
        emb_size=64,
        img_emb_size=128,
        text_emb_size=128,
        feature_emb_size=128,
        batch_size=1,
        num_negatives=1,
        num_heads=2,
    )

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint, strict=False)
    model = model.to(DEVICE)
    model.eval()
    return model, cfg


META, ITEM2ID, ID2ITEM = load_demo_resources()
MODEL, CFG = load_model()


def get_row_by_asin(asin: str):
    rows = META[META["asin"].astype(str) == str(asin)]
    if len(rows) == 0:
        return None
    return rows.iloc[0]


def title_of_row(row):
    for c in ["title", "title_clean", "text"]:
        if c in row and pd.notna(row[c]):
            t = str(row[c]).strip()
            if t:
                return t[:120]
    return str(row["asin"])


def session_asins_to_ids(session_asins):
    session_ids = []
    for asin in session_asins:
        asin = str(asin)
        if asin in ITEM2ID:
            session_ids.append(int(ITEM2ID[asin]))
    return session_ids


def score_items_from_session(session_ids, filter_seen=True):
    if len(session_ids) == 0:
        return np.array([])

    price_list = CFG["price_list"]
    cate_list = CFG["cate_list"]

    session_item = torch.LongTensor([session_ids]).to(DEVICE)
    sess_price = torch.LongTensor([[int(price_list[i]) for i in session_ids]]).to(DEVICE)
    sess_category = torch.LongTensor([[int(cate_list[i]) for i in session_ids]]).to(DEVICE)
    session_len = torch.LongTensor([[len(session_ids)]]).to(DEVICE)
    reversed_sess_item = torch.flip(session_item, dims=[1]).to(DEVICE)
    mask = torch.ones_like(session_item).to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(
            session_item,
            sess_price,
            sess_category,
            session_len,
            reversed_sess_item,
            mask,
        )

        item_emb, price_mean_emb, price_cov_emb, sess_emb, sess_price_mean, sess_price_cov, _ = outputs

        scores_interest = torch.mm(sess_emb, item_emb.t())

        elu_activation = torch.nn.ELU()
        price_cov_emb = elu_activation(price_cov_emb) + 1
        sess_price_cov = elu_activation(sess_price_cov) + 1

        scores_price = wasserstein_distance_matmul(
            sess_price_mean,
            sess_price_cov,
            price_mean_emb,
            price_cov_emb,
        )

        if scores_price.size(1) == scores_interest.size(1) + 1:
            scores_price = scores_price[:, 1:]
        elif scores_interest.size(1) == scores_price.size(1) + 1:
            scores_interest = scores_interest[:, 1:]
        elif scores_price.size(1) != scores_interest.size(1):
            min_dim = min(scores_price.size(1), scores_interest.size(1))
            scores_price = scores_price[:, :min_dim]
            scores_interest = scores_interest[:, :min_dim]

        scores = scores_interest + scores_interest * scores_price

    scores = scores.squeeze().detach().cpu().numpy()

    if filter_seen:
        for iid in session_ids:
            idx = iid - 1
            if 0 <= idx < len(scores):
                scores[idx] = -1e9

    return scores


def predict_topk_from_session(session_ids, topk=10, filter_seen=True):
    if len(session_ids) == 0:
        return []

    scores = score_items_from_session(session_ids, filter_seen=filter_seen)
    top_items_zero_based = np.argsort(-scores)[:topk]
    return [int(i) + 1 for i in top_items_zero_based]


def normalize_topk_scores(top_scores):
    arr = np.asarray(top_scores, dtype=np.float32)
    if arr.size == 0:
        return []
    if arr.size == 1:
        return [100.0]

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return [0.0 for _ in arr]

    valid_values = arr[finite_mask]
    fallback = float(valid_values.min())
    safe = np.where(finite_mask, arr, fallback)

    lo = float(safe.min())
    hi = float(safe.max())
    if abs(hi - lo) < 1e-12:
        return [100.0 for _ in safe]

    norm = (safe - lo) / (hi - lo) * 100.0
    return [float(round(v, 1)) for v in norm]


def recommend_from_asins(session_asins, topk=5, filter_seen=True):
    session_ids = session_asins_to_ids(session_asins)
    if len(session_ids) == 0:
        return []

    top_item_ids = predict_topk_from_session(session_ids, topk=topk, filter_seen=filter_seen)

    recs = []
    for iid in top_item_ids:
        if iid in ID2ITEM:
            asin = ID2ITEM[iid]
            row = get_row_by_asin(asin)
            if row is not None:
                recs.append(row)
    return recs


def recommend_with_scores_from_asins(session_asins, topk=5, filter_seen=True):
    session_ids = session_asins_to_ids(session_asins)
    if len(session_ids) == 0:
        return []

    scores = score_items_from_session(session_ids, filter_seen=filter_seen)
    if len(scores) == 0:
        return []

    top_items_zero_based = np.argsort(-scores)[:topk]
    top_scores = [float(scores[i]) for i in top_items_zero_based]
    match_pcts = normalize_topk_scores(top_scores)

    recs = []
    for rank, item_idx in enumerate(top_items_zero_based, start=1):
        iid = int(item_idx) + 1
        if iid in ID2ITEM:
            asin = ID2ITEM[iid]
            row = get_row_by_asin(asin)
            if row is not None:
                recs.append({
                    "rank": rank,
                    "asin": asin,
                    "row": row,
                    "score": float(scores[item_idx]),
                    "match_pct": match_pcts[rank - 1],
                })
    return recs