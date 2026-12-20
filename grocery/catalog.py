"""Catalog preparation and image checks from the Grocery notebook."""

import gzip
import json
import math
import os
import re

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_gz_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def clean_html_and_space(text):
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def join_if_list(x):
    if x is None:
        return ""
    if isinstance(x, list):
        vals = []
        for v in x:
            if v is None:
                continue
            if isinstance(v, list):
                vals.extend([str(i) for i in v if i is not None])
            else:
                vals.append(str(v))
        return " ".join(vals)
    return str(x)


def flatten_categories(cats):
    if cats is None:
        return ""
    if isinstance(cats, list):
        paths = []
        for c in cats:
            if isinstance(c, list):
                paths.append(" > ".join([str(i) for i in c if i is not None]))
            else:
                paths.append(str(c))
        return " ; ".join(paths)
    return str(cats)


def parse_price(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float)):
        return float(x) if float(x) > 0 else np.nan
    x = str(x).strip()
    x = x.replace("$", "").replace(",", "")
    try:
        v = float(x)
        return v if v > 0 else np.nan
    except:
        return np.nan


def pick_image_url(high_res, normal):
    # ưu tiên high-res
    if isinstance(high_res, list) and len(high_res) > 0:
        return high_res[0]
    if isinstance(high_res, str) and len(high_res.strip()) > 0:
        return high_res.strip()
    if isinstance(normal, list) and len(normal) > 0:
        return normal[0]
    if isinstance(normal, str) and len(normal.strip()) > 0:
        return normal.strip()
    return ""


def load_catalog(META_PATH):
    """Read gzipped product metadata and keep eligible products by ASIN."""
    meta_rows = []

    for x in tqdm(parse_gz_json(META_PATH)):
        meta_rows.append({
            "asin": x.get("asin"),
            "title": x.get("title"),
            "feature": x.get("feature"),
            "description": x.get("description"),
            "brand": x.get("brand"),
            "categories": x.get("categories"),
            "price": x.get("price"),
            "imageURLHighRes": x.get("imageURLHighRes"),
            "imageURL": x.get("imageURL"),
        })

    meta_df = pd.DataFrame(meta_rows)

    #Tạo text item và lọc metadata usable
    meta_df["title_clean"] = meta_df["title"].map(clean_html_and_space)
    meta_df["feature_clean"] = meta_df["feature"].map(join_if_list).map(clean_html_and_space)
    meta_df["desc_clean"] = meta_df["description"].map(join_if_list).map(clean_html_and_space)
    meta_df["brand_clean"] = meta_df["brand"].map(clean_html_and_space)
    meta_df["cat_clean"] = meta_df["categories"].map(flatten_categories).map(clean_html_and_space)

    meta_df["text"] = (
        meta_df["title_clean"].fillna("") + " " +
        meta_df["feature_clean"].fillna("") + " " +
        meta_df["desc_clean"].fillna("") + " " +
        meta_df["brand_clean"].fillna("") + " " +
        meta_df["cat_clean"].fillna("")
    ).str.strip()

    meta_df["price_raw"] = meta_df["price"].map(parse_price)
    meta_df["image_url"] = meta_df.apply(lambda r: pick_image_url(r["imageURLHighRes"], r["imageURL"]), axis=1)

    meta_df["text_valid"] = meta_df["text"].str.len() >= 10
    meta_df["price_valid"] = meta_df["price_raw"].notna()
    meta_df["image_valid"] = meta_df["image_url"].str.len() > 0

    meta_keep = meta_df[
        meta_df["asin"].notna() &
        meta_df["text_valid"] &
        meta_df["price_valid"] &
        meta_df["image_valid"]
    ].copy()

    meta_keep = meta_keep[["asin", "text", "price_raw", "image_url", "title_clean", "brand_clean", "cat_clean"]]
    meta_keep = meta_keep.drop_duplicates(subset=["asin"])
    return meta_keep


def normalize_prices(meta_final, train_items):
    """Compute log prices using the mean and deviation of the training catalog."""
    #Chuẩn hóa price theo train set
    meta_final_train = meta_final[meta_final["asin"].isin(train_items)].copy()

    meta_final["price_log"] = np.log1p(meta_final["price_raw"])

    train_price_mean = meta_final_train["price_raw"].map(lambda x: math.log1p(x)).mean()
    train_price_std  = meta_final_train["price_raw"].map(lambda x: math.log1p(x)).std()

    if train_price_std == 0 or pd.isna(train_price_std):
        train_price_std = 1.0

    meta_final["price_norm"] = (meta_final["price_log"] - train_price_mean) / train_price_std
    return meta_final


def verify_image_file(path, min_w=32, min_h=32):
    if not os.path.exists(path):
        return False, "not_found", None, None

    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size

        if w < min_w or h < min_h:
            return False, "too_small_dim", w, h

        return True, "ok", w, h

    except Exception as e:
        return False, str(e)[:120], None, None


def get_price_level(price, p_min, p_max, price_level_num=99):
    fenmu = p_max - p_min
    if pd.isna(price) or pd.isna(p_min) or pd.isna(p_max):
        return -1
    if fenmu == 0 or price == 0:
        return -1
    return int((price - p_min) / fenmu * price_level_num) + 1


def assign_price_levels(item_meta):
    """Encode category IDs and price levels, using 1 for invalid bins."""
    item_meta = item_meta.sort_values("item_id").reset_index(drop=True)

    # dùng cat_clean làm category gốc
    item_meta["cate_text"] = item_meta["cat_clean"].fillna("").astype(str).str.strip()

    # nếu category rỗng, gán UNKNOWN
    item_meta.loc[item_meta["cate_text"] == "", "cate_text"] = "UNKNOWN"

    unique_cates = sorted(item_meta["cate_text"].unique().tolist())
    cate2id = {c: i + 1 for i, c in enumerate(unique_cates)}   # 0 để padding / unknown nếu cần
    id2cate = {i: c for c, i in cate2id.items()}

    item_meta["cate_id"] = item_meta["cate_text"].map(cate2id).astype(int)

    PRICE_LEVEL_NUM = 99

    group_stats = item_meta.groupby("cate_id")["price_raw"].agg(["min", "max"]).reset_index()
    group_stats.columns = ["cate_id", "cate_price_min", "cate_price_max"]

    item_meta = item_meta.merge(group_stats, on="cate_id", how="left")

    item_meta["price_level"] = item_meta.apply(
        lambda r: get_price_level(r["price_raw"], r["cate_price_min"], r["cate_price_max"], PRICE_LEVEL_NUM),
        axis=1
    )

    item_meta.loc[item_meta["price_level"] == -1, "price_level"] = 1
    item_meta["price_level"] = item_meta["price_level"].astype(int)
    return item_meta
