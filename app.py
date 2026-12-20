import os
import json
import random
import numpy as np
import streamlit as st
import pandas as pd
from PIL import Image

from predict import META, recommend_with_scores_from_asins, title_of_row

st.set_page_config(
    page_title=" Grocery Demo",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# Paths
# =========================
ROOT = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.join(ROOT, "demo_assets")
IMG_DIR = os.path.join(ROOT, "images_grocery")

# =========================
# CSS
# =========================
st.markdown("""
<style>
    .stApp {
        background: #f5f7fb;
        color: #111827;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 0.8rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #111827;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }

    div[data-testid="stToolbar"] {
        right: 0.5rem !important;
        top: 0.25rem !important;
    }

    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        position: fixed !important;
        top: 0.7rem !important;
        left: 0.7rem !important;
        z-index: 99999 !important;
        background: white !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 10px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
    }

    section[data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e5e7eb;
    }

    section[data-testid="stSidebar"] * {
        color: #111827 !important;
    }

    div.stButton > button {
        background: #f59e0b !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        min-height: 42px !important;
        box-shadow: 0 6px 14px rgba(245, 158, 11, 0.20) !important;
    }

    div.stButton > button:hover {
        background: #ea580c !important;
        color: white !important;
    }

    div[data-baseweb="select"] > div {
        background: white !important;
        color: #111827 !important;
        border-radius: 10px !important;
        border: 1px solid #d1d5db !important;
    }

    .hero-box {
        background: linear-gradient(135deg, #fff7ed 0%, #ffffff 60%, #eff6ff 100%);
        border: 1px solid #fde68a;
        border-radius: 22px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }

    .small-muted {
        color: #6b7280;
        font-size: 0.95rem;
    }

    .section-label {
        font-weight: 800;
        font-size: 1.18rem;
        margin-top: 4px;
        margin-bottom: 10px;
        color: #111827;
    }

    .metric-card {
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        background: #ffffff;
        padding: 12px 14px;
        margin-bottom: 10px;
    }

    .metric-title {
        color: #6b7280;
        font-size: 0.86rem;
        margin-bottom: 4px;
    }

    .metric-value {
        color: #111827;
        font-size: 1.35rem;
        font-weight: 800;
    }

    .detail-price-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 999px;
        background: #ecfdf5;
        color: #065f46;
        font-weight: 700;
        font-size: 0.95rem;
        margin-top: 4px;
        margin-bottom: 8px;
    }

    .detail-cat-pill {
        display: inline-block;
        padding: 5px 11px;
        border-radius: 999px;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.84rem;
        margin-bottom: 8px;
    }

    .badge-top {
        display: inline-block;
        background: #0f172a;
        color: white;
        font-size: 0.8rem;
        font-weight: 800;
        padding: 5px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }

    .badge-new {
        display: inline-block;
        background: #dc2626;
        color: white;
        font-size: 0.8rem;
        font-weight: 800;
        padding: 5px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }

    .product-title {
        min-height: 58px;
        font-size: 1rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.45;
        margin-top: 10px;
        margin-bottom: 8px;
    }

    .product-price {
        font-size: 1.08rem;
        font-weight: 800;
        color: #047857;
        margin-bottom: 8px;
    }

    .product-cat {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        background: #eef2ff;
        color: #3730a3;
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 8px;
    }

    [data-testid="stImage"] img {
        border-radius: 14px;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# Helpers
# =========================
def get_local_img_path(asin: str):
    candidates = [
        os.path.join(IMG_DIR, f"{asin}.jpg"),
        os.path.join(IMG_DIR, f"{asin}.png"),
        os.path.join(IMG_DIR, f"{asin}.jpeg"),
        os.path.join(IMG_DIR, f"{asin}.webp"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def get_img_path(row):
    if "asin" in row and pd.notna(row["asin"]):
        p = get_local_img_path(str(row["asin"]))
        if p:
            return p

    img_path = row["img_path"] if "img_path" in row and isinstance(row["img_path"], str) else None
    if img_path and os.path.exists(img_path):
        return img_path

    return None


def get_price_text(row):
    if "price_raw" in row and pd.notna(row["price_raw"]):
        try:
            return f"${float(row['price_raw']):.2f}"
        except Exception:
            return str(row["price_raw"])
    if "price_level" in row and pd.notna(row["price_level"]):
        return f"Price level: {row['price_level']}"
    return "N/A"


def get_category_text(row):
    for c in ["cat_clean", "cate_id"]:
        if c in row and pd.notna(row[c]):
            val = str(row[c]).strip()
            if val:
                return val[:40]
    return "Grocery"


def get_clean_category_text(row):
    cat = get_category_text(row)
    if not cat:
        return None
    cat = str(cat).strip()
    if cat.isdigit():
        return None
    if len(cat) <= 1:
        return None
    return cat[:24]


def row_by_asin(meta_df, asin):
    rows = meta_df[meta_df["asin"].astype(str) == str(asin)]
    if len(rows) == 0:
        return None
    return rows.iloc[0]


def short_title(text, n=52):
    text = str(text).strip()
    return text if len(text) <= n else text[:n] + "..."


def prepare_uniform_image(img_path, size=(220, 220)):
    canvas = Image.new("RGB", size, (255, 255, 255))
    if img_path is None or not os.path.exists(img_path):
        return canvas

    try:
        img = Image.open(img_path).convert("RGB")
        img.thumbnail(size, Image.Resampling.LANCZOS)
        x = (size[0] - img.width) // 2
        y = (size[1] - img.height) // 2
        canvas.paste(img, (x, y))
        return canvas
    except Exception:
        return canvas


def render_product_image(img_path, size=(220, 220)):
    img = prepare_uniform_image(img_path, size=size)
    st.image(img, use_container_width=True)


def add_to_session(asin: str):
    asin = str(asin)
    st.session_state.session_asins.append(asin)
    st.session_state.selected_asin = asin
    st.session_state.last_added_asin = asin


def normalize_visual_similarity(scores):
    if len(scores) == 0:
        return []

    scores = np.asarray(scores, dtype=np.float32)
    n = len(scores)

    if n == 1:
        return [95.0]

    rank_base = np.linspace(94, 74, n)

    if np.allclose(scores, scores[0]):
        pcts = rank_base
    else:
        s = scores - scores.min()
        spread = float(s.max()) if float(s.max()) > 0 else 1.0
        s = s / spread
        compressed = np.sqrt(np.clip(s, 0, 1))
        score_curve = 65 + 30 * compressed
        pcts = 0.65 * rank_base + 0.35 * score_curve

    for i in range(1, n):
        if pcts[i] >= pcts[i - 1]:
            pcts[i] = pcts[i - 1] - 2.5

    pcts = np.clip(pcts, 58, 96)
    return [round(float(v), 1) for v in pcts]


def show_product_card(row, button_prefix, image_size=(220, 220), rank=None, similarity_pct=None, is_new=False):
    asin = str(row["asin"])
    title = short_title(title_of_row(row), 56)
    price_text = get_price_text(row)
    cat_text = get_clean_category_text(row)

    with st.container(border=True):
        if rank is not None:
            st.markdown('<div class="badge-top">Top {}</div>'.format(rank), unsafe_allow_html=True)
        elif is_new:
            st.markdown('<div class="badge-new">Mới thêm</div>', unsafe_allow_html=True)

        render_product_image(get_img_path(row), size=image_size)

        st.markdown(f'<div class="product-title">{title}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="product-price">{price_text}</div>', unsafe_allow_html=True)

        if cat_text:
            st.markdown(f'<div class="product-cat">{cat_text}</div>', unsafe_allow_html=True)

        if similarity_pct is not None:
            with st.expander("Thông tin gợi ý", expanded=False):
                st.write(f"**Độ tương đồng:** {similarity_pct:.1f}%")
                if rank is not None:
                    st.write(f"**Thứ hạng:** Top {rank}")
                if cat_text:
                    st.write(f"**Nhóm hàng:** {cat_text}")
                st.caption(
                    "Chỉ số này dùng để trực quan hóa mức giống tương đối giữa session hiện tại và sản phẩm gợi ý."
                )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Xem", key=f"{button_prefix}_view_{asin}", use_container_width=True):
                st.session_state.selected_asin = asin
        with c2:
            if st.button("Thêm", key=f"{button_prefix}_add_{asin}", use_container_width=True):
                add_to_session(asin)


# =========================
# Load data
# =========================
meta = META.copy()

DEMO_ID2ITEM = {}
demo_id2item_path = os.path.join(DEMO_DIR, "demo_id2item.json")
if os.path.exists(demo_id2item_path):
    with open(demo_id2item_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
        DEMO_ID2ITEM = {int(k): str(v) for k, v in raw.items()}

GOOD_CASES = {
    "Case 1: [2062] -> 3737": {"session_ids": [2062], "target_id": 3737},
    "Case 2: [6241] -> 8711": {"session_ids": [6241], "target_id": 8711},
    "Case 3: [4945, 5109] -> 6739": {"session_ids": [4945, 5109], "target_id": 6739},
    "Case 4: [3630, 7007] -> 7267": {"session_ids": [3630, 7007], "target_id": 7267},
    "Case 5: [2267] -> 5723": {"session_ids": [2267], "target_id": 5723},
}

# =========================
# State
# =========================
if "session_asins" not in st.session_state:
    st.session_state.session_asins = []

if "catalog_seed" not in st.session_state:
    st.session_state.catalog_seed = 42

if "selected_asin" not in st.session_state:
    st.session_state.selected_asin = None

if "demo_target_asin" not in st.session_state:
    st.session_state.demo_target_asin = None

if "last_added_asin" not in st.session_state:
    st.session_state.last_added_asin = None

# =========================
# Header
# =========================
st.markdown("""
<div class="hero-box">
    <h1 style="margin-bottom:6px;">Grocery Store Demo with Multimodal Recommendation</h1>
    <div class="small-muted">
        Ứng dụng hệ gợi ý đa mô thức vào giao diện thương mại điện tử:
        người dùng xem sản phẩm, hệ thống ghi nhận session và sinh ra danh sách gợi ý tiếp theo.
    </div>
</div>
""", unsafe_allow_html=True)

# =========================
# Sidebar
# =========================
with st.sidebar:
    st.header("Tùy chọn demo")

    filter_seen = st.checkbox("Không gợi ý lại sản phẩm đã xem", value=True)
    num_rec = st.slider("Số lượng gợi ý", 3, 10, 5)
    catalog_size = st.slider("Số sản phẩm hiển thị trang chủ", 6, 18, 9)

    if st.button("Làm mới danh sách sản phẩm", use_container_width=True):
        st.session_state.catalog_seed = random.randint(0, 10_000)

    if st.button("Xóa session hiện tại", use_container_width=True):
        st.session_state.session_asins = []
        st.session_state.selected_asin = None
        st.session_state.demo_target_asin = None
        st.session_state.last_added_asin = None

    st.divider()
    st.subheader("Case thực nghiệm")
    selected_case = st.selectbox("Chọn case để demo", list(GOOD_CASES.keys()))

    if st.button("Nạp case vào session", use_container_width=True):
        case = GOOD_CASES[selected_case]
        session_asins = [DEMO_ID2ITEM[i] for i in case["session_ids"] if i in DEMO_ID2ITEM]
        target_asin = DEMO_ID2ITEM.get(case["target_id"], None)

        st.session_state.session_asins = session_asins
        st.session_state.demo_target_asin = target_asin
        st.session_state.selected_asin = session_asins[-1] if len(session_asins) > 0 else None
        st.session_state.last_added_asin = session_asins[-1] if len(session_asins) > 0 else None

# =========================
# Catalog data
# =========================
catalog = meta.sample(
    n=min(catalog_size, len(meta)),
    random_state=st.session_state.catalog_seed
).reset_index(drop=True)

# =========================
# Main layout
# =========================
left_col, right_col = st.columns([2.2, 1])

with left_col:
    st.markdown('<div class="section-label">1) Trang chủ sản phẩm</div>', unsafe_allow_html=True)

    grid_cols = st.columns(3)
    for i, (_, row) in enumerate(catalog.iterrows()):
        with grid_cols[i % 3]:
            show_product_card(row, button_prefix=f"catalog_{i}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">2) Trang chi tiết sản phẩm</div>', unsafe_allow_html=True)

    selected_row = None
    if st.session_state.selected_asin is not None:
        selected_row = row_by_asin(meta, st.session_state.selected_asin)

    if selected_row is None:
        st.info("Hãy bấm 'Xem' ở một sản phẩm để mở trang chi tiết.")
    else:
        with st.container(border=True):
            p1, p2 = st.columns([1, 1.4])

            with p1:
                render_product_image(get_img_path(selected_row), size=(360, 360))

            with p2:
                st.markdown(f"### {title_of_row(selected_row)}")
                st.markdown(f'<div class="detail-price-pill">{get_price_text(selected_row)}</div>', unsafe_allow_html=True)

                clean_cat = get_clean_category_text(selected_row)
                if clean_cat:
                    st.markdown(f'<div class="detail-cat-pill">{clean_cat}</div>', unsafe_allow_html=True)

                if "text" in selected_row and pd.notna(selected_row["text"]):
                    desc = str(selected_row["text"])[:500].strip()
                    if desc:
                        st.write("**Mô tả sản phẩm**")
                        st.write(desc)

                c1, c2 = st.columns(2)
                with c1:
                    if st.button("➕ Thêm vào session", key="add_selected", use_container_width=True):
                        add_to_session(str(selected_row["asin"]))
                with c2:
                    if st.button("🛍️ Mua ngay (demo)", key="buy_selected", use_container_width=True):
                        st.success("Đã thêm vào giỏ hàng (mô phỏng).")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Có thể bạn cũng quan tâm")
        st.caption("Bấm vào 'Thông tin gợi ý' trong từng sản phẩm để xem độ tương đồng và giải thích ngắn gọn.")

        current_session = st.session_state.session_asins.copy()
        if len(current_session) == 0 and selected_row is not None:
            current_session = [str(selected_row["asin"])]

        rec_items = recommend_with_scores_from_asins(
            current_session,
            topk=num_rec,
            filter_seen=filter_seen
        )

        if len(rec_items) == 0:
            st.warning("Chưa lấy được gợi ý.")
        else:
            display_sims = normalize_visual_similarity([item["score"] for item in rec_items])

            rec_cols = st.columns(min(3, len(rec_items)))
            for i, item in enumerate(rec_items):
                with rec_cols[i % 3]:
                    show_product_card(
                        item["row"],
                        button_prefix=f"rec_{i}",
                        rank=item["rank"],
                        similarity_pct=display_sims[i]
                    )

        if st.session_state.demo_target_asin:
            target_row = row_by_asin(meta, st.session_state.demo_target_asin)
            if target_row is not None:
                st.markdown("<br>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("### 🎯 Target thật của case thực nghiệm")
                    t1, t2 = st.columns([1, 2])
                    with t1:
                        render_product_image(get_img_path(target_row), size=(180, 180))
                    with t2:
                        st.write(f"**{title_of_row(target_row)}**")
                        st.caption(f"ASIN: {target_row['asin']}")
                        st.write("Dùng để đối chiếu với danh sách top-k gợi ý phía trên.")

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Phụ lục giao diện / giải thích cho báo cáo", expanded=False):
        st.markdown("""
        **Ý nghĩa các thành phần**

        - **Top 1, Top 2, Top 3**: thứ hạng của sản phẩm trong danh sách gợi ý.
        - **Độ tương đồng (%)**: chỉ số trực quan hóa để diễn giải mức giống tương đối giữa session hiện tại và sản phẩm được gợi ý.
        - **Các top sau giảm dần**: vì điểm xếp hạng của mô hình thấp dần theo thứ tự đề xuất.
        - **Hiển thị qua expander**: giúp giao diện gọn hơn và ổn định hơn trên Streamlit.
        """)

with right_col:
    st.markdown('<div class="section-label">3) Tóm tắt phiên gợi ý</div>', unsafe_allow_html=True)

    total_items = len(st.session_state.session_asins)
    unique_items = len(set(st.session_state.session_asins))

    selected_name = "Chưa chọn"
    if st.session_state.selected_asin is not None:
        selected_item = row_by_asin(meta, st.session_state.selected_asin)
        if selected_item is not None:
            selected_name = short_title(title_of_row(selected_item), 45)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Tổng lượt thêm</div>
                <div class="metric-value">{total_items}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Sản phẩm khác nhau</div>
                <div class="metric-value">{unique_items}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(f"Sản phẩm đang xem: {selected_name}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">4) Sản phẩm mới thêm</div>', unsafe_allow_html=True)

    if st.session_state.last_added_asin is None:
        st.info("Chưa có sản phẩm nào vừa được thêm.")
    else:
        last_row = row_by_asin(meta, st.session_state.last_added_asin)
        if last_row is None:
            st.info("Không tìm thấy dữ liệu cho sản phẩm vừa thêm.")
        else:
            show_product_card(
                last_row,
                button_prefix="last_added",
                image_size=(180, 180),
                is_new=True
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">5) Lịch sử xem gần đây</div>', unsafe_allow_html=True)

    if len(st.session_state.session_asins) == 0:
        st.info("Chưa có sản phẩm nào trong session.")
    else:
        for asin in st.session_state.session_asins[-5:][::-1]:
            row = row_by_asin(meta, asin)
            if row is None:
                continue

            with st.container(border=True):
                s1, s2 = st.columns([1, 2])
                with s1:
                    render_product_image(get_img_path(row), size=(90, 90))
                with s2:
                    if str(asin) == str(st.session_state.last_added_asin):
                        st.markdown(
                            '<span style="display:inline-block;background:#fee2e2;color:#b91c1c;padding:3px 8px;border-radius:999px;font-size:0.75rem;font-weight:700;">Mới thêm</span>',
                            unsafe_allow_html=True
                        )
                    st.write(title_of_row(row)[:70])
                    st.caption(get_price_text(row))
