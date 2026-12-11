"""
Shopper Spectrum – Streamlit app
  1) Product recommendations (item-based collaborative filtering, cosine similarity)
  2) Customer segmentation (RFM -> K-Means cluster -> segment label)

Run:  streamlit run app.py
Needs the `models/` folder produced by Shopper_Spectrum.ipynb.
"""
import json
import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
    <style>
      .block-container {max-width: 860px; padding-top: 2rem;}
      .rec-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .8rem 1rem;
                 margin-bottom: .6rem; display: flex; justify-content: space-between; align-items: center;}
      .rec-rank {font-weight: 700; font-size: 1.1rem; opacity: .6; margin-right: .8rem;}
      .rec-name {font-weight: 600;}
      .rec-score {font-size: .85rem; opacity: .7; white-space: nowrap; margin-left: 1rem;}
      .seg-card {border-radius: 14px; padding: 1.2rem 1.4rem; margin-top: .8rem; color: white;}
      .seg-card h2 {margin: 0 0 .3rem 0; color: white;}
      .seg-card p {margin: 0; opacity: .95;}
    </style>
    """,
    unsafe_allow_html=True,
)

SEGMENTS = {  # colour, description, suggested action
    "High-Value": ("#2E8B57", "Recent, frequent and big spenders.", "Reward with VIP perks, early access and loyalty programmes."),
    "Regular":    ("#4C72B0", "Steady purchasers, but not premium spenders.", "Cross-sell and upsell; nudge towards subscriptions or bundles."),
    "Occasional": ("#C98A00", "Rare, low-value purchases.", "Use seasonal promotions and bundle offers to raise frequency."),
    "At-Risk":    ("#C44E52", "Haven't purchased in a long time.", "Run win-back campaigns: personalised emails, discounts, feedback surveys."),
}


# ---------- Load artefacts (cached) ----------
@st.cache_resource(show_spinner="Loading models…")
def load_artifacts():
    pipeline = joblib.load(MODEL_DIR / "rfm_pipeline.joblib")
    labels = {int(k): v for k, v in json.loads((MODEL_DIR / "cluster_labels.json").read_text()).items()}
    products = json.loads((MODEL_DIR / "products.json").read_text())
    item_matrix = sparse.load_npz(MODEL_DIR / "item_matrix.npz").tocsr()
    profile = pd.read_csv(MODEL_DIR / "segment_profile.csv", index_col=0)
    return pipeline, labels, products, item_matrix, profile


try:
    pipeline, cluster_labels, products, item_matrix, seg_profile = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run **Shopper_Spectrum.ipynb** first so the `models/` folder is created next to `app.py`.")
    st.stop()

product_index = {p: i for i, p in enumerate(products)}


# ---------- Helpers ----------
def find_matches(query: str, limit: int = 10):
    """Exact match first, then substring matches, then fuzzy matches."""
    q = query.strip().upper()
    if not q:
        return []
    if q in product_index:
        return [q]
    contains = [p for p in products if q in p][:limit]
    if contains:
        return contains
    return difflib.get_close_matches(q, products, n=limit, cutoff=0.5)


def recommend(product: str, n: int = 5) -> pd.DataFrame:
    """Top-n products by cosine similarity of their customer-purchase vectors."""
    i = product_index[product]
    sims = cosine_similarity(item_matrix[i], item_matrix).ravel()
    sims[i] = -1  # exclude the product itself
    top = np.argsort(sims)[::-1][:n]
    return pd.DataFrame({"Product": [products[j] for j in top], "Similarity": sims[top]})


# ---------- Header ----------
st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for e-commerce")

tab_rec, tab_seg = st.tabs(["🎯 Product Recommendations", "👥 Customer Segmentation"])

# ---------- Tab 1: recommendations ----------
with tab_rec:
    st.subheader("Find similar products")
    st.write("Enter a product name (partial names work too) and get 5 products that customers buy alongside it.")

    query = st.text_input("Product name", placeholder="e.g. HEART MUG", key="product_query")
    if st.button("Get Recommendations", type="primary"):
        st.session_state["searched"] = True

    if st.session_state.get("searched") and query.strip():
        matches = find_matches(query)
        if not matches:
            st.warning("No matching product found. Try a different or shorter keyword.")
        else:
            chosen = matches[0]
            if len(matches) > 1:
                st.info(f"{len(matches)} products match “{query}”. Pick one:")
                chosen = st.selectbox("Matching products", matches, key="match_choice")
            st.markdown(f"**Recommendations for:** {chosen}")
            recs = recommend(chosen)
            for rank, row in enumerate(recs.itertuples(index=False), start=1):
                st.markdown(
                    f'<div class="rec-card"><div><span class="rec-rank">{rank}</span>'
                    f'<span class="rec-name">{row.Product}</span></div>'
                    f'<span class="rec-score">similarity {row.Similarity:.2f}</span></div>',
                    unsafe_allow_html=True,
                )
    elif st.session_state.get("searched"):
        st.warning("Please type a product name first.")

# ---------- Tab 2: segmentation ----------
with tab_seg:
    st.subheader("Predict a customer segment")
    st.write("Enter a customer's RFM values to see which segment they belong to.")

    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days)", min_value=0, value=30, step=1, help="Days since the customer's last purchase")
    frequency = c2.number_input("Frequency (purchases)", min_value=1, value=5, step=1, help="Number of purchases / transactions")
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0, help="Total amount spent")

    if st.button("Predict Cluster", type="primary"):
        X = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        label = cluster_labels[int(pipeline.predict(X)[0])]
        colour, desc, action = SEGMENTS.get(label, ("#555", "", ""))
        st.markdown(
            f'<div class="seg-card" style="background:{colour}"><p>Predicted segment</p><h2>{label}</h2>'
            f"<p>{desc}</p><p><b>Suggested action:</b> {action}</p></div>",
            unsafe_allow_html=True,
        )

    with st.expander("How do the segments compare? (average RFM)"):
        st.dataframe(seg_profile.round(1))
