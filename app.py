"""
Shopper Spectrum – Streamlit app
  1) Product recommendations (item-based collaborative filtering, cosine similarity)
  2) Customer segmentation (RFM -> K-Means cluster -> segment label)

Run:  streamlit run app.py
Needs the `models/` folder produced by Shopper_Spectrum.ipynb.
"""
import difflib
import html
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛍️", layout="centered")

# ----------------------------------------------------------------------------
# Design tokens
# The four segments sit on one "spectrum", from least to most engaged.
# ----------------------------------------------------------------------------
ORDER = ["At-Risk", "Occasional", "Regular", "High-Value"]
SEGMENTS = {
    "High-Value": {"color": "#17895C", "blurb": "Recent, frequent and high-spending. This small group brings in most of the revenue.",
                   "action": "Reward them with early access, loyalty perks and a personal thank-you."},
    "Regular":    {"color": "#3461C9", "blurb": "Steady buyers who shop often enough but spend at a moderate level.",
                   "action": "Grow them with cross-sell suggestions and product bundles."},
    "Occasional": {"color": "#A86B00", "blurb": "Infrequent shoppers with small baskets.",
                   "action": "Nudge them with seasonal offers and reminders to come back."},
    "At-Risk":    {"color": "#C23B30", "blurb": "It has been a long time since their last purchase.",
                   "action": "Win them back with a personal email, a discount or a short feedback survey."},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Figtree:wght@400;500;600&display=swap');

/* ================= Colour system (light by default, dark when the device is in dark mode) ================= */
:root {
  --ss-red: #C23B30; --ss-amber: #A86B00; --ss-blue: #3461C9; --ss-green: #17895C;
  --ss-g1: #C23B30; --ss-g2: #C27F00; --ss-g3: #3461C9; --ss-g4: #17895C;   /* title gradient */
  --ss-text: #1B1B3A; --ss-muted: #5B5E7A;
  --ss-accent: #2B2F8F; --ss-rank: #2B2F8F;
  --ss-card: rgba(255,255,255,.72); --ss-card-strong: rgba(255,255,255,.95);
  --ss-line: rgba(43,47,143,.15); --ss-field: #FFFFFF; --ss-pop: #FFFFFF;
  --ss-shadow: 0 6px 24px rgba(43,47,143,.10);
  --ss-bg:
    radial-gradient(55% 45% at 6% 4%,  rgba(52,97,201,.22),  transparent 65%),
    radial-gradient(45% 40% at 98% 8%, rgba(23,137,92,.18),  transparent 65%),
    radial-gradient(50% 45% at 94% 98%, rgba(224,160,0,.18), transparent 65%),
    radial-gradient(45% 40% at 2% 94%, rgba(194,59,48,.15),  transparent 65%),
    linear-gradient(160deg, #FBF9FF 0%, #F1F5FF 55%, #F6FBF8 100%);
}
@media (prefers-color-scheme: dark) {
  :root {
    --ss-g1: #FF7A6B; --ss-g2: #FFC245; --ss-g3: #6F9BFF; --ss-g4: #3EDBA0;
    --ss-text: #F4F2FF; --ss-muted: #B4B2D6;
    --ss-accent: #6A60F5; --ss-rank: #B9B1FF;
    --ss-card: rgba(255,255,255,.07); --ss-card-strong: rgba(255,255,255,.12);
    --ss-line: rgba(255,255,255,.17); --ss-field: #241F55; --ss-pop: #1E1946;
    --ss-shadow: 0 8px 30px rgba(0,0,0,.35);
    --ss-bg:
      radial-gradient(55% 45% at 6% 4%,  rgba(86,110,255,.45),  transparent 65%),
      radial-gradient(45% 40% at 98% 8%, rgba(23,200,140,.28),  transparent 65%),
      radial-gradient(50% 45% at 94% 98%, rgba(255,170,40,.22), transparent 65%),
      radial-gradient(45% 40% at 2% 94%, rgba(255,80,100,.28),  transparent 65%),
      linear-gradient(160deg, #16103A 0%, #0F1236 55%, #0B1429 100%);
  }
}

/* ================= Page background ================= */
.stApp { background: var(--ss-bg) !important; background-attachment: fixed !important; color: var(--ss-text); }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 820px; padding-top: 2.5rem; padding-bottom: 4rem; }
#MainMenu, footer { visibility: hidden; }
.stAppDeployButton, [data-testid="stAppDeployButton"] { display: none; }

/* ================= Typography (colours are set explicitly so they always match the background) ================= */
.stApp, .stApp input, .stApp button, .stApp li, .stApp td, .stApp th { font-family: 'Figtree', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] * { color: var(--ss-text) !important; }
.stApp h1, .stApp h2, .stApp h3, .ss-display { font-family: 'Bricolage Grotesque', 'Figtree', system-ui, sans-serif; letter-spacing: -0.02em; }

/* ================= Hero ================= */
.ss-hero h1 { font-size: clamp(2.4rem, 6vw, 3.6rem); font-weight: 800; line-height: 1.02; margin: 0 0 .6rem 0; padding: 0; }
.ss-hero h1 .grad { background: linear-gradient(90deg, var(--ss-g1), var(--ss-g2) 35%, var(--ss-g3) 68%, var(--ss-g4)); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; color: transparent; }
.stApp .ss-hero .ss-lede { font-size: 1.15rem; line-height: 1.5; max-width: 34rem; margin: 0 0 1.6rem 0; opacity: .9; }
.stApp .ss-hero .ss-facts { font-size: .92rem; color: var(--ss-muted) !important; margin: 1rem 0 1.8rem 0; }

/* ================= The spectrum (signature element) ================= */
.spectrum { margin: .4rem 0 .2rem 0; }
.spectrum .track {
  position: relative; height: 12px; border-radius: 999px;
  background: linear-gradient(90deg,
    var(--ss-red) 0 calc(25% - 3px), transparent calc(25% - 3px) calc(25% + 3px),
    var(--ss-amber) calc(25% + 3px) calc(50% - 3px), transparent calc(50% - 3px) calc(50% + 3px),
    var(--ss-blue) calc(50% + 3px) calc(75% - 3px), transparent calc(75% - 3px) calc(75% + 3px),
    var(--ss-green) calc(75% + 3px) 100%);
}
.spectrum .labels { display: grid; grid-template-columns: repeat(4, 1fr); margin-top: .65rem; font-size: .88rem; text-align: center; color: var(--ss-muted) !important; }
.spectrum .labels span { color: var(--ss-muted) !important; }
.spectrum .labels .on { font-weight: 700; color: var(--ss-text) !important; }
.spectrum .marker {
  position: absolute; top: 50%; width: 26px; height: 26px; border-radius: 50%;
  transform: translate(-50%, -50%); border: 4px solid #fff; box-shadow: 0 2px 10px rgba(0,0,0,.4);
  animation: ss-settle .8s cubic-bezier(.2,.8,.2,1) both;
}
@keyframes ss-settle { from { left: 50%; opacity: 0; } }
@media (prefers-reduced-motion: reduce) { .spectrum .marker { animation: none; } }

/* ================= Tabs ================= */
[role="tablist"] { gap: .4rem; border-bottom: 1px solid var(--ss-line) !important; padding-bottom: .6rem; box-shadow: none !important; }
[role="tab"] { height: 2.6rem; padding: 0 1.1rem !important; border-radius: 999px !important; font-weight: 600; background: transparent; border-bottom: none !important; box-shadow: none !important; }
.stApp [role="tab"] p { color: inherit !important; }
.stApp [role="tab"][aria-selected="true"] { background: var(--ss-accent) !important; }
.stApp [role="tab"][aria-selected="true"], .stApp [role="tab"][aria-selected="true"] * { color: #fff !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], [data-testid="stTabHighlight"],
[role="tablist"] > div:not([role="tab"]), [role="tab"] > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }

/* ================= Section headings & helper text ================= */
.ss-h2 { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.7rem; letter-spacing: -.02em; margin: 1.4rem 0 .2rem 0; }
.stApp .ss-help { margin: 0 0 1rem 0; color: var(--ss-muted) !important; }
.ss-h3 { font-weight: 600; font-size: 1.05rem; margin: 1.6rem 0 .6rem 0; }

/* ================= Buttons & inputs ================= */
.stElementContainer:has(> .stButton), .stButton { width: 100% !important; }
.stButton > button { width: 100%; border-radius: 12px; font-weight: 600; min-height: 2.8rem; background: var(--ss-card); color: var(--ss-text);
  border: 1px solid var(--ss-line); backdrop-filter: blur(8px); transition: transform .12s ease, box-shadow .12s ease; }
.stButton > button:hover { transform: translateY(-1px); box-shadow: var(--ss-shadow); border-color: var(--ss-accent); }
.stApp .stButton > button p { color: inherit !important; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.25; }
.stApp .stButton > button[kind="primary"], .stApp .stButton > button[data-testid="stBaseButton-primary"] { background: var(--ss-accent) !important; border-color: var(--ss-accent) !important; color: #fff !important; }
.stApp .stButton > button[kind="primary"] p, .stApp .stButton > button[data-testid="stBaseButton-primary"] p { color: #fff !important; }
.ss-try { font-size: .9rem; color: var(--ss-muted); margin: .9rem 0 .35rem 0; }
.ss-chips .stButton > button { min-height: 2.3rem; font-size: .88rem; font-weight: 500; border-radius: 999px; }

.stTextInput input, .stNumberInput input, [data-baseweb="input"] input { color: var(--ss-text) !important; -webkit-text-fill-color: var(--ss-text) !important; caret-color: var(--ss-text); }
[data-baseweb="input"], [data-baseweb="base-input"], [data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"] {
  background: var(--ss-field) !important; border-color: var(--ss-line) !important; border-radius: 12px !important; }
[data-testid="stNumberInputContainer"], [data-testid="stTextInputRootElement"] { border: 1px solid var(--ss-line) !important; }
.stTextInput input::placeholder { color: var(--ss-muted) !important; -webkit-text-fill-color: var(--ss-muted) !important; opacity: .85; }
.stNumberInput button { color: var(--ss-text) !important; background: transparent !important; }
[data-baseweb="select"] > div { background: var(--ss-field) !important; border-color: var(--ss-line) !important; border-radius: 12px !important; }
[data-baseweb="select"] * { color: var(--ss-text) !important; }
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--ss-pop) !important; }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--ss-text) !important; background: transparent !important; }
[data-baseweb="popover"] li:hover { background: var(--ss-card-strong) !important; }
[data-testid="stAlert"], [data-testid="stAlert"] > div { background: var(--ss-card) !important; border: 1px solid var(--ss-line); border-radius: 14px; }
[data-testid="stAlert"] * { color: var(--ss-text) !important; }

/* ================= Recommendation list ================= */
.rec-title { font-size: 1.05rem; margin: 1.6rem 0 .8rem 0; }
.rec { display: grid; grid-template-columns: 2.2rem 1fr auto; gap: .9rem; align-items: center;
       padding: .85rem 1rem; margin-bottom: .55rem; border: 1px solid var(--ss-line); border-radius: 14px;
       background: var(--ss-card); backdrop-filter: blur(10px); box-shadow: var(--ss-shadow); }
.rec .rank { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.5rem; color: var(--ss-rank); text-align: center; }
.rec .name { font-weight: 600; line-height: 1.25; }
.rec .bar { height: 5px; border-radius: 99px; background: var(--ss-line); margin-top: .5rem; overflow: hidden; }
.rec .bar span { display: block; height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--ss-blue), var(--ss-green)); }
.rec .score { font-size: .85rem; color: var(--ss-muted); text-align: right; white-space: nowrap; }

/* ================= Segment result ================= */
.seg-result { border-radius: 18px; padding: 1.5rem 1.6rem 1.4rem 1.6rem; margin: 1.2rem 0 1.1rem 0; box-shadow: var(--ss-shadow); }
.stApp .seg-result, .stApp .seg-result p, .stApp .seg-result b, .stApp .seg-result .big { color: #fff !important; }
.seg-result .small { opacity: .88; font-size: .95rem; margin: 0; }
.seg-result .big { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: clamp(2rem, 5vw, 2.8rem); letter-spacing: -.02em; line-height: 1.05; margin: .15rem 0 .6rem 0; }
.seg-result p { margin: .2rem 0; }
.seg-result .act { margin-top: .7rem; padding-top: .7rem; border-top: 1px solid rgba(255,255,255,.4); }

.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; }
.tile { border: 1px solid var(--ss-line); border-radius: 14px; padding: .8rem 1rem; background: var(--ss-card); backdrop-filter: blur(10px); }
.tile .k { font-size: .85rem; color: var(--ss-muted); }
.tile .v { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.6rem; line-height: 1.2; }
.tile .avg { font-size: .82rem; color: var(--ss-muted); }

.mini-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: .7rem; }
.mini { border: 1px solid var(--ss-line); border-left: 6px solid var(--c); border-radius: 14px; padding: .85rem 1rem; background: var(--ss-card); backdrop-filter: blur(10px); }
.mini.active { box-shadow: 0 0 0 2px var(--c), var(--ss-shadow); background: var(--ss-card-strong); }
.mini .nm { font-weight: 700; font-size: 1.05rem; }
.mini .ct { font-size: .85rem; color: var(--ss-muted); margin-bottom: .5rem; }
.mini .row { display: flex; justify-content: space-between; font-size: .9rem; padding: .1rem 0; }
.mini .row b { font-weight: 600; }

@media (max-width: 640px) { .tiles { grid-template-columns: 1fr; } .mini-grid { grid-template-columns: 1fr; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Load artefacts (cached)
# ----------------------------------------------------------------------------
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
buyers_per_product = np.diff(item_matrix.indptr)            # how many customers bought each product
popular = [products[i] for i in np.argsort(buyers_per_product)[::-1][:3]]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SMALL_WORDS = {"of", "and", "in", "for", "with", "on", "the", "a", "to", "at", "by"}


def nice(name: str) -> str:
    """'WHITE HANGING HEART T-LIGHT HOLDER' -> 'White Hanging Heart T-Light Holder'."""
    def cap(word: str) -> str:                     # capitalise each part of hyphenated words (T-Light)
        return "-".join(part.capitalize() for part in word.split("-"))
    words = name.lower().split()
    return " ".join(w if (i and w in SMALL_WORDS) else cap(w) for i, w in enumerate(words))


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


def spectrum_html(active=None) -> str:
    """The four segments on one strip; the predicted one gets a marker."""
    marker = ""
    if active in ORDER:
        left = (ORDER.index(active) + 0.5) * 25
        marker = f'<span class="marker" style="left:{left}%;background:{SEGMENTS[active]["color"]}"></span>'
    labels = "".join(f'<span class="{"on" if n == active else ""}">{n}</span>' for n in ORDER)
    return f'<div class="spectrum"><div class="track">{marker}</div><div class="labels">{labels}</div></div>'


def pick_example(name: str):
    """Callback for the example buttons: fill the search box and run the search."""
    st.session_state["product_query"] = name
    st.session_state["searched"] = True


def mini_cards(active=None) -> str:
    cards = []
    for seg in reversed(ORDER):  # High-Value first
        if seg not in seg_profile.index:
            continue
        r = seg_profile.loc[seg]
        cards.append(
            f'<div class="mini{" active" if seg == active else ""}" style="--c:{SEGMENTS[seg]["color"]}">'
            f'<div class="nm">{seg}</div><div class="ct">{int(r["Customers"]):,} customers</div>'
            f'<div class="row"><span>Last purchase</span><b>{r["Recency"]:,.0f} days ago</b></div>'
            f'<div class="row"><span>Purchases</span><b>{r["Frequency"]:,.1f}</b></div>'
            f'<div class="row"><span>Total spend</span><b>{r["Monetary"]:,.0f}</b></div></div>'
        )
    return f'<div class="mini-grid">{"".join(cards)}</div>'


# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
n_customers = int(seg_profile["Customers"].sum())
st.markdown(
    '<div class="ss-hero"><h1>Shopper <span class="grad">Spectrum</span></h1>'
    '<p class="ss-lede">Find out what to recommend next, and which kind of customer you are talking to.</p>'
    f'{spectrum_html()}'
    f'<p class="ss-facts">Built from the purchases of {n_customers:,} customers across {len(products):,} products.</p></div>',
    unsafe_allow_html=True,
)

tab_rec, tab_seg = st.tabs(["Product recommendations", "Customer segments"])

# ----------------------------------------------------------------------------
# Tab 1 – recommendations
# ----------------------------------------------------------------------------
with tab_rec:
    st.markdown('<div class="ss-h2">Find similar products</div>'
                '<p class="ss-help">Type a product name (a few letters is enough) to see what customers buy alongside it.</p>',
                unsafe_allow_html=True)

    col_in, col_btn = st.columns([5, 2])
    query = col_in.text_input("Product name", placeholder="e.g. lunch bag, heart, cake stand",
                              key="product_query", label_visibility="collapsed")
    if col_btn.button("Get Recommendations", type="primary"):
        st.session_state["searched"] = True

    st.markdown('<div class="ss-try">Not sure where to start? Try a best seller:</div>', unsafe_allow_html=True)
    st.markdown('<div class="ss-chips">', unsafe_allow_html=True)
    chip_cols = st.columns(len(popular))
    for i, (c, name) in enumerate(zip(chip_cols, popular)):
        c.button(nice(name), key=f"chip_{i}", on_click=pick_example, args=(name,))
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.get("searched") and query.strip():
        matches = find_matches(query)
        if not matches:
            st.warning("No matching product found. Try a shorter or different keyword.")
        else:
            chosen = matches[0]
            if len(matches) > 1:
                st.info(f"{len(matches)} products match “{query}”. Pick one:")
                chosen = st.selectbox("Matching products", matches, key="match_choice", format_func=nice)
            st.markdown(f'<div class="rec-title">Customers who buy <b>{html.escape(nice(chosen))}</b> also buy</div>',
                        unsafe_allow_html=True)
            recs = recommend(chosen)
            rows = []
            for rank, row in enumerate(recs.itertuples(index=False), start=1):
                width = max(0.0, min(1.0, row.Similarity)) * 100
                rows.append(
                    f'<div class="rec"><div class="rank">{rank}</div>'
                    f'<div><div class="name">{html.escape(nice(row.Product))}</div>'
                    f'<div class="bar"><span style="width:{width:.0f}%"></span></div></div>'
                    f'<div class="score">similarity {row.Similarity:.2f}</div></div>'
                )
            st.markdown("".join(rows), unsafe_allow_html=True)
    elif st.session_state.get("searched"):
        st.warning("Type a product name first.")

# ----------------------------------------------------------------------------
# Tab 2 – customer segmentation
# ----------------------------------------------------------------------------
with tab_seg:
    st.markdown('<div class="ss-h2">Which segment is this customer in?</div>'
                '<p class="ss-help">Enter how the customer has behaved. The model places them on the spectrum.</p>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0)

    predicted = None
    if st.button("Predict Cluster", type="primary"):
        X = pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        predicted = cluster_labels[int(pipeline.predict(X)[0])]

    if predicted:
        info = SEGMENTS.get(predicted, {"color": "#555", "blurb": "", "action": ""})
        st.markdown(
            f'<div class="seg-result" style="background:{info["color"]}"><p class="small">This customer is</p>'
            f'<div class="big">{predicted}</div><p>{info["blurb"]}</p>'
            f'<p class="act"><b>What to do:</b> {info["action"]}</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown(spectrum_html(predicted), unsafe_allow_html=True)

        avg = seg_profile.loc[predicted] if predicted in seg_profile.index else None
        if avg is not None:
            st.markdown('<div class="ss-h3">How they compare with their segment</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="tiles">'
                f'<div class="tile"><div class="k">Last purchase</div><div class="v">{recency:,} days ago</div><div class="avg">segment average {avg["Recency"]:,.0f}</div></div>'
                f'<div class="tile"><div class="k">Purchases</div><div class="v">{frequency:,}</div><div class="avg">segment average {avg["Frequency"]:,.1f}</div></div>'
                f'<div class="tile"><div class="k">Total spend</div><div class="v">{monetary:,.0f}</div><div class="avg">segment average {avg["Monetary"]:,.0f}</div></div>'
                "</div>",
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<p class="ss-help" style="margin-top:1rem">Fill in the three values and press <b>Predict Cluster</b>.</p>',
                    unsafe_allow_html=True)

    st.markdown('<div class="ss-h3">The four segments</div>', unsafe_allow_html=True)
    st.markdown(mini_cards(predicted), unsafe_allow_html=True)