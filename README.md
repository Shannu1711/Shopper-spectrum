# 🛒 Shopper Spectrum
### Customer Segmentation & Product Recommendations for E-Commerce

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://shopper-spectrum-7qqw7ip9xvqnvysokafjeh.streamlit.app)

| | |
|---|---|
| 🌐 **Live app** | https://shopper-spectrum-7qqw7ip9xvqnvysokafjeh.streamlit.app |
| 💻 **GitHub repo** | https://github.com/Shannu1711/Shopper-spectrum |

> The live app may take a few seconds to wake up if it has been idle.

---

## What this project does
Shopper Spectrum analyses online-retail transactions to answer two business questions:

1. **Which kind of customer is this?** Customers are grouped with **RFM analysis + K-Means clustering** into four segments: High-Value, Regular, Occasional and At-Risk.
2. **What should we recommend next?** **Item-based collaborative filtering** (cosine similarity) suggests the 5 products most often bought by the same customers as a chosen product.

Both models are served through an interactive **Streamlit web app**.

## Features of the web app
- **Product recommendations:** type a product name (partial names work), or click a best seller, and get 5 similar products with similarity scores.
- **Customer segmentation:** enter Recency, Frequency and Monetary values and see the predicted segment, a suggested action, and how the customer compares with the segment average.
- Responsive design with a light and a dark look.

## Results (on the provided dataset)
- 541,909 raw rows → **391,286** after cleaning, covering **4,334 customers** and **3,473 products** used for recommendations.
- Four customer segments:

| Segment | Customers | Avg. days since last purchase | Avg. purchases | Avg. spend | Share of revenue |
|---|---|---|---|---|---|
| High-Value | 724 | 12 | 13.5 | 7,853 | 65% |
| Regular | 1,175 | 67 | 4.1 | 1,770 | 24% |
| Occasional | 887 | 22 | 2.0 | 487 | 5% |
| At-Risk | 1,548 | 192 | 1.3 | 353 | 6% |

- Clustering evaluated with inertia, silhouette score and Davies-Bouldin index. Silhouette peaks at k = 2 (0.43), but k = 4 (0.33) was chosen to give the four actionable business segments the project asks for.
- Recommendations are about **8.5× more similar** than a random pair of products.

## Project structure
```
Shopper-spectrum/
├── app.py                    # Streamlit web app
├── Shopper_Spectrum.ipynb    # Full analysis notebook (cleaning, EDA, RFM, clustering, recommender)
├── requirements.txt          # Python dependencies
├── README.md
└── models/                   # Saved models used by the app
    ├── rfm_pipeline.joblib   #   log1p -> StandardScaler -> K-Means
    ├── cluster_labels.json   #   cluster id -> segment name
    ├── segment_profile.csv   #   average RFM per segment
    ├── item_matrix.npz       #   sparse product x customer matrix
    ├── products.json         #   product names
    └── customer_segments.csv #   segment of every customer
```
The raw dataset (`online_retail.csv`, ~48 MB) is not stored in this repo. Place it next to the notebook if you want to re-run the analysis.

## Method
1. **Cleaning:** removed missing `CustomerID`, cancelled invoices, quantities/prices ≤ 0, duplicates and non-product codes.
2. **EDA:** country volume, top products, monthly and weekday trends, monetary distributions.
3. **RFM features:** Recency (days since last purchase), Frequency (distinct invoices), Monetary (total spend).
4. **Clustering:** `log1p` + `StandardScaler` + K-Means (k = 4), compared with Agglomerative clustering and DBSCAN. Clusters are named automatically from their RFM averages.
5. **Recommender:** customer × product matrix → cosine similarity between products → top-5 most similar.
6. **App:** the preprocessing and model are saved as one scikit-learn pipeline, so the app applies exactly the same scaling as the notebook.

## Run it locally
```bash
git clone https://github.com/Shannu1711/Shopper-spectrum.git
cd Shopper-spectrum
pip install -r requirements.txt
streamlit run app.py
```
To rebuild the models, put `online_retail.csv` in the project folder and run all cells of `Shopper_Spectrum.ipynb`. It recreates the `models/` folder.

## Tech stack
Python · pandas · NumPy · scikit-learn · SciPy · Matplotlib · Seaborn · Streamlit

## Author
**Shannu1711**: [github.com/Shannu1711](https://github.com/Shannu1711)