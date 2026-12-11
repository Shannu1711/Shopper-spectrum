# 🛒 Shopper Spectrum – Customer Segmentation & Product Recommendations

## Files
| File | Purpose |
|---|---|
| `Shopper_Spectrum.ipynb` | Full analysis: cleaning, EDA, RFM, clustering, recommender, model saving |
| `app.py` | Streamlit web app (product recommendations + customer segment prediction) |
| `requirements.txt` | Python dependencies |
| `online_retail.csv` | **You add this** – dataset from the project's Drive folder |
| `models/` | Saved models (already included; re-created whenever you run the notebook) |

## How to run
```bash
pip install -r requirements.txt

# 1) Put the dataset next to the notebook, then run ALL cells
jupyter notebook Shopper_Spectrum.ipynb      # creates the models/ folder

# 2) Launch the app
streamlit run app.py
```
If your dataset file has a different name, change `DATA_PATH` in the notebook's setup cell.

## Method summary
* **Cleaning:** drop missing CustomerID, cancelled invoices (`C…`), qty/price ≤ 0, duplicates, non-product codes.
* **RFM:** Recency (days since last purchase), Frequency (distinct invoices), Monetary (total spend).
* **Clustering:** `log1p` → `StandardScaler` → K-Means (k = 4), chosen with elbow + silhouette (+ Davies-Bouldin); compared with Agglomerative and DBSCAN.
  Clusters are labelled **High-Value / Regular / Occasional / At-Risk** automatically from their RFM averages.
* **Recommender:** item-based collaborative filtering – cosine similarity on a Customer × Product matrix.
* **App:** the whole preprocessing + model is one saved scikit-learn Pipeline, so app predictions use identical scaling.
