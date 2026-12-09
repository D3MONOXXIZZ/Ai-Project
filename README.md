# Hybrid Movie Recommendation System (MovieLens 100K)

**Course:** Introduction to Artificial Intelligence (IT6A, Fall 2026)  
**Instructor:** Farwa Kazmi  
**Group Members:** Zain Kashif (`01-135232-107`) · Huraira Minhas (`01-135232-030`)

An end-to-end, explainable movie recommender system trained and evaluated on **MovieLens 100K** (943 users, 1,682 movies, 100,000 ratings). It compares **Item-Item Collaborative Filtering**, **Matrix Factorization (SVD)**, **Content-Based Filtering (TF-IDF)**, and a **Weighted Hybrid** model, handles **Cold-Start Users** via genre onboarding and smooth warm-up, and deploys as an interactive **Streamlit** web application.

---

## Offline Evaluation Results

Evaluated on a **per-user temporal 80/20 split** (80,000 train / 20,000 held-out test ratings; zero future leakage), with Top-10 ranking computed over each user's **full unseen Candidate Pool** (`K = 10`, Relevant Item threshold `rating ≥ 4.0`). Hybrid Blend Weight (`α = 0.9`) and SVD rank (`n_factors = 15`) were selected on an inner validation split.

| Model | RMSE ↓ | MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | F1@10 ↑ | NDCG@10 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Item-Item CF** | **0.9860** | **0.7784** | 0.0502 | 0.0480 | 0.0413 | 0.0594 |
| **SVD (Matrix Factorization)** | 0.9986 | 0.7905 | **0.0532** | **0.0484** | **0.0427** | **0.0659** |
| **Content-Based (TF-IDF)** | 1.1222 | 0.8925 | 0.0075 | 0.0068 | 0.0062 | 0.0098 |
| **Weighted Hybrid (`α = 0.9`)** | 0.9906 | 0.7829 | 0.0509 | 0.0479 | 0.0418 | 0.0606 |

Key takeaways:
- **Weighted Hybrid (`α = 0.9`)** improves Top-10 ranking (**Precision@10**, **F1@10**, and **NDCG@10**) over both Item-Item CF and Content-Based Filtering, outperforms SVD on **RMSE** and **MAE**, and seamlessly handles **Cold-Start Users** where pure CF/SVD cannot operate.
- Evaluating Top-10 ranking over the full Candidate Pool (~1,500+ unseen movies per user) reflects real-world serving difficulty rather than artificially inflated test-only ranking.

---

## Project Structure

```text
├── app.py                                # 3-tab Streamlit web app
├── GLOSSARY.md                           # Domain terminology
├── requirements.txt                      # Pure NumPy/SciPy/scikit-learn + Streamlit + pytest
├── docs/
│   ├── adr/                              # Architecture Decision Records
│   │   ├── 0001-pure-scipy-sklearn-over-surprise.md
│   │   └── 0002-unified-rating-scale-hybrid-blending.md
│   └── user-survey-template.md           # Step 9 user survey questions & reporting table
├── src/
│   ├── config.py                         # Paths, constants, and hyperparameters
│   ├── data.py                           # Auto-download MovieLens 100K & per-user temporal split
│   ├── evaluation.py                     # RMSE, MAE, Precision/Recall/F1/NDCG@K & α tuning
│   ├── explanations.py                   # Deterministic evidence-backed explanations
│   ├── pipeline.py                       # End-to-end training, evaluation & artifact export
│   └── models/
│       ├── base.py
│       ├── item_cf.py                    # Adjusted cosine Item-Item CF with shrinkage
│       ├── svd.py                        # Truncated SVD on baseline-centered ratings
│       ├── content_based.py              # TF-IDF genre model + cold-start ranking
│       └── hybrid.py                     # Weighted Hybrid + dynamic Cold-Start α ramp
├── notebooks/
│   └── hybrid_movie_recommender.ipynb    # Google Colab notebook (EDA + train + eval)
├── artifacts/                            # Committed compact artifacts for instant cloud boot
│   ├── model_bundle.joblib               # ~2.8 MB compressed model bundle
│   ├── evaluation_results.json
│   └── plots/
└── tests/                                # pytest suite (split, models, metrics, round-trip)
```

---

## Quick Start (Local)

```bash
pip install -r requirements.txt

# 1. Run the training & evaluation pipeline (downloads MovieLens 100K automatically)
python -m src.pipeline

# 2. Launch the Streamlit web app
streamlit run app.py

# 3. Run automated tests
pytest -v
```

---

## Running on Google Colab (`xain.kash@gmail.com`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/D3MONOXXIZZ/Ai-Project/blob/main/notebooks/hybrid_movie_recommender.ipynb)

1. Sign in to [Google Colab](https://colab.research.google.com/) using **`xain.kash@gmail.com`**.
2. Click the **Open In Colab** badge above (or go to **File → Open notebook → GitHub** and enter `D3MONOXXIZZ/Ai-Project`).
3. Uncomment the `!git clone` and `%cd` lines in Cell 1, then run **Runtime → Run all**.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including the compact `artifacts/` folder) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and create a new app pointing to `app.py`.
3. *(Optional)* To collect persistent user survey responses across cloud restarts, create a Google Form using [docs/user-survey-template.md](docs/user-survey-template.md) and add `SURVEY_FORM_URL = "https://forms.gle/..."` under **App Settings → Secrets**.

---

## Dataset Attribution

MovieLens 100K Dataset — GroupLens Research, University of Minnesota.  
Source: https://grouplens.org/datasets/movielens/
