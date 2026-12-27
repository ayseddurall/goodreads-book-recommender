# Goodreads Content-Based Book Recommendation System

This project is a **Content-Based Filtering Book Recommendation System** built with Python, TF-IDF vectorization, cosine similarity, and a **Streamlit** web interface. It uses the **UCSD Goodreads Young Adult** dataset to generate top-5 personalized book recommendations for a given user ID.

## Features
- **Data Preprocessing:** Filters and cleans raw Goodreads book metadata, author metadata, and user-book interactions (20,619 books, 230,963 ratings, 4,000 active users).
- **TF-IDF & Cosine Similarity:** Represents book content using unigram/bigram TF-IDF vectors (15,000 features, L2-normalized) and computes user-profile cosine similarity scores.
- **Evaluation:** Evaluated with a per-user 80/20 train-test split using **Precision@5**, **Recall@5**, and **MAP@5**.
- **Interactive GUI:** Streamlit app that takes a User ID, returns top-5 book recommendations with content metadata, and handles invalid/unknown IDs.

## Project Structure
```text
├── data/
│   └── processed/                 # Generated after running 01_preprocess.py (not tracked on GitHub)
│       ├── books_clean.parquet
│       └── interactions_clean.parquet
├── models/                        # Generated after running 02_train_eval.py
│   ├── recommender_artifacts.joblib
│   └── tfidf_matrix.npz
├── src/
│   ├── 01_preprocess.py           # Raw data cleaning & filtering
│   ├── 02_train_eval.py           # TF-IDF model training & evaluation
│   └── 03_generate_plots.py       # EDA chart generation
├── app.py                         # Streamlit GUI application
├── requirements.txt               # Python dependencies
├── eda_charts.png
├── gui_invalid_user.png
├── gui_valid_recommendations.png
└── system_architecture.png
```

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare the data *(skip if `data/processed/` is already included)*:**
   Place the raw UCSD Goodreads Young Adult `.json.gz` files into `data/raw/` and run:
   ```bash
   python src/01_preprocess.py
   ```

3. **Train and evaluate the model:**
   ```bash
   python src/02_train_eval.py
   ```

4. **Generate EDA charts *(optional)*:**
   ```bash
   python src/03_generate_plots.py
   ```

5. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## Evaluation Results (4,000 Test Users)
| Metric | Score |
| :--- | :---: |
| **Precision@5** | 0.0152 |
| **Recall@5** | 0.0118 |
| **MAP@5** | 0.0099 |
