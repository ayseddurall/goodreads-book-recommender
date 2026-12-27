import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Goodreads YA Book Recommender", layout="wide")


@st.cache_resource
def load_resources():
    books_df = pd.read_parquet("data/processed/books_clean.parquet")
    tfidf_mat = load_npz("models/tfidf_matrix.npz")
    artifacts = joblib.load("models/recommender_artifacts.joblib")
    return books_df, tfidf_mat, artifacts


books, tfidf_matrix, artifacts = load_resources()
book_id_to_idx = artifacts["book_id_to_idx"]
idx_to_book_id = artifacts["idx_to_book_id"]
train_dict = artifacts["train_dict"]


def get_recommendations(user_id: str, k: int = 5):
    user_history = train_dict[user_id]
    indices = [book_id_to_idx[bid] for bid, _ in user_history if bid in book_id_to_idx]
    weights = np.array([float(r) for bid, r in user_history if bid in book_id_to_idx])

    user_vectors = tfidf_matrix[indices].toarray()
    user_profile = np.average(user_vectors, axis=0, weights=weights).reshape(1, -1)

    sim_scores = cosine_similarity(user_profile, tfidf_matrix).ravel()

    # Exclude items the user already interacted with in the training set
    for bid, _ in user_history:
        if bid in book_id_to_idx:
            sim_scores[book_id_to_idx[bid]] = -1.0

    top_indices = np.argsort(sim_scores)[::-1][:k]
    results = []
    for idx in top_indices:
        bid = idx_to_book_id[idx]
        book_row = books[books["book_id"] == bid].iloc[0]
        results.append({
            "Title": book_row["title"],
            "Authors": book_row["authors"],
            "Genres / Shelves": book_row["shelves"] if book_row["shelves"] else "N/A",
            "Avg. Rating": round(float(book_row["average_rating"]), 2),
            "Similarity Score": round(float(sim_scores[idx]), 4),
            "Description": book_row["description"][:280] + "..."
        })
    return pd.DataFrame(results), user_history


st.title("Content-Based Book Recommendation System (Goodreads Young Adult)")
st.markdown(
    "Enter a **User ID** below to generate **Top-5 personalized book recommendations** "
    "based on TF-IDF content features and Cosine Similarity."
)

# Sidebar with sample valid User IDs for quick testing and demonstration
st.sidebar.header("Sample Valid User IDs")
sample_ids = list(train_dict.keys())[:10]
st.sidebar.code("\n".join(sample_ids))

user_id_input = st.text_input("Enter User ID:", placeholder="e.g., paste a User ID from the sidebar")

if st.button("Generate Recommendations", type="primary"):
    cleaned_id = user_id_input.strip()
    if not cleaned_id:
        st.warning("Please enter a User ID before generating recommendations.")
    elif cleaned_id not in train_dict:
        st.error(f"Invalid or unknown User ID: '{cleaned_id}'. Please enter a valid User ID from the dataset.")
    else:
        recs_df, history = get_recommendations(cleaned_id, k=5)

        st.subheader(f"Top-5 Recommended Books for User `{cleaned_id}`")
        for rank, row in recs_df.iterrows():
            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"### {rank + 1}. {row['Title']}")
                    st.markdown(f"**Author(s):** {row['Authors']}  |  **Tags/Genres:** `{row['Genres / Shelves']}`")
                    st.write(row["Description"])
                with col2:
                    st.metric("Cosine Similarity", f"{row['Similarity Score']:.4f}")
                    st.caption(f"Goodreads Avg: ⭐ {row['Avg. Rating']}")

        with st.expander("View User's Positively Rated Training History (rating >= 4)"):
            hist_ids = [bid for bid, _ in history[:10]]
            hist_books = books[books["book_id"].isin(hist_ids)][["title", "authors", "shelves", "average_rating"]]
            st.dataframe(hist_books, use_container_width=True)