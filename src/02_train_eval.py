import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("models", exist_ok=True)

books = pd.read_parquet("data/processed/books_clean.parquet")
interactions = pd.read_parquet("data/processed/interactions_clean.parquet")

# Book ID <-> matrix row index mappings
book_id_to_idx = {bid: idx for idx, bid in enumerate(books["book_id"])}
idx_to_book_id = {idx: bid for idx, bid in enumerate(books["book_id"])}

# 1. Feature Vectorization using TF-IDF
print("1/3 Building TF-IDF feature matrix...")
vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2)
tfidf_matrix = vectorizer.fit_transform(books["content_soup"])

# 2. Per-User 80/20 Train-Test Split on positive interactions (rating >= 4)
print("2/3 Performing per-user 80/20 train/test split...")
pos_inter = interactions[interactions["rating"] >= 4].copy()
all_seen_by_user = interactions.groupby("user_id")["book_id"].apply(set).to_dict()

train_dict = {}
test_dict = {}
rng = np.random.default_rng(42)

for user_id, group in pos_inter.groupby("user_id"):
    items = group[["book_id", "rating"]].values
    if len(items) < 5:
        continue
    perm = rng.permutation(len(items))
    split_point = max(1, int(len(items) * 0.8))
    train_items = items[perm[:split_point]]
    test_items = items[perm[split_point:]]
    if len(test_items) > 0:
        train_dict[user_id] = train_items
        test_dict[user_id] = set(test_items[:, 0])


def recommend_top_k(user_id: str, k: int = 5):
    """Generate Top-K content-based recommendations for a given user ID."""
    if user_id not in train_dict:
        return []

    # Build rating-weighted user profile vector from training interactions
    user_history = train_dict[user_id]
    indices = [book_id_to_idx[bid] for bid, _ in user_history if bid in book_id_to_idx]
    weights = np.array([float(r) for bid, r in user_history if bid in book_id_to_idx]).reshape(-1, 1)

    if not indices:
        return []

    user_vectors = tfidf_matrix[indices].toarray()
    user_profile = np.average(user_vectors, axis=0, weights=weights.ravel()).reshape(1, -1)

    # Compute Cosine Similarity between user profile and all books
    sim_scores = cosine_similarity(user_profile, tfidf_matrix).ravel()

    # Exclude books already interacted with in the training set
    train_seen = {bid for bid, _ in user_history}
    for bid in train_seen:
        if bid in book_id_to_idx:
            sim_scores[book_id_to_idx[bid]] = -1.0

    top_indices = np.argsort(sim_scores)[::-1][:k]
    return [(idx_to_book_id[i], float(sim_scores[i])) for i in top_indices]


# 3. Performance Evaluation (Precision@5, Recall@5, MAP@5)
print("3/3 Evaluating model on test set (Precision@5, Recall, MAP)...")
precisions, recalls, aps = [], [], []

for user_id, ground_truth in test_dict.items():
    recs = recommend_top_k(user_id, k=5)
    rec_ids = [bid for bid, _ in recs]

    hits = 0
    sum_precisions = 0.0
    for rank, bid in enumerate(rec_ids, start=1):
        if bid in ground_truth:
            hits += 1
            sum_precisions += hits / rank

    precisions.append(hits / 5.0)
    recalls.append(hits / len(ground_truth))
    aps.append(sum_precisions / min(len(ground_truth), 5))

print("\n--- MODEL EVALUATION RESULTS (TEST SET) ---")
print(f"Evaluated Test Users : {len(test_dict)}")
print(f"Precision@5          : {np.mean(precisions):.4f}")
print(f"Recall@5             : {np.mean(recalls):.4f}")
print(f"MAP@5                : {np.mean(aps):.4f}")

# Save artifacts for the GUI application
save_npz("models/tfidf_matrix.npz", tfidf_matrix)
joblib.dump({
    "book_id_to_idx": book_id_to_idx,
    "idx_to_book_id": idx_to_book_id,
    "train_dict": train_dict,
    "all_seen_by_user": all_seen_by_user
}, "models/recommender_artifacts.joblib")
print("\nModel artifacts successfully saved to 'models/'.")