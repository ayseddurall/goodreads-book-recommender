import gzip
import json
import os
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

os.makedirs("data/processed", exist_ok=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# Non-content shelf tags to remove during preprocessing
NOISE_SHELVES = {
    "to-read", "currently-reading", "favorites", "owned", "books-i-own",
    "owned-books", "default", "library", "kindle", "ebook", "ebooks",
    "audiobook", "audiobooks", "re-read", "wish-list", "my-books",
    "young-adult", "ya", "ya-fiction", "fiction", "series", "novels"
}


def clean_text(text: str) -> str:
    """Lowercase text, strip HTML/punctuation, remove stopwords, and lemmatize."""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in text.split()
        if tok not in STOP_WORDS and len(tok) > 2
    ]
    return " ".join(tokens)


# 1. Load author ID to name mapping
print("1/4 Loading author metadata...")
author_map = {}
with gzip.open("data/raw/goodreads_book_authors.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        author_map[d["author_id"]] = d["name"]

# 2. Load and filter book metadata
print("2/4 Loading and filtering book metadata...")
raw_book_count = 0
books_list = []

with gzip.open("data/raw/goodreads_books_young_adult.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        raw_book_count += 1
        b = json.loads(line)

        lang = b.get("language_code", "")
        desc = (b.get("description") or "").strip()
        title = (b.get("title") or "").strip()

        # Keep English books with non-empty titles and descriptions
        if lang not in ("eng", "en-US", "en-GB", "") or len(desc) < 30 or not title:
            continue

        authors = [
            author_map[a["author_id"]]
            for a in b.get("authors", [])
            if a.get("author_id") in author_map
        ]

        shelves = [
            s["name"].lower().replace("-", " ")
            for s in b.get("popular_shelves", [])
            if s["name"].lower() not in NOISE_SHELVES
        ][:10]

        books_list.append({
            "book_id": str(b["book_id"]),
            "title": title,
            "authors": ", ".join(authors) if authors else "Unknown",
            "description": desc,
            "shelves": ", ".join(shelves),
            "average_rating": float(b["average_rating"]) if b.get("average_rating") else 0.0,
            "ratings_count": int(b["ratings_count"]) if b.get("ratings_count") else 0
        })

books_df = pd.DataFrame(books_list).drop_duplicates(subset=["book_id"])
valid_book_ids = set(books_df["book_id"])

# 3. Load and filter user-book interactions
print("3/4 Loading and filtering user-book interactions...")
raw_inter_count = 0
interactions_list = []

with gzip.open("data/raw/goodreads_interactions_young_adult.json.gz", "rt", encoding="utf-8") as f:
    for line in f:
        raw_inter_count += 1
        inter = json.loads(line)
        rating = inter.get("rating", 0)
        book_id = str(inter.get("book_id"))

        # Exclude unrated shelved items (rating == 0)
        if rating >= 1 and book_id in valid_book_ids:
            interactions_list.append((str(inter["user_id"]), book_id, int(rating)))

inter_df = pd.DataFrame(interactions_list, columns=["user_id", "book_id", "rating"])
inter_df = inter_df.drop_duplicates(subset=["user_id", "book_id"])

# Sparsity filtering: users with >= 10 positive ratings (rating >= 4) and books with >= 10 ratings
pos_counts = inter_df[inter_df["rating"] >= 4]["user_id"].value_counts()
active_users = set(pos_counts[pos_counts >= 10].index)

book_counts = inter_df["book_id"].value_counts()
popular_books = set(book_counts[book_counts >= 10].index)

inter_clean = inter_df[
    inter_df["user_id"].isin(active_users) & inter_df["book_id"].isin(popular_books)
].copy()

# Sample 4,000 active users with fixed random seed for reproducible evaluation
sampled_users = pd.Series(list(inter_clean["user_id"].unique())).sample(
    n=min(4000, inter_clean["user_id"].nunique()), random_state=42
)
inter_clean = inter_clean[inter_clean["user_id"].isin(sampled_users)].copy()
books_clean = books_df[books_df["book_id"].isin(inter_clean["book_id"].unique())].copy().reset_index(drop=True)

# 4. Apply NLP preprocessing and construct combined content soup (2x weight for authors and shelves)
print("4/4 Applying NLP text preprocessing...")
books_clean["content_soup"] = (
    books_clean["title"].apply(clean_text) + " " +
    (books_clean["authors"].apply(clean_text) + " ") * 2 +
    (books_clean["shelves"].apply(clean_text) + " ") * 2 +
    books_clean["description"].apply(clean_text)
)

books_clean.to_parquet("data/processed/books_clean.parquet", index=False)
inter_clean.to_parquet("data/processed/interactions_clean.parquet", index=False)

print("\n--- DATASET SUMMARY STATISTICS ---")
print(f"Raw Books: {raw_book_count:,} -> Cleaned Books: {len(books_clean):,}")
print(f"Raw Interactions: {raw_inter_count:,} -> Cleaned Interactions: {len(inter_clean):,}")
print(f"Unique Cleaned Users: {inter_clean['user_id'].nunique():,}")
print(f"Positive Interactions (rating >= 4): {(inter_clean['rating'] >= 4).sum():,}")