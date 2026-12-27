import matplotlib.pyplot as plt
import pandas as pd

# Load processed datasets
books = pd.read_parquet("data/processed/books_clean.parquet")
interactions = pd.read_parquet("data/processed/interactions_clean.parquet")

plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=300)

# Panel A: Rating Distribution (1-5 Stars)
rating_counts = interactions["rating"].value_counts().sort_index()
bars1 = axes[0].bar(
    rating_counts.index.astype(str),
    rating_counts.values,
    color="#2B5B84",
    edgecolor="black",
    width=0.55
)
axes[0].set_title("(a) User Rating Distribution (Cleaned Dataset)", fontweight="bold", pad=12)
axes[0].set_xlabel("Rating (Stars)")
axes[0].set_ylabel("Number of Interactions")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
axes[0].set_ylim(0, rating_counts.max() * 1.15)

for bar in bars1:
    h = bar.get_height()
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        h + rating_counts.max() * 0.02,
        f"{int(h):,}",
        ha="center",
        va="bottom",
        fontsize=9.5
    )

# Panel B: Top 10 Most Frequent Content Shelves/Tags
all_shelves = (
    books["shelves"]
    .dropna()
    .str.split(", ")
    .explode()
)
exclude_tags = {"to buy", "to-buy", "arc", "arcs"}
all_shelves = all_shelves[(all_shelves != "") & (~all_shelves.isin(exclude_tags))]
top_shelves = all_shelves.value_counts().head(10).sort_values(ascending=True)

bars2 = axes[1].barh(
    top_shelves.index,
    top_shelves.values,
    color="#3B7EA1",
    edgecolor="black",
    height=0.65
)
axes[1].set_title("(b) Top-10 Popular Content Shelves / Tags", fontweight="bold", pad=12)
axes[1].set_xlabel("Number of Books")
axes[1].grid(axis="x", linestyle="--", alpha=0.4)
axes[1].set_xlim(0, top_shelves.max() * 1.18)

for bar in bars2:
    w = bar.get_width()
    axes[1].text(
        w + top_shelves.max() * 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{int(w):,}",
        ha="left",
        va="center",
        fontsize=9.5
    )

plt.tight_layout(pad=2.0)
plt.savefig("eda_charts.png", dpi=300, bbox_inches="tight")
print("Saved high-resolution EDA figure to 'eda_charts.png'.")