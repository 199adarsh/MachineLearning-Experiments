# Kaggle Dataset: https://www.kaggle.com/datasets/shubhammehta21/movie-lens-small-latest-dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load datasets
ratings = pd.read_csv("ratings.csv", sep=None, engine="python")
movies = pd.read_csv("movies.csv")

# 2. Remove extra spaces from column names
ratings.columns = ratings.columns.str.strip()
movies.columns = movies.columns.str.strip()

# 3. Check required columns
required_ratings = {"userId", "movieId", "rating"}
required_movies = {"movieId", "title"}

if not required_ratings.issubset(ratings.columns):
    raise ValueError("Required columns missing in ratings.csv")

if not required_movies.issubset(movies.columns):
    raise ValueError("Required columns missing in movies.csv")

print("Ratings columns:", ratings.columns.tolist())
print("Movies columns:", movies.columns.tolist())

# 4. Create user-item rating matrix
matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

# 5. Calculate user-user cosine similarity
similarity = cosine_similarity(matrix)

# 6. Convert similarity matrix to DataFrame
similarity_df = pd.DataFrame(
    similarity,
    index=matrix.index,
    columns=matrix.index
)

# 7. Select the first user
user_id = matrix.index[0]

# 8. Find top 5 similar users
similar_users = (
    similarity_df.loc[user_id]
    .drop(index=user_id)
    .sort_values(ascending=False)
    .head(5)
)

print("\nSelected User ID:", user_id)
print("User-Item Matrix Shape:", matrix.shape)
print("Similarity Matrix Shape:", similarity_df.shape)
print("\nTop 5 Similar Users:")
print(similar_users)

# 9. Find movies already watched by the selected user
watched_movies = set(
    ratings.loc[ratings["userId"] == user_id, "movieId"]
)

# 10. Collect ratings from similar users
candidate_ratings = ratings[
    ratings["userId"].isin(similar_users.index)
    & ~ratings["movieId"].isin(watched_movies)
].copy()

# 11. Calculate average rating for each candidate movie
recommendations = (
    candidate_ratings.groupby("movieId")["rating"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

# 12. Add movie titles
recommendations = recommendations.merge(
    movies[["movieId", "title"]],
    on="movieId",
    how="left"
)

recommendations = recommendations[
    ["movieId", "title", "rating"]
]

recommendations = recommendations.rename(
    columns={"rating": "average_rating"}
)

print("\nTop 10 Recommended Movies:")
print(recommendations.to_string(index=False))

# 13. Save bar chart
if not recommendations.empty:
    plt.figure(figsize=(10, 6))
    plt.barh(
        recommendations["title"],
        recommendations["average_rating"]
    )
    plt.gca().invert_yaxis()
    plt.xlabel("Average Rating")
    plt.ylabel("Movie")
    plt.title("Top 10 Recommended Movies")
    plt.tight_layout()
    plt.savefig("recommendations.png")
    plt.close()

# 14. Save user similarity heatmap
display_count = min(10, len(similarity_df))

plt.figure(figsize=(8, 6))
plt.imshow(
    similarity_df.iloc[:display_count, :display_count],
    cmap="viridis"
)
plt.colorbar(label="Cosine Similarity")
plt.title("User Similarity Heatmap")
plt.xlabel("User")
plt.ylabel("User")
plt.tight_layout()
plt.savefig("similarity_heatmap.png")
plt.close()

# 15. Display successful execution
print("\nGraphs saved: recommendations.png, similarity_heatmap.png")
print("Program executed successfully.")


# --- Summary ---
# This program builds a movie recommender using User-Based Collaborative
# Filtering. It finds users with similar taste and suggests top 10 new movies.
#
# Important Functions:
# - pd.read_csv()       : Loads user ratings (ratings.csv) and titles (movies.csv).
# - pivot_table()       : Turns ratings into a table (rows = users, columns = movies).
# - cosine_similarity() : Measures how similar users' movie tastes are.
# - groupby().mean()    : Calculates average rating for unseen movies from top 5 similar users.
# - merge()             : Adds movie names to the recommended movie IDs.
# - plt.barh() / plt.imshow(): Saves bar chart and user similarity heatmap images.
