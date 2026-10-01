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
