# ----------------------------------------------------------
# Recommendation System using Matrix Factorization (SVD)
# Dataset: MovieLens 100k
# Pure Python (numpy + pandas)
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# 1. Load MovieLens 100k dataset
# ----------------------------------------------------------
# Download from: http://files.grouplens.org/datasets/movielens/ml-100k/u.data
# Save as 'u.data.text' in the same folder as this script
columns = ['user_id', 'item_id', 'rating', 'timestamp']
ratings = pd.read_csv('u.data.text', sep='\t', names=columns, engine='python')
ratings = ratings.drop('timestamp', axis=1)

print("Number of ratings:", len(ratings))
print(ratings.head())

# ----------------------------------------------------------
# 2. Create user-item matrix
# ----------------------------------------------------------
user_item_matrix = ratings.pivot(index='user_id', columns='item_id', values='rating').fillna(0)
R = user_item_matrix.values
user_ids = user_item_matrix.index
item_ids = user_item_matrix.columns

print("\nUser-Item matrix shape:", R.shape)

# ----------------------------------------------------------
# 3. Perform SVD (Matrix Factorization)
# ----------------------------------------------------------
from numpy.linalg import svd

# Center the matrix by subtracting user means
user_ratings_mean = np.mean(R, axis=1).reshape(-1,1)
R_demeaned = R - user_ratings_mean

# Compute SVD
U, sigma, Vt = svd(R_demeaned, full_matrices=False)
Sigma = np.diag(sigma)

# Reconstruct ratings (approximation)
k = 20  # Number of latent factors
R_pred = np.dot(np.dot(U[:, :k], Sigma[:k, :k]), Vt[:k, :]) + user_ratings_mean

preds_df = pd.DataFrame(R_pred, index=user_ids, columns=item_ids)

# ----------------------------------------------------------
# 4. Function to recommend top-N movies for a user
# ----------------------------------------------------------
def recommend_movies(preds_df, user_id, original_ratings, num_recommendations=5):
    user_row = preds_df.loc[user_id].sort_values(ascending=False)
    already_rated = original_ratings[original_ratings['user_id'] == user_id]['item_id'].tolist()
    recommendations = [movie for movie in user_row.index if movie not in already_rated][:num_recommendations]
    return recommendations

# Example: Top 5 recommendations for user 196
top_5_movies = recommend_movies(preds_df, user_id=196, original_ratings=ratings, num_recommendations=5)
print("\nTop 5 recommended movie IDs for user 196:", top_5_movies)

# ----------------------------------------------------------
# 5. Visualize the predicted ratings distribution
# ----------------------------------------------------------
plt.figure(figsize=(8,5))
sns.histplot(R_pred.flatten(), bins=30, kde=True, color='skyblue')
plt.xlabel("Predicted Ratings")
plt.ylabel("Frequency")
plt.title("Distribution of Predicted Ratings")
plt.show()
