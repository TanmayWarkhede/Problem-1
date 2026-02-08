import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def user_user_cf(user_item_matrix, user_id, top_k=10):
    similarity = cosine_similarity(user_item_matrix)
    sim_df = similarity[user_id - 1]

    weighted_sum = np.dot(sim_df, user_item_matrix.values)
    scores = weighted_sum / (np.abs(sim_df).sum() + 1e-9)

    user_scores = scores
    movie_indices = np.argsort(user_scores)[::-1]

    return user_item_matrix.columns[movie_indices][:top_k]
