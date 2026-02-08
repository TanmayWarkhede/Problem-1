from .popularity import get_top_popular_movies
from .collaborative import user_user_cf


def hybrid_recommend(train, user_item_matrix, movies, user_id, top_k=10):
    cf_movies = user_user_cf(user_item_matrix, user_id, top_k)
    popular_movies = get_top_popular_movies(train, movies, top_k)

    hybrid_ids = list(cf_movies)[:5] + list(popular_movies["movieId"])[:5]
    hybrid_ids = list(dict.fromkeys(hybrid_ids))[:top_k]

    return movies[movies["movieId"].isin(hybrid_ids)][["movieId", "title"]]
