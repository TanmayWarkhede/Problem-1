import pandas as pd


def get_top_popular_movies(train, movies, top_k=10):
    popularity = (
        train.groupby("movieId")["rating"]
        .count()
        .sort_values(ascending=False)
        .head(top_k)
    )

    top_movies = movies[movies["movieId"].isin(popularity.index)]
    return top_movies[["movieId", "title"]]
