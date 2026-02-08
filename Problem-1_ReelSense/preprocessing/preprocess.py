import pandas as pd
import os


DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data")


def load_data():
    ratings = pd.read_csv(os.path.join(DATA_PATH, "ratings.csv"))
    movies = pd.read_csv(os.path.join(DATA_PATH, "movies.csv"))
    tags = pd.read_csv(os.path.join(DATA_PATH, "tags.csv"))
    links = pd.read_csv(os.path.join(DATA_PATH, "links.csv"))

    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")

    return ratings, movies, tags, links


def train_test_split_leave_last(ratings):
    ratings = ratings.sort_values(["userId", "timestamp"])
    test = ratings.groupby("userId").tail(1)
    train = ratings.drop(test.index)
    return train, test


def create_user_item_matrix(train):
    return train.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
