import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing.preprocess import load_data, train_test_split_leave_last, create_user_item_matrix
from models.popularity import get_top_popular_movies
from models.hybrid import hybrid_recommend
from explainability.explain import generate_explanation
from evaluation.ranking_metrics import precision_at_k, recall_at_k
from evaluation.diversity_metrics import catalog_coverage


# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="🎬 ReelSense",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 ReelSense: Explainable Movie Recommender")
st.markdown("Hybrid Recommendations • Diversity Optimization • Explainable AI")

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_all():
    ratings, movies, tags, links = load_data()
    train, test = train_test_split_leave_last(ratings)
    user_item_matrix = create_user_item_matrix(train)
    return ratings, movies, train, test, user_item_matrix

ratings, movies, train, test, user_item_matrix = load_all()


# -------------------------------
# Sidebar Controls
# -------------------------------
st.sidebar.header("⚙️ Controls")

user_id = st.sidebar.selectbox(
    "Select User ID",
    sorted(ratings["userId"].unique())
)

top_k = st.sidebar.slider("Top K Recommendations", 5, 20, 10)

model_type = st.sidebar.selectbox(
    "Model Type",
    ["Hybrid", "Popularity"]
)


# -------------------------------
# Layout Columns
# -------------------------------
col1, col2 = st.columns([2, 1])

# -------------------------------
# Recommendations Section
# -------------------------------
with col1:
    st.subheader("🎯 Recommendations")

    if model_type == "Hybrid":
        recs = hybrid_recommend(train, user_item_matrix, movies, user_id, top_k)
    else:
        recs = get_top_popular_movies(train, movies, top_k)

    for _, row in recs.iterrows():
        st.markdown(f"### 🎥 {row['title']}")
        st.caption(generate_explanation(user_id, row["title"]))
        st.divider()

# -------------------------------
# Metrics Section
# -------------------------------
with col2:
    st.subheader("📊 Evaluation")

    actual = test[test["userId"] == user_id]["movieId"].tolist()
    predicted = recs["movieId"].tolist()

    if len(actual) > 0:
        precision = precision_at_k(actual, predicted, top_k)
        recall = recall_at_k(actual, predicted, top_k)
    else:
        precision = 0
        recall = 0

    coverage = catalog_coverage([predicted], len(movies))

    st.metric("Precision@K", f"{precision:.3f}")
    st.metric("Recall@K", f"{recall:.3f}")
    st.metric("Catalog Coverage", f"{coverage:.3f}")


# -------------------------------
# EDA Section
# -------------------------------
st.subheader("📈 Exploratory Data Analysis")

eda_col1, eda_col2 = st.columns(2)

with eda_col1:
    st.markdown("### Rating Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(ratings["rating"], bins=10, ax=ax1)
    st.pyplot(fig1)

with eda_col2:
    st.markdown("### User Activity")
    user_activity = ratings.groupby("userId").size()
    fig2, ax2 = plt.subplots()
    sns.histplot(user_activity, bins=30, ax=ax2)
    st.pyplot(fig2)



