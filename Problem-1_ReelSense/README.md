# ReelSense – Explainable Movie Recommender

## Dataset
MovieLens Latest Small (100K ratings)

## Models Implemented
- Popularity-Based
- User-User Collaborative Filtering
- Hybrid (Content + CF)

## Explainability
Recommendations are explained using shared genres and user history.

## Metrics
- Precision@K, Recall@K, NDCG@K
- Intra-List Diversity

## Run
```bash
pip install -r requirements.txt
python app.py
