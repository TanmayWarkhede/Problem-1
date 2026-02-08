def catalog_coverage(recommended, total_movies):
    unique_recs = set()
    for recs in recommended:
        unique_recs.update(recs)
    return len(unique_recs) / total_movies
