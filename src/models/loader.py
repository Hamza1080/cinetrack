# src/models/loader.py
import joblib
import json
from functools import lru_cache
from src.models.recommender import CineTrackRecommender


@lru_cache(maxsize=1)
def load_recommender() -> CineTrackRecommender:
    """
    Load the trained model from disk.
    lru_cache means this runs exactly once — the model
    stays in memory for all future requests.
    """
    print("📦 Loading recommender model...")

    df           = joblib.load("models/recommender_df.pkl")
    content_sim  = joblib.load("models/content_similarity.pkl")
    genre_sim    = joblib.load("models/genre_similarity.pkl")
    director_sim = joblib.load("models/director_similarity.pkl")
    year_sim     = joblib.load("models/year_similarity.pkl")

    with open("models/model_metadata.json") as f:
        metadata = json.load(f)

    weights = metadata["weights"]

    return CineTrackRecommender(
        df=df,
        similarity_matrices={
            "content":  content_sim,
            "genre":    genre_sim,
            "director": director_sim,
            "year":     year_sim,
        },
        w_content    = weights["w_content"],
        w_genre      = weights["w_genre"],
        w_director   = weights["w_director"],
        w_year       = weights["w_year"],
        w_similarity = weights["w_similarity"],
        w_vote       = weights["w_vote"],
        w_popularity = weights["w_popularity"],
    )