# src/models/train.py
"""
Run this to retrain the full recommendation engine from scratch.

Usage:
    python -m src.models.train

What it does:
    1. Loads raw CSVs from data/raw/
    2. Cleans and merges the data
    3. Builds all 4 similarity matrices
    4. Runs MLflow experiments with different weight configs
    5. Saves the best model to models/
"""
import os
import json
import joblib
import mlflow
from datetime import datetime

from src.data.preprocess import load_and_merge, clean, build_similarity_matrices
from src.models.recommender import CineTrackRecommender


# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = "data/raw"
MODELS_DIR = "models"
# Use a few known movie IDs from your dataset to evaluate configs
TEST_WATCHED_IDS = [27205, 603, 157336]   # ← update with real IDs from your df

CONFIGS = [
    {
        "name": "content-heavy",
        "w_content": 0.6, "w_genre": 0.2, "w_director": 0.1, "w_year": 0.1,
        "w_similarity": 0.7, "w_vote": 0.2, "w_popularity": 0.1,
    },
    {
        "name": "genre-balanced",
        "w_content": 0.4, "w_genre": 0.3, "w_director": 0.2, "w_year": 0.1,
        "w_similarity": 0.6, "w_vote": 0.3, "w_popularity": 0.1,
    },
    {
        "name": "popularity-boost",
        "w_content": 0.4, "w_genre": 0.2, "w_director": 0.2, "w_year": 0.2,
        "w_similarity": 0.5, "w_vote": 0.2, "w_popularity": 0.3,
    },
    {
        "name": "director-focused",
        "w_content": 0.4, "w_genre": 0.15, "w_director": 0.35, "w_year": 0.1,
        "w_similarity": 0.7, "w_vote": 0.2, "w_popularity": 0.1,
    },
]
# ─────────────────────────────────────────────────────────────────────────────


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Step 1: Load and clean data ───────────────────────────────
    print("\n📂 Loading data...")
    df_raw = load_and_merge(
        f"{DATA_DIR}/tmdb_5000_movies.csv",
        f"{DATA_DIR}/tmdb_5000_credits.csv"
    )
    df = clean(df_raw)

    # ── Step 2: Build similarity matrices ────────────────────────
    print("\n🔧 Building similarity matrices...")
    similarity_matrices = build_similarity_matrices(df)

    # ── Step 3: MLflow experiments ────────────────────────────────
    print("\n🧪 Running MLflow experiments...")
    mlflow.set_experiment("cinetrack-recommender")

    best_score      = -1
    best_config     = None
    best_recommender = None

    for config in CONFIGS:
        with mlflow.start_run(run_name=config["name"]):
            mlflow.log_params({k: v for k, v in config.items() if k != "name"})

            rec = CineTrackRecommender(
                df=df,
                similarity_matrices=similarity_matrices,
                w_content    = config["w_content"],
                w_genre      = config["w_genre"],
                w_director   = config["w_director"],
                w_year       = config["w_year"],
                w_similarity = config["w_similarity"],
                w_vote       = config["w_vote"],
                w_popularity = config["w_popularity"],
            )

            metrics = rec.evaluate(TEST_WATCHED_IDS, top_n=10)
            mlflow.log_metrics(metrics)

            print(f"  {config['name']:20} → avg_vote: {metrics['avg_vote']:.4f}")

            if metrics["avg_vote"] > best_score:
                best_score       = metrics["avg_vote"]
                best_config      = config
                best_recommender = rec

    # ── Step 4: Save best model ───────────────────────────────────
    print(f"\n💾 Saving best model: {best_config['name']}")

    joblib.dump(df,                              f"{MODELS_DIR}/recommender_df.pkl")
    joblib.dump(similarity_matrices["content"],  f"{MODELS_DIR}/content_similarity.pkl")
    joblib.dump(similarity_matrices["genre"],    f"{MODELS_DIR}/genre_similarity.pkl")
    joblib.dump(similarity_matrices["director"], f"{MODELS_DIR}/director_similarity.pkl")
    joblib.dump(similarity_matrices["year"],     f"{MODELS_DIR}/year_similarity.pkl")

    metadata = {
        "trained_at":      datetime.now().isoformat(),
        "best_config":     best_config["name"],
        "weights":         best_config,
        "avg_vote_metric": best_score,
        "n_movies":        len(df),
    }
    with open(f"{MODELS_DIR}/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"✅ Done. Model saved to {MODELS_DIR}/")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    train()