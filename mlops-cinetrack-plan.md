# 🎬 MLOps Learning Plan — Build CineTrack
### A Movie Watchlist, Tracker & Recommendation Engine with Public Portfolio
**Duration:** ~9 Weeks | **Level:** Medium | **AWS:** Free Tier Only 💸

---

## 🎯 What You're Building

**CineTrack** — Your personal movie universe, powered by ML and deployed on AWS.

A real, deployed web application where you can:
- 🔍 **Search** any movie (via TMDB free API — 700,000+ movies)
- ➕ **Add** movies to your watchlist
- ✅ **Mark as Watched** with a personal star rating + review
- 🤖 **Get ML Recommendations** based on what you've actually watched
- 🎭 **See Your Taste Profile** — "You're 73% into Psychological Thrillers"
- 🌐 **Share a Public Portfolio** page showing your movie personality
- ⏰ **Reminders** for movies you've been meaning to watch (via Lambda)

This isn't a toy tutorial project. It's something you'd actually use.
You can share your CineTrack public profile link with friends or recruiters.

---

## 🗺️ Architecture (100% Free Tier)

```
┌─────────────────────────────────────────────────────────────┐
│                       YOUR LAPTOP                            │
│  Develop → Test → Push to GitHub                            │
└──────────────────────────┬──────────────────────────────────┘
                           │ git push
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                GITHUB ACTIONS (CI/CD)                        │
│  Run tests → Build → SSH into EC2 → Deploy                  │
└──────────────────────────┬──────────────────────────────────┘
                           │ deploy via SSH
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                      AWS FREE TIER                           │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │         EC2 t2.micro (FastAPI App)                     │ │
│  │                                                        │ │
│  │  GET  /movies/search        → TMDB API proxy           │ │
│  │  POST /watchlist/add        → Add to DynamoDB          │ │
│  │  PUT  /watchlist/watched    → Mark watched + rating    │ │
│  │  GET  /recommend/{user_id}  → ML recommendations      │ │
│  │  GET  /profile/{username}   → Public portfolio page    │ │
│  └────────────────────────────────────────────────────────┘ │
│               │                │               │            │
│               ▼                ▼               ▼            │
│  ┌─────────────────┐ ┌──────────────┐ ┌────────────────┐  │
│  │   DynamoDB      │ │      S3      │ │    Lambda      │  │
│  │  (Free Tier)    │ │ (Free Tier)  │ │  (Free Tier)   │  │
│  │                 │ │              │ │                │  │
│  │ Users table     │ │ /models      │ │ Daily reminder │  │
│  │ Watchlists      │ │   └─rec_     │ │ job (EventBr.) │  │
│  │ Reviews         │ │     model.   │ │ Retraining     │  │
│  │ Profiles        │ │     pkl      │ │ trigger        │  │
│  └─────────────────┘ │ /profiles   │ └────────────────┘  │
│                       │   └─avatars │                      │
│                       └─────────────┘                      │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │   CloudWatch: Logs + 10 Free Metrics + 10 Free Alarms  │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

---

## 💸 AWS Free Tier — What You Have

This plan uses **zero paid services**. Here's what the free tier gives you:

| Service | Free Tier Allowance | How We Use It |
|---|---|---|
| **EC2 t2.micro** | 750 hrs/month (1 yr) | Run FastAPI 24/7 |
| **S3** | 5GB + 20K GETs + 2K PUTs | Store ML models, profile pics |
| **DynamoDB** | 25GB + 25 R/W units forever | Watchlists, users, reviews |
| **Lambda** | 1M requests + 400K GB-sec/mo forever | Reminders, background jobs |
| **CloudWatch** | 10 metrics, 10 alarms, 5GB logs (1 yr) | Monitoring |
| **ECR** | 500MB storage/month (1 yr) | Docker image storage |
| **SNS** | 1M publishes/month (1 yr) | Reminder notifications |
| **EventBridge** | 14M events/month forever | Schedule Lambda jobs |
| **TMDB API** | Free, unlimited | Movie data |

**Total monthly cost: $0.00** (within free tier limits)

> ⚠️ **Set a billing alarm on Day 1.** If you accidentally leave something running:
> ```bash
> aws budgets create-budget --account-id YOUR_ACCOUNT_ID \
>   --budget '{"BudgetName":"ZeroCostAlert","BudgetLimit":{"Amount":"5","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
>   --notifications-with-subscribers '[{"Notification":{"NotificationType":"ACTUAL","ComparisonOperator":"GREATER_THAN","Threshold":80},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"your@email.com"}]}]'
> ```

---

## 🧱 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Movie Data | TMDB API (free) | 700K+ movies, cast, genres, posters |
| Database | AWS DynamoDB | NoSQL, massive free tier, fast |
| ML Model | scikit-learn (content-based filtering) | Cosine similarity on movie features |
| Experiment Tracking | MLflow (local) | Track different recommendation configs |
| Model Storage | AWS S3 | Central model artifact storage |
| API | FastAPI + Uvicorn | Async, auto-docs, Pydantic validation |
| Frontend | Jinja2 templates (server-rendered HTML) | No separate React app to manage |
| Container | Docker | Reproducible, same env everywhere |
| Compute | EC2 t2.micro | Free tier, sufficient for this app |
| CI/CD | GitHub Actions + SSH | Free, deploys directly to EC2 |
| Background Jobs | AWS Lambda + EventBridge | Serverless, free tier is huge |
| Monitoring | CloudWatch | Native AWS, free tier is enough |
| Notifications | AWS SNS | Email/SMS reminders (free tier) |

---

## 📅 Phase-by-Phase Learning Plan

---

## PHASE 1 — Foundations + Project Setup (Days 1–8)

### 🎯 Goal
Understand what MLOps is, set up the project structure, and connect to TMDB API.

### 📖 What Is MLOps?

MLOps is what happens when you stop treating your ML project as a science experiment and start treating it as software.

The core problem: your trained model works on your laptop. Does it work in 6 months? When the data changes? When 100 people use it simultaneously? When it needs to be updated?

**The ML Lifecycle you're automating:**
```
1. Data Collection (TMDB movies + user ratings)
         ↓
2. Feature Engineering (genres, cast, plot keywords → vectors)
         ↓
3. Model Training (cosine similarity / matrix factorization)
         ↓
4. Evaluation (does it recommend good movies?)
         ↓
5. Deployment (FastAPI on EC2)
         ↓
6. Monitoring (are recommendations being used? are users rating highly?)
         ↓
7. Retrain when model gets stale → back to step 1
```

### 🛠️ Project Structure

```
cinetrack/
├── data/
│   ├── raw/
│   │   └── movies_metadata.csv     # From TMDB or Kaggle IMDB dataset
│   └── processed/
│       └── movie_features.pkl      # Feature vectors for recommendations
├── notebooks/
│   └── 01_exploration.ipynb        # Understand the data
│   └── 02_recommendation_model.ipynb
├── src/
│   ├── data/
│   │   ├── tmdb_client.py          # TMDB API wrapper
│   │   └── preprocess.py           # Build feature vectors
│   ├── models/
│   │   ├── recommender.py          # Recommendation engine
│   │   └── taste_profile.py        # Taste profile generator
│   └── db/
│       ├── dynamo.py               # DynamoDB operations
│       └── schemas.py              # Data models
├── api/
│   ├── main.py                     # FastAPI app
│   ├── routers/
│   │   ├── movies.py               # /movies/* routes
│   │   ├── watchlist.py            # /watchlist/* routes
│   │   ├── recommendations.py      # /recommend/* routes
│   │   └── profile.py              # /profile/* routes
│   ├── dependencies.py             # DI: DB, model, TMDB client
│   └── templates/                  # HTML templates (Jinja2)
│       ├── base.html
│       ├── profile.html            # Public portfolio page
│       └── watchlist.html
├── lambda/
│   └── reminder_job.py             # Lambda function code
├── tests/
│   ├── test_recommender.py
│   ├── test_api.py
│   └── test_dynamo.py
├── .github/
│   └── workflows/
│       └── deploy.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

### 🎬 TMDB API Setup

Sign up free at [themoviedb.org](https://www.themoviedb.org/) → Settings → API → Request API Key.

```python
# src/data/tmdb_client.py
import httpx
from functools import lru_cache
from typing import Optional
import os

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

class TMDBClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = httpx.AsyncClient(
            base_url=TMDB_BASE_URL,
            params={"api_key": api_key},
            timeout=10.0
        )
    
    async def search_movies(self, query: str, page: int = 1) -> dict:
        response = await self.client.get("/search/movie", params={
            "query": query,
            "page": page,
            "include_adult": False
        })
        response.raise_for_status()
        return response.json()
    
    async def get_movie_details(self, movie_id: int) -> dict:
        """Get full details including genres, cast, keywords."""
        response = await self.client.get(f"/movie/{movie_id}", params={
            "append_to_response": "credits,keywords"
        })
        response.raise_for_status()
        return response.json()
    
    async def get_popular_movies(self) -> dict:
        response = await self.client.get("/movie/popular")
        response.raise_for_status()
        return response.json()
    
    def get_poster_url(self, poster_path: Optional[str]) -> Optional[str]:
        if poster_path:
            return f"{TMDB_IMAGE_BASE}{poster_path}"
        return None

@lru_cache(maxsize=1)
def get_tmdb_client() -> TMDBClient:
    return TMDBClient(api_key=os.environ["TMDB_API_KEY"])
```

### ✅ Phase 1 Checkpoint
- [ ] GitHub repo created with the structure above
- [ ] TMDB API key obtained and working
- [ ] You can search for a movie and print its genres, cast, and plot keywords
- [ ] You understand the ML lifecycle and can draw it from memory

---

## PHASE 2 — The ML Recommendation Engine (Days 8–18)

### 🎯 Goal
Build a recommendation engine that gets smarter as you log more watched movies.

### 📖 How Content-Based Filtering Works

Instead of needing thousands of users (collaborative filtering), content-based filtering works with just **your** watch history.

The idea:
1. Represent every movie as a vector of features (genres, cast, keywords, etc.)
2. When you mark a movie as watched, it defines your "taste vector"
3. Recommendations = movies whose vectors are most similar to your taste

```
Movie: "Inception"
Feature vector: [sci-fi=1, thriller=1, action=1, drama=0, comedy=0,
                 nolan=1, dicaprio=1, mindbending=1, ...]

Your watched: [Inception, The Matrix, Interstellar, Memento]
Your taste vector = average of those movie vectors

Recommendation = movies with highest cosine_similarity(movie_vec, your_taste_vec)
```

### 🛠️ Building the Feature Matrix

```python
# src/data/preprocess.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import boto3
import os

def build_movie_features(movies_df: pd.DataFrame) -> tuple:
    """
    Build feature matrix from movie metadata.
    
    Features used:
    - Genres (one-hot encoded)
    - Top 3 cast members (TF-IDF)
    - Director (TF-IDF)
    - Plot keywords (TF-IDF)
    - Overview/description (TF-IDF)
    """
    
    # 1. Genre features (binary)
    mlb = MultiLabelBinarizer()
    genre_features = mlb.fit_transform(movies_df["genres"].apply(
        lambda x: [g["name"] for g in x] if isinstance(x, list) else []
    ))
    
    # 2. Text soup: combine cast, director, keywords, overview
    def build_soup(row):
        cast = " ".join([c["name"].replace(" ", "") 
                        for c in row.get("cast", [])[:3]])
        director = row.get("director", "").replace(" ", "")
        keywords = " ".join([k["name"].replace(" ", "") 
                            for k in row.get("keywords", [])])
        overview = row.get("overview", "")
        
        # Repeat director and cast to give them more weight
        return f"{cast} {cast} {director} {director} {keywords} {overview}"
    
    movies_df["soup"] = movies_df.apply(build_soup, axis=1)
    
    # 3. TF-IDF on the text soup
    tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
    text_features = tfidf.fit_transform(movies_df["soup"])
    
    # 4. Combine genre + text features
    import scipy.sparse as sp
    combined_features = sp.hstack([
        genre_features,
        text_features
    ])
    
    return combined_features, mlb, tfidf, movies_df["tmdb_id"].tolist()

def save_features_to_s3(features, mlb, tfidf, movie_ids, bucket: str):
    """Save all model artifacts to S3."""
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save feature matrix
        joblib.dump(features, f"{tmpdir}/movie_features.pkl")
        joblib.dump(mlb, f"{tmpdir}/genre_encoder.pkl")
        joblib.dump(tfidf, f"{tmpdir}/tfidf_vectorizer.pkl")
        joblib.dump(movie_ids, f"{tmpdir}/movie_ids.pkl")
        
        s3 = boto3.client("s3")
        for fname in ["movie_features.pkl", "genre_encoder.pkl", 
                      "tfidf_vectorizer.pkl", "movie_ids.pkl"]:
            s3.upload_file(
                f"{tmpdir}/{fname}",
                bucket,
                f"models/recommender/{fname}"
            )
    
    print(f"✅ Saved model artifacts to s3://{bucket}/models/recommender/")
```

### 🤖 The Recommendation Engine

```python
# src/models/recommender.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import scipy.sparse as sp
import joblib
import boto3
import os
from functools import lru_cache

class CineTrackRecommender:
    def __init__(self, features_matrix, movie_ids: list, tfidf, mlb):
        self.features = features_matrix   # shape: (n_movies, n_features)
        self.movie_ids = movie_ids         # list of TMDB IDs
        self.id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}
        self.tfidf = tfidf
        self.mlb = mlb
    
    def recommend(self, watched_movie_ids: list, n: int = 10) -> list:
        """
        Given a list of watched movie IDs, return top N recommendations.
        """
        if not watched_movie_ids:
            return []
        
        # Get feature vectors for watched movies
        valid_ids = [mid for mid in watched_movie_ids if mid in self.id_to_idx]
        if not valid_ids:
            return []
        
        watched_indices = [self.id_to_idx[mid] for mid in valid_ids]
        watched_vectors = self.features[watched_indices]
        
        # Taste vector = mean of all watched movie vectors
        taste_vector = watched_vectors.mean(axis=0)
        
        # Compute similarity with ALL movies
        similarities = cosine_similarity(taste_vector, self.features)[0]
        
        # Exclude already-watched movies
        for idx in watched_indices:
            similarities[idx] = -1
        
        # Get top N indices
        top_indices = np.argsort(similarities)[::-1][:n]
        
        return [
            {
                "tmdb_id": self.movie_ids[idx],
                "similarity_score": float(similarities[idx])
            }
            for idx in top_indices
        ]
    
    def recommend_by_genre(self, watched_ids: list, genre: str, n: int = 5) -> list:
        """Recommend within a specific genre."""
        all_recs = self.recommend(watched_ids, n=100)
        # Filter by genre (you'd need a genre lookup)
        return all_recs[:n]

@lru_cache(maxsize=1)
def load_recommender() -> CineTrackRecommender:
    """Download model from S3 and load. Called once on startup."""
    s3 = boto3.client("s3")
    bucket = os.environ["S3_BUCKET"]
    
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        for fname in ["movie_features.pkl", "tfidf_vectorizer.pkl", 
                      "genre_encoder.pkl", "movie_ids.pkl"]:
            s3.download_file(bucket, f"models/recommender/{fname}", 
                           f"{tmpdir}/{fname}")
        
        features = joblib.load(f"{tmpdir}/movie_features.pkl")
        tfidf = joblib.load(f"{tmpdir}/tfidf_vectorizer.pkl")
        mlb = joblib.load(f"{tmpdir}/genre_encoder.pkl")
        movie_ids = joblib.load(f"{tmpdir}/movie_ids.pkl")
    
    return CineTrackRecommender(features, movie_ids, tfidf, mlb)
```

### 🎭 Taste Profile Generator

This is the fun part — generating a human-readable description of your movie personality.

```python
# src/models/taste_profile.py
from collections import Counter
from typing import List, Dict
import math

def generate_taste_profile(watched_movies: List[Dict]) -> Dict:
    """
    Generate a personality-style taste profile from watch history.
    
    Input: list of movie dicts with genres, rating, year
    Output: profile dict with personality, top genres, era preference, etc.
    """
    if not watched_movies:
        return {"status": "Watch some movies first!"}
    
    # Genre distribution
    all_genres = []
    for movie in watched_movies:
        all_genres.extend(movie.get("genres", []))
    
    genre_counts = Counter(all_genres)
    total = sum(genre_counts.values())
    genre_percentages = {
        genre: round((count / total) * 100, 1)
        for genre, count in genre_counts.most_common(5)
    }
    
    # Era preference
    years = [m.get("year", 2000) for m in watched_movies if m.get("year")]
    avg_year = sum(years) / len(years) if years else 2000
    era = (
        "Classic Cinema Lover 🎞️" if avg_year < 1980 else
        "80s/90s Nostalgist 📼" if avg_year < 2000 else
        "2000s Era Fan 💿" if avg_year < 2015 else
        "Modern Cinema Enthusiast 🎬"
    )
    
    # Rating generosity
    ratings = [m.get("user_rating", 3) for m in watched_movies if m.get("user_rating")]
    avg_rating = sum(ratings) / len(ratings) if ratings else 3
    critic_style = (
        "Harsh Critic 🔥" if avg_rating < 2.5 else
        "Discerning Viewer 🧐" if avg_rating < 3.5 else
        "Generous Reviewer ⭐" if avg_rating < 4.5 else
        "Eternal Optimist 💫"
    )
    
    # Personality mapping based on top genres
    top_genre = genre_counts.most_common(1)[0][0] if genre_counts else "Drama"
    personality_map = {
        "Thriller": "Adrenaline Junkie 🎢",
        "Horror": "Fear Seeker 👻",
        "Comedy": "Life of the Party 🎉",
        "Drama": "Emotional Explorer 💭",
        "Science Fiction": "Future Thinker 🚀",
        "Action": "Intensity Lover ⚡",
        "Animation": "Inner Child 🌈",
        "Documentary": "Truth Seeker 🔍",
        "Romance": "Hopeless Romantic 💕",
        "Fantasy": "Dreamer 🧙"
    }
    personality = personality_map.get(top_genre, "Eclectic Cinephile 🎭")
    
    return {
        "personality": personality,
        "era": era,
        "critic_style": critic_style,
        "top_genres": genre_percentages,
        "movies_watched": len(watched_movies),
        "avg_rating": round(avg_rating, 2),
        "most_watched_genre": top_genre,
        "watchlist_completion_rate": None  # To be calculated
    }
```

### 🧪 Tracking Experiments with MLflow

Different recommendation configs → track which gives best user engagement.

```python
# src/models/train_recommender.py
import mlflow
import mlflow.sklearn
import pandas as pd
from preprocess import build_movie_features
import numpy as np

def evaluate_recommender(recommender, test_users: list) -> dict:
    """
    Evaluate recommendation quality using held-out test set.
    For each test user: hide their last 5 watched movies,
    see if recommender suggests them.
    """
    hits = 0
    total = 0
    
    for user in test_users:
        watched = user["watched_history"]
        holdout = watched[-5:]          # These should be recommended
        training_set = watched[:-5]     # Train on these
        
        recs = [r["tmdb_id"] for r in recommender.recommend(training_set, n=20)]
        hits += len(set(holdout) & set(recs))
        total += len(holdout)
    
    return {
        "recall_at_20": hits / total if total > 0 else 0,
        "hit_rate": hits / len(test_users) if test_users else 0
    }

mlflow.set_experiment("cinetrack-recommender")

configs = [
    {"tfidf_max_features": 5000,  "genre_weight": 1.0},
    {"tfidf_max_features": 10000, "genre_weight": 2.0},
    {"tfidf_max_features": 20000, "genre_weight": 1.5},
]

for config in configs:
    with mlflow.start_run():
        mlflow.log_params(config)
        
        features, mlb, tfidf, movie_ids = build_movie_features(
            movies_df, 
            max_features=config["tfidf_max_features"]
        )
        
        recommender = CineTrackRecommender(features, movie_ids, tfidf, mlb)
        metrics = evaluate_recommender(recommender, test_users)
        
        mlflow.log_metrics(metrics)
        print(f"Config: {config} → Recall@20: {metrics['recall_at_20']:.4f}")
```

### ✅ Phase 2 Checkpoint
- [ ] Movie features are built and inspectable (can you see what Inception's vector looks like?)
- [ ] Recommender gives sensible results locally (test it manually)
- [ ] MLflow UI shows your 3 experiment runs with different configs
- [ ] Taste profile generates for a test watch history
- [ ] Best model saved as `models/recommender_v1.pkl`

---

## PHASE 3 — FastAPI Application (Days 18–28)

### 🎯 Goal
Build the full API with all CineTrack endpoints.

### 📖 Key FastAPI Concepts

**Why FastAPI is perfect for this project:**
- Async support → your TMDB API calls don't block other users
- Pydantic models → validate all input data automatically
- Dependency injection → load the DB connection and ML model once
- Auto-generated Swagger docs at `/docs` → free API testing UI

### 🗄️ DynamoDB Data Design

DynamoDB is NoSQL — you design your tables around your access patterns.

**Access patterns for CineTrack:**
1. Get all watchlist items for a user → `user_id = "alice"`
2. Get a specific movie from a user's list → `user_id = "alice", movie_id = "tt1234"`
3. Get a user's public profile → `user_id = "alice"`
4. Get all movies a user has watched → filter by `status = "watched"`

**Table Design: Single Table Design (DynamoDB best practice)**
```
Table name: cinetrack

PK (Partition Key)   SK (Sort Key)           Attributes
─────────────────────────────────────────────────────────────────────
USER#alice           PROFILE                 username, email, joined_at, is_public
USER#alice           MOVIE#tt0816692          title, status, added_at, rating, review
USER#alice           MOVIE#tt0468569          title, status="watched", rating=5
USER#bob             PROFILE                 username, email, joined_at
USER#bob             MOVIE#tt0816692          title, status="watchlist", added_at
```

GSI (Global Secondary Index) for querying watched movies:
```
GSI: status-index
  PK: user_id
  SK: status    (lets you query all "watched" movies for a user)
```

```python
# src/db/dynamo.py
import boto3
from datetime import datetime, timezone
from typing import Optional
import os

class CineTrackDB:
    def __init__(self):
        self.table = boto3.resource(
            "dynamodb", 
            region_name=os.environ.get("AWS_REGION", "us-east-1")
        ).Table(os.environ["DYNAMO_TABLE_NAME"])
    
    # ─── USER OPERATIONS ───────────────────────────────────────────
    
    def create_user(self, user_id: str, username: str, email: str):
        self.table.put_item(Item={
            "PK": f"USER#{user_id}",
            "SK": "PROFILE",
            "user_id": user_id,
            "username": username,
            "email": email,
            "joined_at": datetime.now(timezone.utc).isoformat(),
            "is_public": True,
            "movies_watched": 0
        })
    
    def get_profile(self, user_id: str) -> Optional[dict]:
        response = self.table.get_item(Key={
            "PK": f"USER#{user_id}",
            "SK": "PROFILE"
        })
        return response.get("Item")
    
    # ─── WATCHLIST OPERATIONS ───────────────────────────────────────
    
    def add_to_watchlist(self, user_id: str, movie: dict):
        self.table.put_item(Item={
            "PK": f"USER#{user_id}",
            "SK": f"MOVIE#{movie['tmdb_id']}",
            "tmdb_id": movie["tmdb_id"],
            "title": movie["title"],
            "poster_url": movie.get("poster_url"),
            "genres": movie.get("genres", []),
            "year": movie.get("year"),
            "status": "watchlist",
            "added_at": datetime.now(timezone.utc).isoformat()
        })
    
    def mark_as_watched(self, user_id: str, tmdb_id: str, 
                        rating: float, review: str = ""):
        self.table.update_item(
            Key={
                "PK": f"USER#{user_id}",
                "SK": f"MOVIE#{tmdb_id}"
            },
            UpdateExpression="SET #s = :s, rating = :r, review = :rv, watched_at = :w",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={
                ":s": "watched",
                ":r": rating,
                ":rv": review,
                ":w": datetime.now(timezone.utc).isoformat()
            }
        )
    
    def get_watchlist(self, user_id: str) -> list:
        response = self.table.query(
            KeyConditionExpression="PK = :pk AND begins_with(SK, :sk)",
            ExpressionAttributeValues={
                ":pk": f"USER#{user_id}",
                ":sk": "MOVIE#"
            }
        )
        return response.get("Items", [])
    
    def get_watched_movies(self, user_id: str) -> list:
        """Get only watched movies (for recommendations)."""
        all_movies = self.get_watchlist(user_id)
        return [m for m in all_movies if m.get("status") == "watched"]
```

### 🌐 FastAPI Routers

```python
# api/routers/watchlist.py
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from ..dependencies import get_db, get_tmdb_client

router = APIRouter(prefix="/watchlist", tags=["Watchlist"])

class AddMovieRequest(BaseModel):
    tmdb_id: int = Field(..., description="TMDB movie ID")

class MarkWatchedRequest(BaseModel):
    tmdb_id: int
    rating: float = Field(..., ge=0.5, le=5.0, description="Rating from 0.5 to 5")
    review: Optional[str] = Field(default="", max_length=1000)

@router.post("/add")
async def add_movie(
    request: AddMovieRequest,
    user_id: str,  # In production: from JWT token
    db=Depends(get_db),
    tmdb=Depends(get_tmdb_client)
):
    # Fetch movie details from TMDB
    movie_details = await tmdb.get_movie_details(request.tmdb_id)
    
    db.add_to_watchlist(user_id, {
        "tmdb_id": str(request.tmdb_id),
        "title": movie_details["title"],
        "poster_url": tmdb.get_poster_url(movie_details.get("poster_path")),
        "genres": [g["name"] for g in movie_details.get("genres", [])],
        "year": movie_details.get("release_date", "")[:4]
    })
    
    return {"message": f"Added '{movie_details['title']}' to your watchlist! 🎬"}

@router.put("/watched")
async def mark_watched(request: MarkWatchedRequest, user_id: str, db=Depends(get_db)):
    db.mark_as_watched(user_id, str(request.tmdb_id), request.rating, request.review)
    return {"message": "Marked as watched ✅", "rating": request.rating}

@router.get("/")
async def get_watchlist(user_id: str, db=Depends(get_db)):
    items = db.get_watchlist(user_id)
    
    watchlist = [m for m in items if m.get("status") == "watchlist"]
    watched = [m for m in items if m.get("status") == "watched"]
    
    return {
        "watchlist": watchlist,
        "watched": watched,
        "stats": {
            "total_watched": len(watched),
            "in_queue": len(watchlist),
            "avg_rating": round(
                sum(m.get("rating", 0) for m in watched) / len(watched), 2
            ) if watched else None
        }
    }
```

```python
# api/routers/recommendations.py
from fastapi import APIRouter, Depends
from ..dependencies import get_db, get_recommender, get_tmdb_client
import asyncio

router = APIRouter(prefix="/recommend", tags=["Recommendations"])

@router.get("/{user_id}")
async def get_recommendations(user_id: str, n: int = 10, db=Depends(get_db), 
                               recommender=Depends(get_recommender),
                               tmdb=Depends(get_tmdb_client)):
    # Get user's watched movies
    watched = db.get_watched_movies(user_id)
    
    if len(watched) < 3:
        return {
            "message": "Watch at least 3 movies to get personalized recommendations!",
            "recommendations": []
        }
    
    watched_ids = [m["tmdb_id"] for m in watched]
    raw_recs = recommender.recommend(watched_ids, n=n)
    
    # Enrich with TMDB details (async parallel fetches)
    tasks = [tmdb.get_movie_details(int(rec["tmdb_id"])) for rec in raw_recs]
    movie_details = await asyncio.gather(*tasks, return_exceptions=True)
    
    recommendations = []
    for rec, details in zip(raw_recs, movie_details):
        if isinstance(details, Exception):
            continue
        recommendations.append({
            "tmdb_id": rec["tmdb_id"],
            "title": details["title"],
            "poster_url": tmdb.get_poster_url(details.get("poster_path")),
            "genres": [g["name"] for g in details.get("genres", [])],
            "overview": details.get("overview", "")[:200] + "...",
            "similarity_score": rec["similarity_score"],
            "year": details.get("release_date", "")[:4]
        })
    
    return {
        "based_on": f"{len(watched)} movies you've watched",
        "recommendations": recommendations
    }
```

```python
# api/routers/profile.py — The Public Portfolio Page
from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from ..dependencies import get_db
from src.models.taste_profile import generate_taste_profile

router = APIRouter(prefix="/profile", tags=["Profile"])
templates = Jinja2Templates(directory="api/templates")

@router.get("/{username}", response_class=HTMLResponse)
async def public_profile(username: str, request: Request, db=Depends(get_db)):
    """Public portfolio page — shareable URL."""
    user = db.get_profile_by_username(username)
    if not user or not user.get("is_public"):
        return HTMLResponse("<h1>Profile not found or private</h1>", status_code=404)
    
    watched = db.get_watched_movies(user["user_id"])
    taste_profile = generate_taste_profile(watched)
    
    return templates.TemplateResponse("profile.html", {
        "request": request,
        "username": username,
        "profile": taste_profile,
        "recent_watched": sorted(watched, 
                                  key=lambda x: x.get("watched_at", ""), 
                                  reverse=True)[:10],
        "share_url": f"https://cinetrack.yourdomain.com/profile/{username}"
    })
```

### ✅ Phase 3 Checkpoint
- [ ] All 4 routers working: movies, watchlist, recommendations, profile
- [ ] DynamoDB operations work locally (use `--endpoint-url http://localhost:8000` for local DynamoDB)
- [ ] FastAPI Swagger UI at `/docs` shows all endpoints
- [ ] Public profile page renders as HTML (not JSON) with taste profile
- [ ] Docker container builds and runs with `docker-compose up`

---

## PHASE 4 — AWS Setup + Deployment (Days 28–42)

### 🎯 Goal
Move from local Docker to live on AWS. All free tier.

### 🔐 4A. IAM Setup

**Create these roles/users:**

```bash
# 1. Create the GitHub Actions deploy user
aws iam create-user --user-name cinetrack-github-actions

# Attach only what it needs
aws iam put-user-policy \
  --user-name cinetrack-github-actions \
  --policy-name CineTrackDeployPolicy \
  --policy-document '{
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Action": ["ecr:*"],
        "Resource": "arn:aws:ecr:us-east-1:*:repository/cinetrack*"
      },
      {
        "Effect": "Allow",
        "Action": ["ecr:GetAuthorizationToken"],
        "Resource": "*"
      },
      {
        "Effect": "Allow",
        "Action": ["ec2:DescribeInstances"],
        "Resource": "*"
      }
    ]
  }'

# 2. Create EC2 instance role (so EC2 can access S3, DynamoDB, CloudWatch)
aws iam create-role \
  --role-name cinetrack-ec2-role \
  --assume-role-policy-document '{
    "Version": "2012-10-17",
    "Statement": [{
      "Effect": "Allow",
      "Principal": {"Service": "ec2.amazonaws.com"},
      "Action": "sts:AssumeRole"
    }]
  }'

aws iam attach-role-policy \
  --role-name cinetrack-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess

aws iam attach-role-policy \
  --role-name cinetrack-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/AmazonDynamoDBFullAccess

aws iam attach-role-policy \
  --role-name cinetrack-ec2-role \
  --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
```

> **What you're learning here:** EC2 uses a role (not access keys) to access AWS services. This is more secure — there are no credentials stored on the server that could be stolen.

### 🗄️ 4B. DynamoDB Setup

```bash
# Create the main table
aws dynamodb create-table \
  --table-name cinetrack \
  --attribute-definitions \
    AttributeName=PK,AttributeType=S \
    AttributeName=SK,AttributeType=S \
  --key-schema \
    AttributeName=PK,KeyType=HASH \
    AttributeName=SK,KeyType=RANGE \
  --billing-mode PAY_PER_REQUEST \
  --region us-east-1
```

`PAY_PER_REQUEST` mode = you pay per operation, no capacity planning needed.
On free tier this means first 25 read + 25 write capacity units are free, effectively covering your dev use case entirely.

### 🪣 4C. S3 Setup

```bash
# Create bucket (name must be globally unique)
aws s3 mb s3://cinetrack-models-$(aws sts get-caller-identity --query Account --output text)

# Enable versioning (for model rollbacks)
aws s3api put-bucket-versioning \
  --bucket cinetrack-models-123456789 \
  --versioning-configuration Status=Enabled

# Upload your first trained model
aws s3 cp models/ s3://cinetrack-models-123456789/models/ --recursive
```

### 💻 4D. EC2 Setup (Free Tier t2.micro)

**Launch the instance:**
```bash
# Find the latest Amazon Linux 2 AMI
AMI_ID=$(aws ec2 describe-images \
  --owners amazon \
  --filters "Name=name,Values=amzn2-ami-hvm-*-x86_64-gp2" \
  --query "sort_by(Images, &CreationDate)[-1].ImageId" \
  --output text)

# Launch t2.micro (free tier)
aws ec2 run-instances \
  --image-id $AMI_ID \
  --instance-type t2.micro \
  --key-name your-key-pair \
  --security-group-ids sg-xxxxxxxxx \
  --iam-instance-profile Name=cinetrack-ec2-profile \
  --user-data file://scripts/ec2-startup.sh \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=cinetrack-api}]'
```

**Security Group (firewall rules):**
```bash
# Allow SSH (your IP only) and HTTP
aws ec2 authorize-security-group-ingress \
  --group-id sg-xxxxxxxxx \
  --protocol tcp --port 22 --cidr YOUR.IP.ADDRESS/32

aws ec2 authorize-security-group-ingress \
  --group-id sg-xxxxxxxxx \
  --protocol tcp --port 8000 --cidr 0.0.0.0/0
```

**EC2 startup script (installs Docker on first boot):**
```bash
# scripts/ec2-startup.sh
#!/bin/bash
yum update -y
yum install -y docker git aws-cli
systemctl start docker
systemctl enable docker
usermod -a -G docker ec2-user

# Install Docker Compose
curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" \
  -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Create app directory
mkdir -p /app/cinetrack
chown ec2-user:ec2-user /app/cinetrack
```

### 📦 4E. ECR Setup + First Deploy

```bash
# Create ECR repository
aws ecr create-repository --repository-name cinetrack-api --region us-east-1

# Build and push your image
ECR_URL="123456789.dkr.ecr.us-east-1.amazonaws.com"

aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin $ECR_URL

docker build -t cinetrack-api:latest .
docker tag cinetrack-api:latest $ECR_URL/cinetrack-api:latest
docker push $ECR_URL/cinetrack-api:latest
```

**Deploy script (SSH onto EC2 and pull + restart):**
```bash
# scripts/deploy.sh
#!/bin/bash
EC2_HOST="ec2-xx-xx-xx-xx.compute-1.amazonaws.com"
ECR_URL="123456789.dkr.ecr.us-east-1.amazonaws.com"

ssh -i ~/.ssh/your-key.pem ec2-user@$EC2_HOST << 'ENDSSH'
  # Authenticate to ECR
  aws ecr get-login-password --region us-east-1 | \
    docker login --username AWS --password-stdin 123456789.dkr.ecr.us-east-1.amazonaws.com
  
  # Pull latest image
  docker pull 123456789.dkr.ecr.us-east-1.amazonaws.com/cinetrack-api:latest
  
  # Stop and remove old container
  docker stop cinetrack-api || true
  docker rm cinetrack-api || true
  
  # Start new container
  docker run -d \
    --name cinetrack-api \
    --restart unless-stopped \
    -p 8000:8000 \
    -e AWS_DEFAULT_REGION=us-east-1 \
    -e DYNAMO_TABLE_NAME=cinetrack \
    -e S3_BUCKET=cinetrack-models-123456789 \
    -e TMDB_API_KEY=$TMDB_API_KEY \
    123456789.dkr.ecr.us-east-1.amazonaws.com/cinetrack-api:latest
  
  echo "✅ Deployed successfully!"
ENDSSH
```

### ✅ Phase 4 Checkpoint
- [ ] DynamoDB table created and you can add/query items
- [ ] S3 bucket has your model artifacts
- [ ] EC2 instance is running with Docker installed
- [ ] Your API is accessible at `http://your-ec2-ip:8000`
- [ ] `/docs` is accessible from the internet
- [ ] EC2 uses its IAM role (no hardcoded credentials anywhere)

---

## PHASE 5 — CI/CD with GitHub Actions (Days 42–50)

### 🎯 Goal
Every `git push` to main automatically tests, builds, and deploys the new version.

```yaml
# .github/workflows/deploy.yml
name: CineTrack CI/CD

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

env:
  AWS_REGION: us-east-1
  ECR_REPOSITORY: cinetrack-api
  EC2_HOST: ${{ secrets.EC2_HOST }}

jobs:
  # ─── STAGE 1: TEST ─────────────────────────────────────────────
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - uses: actions/setup-python@v4
        with:
          python-version: "3.11"
          cache: "pip"
      
      - name: Install dependencies
        run: pip install -r requirements.txt pytest ruff
      
      - name: Lint
        run: ruff check src/ api/ tests/
      
      - name: Test (with mocked AWS)
        run: pytest tests/ -v
        env:
          AWS_DEFAULT_REGION: us-east-1
          DYNAMO_TABLE_NAME: cinetrack-test
          S3_BUCKET: mock-bucket
          TMDB_API_KEY: ${{ secrets.TMDB_API_KEY }}
  
  # ─── STAGE 2: BUILD & PUSH ──────────────────────────────────────
  build:
    runs-on: ubuntu-latest
    needs: test
    if: github.ref == 'refs/heads/main'
    outputs:
      image-tag: ${{ steps.meta.outputs.image-tag }}
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Configure AWS credentials
        uses: aws-actions/configure-aws-credentials@v4
        with:
          aws-access-key-id: ${{ secrets.AWS_ACCESS_KEY_ID }}
          aws-secret-access-key: ${{ secrets.AWS_SECRET_ACCESS_KEY }}
          aws-region: ${{ env.AWS_REGION }}
      
      - name: Login to ECR
        uses: aws-actions/amazon-ecr-login@v2
      
      - name: Build and push Docker image
        id: meta
        env:
          ECR_REGISTRY: ${{ steps.login-ecr.outputs.registry }}
          IMAGE_TAG: ${{ github.sha }}
        run: |
          docker build -t $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG .
          docker tag $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG \
                     $ECR_REGISTRY/$ECR_REPOSITORY:latest
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:$IMAGE_TAG
          docker push $ECR_REGISTRY/$ECR_REPOSITORY:latest
          echo "image-tag=$IMAGE_TAG" >> $GITHUB_OUTPUT
  
  # ─── STAGE 3: DEPLOY ────────────────────────────────────────────
  deploy:
    runs-on: ubuntu-latest
    needs: build
    
    steps:
      - uses: actions/checkout@v4
      
      - name: Deploy to EC2 via SSH
        uses: appleboy/ssh-action@v1
        with:
          host: ${{ secrets.EC2_HOST }}
          username: ec2-user
          key: ${{ secrets.EC2_SSH_KEY }}
          script: |
            # Pull and restart container
            aws ecr get-login-password --region us-east-1 | \
              docker login --username AWS --password-stdin \
              123456789.dkr.ecr.us-east-1.amazonaws.com
            
            docker pull 123456789.dkr.ecr.us-east-1.amazonaws.com/cinetrack-api:latest
            docker stop cinetrack-api || true
            docker rm cinetrack-api || true
            docker run -d \
              --name cinetrack-api \
              --restart unless-stopped \
              -p 8000:8000 \
              -e AWS_DEFAULT_REGION=us-east-1 \
              -e DYNAMO_TABLE_NAME=cinetrack \
              -e S3_BUCKET=cinetrack-models-123456789 \
              -e TMDB_API_KEY=${{ secrets.TMDB_API_KEY }} \
              123456789.dkr.ecr.us-east-1.amazonaws.com/cinetrack-api:latest
            
            # Health check after deploy
            sleep 10
            curl -f http://localhost:8000/health || exit 1
            echo "✅ Deployment successful!"
```

**GitHub Secrets to configure:**
- `AWS_ACCESS_KEY_ID` — GitHub Actions IAM user
- `AWS_SECRET_ACCESS_KEY` — GitHub Actions IAM user
- `EC2_HOST` — Your EC2 public DNS
- `EC2_SSH_KEY` — Your private key (paste the whole thing)
- `TMDB_API_KEY` — From TMDB

### ✅ Phase 5 Checkpoint
- [ ] Push to `main` triggers the pipeline automatically
- [ ] A failing test blocks the deploy (try breaking a test!)
- [ ] New container is live within ~3 minutes of push
- [ ] Health check at the end confirms the deploy worked
- [ ] You can see the Actions runs in GitHub UI

---

## PHASE 6 — Monitoring + Lambda Background Jobs (Days 50–58)

### 🎯 Goal
Know when something breaks before your users do. Add async background jobs.

### 📊 CloudWatch Monitoring

```python
# Add to api/middleware.py
import boto3
import time
import logging
from fastapi import Request

logger = logging.getLogger(__name__)
cloudwatch = boto3.client("cloudwatch", region_name="us-east-1")

async def metrics_middleware(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start) * 1000
    
    # Log to CloudWatch
    cloudwatch.put_metric_data(
        Namespace="CineTrack/API",
        MetricData=[
            {
                "MetricName": "RequestCount",
                "Dimensions": [
                    {"Name": "Endpoint", "Value": request.url.path},
                    {"Name": "Method", "Value": request.method}
                ],
                "Value": 1,
                "Unit": "Count"
            },
            {
                "MetricName": "Latency",
                "Dimensions": [{"Name": "Endpoint", "Value": request.url.path}],
                "Value": duration_ms,
                "Unit": "Milliseconds"
            }
        ]
    )
    
    # Structured logging (searchable in CloudWatch Logs Insights)
    logger.info(
        f"method={request.method} path={request.url.path} "
        f"status={response.status_code} duration_ms={duration_ms:.1f}"
    )
    
    return response
```

**CloudWatch Logs Insights Queries (bookmark these):**
```sql
-- Find slow endpoints (p95 latency)
fields @timestamp, path, duration_ms
| filter duration_ms > 1000
| stats percentile(duration_ms, 95) as p95_latency by path
| sort p95_latency desc

-- Find errors in the last hour
fields @timestamp, @message
| filter @message like /ERROR/
| sort @timestamp desc
| limit 50

-- Recommendation request volume
fields @timestamp
| filter path like /recommend/
| stats count() as requests by bin(1h)
```

### ⚡ Lambda: Daily Reminder Job

Users who add movies to their watchlist but never watch them get a gentle nudge.

```python
# lambda/reminder_job.py
import boto3
import json
from datetime import datetime, timezone, timedelta

dynamo = boto3.resource("dynamodb")
table = dynamo.Table("cinetrack")
sns = boto3.client("sns")

def lambda_handler(event, context):
    """
    Triggered daily by EventBridge.
    Find users with unwatched movies added 7+ days ago.
    Send reminder email via SNS.
    """
    cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
    
    # Scan for old watchlist items (in production, use GSI for efficiency)
    response = table.scan(
        FilterExpression="begins_with(SK, :sk) AND #s = :status AND added_at < :cutoff",
        ExpressionAttributeNames={"#s": "status"},
        ExpressionAttributeValues={
            ":sk": "MOVIE#",
            ":status": "watchlist",
            ":cutoff": cutoff
        }
    )
    
    # Group by user
    user_movies = {}
    for item in response["Items"]:
        user_id = item["PK"].replace("USER#", "")
        user_movies.setdefault(user_id, []).append(item["title"])
    
    # Send reminders
    for user_id, movies in user_movies.items():
        profile = table.get_item(
            Key={"PK": f"USER#{user_id}", "SK": "PROFILE"}
        ).get("Item", {})
        
        email = profile.get("email")
        if not email:
            continue
        
        movie_list = "\n".join(f"• {m}" for m in movies[:5])
        message = f"""
Hey {profile.get('username', 'there')}! 🎬

You have {len(movies)} movies waiting in your CineTrack watchlist:

{movie_list}
{"...and more!" if len(movies) > 5 else ""}

Pick one tonight? Your recommendations get better the more you watch!

Visit: https://cinetrack.yourdomain.com
        """
        
        sns.publish(
            TopicArn="arn:aws:sns:us-east-1:123456789:cinetrack-reminders",
            Message=message,
            Subject="🎬 Your CineTrack watchlist is waiting!"
        )
    
    return {
        "statusCode": 200,
        "body": json.dumps(f"Sent reminders to {len(user_movies)} users")
    }
```

**Schedule with EventBridge (free tier):**
```bash
# Create EventBridge rule to run Lambda daily at 7pm
aws events put-rule \
  --name "CineTrackDailyReminder" \
  --schedule-expression "cron(0 19 * * ? *)" \
  --state ENABLED

# Attach Lambda function as target
aws events put-targets \
  --rule CineTrackDailyReminder \
  --targets '[{"Id":"1","Arn":"arn:aws:lambda:us-east-1:123456789:function:cinetrack-reminder"}]'
```

### ✅ Phase 6 Checkpoint
- [ ] CloudWatch receives custom metrics on every API request
- [ ] You can run a Logs Insights query and find slow requests
- [ ] Lambda reminder function works (test it manually first)
- [ ] EventBridge triggers Lambda daily
- [ ] At least one CloudWatch alarm is configured

---

## PHASE 7 — Polish + Public Portfolio (Days 58–65)

### 🎯 Goal
Make the public profile page something you'd actually share.

### 🎨 Public Profile Page

The `/profile/{username}` page is the shareable artifact of this project. It should look good.

```html
<!-- api/templates/profile.html -->
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ username }}'s CineTrack Profile</title>
    <meta property="og:title" content="{{ username }}'s Movie Profile on CineTrack">
    <meta property="og:description" content="{{ profile.personality }} | {{ profile.movies_watched }} movies watched">
    <style>
        /* Clean, dark cinema aesthetic */
        body { background: #0d0d0d; color: #e8e8e8; font-family: 'Georgia', serif; max-width: 800px; margin: 0 auto; padding: 2rem; }
        .personality { font-size: 2.5rem; text-align: center; padding: 2rem 0; }
        .stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 2rem 0; }
        .stat-card { background: #1a1a1a; padding: 1.5rem; border-radius: 8px; text-align: center; }
        .stat-number { font-size: 2rem; color: #f5c518; }  /* IMDb yellow */
        .genre-bar { display: flex; align-items: center; gap: 1rem; margin: 0.5rem 0; }
        .bar { background: #f5c518; height: 8px; border-radius: 4px; }
        .movie-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.5rem; }
        .movie-poster { width: 100%; border-radius: 4px; }
        .share-btn { background: #f5c518; color: #000; border: none; padding: 0.75rem 2rem; 
                     border-radius: 4px; cursor: pointer; font-size: 1rem; font-weight: bold; }
    </style>
</head>
<body>
    <h1>🎬 {{ username }}</h1>
    
    <div class="personality">{{ profile.personality }}</div>
    
    <div style="text-align:center; color:#888; margin-bottom:2rem;">
        {{ profile.era }} &nbsp;·&nbsp; {{ profile.critic_style }}
    </div>
    
    <div class="stat-grid">
        <div class="stat-card">
            <div class="stat-number">{{ profile.movies_watched }}</div>
            <div>Movies Watched</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{{ profile.avg_rating }}★</div>
            <div>Avg Rating</div>
        </div>
        <div class="stat-card">
            <div class="stat-number">{{ profile.most_watched_genre }}</div>
            <div>Top Genre</div>
        </div>
    </div>
    
    <h2>Genre Profile</h2>
    {% for genre, pct in profile.top_genres.items() %}
    <div class="genre-bar">
        <span style="width:120px">{{ genre }}</span>
        <div class="bar" style="width:{{ pct * 3 }}px"></div>
        <span>{{ pct }}%</span>
    </div>
    {% endfor %}
    
    <h2>Recently Watched</h2>
    <div class="movie-grid">
        {% for movie in recent_watched %}
        <div>
            {% if movie.poster_url %}
            <img src="{{ movie.poster_url }}" class="movie-poster" alt="{{ movie.title }}">
            {% endif %}
            <div style="font-size:0.75rem; margin-top:0.25rem">
                {{ movie.title }} {% if movie.rating %}({{ movie.rating }}★){% endif %}
            </div>
        </div>
        {% endfor %}
    </div>
    
    <div style="text-align:center; margin:3rem 0">
        <button class="share-btn" onclick="navigator.clipboard.writeText('{{ share_url }}'); this.textContent='Copied! 🎉'">
            Share My Profile
        </button>
    </div>
    
    <div style="text-align:center; color:#555; font-size:0.8rem">
        Built with CineTrack · Deployed on AWS
    </div>
</body>
</html>
```

### 📋 Final Project Checklist

**Core Features:**
- [ ] Search movies via TMDB API
- [ ] Add movies to watchlist (DynamoDB)
- [ ] Mark movies as watched with rating + review
- [ ] ML recommendations (at least 5 movies, based on watch history)
- [ ] Taste profile generation with personality type
- [ ] Public profile page at `/profile/{username}` (shareable URL)

**MLOps:**
- [ ] Model trained with MLflow experiment tracking (3+ runs)
- [ ] Best model saved to S3 with versioning
- [ ] Model loaded from S3 on API startup (not bundled in Docker)
- [ ] Model can be retrained by running `python src/models/train_recommender.py` and re-uploading to S3

**Infrastructure (Free Tier):**
- [ ] EC2 t2.micro running Docker
- [ ] DynamoDB table with proper key design
- [ ] S3 bucket with versioning
- [ ] ECR repository
- [ ] CloudWatch logs streaming
- [ ] Lambda reminder job on EventBridge schedule

**CI/CD:**
- [ ] GitHub Actions: test → build → push ECR → deploy EC2
- [ ] Failing test blocks deploy
- [ ] Health check confirms deploy success

**Monitoring:**
- [ ] Custom CloudWatch metrics (request count, latency)
- [ ] At least one alarm (error rate or high latency)
- [ ] Can query logs in CloudWatch Logs Insights

**Code Quality:**
- [ ] All endpoints have Pydantic request/response schemas
- [ ] Tests cover: health, watchlist CRUD, recommendation endpoint
- [ ] No hardcoded credentials anywhere (use IAM roles + env vars)
- [ ] README with architecture diagram and "How to run locally"

---

## 🗓️ Week-by-Week Schedule

| Week | Focus | Deliverable |
|---|---|---|
| 1 | MLOps concepts + project setup + TMDB API | Repo structure, movie search working |
| 2 | ML: feature engineering + recommender model | Trained model, MLflow experiments |
| 3 | FastAPI: all routers + DynamoDB schema | Local API with all endpoints |
| 4 | Docker + local DynamoDB testing | Docker container running locally |
| 5 | AWS: IAM + DynamoDB + S3 + EC2 + ECR | API live on EC2 |
| 6 | GitHub Actions CI/CD | Auto-deploy on push to main |
| 7 | CloudWatch monitoring + Lambda reminder | Monitoring dashboard + Lambda deployed |
| 8 | Public profile page + taste profile | Shareable profile URL works |
| 9 | Polish + testing + documentation | Complete project, portfolio-ready |

---

## 📚 Resources

**Project Specific:**
- [TMDB API Docs](https://developer.themoviedb.org/docs)
- [DynamoDB Single Table Design](https://www.alexdebrie.com/posts/dynamodb-single-table/) — Alex DeBrie's guide (best resource)
- [FastAPI Advanced Guide](https://fastapi.tiangolo.com/advanced/)
- [boto3 DynamoDB Guide](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/dynamodb.html)

**MLOps:**
- [Made With ML](https://madewithml.com/) — Free, excellent MLOps course
- "Designing Machine Learning Systems" — Chip Huyen

**AWS Free Tier:**
- [AWS Free Tier Details](https://aws.amazon.com/free/)
- [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/) — For your README diagram

---

## 🏁 What You Have at the End

A **real, deployed application** that you built and understand completely:

1. **A shareable URL**: `http://your-ec2-ip:8000/profile/yourname` — your movie personality page
2. **A working ML system**: recommendations that improve with every movie you watch
3. **Full AWS knowledge**: IAM, EC2, S3, DynamoDB, ECR, Lambda, CloudWatch — all connected
4. **CI/CD pipeline**: code on your laptop → live on AWS in ~3 minutes
5. **Zero monthly cost**: 100% within AWS free tier

Something worth putting on a portfolio, a GitHub README, and actually using yourself. 🎬

---

*Most important rule: when something breaks (and it will), don't copy the fix — understand why it broke. That's where the MLOps knowledge actually lives.*
