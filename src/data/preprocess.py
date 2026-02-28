# src/data/preprocess.py
import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import (
    MinMaxScaler, MultiLabelBinarizer, 
    OneHotEncoder, StandardScaler
)
from sklearn.metrics.pairwise import cosine_similarity


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_names(text):
    """Parse '[{"name": "Action"}, ...]' → ['Action', ...]"""
    try:
        return [item['name'] for item in ast.literal_eval(text)]
    except:
        return []

def get_top_cast(text):
    try:
        return [item['name'] for item in ast.literal_eval(text)[:3]]
    except:
        return []

def get_director(text):
    try:
        for item in ast.literal_eval(text):
            if item['job'] == 'Director':
                return item['name']
    except:
        return None


# ── Main functions called by train.py ─────────────────────────────────────────

def load_and_merge(movies_path: str, credits_path: str) -> pd.DataFrame:
    movies  = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    df = movies.merge(credits, left_on='id', right_on='movie_id')
    df = df.rename(columns={'title_x': 'title'})
    df = df.drop(columns=['title_y', 'movie_id'])
    df = df[[
        'id', 'title', 'genres', 'keywords', 'overview',
        'cast', 'crew', 'release_date', 'popularity',
        'vote_average', 'vote_count'
    ]]

    print(f"✅ Merged: {len(df)} movies")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse JSON-like columns
    df['genres']   = df['genres'].apply(parse_names)
    df['keywords'] = df['keywords'].apply(parse_names)
    df['cast']     = df['cast'].apply(get_top_cast)
    df['director'] = df['crew'].apply(get_director)
    df = df.drop(columns=['crew'])

    # Dates
    df['release_year'] = pd.to_datetime(
        df['release_date'], errors='coerce'
    ).dt.year
    df['release_year'] = df['release_year'].fillna(df['release_year'].median())

    # Fill nulls
    df['overview'] = df['overview'].fillna('')
    df['director'] = df['director'].fillna('')

    # Weighted rating (IMDB formula)
    C = df['vote_average'].mean()
    m = df['vote_count'].quantile(0.75)
    df['weighted_score'] = df.apply(
        lambda row: (row['vote_count'] / (row['vote_count'] + m) * row['vote_average'])
                  + (m / (row['vote_count'] + m) * C),
        axis=1
    )

    # Scale popularity 0→1
    scaler = MinMaxScaler()
    df['popularity_scaled'] = scaler.fit_transform(df[['popularity']])

    # Text soup for TF-IDF
    df['text_features'] = (
        df['keywords'].apply(' '.join) + " " +
        df['cast'].apply(' '.join)     + " " +
        df['director']                 + " " +
        df['overview']
    )

    df = df.reset_index(drop=True)
    print(f"✅ Cleaned: {len(df)} movies")
    return df


def build_similarity_matrices(df: pd.DataFrame) -> dict:
    
    # 1. Content (TF-IDF on text soup)
    tfidf        = TfidfVectorizer(max_features=5000, stop_words='english')
    text_matrix  = tfidf.fit_transform(df['text_features'])
    content_sim  = cosine_similarity(text_matrix)

    # 2. Genre
    mlb          = MultiLabelBinarizer()
    genre_matrix = mlb.fit_transform(df['genres'])
    genre_sim    = cosine_similarity(genre_matrix)

    # 3. Director (OneHotEncoder — your approach, better than binary)
    director_enc    = OneHotEncoder(handle_unknown='ignore')
    director_matrix = director_enc.fit_transform(df[['director']])
    director_sim    = cosine_similarity(director_matrix)

    # 4. Year
    year_matrix = StandardScaler().fit_transform(df[['release_year']])
    year_sim    = cosine_similarity(year_matrix)

    print("✅ Built all 4 similarity matrices")

    return {
        "content":  content_sim,
        "genre":    genre_sim,
        "director": director_sim,
        "year":     year_sim,
    }