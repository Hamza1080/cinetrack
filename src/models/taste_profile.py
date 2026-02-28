# src/models/taste_profile.py
from collections import Counter
import ast
import pandas as pd


def generate_taste_profile(watched_ids: list, df: pd.DataFrame) -> dict:
    watched_df = df[df['id'].isin(watched_ids)].copy()

    if watched_df.empty:
        return {"status": "Watch some movies to generate your profile!"}

    # Genres
    all_genres = []
    for genres in watched_df['genre_names']:
        if isinstance(genres, list):
            all_genres.extend(genres)

    genre_counts = Counter(all_genres)
    total        = sum(genre_counts.values()) or 1
    top_genres   = {g: round(c / total * 100, 1)
                    for g, c in genre_counts.most_common(5)}
    top_genre    = genre_counts.most_common(1)[0][0] if genre_counts else "Drama"

    # Era
    years    = watched_df['release_year'].dropna().tolist()
    avg_year = sum(years) / len(years) if years else 2000
    era = (
        "Classic Cinema Lover 🎞️" if avg_year < 1980 else
        "80s/90s Nostalgist 📼"   if avg_year < 2000 else
        "2000s Era Fan 💿"        if avg_year < 2015 else
        "Modern Cinema Enthusiast 🎬"
    )

    # Critic style
    avg_vote    = float(watched_df['vote_average'].mean())
    critic_style = (
        "Only Watches The Best 🏆" if avg_vote > 7.5 else
        "Mainstream Enjoyer 🍿"    if avg_vote > 6.5 else
        "Hidden Gems Hunter 💎"    if avg_vote > 5.5 else
        "Watches Everything 🎲"
    )

    # Personality
    personality_map = {
        "Thriller":        "Adrenaline Junkie 🎢",
        "Horror":          "Fear Seeker 👻",
        "Comedy":          "Life of the Party 🎉",
        "Drama":           "Emotional Explorer 💭",
        "Science Fiction": "Future Thinker 🚀",
        "Action":          "Intensity Lover ⚡",
        "Animation":       "Inner Child 🌈",
        "Documentary":     "Truth Seeker 🔍",
        "Romance":         "Hopeless Romantic 💕",
        "Fantasy":         "Dreamer 🧙",
        "Crime":           "Dark Mind 🕵️",
        "Mystery":         "Puzzle Solver 🔮",
    }

    top_directors = Counter(
        watched_df['director'].dropna().tolist()
    ).most_common(3)

    decade_counts = Counter(
        [f"{int(y) // 10 * 10}s" for y in years if y]
    )

    return {
        "personality":      personality_map.get(top_genre, "Eclectic Cinephile 🎭"),
        "era":              era,
        "critic_style":     critic_style,
        "top_genres":       top_genres,
        "most_loved_genre": top_genre,
        "top_directors":    [d for d, _ in top_directors],
        "decade_breakdown": dict(decade_counts.most_common()),
        "movies_analysed":  len(watched_df),
        "avg_movie_rating": round(avg_vote, 2),
        "avg_release_year": round(float(avg_year), 1),
    }