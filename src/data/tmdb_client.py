# src/data/tmdb_client.py
import httpx
import os
from functools import lru_cache
from typing import Optional
from dotenv import load_dotenv

load_dotenv() 

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


class TMDBClient:
    """
    Wrapper around the TMDB API.
    Uses httpx for HTTP requests (supports both sync and async).
    """
    def __init__(self, api_key: str):
        self.api_key = api_key
        # A single client session reused for all requests (more efficient)
        self.client = httpx.Client(
            base_url=TMDB_BASE_URL,
            params={"api_key": api_key},  # attached to every request automatically
            timeout=10.0
        )

    def search_movies(self, query: str, page: int = 1) -> dict:
        """Search movies by title. Returns list of results."""
        response = self.client.get("/search/movie", params={
            "query": query,
            "page": page,
            "include_adult": False
        })
        response.raise_for_status() 
        return response.json()
    
    def get_movie_details(self, movie_id: int) -> dict:
        """
        Get full movie details including genres, cast, and keywords.
        append_to_response fetches credits + keywords in ONE request (efficient).
        """
        response = self.client.get(
            f"/movie/{movie_id}",
            params={"append_to_response": "credits,keywords"}
        )
        response.raise_for_status()
        return response.json()

    def get_popular_movies(self) -> dict:
        """Get currently popular movies (good for homepage)."""
        response = self.client.get("/movie/popular")
        response.raise_for_status()
        return response.json()
    
    def get_poster_url(self, poster_path: Optional[str]) -> Optional[str]:
        """Convert a TMDB poster path to a full image URL."""
        if poster_path:
            return f"{TMDB_IMAGE_BASE}{poster_path}"
        return None
    
    def close(self):
        self.client.close()

@lru_cache(maxsize=1)
def get_tmdb_client() -> TMDBClient:
    """
    Returns a single shared TMDBClient instance.
    lru_cache means this only runs once — the client is reused forever.
    This is the 'singleton' pattern.
    """
    api_key = os.getenv("TMDB_API_KEY")
    if not api_key:
        raise ValueError("TMDB_API_KEY not found in environment. Check your .env file.")
    return TMDBClient(api_key=api_key)