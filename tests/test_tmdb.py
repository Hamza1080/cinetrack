# tests/test_tmdb.py
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.tmdb_client import get_tmdb_client

def test_search():
    client = get_tmdb_client()

    results = client.search_movies("Inception")
    movies = results["results"]

    # Basic assertions
    assert len(movies) > 0, "Should return at least one result"
    
    first = movies[0]
    print(f"\n🎬 Top result: {first['title']} ({first.get('release_date', '')[:4]})")
    print(f"   Overview: {first['overview'][:100]}...")
    print(f"   Popularity: {first['popularity']}")

def test_movie_details():
    client = get_tmdb_client()
    
    # Inception's TMDB ID is 27205
    details = client.get_movie_details(27205)
    
    genres = [g["name"] for g in details["genres"]]
    cast = [c["name"] for c in details["credits"]["cast"][:5]]
    keywords = [k["name"] for k in details["keywords"]["keywords"][:5]]
    
    print(f"\n📽️  Movie: {details['title']}")
    print(f"   Genres: {genres}")
    print(f"   Top cast: {cast}")
    print(f"   Keywords: {keywords}")
    
    assert "Action" in genres or "Science Fiction" in genres
    assert len(cast) > 0

if __name__ == "__main__":
    test_search()
    test_movie_details()
    print("\n✅ TMDB client works!")