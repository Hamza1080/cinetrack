# src/models/recommender.py
import numpy as np
import pandas as pd


class CineTrackRecommender:

    def __init__(self, df: pd.DataFrame, similarity_matrices: dict,
                 # Similarity weights (must sum to 1.0)
                 w_content=0.5, w_genre=0.2, w_director=0.2, w_year=0.1,
                 # Final score weights (must sum to 1.0)
                 w_similarity=0.7, w_vote=0.2, w_popularity=0.1):

        self.df           = df.reset_index(drop=True)
        self.id_to_index  = {id_: idx for idx, id_ in enumerate(df['id'])}

        self.content_sim  = similarity_matrices["content"]
        self.genre_sim    = similarity_matrices["genre"]
        self.director_sim = similarity_matrices["director"]
        self.year_sim     = similarity_matrices["year"]

        self.w_content    = w_content
        self.w_genre      = w_genre
        self.w_director   = w_director
        self.w_year       = w_year
        self.w_similarity = w_similarity
        self.w_vote       = w_vote
        self.w_popularity = w_popularity

    def recommend(self, watched_ids: list, top_n: int = 10) -> pd.DataFrame:
        indices = [self.id_to_index[mid] for mid in watched_ids
                   if mid in self.id_to_index]

        if not indices:
            return pd.DataFrame()

        sim = (
            self.w_content   * self.content_sim[indices].mean(axis=0) +
            self.w_genre     * self.genre_sim[indices].mean(axis=0)   +
            self.w_director  * self.director_sim[indices].mean(axis=0)+
            self.w_year      * self.year_sim[indices].mean(axis=0)
        )

        df_temp = self.df.copy()
        df_temp['similarity']  = np.array(sim).flatten()
        df_temp['final_score'] = (
            self.w_similarity * df_temp['similarity']      +
            self.w_vote       * df_temp['weighted_score']  +
            self.w_popularity * df_temp['popularity_scaled']
        )

        df_temp = df_temp[~df_temp['id'].isin(watched_ids)]
        df_temp = df_temp.sort_values('final_score', ascending=False)

        return df_temp[['id', 'title', 'release_year',
                        'final_score', 'vote_average']].head(top_n)

    def evaluate(self, watched_ids: list, top_n: int = 10) -> dict:
        recs = self.recommend(watched_ids, top_n=top_n)
        if recs.empty:
            return {"avg_vote": 0.0, "avg_final_score": 0.0}
        return {
            "avg_vote":        round(float(recs['vote_average'].mean()), 4),
            "avg_final_score": round(float(recs['final_score'].mean()), 4),
        }