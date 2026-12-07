"""Простой baseline по числу положительных оценок."""

from __future__ import annotations

import pandas as pd


class PopularityRecommender:
    def __init__(self, movies: pd.DataFrame, positive_threshold: float = 4.0):
        self.movies = movies.copy()
        self.positive_threshold = positive_threshold
        self.known_movie_ids = set(self.movies["movieId"].astype(int))
        self.train_movie_ids: set[int] = set()
        self.rated_by_user: dict[int, set[int]] = {}
        self.ranking = pd.DataFrame()

    def fit(self, train_ratings: pd.DataFrame) -> "PopularityRecommender":
        self.train_movie_ids = set(train_ratings["movieId"].astype(int))
        positive = train_ratings[train_ratings["rating"] >= self.positive_threshold]
        self.ranking = positive.groupby("movieId").agg(
            positive_count=("rating", "size"), mean_rating=("rating", "mean")
        ).reset_index()
        self.rated_by_user = train_ratings.groupby("userId")["movieId"].apply(
            lambda values: set(map(int, values))
        ).to_dict()
        return self

    def recommend_for_user(
        self, user_id: int, n: int = 10, candidate_movie_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        excluded = self.rated_by_user.get(int(user_id), set())
        eligible = ~self.ranking["movieId"].isin(excluded)
        if candidate_movie_ids is not None:
            eligible &= self.ranking["movieId"].isin(candidate_movie_ids)
        result = self.ranking[eligible].merge(
            self.movies, on="movieId", how="inner"
        ).sort_values(["positive_count", "mean_rating", "title"], ascending=[False, False, True]).head(n).copy()
        result["relevance"] = result["positive_count"].astype(float)
        result["rank"] = range(1, len(result) + 1)
        result["explanation"] = "Популярно по числу оценок ≥ " + str(self.positive_threshold) + " в train"
        return result.reset_index(drop=True)
