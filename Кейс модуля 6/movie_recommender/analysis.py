"""Описательные статистики для учебного анализа данных."""

from __future__ import annotations

import pandas as pd


def dataset_summary(movies: pd.DataFrame, ratings: pd.DataFrame, interaction_matrix) -> dict:
    total_cells = interaction_matrix.shape[0] * interaction_matrix.shape[1]
    return {
        "users": int(ratings["userId"].nunique()),
        "movies": int(movies["movieId"].nunique()),
        "ratings": int(len(ratings)),
        "mean_rating": float(ratings["rating"].mean()) if len(ratings) else float("nan"),
        "sparsity": float(1 - interaction_matrix.nnz / total_cells) if total_cells else 0.0,
        "ratings_per_user": ratings.groupby("userId").size().rename("rating_count").sort_values(ascending=False),
        "rating_distribution": ratings["rating"].value_counts().sort_index(),
    }


def popular_genres(movies: pd.DataFrame) -> pd.Series:
    exploded = movies[["movieId", "genre_list"]].explode("genre_list").dropna(subset=["genre_list"])
    return exploded["genre_list"].value_counts()


def top_rated_movies(ratings: pd.DataFrame, movies: pd.DataFrame, min_ratings: int = 50) -> pd.DataFrame:
    stats = ratings.groupby("movieId")["rating"].agg(mean_rating="mean", rating_count="count").reset_index()
    stats = stats[stats["rating_count"] >= min_ratings]
    return stats.merge(movies, on="movieId", how="left").sort_values(
        ["mean_rating", "rating_count", "title"], ascending=[False, False, True]
    ).reset_index(drop=True)


def most_popular_movies(ratings: pd.DataFrame, movies: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    stats = ratings.groupby("movieId").agg(rating_count=("rating", "size"), mean_rating=("rating", "mean"))
    return stats.reset_index().merge(movies, on="movieId", how="left").sort_values(
        ["rating_count", "mean_rating", "title"], ascending=[False, False, True]
    ).head(limit).reset_index(drop=True)
