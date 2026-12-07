"""Очистка MovieLens CSV без изменения исходных файлов."""

from __future__ import annotations

import re

import pandas as pd

YEAR_PATTERN = re.compile(r"\((\d{4})\)\s*$")
ALLOWED_RATINGS = {value / 2 for value in range(1, 11)}


def preprocess_movies(movies: pd.DataFrame) -> pd.DataFrame:
    required = {"movieId", "title", "genres"}
    missing = required.difference(movies.columns)
    if missing:
        raise ValueError(f"В movies.csv отсутствуют столбцы: {sorted(missing)}")

    result = movies.copy().drop_duplicates()
    result["movieId"] = pd.to_numeric(result["movieId"], errors="coerce")
    result = result.dropna(subset=["movieId", "title"])
    result = result[result["movieId"] % 1 == 0]
    result["movieId"] = result["movieId"].astype("int64")
    result["title"] = result["title"].astype(str).str.strip()
    result = result[result["title"].ne("")]
    result["genres"] = result["genres"].fillna("(no genres listed)").astype(str).str.strip()
    result = result.drop_duplicates(subset="movieId", keep="first")

    extracted = result["title"].str.extract(YEAR_PATTERN)[0]
    result["year"] = pd.to_numeric(extracted, errors="coerce").astype("Int64")
    result["genre_list"] = result["genres"].map(
        lambda value: []
        if value in {"", "(no genres listed)"}
        else [genre.strip() for genre in value.split("|") if genre.strip()]
    )
    return result.reset_index(drop=True)


def preprocess_ratings(ratings: pd.DataFrame, valid_movie_ids: set[int]) -> pd.DataFrame:
    required = {"userId", "movieId", "rating", "timestamp"}
    missing = required.difference(ratings.columns)
    if missing:
        raise ValueError(f"В ratings.csv отсутствуют столбцы: {sorted(missing)}")

    result = ratings.copy().drop_duplicates()
    for column in ("userId", "movieId", "rating", "timestamp"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["userId", "movieId", "rating", "timestamp"])
    result = result[(result["userId"] % 1 == 0) & (result["movieId"] % 1 == 0)]
    result = result[(result["timestamp"] % 1 == 0) & result["rating"].isin(ALLOWED_RATINGS)]
    result["userId"] = result["userId"].astype("int64")
    result["movieId"] = result["movieId"].astype("int64")
    result["timestamp"] = result["timestamp"].astype("int64")
    result = result[result["movieId"].isin(valid_movie_ids)]
    # Повторные оценки одной пары считаются обновлённым взаимодействием:
    # оставляем наиболее позднюю оценку для матрицы и holdout-оценки.
    result = result.sort_values(["timestamp"], kind="mergesort")
    result = result.drop_duplicates(["userId", "movieId"], keep="last")
    result["rated_at"] = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    return result.sort_values(["userId", "timestamp", "movieId"], kind="mergesort").reset_index(drop=True)


def preprocess_tags(tags: pd.DataFrame, valid_movie_ids: set[int]) -> pd.DataFrame:
    expected = ["userId", "movieId", "tag", "timestamp"]
    if not set(expected).issubset(tags.columns):
        return pd.DataFrame(columns=expected + ["tagged_at"])
    result = tags[expected].copy().drop_duplicates()
    result["userId"] = pd.to_numeric(result["userId"], errors="coerce")
    result["movieId"] = pd.to_numeric(result["movieId"], errors="coerce")
    result["timestamp"] = pd.to_numeric(result["timestamp"], errors="coerce")
    result["tag"] = result["tag"].fillna("").astype(str).str.strip()
    result = result.dropna(subset=["userId", "movieId", "timestamp"])
    result = result[(result["userId"] % 1 == 0) & (result["movieId"] % 1 == 0)]
    result = result[result["movieId"].isin(valid_movie_ids) & result["tag"].ne("")]
    result["userId"] = result["userId"].astype("int64")
    result["movieId"] = result["movieId"].astype("int64")
    result["timestamp"] = result["timestamp"].astype("int64")
    result["tagged_at"] = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    return result.reset_index(drop=True)
