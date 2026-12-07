"""Загрузка, проверка и представление данных MovieLens."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix

from .preprocessing import preprocess_movies, preprocess_ratings, preprocess_tags


@dataclass
class MovieLensData:
    movies: pd.DataFrame
    ratings: pd.DataFrame
    tags: pd.DataFrame
    user_to_index: dict[int, int]
    movie_to_index: dict[int, int]
    interaction_matrix: csr_matrix


def load_movielens(data_dir: str | Path) -> MovieLensData:
    data_dir = Path(data_dir)
    movies_path, ratings_path = data_dir / "movies.csv", data_dir / "ratings.csv"
    if not movies_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(
            f"Не найдены movies.csv и ratings.csv в {data_dir}. "
            "Распакуйте MovieLens Latest Small в data/ml-latest-small."
        )

    movies = preprocess_movies(pd.read_csv(movies_path))
    ratings = preprocess_ratings(pd.read_csv(ratings_path), set(movies["movieId"]))
    tags_path = data_dir / "tags.csv"
    tags = preprocess_tags(pd.read_csv(tags_path), set(movies["movieId"])) if tags_path.exists() else pd.DataFrame()

    users = sorted(ratings["userId"].unique().tolist())
    movie_ids = sorted(movies["movieId"].unique().tolist())
    user_to_index = {user_id: index for index, user_id in enumerate(users)}
    movie_to_index = {movie_id: index for index, movie_id in enumerate(movie_ids)}
    row = ratings["userId"].map(user_to_index).to_numpy()
    col = ratings["movieId"].map(movie_to_index).to_numpy()
    # Ненулевое значение означает только наблюдаемую оценку. Пропущенные пары
    # остаются отсутствующими элементами CSR, а не неявными отрицательными оценками.
    matrix = csr_matrix((ratings["rating"].to_numpy(), (row, col)), shape=(len(users), len(movie_ids)))
    return MovieLensData(movies, ratings, tags, user_to_index, movie_to_index, matrix)
