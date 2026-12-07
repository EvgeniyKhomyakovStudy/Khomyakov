"""Контентные рекомендации на основе жанров и косинусного сходства."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity


def _genre_text(value: str) -> str:
    if not value or value == "(no genres listed)":
        return ""
    return " ".join(part.strip().lower().replace("&", "and") for part in value.split("|") if part.strip())


class ContentRecommender:
    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.copy().reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[\w&'-]+\b", lowercase=True)
        texts = self.movies["genres"].fillna("").map(_genre_text)
        # A tiny empty catalog is supported for tests; an all-empty genre catalog
        # receives a single zero-valued feature without introducing fake genres.
        if len(texts) == 0 or not any(texts):
            self.features = csr_matrix((len(texts), 1), dtype=np.float64)
        else:
            self.features = self.vectorizer.fit_transform(texts)
        self.movie_to_index = {int(movie_id): i for i, movie_id in enumerate(self.movies["movieId"])}
        self.known_movie_ids = set(self.movie_to_index)
        self.train_movie_ids: set[int] = set()
        self.rated_by_user: dict[int, set[int]] = {}
        self.train_ratings = pd.DataFrame()

    def fit(self, train_ratings: pd.DataFrame) -> "ContentRecommender":
        self.train_ratings = train_ratings.copy()
        self.train_movie_ids = set(train_ratings["movieId"].astype(int))
        self.rated_by_user = train_ratings.groupby("userId")["movieId"].apply(
            lambda values: set(map(int, values))
        ).to_dict()
        return self

    def _result(self, indices: np.ndarray, scores: np.ndarray, explanations: list[str], n: int) -> pd.DataFrame:
        chosen = self.movies.iloc[indices].copy()
        chosen["relevance"] = scores.astype(float)
        chosen["rank"] = range(1, len(chosen) + 1)
        chosen["explanation"] = explanations[: len(chosen)]
        return chosen.head(n).reset_index(drop=True)

    def recommend_similar(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        movie_id = int(movie_id)
        if movie_id not in self.movie_to_index:
            return pd.DataFrame()
        index = self.movie_to_index[movie_id]
        # Считаем сходство только одной строки запроса со всем каталогом.
        scores = cosine_similarity(self.features[index], self.features, dense_output=True).ravel()
        scores[index] = -1.0
        candidates = np.flatnonzero(scores > 0)
        order = candidates[np.argsort(-scores[candidates], kind="stable")][:n]
        genres = set(self.movies.iloc[index]["genre_list"])
        explanations = []
        for candidate in order:
            shared = sorted(genres.intersection(self.movies.iloc[candidate]["genre_list"]))
            explanations.append("Общие жанры: " + ", ".join(shared) if shared else "Похожие жанровые признаки")
        return self._result(order, scores[order], explanations, n)

    def recommend_for_user(
        self, user_id: int, n: int = 10, positive_threshold: float = 4.0,
        candidate_movie_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        user_id = int(user_id)
        history = self.train_ratings[
            (self.train_ratings["userId"] == user_id) & (self.train_ratings["rating"] >= positive_threshold)
        ]
        if history.empty:
            return pd.DataFrame()
        history = history[history["movieId"].isin(self.movie_to_index)]
        if history.empty:
            return pd.DataFrame()
        seed_indices = history["movieId"].map(self.movie_to_index).to_numpy(dtype=int)
        weights = (history["rating"].to_numpy(dtype=float) - 3.0).clip(min=0.1)
        profile = csr_matrix(weights.reshape(1, -1)) @ self.features[seed_indices]
        profile = normalize(profile)
        scores = cosine_similarity(profile, self.features, dense_output=True).ravel()
        excluded = self.rated_by_user.get(user_id, set())
        candidate_indices = np.array(
            [
                i for i, movie_id in enumerate(self.movies["movieId"])
                if int(movie_id) not in excluded
                and (candidate_movie_ids is None or int(movie_id) in candidate_movie_ids)
            ], dtype=int
        )
        candidate_indices = candidate_indices[scores[candidate_indices] > 0]
        order = candidate_indices[np.argsort(-scores[candidate_indices], kind="stable")][:n]

        explanations: list[str] = []
        seed_genres = [set(self.movies.iloc[i]["genre_list"]) for i in seed_indices]
        for index in order:
            candidate_genres = set(self.movies.iloc[index]["genre_list"])
            overlap = sorted(candidate_genres.intersection(set.union(*seed_genres) if seed_genres else set()))
            explanations.append("Профиль высоких оценок: " + ", ".join(overlap) if overlap else "Похож на высокооценённые фильмы")
        return self._result(order, scores[order], explanations, n)

    def recommend_from_preferences(
        self,
        favorite_genres: list[str] | set[str] | None = None,
        rated_movies: dict[int, float] | None = None,
        n: int = 10,
    ) -> pd.DataFrame:
        """Холодный старт без обращения к неизвестному user embedding.

        Жанры задают положительную часть профиля, а оценки фильмов от 0.5 до 5
        добавляют или вычитают их TF-IDF признаки. Все выбранные фильмы исключаются.
        """
        if n <= 0:
            return pd.DataFrame()
        ratings = {int(movie_id): float(rating) for movie_id, rating in (rated_movies or {}).items()}
        if any(not 0.5 <= rating <= 5.0 for rating in ratings.values()):
            raise ValueError("Оценки cold-start фильмов должны быть от 0.5 до 5.0")

        profile = csr_matrix((1, self.features.shape[1]), dtype=np.float64)
        positive_genres = [str(genre) for genre in (favorite_genres or [])]
        if positive_genres and hasattr(self, "vectorizer") and hasattr(self.vectorizer, "vocabulary_"):
            genre_row = self.vectorizer.transform([_genre_text("|".join(positive_genres))])
            if genre_row.shape[1] == self.features.shape[1]:
                profile = profile + genre_row

        for movie_id, rating in ratings.items():
            index = self.movie_to_index.get(movie_id)
            if index is None:
                continue
            weight = rating - 3.0
            if weight:
                profile = profile + weight * self.features[index]
        profile = normalize(profile)
        if profile.nnz == 0:
            return pd.DataFrame()

        scores = cosine_similarity(profile, self.features, dense_output=True).ravel()
        excluded = set(ratings)
        candidate_indices = np.asarray(
            [i for i, movie_id in enumerate(self.movies["movieId"]) if int(movie_id) not in excluded],
            dtype=int,
        )
        candidate_indices = candidate_indices[scores[candidate_indices] > 0]
        order = candidate_indices[np.argsort(-scores[candidate_indices], kind="stable")][:n]
        seed_genres = set(positive_genres)
        for movie_id, rating in ratings.items():
            if rating >= 4 and movie_id in self.movie_to_index:
                seed_genres.update(self.movies.iloc[self.movie_to_index[movie_id]]["genre_list"])
        explanations = []
        for index in order:
            overlap = sorted(seed_genres.intersection(self.movies.iloc[index]["genre_list"]))
            explanations.append("Совпали предпочтённые жанры: " + ", ".join(overlap) if overlap
                                else "Близость к заданному профилю жанров и оценок")
        return self._result(order, scores[order], explanations, n)
