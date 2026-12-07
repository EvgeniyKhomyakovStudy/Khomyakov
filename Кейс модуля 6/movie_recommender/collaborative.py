"""Гибридный LightFM Logistic и implicit ALS для MovieLens."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightfm import LightFM
from implicit.als import AlternatingLeastSquares
from scipy.sparse import coo_matrix, csr_matrix, hstack, eye
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def build_lightfm_interactions(
    train_ratings: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
) -> tuple[csr_matrix, dict[str, int]]:
    """Строит sparse матрицу LightFM: +1, -1, нейтральные оценки пропускаются."""

    positive = train_ratings["rating"] >= 4.0
    negative = train_ratings["rating"] <= 2.5
    selected = train_ratings[positive | negative]
    if selected.empty:
        raise ValueError("В train нет положительных или отрицательных оценок для LightFM Logistic.")
    rows = selected["userId"].map(user_to_index).to_numpy(dtype=np.int32)
    cols = selected["movieId"].map(movie_to_index).to_numpy(dtype=np.int32)
    values = np.where(selected["rating"].to_numpy(dtype=np.float32) >= 4.0, 1.0, -1.0).astype(np.float32)
    interactions = coo_matrix(
        (values, (rows, cols)), shape=(len(user_to_index), len(movie_to_index)), dtype=np.float32
    ).tocsr()
    interactions.eliminate_zeros()
    return interactions, {
        "positive": int(positive.sum()),
        "negative": int(negative.sum()),
        "neutral_excluded": int((~(positive | negative)).sum()),
        "used": int(len(selected)),
    }


def build_item_features(movies: pd.DataFrame, movie_to_index: dict[int, int]) -> tuple[csr_matrix, list[str]]:
    """Сочетает индивидуальные identity-признаки фильмов и бинарные жанры."""

    n_items = len(movie_to_index)
    genre_names = sorted({genre for genres in movies["genre_list"] for genre in genres})
    genre_to_index = {genre: i for i, genre in enumerate(genre_names)}
    feature_rows: list[int] = []
    feature_cols: list[int] = []
    for row in movies.itertuples(index=False):
        movie_index = movie_to_index.get(int(row.movieId))
        if movie_index is None:
            continue
        for genre in row.genre_list:
            feature_rows.append(movie_index)
            feature_cols.append(genre_to_index[genre])
    genres = csr_matrix(
        (np.ones(len(feature_rows), dtype=np.float32),
         (np.asarray(feature_rows, dtype=np.int32), np.asarray(feature_cols, dtype=np.int32))),
        shape=(n_items, len(genre_names)), dtype=np.float32,
    )
    identity = eye(n_items, dtype=np.float32, format="csr")
    features = normalize(hstack((identity, genres), format="csr", dtype=np.float32), norm="l1", axis=1)
    feature_names = [f"movie_id:{movie_id}" for movie_id, _ in sorted(movie_to_index.items(), key=lambda pair: pair[1])]
    feature_names.extend(f"genre:{genre}" for genre in genre_names)
    return features.tocsr(), feature_names


class LightFMLogisticRecommender:
    """LightFM с бинарной явной обратной связью и item identity + genre features."""

    def __init__(
        self,
        movies: pd.DataFrame,
        user_to_index: dict[int, int],
        movie_to_index: dict[int, int],
        *,
        no_components: int = 32,
        learning_rate: float = 0.05,
        item_alpha: float = 0.0,
        user_alpha: float = 0.0,
        epochs: int = 20,
        num_threads: int = 1,
        random_state: int = 42,
    ) -> None:
        self.movies = movies.copy().reset_index(drop=True)
        self.user_to_index = dict(user_to_index)
        self.movie_to_index = dict(movie_to_index)
        self.index_to_movie = {index: movie_id for movie_id, index in movie_to_index.items()}
        self.known_movie_ids = set(map(int, movie_to_index))
        self.train_movie_ids: set[int] = set()
        self.rated_by_user: dict[int, set[int]] = {}
        self.item_features, self.item_feature_names = build_item_features(self.movies, self.movie_to_index)
        self.interactions: csr_matrix | None = None
        self.interaction_counts = {"positive": 0, "negative": 0, "neutral_excluded": 0, "used": 0}
        self.model = LightFM(
            loss="logistic", no_components=no_components, learning_rate=learning_rate,
            item_alpha=item_alpha, user_alpha=user_alpha, random_state=random_state,
        )
        self.epochs = epochs
        self.num_threads = num_threads
        self.parameters = {
            "loss": "logistic", "no_components": no_components, "learning_rate": learning_rate,
            "item_alpha": item_alpha, "user_alpha": user_alpha, "epochs": epochs,
            "num_threads": num_threads, "random_state": random_state,
        }

    def fit(self, train_ratings: pd.DataFrame) -> "LightFMLogisticRecommender":
        self.train_movie_ids = set(train_ratings["movieId"].astype(int))
        self.rated_by_user = train_ratings.groupby("userId")["movieId"].apply(
            lambda values: set(map(int, values))
        ).to_dict()
        self.interactions, self.interaction_counts = build_lightfm_interactions(
            train_ratings, self.user_to_index, self.movie_to_index
        )
        self.model.fit(
            self.interactions.tocoo(), item_features=self.item_features,
            epochs=self.epochs, num_threads=self.num_threads, verbose=False,
        )
        return self

    def recommend_for_user(
        self, user_id: int, n: int = 10, candidate_movie_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        user_id = int(user_id)
        if user_id not in self.user_to_index or n <= 0:
            return pd.DataFrame()
        seen = self.rated_by_user.get(user_id, set())
        candidate_ids = sorted(
            movie_id for movie_id in self.known_movie_ids
            if movie_id not in seen and (candidate_movie_ids is None or movie_id in candidate_movie_ids)
        )
        if not candidate_ids:
            return pd.DataFrame()
        user_index = self.user_to_index[user_id]
        item_indices = np.asarray([self.movie_to_index[movie_id] for movie_id in candidate_ids], dtype=np.int32)
        scores = self.model.predict(
            np.full(len(item_indices), user_index, dtype=np.int32), item_indices,
            item_features=self.item_features, num_threads=self.num_threads,
        )
        order = np.argsort(-scores, kind="stable")[:n]
        selected_ids = [candidate_ids[index] for index in order]
        result = self.movies.set_index("movieId", drop=False).loc[selected_ids].reset_index(drop=True)
        result["relevance"] = scores[order].astype(float)
        result["rank"] = range(1, len(result) + 1)
        result["explanation"] = "Скрытые предпочтения пользователя и identity/жанровые признаки фильма"
        return result


class ImplicitALSRecommender:
    """implicit CPU ALS по положительным оценкам с исключением всей истории."""

    def __init__(
        self,
        movies: pd.DataFrame,
        user_to_index: dict[int, int],
        movie_to_index: dict[int, int],
        *,
        factors: int = 32,
        regularization: float = 0.05,
        iterations: int = 20,
        confidence_weight: float = 1.0,
        num_threads: int = 1,
        random_state: int = 42,
    ) -> None:
        self.movies = movies.copy().reset_index(drop=True)
        self.user_to_index = dict(user_to_index)
        self.movie_to_index = dict(movie_to_index)
        self.index_to_movie = {index: movie_id for movie_id, index in movie_to_index.items()}
        self.known_movie_ids = set(map(int, movie_to_index))
        self.train_movie_ids: set[int] = set()
        self.rated_by_user: dict[int, set[int]] = {}
        self.interactions = csr_matrix((len(user_to_index), len(movie_to_index)), dtype=np.float32)
        self.positive_rating_count = 0
        self.num_threads = num_threads
        self.confidence_weight = float(confidence_weight)
        if self.confidence_weight <= 0:
            raise ValueError("confidence_weight должен быть больше нуля")
        self.model = AlternatingLeastSquares(
            factors=factors, regularization=regularization, iterations=iterations,
            num_threads=num_threads, random_state=random_state, alpha=self.confidence_weight,
        )
        self.parameters = {
            "factors": factors, "regularization": regularization, "iterations": iterations,
            "confidence_weight": self.confidence_weight, "num_threads": num_threads,
            "random_state": random_state,
        }

    def fit(self, train_ratings: pd.DataFrame) -> "ImplicitALSRecommender":
        self.train_movie_ids = set(train_ratings["movieId"].astype(int))
        self.rated_by_user = train_ratings.groupby("userId")["movieId"].apply(
            lambda values: set(map(int, values))
        ).to_dict()
        positive = train_ratings[train_ratings["rating"] >= 4.0]
        if positive.empty:
            raise ValueError("В train нет положительных оценок для implicit ALS.")
        rows = positive["userId"].map(self.user_to_index).to_numpy(dtype=np.int32)
        cols = positive["movieId"].map(self.movie_to_index).to_numpy(dtype=np.int32)
        # Ненулевые положительные рейтинги здесь — сила наблюдаемого сигнала;
        # негативные, нейтральные и отсутствующие события в ALS не передаются.
        values = positive["rating"].to_numpy(dtype=np.float32)
        self.interactions = csr_matrix(
            (values, (rows, cols)), shape=(len(self.user_to_index), len(self.movie_to_index)), dtype=np.float32
        )
        self.positive_rating_count = int(len(positive))
        # ALS invokes BLAS internally; cap its pool to avoid nested parallelism.
        with threadpool_limits(limits=self.num_threads, user_api="blas"):
            self.model.fit(self.interactions, show_progress=False)
        return self

    def recommend_for_user(
        self, user_id: int, n: int = 10, candidate_movie_ids: set[int] | None = None,
    ) -> pd.DataFrame:
        user_id = int(user_id)
        if user_id not in self.user_to_index or n <= 0:
            return pd.DataFrame()
        seen = self.rated_by_user.get(user_id, set())
        candidate_ids = set(self.known_movie_ids if candidate_movie_ids is None else candidate_movie_ids)
        candidate_ids.difference_update(seen)
        if not candidate_ids:
            return pd.DataFrame()
        user_index = self.user_to_index[user_id]
        item_indices, scores = self.model.recommend(
            user_index, self.interactions[user_index], N=self.interactions.shape[1],
            filter_already_liked_items=False,
        )
        ranked = [
            (self.index_to_movie[int(item_index)], float(score))
            for item_index, score in zip(item_indices, scores)
            if self.index_to_movie[int(item_index)] in candidate_ids
        ][:n]
        if not ranked:
            return pd.DataFrame()
        movie_ids = [movie_id for movie_id, _ in ranked]
        result = self.movies.set_index("movieId", drop=False).loc[movie_ids].reset_index(drop=True)
        result["relevance"] = [score for _, score in ranked]
        result["rank"] = range(1, len(result) + 1)
        result["explanation"] = "Скрытые факторы по положительным оценкам пользователя и похожих пользователей"
        return result

    def recommend_similar(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        """Ищет фильмы с близкими item factors, не создавая матрицу попарных сходств."""
        movie_id = int(movie_id)
        if n <= 0 or movie_id not in self.movie_to_index or not hasattr(self.model, "item_factors"):
            return pd.DataFrame()
        source_index = self.movie_to_index[movie_id]
        factors = np.asarray(self.model.item_factors, dtype=np.float32)
        if source_index >= len(factors):
            return pd.DataFrame()
        norms = np.linalg.norm(factors, axis=1)
        denominator = norms * max(float(norms[source_index]), 1e-12)
        scores = factors @ factors[source_index] / np.maximum(denominator, 1e-12)
        scores[source_index] = -np.inf
        order = np.argsort(-scores, kind="stable")
        order = [int(index) for index in order if index < len(self.index_to_movie)][:n]
        if not order:
            return pd.DataFrame()
        movie_ids = [self.index_to_movie[index] for index in order]
        result = self.movies.set_index("movieId", drop=False).loc[movie_ids].reset_index(drop=True)
        result["relevance"] = scores[order].astype(float)
        result["rank"] = range(1, len(result) + 1)
        result["explanation"] = "Косинусная близость скрытых факторов фильмов ALS; не вероятность интереса"
        return result
