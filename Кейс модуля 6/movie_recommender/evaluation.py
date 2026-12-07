"""Единая offline-оценка ranking-рекомендаций на отложенных событиях."""

from __future__ import annotations

import math
import time

import pandas as pd

from .resources import measure_call


def evaluate_recommender_multi_k(
    recommender,
    train: pd.DataFrame,
    truth: pd.DataFrame,
    ks: tuple[int, ...] = (5, 10, 20),
    positive_threshold: float = 4.0,
) -> dict[str, float | int]:
    """Оценивает один общий набор рекомендаций для нескольких K.

    Основная когорта — train users с хотя бы одним положительным test событием
    для warm train-фильма. Cold-start события учитываются отдельно.
    """
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or ks[0] < 1:
        raise ValueError("ks должен содержать положительные значения")
    max_k = ks[-1]
    train_users = set(train["userId"].astype(int))
    train_movies = set(getattr(recommender, "train_movie_ids", recommender.known_movie_ids))
    rated = train.groupby("userId")["movieId"].apply(lambda values: set(map(int, values))).to_dict()
    relevant_by_user: dict[int, set[int]] = {}
    all_positive_test_users: set[int] = set()
    cold_user_events = cold_item_events = 0
    for row in truth[truth["rating"] >= positive_threshold].itertuples(index=False):
        user_id, movie_id = int(row.userId), int(row.movieId)
        if user_id in train_users:
            all_positive_test_users.add(user_id)
        if user_id not in train_users:
            cold_user_events += 1
            continue
        if movie_id not in train_movies:
            cold_item_events += 1
            continue
        relevant_by_user.setdefault(user_id, set()).add(movie_id)

    recommended_by_k: dict[int, set[int]] = {k: set() for k in ks}
    metric_values: dict[int, dict[str, list[float]]] = {
        k: {"precision": [], "recall": [], "ndcg": [], "hit_rate": []} for k in ks
    }
    recommendation_seconds = 0.0

    def evaluate_users() -> None:
        nonlocal recommendation_seconds
        for user_id, relevant in relevant_by_user.items():
            started = time.perf_counter()
            recs = recommender.recommend_for_user(user_id, n=max_k, candidate_movie_ids=train_movies)
            recommendation_seconds += time.perf_counter() - started
            seen = rated.get(user_id, set())
            recommended = []
            already_added: set[int] = set()
            for value in recs.get("movieId", []):
                movie_id = int(value)
                if movie_id not in train_movies or movie_id in seen or movie_id in already_added:
                    continue
                recommended.append(movie_id)
                already_added.add(movie_id)
                if len(recommended) == max_k:
                    break
            for k in ks:
                top_k = recommended[:k]
                hits = [1 if movie_id in relevant else 0 for movie_id in top_k]
                hit_count = sum(hits)
                metric_values[k]["precision"].append(hit_count / k)
                metric_values[k]["recall"].append(hit_count / len(relevant))
                metric_values[k]["hit_rate"].append(float(hit_count > 0))
                dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
                idcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
                metric_values[k]["ndcg"].append(dcg / idcg if idcg else 0.0)
                recommended_by_k[k].update(top_k)

    _, recommendation_memory = measure_call(evaluate_users)

    def mean(values: list[float]) -> float:
        return float(sum(values) / len(values)) if values else 0.0

    catalog_size = len(getattr(recommender, "known_movie_ids", train_movies))
    metrics: dict[str, float | int] = {
        "recommendation_time_seconds": recommendation_seconds,
        "recommendation_seconds_per_user": recommendation_seconds / len(relevant_by_user) if relevant_by_user else 0.0,
        "recommendation_peak_rss_mb": recommendation_memory["peak_rss_mb"],
        "recommendation_peak_rss_delta_mb": recommendation_memory["peak_rss_delta_mb"],
        "evaluated_users": len(relevant_by_user),
        "train_users": len(train_users),
        "users_with_positive_test_events": len(all_positive_test_users),
        "excluded_no_positive_test_users": len(train_users - all_positive_test_users),
        "excluded_no_warm_positive_test_users": len(train_users - set(relevant_by_user)),
        "cold_user_positive_events": cold_user_events,
        "cold_item_positive_events": cold_item_events,
    }
    for k in ks:
        metrics[f"precision@{k}"] = mean(metric_values[k]["precision"])
        metrics[f"recall@{k}"] = mean(metric_values[k]["recall"])
        metrics[f"ndcg@{k}"] = mean(metric_values[k]["ndcg"])
        metrics[f"hit_rate@{k}"] = mean(metric_values[k]["hit_rate"])
        metrics[f"catalog_coverage@{k}"] = len(recommended_by_k[k]) / catalog_size if catalog_size else 0.0
    return metrics


def evaluate_recommender(
    recommender,
    train: pd.DataFrame,
    truth: pd.DataFrame,
    k: int = 10,
    positive_threshold: float = 4.0,
) -> dict[str, float | int]:
    """Совместимый интерфейс для оценки с одним K."""
    return evaluate_recommender_multi_k(recommender, train, truth, (k,), positive_threshold)


def evaluate_simulated_cold_users(
    content_recommender,
    onboarding_ratings: pd.DataFrame,
    truth: pd.DataFrame,
    ks: tuple[int, ...] = (5, 10, 20),
    *,
    onboarding_limit: int = 3,
    positive_threshold: float = 4.0,
) -> dict[str, float | int]:
    """Симулирует нового пользователя, сообщившего до трёх оценок на входе.

    Идентичность и train history целевого пользователя не используются. Первые
    хронологические validation ratings служат только onboarding сигналами,
    а тестовые positive ratings — независимой целью оценки.
    """
    ks = tuple(sorted(set(int(k) for k in ks)))
    if not ks or ks[0] < 1 or onboarding_limit < 1:
        raise ValueError("Нужны положительные ks и onboarding_limit")
    max_k = ks[-1]
    onboarding = onboarding_ratings.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    seeds = {
        int(user_id): dict(zip(
            group["movieId"].head(onboarding_limit).astype(int),
            group["rating"].head(onboarding_limit).astype(float),
        ))
        for user_id, group in onboarding.groupby("userId", sort=False)
    }
    relevant: dict[int, set[int]] = {}
    positive_users = set(truth.loc[truth["rating"] >= positive_threshold, "userId"].astype(int))
    known_items = set(getattr(content_recommender, "known_movie_ids", set()))
    for row in truth[truth["rating"] >= positive_threshold].itertuples(index=False):
        user_id, movie_id = int(row.userId), int(row.movieId)
        if movie_id in known_items:
            relevant.setdefault(user_id, set()).add(movie_id)
    eligible = {user_id: items for user_id, items in relevant.items() if user_id in seeds and items}

    accum = {k: {name: [] for name in ("precision", "recall", "ndcg")} for k in ks}
    coverage = {k: set() for k in ks}
    recommendation_seconds = 0.0
    for user_id, targets in eligible.items():
        started = time.perf_counter()
        recs = content_recommender.recommend_from_preferences(
            favorite_genres=[], rated_movies=seeds[user_id], n=max_k,
        )
        recommendation_seconds += time.perf_counter() - started
        recommended = []
        seen = set(seeds[user_id])
        for value in recs.get("movieId", []):
            movie_id = int(value)
            if movie_id not in seen and movie_id not in recommended:
                recommended.append(movie_id)
            if len(recommended) >= max_k:
                break
        for k in ks:
            top = recommended[:k]
            hits = [int(movie_id in targets) for movie_id in top]
            count = sum(hits)
            accum[k]["precision"].append(count / k)
            accum[k]["recall"].append(count / len(targets))
            dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
            idcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(targets), k)))
            accum[k]["ndcg"].append(dcg / idcg if idcg else 0.0)
            coverage[k].update(top)

    mean = lambda values: float(sum(values) / len(values)) if values else 0.0
    metrics: dict[str, float | int] = {
        "evaluation_users": len(eligible),
        "positive_test_users": len(positive_users),
        "excluded_without_onboarding": len(positive_users - set(seeds)),
        "excluded_without_positive_test": len(set(onboarding["userId"].astype(int)) - positive_users),
        "onboarding_ratings_per_user_max": onboarding_limit,
        "recommendation_time_seconds": recommendation_seconds,
    }
    catalog_size = len(known_items)
    for k in ks:
        metrics[f"cold_user_precision@{k}"] = mean(accum[k]["precision"])
        metrics[f"cold_user_recall@{k}"] = mean(accum[k]["recall"])
        metrics[f"cold_user_ndcg@{k}"] = mean(accum[k]["ndcg"])
        metrics[f"cold_user_catalog_coverage@{k}"] = len(coverage[k]) / catalog_size if catalog_size else 0.0
    return metrics
