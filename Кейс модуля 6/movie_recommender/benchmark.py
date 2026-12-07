"""Обучение, validation tuning и сравнение четырёх рекомендателей."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .collaborative import ImplicitALSRecommender, LightFMLogisticRecommender
from .content import ContentRecommender
from .evaluation import evaluate_recommender, evaluate_recommender_multi_k
from .popularity import PopularityRecommender
from .persistence import json_safe
from .resources import measure_call

DEFAULT_LIGHTFM_CONFIG: dict[str, Any] = {
    "loss": "logistic",
    "no_components": 32,
    "learning_rate": 0.05,
    "item_alpha": 0.0,
    "user_alpha": 0.0,
    "epochs": 20,
    "num_threads": 1,
    "random_state": 42,
}

# Небольшая учебная сетка. Точно включает исходные параметры пользователя;
# выбор делается по validation NDCG@10, test до выбора не читается.
LIGHTFM_CANDIDATES = [
    DEFAULT_LIGHTFM_CONFIG.copy(),
    {**DEFAULT_LIGHTFM_CONFIG, "no_components": 16},
    {**DEFAULT_LIGHTFM_CONFIG, "learning_rate": 0.025},
    {**DEFAULT_LIGHTFM_CONFIG, "learning_rate": 0.1},
]


def tune_lightfm(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
    *,
    k: int = 10,
) -> tuple[LightFMLogisticRecommender, dict[str, Any], pd.DataFrame, dict[str, float]]:
    trials: list[dict[str, Any]] = []
    best: tuple[tuple[float, float], LightFMLogisticRecommender, dict[str, Any], dict[str, float]] | None = None
    total_tuning_seconds = 0.0
    for config in LIGHTFM_CANDIDATES:
        model, fit_resources = measure_call(
            lambda config=config: LightFMLogisticRecommender(
                movies, user_to_index, movie_to_index,
                no_components=config["no_components"], learning_rate=config["learning_rate"],
                item_alpha=config["item_alpha"], user_alpha=config["user_alpha"],
                epochs=config["epochs"], num_threads=config["num_threads"],
                random_state=config["random_state"],
            ).fit(train)
        )
        total_tuning_seconds += fit_resources["duration_seconds"]
        metrics = evaluate_recommender(model, train, validation, k=k)
        trial = {
            **config,
            "validation_precision": metrics[f"precision@{k}"],
            "validation_recall": metrics[f"recall@{k}"],
            "validation_ndcg": metrics[f"ndcg@{k}"],
            "validation_catalog_coverage": metrics[f"catalog_coverage@{k}"],
            "fit_seconds": fit_resources["duration_seconds"],
            "fit_peak_rss_mb": fit_resources["peak_rss_mb"],
        }
        trials.append(trial)
        score = (float(metrics[f"ndcg@{k}"]), float(metrics[f"precision@{k}"]))
        if best is None or score > best[0]:
            best = (score, model, config.copy(), fit_resources)

    assert best is not None
    _, model, selected_config, fit_resources = best
    fit_resources = {**fit_resources, "tuning_total_seconds": float(total_tuning_seconds)}
    return model, selected_config, pd.DataFrame(trials), fit_resources


def train_and_compare(
    movies: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
    *,
    k: int = 10,
    evaluation_ks: tuple[int, ...] = (5, 10, 20),
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    lightfm, selected_config, tuning, lightfm_resources = tune_lightfm(
        movies, train, validation, user_to_index, movie_to_index, k=k
    )
    factories = {
        "Popularity Baseline": lambda: PopularityRecommender(movies).fit(train),
        "Content-Based Filtering": lambda: ContentRecommender(movies).fit(train),
        "implicit ALS": lambda: ImplicitALSRecommender(
            movies, user_to_index, movie_to_index, factors=32, regularization=0.05,
            iterations=20, num_threads=1, random_state=42,
        ).fit(train),
    }
    models: dict[str, Any] = {"LightFM Logistic": lightfm}
    training_resources: dict[str, dict[str, float]] = {"LightFM Logistic": lightfm_resources}
    for name, factory in factories.items():
        models[name], training_resources[name] = measure_call(factory)

    for name, model in models.items():
        model.training_info = dict(training_resources[name])

    rows: list[dict[str, Any]] = []
    for name in ("Popularity Baseline", "Content-Based Filtering", "implicit ALS", "LightFM Logistic"):
        metrics = evaluate_recommender_multi_k(models[name], train, test, ks=evaluation_ks)
        resources = training_resources[name]
        row = {
            "model": name,
            **metrics,
            "training_time_seconds": resources["duration_seconds"],
            "training_rss_delta_mb": resources["rss_delta_mb"],
            "training_peak_rss_mb": resources["peak_rss_mb"],
            "training_peak_rss_delta_mb": resources["peak_rss_delta_mb"],
        }
        if name == "LightFM Logistic":
            row["tuning_total_seconds"] = resources["tuning_total_seconds"]
            row["selected_config"] = json.dumps(selected_config, ensure_ascii=False, sort_keys=True)
        if name == "LightFM Logistic":
            row["positive_train_interactions"] = lightfm.interaction_counts["positive"]
            row["negative_train_interactions"] = lightfm.interaction_counts["negative"]
            row["neutral_ratings_excluded"] = lightfm.interaction_counts["neutral_excluded"]
        if name == "implicit ALS":
            row["positive_train_interactions"] = models[name].positive_rating_count
        rows.append(row)
    return models, pd.DataFrame(rows), tuning, training_resources


def save_experiment_results(
    output_dir: str | Path,
    metrics: pd.DataFrame,
    tuning: pd.DataFrame,
    metadata: dict[str, Any],
) -> tuple[Path, Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "model_comparison_test.csv"
    tuning_path = output_dir / "lightfm_validation_tuning.csv"
    metadata_path = output_dir / "model_comparison_metadata.json"
    metrics.to_csv(metrics_path, index=False)
    tuning.to_csv(tuning_path, index=False)
    metadata_path.write_text(
        json.dumps(json_safe(metadata), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    return metrics_path, tuning_path, metadata_path
