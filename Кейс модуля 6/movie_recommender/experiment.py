"""Полное локальное сравнение моделей: python -m movie_recommender.experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .benchmark import DEFAULT_LIGHTFM_CONFIG, save_experiment_results, train_and_compare
from .data import load_movielens
from .evaluation import evaluate_simulated_cold_users
from .persistence import save_model_artifacts
from .splits import load_or_create_split, ratings_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def run_experiment(data_dir: str | Path | None = None, output_dir: str | Path | None = None):
    data_dir = Path(data_dir) if data_dir else ROOT / "data" / "ml-latest-small"
    output_dir = Path(output_dir) if output_dir else ROOT / "data" / "processed"
    data = load_movielens(data_dir)
    split = load_or_create_split(data.ratings, output_dir)
    train = split[split["split"].eq("train")].copy()
    validation = split[split["split"].eq("validation")].copy()
    test = split[split["split"].eq("test")].copy()
    models, metrics, tuning, training_resources = train_and_compare(
        data.movies, train, validation, test,
        data.user_to_index, data.movie_to_index, k=10,
    )
    cold_start_metrics = evaluate_simulated_cold_users(
        models["Content-Based Filtering"], validation, test, ks=(5, 10, 20), onboarding_limit=3,
    )
    sample_user_id = int(train["userId"].value_counts().idxmax())
    seen_by_sample_user = set(train.loc[train["userId"].eq(sample_user_id), "movieId"].astype(int))
    sample_recommendations: dict[str, list[dict]] = {}
    for model_name, recommender in models.items():
        recommendations = recommender.recommend_for_user(sample_user_id, n=5)
        if seen_by_sample_user.intersection(recommendations.get("movieId", pd.Series(dtype=int)).astype(int)):
            raise RuntimeError(f"{model_name} вернул уже оценённый фильм для пользователя {sample_user_id}.")
        sample_rows = []
        for row in recommendations.itertuples(index=False):
            year = getattr(row, "year", None)
            sample_rows.append({
                "movieId": int(row.movieId),
                "title": str(row.title),
                "year": None if pd.isna(year) else int(year),
                "genres": str(row.genres),
                "rank": int(row.rank),
                "relevance": float(row.relevance),
                "explanation": str(row.explanation),
            })
        sample_recommendations[model_name] = sample_rows
    metadata = {
        "dataset": "MovieLens Latest Small",
        "method": "per-user chronological 70/15/15; validation tunes LightFM, test is final comparison",
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "users": int(len(data.user_to_index)),
        "movies": int(len(data.movie_to_index)),
        "sample_user_id": sample_user_id,
        "sample_user_train_ratings": int(len(seen_by_sample_user)),
        "sample_recommendations": sample_recommendations,
        "dataset_fingerprint": ratings_fingerprint(data.ratings),
        "split_parameters": json.loads((output_dir / "split_boundaries.json").read_text(encoding="utf-8")),
        "test_positive_threshold": 4.0,
        "lightfm_initial_config": DEFAULT_LIGHTFM_CONFIG,
        "lightfm_selected_config": dict(models["LightFM Logistic"].parameters),
        "implicit_als_config": models["implicit ALS"].parameters,
        "interaction_representation": {
            "lightfm": "rating >=4 => +1, rating <=2.5 => -1, 3/3.5 excluded; item identity+genre features",
            "implicit_als": "rating >=4 only, raw rating as positive confidence; no explicit negatives",
        },
        "training_resources": training_resources,
        "test_metrics_by_model": metrics.to_dict(orient="records"),
        "evaluation_ks": [5, 10, 20],
        "cold_start_protocol": "simulate identity-free new users using up to three earliest validation ratings; evaluate on positive test ratings",
        "cold_start_test_metrics": cold_start_metrics,
    }
    model_dir = ROOT / "models"
    artifact_sizes, manifest_path = save_model_artifacts(
        models, model_dir, metadata, data.user_to_index, data.movie_to_index
    )
    metrics["model_artifact_size_bytes"] = metrics["model"].map(artifact_sizes).fillna(0).astype("int64")
    metadata["model_artifact_sizes_bytes"] = artifact_sizes
    metadata["model_manifest"] = str(manifest_path.relative_to(ROOT))
    paths = save_experiment_results(output_dir, metrics, tuning, metadata)
    cold_start_path = output_dir / "cold_start_test.csv"
    pd.DataFrame([cold_start_metrics]).to_csv(cold_start_path, index=False)
    return models, metrics, tuning, paths, metadata


def main() -> None:
    _, metrics, tuning, paths, metadata = run_experiment()
    print("Final test comparison (K=10):")
    print(metrics.to_string(index=False))
    print("\nLightFM validation tuning:")
    print(tuning.to_string(index=False))
    print("\nSelected LightFM parameters:")
    print(json.dumps(metadata["lightfm_selected_config"], indent=2, ensure_ascii=False))
    print(f"\nActual top-5 recommendations for user {metadata['sample_user_id']} (trained on train only):")
    for name, recommendations in metadata["sample_recommendations"].items():
        print(f"\n{name}:")
        for row in recommendations:
            print(f"{row['rank']}. {row['title']} — {row['genres']} ({row['relevance']:.4f})")
    print("\nSaved:")
    for path in paths:
        print(path)
    print(f"\nSeparate simulated cold-start results: {ROOT / 'data' / 'processed' / 'cold_start_test.csv'}")
    print(json.dumps(metadata["cold_start_test_metrics"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
