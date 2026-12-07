"""Сохранение локальных артефактов моделей, созданных этим проектом."""

from __future__ import annotations

import json
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np


FORMAT_VERSION = 1
MODEL_FILES = {
    "Popularity Baseline": "popularity_baseline.joblib",
    "Content-Based Filtering": "content_based.joblib",
    "implicit ALS": "implicit_als.joblib",
    "LightFM Logistic": "lightfm_logistic.joblib",
}


def json_safe(value: Any) -> Any:
    """Преобразует numpy-скаляры и NaN в совместимые со стандартным JSON типы."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def package_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "lightfm", "implicit", "joblib")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def save_model_artifacts(
    models: dict[str, Any],
    model_dir: str | Path,
    metadata: dict[str, Any],
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
) -> tuple[dict[str, int], Path]:
    """Сохраняет модели вместе с их преобразователями и индексными mapping-ами."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "manifest.json"
    previous_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_manifest = {}
        if previous_manifest.get("created_by") != "movie-recommender project":
            previous_manifest = {}
    sizes: dict[str, int] = {}
    model_configs = dict(previous_manifest.get("model_configs", {}))
    training_info = dict(previous_manifest.get("training_info", {}))
    for model_name, filename in MODEL_FILES.items():
        if model_name not in models:
            continue
        model = models[model_name]
        parameters = getattr(model, "parameters", None)
        if parameters is None and model_name == "Popularity Baseline":
            parameters = {"positive_threshold": float(model.positive_threshold)}
        if parameters is None and model_name == "Content-Based Filtering":
            parameters = {"features": "TF-IDF genres", "ngram_range": [1, 1]}
        model_configs[model_name] = json_safe(parameters or {})
        training_info[model_name] = json_safe(getattr(model, "training_info", {}))
        path = model_dir / filename
        payload = {
            "created_by": "movie-recommender project",
            "format_version": FORMAT_VERSION,
            "name": model_name,
            "metadata": metadata,
            "model": model,
            "user_to_index": user_to_index,
            "movie_to_index": movie_to_index,
            "parameters": model_configs[model_name],
            "training_info": training_info[model_name],
        }
        joblib.dump(payload, path, compress=3)
        sizes[model_name] = path.stat().st_size

    model_entries = dict(previous_manifest.get("model_files", {}))
    for name, size in sizes.items():
        model_entries[name] = {"file": MODEL_FILES[name], "size_bytes": size}
    # Keep only safe, known artifacts that still exist in the project directory.
    model_entries = {
        name: entry for name, entry in model_entries.items()
        if name in MODEL_FILES
        and entry.get("file") == MODEL_FILES[name]
        and (model_dir / MODEL_FILES[name]).is_file()
        and (model_dir / MODEL_FILES[name]).stat().st_size == entry.get("size_bytes")
    }

    # Manifest не содержит исполняемого контента и описывает точные артефакты.
    manifest = {
        "created_by": "movie-recommender project",
        "format_version": FORMAT_VERSION,
        "metadata": metadata,
        "package_versions": package_versions(),
        "user_to_index": {str(key): int(value) for key, value in user_to_index.items()},
        "movie_to_index": {str(key): int(value) for key, value in movie_to_index.items()},
        "model_files": {
            name: model_entries[name] for name in MODEL_FILES if name in model_entries
        },
        "model_configs": model_configs,
        "training_info": training_info,
    }
    manifest_path.write_text(json.dumps(json_safe(manifest), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return sizes, manifest_path


def load_model_artifact(
    model_name: str,
    model_dir: str | Path,
    *,
    expected_dataset_fingerprint: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Загружает только файл с фиксированным именем из локального каталога моделей.

    joblib использует pickle: загружать следует только собственные доверенные
    артефакты, созданные этой функцией, а не файлы из произвольных источников.
    """
    if model_name not in MODEL_FILES:
        raise KeyError(f"Неизвестная модель: {model_name}")
    root = Path(model_dir).resolve()
    path = (root / MODEL_FILES[model_name]).resolve()
    if path.parent != root or not path.is_file():
        raise FileNotFoundError(f"Артефакт модели не найден в {root}: {MODEL_FILES[model_name]}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Manifest обученных моделей отсутствует; выполните обучение через приложение")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest.get("model_files", {}).get(model_name, {})
    if entry.get("file") != MODEL_FILES[model_name] or entry.get("size_bytes") != path.stat().st_size:
        raise ValueError("Файл модели отсутствует в manifest или его размер не совпадает")
    payload = joblib.load(path)
    if payload.get("created_by") != "movie-recommender project" or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Артефакт не создан поддерживаемым форматом проекта")
    if payload.get("name") != model_name:
        raise ValueError("Имя модели в артефакте не совпадает с запрошенным")
    metadata = payload.get("metadata", {})
    saved_fingerprint = metadata.get("dataset_fingerprint")
    if expected_dataset_fingerprint and saved_fingerprint != expected_dataset_fingerprint:
        raise ValueError("Артефакт обучен на другой версии данных; запустите сравнение моделей заново")
    model = payload.get("model")
    model.user_to_index = payload["user_to_index"]
    model.movie_to_index = payload["movie_to_index"]
    return model, metadata
