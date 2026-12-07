"""Детерминированное хронологическое разбиение взаимодействий."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def ratings_fingerprint(ratings: pd.DataFrame) -> str:
    ordered = ratings[["userId", "movieId", "rating", "timestamp"]].sort_values(
        ["userId", "timestamp", "movieId"], kind="mergesort"
    )
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=False).values.tobytes()).hexdigest()


def chronological_split(ratings: pd.DataFrame, train_ratio: float = 0.70, validation_ratio: float = 0.15) -> pd.DataFrame:
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("Доли train и validation должны быть положительными, а в сумме меньше 1.")
    ordered = ratings.sort_values(["userId", "timestamp", "movieId"], kind="mergesort").copy()
    ordered["split"] = "train"
    for _, index in ordered.groupby("userId", sort=False).groups.items():
        positions = ordered.index.get_indexer(index)
        count = len(positions)
        train_end = max(1, int(count * train_ratio))
        validation_end = max(train_end + 1, int(count * (train_ratio + validation_ratio)))
        validation_end = min(validation_end, count - 1) if count > 2 else count
        ordered.loc[index[train_end:validation_end], "split"] = "validation"
        ordered.loc[index[validation_end:], "split"] = "test"
    return ordered.reset_index(drop=True)


def save_split(split: pd.DataFrame, ratings: pd.DataFrame, output_dir: str | Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = ratings_fingerprint(ratings)
    assignments = split[["userId", "movieId", "timestamp", "split"]].copy()
    assignments_path = output_dir / "split_assignments.csv"
    assignments.to_csv(assignments_path, index=False)
    summary = {
        "strategy": "per-user chronological split",
        "train_ratio": 0.70,
        "validation_ratio": 0.15,
        "test_ratio": 0.15,
        "timestamp_column": "timestamp (Unix seconds, UTC)",
        "tie_breakers": ["movieId"],
        "ratings_sha256": fingerprint,
        "row_counts": assignments["split"].value_counts().to_dict(),
    }
    summary_path = output_dir / "split_boundaries.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return assignments_path, summary_path


def load_or_create_split(ratings: pd.DataFrame, output_dir: str | Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    assignments_path, summary_path = output_dir / "split_assignments.csv", output_dir / "split_boundaries.json"
    fingerprint = ratings_fingerprint(ratings)
    if assignments_path.exists() and summary_path.exists():
        metadata = json.loads(summary_path.read_text(encoding="utf-8"))
        if metadata.get("ratings_sha256") == fingerprint:
            assignments = pd.read_csv(assignments_path)
            return ratings.merge(assignments, on=["userId", "movieId", "timestamp"], how="inner")
    split = chronological_split(ratings)
    save_split(split, ratings, output_dir)
    return split
