import numpy as np
import pandas as pd

from movie_recommender.collaborative import (
    ImplicitALSRecommender,
    LightFMLogisticRecommender,
    build_item_features,
    build_lightfm_interactions,
)
from movie_recommender.content import ContentRecommender
from movie_recommender.persistence import load_model_artifact, save_model_artifacts


def test_lightfm_interactions_encode_positive_negative_and_ignore_neutral():
    train = pd.DataFrame({
        "userId": [10, 10, 10, 20, 20],
        "movieId": [1, 2, 3, 1, 4],
        "rating": [4.0, 2.5, 3.0, 3.5, 5.0],
    })
    interactions, counts = build_lightfm_interactions(train, {10: 0, 20: 1}, {1: 0, 2: 1, 3: 2, 4: 3})
    assert interactions.shape == (2, 4)
    assert interactions.nnz == 3
    assert interactions[0, 0] == 1
    assert interactions[0, 1] == -1
    assert interactions[1, 3] == 1
    assert counts == {"positive": 2, "negative": 1, "neutral_excluded": 2, "used": 3}


def test_item_features_include_identity_and_genres(movies):
    features, names = build_item_features(movies, {1: 0, 2: 1, 3: 2, 4: 3})
    assert features.shape == (4, 4 + 5)
    assert features.nnz == 4 + sum(map(len, movies.genre_list))
    assert names[:4] == ["movie_id:1", "movie_id:2", "movie_id:3", "movie_id:4"]
    assert "genre:Action" in names
    assert np.allclose(np.asarray(features.sum(axis=1)).ravel(), 1.0)


def test_lightfm_logistic_trains_with_features_and_excludes_all_seen(movies):
    train = pd.DataFrame({
        "userId": [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "movieId": [1, 2, 3, 1, 3, 2, 4, 1, 4, 3, 4],
        "rating": [5.0, 2.0, 3.0, 4.5, 2.5, 4.0, 5.0, 2.0, 4.5, 5.0, 1.0],
        "timestamp": list(range(11)),
    })
    user_map = {user_id: i for i, user_id in enumerate(sorted(train.userId.unique()))}
    movie_map = {movie_id: i for i, movie_id in enumerate(movies.movieId)}
    model = LightFMLogisticRecommender(
        movies, user_map, movie_map, no_components=4, learning_rate=0.05,
        epochs=2, num_threads=1, random_state=42,
    ).fit(train)
    assert model.model.loss == "logistic"
    assert model.interaction_counts["positive"] == 6
    assert model.interaction_counts["negative"] == 4
    assert model.interaction_counts["neutral_excluded"] == 1
    result = model.recommend_for_user(1, n=10)
    assert not set(result.movieId) & {1, 2, 3}
    assert np.isfinite(result.relevance).all()
    assert result["rank"].tolist() == list(range(1, len(result) + 1))
    assert model.recommend_for_user(9999).empty


def test_implicit_als_uses_positive_only_and_excludes_all_seen(movies):
    train = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "movieId": [1, 2, 1, 3, 2, 4, 3, 4, 1, 4],
        "rating": [5.0, 2.0, 4.5, 3.5, 4.0, 1.0, 5.0, 2.5, 4.0, 4.5],
        "timestamp": list(range(10)),
    })
    user_map = {user_id: i for i, user_id in enumerate(sorted(train.userId.unique()))}
    movie_map = {movie_id: i for i, movie_id in enumerate(movies.movieId)}
    model = ImplicitALSRecommender(
        movies, user_map, movie_map, factors=4, iterations=2, num_threads=1, random_state=42,
    ).fit(train)
    assert model.positive_rating_count == 6
    assert model.interactions.nnz == 6
    assert model.interactions[0, movie_map[1]] > 0
    assert model.interactions[0, movie_map[2]] == 0
    result = model.recommend_for_user(1, n=10)
    assert not set(result.movieId) & {1, 2}
    assert np.isfinite(result.relevance).all()
    similar = model.recommend_similar(1, n=2)
    assert len(similar) <= 2
    assert 1 not in set(similar.movieId)
    assert model.recommend_similar(9999).empty


def test_cold_start_content_profile_uses_genres_and_ratings(movies):
    model = ContentRecommender(movies)
    result = model.recommend_from_preferences(["Action"], {1: 5.0, 2: 2.0}, n=10)
    assert 1 not in set(result.movieId)
    assert 2 not in set(result.movieId)
    assert result.empty or np.isfinite(result.relevance).all()
    assert model.recommend_from_preferences([], {}, n=10).empty


def test_models_can_be_saved_and_loaded_with_dataset_guard(movies, tmp_path):
    train = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3, 3, 4, 4],
        "movieId": [1, 2, 1, 3, 2, 4, 3, 4],
        "rating": [5.0, 2.0, 4.5, 3.5, 4.0, 1.0, 5.0, 2.5],
        "timestamp": list(range(8)),
    })
    user_map = {i: i - 1 for i in range(1, 5)}
    movie_map = {i: i - 1 for i in range(1, 5)}
    als = ImplicitALSRecommender(movies, user_map, movie_map, factors=3, iterations=2).fit(train)
    lightfm = LightFMLogisticRecommender(
        movies, user_map, movie_map, no_components=3, epochs=2, num_threads=1,
    ).fit(train)
    saved = {
        "implicit ALS": als,
        "LightFM Logistic": lightfm,
        "Content-Based Filtering": ContentRecommender(movies).fit(train),
    }
    metadata = {"dataset_fingerprint": "fixture-sha", "split_parameters": {"seed": 42}}
    sizes, manifest = save_model_artifacts(saved, tmp_path, metadata, user_map, movie_map)
    assert manifest.exists()
    assert all(value > 0 for value in sizes.values())
    loaded, loaded_metadata = load_model_artifact(
        "LightFM Logistic", tmp_path, expected_dataset_fingerprint="fixture-sha"
    )
    expected = lightfm.recommend_for_user(1, n=2)
    actual = loaded.recommend_for_user(1, n=2)
    assert actual.movieId.tolist() == expected.movieId.tolist()
    assert loaded_metadata["dataset_fingerprint"] == "fixture-sha"
    loaded_als, _ = load_model_artifact("implicit ALS", tmp_path, expected_dataset_fingerprint="fixture-sha")
    assert loaded_als.recommend_for_user(1, n=2).movieId.tolist() == als.recommend_for_user(1, n=2).movieId.tolist()
    assert loaded_als.recommend_similar(1, n=2).movieId.tolist() == als.recommend_similar(1, n=2).movieId.tolist()
    try:
        load_model_artifact("LightFM Logistic", tmp_path, expected_dataset_fingerprint="different")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected dataset fingerprint mismatch to reject a stale model")
