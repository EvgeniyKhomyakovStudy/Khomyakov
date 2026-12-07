import pandas as pd

from movie_recommender.content import ContentRecommender
from movie_recommender.evaluation import (
    evaluate_recommender,
    evaluate_recommender_multi_k,
    evaluate_simulated_cold_users,
)
from movie_recommender.splits import chronological_split, load_or_create_split


def test_chronological_split_is_per_user_ordered_and_disjoint(tmp_path):
    rows = []
    for user in [1, 2]:
        for movie in range(20):
            rows.append({"userId": user, "movieId": movie, "rating": 4.0, "timestamp": movie + user * 100})
    ratings = pd.DataFrame(rows)
    split = chronological_split(ratings)
    assert split.groupby("split").size().to_dict() == {"test": 6, "train": 28, "validation": 6}
    for _, user_rows in split.groupby("userId"):
        assert user_rows[user_rows.split.eq("train")].timestamp.max() < user_rows[user_rows.split.eq("validation")].timestamp.min()
        assert user_rows[user_rows.split.eq("validation")].timestamp.max() < user_rows[user_rows.split.eq("test")].timestamp.min()
    assert not set(map(tuple, split[split.split.eq("train")][["userId", "movieId"]].values)) & set(
        map(tuple, split[split.split.eq("test")][["userId", "movieId"]].values)
    )
    first = load_or_create_split(ratings, tmp_path)
    second = load_or_create_split(ratings, tmp_path)
    assert first["split"].tolist() == second["split"].tolist()
    assert (tmp_path / "split_boundaries.json").exists()


class DummyRecommender:
    known_movie_ids = {1, 2, 3, 4}
    train_movie_ids = {1, 2, 3}

    def recommend_for_user(self, user_id, n=10, candidate_movie_ids=None):
        return pd.DataFrame({"movieId": [2, 1, 3][:n]})


def test_evaluation_uses_cold_user_item_buckets_and_excludes_seen():
    train = pd.DataFrame({"userId": [1, 2], "movieId": [1, 2], "rating": [5.0, 4.0], "timestamp": [1, 2]})
    truth = pd.DataFrame(
        {"userId": [1, 1, 3], "movieId": [2, 4, 3], "rating": [5.0, 5.0, 4.5], "timestamp": [5, 6, 7]}
    )
    result = evaluate_recommender(DummyRecommender(), train, truth, k=2)
    assert result["cold_item_positive_events"] == 1
    assert result["cold_user_positive_events"] == 1
    assert result["evaluated_users"] == 1
    assert result["excluded_no_positive_test_users"] == 1
    assert result["excluded_no_warm_positive_test_users"] == 1
    assert result["recall@2"] == 1.0
    assert result["precision@2"] == 0.5
    assert 0.0 <= result["catalog_coverage@2"] <= 1.0
    assert result["recommendation_time_seconds"] >= 0
    assert result["recommendation_peak_rss_mb"] > 0


class OneRelevantRecommender:
    known_movie_ids = {1, 2, 3, 4}
    train_movie_ids = {1, 2, 3}

    def recommend_for_user(self, user_id, n=10, candidate_movie_ids=None):
        return pd.DataFrame({"movieId": [3, 3, 1][:n]})


def test_multi_k_metrics_have_known_values_and_count_excluded_users():
    train = pd.DataFrame({"userId": [1, 2], "movieId": [1, 2], "rating": [5.0, 3.0], "timestamp": [1, 2]})
    truth = pd.DataFrame({"userId": [1], "movieId": [3], "rating": [4.5], "timestamp": [5]})
    metrics = evaluate_recommender_multi_k(OneRelevantRecommender(), train, truth, (5, 10, 20))
    assert metrics["evaluated_users"] == 1
    assert metrics["excluded_no_positive_test_users"] == 1
    assert metrics["precision@5"] == 0.2
    assert metrics["precision@10"] == 0.1
    assert metrics["recall@5"] == 1.0
    assert metrics["ndcg@20"] == 1.0
    assert metrics["catalog_coverage@5"] == 0.25


def test_simulated_cold_user_metrics_use_onboarding_only(movies):
    content = ContentRecommender(movies)
    onboarding = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [5.0], "timestamp": [10]})
    truth = pd.DataFrame({
        "userId": [1, 2], "movieId": [2, 3], "rating": [4.5, 5.0], "timestamp": [20, 30],
    })
    metrics = evaluate_simulated_cold_users(content, onboarding, truth, ks=(1,), onboarding_limit=1)
    assert metrics["evaluation_users"] == 1
    assert metrics["excluded_without_onboarding"] == 1
    assert metrics["cold_user_recall@1"] == 1.0
    assert metrics["cold_user_ndcg@1"] == 1.0
