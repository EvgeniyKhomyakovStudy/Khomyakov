import pandas as pd

from movie_recommender.content import ContentRecommender
from movie_recommender.popularity import PopularityRecommender


def test_sparse_cosine_similarity_returns_similar_movies(movies):
    model = ContentRecommender(movies)
    result = model.recommend_similar(1, n=10)
    assert 1 not in set(result.movieId)
    assert result.iloc[0].movieId == 2
    assert 0 < result.iloc[0].relevance <= 1
    assert "Action" in result.iloc[0].explanation


def test_personal_profile_uses_positive_train_ratings_and_excludes_rated(movies, ratings):
    model = ContentRecommender(movies).fit(ratings)
    result = model.recommend_for_user(1, n=10)
    assert 1 not in set(result.movieId)
    assert 2 not in set(result.movieId)
    assert 3 not in set(result.movieId)
    assert 4 not in set(result.movieId)
    # The only positively rated action seed points to the other action movie,
    # but that movie is already in this synthetic user's observed history.
    assert result.empty


def test_personal_profile_recommends_unrated_genre_neighbor(movies):
    import pandas as pd

    train = pd.DataFrame({"userId": [1], "movieId": [1], "rating": [5.0], "timestamp": [100]})
    result = ContentRecommender(movies).fit(train).recommend_for_user(1, n=10)
    assert result.iloc[0].movieId == 2
    assert "Action" in result.iloc[0].explanation


def test_popularity_uses_positive_train_counts_and_excludes_seen(movies, ratings):
    train = ratings[~((ratings.userId == 1) & (ratings.movieId == 4))].copy()
    train = pd.concat(
        [train, pd.DataFrame({"userId": [2], "movieId": [4], "rating": [4.0], "timestamp": [500]})],
        ignore_index=True,
    )
    model = PopularityRecommender(movies).fit(train)
    result = model.recommend_for_user(1, n=10)
    assert 1 not in set(result.movieId)
    assert 2 not in set(result.movieId)
    assert result.iloc[0].movieId == 4
    assert result.iloc[0].positive_count == 1
