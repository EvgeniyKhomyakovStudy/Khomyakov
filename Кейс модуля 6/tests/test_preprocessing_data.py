from pathlib import Path

import pandas as pd

from movie_recommender.data import load_movielens
from movie_recommender.preprocessing import preprocess_movies, preprocess_ratings


ROOT = Path(__file__).resolve().parents[1]


def test_movie_preprocessing_extracts_year_and_genres():
    source = pd.DataFrame(
        {"movieId": [7, 8], "title": ["Example (1999)", "No year"], "genres": ["Action|Sci-Fi", None]}
    )
    result = preprocess_movies(source)
    assert result.loc[0, "year"] == 1999
    assert result.loc[0, "genre_list"] == ["Action", "Sci-Fi"]
    assert result.loc[1, "genre_list"] == []
    assert pd.isna(result.loc[1, "year"])


def test_ratings_validation_deduplication_and_unknown_movie_drop():
    source = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2],
            "movieId": [10, 10, 11, 99],
            "rating": [3.0, 5.0, 6.0, 4.0],
            "timestamp": [10, 20, 30, 40],
        }
    )
    result = preprocess_ratings(source, {10, 11})
    assert len(result) == 1
    assert result.iloc[0].rating == 5.0
    assert result.iloc[0].timestamp == 20
    assert str(result.iloc[0].rated_at.tz) == "UTC"


def test_real_movielens_loads_and_sparse_matrix_keeps_only_observed_ratings():
    data = load_movielens(ROOT / "data" / "ml-latest-small")
    assert len(data.movies) == 9742
    assert len(data.ratings) == 100836
    assert data.interaction_matrix.nnz == len(data.ratings)
    assert data.interaction_matrix.shape == (610, 9742)
    assert data.interaction_matrix[0, data.movie_to_index[1]] > 0
    assert data.tags["tag"].ne("").all()
