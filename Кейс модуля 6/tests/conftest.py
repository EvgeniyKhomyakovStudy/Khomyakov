import pandas as pd
import pytest


@pytest.fixture
def movies():
    return pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4],
            "title": ["Action One (2000)", "Action Two (2001)", "Comedy One (2002)", "Drama One (2003)"],
            "genres": ["Action|Adventure", "Action|Sci-Fi", "Comedy", "Drama"],
            "year": pd.array([2000, 2001, 2002, 2003], dtype="Int64"),
            "genre_list": [["Action", "Adventure"], ["Action", "Sci-Fi"], ["Comedy"], ["Drama"]],
        }
    )


@pytest.fixture
def ratings():
    return pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 2],
            "movieId": [1, 2, 3, 4, 1, 2],
            "rating": [5.0, 4.5, 3.0, 4.0, 4.0, 5.0],
            "timestamp": [100, 200, 300, 400, 150, 250],
        }
    )
