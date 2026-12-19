import pandas as pd

from ml.preprocessing.split_ml32m import aggregate_train_safe_tags, per_user_temporal_split
from scripts.sync_tmdb_catalog import PURE_TMDB_ID_OFFSET, build_semantic_text, parse_tmdb_movie_payload


def test_ml32m_temporal_split_and_train_safe_tags():
    rows = []
    for u in (1, 2):
        for i in range(20):
            rows.append({"user_id": u, "movie_id": 100 + i, "rating": 4.5, "timestamp": 1000 + i * 10})
    df = pd.DataFrame(rows)
    tr, va, te = per_user_temporal_split(df, train_ratio=0.80, val_ratio=0.10)

    assert len(tr) == 32 and len(va) == 4 and len(te) == 4
    for u in (1, 2):
        assert tr[tr.user_id == u]["timestamp"].max() < va[va.user_id == u]["timestamp"].min()
        assert va[va.user_id == u]["timestamp"].max() < te[te.user_id == u]["timestamp"].min()

    # Tag at ts=1050 is inside train (<=1150); tag at ts=1190 is in test and must be excluded
    tags = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 100, "tag": "Cyberpunk", "timestamp": 1050},
            {"user_id": 1, "movie_id": 100, "tag": "FutureLeakTag", "timestamp": 1190},
        ]
    )
    safe = aggregate_train_safe_tags(tags, tr)
    assert safe.loc[100] == "cyberpunk"


def test_tmdb_payload_parsing_and_semantic_text():
    sample = {
        "title": "Dune: Part Two",
        "original_title": "Dune: Part Two",
        "release_date": "2024-02-27",
        "genres": [{"id": 878, "name": "Science Fiction"}, {"id": 12, "name": "Adventure"}],
        "overview": "Paul Atreides unites with the Fremen on Arrakis.",
        "runtime": 166,
        "poster_path": "/poster.jpg",
        "backdrop_path": "/backdrop.jpg",
        "popularity": 120.5,
        "vote_average": 8.2,
        "vote_count": 5400,
        "status": "Released",
        "credits": {
            "crew": [{"job": "Director", "name": "Denis Villeneuve"}],
            "cast": [{"name": "Timothee Chalamet"}, {"name": "Zendaya"}],
        },
        "keywords": {"keywords": [{"name": "desert"}, {"name": "prophecy"}]},
    }
    parsed = parse_tmdb_movie_payload(693134, sample)
    assert parsed["release_year"] == 2024
    assert parsed["director"] == "Denis Villeneuve"
    assert "Zendaya" in parsed["top_cast"]
    assert PURE_TMDB_ID_OFFSET + 693134 > 1_000_000

    text = build_semantic_text(parsed)
    assert "Dune: Part Two (2024)" in text
    assert "Denis Villeneuve" in text
    assert "desert" in text