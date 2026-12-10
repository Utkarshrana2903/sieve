import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage,
    evaluate_top_k,
    intra_list_diversity,
    mae,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    rmse,
)
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-1m"


def test_temporal_split_zero_leakage():
    train = pd.read_parquet(PROC_DIR / "train.parquet")
    val = pd.read_parquet(PROC_DIR / "val.parquet")
    test = pd.read_parquet(PROC_DIR / "test.parquet")

    # 1. Every user appears in all three splits
    assert set(train["user_id"]) == set(val["user_id"]) == set(test["user_id"])
    assert len(train) + len(val) + len(test) == 1_000_209

    # 2. Strict chronological order per user: max(train) <= min(val) <= max(val) <= min(test)
    t_max = train.groupby("user_id")["timestamp"].max()
    v_min = val.groupby("user_id")["timestamp"].min()
    v_max = val.groupby("user_id")["timestamp"].max()
    te_min = test.groupby("user_id")["timestamp"].min()

    assert (t_max <= v_min).all(), "Temporal leakage detected between train and val!"
    assert (v_max <= te_min).all(), "Temporal leakage detected between val and test!"

    # 3. Zero duplicate (user, movie) pairs across splits
    train_pairs = set(zip(train["user_id"], train["movie_id"]))
    val_pairs = set(zip(val["user_id"], val["movie_id"]))
    test_pairs = set(zip(test["user_id"], test["movie_id"]))

    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert val_pairs.isdisjoint(test_pairs)


def test_week3_worked_example_metrics():
    # Exact worked example from Week 3 Theory: 3 relevant items, hits at rank #1 and rank #4
    relevant = {10, 20, 30}
    recommended = [10, 99, 98, 20, 97, 96, 95, 94, 93, 92]

    assert precision_at_k(recommended, relevant, k=10) == pytest.approx(0.200, abs=1e-4)
    assert recall_at_k(recommended, relevant, k=10) == pytest.approx(2 / 3, abs=1e-4)
    assert ndcg_at_k(recommended, relevant, k=10) == pytest.approx(0.671386, abs=1e-4)
    assert average_precision_at_k(recommended, relevant, k=10) == pytest.approx(0.500, abs=1e-4)

    # Axis A sanity check
    assert rmse([4.0, 2.0], [3.0, 3.0]) == pytest.approx(1.0)
    assert mae([4.0, 2.0], [3.0, 3.0]) == pytest.approx(1.0)


def test_beyond_relevance_and_harness():
    # Two orthogonal unit vectors -> cosine sim = 0 -> dissimilarity = 1.0
    vecs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    assert intra_list_diversity([0, 1], vecs) == pytest.approx(1.0)
    assert intra_list_diversity([0, 2], vecs) == pytest.approx(0.0)
    assert catalog_coverage([[0, 1], [1, 2]], catalog_size=6) == pytest.approx(0.5)

    out = evaluate_top_k(
        recommendations={0: [0, 1]},
        ground_truth={0: {0}},
        train_item_counts={0: 100, 1: 10},
        catalog_size=10,
        k=2,
        item_vectors=vecs,
    )
    assert out["ndcg_at_2"] == pytest.approx(1.0)
    assert out["ild_at_2"] == pytest.approx(1.0)
    assert out["arp_at_2"] == pytest.approx(55.0)
    expected_novelty = 0.5 * (-np.log2(100 / 110) + -np.log2(10 / 110))
    assert out["novelty_at_2"] == pytest.approx(expected_novelty, abs=1e-5)


def test_mlflow_smoke_log():
    manifest_path = PROC_DIR / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    with start_sieve_run(
        run_name="E00_week3_infra_smoke_test",
        params={"dataset": manifest["dataset"], "split_hash": manifest["split_hash"]},
        tags={"phase": "phase_01_week_03", "type": "infra_verification"},
    ) as run:
        log_metrics_and_artifacts(
            metrics={"n_train": manifest["n_train"], "n_test": manifest["n_test"]},
            artifact_paths=[manifest_path],
        )
        assert run.info.run_id is not None