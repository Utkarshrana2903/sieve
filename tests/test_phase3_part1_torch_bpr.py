import numpy as np
import pandas as pd
import torch

from ml.models.neural.bpr_torch import TorchBPRMF, TorchBPRMFRecommender
from ml.models.neural.dataset import BPRTripletDataset


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    for u in range(4):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0), (u, 2, 1.0), (u, 3, 2.0)])
    for u in range(4, 8):
        rows.extend([(u, 0, 1.0), (u, 1, 2.0), (u, 2, 5.0), (u, 3, 5.0)])
    # User 8 liked item 0 and disliked item 2 -> unseen item 1 should beat item 3
    rows.extend([(8, 0, 5.0), (8, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def test_bpr_triplet_dataset_excludes_seen_and_resamples():
    df = pd.DataFrame(
        [
            (0, 0, 5.0),
            (0, 1, 1.0),  # Low rating still counts as seen -> must never be sampled as negative
            (0, 2, 2.0),
            (1, 3, 4.0),
            (1, 4, 3.0),
        ],
        columns=["user_idx", "item_idx", "rating"],
    )
    ds = BPRTripletDataset(df, n_users=2, n_items=8, relevance_threshold=4.0, seed=42)
    assert len(ds) == 2  # Only ratings >= 4.0 become positives

    seen_by_u = {0: {0, 1, 2}, 1: {3, 4}}
    drawn_epoch1 = []
    for idx in range(len(ds)):
        u, ip, ineg = ds[idx]
        assert ineg not in seen_by_u[u]
        drawn_epoch1.append(ineg)

    # Resampling across multiple epochs must stay leak-free and produce fresh draws
    changed = False
    for _ in range(10):
        ds.resample_negatives()
        drawn_now = []
        for idx in range(len(ds)):
            u, ip, ineg = ds[idx]
            assert ineg not in seen_by_u[u]
            drawn_now.append(ineg)
        if drawn_now != drawn_epoch1:
            changed = True
    assert changed, "Negative resampling did not draw fresh negatives across epochs"


def test_torch_bpr_loss_matches_worked_theory_example():
    # From Phase 03, Part 1 Theory worked example:
    # Triplet 1: pos=0.60, neg=1.10 (margin=-0.50 -> ln(1 + e^0.50) = 0.9741)
    # Triplet 2: pos=1.20, neg=0.20 (margin=+1.00 -> ln(1 + e^-1.00) = 0.3133)
    # Mean = 0.6437
    x_pos = torch.tensor([0.60, 1.20], dtype=torch.float32)
    x_neg = torch.tensor([1.10, 0.20], dtype=torch.float32)
    loss = TorchBPRMF.bpr_loss(x_pos, x_neg)
    assert abs(loss.item() - 0.643669) < 1e-4


def test_torch_bpr_convergence_reproducibility_and_masking():
    df = _synthetic_ratings()
    m1 = TorchBPRMFRecommender(
        n_factors=4, lr=0.05, weight_decay=1e-4, n_epochs=60, batch_size=8, seed=42, prefer_cuda=False
    )
    m1.fit(df, n_users=9, n_items=4)

    m2 = TorchBPRMFRecommender(
        n_factors=4, lr=0.05, weight_decay=1e-4, n_epochs=60, batch_size=8, seed=42, prefer_cuda=False
    )
    m2.fit(df, n_users=9, n_items=4)

    # Deterministic weights under identical seed
    assert torch.allclose(m1.model_.user_emb.weight, m2.model_.user_emb.weight)
    assert torch.allclose(m1.model_.item_emb.weight, m2.model_.item_emb.weight)

    # BPR loss decreases cleanly
    assert m1.history_[-1][1] < m1.history_[0][1]

    # Seen items {0, 2} masked; unseen cluster-A item 1 ranks #1 for user 8
    recs = m1.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
    assert set(recs[8]).isdisjoint({0, 2})
    assert recs[8][0] == 1