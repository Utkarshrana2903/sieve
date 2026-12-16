import pandas as pd
import torch

from ml.models.neural.dataset import NCFPointwiseDataset
from ml.models.neural.ncf import NCFRecommender, NeuMF


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    for u in range(4):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0), (u, 2, 1.0), (u, 3, 2.0)])
    for u in range(4, 8):
        rows.extend([(u, 0, 1.0), (u, 1, 2.0), (u, 2, 5.0), (u, 3, 5.0)])
    # User 8 liked item 0 and disliked item 2 -> unseen item 1 should beat item 3
    rows.extend([(8, 0, 5.0), (8, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def test_ncf_pointwise_dataset_labels_masking_and_resampling():
    df = pd.DataFrame(
        [
            (0, 0, 5.0),
            (0, 1, 1.0),  # Low rating still seen -> must never be sampled as negative
            (0, 2, 2.0),
            (1, 3, 4.0),
            (1, 4, 3.0),
        ],
        columns=["user_idx", "item_idx", "rating"],
    )
    ds = NCFPointwiseDataset(df, n_users=2, n_items=10, num_negatives=4, relevance_threshold=4.0, seed=42)
    assert len(ds) == 2 * (1 + 4)

    seen_by_u = {0: {0, 1, 2}, 1: {3, 4}}
    pos_count = 0
    neg_items_ep1 = []
    for idx in range(len(ds)):
        u, item, label = ds[idx]
        if label == 1.0:
            pos_count += 1
        else:
            assert label == 0.0
            assert item not in seen_by_u[u]
            neg_items_ep1.append(item)
    assert pos_count == 2

    changed = False
    for _ in range(10):
        ds.resample_negatives()
        neg_now = []
        for idx in range(len(ds)):
            u, item, label = ds[idx]
            if label == 0.0:
                assert item not in seen_by_u[u]
                neg_now.append(item)
        if neg_now != neg_items_ep1:
            changed = True
    assert changed, "NCFPointwiseDataset did not resample fresh negatives"


def test_neumf_matches_worked_theory_example():
    # From Phase 03, Part 2 Theory worked example:
    # GMF: p_u^G = [0.8, 0.2], q_i^G = [0.5, 0.4] -> phi_gmf = [0.40, 0.08]
    # MLP: p_u^M = [0.6, -0.3], q_i^M = [0.4, 0.9] -> pre-act [0.55, -0.20] -> ReLU [0.55, 0.00]
    # Fusion h = [1.0, 0.5, 0.8, 0.3], b = -0.10 -> logit = 0.7800, sigmoid = 0.6857
    model = NeuMF(n_users=10, n_items=50, gmf_factors=2, mlp_factors=2, mlp_layers=(2,), dropout=0.0)
    with torch.no_grad():
        model.gmf_user_emb.weight[5] = torch.tensor([0.8, 0.2])
        model.gmf_item_emb.weight[42] = torch.tensor([0.5, 0.4])
        model.mlp_user_emb.weight[5] = torch.tensor([0.6, -0.3])
        model.mlp_item_emb.weight[42] = torch.tensor([0.4, 0.9])

        # Set linear layer weights so z_0 = [0.6, -0.3, 0.4, 0.9] maps to [0.55, -0.20]
        model.mlp[0].weight.zero_()
        model.mlp[0].bias.copy_(torch.tensor([0.55, -0.20]))

        model.predict_layer.weight.copy_(torch.tensor([[1.0, 0.5, 0.8, 0.3]]))
        model.predict_layer.bias.copy_(torch.tensor([-0.10]))

    logit = model(torch.tensor([5]), torch.tensor([42]))
    assert abs(logit.item() - 0.78) < 1e-5
    assert abs(torch.sigmoid(logit).item() - 0.68568) < 1e-4


def test_ncf_architectures_and_loss_variants_converge_and_mask():
    df = _synthetic_ratings()
    configs = [
        ("gmf", "bce"),
        ("mlp", "bce"),
        ("neumf", "bce"),
        ("neumf", "bpr"),
    ]
    for arch, loss_type in configs:
        m1 = NCFRecommender(
            arch=arch,
            loss_type=loss_type,
            gmf_factors=4,
            mlp_factors=4,
            mlp_layers=(8, 4),
            dropout=0.0,
            num_negatives=2,
            lr=0.05,
            weight_decay=1e-4,
            n_epochs=50,
            batch_size=16,
            seed=42,
            prefer_cuda=False,
        )
        m1.fit(df, n_users=9, n_items=4)

        assert m1.history_[-1][1] < m1.history_[0][1]
        recs = m1.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
        assert set(recs[8]).isdisjoint({0, 2})
        assert recs[8][0] == 1

    # Verify deterministic seed reproduction on NeuMF-BCE
    m_a = NCFRecommender(arch="neumf", loss_type="bce", gmf_factors=4, mlp_factors=4, mlp_layers=(8, 4), dropout=0.0, n_epochs=20, seed=42, prefer_cuda=False).fit(df, 9, 4)
    m_b = NCFRecommender(arch="neumf", loss_type="bce", gmf_factors=4, mlp_factors=4, mlp_layers=(8, 4), dropout=0.0, n_epochs=20, seed=42, prefer_cuda=False).fit(df, 9, 4)
    assert torch.allclose(m_a.model_.predict_layer.weight, m_b.model_.predict_layer.weight)