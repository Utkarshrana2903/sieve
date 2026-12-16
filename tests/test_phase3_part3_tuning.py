import math
import pandas as pd
import torch

from ml.models.neural.bpr_torch import TorchBPRMFRecommender
from ml.models.neural.ncf import NCFRecommender


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    # Cluster A likes {0, 1}; {2, 3} are genuinely unseen negatives
    for u in range(4):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0)])
    # Cluster B likes {2, 3}; {0, 1} are genuinely unseen negatives
    for u in range(4, 8):
        rows.extend([(u, 2, 5.0), (u, 3, 5.0)])
    # User 8 liked item 0 and disliked item 2 -> unseen item 1 should beat item 3
    rows.extend([(8, 0, 5.0), (8, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def test_cosine_annealing_schedule_matches_closed_form_equation():
    param = torch.nn.Parameter(torch.ones(2, 2))
    eta_max, eta_min, t_max = 2e-3, 1e-4, 10
    opt = torch.optim.AdamW([param], lr=eta_max)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max, eta_min=eta_min)

    for step in range(1, t_max + 1):
        opt.step()
        sched.step()
        expected = eta_min + 0.5 * (eta_max - eta_min) * (1.0 + math.cos(math.pi * step / t_max))
        assert abs(opt.param_groups[0]["lr"] - expected) < 1e-9
    assert abs(opt.param_groups[0]["lr"] - eta_min) < 1e-9


def test_torch_bpr_sgd_and_cosine_lr_converge_and_reproduce():
    df = _synthetic_ratings()
    m1 = TorchBPRMFRecommender(
        n_factors=4,
        optimizer_type="sgd",
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        use_cosine_lr=True,
        min_lr=1e-3,
        n_epochs=50,
        batch_size=8,
        seed=42,
        prefer_cuda=False,
    ).fit(df, n_users=9, n_items=4)

    m2 = TorchBPRMFRecommender(
        n_factors=4,
        optimizer_type="sgd",
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4,
        use_cosine_lr=True,
        min_lr=1e-3,
        n_epochs=50,
        batch_size=8,
        seed=42,
        prefer_cuda=False,
    ).fit(df, n_users=9, n_items=4)

    assert torch.allclose(m1.model_.user_emb.weight, m2.model_.user_emb.weight)
    assert m1.history_[-1][1] < m1.history_[0][1]

    recs = m1.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
    assert set(recs[8]).isdisjoint({0, 2})
    assert recs[8][0] == 1


def test_tuned_neumf_with_cosine_lr_and_dropout_converges():
    df = _synthetic_ratings()
    model = NCFRecommender(
        arch="neumf",
        loss_type="bpr",
        gmf_factors=4,
        mlp_factors=4,
        mlp_layers=(8, 4),
        dropout=0.3,
        lr=0.05,
        min_lr=1e-3,
        weight_decay=1e-3,
        use_cosine_lr=True,
        n_epochs=50,
        batch_size=8,
        seed=42,
        prefer_cuda=False,
    ).fit(df, n_users=9, n_items=4)

    assert model.history_[-1][1] < model.history_[0][1]
    recs = model.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
    assert set(recs[8]).isdisjoint({0, 2})
    assert recs[8][0] == 1