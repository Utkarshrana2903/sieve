import faiss
import numpy as np
import torch

from ml.models.neural.inductive_two_tower import InductiveTwoTowerConfig, InductiveTwoTowerModel


def test_inductive_two_tower_warm_and_cold_shapes():
    torch.manual_seed(42)
    cfg = InductiveTwoTowerConfig(n_users=50, n_items=40, content_dim=32, embed_dim=16, hidden_dim=32)
    model = InductiveTwoTowerModel(cfg)
    model.train()

    u = torch.tensor([0, 1, 2, 3])
    i = torch.tensor([5, 6, 5, 7])
    sem = torch.randn(4, 32)
    logq = torch.full((40,), -3.6)

    loss, info_l, al_l = model.compute_loss(u, i, sem, log_item_probs=logq)
    assert torch.isfinite(loss)
    assert info_l > 0.0 and al_l >= 0.0

    model.eval()
    cold_sem = torch.randn(10, 32)
    cold_vecs = model.encode_cold_items(cold_sem)
    assert cold_vecs.shape == (10, 16)
    norms = torch.linalg.norm(cold_vecs, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_inductive_two_tower_toy_overfit_and_unified_faiss():
    torch.manual_seed(7)
    cfg = InductiveTwoTowerConfig(
        n_users=16, n_items=16, content_dim=24, embed_dim=16, hidden_dim=32, item_id_dropout=0.3
    )
    model = InductiveTwoTowerModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    sem_bank = torch.nn.functional.normalize(torch.randn(20, 24), dim=-1)
    u = torch.arange(16)
    i = torch.arange(16)

    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss, _, _ = model.compute_loss(u, i, sem_bank[:16], log_item_probs=None)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5

    item_indices = np.array(list(range(16)) + [-1, -1, -1, -1], dtype=np.int32)
    cat_vecs = model.export_all_catalog_vectors(item_indices, sem_bank.numpy(), device=torch.device("cpu"))
    assert cat_vecs.shape == (20, 16)

    index = faiss.IndexHNSWFlat(16, 16, faiss.METRIC_INNER_PRODUCT)
    index.add(np.ascontiguousarray(cat_vecs, dtype=np.float32))
    scores, ids = index.search(cat_vecs[17:18], 3)
    assert ids[0, 0] == 17
    assert scores[0, 0] > 0.99