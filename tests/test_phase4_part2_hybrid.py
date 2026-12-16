import numpy as np

from ml.models.hybrid.gating import (
    HeuristicHybridBlender,
    LearnedNeuralGateBlender,
    blend_normalized_scores,
    extract_user_gate_features,
    zscore_normalize_rows,
)


def test_zscore_normalization_and_worked_maya_gating_example():
    raw = np.array([[10.0, 20.0, 30.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    z = zscore_normalize_rows(raw)
    assert abs(float(z[0].mean())) < 1e-5
    assert abs(float(z[0].std()) - 1.0) < 1e-5
    assert np.allclose(z[1], [0.0, 0.0, 0.0], atol=1e-5)

    # Worked Maya example (alpha = 0.29): Movie A (+1.80, +2.40) vs Movie B (+2.20, -0.30)
    z_cf = np.array([[1.80, 2.20]], dtype=np.float32)
    z_ct = np.array([[2.40, -0.30]], dtype=np.float32)
    blended = blend_normalized_scores(z_cf, z_ct, np.array([0.29], dtype=np.float32))
    assert np.allclose(blended[0], [2.226, 0.425], atol=1e-3)
    assert blended[0, 0] > blended[0, 1]  # Movie A beats Movie B under adaptive gating


def test_heuristic_curve_and_six_signal_feature_extractor():
    heur = HeuristicHybridBlender(c=5.0)
    histories = {
        0: [],
        1: [(0, 5.0), (1, 5.0)],  # n=2, flat ratings
        2: [(i, 5.0) for i in range(10)],  # Sam: n=10, flat 5* (std=0)
        3: [(i, float(1 + (i % 5))) for i in range(10)],  # Priya: n=10, high variance
    }
    alphas = heur.predict_alphas([0, 1, 2, 3], histories)
    assert np.allclose(alphas, [0.0, 2.0 / 7.0, 10.0 / 15.0, 10.0 / 15.0], atol=1e-5)

    item_genres = np.eye(10, 4, dtype=np.float32)
    cf_z = np.tile(np.linspace(-1.0, 2.0, 10, dtype=np.float32), (4, 1))
    ct_z = np.tile(np.linspace(-0.5, 1.5, 10, dtype=np.float32), (4, 1))
    feats = extract_user_gate_features(
        user_indices=[0, 1, 2, 3],
        histories=histories,
        cf_z_scores=cf_z,
        content_z_scores=ct_z,
        item_genre_matrix=item_genres,
        global_mean=3.6,
        peak_k=3,
    )
    assert feats.shape == (4, 6)
    assert feats[2, 2] == 0.0  # Sam's flat 5* rating std == 0
    assert feats[3, 2] > 1.0   # Priya's varied rating std > 1.0
    assert feats[0, 0] == 0.0 and feats[2, 0] > feats[1, 0]


def test_learned_neural_gate_trains_and_adapts_by_regime():
    rng = np.random.default_rng(42)
    n_cold, n_warm = 200, 200
    # Cold users (feature 0 = log1p(2)): Content separates pos > neg, CF is noisy
    f_cold = np.column_stack([np.full(n_cold, np.log1p(2)), rng.normal(0, 0.2, (n_cold, 5))]).astype(np.float32)
    cf_p_c, cf_n_c = rng.normal(0.0, 0.5, n_cold), rng.normal(0.5, 0.5, n_cold)
    ct_p_c, ct_n_c = rng.normal(2.0, 0.3, n_cold), rng.normal(-1.0, 0.3, n_cold)

    # Warm users (feature 0 = log1p(50)): CF separates pos > neg, Content is noisy
    f_warm = np.column_stack([np.full(n_warm, np.log1p(50)), rng.normal(0, 0.2, (n_warm, 5))]).astype(np.float32)
    cf_p_w, cf_n_w = rng.normal(2.5, 0.3, n_warm), rng.normal(-1.0, 0.3, n_warm)
    ct_p_w, ct_n_w = rng.normal(0.0, 0.5, n_warm), rng.normal(0.5, 0.5, n_warm)

    gate = LearnedNeuralGateBlender(hidden_dim=16, lr=2e-2, n_epochs=40, batch_size=128, seed=42, device="cpu")
    gate.fit_from_triplets(
        features=np.vstack([f_cold, f_warm]),
        cf_pos=np.concatenate([cf_p_c, cf_p_w]),
        cf_neg=np.concatenate([cf_n_c, cf_n_w]),
        ct_pos=np.concatenate([ct_p_c, ct_p_w]),
        ct_neg=np.concatenate([ct_n_c, ct_n_w]),
    )
    assert gate.loss_history_[-1] < gate.loss_history_[0]

    dummy_hist = {0: [(1, 5.0), (2, 5.0)], 1: [(i, 5.0) for i in range(50)]}
    probe_feats = np.vstack([f_cold[:1], f_warm[:1]])
    alphas = gate.predict_alphas([0, 1], dummy_hist, user_features=probe_feats)
    assert alphas[0] < 0.35  # Cold user trusts Content
    assert alphas[1] > 0.65  # Warm user trusts CF