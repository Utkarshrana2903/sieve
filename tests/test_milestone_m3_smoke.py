import pandas as pd

from ml.experiments.run_milestone_m3_test_sweep import build_ground_truth, build_seen_map


def test_milestone_m3_masks_train_and_val_seen_items():
    train_df = pd.DataFrame([(0, 10, 5.0), (0, 11, 2.0)], columns=["user_idx", "item_idx", "rating"])
    val_df = pd.DataFrame([(0, 12, 4.0)], columns=["user_idx", "item_idx", "rating"])
    test_df = pd.DataFrame([(0, 13, 5.0), (0, 14, 3.0)], columns=["user_idx", "item_idx", "rating"])

    seen = build_seen_map(pd.concat([train_df, val_df], ignore_index=True))
    assert seen[0] == {10, 11, 12}

    gt4 = build_ground_truth(test_df, threshold=4.0)
    assert gt4[0] == {13}
    assert gt4[0].isdisjoint(seen[0])