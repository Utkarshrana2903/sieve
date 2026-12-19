import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pandas as pd
import torch

from ml.models.neural.inductive_two_tower import (
    InductiveTwoTowerConfig,
    InductiveTwoTowerModel,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-32m"
MODELS_DIR = ROOT_DIR / "artifacts" / "models"
METRICS_DIR = ROOT_DIR / "artifacts" / "metrics"


def load_positive_pairs(path: Path, min_rating: float) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(path)
    if "rating" in df.columns:
        df = df[df["rating"] >= min_rating]
    u_col = "user_idx" if "user_idx" in df.columns else "user_id"
    i_col = "item_idx" if "item_idx" in df.columns else "item_id"
    users = df[u_col].to_numpy(dtype=np.int32, copy=True)
    items = df[i_col].to_numpy(dtype=np.int32, copy=True)
    return users, items


def build_user_item_sets(users: np.ndarray, items: np.ndarray) -> Dict[int, set]:
    order = np.argsort(users, kind="mergesort")
    u_sorted = users[order]
    i_sorted = items[order]
    unique_u, starts, counts = np.unique(u_sorted, return_index=True, return_counts=True)
    return {
        int(u): set(i_sorted[s : s + c].tolist())
        for u, s, c in zip(unique_u, starts, counts)
    }


@torch.no_grad()
def evaluate_validation(
    model: InductiveTwoTowerModel,
    val_gt: Dict[int, set],
    train_seen: Dict[int, set],
    eval_users: List[int],
    sem_table_np: np.ndarray,
    n_items: int,
    device: torch.device,
    k: int = 10,
) -> Dict[str, float]:
    model.eval()
    item_idx_all = np.arange(n_items, dtype=np.int32)
    item_vecs = model.export_all_catalog_vectors(
        item_idx_all, sem_table_np, device=device, batch_size=4096
    )

    index = faiss.IndexFlatIP(model.cfg.embed_dim)
    index.add(np.ascontiguousarray(item_vecs, dtype=np.float32))

    u_tensor = torch.tensor(eval_users, dtype=torch.long, device=device)
    u_vecs = model.encode_users(u_tensor).cpu().numpy().astype(np.float32)

    # Fetch extra candidates so we can mask out training-seen items cleanly
    search_k = min(n_items, k + 200)
    _, top_ids = index.search(u_vecs, search_k)

    recalls = []
    ndcgs = []
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    for row_idx, u in enumerate(eval_users):
        gt = val_gt[u]
        seen = train_seen.get(u, set())
        recs = [int(i) for i in top_ids[row_idx] if int(i) not in seen][:k]

        hits = [1.0 if r in gt else 0.0 for r in recs]
        n_rel = len(gt)
        recalls.append(sum(hits) / max(1, n_rel))

        dcg = sum(h * discounts[rank] for rank, h in enumerate(hits))
        idcg = sum(discounts[: min(n_rel, k)])
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "eval_users": len(eval_users),
    }


def train(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[init] Device={device} | AMP={use_amp} | batch_size={args.batch_size} | epochs={args.epochs}")

    # 1. Load positive train/val splits
    train_u, train_i = load_positive_pairs(PROC_DIR / "train.parquet", args.min_rating)
    val_u, val_i = load_positive_pairs(PROC_DIR / "val.parquet", args.min_rating)
    print(f"[data] Train positives={len(train_u):,} | Val positives={len(val_u):,}")

    # 2. Load 384-d semantic embeddings for the full unified catalog
    sem_npz = np.load(MODELS_DIR / "ml32m_semantic_embeddings.npz")
    cat_movie_ids = sem_npz["movie_ids"].astype(np.int64)
    cat_item_indices = sem_npz["item_indices"].astype(np.int32)
    cat_sem_fp16 = sem_npz["embeddings"].astype(np.float16)
    content_dim = int(cat_sem_fp16.shape[1])

    n_users = int(max(train_u.max(), val_u.max()) + 1)
    n_items = int(max(train_i.max(), val_i.max(), cat_item_indices.max()) + 1)
    print(f"[dims] n_users={n_users:,} | n_items={n_items:,} | catalog_total={len(cat_movie_ids):,} | content_dim={content_dim}")

    # Align semantic table by item_idx (0..n_items-1) and pin on GPU in FP16 (~55 MB)
    sem_table_np = np.zeros((n_items, content_dim), dtype=np.float16)
    warm_mask = cat_item_indices >= 0
    sem_table_np[cat_item_indices[warm_mask]] = cat_sem_fp16[warm_mask]
    sem_table_gpu = torch.from_numpy(sem_table_np).to(device)

    # 3. Compute Log-Q item sampling log-probabilities from train interactions only
    counts = np.bincount(train_i, minlength=n_items).astype(np.float64)
    probs = (counts + 1.0) / (counts.sum() + n_items)
    log_item_probs = torch.from_numpy(np.log(probs).astype(np.float32)).to(device)

    # 4. Prepare deterministic validation user subset
    train_seen = build_user_item_sets(train_u, train_i)
    val_gt = build_user_item_sets(val_u, val_i)
    all_val_users = sorted(val_gt.keys())
    if len(all_val_users) > args.eval_users:
        eval_users = rng.choice(all_val_users, size=args.eval_users, replace=False).tolist()
    else:
        eval_users = all_val_users

    # 5. Initialize E06c model, optimizer, cosine scheduler
    cfg = InductiveTwoTowerConfig(
        n_users=n_users,
        n_items=n_items,
        content_dim=content_dim,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        item_id_dropout=args.item_id_dropout,
        temperature=args.temperature,
        use_logq=True,
        align_weight=args.align_weight,
    )
    model = InductiveTwoTowerModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_train = len(train_u)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    if args.max_steps > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, steps_per_epoch * args.epochs), eta_min=args.lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = MODELS_DIR / "e06c_ml32m_best.pt"

    best_ndcg = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(n_train)

        loss_sum = 0.0
        info_sum = 0.0
        align_sum = 0.0

        for step in range(steps_per_epoch):
            start = step * args.batch_size
            end = min(start + args.batch_size, n_train)
            idx = perm[start:end]
            if len(idx) < 2:
                continue

            u_b = torch.from_numpy(train_u[idx]).to(device, dtype=torch.long, non_blocking=True)
            i_b = torch.from_numpy(train_i[idx]).to(device, dtype=torch.long, non_blocking=True)
            sem_b = sem_table_gpu[i_b]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                loss, info_l, al_l = model.compute_loss(
                    u_b, i_b, sem_b, log_item_probs=log_item_probs
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += float(loss.detach().item())
            info_sum += info_l
            align_sum += al_l

            if (step + 1) % 1000 == 0 or (step + 1) == steps_per_epoch:
                avg_l = loss_sum / (step + 1)
                print(
                    f"  [E{epoch} {step + 1:,}/{steps_per_epoch:,}] "
                    f"loss={avg_l:.4f} | info={info_sum/(step+1):.4f} | align={align_sum/(step+1):.4f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e}"
                )

        val_metrics = evaluate_validation(
            model, val_gt, train_seen, eval_users, sem_table_np, n_items, device, k=10
        )
        ep_sec = time.perf_counter() - t_ep
        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, steps_per_epoch), 5),
            "infonce_loss": round(info_sum / max(1, steps_per_epoch), 5),
            "align_loss": round(align_sum / max(1, steps_per_epoch), 5),
            "val_recall@10": round(val_metrics["recall@10"], 5),
            "val_ndcg@10": round(val_metrics["ndcg@10"], 5),
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row)
        print(
            f"[epoch {epoch}/{args.epochs}] {ep_sec:.1f}s | "
            f"val Recall@10={row['val_recall@10']:.4f} | val NDCG@10={row['val_ndcg@10']:.4f}"
        )

        if val_metrics["ndcg@10"] > best_ndcg:
            best_ndcg = val_metrics["ndcg@10"]
            torch.save(
                {"config": cfg.to_dict(), "state_dict": model.state_dict(), "val_metrics": row},
                best_ckpt_path,
            )
            print(f"  [best] Saved new best checkpoint -> {best_ckpt_path.name} (NDCG@10={best_ndcg:.4f})")

    # 6. Reload best checkpoint and export unified 64-d catalog & user vectors + FAISS HNSW
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    print("[export] Projecting all 98,758 unified catalog movies into 64-d collaborative space...")
    cat_vecs_f32 = model.export_all_catalog_vectors(
        cat_item_indices, cat_sem_fp16, device=device, batch_size=4096
    )
    out_cat_npz = MODELS_DIR / "ml32m_e06c_catalog_embeddings.npz"
    np.savez_compressed(
        out_cat_npz,
        movie_ids=cat_movie_ids,
        item_indices=cat_item_indices,
        embeddings=cat_vecs_f32.astype(np.float16),
    )

    print("[export] Exporting trained user embeddings...")
    user_vecs_f32 = model.export_all_user_vectors(device=device, batch_size=8192)
    out_user_npz = MODELS_DIR / "ml32m_e06c_user_embeddings.npz"
    np.savez_compressed(out_user_npz, embeddings=user_vecs_f32.astype(np.float16))

    print("[faiss] Building unified 64-d HNSW index (warm ML-32M + cold TMDB releases)...")
    t_idx = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(cfg.embed_dim, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 128
    hnsw.hnsw.efSearch = 64
    hnsw.add(np.ascontiguousarray(cat_vecs_f32, dtype=np.float32))
    out_faiss = MODELS_DIR / "ml32m_e06c_hnsw.faiss"
    faiss.write_index(hnsw, str(out_faiss))

    summary = {
        "model": "E06c_InductiveTwoTower",
        "dataset": "ml-32m + tmdb_live",
        "device": str(device),
        "n_users": n_users,
        "n_train_items": n_items,
        "n_catalog_total": int(len(cat_movie_ids)),
        "n_cold_catalog_items": int((cat_item_indices < 0).sum()),
        "train_positives": int(n_train),
        "val_positives": int(len(val_u)),
        "best_val": ckpt["val_metrics"],
        "history": history,
        "total_sec": round(time.perf_counter() - t0, 1),
        "faiss_build_sec": round(time.perf_counter() - t_idx, 1),
    }
    metrics_path = METRICS_DIR / "e06c_ml32m_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[saved] {out_faiss.name} (ntotal={hnsw.ntotal:,}, {out_faiss.stat().st_size / 1e6:.1f} MB) | "
        f"{out_cat_npz.name} ({out_cat_npz.stat().st_size / 1e6:.1f} MB) | "
        f"{out_user_npz.name} ({out_user_npz.stat().st_size / 1e6:.1f} MB)"
    )
    print(f"[done] Step 2C finished in {summary['total_sec']:.1f}s | Metrics -> {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train E06c Inductive Two-Tower on ML-32M")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--item-id-dropout", type=float, default=0.30)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--align-weight", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--min-rating", type=float, default=3.5)
    parser.add_argument("--eval-users", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()