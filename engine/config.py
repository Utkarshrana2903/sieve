from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_processed_dir() -> str:
    cfg_path = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        rel = cfg.get("dataset", {}).get("processed_dir")
        if rel:
            return str(ROOT_DIR / rel)
    return str(ROOT_DIR / "data" / "processed" / "ml-1m")


def _resolve_artifact(candidates: tuple[str, ...]) -> str:
    for rel in candidates:
        p = ROOT_DIR / rel
        if p.exists():
            return str(p)
    return str(ROOT_DIR / candidates[0])


class EngineSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    service_name: str = "sieve-inference-engine"
    version: str = "0.5.0"

    # Toggle between legacy ML-1M runtime and 98,758-movie ML-32M + TMDB two-stage runtime
    catalog_mode: Literal["ml1m", "ml32m"] = Field(
        default="ml1m",
        validation_alias=AliasChoices("SIEVE_CATALOG_MODE", "CATALOG_MODE"),
    )
    ml32m_stage1_k: int = 200
    ml32m_mmr_lam: float = 0.75

    processed_dir: str = _resolve_processed_dir()
    embeddings_path: str = _resolve_artifact(
        (
            "artifacts/models/milestone_m3_e06b_embeddings.npz",
            "artifacts/models/phase3_part4_two_tower_embeddings.npz",
        )
    )
    faiss_index_path: str = _resolve_artifact(
        (
            "artifacts/models/milestone_m3_e06b_hnsw.faiss",
            "artifacts/models/phase3_part5_e06b_hnsw.faiss",
        )
    )
    neural_gate_path: str = str(ROOT_DIR / "artifacts" / "models" / "phase4_part2_neural_gate.pt")

    # Locked Milestone M4 hyperparameters (tuned strictly on val)
    locked_m0: float = 5.0
    locked_prior_gamma: float = 0.35
    locked_mmr_m: int = 100
    locked_mmr_lam: float = 0.75
    seed: int = 42


@lru_cache
def get_engine_settings() -> EngineSettings:
    return EngineSettings()