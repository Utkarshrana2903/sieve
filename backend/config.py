from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_ml1m_processed_dir() -> str:
    cfg_path = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        rel = cfg.get("dataset", {}).get("processed_dir")
        if rel:
            return str(ROOT_DIR / rel)
    for rel in ("data/processed/ml-1m", "data/processed/ml1m", "data/processed"):
        candidate = ROOT_DIR / rel
        if (candidate / "movies.parquet").exists():
            return str(candidate)
    return str(ROOT_DIR / "data" / "processed" / "ml-1m")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Sieve Platform API"
    app_version: str = "0.5.0"
    api_prefix: str = "/api/v1"

    # Production/Docker: postgresql+asyncpg://sieve:sieve@localhost:5432/sieve
    database_url: str = f"sqlite+aiosqlite:///{(ROOT_DIR / 'artifacts' / 'sieve_dev.db').as_posix()}"

    jwt_secret_key: str = "sieve-dev-secret-change-in-production-min-32-bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    engine_base_url: str = "http://127.0.0.1:8001"

    # Optional TMDB Read Access Token (for live community reviews)
    tmdb_read_access_token: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("TMDB_READ_ACCESS_TOKEN", "TMDB_TOKEN"),
    )

    cors_origins: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]

    ml1m_processed_dir: str = _resolve_ml1m_processed_dir()


@lru_cache
def get_settings() -> Settings:
    return Settings()