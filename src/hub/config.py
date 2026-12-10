"""Hub settings, read from environment variables prefixed `HUB_` (or a `.env` file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HUB_", env_file=".env", extra="ignore")

    base_url: str = "http://localhost:8000"
    session_secret: str
    database_path: Path = Path("data/hub.sqlite3")

    # Registry clone. registry_url defaults to the GitHub HTTPS URL of registry_repo.
    registry_dir: Path = Path("data/registry")
    registry_repo: str = "stevenrhenaldy/deep-learning-final-group-3"
    registry_url: str = ""
    registry_branch: str = "main"
    registry_token: str = ""  # fine-grained PAT, read-only "Contents" on the registry repo

    # GitHub OAuth app (website login)
    github_client_id: str = ""
    github_client_secret: str = ""

    # Kaggle account the hub submits with (only ever used server-side)
    kaggle_username: str = ""
    kaggle_key: str = ""

    # Cloudflare R2
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket: str = ""

    registry_sync_seconds: int = 120
    kaggle_sync_seconds: int = 300
    background_tasks: bool = True  # tests turn this off
    dev_login: bool = False  # enables /dev-login?member=<name>; NEVER in production
    # Comma-separated ISO country codes allowed in, read from Cloudflare's CF-IPCountry header
    # (e.g. "TW"). Empty = no check. Requests without the header (not via Cloudflare) are refused.
    allowed_countries: str = ""

    @property
    def allowed_country_set(self) -> frozenset[str]:
        return frozenset(c.strip().upper() for c in self.allowed_countries.split(",") if c.strip())

    @property
    def secure_cookies(self) -> bool:
        return self.base_url.startswith("https://")

    @property
    def clone_url(self) -> str:
        return self.registry_url or f"https://github.com/{self.registry_repo}.git"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
