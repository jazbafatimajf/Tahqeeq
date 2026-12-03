"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Gemini, Firestore, and academic retrieval APIs."""

    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Firebase / Firestore
    firebase_service_account_json: str = ""
    firebase_credentials_json: str = ""
    firebase_credentials_path: str = ""
    firestore_project_id: str = ""
    allow_local_cache_fallback: bool = True

    # External APIs
    openalex_api_key: Optional[str] = None
    openalex_mailto: str = "research-verifier@example.com"
    http_timeout_seconds: float = 15.0
    fulltext_timeout_seconds: float = 12.0

    # Agent limits
    max_search_retries: int = 3
    max_checker_retries: int = 3
    max_papers_analyzed: int = 10
    max_papers_deep: int = 5
    min_relevant_candidates: int = 5

    # CORS
    cors_origins: str = (
        "https://tahqeeq-9tse.vercel.app,http://localhost:5173,http://127.0.0.1:5173"
    )

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins and strip any trailing slashes."""
        return [
            origin.strip().rstrip("/")
            for origin in self.cors_origins.split(",")
            if origin.strip().rstrip("/")
        ]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
