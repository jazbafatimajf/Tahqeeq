"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for Gemini, Firestore, and academic retrieval APIs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Firebase / Firestore
    firebase_credentials_path: str = ""
    firebase_credentials_json: str = ""
    firestore_project_id: str = ""
    allow_local_cache_fallback: bool = True

    # External APIs
    openalex_mailto: str = "research-verifier@example.com"
    http_timeout_seconds: float = 20.0
    fulltext_timeout_seconds: float = 25.0

    # Agent limits
    max_search_retries: int = 3
    max_checker_retries: int = 3
    max_papers_analyzed: int = 10
    min_relevant_candidates: int = 6

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
