"""Application settings loaded from environment variables and the local .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the studio pipeline.

    Values are read from environment variables (case-insensitive, so ``LLM_MODEL``
    maps to ``llm_model``) with fallback to the local ``.env`` file, then to the
    defaults below.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "local-no-key-needed"
    llm_model: str = "qwen"
    llm_temperature: float = 0.7
    llm_thinking: bool = True
    comfyui_url: str = "http://127.0.0.1:8188"
    projects_dir: Path = Path("projects")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached :class:`Settings` instance."""
    return Settings()
