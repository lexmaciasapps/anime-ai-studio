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

    # Bloque 3: local TTS, word-level subtitles and final assembly.
    tts_model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    tts_device: str = "cuda:0"
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    assets_dir: Path = Path("assets")
    subtitle_font: str = "DejaVu Sans"

    # Bloque 8: "Ojos del Director" — local VLM analyzes each source frame
    # before the v2v Director writes the manifest (visual_hint per scene).
    # Qwen3-VL needs transformers >= 4.57 (Qwen3VLForConditionalGeneration);
    # the 8B model is the default (fits an RTX 5090 with the VRAM handshake);
    # "Qwen/Qwen2.5-VL-7B-Instruct" is the fallback for older transformers.
    vision_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    vision_device: str = "cuda:0"
    # False skips the VLM pass entirely (segments carry no visual_hint).
    vision_enabled: bool = True

    # Optional multimodal Gemini director (google-genai): when
    # GEMINI_API_KEY is set, `studio from-video` auto-routes the source
    # through Gemini's native video analysis (image + audio) instead of the
    # local Director; `--local-director` (CLI) / `use_gemini=False` (MCP)
    # force the local pipeline even with a key present.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    # Bloque 4: TikTok Content Posting API v2 (draft upload to the user inbox).
    # NEVER commit the token file; `.gitignore` covers `.tiktok_token.json`.
    tiktok_client_key: str = ""
    tiktok_client_secret: str = ""
    tiktok_redirect_uri: str = "http://127.0.0.1:8765/callback"
    tiktok_token_file: Path = Path(".tiktok_token.json")
    # Optional PKCE for the OAuth2 exchange. Keep False for the Web platform
    # (TikTok Sandbox rejects localhost redirects there); see .env.example.
    tiktok_use_pkce: bool = False

    # YouTube Data API v3 (official resumable uploads; httpx only, no
    # google-api-python-client). NEVER commit the token file; `.gitignore`
    # covers `.youtube_token.json`.
    youtube_client_id: str = ""
    youtube_client_secret: str = ""
    youtube_redirect_uri: str = "http://127.0.0.1:8766/callback"
    youtube_token_file: Path = Path(".youtube_token.json")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide cached :class:`Settings` instance."""
    return Settings()
