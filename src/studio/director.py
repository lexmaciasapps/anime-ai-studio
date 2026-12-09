"""Director agent: turns a raw idea into a validated ProjectManifest via a local LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path

from openai import OpenAI
from pydantic import ValidationError

from studio.config import Settings, get_settings
from studio.prompts import DIRECTOR_SYSTEM_PROMPT
from studio.schemas import ProjectManifest

#: Maximum LLM attempts: the first generation plus up to 2 self-correction retries.
MAX_ATTEMPTS = 3

_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?\s*>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)

PROJECT_SUBDIRECTORIES = (
    "01_images",
    "02_clips",
    "03_audio",
    "04_subtitles",
    "05_output",
)


class DirectorError(RuntimeError):
    """Raised when the Director cannot produce a valid manifest."""


def _extract_json(raw: str) -> str:
    """Extract the JSON object from raw LLM output.

    Strips ``<think>``/``<thinking>`` reasoning blocks and markdown code fences,
    then falls back to the outermost ``{...}`` braces.
    """
    text = _THINK_BLOCK_RE.sub("", raw).strip()
    fenced = _FENCED_BLOCK_RE.findall(text)
    if fenced:
        text = fenced[-1].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return text.strip()


def _build_user_prompt(idea: str, language: str, duration: int, slug: str | None) -> str:
    lines = [
        f"IDEA: {idea}",
        f"Reel language: {language} (narration, caption, hook and CTA in this language).",
        f"Target duration: about {duration} seconds (scene durations must sum to 15-95 seconds).",
    ]
    if slug:
        lines.append(f"Suggested project_id slug: {slug}")
    lines.append(
        "Write the complete manifest JSON now. Remember: image_prompt and motion_prompt "
        "are always in English, and the reply must contain the JSON object only."
    )
    return "\n".join(lines)


def generate_manifest(
    idea: str,
    language: str = "en",
    duration: int = 30,
    slug: str | None = None,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> ProjectManifest:
    """Generate a validated :class:`ProjectManifest` from a raw idea.

    On validation failure the exact Pydantic error is fed back to the model and
    generation is retried up to 2 times before giving up.
    """
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(idea, language, duration, slug)},
    ]

    last_error = ""
    for _attempt in range(MAX_ATTEMPTS):
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature,
        )
        raw = response.choices[0].message.content or ""
        try:
            return ProjectManifest.model_validate(json.loads(_extract_json(raw)))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed validation with this exact error:\n"
                        f"{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )

    raise DirectorError(
        f"The Director failed after {MAX_ATTEMPTS} attempts. Last error:\n{last_error}"
    )


def scaffold_project_dir(projects_dir: Path, manifest: ProjectManifest) -> Path:
    """Create ``projects/<project_id>/`` with asset folders and a formatted manifest.

    Raises :class:`FileExistsError` when the project already exists, so human edits
    are never clobbered.
    """
    project_dir = projects_dir / manifest.project_id
    manifest_path = project_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Project already exists: {manifest_path}")
    for name in PROJECT_SUBDIRECTORIES:
        (project_dir / name).mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return project_dir
