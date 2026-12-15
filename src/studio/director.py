"""Director agent: turns a raw idea into a validated ProjectManifest via a local LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import ValidationError

from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings, get_settings
from studio.prompts import DIRECTOR_SYSTEM_PROMPT, TRAILER_STYLE_RULES
from studio.schemas import ProjectManifest, Scene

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


def _build_user_prompt(
    idea: str,
    language: str,
    duration: int,
    slug: str | None,
    style_mode: str = "story",
    aspect_ratio: str = "9:16",
) -> str:
    lines = [
        f"IDEA: {idea}",
        f"Reel language: {language} (narration, caption, hook and CTA in this language).",
        f"Target duration: about {duration} seconds (scene durations must sum to 15-95 seconds).",
    ]
    if aspect_ratio == "16:9":
        lines.append(
            "Aspect ratio: 16:9 widescreen. Set \"aspect_ratio\": \"16:9\" in the JSON "
            "and every image_prompt must request \"widescreen 16:9 anamorphic cinema\" "
            "framing instead of vertical 9:16 framing."
        )
    if style_mode == "trailer":
        lines.append(
            "Style mode: trailer. Set \"style_mode\": \"trailer\" in the JSON and follow "
            "the TRAILER STYLE MODE rules: gritty 35mm Seedance-style action trailer, "
            "50-70% pure-action scenes with empty narration_text and concrete MMAudio "
            "sfx_cue, only 2-5 iconic voice-over phrases."
        )
    if slug:
        lines.append(f"Suggested project_id slug: {slug}")
    lines.append(
        "Write the complete manifest JSON now. Remember: image_prompt and motion_prompt "
        "are always in English, and the reply must contain the JSON object only."
    )
    return "\n".join(lines)


def _sampling_params(thinking: bool) -> dict[str, Any]:
    """Official Qwen4-35B-A3B sampling table, keyed by thinking mode.

    ``thinking=True``: ``temperature=1.0``, ``top_p=0.95``, ``presence_penalty=0.0``,
    ``extra_body={"top_k": 20}``. ``thinking=False``: ``temperature=0.7``,
    ``top_p=0.80``, ``presence_penalty=1.5``, ``extra_body={"top_k": 20,
    "reasoning_effort": "none"}``.
    """
    if thinking:
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "presence_penalty": 0.0,
            "extra_body": {"top_k": 20},
        }
    return {
        "temperature": 0.7,
        "top_p": 0.80,
        "presence_penalty": 1.5,
        "extra_body": {"top_k": 20, "reasoning_effort": "none"},
    }


def generate_manifest(
    idea: str,
    language: str = "en",
    duration: int = 30,
    slug: str | None = None,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
    thinking: bool | None = None,
    style_mode: str = "story",
    aspect_ratio: str = "9:16",
) -> ProjectManifest:
    """Generate a validated :class:`ProjectManifest` from a raw idea.

    ``thinking`` selects the official Qwen4 sampling table; when ``None`` it is
    resolved from ``settings.llm_thinking``. JSON-correction retries always run
    with thinking disabled. On validation failure the exact Pydantic error is fed
    back to the model and generation is retried up to 2 times before giving up.

    ``style_mode`` ("story" or "trailer") and ``aspect_ratio`` ("9:16" or
    "16:9") steer the Director: trailer mode appends the Seedance-style action
    trailer rules to the system prompt and asks for a mostly-silent 35mm reel.
    """
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    if thinking is None:
        thinking = settings.llm_thinking
    system_prompt = DIRECTOR_SYSTEM_PROMPT
    if style_mode == "trailer":
        system_prompt = system_prompt + "\n" + TRAILER_STYLE_RULES
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _build_user_prompt(
                idea, language, duration, slug, style_mode, aspect_ratio
            ),
        },
    ]

    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        params = _sampling_params(thinking if attempt == 0 else False)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            **params,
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


_REVISE_SYSTEM_SUFFIX = """

# REVISION MODE (overrides the OUTPUT FORMAT section above)
You are applying human feedback to an existing episode. Reply with ONE JSON
object only, in this exact shape:
{"scenes": [{"scene_id": <int>, ...only the scene fields that must change...}],
 "character_profiles": {"<profile_key>": "<fully updated profile text>"}}
Revision rules:
- Only scene_id values that already exist in the current episode are valid.
- Include only the fields that change; never restate unchanged fields.
- Every image_prompt and motion_prompt stays in ENGLISH and must obey every
  rule above (anti-burial framing, consistent lighting and time of day,
  intense character and villain presence, accessory coherence).
- "character_profiles" is optional and global: use it only for appearance
  changes that affect a character across all scenes.
"""


def _build_revise_user_prompt(
    manifest: ProjectManifest, feedback: str, scene_ids: list[int] | None
) -> str:
    current = {
        "character_profiles": manifest.character_profiles,
        "scenes": [scene.model_dump(mode="json") for scene in manifest.scenes],
    }
    lines = [
        "CURRENT EPISODE (JSON):\n" + json.dumps(current, indent=2, ensure_ascii=False),
        f"FEEDBACK: {feedback}",
    ]
    if scene_ids is not None:
        lines.append(
            "The human only allowed changes to these scene_id values: "
            f"{scene_ids}. Any other scene_id is invalid."
        )
    lines.append("Reply with the revision JSON object only, per REVISION MODE.")
    return "\n\n".join(lines)


def _parse_revision(
    payload: Any,
    manifest: ProjectManifest,
    scene_ids: list[int] | None,
) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """Validate the revision JSON into ``(scene patches, profile updates)``.

    Raises ``ValueError``/``TypeError`` for any structural problem so the
    attempt loop can feed the exact error back to the model.
    """
    if not isinstance(payload, dict):
        raise TypeError("the revision must be a JSON object")
    allowed = (
        set(scene_ids)
        if scene_ids is not None
        else {scene.scene_id for scene in manifest.scenes}
    )
    entries = payload.get("scenes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("'scenes' must be a non-empty list of scene revisions")
    known_fields = set(Scene.model_fields) - {"scene_id"}
    patches: dict[int, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("each scene revision must be a JSON object")
        scene_id = entry.get("scene_id")
        if not isinstance(scene_id, int) or isinstance(scene_id, bool):
            raise TypeError("each scene revision needs an integer 'scene_id'")
        if scene_id not in allowed:
            raise ValueError(f"scene {scene_id} does not exist in this episode")
        fields = {key: value for key, value in entry.items() if key != "scene_id"}
        unknown = sorted(set(fields) - known_fields)
        if unknown:
            raise ValueError(f"unknown scene fields: {unknown}")
        if fields:
            patches[scene_id] = fields
    profiles_raw = payload.get("character_profiles", {})
    if not isinstance(profiles_raw, dict):
        raise TypeError("'character_profiles' must be a JSON object of key -> text")
    profiles: dict[str, str] = {}
    for key, value in profiles_raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("'character_profiles' entries must be strings")
        profiles[key] = value
    if not patches and not profiles:
        raise ValueError("the revision changed nothing")
    return patches, profiles


def _apply_revision(
    manifest: ProjectManifest,
    patches: dict[int, dict[str, Any]],
    profiles: dict[str, str],
) -> ProjectManifest:
    """Apply validated patches to a copy and re-validate the whole manifest.

    Modified scenes get ``image_status``/``clip_status`` ``needs_redo``;
    ``audio_status`` becomes ``needs_redo`` only when ``narration_text`` changed.
    """
    revised = manifest.model_copy(deep=True)
    by_id = {scene.scene_id: scene for scene in revised.scenes}
    for scene_id, fields in patches.items():
        scene = by_id[scene_id]
        narration_changed = (
            "narration_text" in fields and fields["narration_text"] != scene.narration_text
        )
        for key, value in fields.items():
            setattr(scene, key, value)
        scene.image_status = "needs_redo"
        scene.clip_status = "needs_redo"
        if narration_changed:
            scene.audio_status = "needs_redo"
    revised.character_profiles.update(profiles)
    return ProjectManifest.model_validate(revised.model_dump(mode="json"))


def revise_scenes(
    project_dir: Path,
    feedback: str,
    scene_ids: list[int] | None = None,
    thinking: bool = True,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> ProjectManifest:
    """Apply human feedback to an existing episode's scenes and save the manifest.

    Loads ``<project_dir>/manifest.json``, asks the Director for a revision JSON
    containing only the fields that change, validates it strictly (the full
    manifest is re-validated through Pydantic), marks modified scenes
    ``needs_redo`` (``audio_status`` only when ``narration_text`` changed) and
    persists the result. JSON/validation failures are retried with thinking
    disabled, up to ``MAX_ATTEMPTS``.
    """
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    manifest = load_manifest(project_dir)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": DIRECTOR_SYSTEM_PROMPT + _REVISE_SYSTEM_SUFFIX},
        {
            "role": "user",
            "content": _build_revise_user_prompt(manifest, feedback, scene_ids),
        },
    ]
    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        params = _sampling_params(thinking if attempt == 0 else False)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            **params,
        )
        raw = response.choices[0].message.content or ""
        try:
            payload = json.loads(_extract_json(raw))
            patches, profiles = _parse_revision(payload, manifest, scene_ids)
            revised = _apply_revision(manifest, patches, profiles)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous revision JSON failed validation with this exact "
                        f"error:\n{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
            continue
        persist_manifest(project_dir, revised)
        return revised
    raise DirectorError(
        f"The Director failed to revise the episode after {MAX_ATTEMPTS} attempts. "
        f"Last error:\n{last_error}"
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
