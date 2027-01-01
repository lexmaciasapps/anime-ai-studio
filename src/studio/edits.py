"""Shared manifest-edit helpers (MCP tools + Studio Web UI API).

Single source of truth for the project/scene edit contract: field
whitelists, immutable-field rejection, ``needs_redo`` auto-marking with the
keyframe->clip cascade and the whole-manifest Pydantic re-validation. Both
:mod:`studio.mcp_server` and :mod:`studio.api` call these helpers, so the two
surfaces can never drift apart.

Every helper takes an already-resolved ``project_dir`` (inside ``projects/``)
and persists ONLY after every validation passed: an empty update set, an
immutable/unknown field, an unresolvable ``style_bible`` or a value that
fails Pydantic re-validation raises ``ValueError`` and leaves the manifest
on disk untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio import comfy
from studio.linter import LintIssue, lint_manifest
from studio.schemas import ProjectManifest
from studio.styles import load_style_bible

#: Project-level fields ``update_project_manifest`` may rewrite. Everything
#: else is either immutable (project_id, is_aigc), asset-managed (the
#: *_path fields) or a security invariant (is_aigc must stay true). Creative
#: rewrites of scene content go through ``update_scene_manifest`` or
#: ``revise_scenes`` instead. The cast/continuity dicts (character_profiles,
#: character_series, character_states, locations, location_phases) and the
#: look/script bindings (style_bible, combat_rules, music_start_sec) ARE
#: editable: the Web UI and OpenCode manage states, phases and the music
#: entry point without touching JSON by hand.
PROJECT_UPDATABLE_FIELDS: tuple[str, ...] = (
    "title",
    "hook_text_overlay",
    "caption",
    "hashtags",
    "cta_comment_question",
    "music_mood",
    "music_lyrics",
    "music_start_sec",
    "voice_instruct",
    "color_atmosphere",
    "grade_preset",
    "subtitle_style",
    "show_hook",
    "letterbox",
    "tiktok_frame",
    "fps",
    "target_duration_sec",
    "dialogue_engine",
    "style_mode",
    "combat_rules",
    "style_bible",
    "character_profiles",
    "character_series",
    "character_states",
    "locations",
    "location_phases",
)

#: Scene-level fields ``update_scene_manifest`` may rewrite. ``scene_id`` and
#: every asset path (image/clip/audio/foley/upscaled/end/source/previs) are
#: pipeline-managed and rejected; the four status fields ARE settable (the
#: auto-marking below only fills the gaps the caller leaves open).
SCENE_UPDATABLE_FIELDS: tuple[str, ...] = (
    "duration_sec",
    "narration_text",
    "subtitle_text",
    "image_prompt",
    "negative_prompt",
    "motion_prompt",
    "camera_movement",
    "sfx_cue",
    "h3_script",
    "character_refs",
    "seed",
    "voice_instruct",
    "end_image_prompt",
    "location_id",
    "screen_direction",
    "damage_state",
    "world_state",
    "continue_from_scene",
    "trim_start_sec",
    "trim_end_sec",
    "clip_route",
    "action_pace_ratio",
    "h3_model",
    "use_env_plate",
    "chain_last_frame",
    "shot_type",
    "has_clear_face",
    "crop_anchor",
    "black_lead_sec",
    "fade_in_sec",
    "music_volume",
    "impact_timestamps_sec",
    "audio_bleed_sec",
    "image_status",
    "clip_status",
    "audio_status",
    "foley_status",
)

#: Which content fields force which asset status back to ``needs_redo`` when
#: a scene edit rewrites them and the caller did NOT set the status
#: explicitly (the revise_scenes contract: changing the narration re-renders
#: the voice, changing the image prompt re-renders the keyframe, and a
#: re-rendered keyframe invalidates the clip over it).
STATUS_TRIGGERS: dict[str, tuple[str, ...]] = {
    "image_status": (
        "image_prompt",
        "negative_prompt",
        "character_refs",
        "shot_type",
        "seed",
        "location_id",
        "end_image_prompt",
        "has_clear_face",
        "crop_anchor",
        "world_state",
    ),
    "clip_status": (
        "motion_prompt",
        "duration_sec",
        "clip_route",
        "action_pace_ratio",
        "h3_model",
        "use_env_plate",
        "chain_last_frame",
        "continue_from_scene",
        "trim_start_sec",
        "trim_end_sec",
        "h3_script",
        "black_lead_sec",
        "fade_in_sec",
        "world_state",
    ),
    "audio_status": ("narration_text", "subtitle_text", "voice_instruct"),
    "foley_status": ("sfx_cue",),
}

_STATUS_FIELDS = frozenset({"image_status", "clip_status", "audio_status", "foley_status"})


def lint_rows(issues: list[LintIssue]) -> list[dict[str, Any]]:
    """Normalize LintIssue objects to JSON-safe dicts (MCP + API responses)."""
    return [
        {
            "scene_id": issue.scene_id,
            "severity": issue.severity,
            "code": issue.code,
            "message": issue.message,
        }
        for issue in issues
    ]


def update_project_manifest(
    project_dir: Path,
    updates: dict[str, Any],
) -> tuple[ProjectManifest, dict[str, Any], list[LintIssue]]:
    """Apply whitelisted project-level updates, persist and return the state.

    Returns ``(manifest, applied_updates, lint_issues)``. Raises
    ``ValueError`` on an empty update set, ``project_id``/unknown fields, an
    unresolvable ``style_bible`` or any value that fails the Pydantic
    re-validation — nothing is persisted in those cases.
    """
    if not updates:
        msg = "updates is empty: nothing to change"
        raise ValueError(msg)
    if "project_id" in updates:
        msg = "project_id is immutable: it names the project directory"
        raise ValueError(msg)
    unknown = sorted(set(updates) - set(PROJECT_UPDATABLE_FIELDS))
    if unknown:
        msg = (
            f"unknown project field(s): {', '.join(unknown)}; "
            f"allowed: {', '.join(PROJECT_UPDATABLE_FIELDS)}"
        )
        raise ValueError(msg)
    manifest = comfy.load_manifest(project_dir)
    for key, value in updates.items():
        setattr(manifest, key, value)
    # A set style_bible must resolve to a real bible (bundled name or file
    # path): load_style_bible raises listing the available bibles otherwise.
    bible = updates.get("style_bible")
    if bible is not None and str(bible).strip():
        load_style_bible(str(bible))
    # setattr skips field validators: re-validate the whole contract through
    # Pydantic before persisting (an invalid value raises, nothing is saved).
    manifest = ProjectManifest.model_validate(manifest.model_dump(mode="json"))
    comfy.persist_manifest(project_dir, manifest)
    return manifest, dict(updates), lint_manifest(manifest)


def update_scene_manifest(
    project_dir: Path,
    scene_id: int,
    updates: dict[str, Any],
) -> tuple[ProjectManifest, dict[str, Any], list[str], list[LintIssue]]:
    """Apply whitelisted scene-level updates with ``needs_redo`` auto-marking.

    Returns ``(manifest, updated_scene_dump, flipped_statuses, scene_issues)``
    where ``scene_issues`` are the lint issues for THAT scene only. Raises
    ``ValueError`` on an empty update set, ``scene_id``/unknown fields, a
    missing scene or any value that fails the Pydantic re-validation —
    nothing is persisted in those cases.
    """
    if not updates:
        msg = "updates is empty: nothing to change"
        raise ValueError(msg)
    if "scene_id" in updates:
        msg = "scene_id is immutable: address the scene through the scene_id argument"
        raise ValueError(msg)
    unknown = sorted(set(updates) - set(SCENE_UPDATABLE_FIELDS))
    if unknown:
        msg = (
            f"unknown scene field(s): {', '.join(unknown)}; "
            f"allowed: {', '.join(SCENE_UPDATABLE_FIELDS)}"
        )
        raise ValueError(msg)
    manifest = comfy.load_manifest(project_dir)
    target = next((scene for scene in manifest.scenes if scene.scene_id == scene_id), None)
    if target is None:
        msg = f"scene {scene_id} does not exist in this manifest"
        raise ValueError(msg)
    explicit_statuses = set(updates) & _STATUS_FIELDS
    flipped: list[str] = []
    for key, value in updates.items():
        setattr(target, key, value)
    for status_field, trigger_fields in STATUS_TRIGGERS.items():
        if status_field in explicit_statuses:
            continue
        if any(field in updates for field in trigger_fields):
            setattr(target, status_field, "needs_redo")
            flipped.append(status_field)
    # Cascade: a re-rendered keyframe invalidates the clip animated over it
    # (the same contract the supervisor's end-image fix applies).
    if (
        "image_status" in flipped
        and "clip_status" not in explicit_statuses
        and "clip_status" not in flipped
    ):
        target.clip_status = "needs_redo"
        flipped.append("clip_status")
    # setattr skips field validators: re-validate the whole contract through
    # Pydantic before persisting (an invalid value raises, nothing is saved).
    manifest = ProjectManifest.model_validate(manifest.model_dump(mode="json"))
    comfy.persist_manifest(project_dir, manifest)
    updated_scene = next(scene for scene in manifest.scenes if scene.scene_id == scene_id)
    scene_issues = [issue for issue in lint_manifest(manifest) if issue.scene_id == scene_id]
    return manifest, updated_scene.model_dump(mode="json"), flipped, scene_issues
