"""Native MCP server for OpenCode (Bloque 3 + Bloque 4 + Bloque 6 + Bloque 7).

Exposes the studio pipeline as MCP tools so OpenCode can create episodes,
adapt source videos (Bloque 7 v2v), inspect state, apply creative feedback,
render (with the auto-QA keyframe audit), audit keyframes, generate foley
and soundtracks, assemble and upload TikTok drafts without shell commands.
Every tool delegates to the real pipeline functions (:mod:`studio.director`,
:mod:`studio.comfy`, :mod:`studio.tts`, :mod:`studio.subtitles`,
:mod:`studio.assemble`, :mod:`studio.tiktok`, :mod:`studio.v2v`,
:mod:`studio.vision`); project arguments are always resolved inside the
configured ``projects/`` directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio import comfy, supervisor, tiktok, vram, youtube
from studio.assemble import find_project_music, render_final
from studio.capabilities import get_studio_capabilities as _get_capabilities
from studio.comfy import load_manifest
from studio.config import get_settings
from studio.director import (
    generate_manifest,
    generate_v2v_manifest,
    revise_scenes,
    scaffold_project_dir,
)
from studio.edits import (
    PROJECT_UPDATABLE_FIELDS,
    SCENE_UPDATABLE_FIELDS,
    lint_rows,
    update_project_manifest,
    update_scene_manifest,
)
from studio.gemini_director import (
    AI_STUDIO_PROMPT_URL,
    GeminiDirectorError,
    is_gemini_quota_or_capacity_error,
    load_plan_from_json,
    plan_from_video_gemini,
    plan_to_manifest,
    save_fallback_plan_prompt,
    timestamp_to_sec,
)
from studio.linter import lint_manifest
from studio.previs import build_previs
from studio.refs import ensure_character_refs
from studio.schemas import ProjectManifest, slug_from_idea, slugify_name
from studio.subtitles import SUBTITLE_STYLES, render_subtitles
from studio.tts import render_audio
from studio.v2v import (
    SOURCE_SUBDIR,
    extract_planned_segments,
    fetch_source_video,
    segment_source_video,
)

try:  # mcp < 2.0
    from mcp.server.fastmcp import FastMCP as _FastMCPServer
except ModuleNotFoundError:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _FastMCPServer

server = _FastMCPServer("anime-ai-studio")

_RENDER_STAGES = ("all", "images", "clips")


def _resolve_project_dir(project: str) -> Path:
    """Resolve a project slug or path, enforcing the ``projects/`` boundary.

    Accepts both a bare slug (``"my_episode"``) and an absolute or relative
    path; anything resolving outside the configured projects directory, or
    without a ``manifest.json``, is rejected.
    """
    root = get_settings().projects_dir.resolve()
    candidate = Path(project)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        msg = f"project must be inside {root}"
        raise ValueError(msg)
    if not (resolved / "manifest.json").is_file():
        msg = f"no manifest.json found in {resolved}"
        raise ValueError(msg)
    return resolved


def _asset_rows(results: Any) -> list[dict]:
    """Normalize pipeline result objects to JSON-safe dicts."""
    rows: list[dict] = []
    for result in results:
        rows.append(
            {
                "label": getattr(result, "name", None)
                or f"scene {getattr(result, 'scene_id', 0):02d}",
                "status": result.status,
                "detail": result.detail,
            }
        )
    return rows


def _lint_rows(issues: list[Any]) -> list[dict]:
    """Normalize LintIssue objects to JSON-safe dicts (shared with the API)."""
    return lint_rows(issues)


#: Field whitelists, ``needs_redo`` auto-marking triggers and the edit
#: contract itself live in :mod:`studio.edits` — the single source of truth
#: shared with the Studio Web UI API (``studio.api``), so both surfaces apply
#: exactly the same validation. These aliases keep the module-level names
#: stable for introspection.
_PROJECT_UPDATABLE_FIELDS = PROJECT_UPDATABLE_FIELDS
_SCENE_UPDATABLE_FIELDS = SCENE_UPDATABLE_FIELDS


def _status_counts(manifest: ProjectManifest, field: str) -> dict[str, int]:
    """Per-asset-status scene counts for ``list_episodes``."""
    counts: dict[str, int] = {}
    for scene in manifest.scenes:
        status = getattr(scene, field)
        counts[status] = counts.get(status, 0) + 1
    return counts


def _music_pending(project_dir: Path, *, stage_all: bool) -> bool:
    """True when ACE-Step should render the bed (mirrors the CLI helper).

    An operator-provided ``00_music/`` bed wins over everything, a missing
    ACE-Step workflow means the stage never runs, and an existing bed on disk
    is only re-rendered with ``stage_all``.
    """
    if comfy.music_workflow_path() is None:
        return False
    if find_project_music(project_dir) is not None:
        return False
    if stage_all:
        return True
    manifest = load_manifest(project_dir)
    return not (manifest.music_path and (project_dir / manifest.music_path).is_file())


@server.tool()
def get_studio_capabilities(check_services: bool = False) -> dict:
    """The full capability catalog: every option, route and preset THIS studio has.

    Call this FIRST before answering any question about what the studio can
    do or which option to pick (dialogue engines, clip backends, scene
    routes, grade/subtitle presets, casting tools, quality selection, audio
    and pacing) — the catalog is the single source of truth: option values,
    what each one does, when to use it and when NOT to, plus the installed
    ComfyUI workflows (installed/missing per JSON) and the CLI commands.

    ``check_services`` (default False) adds a fail-soft live probe of
    ComfyUI and Strata (a ``services`` block, ~2 s pings); keep it False for
    pure option/recommendation questions and set it True when about to
    launch GPU work and the services' liveness matters.
    """
    return _get_capabilities(check_services=check_services)


@server.tool()
def list_episodes() -> dict:
    """Inventory every project under ``projects/`` with its pipeline status.

    One row per project directory holding a ``manifest.json``: identity
    (project_id, title, language, aspect, dialogue engine, scene count),
    per-asset status counts (image/clip/audio/foley: pending/needs_redo/
    rendered/...) and whether a final reel exists. Corrupt or invalid
    manifests are reported per row (``error``) instead of failing the
    whole inventory. Read-only: no GPU, no LLM.
    """
    settings = get_settings()
    root = settings.projects_dir
    episodes: list[dict] = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if not child.is_dir() or not (child / "manifest.json").is_file():
                continue
            try:
                manifest = load_manifest(child)
            except Exception as exc:  # noqa: BLE001 -- inventory must survive corrupt rows
                episodes.append({"project_id": child.name, "error": str(exc)})
                continue
            episodes.append(
                {
                    "project_id": manifest.project_id,
                    "title": manifest.title,
                    "language": manifest.language,
                    "aspect_ratio": manifest.aspect_ratio,
                    "dialogue_engine": manifest.dialogue_engine,
                    "scene_count": len(manifest.scenes),
                    "image_status": _status_counts(manifest, "image_status"),
                    "clip_status": _status_counts(manifest, "clip_status"),
                    "audio_status": _status_counts(manifest, "audio_status"),
                    "foley_status": _status_counts(manifest, "foley_status"),
                    "has_final_video": manifest.final_video_path is not None,
                }
            )
    return {"projects_dir": str(root), "episodes": episodes}


@server.tool()
def validate_episode(project: str) -> dict:
    """Validate the manifest contract WITHOUT spending GPU or LLM time.

    Loads ``manifest.json`` through the strict Pydantic contract (a malformed
    manifest raises here) and runs the full studio linter (H3 script picture
    ranges, continuity references, duration budgets, v2v ground truth, ...).
    Run this BEFORE any expensive render: ``errors`` must be empty, and
    ``warnings`` are worth reading before a GPU session. Returns
    ``{"project_id", "valid", "scene_count", "errors", "warnings"}`` with
    per-issue ``scene_id``/``severity``/``code``/``message``.
    """
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    issues = lint_manifest(manifest)
    errors = [issue for issue in issues if issue.severity == "error"]
    warnings = [issue for issue in issues if issue.severity == "warning"]
    return {
        "project_id": manifest.project_id,
        "valid": not errors,
        "scene_count": len(manifest.scenes),
        "errors": _lint_rows(errors),
        "warnings": _lint_rows(warnings),
    }


@server.tool()
def update_project(project: str, updates: dict) -> dict:
    """Update whitelisted PROJECT-level manifest fields (no LLM, no GPU).

    ``updates`` maps field names to new values. Allowed fields: title,
    hook_text_overlay, caption, hashtags, cta_comment_question, music_mood,
    music_lyrics, music_start_sec, voice_instruct, color_atmosphere,
    grade_preset, subtitle_style, show_hook, letterbox, tiktok_frame, fps,
    target_duration_sec, dialogue_engine, style_mode, combat_rules,
    style_bible, character_profiles, character_series, character_states,
    locations, location_phases. Everything else is rejected: ``project_id``
    and ``is_aigc`` are immutable, asset paths are pipeline-managed, and
    scene content changes go through ``update_scene``/``revise_scene``
    instead. A set ``style_bible`` must resolve to a bundled bible or an
    existing file path. The whole manifest is re-validated through Pydantic
    (an invalid value raises, nothing is persisted) and ``manifest.json`` is
    saved. The edit contract lives in :mod:`studio.edits` — shared verbatim
    with the Studio Web UI API. Returns the applied fields plus the full
    lint report.
    """
    project_dir = _resolve_project_dir(project)
    manifest, applied, issues = update_project_manifest(project_dir, updates)
    return {
        "project_id": manifest.project_id,
        "updated": applied,
        "lint": _lint_rows(issues),
    }


@server.tool()
def update_scene(project: str, scene_id: int, updates: dict) -> dict:
    """Update whitelisted SCENE-level fields of one scene (no LLM, no GPU).

    ``updates`` maps field names to new values; ``scene_id`` itself and every
    asset path are pipeline-managed and rejected. When a CONTENT field is
    rewritten and the caller did NOT set the corresponding status explicitly,
    the affected assets flip to ``needs_redo`` so the next render step
    re-renders exactly what moved: keyframe fields (image_prompt,
    negative_prompt, character_refs, shot_type, seed, location_id,
    end_image_prompt, has_clear_face, crop_anchor) -> image_status (and the
    clip over a re-rendered keyframe cascades to clip_status); clip fields
    (motion_prompt, duration_sec, clip_route, chain_last_frame,
    continue_from_scene, trim_start_sec, trim_end_sec, h3_script,
    black_lead_sec, fade_in_sec) -> clip_status; narration/subtitle_text/
    voice_instruct -> audio_status; sfx_cue -> foley_status. The whole
    manifest is re-validated through Pydantic and persisted. The edit
    contract lives in :mod:`studio.edits` — shared verbatim with the Studio
    Web UI API. Returns the updated scene, the statuses auto-marked and the
    lint issues for THAT scene only.
    """
    project_dir = _resolve_project_dir(project)
    manifest, scene_dump, flipped, scene_issues = update_scene_manifest(
        project_dir, scene_id, updates
    )
    return {
        "project_id": manifest.project_id,
        "scene": scene_dump,
        "auto_marked_needs_redo": flipped,
        "lint": _lint_rows(scene_issues),
    }


@server.tool()
def create_episode(
    idea: str,
    lang: str = "en",
    duration: int = 30,
    slug: str | None = None,
    style: str = "story",
    aspect: str = "9:16",
    subtitle_lang: str | None = None,
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
    style_bible: str = "",
    dialogue_engine: str = "tts",
    refs_dir: str | None = None,
) -> dict:
    """Create a new episode project with the Director agent (manifest + scaffold).

    ``idea``: creative brief. ``lang``: "en", "es" or "ja" ("ja" = Japanese
    narration with ``subtitle_text`` per scene). ``duration``: target seconds
    (15-95). ``slug``: optional project folder slug. ``style``: "story"
    (default) or "trailer" (35mm action-driven cuts). ``aspect``: "9:16"
    vertical (default) or "16:9" widescreen. ``subtitle_lang``: "en" or "es"
    subtitle language for "ja" reels (all audience-facing text in that
    language); ignored for en/es reels.

    Cinematic look: ``grade_preset`` ("none", "amber_epic", "cold_noir" or
    "blockbuster_vfx" assembly color grade), ``subtitle_style`` ("karaoke",
    "cinema" or "none"), ``show_hook`` (burn the hook overlay into karaoke
    subtitles), ``letterbox`` (2.39:1/9:16 inner-frame bars), ``tiktok_frame``
    (Cinema v7 widescreen-in-vertical format: native 16:9 render padded into
    a 1080x1920 portrait canvas), ``color_atmosphere`` (global lighting
    clause woven into every scene image_prompt at generation) and
    ``style_bible`` (numeric style bible: a bundled name like
    "dark_anime_35mm" or a markdown file path; its quantitative rules ride
    the Director prompt and the bible is stamped on the manifest).

    Voice engine: ``dialogue_engine`` "tts" (default) renders Qwen3-TTS
    narration over the clips; "h3_native" lets MiniMax H3 synthesize
    dialogue + SFX + ambience inside the video pass (TTS and MMAudio foley
    are skipped; the choice is persisted in the manifest).

    Casting ground truth: ``refs_dir`` is a directory of casting reference
    images (00_refs style: <slug>, <slug>_1..3, <slug>_settei, env_<slug>).
    When vision is enabled the local VLM describes each image ONCE and the
    Director receives them as CHARACTER VISUAL GROUND TRUTH (traits never
    contradicted from anime memory). Fail-open: a VLM error continues
    without hints; with VISION_ENABLED=false the directory is ignored.
    """
    if style not in ("story", "trailer"):
        msg = "style must be one of: story, trailer"
        raise ValueError(msg)
    if aspect not in ("9:16", "16:9"):
        msg = "aspect must be one of: 9:16, 16:9"
        raise ValueError(msg)
    if subtitle_lang is not None and subtitle_lang not in ("en", "es"):
        msg = "subtitle_lang must be one of: en, es (or null)"
        raise ValueError(msg)
    if subtitle_style not in ("karaoke", "cinema", "none"):
        msg = "subtitle_style must be one of: karaoke, cinema, none"
        raise ValueError(msg)
    if dialogue_engine not in ("tts", "h3_native"):
        msg = "dialogue_engine must be one of: tts, h3_native"
        raise ValueError(msg)
    if tiktok_frame:
        # Cinema v7: the widescreen-in-vertical format is produced at native
        # 16:9; assembly pads the content into the 1080x1920 portrait canvas.
        aspect = "16:9"
    settings = get_settings()
    reference_hints: dict[str, str] | None = None
    refs_warning: str | None = None
    if refs_dir is not None:
        refs_path = Path(refs_dir)
        if not settings.vision_enabled:
            refs_warning = f"refs_dir ignored (VISION_ENABLED=false): {refs_dir}"
        elif not refs_path.is_dir():
            refs_warning = f"refs_dir not a directory: {refs_dir}"
        else:
            from studio.vision import describe_reference_images

            try:
                reference_hints = describe_reference_images(refs_path) or None
            except Exception as exc:  # noqa: BLE001 -- fail-open VLM boundary
                # Fail-open: a VLM error must never block generation — the
                # Director simply runs without the reference ground truth.
                refs_warning = f"VLM reference hints failed ({exc}); continuing without them"
    manifest = generate_manifest(
        idea,
        language=lang,
        duration=duration,
        slug=slug,
        style_mode=style,
        aspect_ratio=aspect,
        subtitle_language=subtitle_lang,
        grade_preset=grade_preset,
        subtitle_style=subtitle_style,
        show_hook=show_hook,
        letterbox=letterbox,
        tiktok_frame=tiktok_frame,
        color_atmosphere=color_atmosphere,
        style_bible=style_bible or None,
        dialogue_engine=dialogue_engine,
        reference_hints=reference_hints,
    )
    project_dir = scaffold_project_dir(settings.projects_dir, manifest)
    result: dict[str, Any] = {
        "project_id": manifest.project_id,
        "project_dir": str(project_dir),
        "title": manifest.title,
        "scene_count": len(manifest.scenes),
        "dialogue_engine": manifest.dialogue_engine,
    }
    if reference_hints:
        result["reference_hints"] = len(reference_hints)
    if refs_warning:
        result["refs_warning"] = refs_warning
    return result


@server.tool()
def create_from_video(
    source: str,
    idea: str = "",
    slug: str | None = None,
    start: str | None = None,
    end: str | None = None,
    lang: str = "ja",
    subtitle_lang: str | None = None,
    aspect: str = "9:16",
    style: str = "story",
    no_vision: bool = False,
    forensic_vision: bool = False,
    strict_v2v: bool = False,
    max_scenes: int = 18,
    script: str | None = None,
    use_gemini: bool | None = None,
    plan_json: str | None = None,
    dialogue_engine: str = "tts",
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
    style_bible: str = "",
) -> dict:
    """Adapt an existing video into a new episode (Bloque 7: Wan VACE v2v).

    ``source``: local video path or http(s) URL (downloaded with yt-dlp).
    ``idea``: creative brief for the live-action adaptation — optional when
    the Gemini director runs (it infers idea, section and scenes from the
    video itself); required on the local route. ``slug``: optional project
    folder slug (derived from the idea, or proposed by the Gemini plan, when
    omitted). ``start``/``end``: optional source section bounds for URLs
    (e.g. "00:01:30"). ``lang``: narration language (default "ja").
    ``subtitle_lang``: "en" or "es" subtitle language for "ja" reels.
    ``aspect``: "9:16" or "16:9". ``style``: "story" or "trailer".
    ``no_vision``: skip the Bloque 8 VLM frame analysis (local route only).
    ``forensic_vision``: True enables the Bloque B forensic world-state
    pass (local route only; ignored with ``no_vision=True``) — three
    uncropped frames per segment answer a strict-JSON world contract whose
    facts are folded into ``visual_hint`` for the Director.
    ``strict_v2v``: True pins the Bloque 7 frame-first chain (v2v_mode=True);
    False (default) is the Live-Action Actor-First route — the Director casts
    live-action actors from the character_profiles sheets and every keyframe
    uses those portraits as picture 1/2/3.
    ``max_scenes``: maximum number of scenes/segments to cut (default 18).
    ``script``: optional exact narration lines (one per line, in scene
    order); the Director uses ONLY these lines instead of inventing dialogue.
    ``use_gemini``: True forces the multimodal Gemini director, False forces
    the local pipeline; None (default) auto-routes Gemini when
    GEMINI_API_KEY is set.
    ``plan_json``: Bring-Your-Own-Plan — a GeminiVideoPlan JSON string (or a
    path to a .json file) produced by hand (e.g. via `studio plan-prompt`
    pasted into Google AI Studio web). When given, the Gemini API call and
    the local Director are both skipped; no GEMINI_API_KEY and no idea are
    required.
    ``dialogue_engine`` ("tts" or "h3_native") selects the audio pipeline on
    the Gemini plan route: "h3_native" stamps the MiniMax H3 native A/V
    engine, drops each scene's Wan VACE source clip (keeping the video/frame
    references) and defaults character scenes to the ref2va route. The local
    Director route only supports "tts" (it raises on "h3_native").

    Cinematic look: ``grade_preset`` ("none", "amber_epic" or "cold_noir"),
    ``subtitle_style`` ("karaoke", "cinema" or "none"), ``show_hook``,
    ``letterbox``, ``tiktok_frame`` (Cinema v7 widescreen-in-vertical format:
    native 16:9 render padded into a 1080x1920 portrait canvas),
    ``color_atmosphere`` and ``style_bible`` (numeric style
    bible: bundled name or markdown path) are stamped onto the manifest on
    every route (Gemini plan, BYO plan and local Director).

    Gemini route: Gemini watches the FULL video (image + audio), infers the
    most epic 65-88s section when no window is given, picks the iconic scenes
    and their sharpest frames and writes the whole plan; only that section is
    downloaded with yt-dlp and cut locally (:func:`extract_planned_segments`).
    Local route: fetches the source into ``00_source/``, segments it into
    clean 16 fps clips with whisper transcript hints, describes every
    representative frame with the local VLM (Bloque 8 "Ojos del Director"),
    runs the v2v Director (one scene per segment, ``v2v_mode=true``,
    ``visual_hint`` stamped as ground truth) and scaffolds the project.
    Keyframes and clips then render through ``render_episode`` (Qwen Edit +
    Wan VACE).
    """
    if lang not in ("en", "es", "ja"):
        msg = "lang must be one of: en, es, ja"
        raise ValueError(msg)
    if subtitle_lang is not None and subtitle_lang not in ("en", "es"):
        msg = "subtitle_lang must be one of: en, es (or null)"
        raise ValueError(msg)
    if aspect not in ("9:16", "16:9"):
        msg = "aspect must be one of: 9:16, 16:9"
        raise ValueError(msg)
    if style not in ("story", "trailer"):
        msg = "style must be one of: story, trailer"
        raise ValueError(msg)
    if subtitle_style not in ("karaoke", "cinema", "none"):
        msg = "subtitle_style must be one of: karaoke, cinema, none"
        raise ValueError(msg)
    if dialogue_engine not in ("tts", "h3_native"):
        msg = "dialogue_engine must be one of: tts, h3_native"
        raise ValueError(msg)
    if tiktok_frame:
        # Cinema v7: the widescreen-in-vertical format is produced at native
        # 16:9; assembly pads the content into the 1080x1920 portrait canvas.
        aspect = "16:9"
    settings = get_settings()
    plan = None
    if plan_json is not None:
        # Bring-Your-Own-Plan: the plan was produced by hand (AI Studio web via
        # `studio plan-prompt`); skip the Gemini API call and the local route,
        # and neither a GEMINI_API_KEY nor an idea are required.
        plan = load_plan_from_json(plan_json)
        use_gemini = False
    else:
        if use_gemini is None:
            use_gemini = bool((settings.gemini_api_key or "").strip())
        if not use_gemini and not idea.strip():
            msg = (
                "idea is required on the local Director route — the local pipeline "
                "needs a creative brief. Set GEMINI_API_KEY for the video-native "
                "Gemini director (it infers the idea from the video itself), or "
                "pass idea."
            )
            raise ValueError(msg)

    if use_gemini:
        try:
            plan = plan_from_video_gemini(
                source,
                idea=idea,
                language=lang,
                subtitle_language=subtitle_lang,
                style_mode=style,
                aspect_ratio=aspect,
                max_scenes=max_scenes,
                start=start,
                end=end,
                script=script,
                style_bible=style_bible or None,
            )
        except GeminiDirectorError as exc:
            if not is_gemini_quota_or_capacity_error(exc):
                raise
            # Quota/capacity (429/503): structured BYOP fallback instead of
            # an exception. Nothing was created yet (the project folder is
            # made below), so no partial project is left behind.
            # slug_from_idea("") returns "from_video", so gate on the idea:
            # no slug AND no idea means nothing is known -> "manual_plan".
            fallback_slug = (
                slug or (slug_from_idea(idea) if idea.strip() else "") or "manual_plan"
            )
            source_is_url = source.strip().lower().startswith(("http://", "https://"))
            prompt_path = save_fallback_plan_prompt(
                settings.projects_dir,
                fallback_slug,
                idea=idea,
                language=lang,
                subtitle_language=subtitle_lang,
                style_mode=style,
                aspect_ratio=aspect,
                max_scenes=max_scenes,
                start=start,
                end=end,
                script=script,
                is_url=source_is_url,
                color_atmosphere=color_atmosphere,
                style_bible=style_bible or None,
            )
            return {
                "status": "needs_manual_plan",
                "reason": "gemini_quota_or_capacity",
                "error": str(exc),
                "suggested_slug": fallback_slug,
                "prompt_file": str(prompt_path),
                "ai_studio_url": AI_STUDIO_PROMPT_URL,
                "next_steps": [
                    f"Open {AI_STUDIO_PROMPT_URL} and attach the source video ({source}).",
                    f"Paste the contents of {prompt_path} into the chat and send.",
                    "Paste the returned JSON back into create_from_video(..., plan_json=<json>).",
                ],
            }
    # The plan may propose the slug (no slug and no idea): the folder slug
    # wins over the LLM suggestion, same as every other route.
    project_slug = (
        slug or (slugify_name(plan.project_id) if plan else "") or slug_from_idea(idea)
    )
    project_dir = settings.projects_dir / project_slug
    if (project_dir / "manifest.json").exists():
        msg = f"project already exists: {project_dir} — pick another slug"
        raise ValueError(msg)
    (project_dir / SOURCE_SUBDIR).mkdir(parents=True, exist_ok=True)
    is_url = source.strip().lower().startswith(("http://", "https://"))
    if plan is not None:
        if is_url:
            # Gemini streamed the FULL video: download ONLY the planned
            # section (the caller's window wins when given).
            fetch_start = start or plan.section_start
            fetch_end = end or plan.section_end
            section_start_sec = timestamp_to_sec(start or plan.section_start)
        else:
            # Local file: the copy on disk IS the whole file, so the plan's
            # timestamps are already clip-relative.
            fetch_start = fetch_end = None
            section_start_sec = 0.0
        fetch_source_video(project_dir, source, start=fetch_start, end=fetch_end)
        seg_overrides: dict[str, float] = {}
        if dialogue_engine == "h3_native":
            # MiniMax H3 native multi-shot blocks run up to 15 s; the Wan
            # VACE 5 s planned-window trim would gut them.
            seg_overrides["max_seg_sec"] = comfy.H3_MAX_CLIP_SEC
        segments = extract_planned_segments(
            project_dir,
            plan.scenes,
            section_start_sec=section_start_sec,
            aspect_ratio=aspect,
            **seg_overrides,
        )
        manifest = plan_to_manifest(
            plan,
            segments,
            project_slug=project_slug,
            language=lang,
            aspect_ratio=aspect,
            style_mode=style,
            subtitle_language=subtitle_lang,
            source_video_path=f"{SOURCE_SUBDIR}/source.mp4",
            # Live-Action Actor-First default; strict_v2v opts into the
            # Bloque 7 frame-first chain.
            v2v_mode=strict_v2v,
            dialogue_engine=dialogue_engine,
            grade_preset=grade_preset,
            subtitle_style=subtitle_style,
            show_hook=show_hook,
            letterbox=letterbox,
            tiktok_frame=tiktok_frame,
            color_atmosphere=color_atmosphere,
            style_bible=style_bible or None,
        )
    else:
        if dialogue_engine == "h3_native":
            msg = (
                "dialogue_engine='h3_native' requires the Gemini plan route "
                "(set GEMINI_API_KEY, use_gemini=True or pass plan_json); the "
                "local Director route only supports 'tts'."
            )
            raise ValueError(msg)
        fetch_source_video(project_dir, source, start=start, end=end)
        segments = segment_source_video(
            project_dir,
            aspect_ratio=aspect,
            describe_visuals=not no_vision,
            max_segments=max_scenes,
            vision_context=idea,
            # --no-vision skips EVERY VLM pass, forensic included (same
            # semantics as the CLI's --forensic-vision flag).
            forensic_vision=forensic_vision and not no_vision,
        )
        manifest = generate_v2v_manifest(
            idea,
            segments,
            language=lang,
            slug=project_slug,
            source_video_path=f"{SOURCE_SUBDIR}/source.mp4",
            style_mode=style,
            aspect_ratio=aspect,
            subtitle_language=subtitle_lang,
            script=script,
            grade_preset=grade_preset,
            subtitle_style=subtitle_style,
            show_hook=show_hook,
            letterbox=letterbox,
            tiktok_frame=tiktok_frame,
            color_atmosphere=color_atmosphere,
            style_bible=style_bible or None,
        )
    # The folder was pre-created for the source assets: force the slug.
    manifest.project_id = project_slug
    manifest = ProjectManifest.model_validate(manifest.model_dump(mode="json"))
    project_dir = scaffold_project_dir(settings.projects_dir, manifest)
    return {
        "project_id": manifest.project_id,
        "project_dir": str(project_dir),
        "title": manifest.title,
        "scene_count": len(manifest.scenes),
        "segment_count": len(segments),
        "v2v_mode": manifest.v2v_mode,
        "director": (
            "plan_json"
            if plan_json is not None
            else ("gemini" if plan is not None else "local")
        ),
    }


@server.tool()
def inspect_episode(project: str) -> dict:
    """Show a project's summary, per-scene asset statuses and file presence."""
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    scenes = [
        {
            "scene_id": scene.scene_id,
            "duration_sec": scene.duration_sec,
            "narration_text": scene.narration_text,
            "image_status": scene.image_status,
            "image_path": scene.image_path,
            "clip_status": scene.clip_status,
            "clip_path": scene.clip_path,
            "audio_status": scene.audio_status,
            "audio_path": scene.audio_path,
        }
        for scene in manifest.scenes
    ]
    return {
        "project_id": manifest.project_id,
        "title": manifest.title,
        "language": manifest.language,
        "final_video_path": manifest.final_video_path,
        "scene_count": len(manifest.scenes),
        "scenes": scenes,
    }


@server.tool()
def revise_scene(project: str, feedback: str, scene: int | None = None) -> dict:
    """Apply human feedback to an episode with the Director agent.

    ``feedback`` describes what to change; ``scene`` limits the revision to a
    single scene. Modified scenes are marked ``needs_redo`` (audio only when
    the narration text changed).
    """
    project_dir = _resolve_project_dir(project)
    manifest = revise_scenes(
        project_dir,
        feedback,
        scene_ids=None if scene is None else [scene],
    )
    needs_redo = [
        item.scene_id
        for item in manifest.scenes
        if "needs_redo" in (item.image_status, item.clip_status, item.audio_status)
    ]
    return {
        "project_id": manifest.project_id,
        "scene_count": len(manifest.scenes),
        "needs_redo_scenes": needs_redo,
    }


@server.tool()
def render_episode(
    project: str,
    stage: str = "all",
    force: bool = False,
    no_unload: bool = False,
    scene: int | None = None,
    hq: bool = True,
    use_vace: bool = False,
    video_backend: str = "auto",
    auto_qa: bool = True,
    auto_clip_qa: bool = True,
    no_refs: bool = False,
    web_refs: bool = True,
    depth_mode: str = "lite",
    candidates: int = 1,
    candidates_scope: str = "bookends",
    h3_model: str = "workflow",
    sigma_shift_video: float | None = None,
    sigma_shift_audio: float | None = None,
    upscale: bool | None = None,
    supervise: bool = False,
    no_reconcile: bool = False,
    rewrite_profiles: bool = False,
) -> dict:
    """Render keyframes and clips through ComfyUI (stage: all|images|clips).

    Requires ComfyUI to be running; frees Strata from VRAM first unless
    ``no_unload`` is set. ``force`` re-renders scenes regardless of status.
    ``scene`` processes exactly one scene even if it is already rendered.
    ``hq`` selects the Bloque 6 cinema-quality clip route (Wan 20 steps,
    CFG 3.5, no 4-step LoRAs; 720x1280/1280x720 defaults) — False keeps the
    fast 4-step route; ``use_vace`` opts a v2v project into the Wan
    VACE source-segment route (the safe default is Wan 2.2 I2V).
    ``video_backend`` picks the clip backend: "auto" (default) prefers
    MiniMax H3 when its workflow JSONs are installed — hybrid per-scene
    routing (Ref2VA animates 2+ character scenes straight from the cast
    portraits, the rest keep the FL2VA keyframe route), "wan" pins the
    Wan 2.2/VACE routes, "minimax_h3" forces the H3 FL2VA keyframe route
    and "minimax_h3_ref2va" forces direct portrait animation (each H3
    backend degrades to Wan with a warning when its JSON is missing).
    ``h3_model`` selects the Ref2VA checkpoint preset: "workflow" (default)
    renders whatever ``minimax_h3_ref2va_api.json`` carries;
    "prism"/"nvfp4"/"singularity" pin the validated checkpoint plus its
    sampler/scheduler/steps, so the render no longer depends on the disk
    state.
    ``auto_qa`` (default True) runs the VLM keyframe audit after the images
    stage and smart-retries each failed keyframe once (targeted positive
    reinforcement + fresh seed) before any clip renders; single-``scene``
    runs skip it. ``supervise`` (default False) adds the hybrid visual
    supervisor pass after the images stage (identity vs the cast portraits,
    story vs the script): mismatched scenes get their image_prompt rewritten,
    are marked needs_redo and are re-rendered before any clip spends GPU time
    on them; single-``scene`` runs skip it. ``auto_clip_qa`` (default True)
    runs the clip-level VLM audit after the clips stage (three frames per
    clip at 20%/55%/85% of the real duration vs the cast portraits) and
    smart-retries each failed clip once (fresh seed; aggressive eye/mouth
    motion clauses stripped for eye/physics defects); single-``scene`` runs
    skip it, and so do Best-of-N runs (``candidates`` > 1 — selecting the
    winning candidate is a human decision via ``pick_candidate``).
    ``candidates`` (1-5) renders Best-of-N takes (fresh seeds) for the HOOK
    (first) and CLIMAX (last) scenes, or every scene when the reel has <= 4
    scenes, or exactly ``scene`` when given: candidates park in
    ``02_clips/candidates/`` with a ``02_clips/review_candidates.html``
    gallery; candidate 1 is auto-promoted and any winner is swappable with
    ``pick_candidate``. ``candidates_scope`` ("bookends" default / "all")
    overrides that targeting: "all" renders the N takes for EVERY selected
    scene (N x full-episode GPU budget). ``upscale`` decouples the MiniMax
    H3 native latent
    upscale from ``hq`` (None follows hq; True/False force the 1.5x/1.0x
    refine factor). ``no_refs``
    renders keyframes from picture 1 (the source
    frame) only: no 00_refs/*_real.png portraits are uploaded and a v2v
    project with empty 00_refs/ skips the auto-cast preflight.
    ``web_refs`` (default True) fetches web references for ALL characters
    into 00_refs/ before the images stage (the series — or the title — as
    search context; existing references are never overwritten); set it False
    to cast from whatever 00_refs/ already holds. Either way the Director's
    casting sheets are reconciled against the references on disk before
    casting — unless ``no_reconcile`` (default False) skips the audit
    entirely. Reconcile is advisory by default: a contradicting sheet is
    reported but kept (only EMPTY sheets are filled); ``rewrite_profiles``
    (default False) restores the legacy overwrite behavior.
    ``depth_mode`` selects the FASE B depth-ControlNet model patch for
    character-less pre-vis keyframes: "lite" (default, 8-step distilled
    sheet) or "full" (full-quality variant); anything else raises ValueError.
    The summary gains ``qa_audit`` (per-keyframe verdicts) and ``qa_retry``
    (re-render outcomes) keys when the keyframe audit runs, ``supervisor``
    when the supervisor pass runs, and ``clip_qa_audit`` / ``clip_qa_retry``
    when the clip audit runs.
    """
    if stage not in _RENDER_STAGES:
        msg = "stage must be one of: all, images, clips"
        raise ValueError(msg)
    if scene is not None and scene < 1:
        raise ValueError("scene must be >= 1")
    if not 1 <= candidates <= 5:
        raise ValueError("candidates must be between 1 and 5")
    if candidates_scope not in ("bookends", "all"):
        raise ValueError("candidates_scope must be one of: bookends, all")
    if h3_model not in ("workflow", *comfy.REF2VA_MODELS):
        raise ValueError(
            "h3_model must be one of: workflow, prism, nvfp4, singularity"
        )
    if video_backend not in ("auto", "wan", "minimax_h3", "minimax_h3_ref2va"):
        raise ValueError(
            f"unknown video_backend {video_backend!r}: "
            "expected 'auto', 'wan', 'minimax_h3' or 'minimax_h3_ref2va'"
        )
    project_dir = _resolve_project_dir(project)
    settings = get_settings()
    manifest = load_manifest(project_dir)
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    summary: dict[str, list[dict]] = {}
    client = comfy.default_client()
    try:
        # Bloque 7 (mirrors the CLI guard): a healthy v2v project is driven
        # by the source video — computed BEFORE the fetch so the default
        # web-refs fetch never runs for it (never auto-download anime refs
        # behind the user's back). Existing portraits in 00_refs/ join
        # keyframes as picture 2/3; an EMPTY 00_refs/ auto-casts each
        # character from its own source frames (no_refs opts out entirely).
        v2v_frames_ready = manifest.v2v_mode and all(
            scene.source_frame_path
            and (project_dir / scene.source_frame_path).is_file()
            for scene in manifest.scenes
        )
        # Web refs ON by default (character-fidelity fix, mirrors the CLI):
        # fetch references for ALL characters — profiled or not — BEFORE
        # casting, so the official references reach BOTH the casting-sheet
        # reconciliation and cast_characters.
        web_refs_active = (
            web_refs
            and not v2v_frames_ready
            and stage in ("all", "images")
            and bool(manifest.characters)
        )
        if web_refs_active:
            summary["web_references"] = _asset_rows(
                ensure_character_refs(
                    manifest.characters,
                    project_dir,
                    context=manifest.anime_series or manifest.title,
                    character_contexts=manifest.character_series or None,
                )
            )
        if manifest.characters and not v2v_frames_ready and stage in ("all", "images"):
            # Character fidelity (mirrors the CLI): reconcile the Director's
            # casting sheets against the official references on disk BEFORE
            # casting — a wiki-memory sheet must never reach the portrait
            # prompt when the reference image says otherwise. Fail-open.
            from studio.vision import reconcile_character_profiles

            reconcile_report: dict = {}
            if not no_reconcile:
                reconcile_report = reconcile_character_profiles(
                    project_dir, manifest, settings=settings,
                    no_unload=no_unload, rewrite_profiles=rewrite_profiles,
                )
            # "corrected" ONLY for sheets ACTUALLY rewritten (advisory
            # discrepancies keep the existing sheet — mahoraga_casting fix).
            corrected = [
                {"label": slug, "status": "corrected"}
                for slug, row in reconcile_report.items()
                if row.get("profile_rewritten") == "true"
            ]
            if corrected:
                summary["reconciled_profiles"] = corrected
            summary["casting"] = _asset_rows(
                comfy.cast_characters(
                    project_dir,
                    manifest.characters,
                    settings=settings,
                    client=client,
                    character_profiles=manifest.character_profiles,
                )
            )
        elif manifest.characters and not v2v_frames_ready and stage == "clips":
            # Audit fix (clips stage, mirrors the CLI): keyframes and approved
            # portraits already exist — never re-audit the casting sheets and
            # never re-cast approved *_real.png portraits; only characters
            # genuinely MISSING a portrait are cast.
            missing = [
                name
                for name in manifest.characters
                if not (
                    project_dir / "00_refs" / f"{slugify_name(name)}_real.png"
                ).is_file()
            ]
            if missing:
                summary["casting"] = _asset_rows(
                    comfy.cast_characters(
                        project_dir,
                        missing,
                        settings=settings,
                        client=client,
                        character_profiles=manifest.character_profiles,
                    )
                )
        elif v2v_frames_ready:
            summary["references"] = []
            refs_dir = project_dir / "00_refs"
            refs_present = refs_dir.is_dir() and any(refs_dir.iterdir())
            if refs_present or no_refs:
                summary["casting"] = [
                    {
                        "label": "v2v",
                        "status": "skipped",
                        "detail": "source frames on disk - refs/cast preflight skipped",
                    }
                ]
            else:
                summary["casting"] = _asset_rows(
                    comfy.cast_characters(
                        project_dir,
                        manifest.characters,
                        settings=settings,
                        client=client,
                        character_profiles=manifest.character_profiles,
                    )
                )
        # Multi-state casting (mirrors the CLI): derive the manifest's casting
        # states from their base portraits (idempotent: existing state
        # portraits are skipped unless force or a newer base portrait).
        # Sibling of the casting preflight — a manifest-level concern, so it
        # runs on every stage that casts.
        if manifest.character_states:
            state_results = comfy.cast_character_states(
                project_dir,
                manifest.character_states,
                settings=settings,
                client=client,
                # Only the stages that cast re-derive states with force: on
                # the clips stage the base portraits are already approved, so
                # a force re-cast would waste GPU on state portraits that
                # have not changed (mirrors the CLI render command).
                force=force if stage in ("all", "images") else False,
            )
            existing = summary.get("casting") or []
            summary["casting"] = [*existing, *_asset_rows(state_results)]
        # FASE A Continuity Engine (mirrors the CLI): render the empty
        # environment anchor plates (00_refs/env_<slug>.png) BEFORE the
        # keyframes, so every shot living in a master location grounds its
        # sky/lighting/palette on the same zero-people plate. Evolving
        # environment phases ride the same trigger (derived from their base
        # plates inside render_environments).
        if (manifest.locations or manifest.location_phases) and stage in (
            "all",
            "images",
        ):
            summary["environments"] = _asset_rows(
                comfy.render_environments(
                    project_dir,
                    manifest,
                    settings=settings,
                    client=client,
                    force=force,
                )
            )
        if stage in ("all", "images"):
            raw_image_results = comfy.render_images(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                scene=scene,
                force=force,
                use_refs=not no_refs,
                video_backend=video_backend,
                depth_mode=depth_mode,
            )
            summary["images"] = _asset_rows(raw_image_results)
            # Auto-QA (mirrors the CLI): audit every keyframe with one VLM
            # load and smart-retry the failures once BEFORE any clip spends
            # GPU time on a defective keyframe. Single-scene runs skip it,
            # and so do runs that rendered nothing new: keyframes already
            # approved on disk are never re-audited (no VLM load).
            if (
                auto_qa
                and scene is None
                and settings.vision_enabled
                and any(r.status == "rendered" for r in raw_image_results)
            ):
                verdicts, retries = comfy.run_keyframe_qa(
                    project_dir,
                    manifest,
                    settings=settings,
                    no_unload=no_unload,
                    client=client,
                )
                summary["qa_audit"] = [
                    {
                        "label": f"scene {verdict['scene_id']:02d}",
                        "status": "pass" if verdict["pass"] else "fail",
                        "detail": f"{verdict['defect']}: {verdict['reason']}",
                    }
                    for verdict in verdicts
                ]
                summary["qa_retry"] = _asset_rows(retries)
            # Hybrid visual supervisor (mirrors the CLI): the second quality
            # gate — keyframe identity vs the 00_refs cast portraits, story vs
            # the script ground truth and objective sanity. Mismatched scenes
            # get their image_prompt rewritten (color atmosphere preserved),
            # are marked needs_redo and are re-rendered one by one BEFORE any
            # clip spends GPU time on a defective keyframe. Single-scene runs
            # skip it: a targeted re-render is already deliberate.
            if supervise and scene is None:
                sup_result = supervisor.supervise_keyframes(
                    project_dir,
                    manifest,
                    settings=settings,
                    client=client,
                    no_unload=no_unload,
                )
                summary["supervisor"] = {
                    "backend": sup_result.get("backend", "?"),
                    "fixed_scenes": sup_result.get("fixed_scenes", []),
                    "issues": sup_result.get("issues", []),
                }
        # FASE A Continuity Engine: on the clips stage, top up ONLY the plates
        # genuinely missing (force=False — approved anchors are never
        # re-rendered). An "all" run already rendered them in the images
        # preflight, so this is a no-op there. Evolving environment phases
        # ride the same trigger: a phase plate is "missing" when its
        # 00_refs/env_<phase>.png is not on disk yet.
        if (manifest.locations or manifest.location_phases) and stage == "clips":
            missing_plates = [
                loc_id
                for loc_id in manifest.locations
                if comfy._find_environment_image(project_dir, loc_id) is None
            ]
            missing_phases = [
                phase_slug
                for phase_slug in manifest.location_phases
                if comfy._find_environment_image(project_dir, phase_slug) is None
            ]
            if missing_plates or missing_phases:
                summary["environments"] = _asset_rows(
                    comfy.render_environments(
                        project_dir,
                        manifest,
                        settings=settings,
                        client=client,
                        force=False,
                    )
                )
        if stage in ("all", "clips"):
            raw_clip_results = comfy.render_clips(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                scene=scene,
                force=force,
                hq=hq,
                upscale=upscale,
                use_vace=use_vace,
                video_backend=video_backend,
                candidates=candidates,
                candidates_scope=candidates_scope,
                h3_model=h3_model,
                sigma_shift_video=sigma_shift_video,
                sigma_shift_audio=sigma_shift_audio,
            )
            summary["clips"] = _asset_rows(raw_clip_results)
            if candidates > 1:
                # Best-of-N (mirrors the CLI): the winning candidate among N
                # is a HUMAN decision (review_candidates.html + pick_candidate),
                # so the automatic clip-QA below is skipped — it would audit N
                # candidates and "smart-retry" away the very variety the caller
                # asked for.
                summary["best_of_n"] = [
                    {
                        "label": "candidates",
                        "status": "skipped",
                        "detail": (
                            "clip auto-QA skipped — selecting the winning "
                            "candidate is a human decision; review "
                            "02_clips/review_candidates.html and swap winners "
                            "with pick_candidate"
                        ),
                    }
                ]
            # Clip-level auto-QA (mirrors the CLI): audit every rendered clip
            # with one VLM load (three frames per clip) and smart-retry the
            # failures once. Single-scene runs skip it, Best-of-N runs skip it
            # too, and so do runs that rendered nothing new: clips already
            # approved on disk are never re-audited (no VLM load).
            if (
                auto_clip_qa
                and scene is None
                and candidates <= 1
                and settings.vision_enabled
                and any(r.status == "rendered" for r in raw_clip_results)
            ):
                clip_verdicts, clip_retries = comfy.run_clip_qa(
                    project_dir,
                    manifest,
                    settings=settings,
                    no_unload=no_unload,
                    client=client,
                    hq=hq,
                    upscale=upscale,
                    use_vace=use_vace,
                    video_backend=video_backend,
                )
                summary["clip_qa_audit"] = [
                    {
                        "label": f"scene {verdict['scene_id']:02d}",
                        "status": "pass" if verdict["pass"] else "fail",
                        "detail": f"{verdict['defect']}: {verdict['reason']}",
                    }
                    for verdict in clip_verdicts
                ]
                summary["clip_qa_retry"] = _asset_rows(clip_retries)
    finally:
        client.close()
        # Bloque 4 follow-up: VRAM is freed even when rendering throws halfway
        # (previously an exception skipped free_comfyui and stranded VRAM).
        vram.free_comfyui(settings=settings)
    return summary


@server.tool()
def upscale_episode(
    project: str,
    scene: int | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> dict:
    """Neural RealESRGAN x2 upscale for rendered clips (optional stage).

    Disk-driven selection: scenes whose ``clip_path`` is on disk AND whose
    ``upscaled_clip_path`` is NOT get the x2 refine pass — the result lands
    in ``02_clips/scene_XX_hq.mp4``, ``upscaled_clip_path`` is stamped and
    the manifest is persisted after each scene. The assembly then prefers
    the upscaled clips over the native ones. ``force`` re-upscales every
    scene with a clip on disk; ``scene=N`` restricts processing to exactly
    that scene. Skipped with a detail when ``workflows/video_upscale_api.json``
    is not installed — a pure quality upgrade that NEVER blocks the pipeline.
    Requires ComfyUI to be running; frees Strata from VRAM first unless
    ``no_unload`` is set.
    """
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    if comfy.video_upscale_workflow_path() is None:
        return {
            "project_id": manifest.project_id,
            "upscaled": [],
            "detail": (
                "video upscale workflow not found "
                "(workflows/video_upscale_api.json)"
            ),
        }
    settings = get_settings()
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        results = comfy.upscale_clips(
            project_dir,
            manifest,
            settings=settings,
            client=client,
            scene=scene,
            force=force,
        )
    finally:
        client.close()
        # Same rule as render_episode/generate_foley: VRAM freed even on
        # halfway failure.
        vram.free_comfyui(settings=settings)
    return {
        "project_id": manifest.project_id,
        "upscaled": _asset_rows(results),
    }


@server.tool()
def pick_candidate(project: str, scene: int, candidate: int) -> dict:
    """Promote a Best-of-N candidate to the scene's active clip.

    The human half of ``render_episode(candidates=N>1)``: after a Best-of-N
    run the candidates park in ``02_clips/candidates/`` with a
    ``02_clips/review_candidates.html`` gallery — review them and swap the
    winner in here. ``scene``: 1-based scene id; ``candidate``: 1-based
    candidate number. The scene's old upscale is cleared; re-run
    ``assemble_episode``/``build_episode`` to rebuild the reel with the new
    clip. CPU-only (a file swap): no GPU, no VRAM handshake.
    """
    if scene < 1:
        raise ValueError("scene must be >= 1")
    if candidate < 1:
        raise ValueError("candidate must be >= 1")
    project_dir = _resolve_project_dir(project)
    promoted = comfy.pick_clip_candidate(project_dir, scene, candidate)
    manifest = load_manifest(project_dir)
    return {
        "project_id": manifest.project_id,
        "scene": scene,
        "candidate": candidate,
        "promoted_clip": str(promoted),
    }


@server.tool()
def render_continuum(
    project: str,
    model: str = "fasth3",
    seed: int | None = None,
    no_unload: bool = False,
) -> dict:
    """Render ONE long continuous reel via H3 Continuum EZ (timeline_json).

    The whole manifest becomes a single timeline: every scene is one shot,
    cast portraits/body sheets/environment plates share the nine-slot
    reference registry, and the H3 Continuum EZ engine renders the episode
    as one long streaming video with native stereo audio (no per-scene
    clips, no assembly of clip seams). ``model``: "fasth3" (VSA attention,
    8 steps, default) or "prism" (Sol-Attn attention) — only the UNet and
    the attention selection change. ``seed``: deterministic seed (default:
    random per run). Output: ``05_output/continuum.mp4`` plus a best-effort
    ``continuum_report.txt`` next to it. A missing cast portrait is a hard
    error. Requires ComfyUI and the continuum workflow JSON; frees Strata
    from VRAM first unless ``no_unload`` is set.
    """
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    if comfy.continuum_workflow_path() is None:
        return {
            "project_id": manifest.project_id,
            "continuum_path": None,
            "detail": f"continuum workflow not found (workflows/{comfy.CONTINUUM_WORKFLOW})",
        }
    settings = get_settings()
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        reel = comfy.render_continuum_reel(
            project_dir,
            manifest,
            settings,
            client,
            model=model,
            seed=seed,
        )
    finally:
        client.close()
        vram.free_comfyui(settings=settings)
    return {
        "project_id": manifest.project_id,
        "continuum_path": str(reel),
        "model": model,
        "seed": seed,
    }


@server.tool()
def cast_episode(
    project: str,
    force: bool = False,
    character: str | None = None,
    no_unload: bool = False,
    note: str | None = None,
    body_sheets: bool = False,
    no_reconcile: bool = False,
    rewrite_profiles: bool = False,
) -> dict:
    """Turn the project's 00_refs/ references into live-action portraits.

    Character-fidelity pipeline (the gorilla cast shipped because NOTHING
    ever fetched the official references): fetch missing web references for
    the cast first (ALL characters, or the single ``character`` when given;
    the series — or the title — as search context; existing references are never
    overwritten), reconcile the Director's casting sheets against them, and
    only then cast: for every character, the references in ``00_refs/`` —
    settei sheet, numbered multi-angle photos or a plain portrait — are cast
    into an ultra-photorealistic ``00_refs/<slug>_real.png`` via Qwen Edit.
    In v2v projects with an empty ``00_refs/`` the casting route crops each
    character from its own source frames, so keyframes get real portraits
    instead of hallucinated faces. ``force`` re-casts even when a portrait
    already exists. ``character`` narrows the cast to one character (display
    name or slug, matched against manifest.characters); ``note`` is a puntual
    casting note appended LAST to that character's casting prompt (strongest
    recency over the fidelity anchors) and requires ``character``;
    ``body_sheets`` also derives full-body turnaround sheets per character
    state. ``no_reconcile`` (default False) skips the VLM reconciliation of
    the casting sheets; reconcile is advisory by default (a contradicting
    sheet is reported but kept, only EMPTY sheets are filled) and
    ``rewrite_profiles`` (default False) restores the legacy overwrite
    behavior. Requires ComfyUI to be running; frees Strata from VRAM first
    unless ``no_unload`` is set and frees ComfyUI afterwards.
    """
    # A puntual casting note only makes sense narrowed to one character
    # (validated before the manifest loads, mirroring the CLI).
    if note is not None and not character:
        msg = "note requires character: a puntual casting note only makes sense for a single character"
        raise ValueError(msg)
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    settings = get_settings()
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    # Resolve the target against manifest.characters by slug (mirrors the
    # CLI: a display name or slug both work; an unknown character is an
    # error, never a silent no-op).
    targets = manifest.characters
    if character:
        target = slugify_name(character)
        targets = [c for c in targets if slugify_name(c) == target]
        if not targets:
            msg = (
                f"no character matching '{character}' in manifest.characters "
                f"(available: {', '.join(manifest.characters)})"
            )
            raise ValueError(msg)
    references: list[dict] = []
    if targets:
        # Fetch first, reconcile second, cast third — the order the
        # levi_vs_beast run proved necessary.
        references = _asset_rows(
            ensure_character_refs(
                targets,
                project_dir,
                context=manifest.anime_series or manifest.title,
                character_contexts=manifest.character_series or None,
            )
        )
        from studio.vision import reconcile_character_profiles

        # Re-casting ONE character only re-audits THAT character (the whole
        # cast would cost one VLM load per reference for nothing).
        # --no-reconcile skips the audit entirely.
        if not no_reconcile:
            reconcile_character_profiles(
                project_dir,
                manifest,
                settings=settings,
                no_unload=no_unload,
                rewrite_profiles=rewrite_profiles,
                characters=[character] if character else None,
            )
    client = comfy.default_client()
    try:
        results = comfy.cast_characters(
            project_dir,
            targets,
            settings=settings,
            client=client,
            force=force,
            character_profiles=manifest.character_profiles,
            note=note,
            with_body_sheets=body_sheets,
        )
        # Multi-state casting: derive the manifest's casting states from the
        # just-cast base portraits (same client, same VRAM session). When a
        # single character is targeted, only the states whose base matches
        # are derived (a state of ANOTHER character never re-casts).
        if manifest.character_states:
            state_specs = {
                slug: spec
                for slug, spec in manifest.character_states.items()
                if not character or spec.base == slugify_name(character)
            }
            if state_specs:
                results = [
                    *results,
                    *comfy.cast_character_states(
                        project_dir,
                        state_specs,
                        settings=settings,
                        client=client,
                        force=force,
                        with_body_sheets=body_sheets,
                    ),
                ]
    finally:
        client.close()
        # Same rule as render_episode/generate_foley: VRAM is freed even on
        # halfway failure.
        vram.free_comfyui(settings=settings)
    return {
        "project_id": manifest.project_id,
        "references": references,
        "casting": _asset_rows(results),
    }


@server.tool()
def previs_episode(
    project: str,
    apply_prompts: bool = True,
    force: bool = False,
) -> dict:
    """Build the FASE B 3D spatial pre-vis for a project (CPU-only, no GPU).

    Blocks every scene in a 3D world BEFORE any frame is rendered: the local
    LLM writes a staging plan (actor positions in world metres, props, camera
    rig) validated by Pydantic and aligned to the manifest scene ids; a pure
    NumPy pinhole engine rasterizes a depth map and a blocking diagram per
    scene into ``00_previs/``; a self-contained Three.js viewer lands at
    ``00_previs/viewer.html``; the asset paths are persisted on the manifest.
    Framing injection is IN-MEMORY at render time (the cached plan feeds the
    keyframe prompt), so scene ``image_prompt`` is never stamped anymore and
    ``apply_prompts`` is a vestigial no-op kept for backward compatibility.
    ``force`` re-renders existing assets. An unrepairable LLM plan falls back
    to deterministic default shots: the pre-vis never blocks the pipeline.
    """
    project_dir = _resolve_project_dir(project)
    plan = build_previs(project_dir, apply_prompts=apply_prompts, force=force)
    return {
        "scene_ids": [shot.scene_id for shot in plan.scenes],
        "viewer": str(project_dir / "00_previs" / "viewer.html"),
    }


@server.tool()
def audit_episode(
    project: str,
    no_unload: bool = False,
) -> dict:
    """Auto-QA: audit every keyframe of an episode with the local VLM.

    One VLM load reviews every ``01_images/scene_XX.png`` for four objective
    defects (stray person in an empty scene, extra person/body, doll or laser
    eyes on a normal face, burned-in bottom text). Failed scenes are marked
    ``image_status = "needs_redo"`` and the manifest is persisted; the next
    ``render_episode``/``studio build`` re-renders exactly those scenes with
    a targeted positive reinforcement and a fresh seed. Returns one verdict
    per audited keyframe: ``{"scene_id", "pass", "defect", "reason"}``.
    No-ops (``verdicts: []``) when vision is disabled or no keyframe exists.
    """
    from studio.vision import audit_keyframes  # lazy: VLM domain

    project_dir = _resolve_project_dir(project)
    settings = get_settings()
    manifest = load_manifest(project_dir)
    if not settings.vision_enabled:
        return {
            "project_id": manifest.project_id,
            "audited": 0,
            "failed": 0,
            "verdicts": [],
            "detail": "vision disabled (VISION_ENABLED=false): nothing to audit",
        }
    verdicts = audit_keyframes(
        project_dir, manifest, settings=settings, no_unload=no_unload
    )
    return {
        "project_id": manifest.project_id,
        "audited": len(verdicts),
        "failed": sum(1 for verdict in verdicts if not verdict["pass"]),
        "verdicts": verdicts,
        "detail": (
            "failed scenes marked needs_redo; render_episode/build smart-retries them"
            if any(not verdict["pass"] for verdict in verdicts)
            else "all audited keyframes passed"
        ),
    }


@server.tool()
def audit_clips_episode(
    project: str,
    no_unload: bool = False,
) -> dict:
    """Clip auto-QA: audit every rendered clip of an episode with the local VLM.

    One VLM load reviews every clip on disk through three frames extracted at
    20% / 55% / 85% of the clip's REAL duration, compared against the cast
    reference portraits, for five mid-clip defects (identity_drift,
    eye_artifact, wardrobe_morph, ghost_cut, physics_or_mouth_glitch). Failed
    clips are marked ``clip_status = "needs_redo"`` and the manifest is
    persisted; the next ``render_episode``/``studio build`` re-animates
    exactly those clips once with a fresh seed (aggressive eye/mouth motion
    clauses stripped for eye/physics defects). Returns one verdict per
    audited clip: ``{"scene_id", "pass", "defect", "reason"}``. This tool is
    a pure audit: it never re-renders anything itself. No-ops
    (``verdicts: []``) when vision is disabled or no clip exists.
    """
    from studio.vision import audit_clips  # lazy: VLM domain

    project_dir = _resolve_project_dir(project)
    settings = get_settings()
    manifest = load_manifest(project_dir)
    if not settings.vision_enabled:
        return {
            "project_id": manifest.project_id,
            "audited": 0,
            "failed": 0,
            "verdicts": [],
            "detail": "vision disabled (VISION_ENABLED=false): nothing to audit",
        }
    verdicts = audit_clips(
        project_dir, manifest, settings=settings, no_unload=no_unload
    )
    return {
        "project_id": manifest.project_id,
        "audited": len(verdicts),
        "failed": sum(1 for verdict in verdicts if not verdict["pass"]),
        "verdicts": verdicts,
        "detail": (
            "failed clips marked needs_redo; render_episode/build smart-retries them"
            if any(not verdict["pass"] for verdict in verdicts)
            else "all audited clips passed"
        ),
    }


@server.tool()
def supervise_episode(
    project: str,
    auto_fix: bool = True,
    use_gemini: bool | None = None,
    no_unload: bool = False,
) -> dict:
    """Hybrid visual supervisor: verify keyframes against cast identities + the script.

    Gemini (route B) supervises the episode through labeled contact sheets
    (keyframes ``S01..``, cast ``REF: <slug>``, optional source frames) when
    ``GEMINI_API_KEY`` is set; ANY API failure (429/503/quota/auth) or the
    missing key falls back to the local Qwen3-VL supervisor (route A), which
    compares ``[portrait_real, source_frame, keyframe]`` per scene. With
    ``auto_fix=True`` (default) mismatched scenes get their ``image_prompt``
    rewritten (color atmosphere preserved, seed cleared), are marked
    ``needs_redo`` and are re-rendered one by one: ComfyUI is health-checked
    first and its memory freed afterwards. ``use_gemini=False`` forces the
    local route, ``auto_fix=False`` is a pure inspection (no ComfyUI client,
    no VRAM handshake). Returns ``{"project_id", "backend", "issues",
    "fixed_scenes", "retried"}``; ``backend`` is ``gemini``, ``local_vlm``
    or ``skipped`` (no keyframes on disk / no backend available).
    """
    project_dir = _resolve_project_dir(project)
    settings = get_settings()
    manifest = load_manifest(project_dir)
    client = None
    if auto_fix:
        vram.check_comfyui_health(settings=settings)
        client = comfy.default_client()
    try:
        result = supervisor.supervise_keyframes(
            project_dir,
            manifest,
            settings=settings,
            auto_fix=auto_fix,
            use_gemini=use_gemini,
            no_unload=no_unload,
            client=client,
        )
    finally:
        # Same rule as render_episode: the client closes and VRAM is freed
        # even on halfway failure.
        if client is not None:
            client.close()
        if auto_fix:
            vram.free_comfyui(settings=settings)
    return {"project_id": manifest.project_id, **result}


@server.tool()
def generate_tts(
    project: str,
    scene: int | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> dict:
    """Render Qwen3-TTS narration for the episode's scenes (Bloque 3).

    Batch mode selects scenes whose ``audio_status`` is pending/needs_redo;
    ``force`` re-renders every scene; ``scene=N`` renders exactly scene N
    regardless of status. Scenes with empty ``narration_text`` are always
    skipped (pure SFX/visual scenes get silent audio at assembly). Each take
    lands in ``03_audio/scene_0X.wav`` (excessive silence trimmed, runaway
    loop takes retried) and the manifest is saved after every scene. On CUDA
    the VRAM handshake runs inside the model load (Strata unloaded unless
    ``no_unload``). h3_native episodes skip this stage entirely: the H3
    native audio track owns the dialogue. Returns every scene's
    ``audio_path``/``audio_status``.
    """
    project_dir = _resolve_project_dir(project)
    manifest = render_audio(
        project_dir,
        settings=get_settings(),
        scene=scene,
        force=force,
        no_unload=no_unload,
    )
    return {
        "project_id": manifest.project_id,
        "scenes": [
            {
                "scene_id": item.scene_id,
                "audio_path": item.audio_path,
                "audio_status": item.audio_status,
            }
            for item in manifest.scenes
        ],
    }


@server.tool()
def generate_subtitles(project: str, style: str | None = None) -> dict:
    """Align narration word-by-word into ``04_subtitles/captions.ass``.

    faster-whisper (CPU) aligns every narration word into karaoke blocks
    (hook overlay + 2-4 word blocks); scenes with ``subtitle_text`` set
    (Japanese reels) spread the translation inside the real speech window.
    ``style`` overrides ``manifest.subtitle_style``: "karaoke" (word-level
    highlight), "cinema" (one static line per scene, no whisper pass) or
    "none" (remove subtitles). Returns the captions path. CPU-only: no GPU,
    no VRAM handshake.
    """
    if style is not None and style not in SUBTITLE_STYLES:
        msg = f"style must be one of: {', '.join(SUBTITLE_STYLES)}"
        raise ValueError(msg)
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    captions = render_subtitles(project_dir, settings=get_settings(), style=style)
    return {
        "project_id": manifest.project_id,
        "captions_path": str(captions),
    }


@server.tool()
def generate_music(
    project: str,
    tags: str | None = None,
    lyrics: str | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> dict:
    """Render an original soundtrack bed with ACE-Step 1.5 through ComfyUI.

    ``tags``/``lyrics`` default to the manifest's ``music_mood``/``music_lyrics``
    ("[Instrumental]" renders a pure instrumental bed). The bed lands in
    ``03_audio/bgm.<ext>`` and ``manifest.music_path`` is updated. Returns
    ``music_path: null`` when the ACE-Step workflow JSON is not installed.
    """
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    if comfy.music_workflow_path() is None:
        return {
            "project_id": manifest.project_id,
            "music_path": None,
            "detail": "ACE-Step workflow not found (workflows/ace_step_music_api.json)",
        }
    settings = get_settings()
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        comfy.render_music(
            project_dir,
            tags=tags,
            lyrics=lyrics,
            force=force,
            settings=settings,
            client=client,
        )
    finally:
        client.close()
        # Same rule as render_episode: VRAM is freed even on halfway failure.
        vram.free_comfyui(settings=settings)
    manifest = load_manifest(project_dir)
    return {
        "project_id": manifest.project_id,
        "music_path": manifest.music_path,
    }


@server.tool()
def generate_foley(
    project: str,
    scene: int | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> dict:
    """Render per-clip MMAudio foley from each scene's ``sfx_cue`` (Bloque 6).

    Requires ComfyUI to be running and ``workflows/mmaudio_api.json`` to be
    installed; frees Strata from VRAM first unless ``no_unload`` is set. Each
    foley lands in ``03_audio/scene_0X_foley.<ext>`` and the manifest's
    ``foley_path``/``foley_status`` are updated. Returns ``foley: []`` when the
    MMAudio workflow JSON is not installed.
    """
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    if comfy.mmaudio_workflow_path() is None:
        return {
            "project_id": manifest.project_id,
            "foley": [],
            "detail": "MMAudio workflow not found (workflows/mmaudio_api.json)",
        }
    settings = get_settings()
    vram.check_comfyui_health(settings=settings)
    if not no_unload:
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        results = comfy.render_foley(
            project_dir,
            force=force,
            scene_ids=None if scene is None else [scene],
            settings=settings,
            client=client,
        )
    finally:
        client.close()
        # Same rule as render_episode/generate_music: VRAM is freed even on
        # halfway failure.
        vram.free_comfyui(settings=settings)
    return {
        "project_id": manifest.project_id,
        "foley": _asset_rows(results),
    }


@server.tool()
def assemble_episode(
    project: str,
    music: str | None = None,
    grade_preset: str | None = None,
    letterbox: bool | None = None,
    tiktok_frame: bool | None = None,
    no_music: bool = False,
    cinema_grade: bool = True,
    fast_nvenc: bool = False,
    native_audio_deharsh: bool = False,
) -> dict:
    """Assemble the draft reel ``05_output/draft.mp4`` with FFmpeg.

    Uses the clips, narration audio and karaoke subtitles on disk; ``music``
    optionally overrides the deterministic ``assets/music/`` selection.
    ``grade_preset`` ("none", "amber_epic", "cold_noir" or "blockbuster_vfx"),
    ``letterbox`` and ``tiktok_frame`` override the manifest's cinematic-look
    choices for this assembly (None keeps the manifest values).
    ``no_music=True`` skips the music branch entirely (no bed, no drone
    fallback — audio tracks only). ``cinema_grade=False`` skips the Bloque 6
    35mm grade (contrast/vignette/grain) before subtitles. ``fast_nvenc=True``
    encodes with h264_nvenc (GPU) instead of the default libx264 HQ CPU encode.
    ``native_audio_deharsh=True`` softens H3 native-audio harshness (sibilance
    and brittle highs) before the final loudnorm.
    """
    project_dir = _resolve_project_dir(project)
    music_path: Path | None = None
    if music is not None:
        music_path = Path(music)
        if not music_path.is_file():
            msg = f"music file not found: {music}"
            raise ValueError(msg)
    manifest = render_final(
        project_dir,
        settings=get_settings(),
        music=music_path,
        fast_nvenc=fast_nvenc,
        cinema_grade=cinema_grade,
        grade_preset=grade_preset,
        letterbox=letterbox,
        tiktok_frame=tiktok_frame,
        no_music=no_music,
        native_audio_deharsh=native_audio_deharsh,
    )
    return {
        "project_id": manifest.project_id,
        "final_video_path": manifest.final_video_path,
    }


@server.tool()
def build_episode(
    project: str,
    stage_all: bool = False,
    no_unload: bool = False,
    fast_nvenc: bool = False,
    hq: bool = False,
    upscale: bool | None = None,
    vace: bool = False,
    backend: str = "auto",
    candidates: int = 1,
    candidates_scope: str = "bookends",
    h3_model: str = "workflow",
    sigma_shift_video: float | None = None,
    sigma_shift_audio: float | None = None,
    upscale_clips: bool = False,
    dialogue_engine: str | None = None,
    foley_source: str = "auto",
    music: str | None = None,
    no_music: bool = False,
    native_audio_deharsh: bool = False,
    stop_after_images: bool = False,
    cinema_grade: bool = True,
    auto_qa: bool = True,
    auto_clip_qa: bool = True,
    supervise: bool = False,
    previs: bool = False,
    depth_mode: str = "lite",
) -> dict:
    """Run everything pending end-to-end (mirrors ``studio build``).

    Pipeline order: images -> tts -> clips -> [neural upscale] -> foley ->
    music -> subtitles -> assemble, reusing the single-stage tools so every
    stage keeps its own QA/supervisor behaviour. ``stage_all=True`` forces
    full re-processing of every scene (default: pending work only).
    ``dialogue_engine`` ("tts"/"h3_native", default: inherit the manifest):
    an explicit h3_native choice is persisted FIRST (every downstream stage
    reads manifest.dialogue_engine); h3_native skips TTS and the MMAudio
    foley pass — the H3 native audio track owns the full sound design.
    ``backend``: clip video backend ("auto" prefers MiniMax H3 when its
    workflows are installed, "wan" pins Wan 2.2/VACE, "minimax_h3" and
    "minimax_h3_ref2va" force the H3 routes). ``h3_model``: the Ref2VA
    checkpoint preset forwarded to the clips stage ("workflow" default;
    "prism"/"nvfp4"/"singularity" pin the validated checkpoint).
    ``foley_source``: "auto" runs
    MMAudio when installed and no H3 backend is active, "mmaudio" always
    runs it, "h3" never does. ``hq``/``upscale``/``vace``/``candidates``/
    ``candidates_scope``/``depth_mode``/``auto_qa``/``auto_clip_qa``/
    ``supervise`` behave exactly
    as in ``render_episode``. ``upscale_clips`` adds the optional neural
    RealESRGAN stage after the clips. ``music``/``no_music`` own the
    soundtrack (the ACE-Step stage is skipped when either is given).
    ``stop_after_images=True`` renders ONLY the keyframes and returns:
    review them with ``inspect_episode``, mark bad scenes needs_redo via
    ``update_scene``/``revise_scene``, then build again. ``fast_nvenc``/
    ``cinema_grade`` control the final assembly encode/grade.
    """
    if not 1 <= candidates <= 5:
        raise ValueError("candidates must be between 1 and 5")
    if candidates_scope not in ("bookends", "all"):
        raise ValueError("candidates_scope must be one of: bookends, all")
    if h3_model not in ("workflow", *comfy.REF2VA_MODELS):
        raise ValueError(
            "h3_model must be one of: workflow, prism, nvfp4, singularity"
        )
    if backend not in ("auto", "wan", "minimax_h3", "minimax_h3_ref2va"):
        msg = "backend must be one of: auto, wan, minimax_h3, minimax_h3_ref2va"
        raise ValueError(msg)
    if foley_source not in ("auto", "mmaudio", "h3"):
        msg = "foley_source must be one of: auto, mmaudio, h3"
        raise ValueError(msg)
    project_dir = _resolve_project_dir(project)
    manifest = load_manifest(project_dir)
    summary: dict[str, Any] = {"project_id": manifest.project_id}
    if dialogue_engine is None:
        # No explicit choice: inherit the engine persisted in the manifest
        # (h3_native reels stay native across rebuilds; tts is the default).
        dialogue_engine = manifest.dialogue_engine
    if dialogue_engine == "h3_native" and manifest.dialogue_engine != "h3_native":
        # Persist the engine choice FIRST: every downstream stage (clip
        # render, foley gate, assembly plan) reads manifest.dialogue_engine.
        manifest.dialogue_engine = "h3_native"
        comfy.persist_manifest(project_dir, manifest)
    if previs:
        summary["previs"] = previs_episode(project)
    summary["images"] = render_episode(
        project,
        stage="images",
        force=stage_all,
        no_unload=no_unload,
        hq=hq,
        use_vace=vace,
        video_backend=backend,
        auto_qa=auto_qa,
        supervise=supervise,
        depth_mode=depth_mode,
    )
    if stop_after_images:
        summary["stopped_after"] = "images"
        return summary
    # Cinema v5 exact TTS -> clip timing: the narration renders BEFORE the
    # clips so every clip route can size itself to the wav on disk. H3
    # native A/V mode skips TTS entirely (the dialogue is synthesized
    # inside the clip's native audio track).
    if dialogue_engine != "h3_native":
        summary["tts"] = generate_tts(project, force=stage_all, no_unload=no_unload)
    # MiniMax H3 renders each clip's NATIVE audio track on BOTH routes:
    # with either H3 backend active the MMAudio foley pass is redundant.
    # Exception: the explicit vace opt-in keeps the Wan VACE source-segment
    # route on v2v projects (clips carry no native audio there), so the
    # foley pass must still run.
    vace_route_active = False
    if vace:
        current = load_manifest(project_dir)
        vace_route_active = current.v2v_mode and comfy.vace_workflow_path() is not None
    h3_active = not vace_route_active and (
        backend in ("minimax_h3", "minimax_h3_ref2va")
        or (
            backend == "auto"
            and (
                comfy.minimax_h3_workflow_path() is not None
                or comfy.minimax_h3_ref2va_workflow_path() is not None
            )
        )
    )
    if dialogue_engine == "h3_native" and not h3_active:
        summary["warning"] = (
            "dialogue_engine=h3_native with no active H3 backend: clips will "
            "carry NO native audio (the Wan routes are silent) and the "
            "assembly will ride silent tracks. Install the H3 workflows or "
            "use backend=minimax_h3[_ref2va] (or plain tts mode)."
        )
    summary["clips"] = render_episode(
        project,
        stage="clips",
        force=stage_all,
        no_unload=no_unload,
        hq=hq,
        use_vace=vace,
        video_backend=backend,
        auto_clip_qa=auto_clip_qa,
        upscale=upscale,
        candidates=candidates,
        candidates_scope=candidates_scope,
        h3_model=h3_model,
        sigma_shift_video=sigma_shift_video,
        sigma_shift_audio=sigma_shift_audio,
    )
    if upscale_clips:
        if comfy.video_upscale_workflow_path() is None:
            summary["upscale_warning"] = (
                "upscale_clips requested but workflows/video_upscale_api.json "
                "is not installed - skipping the neural upscale stage"
            )
        else:
            summary["upscale"] = upscale_episode(
                project, force=stage_all, no_unload=no_unload
            )
    # Foley source selection: 'auto' keeps the historical behaviour (MMAudio
    # runs when installed AND no H3 backend is active); 'mmaudio' always
    # runs it; 'h3' never does. h3_native NEVER runs MMAudio: the native
    # track already owns dialogue + foley + ambience.
    run_foley = False
    if dialogue_engine == "h3_native":
        summary["foley"] = (
            "skipped: dialogue_engine=h3_native — the H3 native audio track "
            "owns the full sound design"
        )
    elif foley_source == "auto":
        run_foley = comfy.mmaudio_workflow_path() is not None and not h3_active
    elif foley_source == "mmaudio":
        run_foley = comfy.mmaudio_workflow_path() is not None
        if not run_foley:
            summary["foley_warning"] = (
                "foley_source=mmaudio requested but workflows/mmaudio_api.json "
                "is not installed - skipping the foley pass"
            )
    # foley_source == "h3": the H3 native audio is the foley source; the
    # MMAudio pass never runs.
    if run_foley:
        # foley_source=mmaudio over an H3-active build must OVERWRITE the
        # foley bed even without stage_all: the caller explicitly asked for
        # the MMAudio pass on a run that would otherwise skip it.
        summary["foley"] = generate_foley(
            project,
            force=stage_all or (foley_source == "mmaudio" and h3_active),
            no_unload=no_unload,
        )
    if music is not None or no_music:
        # An explicit music track or a clean-audio no_music build owns the
        # soundtrack: the ACE-Step render stage never runs.
        summary["music"] = "skipped: explicit music track or no_music"
    elif _music_pending(project_dir, stage_all=stage_all):
        summary["music"] = generate_music(project, force=stage_all, no_unload=no_unload)
    summary["subtitles"] = generate_subtitles(project)
    summary["assemble"] = assemble_episode(
        project,
        music=music,
        fast_nvenc=fast_nvenc,
        cinema_grade=cinema_grade,
        no_music=no_music,
        native_audio_deharsh=native_audio_deharsh,
    )
    return summary


def _resolve_video_arg(video: str | None) -> Path | None:
    """Resolve an upload ``video`` argument INSIDE ``projects/`` (traversal rejected)."""
    if video is None:
        return None
    root = get_settings().projects_dir.resolve()
    candidate = Path(video)
    if not candidate.is_absolute():
        candidate = root / candidate
    video_path = candidate.resolve()
    if not video_path.is_relative_to(root):
        msg = f"video must be inside {root}"
        raise ValueError(msg)
    return video_path


@server.tool()
def upload_draft(project: str, video: str | None = None) -> dict:
    """Upload the assembled draft to the user's TikTok inbox (draft mode).

    ``project``: project slug or path inside ``projects/``. ``video``: optional
    path to the .mp4 to upload (must resolve inside ``projects/``); defaults to
    the manifest's ``final_video_path`` or ``05_output/draft.mp4``. Requires
    ``studio auth-tiktok`` to have been run. The video lands in the TikTok
    inbox as a DRAFT — publishing stays a manual decision in the app.
    """
    project_dir = _resolve_project_dir(project)
    return tiktok.upload_draft(project_dir, _resolve_video_arg(video))


@server.tool()
def upload_youtube(
    project: str,
    video: str | None = None,
    privacy: str = "private",
    category_id: str = "1",
    publish_at: str | None = None,
) -> dict:
    """Upload the assembled reel to YouTube via the official Data API v3.

    ``project``: project slug or path inside ``projects/``. ``video``: optional
    path to the .mp4 to upload (must resolve inside ``projects/``); defaults to
    the manifest's ``final_video_path`` or ``05_output/draft.mp4``. ``privacy``:
    private | unlisted | public (``publish_at`` requires private). ``publish_at``:
    ISO 8601 schedule (e.g. ``2026-01-01T00:00:00Z``). ``category_id``: YouTube
    category (``1`` = Film & Animation). Requires ``studio auth-youtube``. The
    manifest's ``is_aigc`` flag is disclosed as the official
    ``containsSyntheticMedia`` status; vertical reels get the ``Shorts`` tag.
    """
    project_dir = _resolve_project_dir(project)
    return youtube.upload_video(
        project_dir,
        _resolve_video_arg(video),
        privacy=privacy,
        category_id=category_id,
        publish_at=publish_at,
    )


def main() -> None:
    """Run the MCP server over stdio (console script: ``studio-mcp``)."""
    server.run(transport="stdio")