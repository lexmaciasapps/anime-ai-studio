"""Typer + Rich CLI for the anime-ai-studio pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from studio import comfy, supervisor, tiktok, vram, youtube
from studio.assemble import find_project_music, render_final
from studio.config import get_settings
from studio.director import (
    DirectorError,
    generate_manifest,
    generate_v2v_manifest,
    revise_scenes,
    scaffold_project_dir,
)
from studio.gemini_director import (
    AI_STUDIO_PROMPT_URL,
    GeminiDirectorError,
    build_manual_plan_prompt,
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
from studio.schemas import AssetStatus, ProjectManifest, slug_from_idea, slugify_name
from studio.subtitles import render_subtitles
from studio.tts import render_audio
from studio.v2v import (
    SOURCE_SUBDIR,
    extract_planned_segments,
    fetch_source_video,
    segment_source_video,
)

app = typer.Typer(
    help="anime-ai-studio: local agentic pipeline for 9:16 dark-fantasy reels.",
    no_args_is_help=True,
)
console = Console()

_STATUS_STYLES: dict[str, str] = {
    "pending": "yellow",
    "rendered": "cyan",
    "approved": "green",
    "needs_redo": "red",
}

_RESULT_STYLES: dict[str, str] = {
    "cast": "green",
    "rendered": "green",
    "downloaded": "green",
    "skipped": "dim",
    "kept": "dim",
    "failed": "red",
}


def _load_manifest(project_dir: Path) -> ProjectManifest:
    """Load and validate ``manifest.json`` from a project directory."""
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.is_file():
        typer.echo(f"error: manifest not found: {manifest_path}", err=True)
        raise typer.Exit(code=1)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        typer.echo(f"error: manifest.json is not valid JSON: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        return ProjectManifest.model_validate(data)
    except ValidationError as exc:
        typer.echo("error: manifest.json does not match the ProjectManifest schema:", err=True)
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "<root>"
            typer.echo(f"  - {location}: {error['msg']}", err=True)
        raise typer.Exit(code=1) from exc


def _status_cell(status: AssetStatus, path: str | None, project_dir: Path) -> str:
    """Render one asset status cell, checking whether the referenced file exists."""
    style = _STATUS_STYLES.get(status, "white")
    label = f"[{style}]{status}[/{style}]"
    if path is None:
        return f"{label} [dim](no file)[/dim]"
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    presence = "[green]file OK[/green]" if candidate.is_file() else "[red]file MISSING[/red]"
    return f"{label} {presence}"


def _print_summary(manifest: ProjectManifest, project_dir: Path | None = None) -> None:
    total = sum(scene.duration_sec for scene in manifest.scenes)
    lines = [
        f"[bold]{escape(manifest.title)}[/bold] [dim]({escape(manifest.project_id)})[/dim]",
        (
            f"language: [green]{manifest.language}[/green]   "
            f"target: {manifest.target_duration_sec}s   real: {total:.1f}s   "
            f"{manifest.aspect_ratio} @ {manifest.fps}fps"
        ),
        f"hook: [yellow]{escape(manifest.hook_text_overlay)}[/yellow]",
        f"caption: {escape(manifest.caption)}",
        f"hashtags: {escape(' '.join(manifest.hashtags))}",
        f"music: {escape(manifest.music_mood)}",
        f"CTA: {escape(manifest.cta_comment_question)}",
        f"aigc: {manifest.is_aigc}",
    ]
    if project_dir is not None:
        lines.append(f"dir: {project_dir}")
    console.print(Panel("\n".join(lines), title="manifest", expand=False))


def _print_scenes_table(manifest: ProjectManifest) -> None:
    table = Table(title="scenes")
    table.add_column("#", justify="right")
    table.add_column("dur (s)", justify="right")
    table.add_column("camera")
    table.add_column("sfx", max_width=36)
    table.add_column("narration", max_width=44)
    for scene in manifest.scenes:
        narration = (
            escape(scene.narration_text)
            if scene.narration_text
            else "[dim](pure visual/SFX)[/dim]"
        )
        table.add_row(
            str(scene.scene_id),
            f"{scene.duration_sec:.1f}",
            scene.camera_movement,
            escape(scene.sfx_cue),
            narration,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Shared cinematic-look CLI options (new / from-video / plan-prompt)
# ---------------------------------------------------------------------------

GradePresetOpt = Annotated[
    str,
    typer.Option(
        "--grade",
        help=(
            "Cinematic color-grade preset stamped into the manifest: 'none' "
            "(plain, default), 'amber_epic' (warm golden epic), 'cold_noir' "
            "(cool desaturated noir) or 'blockbuster_vfx' (punchy VFX "
            "contrast + sharpening, zero grain/vignette). Applied at "
            "assembly."
        ),
    ),
]
SubtitleStyleOpt = Annotated[
    str,
    typer.Option(
        "--subtitle-style",
        help=(
            "Subtitle style: 'karaoke' (word-level highlight, default), "
            "'cinema' (one static line per scene, no hook) or 'none'."
        ),
    ),
]
ShowHookOpt = Annotated[
    bool,
    typer.Option(
        "--hook/--no-hook",
        help="Burn the hook_text_overlay into the karaoke subtitles (default on).",
    ),
]
LetterboxOpt = Annotated[
    bool,
    typer.Option(
        "--letterbox/--no-letterbox",
        help="Cinematic letterbox bars: 2.39:1 (16:9) / 9:16 (9:16) inner frame (default off).",
    ),
]
TiktokFrameOpt = Annotated[
    bool,
    typer.Option(
        "--tiktok-frame/--no-tiktok-frame",
        help=(
            "Widescreen-in-vertical TikTok format: the reel renders at native "
            "16:9 and assembly pads 1080x608 content into a 1080x1920 portrait "
            "canvas (zero crop; default off)."
        ),
    ),
]
ColorAtmosphereOpt = Annotated[
    str,
    typer.Option(
        "--color-atmosphere",
        help=(
            "Global color-atmosphere clause (e.g. 'warm amber sunset haze, deep "
            "teal shadows') stamped into every scene image_prompt at generation."
        ),
    ),
]
StyleBibleOpt = Annotated[
    str,
    typer.Option(
        "--style-bible",
        help=(
            "Numeric style bible: a bundled name (e.g. 'dark_anime_35mm') or a "
            "markdown file path. Its QUANTITATIVE cinematography rules ride the "
            "Director prompt and the bible that produced the reel is stamped on "
            "the manifest."
        ),
    ),
]


@app.command()
def new(
    idea: Annotated[str, typer.Option("--idea", help="Creative idea for the reel.")],
    lang: Annotated[
        Literal["en", "es", "ja"],
        typer.Option(
            "--lang",
            help=(
                "Reel language for narration, caption, hook and CTA ('ja' = Japanese "
                "narration with subtitle_text per scene; pick the subtitle language "
                "with --subtitle-lang)."
            ),
        ),
    ] = "en",
    duration: Annotated[
        int,
        typer.Option("--duration", min=15, max=95, help="Target duration in seconds (15-95)."),
    ] = 30,
    slug: Annotated[
        str | None,
        typer.Option("--slug", help="Optional project slug ([a-z0-9_]+)."),
    ] = None,
    style: Annotated[
        Literal["story", "trailer"],
        typer.Option(
            "--style",
            help=(
                "Director style mode: 'story' (default narrated reel) or 'trailer' "
                "(35mm action-driven cuts with sparse iconic dialogue)."
            ),
        ),
    ] = "story",
    dialogue_engine: Annotated[
        Literal["tts", "h3_native"],
        typer.Option(
            "--dialogue-engine",
            metavar="ENGINE",
            help=(
                "Audio pipeline: 'tts' (default — Qwen3-TTS narration + per-scene "
                "foley/music beds) or 'h3_native' (MiniMax H3 Ref2VA renders each "
                "scene as ONE native multi-shot A/V block with native dialogue; "
                "the Director writes 2-3 multi-shot scenes of 5-15 s each)."
            ),
        ),
    ] = "tts",
    aspect: Annotated[
        Literal["9:16", "16:9"],
        typer.Option(
            "--aspect",
            help="Reel aspect ratio: '9:16' vertical (default) or '16:9' widescreen.",
        ),
    ] = "9:16",
    subtitle_lang: Annotated[
        Literal["en", "es"] | None,
        typer.Option(
            "--subtitle-lang",
            help=(
                "Subtitle language for 'ja' reels: 'en' or 'es' (all audience-facing "
                "text in that language). Ignored for en/es reels."
            ),
        ),
    ] = None,
    no_think: Annotated[
        bool,
        typer.Option(
            "--no-think",
            help="Disable Qwen4 thinking mode (faster JSON-only replies).",
        ),
    ] = False,
    grade_preset: GradePresetOpt = "none",
    subtitle_style: SubtitleStyleOpt = "karaoke",
    show_hook: ShowHookOpt = True,
    letterbox: LetterboxOpt = False,
    tiktok_frame: TiktokFrameOpt = False,
    color_atmosphere: ColorAtmosphereOpt = "",
    style_bible: StyleBibleOpt = "",
    refs_dir: Annotated[
        Path | None,
        typer.Option(
            "--refs-dir",
            help=(
                "Directory of casting reference images (00_refs style: <slug>, "
                "<slug>_1..3, <slug>_settei, env_<slug>). When VISION_ENABLED, "
                "the local VLM describes each image once and the Director "
                "receives them as CHARACTER VISUAL GROUND TRUTH (traits never "
                "contradicted from anime memory). Fail-open: a VLM error "
                "continues without hints."
            ),
        ),
    ] = None,
) -> None:
    """Generate a new episode project with the Director agent."""
    settings = get_settings()
    if tiktok_frame:
        # Cinema v7: the widescreen-in-vertical format is produced at native
        # 16:9; assembly pads the 1080x608 content into the 1080x1920 canvas.
        aspect = "16:9"
    console.print(
        Panel(
            f"LLM: [bold]{escape(settings.llm_model)}[/bold] @ {escape(settings.llm_base_url)}\n"
            f"Idea: {escape(idea)}",
            title="studio new",
            expand=False,
        )
    )
    reference_hints: dict[str, str] | None = None
    if refs_dir is not None:
        if settings.vision_enabled:
            from studio.vision import describe_reference_images

            try:
                reference_hints = describe_reference_images(refs_dir) or None
            except Exception as exc:  # noqa: BLE001 -- fail-open VLM boundary
                # Fail-open: a VLM error must never block generation — the
                # Director simply runs without the reference ground truth.
                console.print(
                    f"[yellow]Warning: VLM reference hints failed "
                    f"({escape(str(exc))}); continuing without them.[/yellow]"
                )
            else:
                if reference_hints:
                    console.print(
                        f"[green]VLM reference hints:[/green] "
                        f"{len(reference_hints)} image(s) described from "
                        f"{escape(str(refs_dir))}"
                    )
        else:
            console.print(
                "[yellow]Warning: --refs-dir ignored "
                "(VISION_ENABLED=false).[/yellow]"
            )
    try:
        manifest = generate_manifest(
            idea,
            language=lang,
            duration=duration,
            slug=slug,
            thinking=None if not no_think else False,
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
    except DirectorError as exc:
        console.print(f"[red]Director failed:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc

    try:
        project_dir = scaffold_project_dir(settings.projects_dir, manifest)
    except FileExistsError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    _print_summary(manifest, project_dir)
    _print_scenes_table(manifest)
    console.print(f"[green]Project created:[/green] {project_dir}")


@app.command()
def from_video(
    source: Annotated[
        str,
        typer.Argument(help="Source video: local file path or http(s) URL (yt-dlp)."),
    ],
    idea: Annotated[
        str,
        typer.Option(
            "--idea",
            help=(
                "Creative idea for the live-action adaptation. Optional when "
                "GEMINI_API_KEY is set: the Gemini director infers idea, section "
                "and scenes from the video itself. Required on the local route."
            ),
        ),
    ] = "",
    slug: Annotated[
        str | None,
        typer.Option("--slug", help="Optional project slug ([a-z0-9_]+)."),
    ] = None,
    start: Annotated[
        str | None,
        typer.Option(
            "--start",
            help="Source section start (e.g. '00:01:30' or seconds; URLs only).",
        ),
    ] = None,
    end: Annotated[
        str | None,
        typer.Option(
            "--end",
            help="Source section end (e.g. '00:02:00' or seconds; URLs only).",
        ),
    ] = None,
    lang: Annotated[
        Literal["en", "es", "ja"],
        typer.Option(
            "--lang",
            help="Narration language for the adaptation (default 'ja').",
        ),
    ] = "ja",
    subtitle_lang: Annotated[
        Literal["en", "es"] | None,
        typer.Option(
            "--subtitle-lang",
            help=(
                "Subtitle language for 'ja' reels: 'en' or 'es' (all audience-facing "
                "text in that language). Ignored for en/es reels."
            ),
        ),
    ] = None,
    aspect: Annotated[
        Literal["9:16", "16:9"],
        typer.Option(
            "--aspect",
            help="Reel aspect ratio: '9:16' vertical (default) or '16:9' widescreen.",
        ),
    ] = "9:16",
    style: Annotated[
        Literal["story", "trailer"],
        typer.Option(
            "--style",
            help=(
                "Director style mode: 'story' (default narrated reel) or 'trailer' "
                "(35mm action-driven cuts with sparse iconic dialogue)."
            ),
        ),
    ] = "story",
    no_think: Annotated[
        bool,
        typer.Option(
            "--no-think",
            help="Disable Qwen4 thinking mode (faster JSON-only replies).",
        ),
    ] = False,
    no_vision: Annotated[
        bool,
        typer.Option(
            "--no-vision",
            help=(
                "Skip the Bloque 8 VLM frame analysis: segments get no "
                "visual_hint and the Director casts from the idea alone."
            ),
        ),
    ] = False,
    forensic_vision: Annotated[
        bool,
        typer.Option(
            "--forensic-vision",
            help=(
                "Enable the Bloque B forensic world-state pass: three "
                "uncropped frames per segment (15%/50%/85%) go through one "
                "VLM load and answer a strict-JSON world contract "
                "(forensic_hint), folded into visual_hint so the Director "
                "casts from real spatial facts. Off by default; requires "
                "vision (no effect with --no-vision or VISION_ENABLED=false)."
            ),
        ),
    ] = False,
    strict_v2v: Annotated[
        bool,
        typer.Option(
            "--strict-v2v",
            help=(
                "Pin the Bloque 7 frame-first chain (v2v_mode=True): keyframes "
                "transform the source frames directly. Default is the "
                "Live-Action Actor-First route: the Director casts live-action "
                "actors from the character_profiles sheets and every keyframe "
                "uses those portraits as picture 1/2/3."
            ),
        ),
    ] = False,
    max_scenes: Annotated[
        int,
        typer.Option(
            "--max-scenes",
            help="Maximum number of scenes/segments to cut from the source (default 18).",
        ),
    ] = 18,
    script: Annotated[
        str | None,
        typer.Option(
            "--script",
            help=(
                "Exact narration/script lines (one per line, in scene order). "
                "The Director uses ONLY these lines verbatim (phoneticized ja "
                "when --lang ja) instead of inventing dialogue from the Whisper "
                "transcript hints."
            ),
        ),
    ] = None,
    local_director: Annotated[
        bool,
        typer.Option(
            "--local-director",
            help=(
                "Force the 100% local pipeline (ffmpeg + whisper + VLM + Qwen4 "
                "Director) even when GEMINI_API_KEY is set."
            ),
        ),
    ] = False,
    plan_json: Annotated[
        Path | None,
        typer.Option(
            "--plan-json",
            help=(
                "Bring-Your-Own-Plan: load a pre-built GeminiVideoPlan JSON from "
                "this file (build one with `studio plan-prompt` pasted into Google "
                "AI Studio web). Skips the Gemini API call and the local Director "
                "entirely — no GEMINI_API_KEY and no --idea needed."
            ),
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    dialogue_engine: Annotated[
        Literal["tts", "h3_native"],
        typer.Option(
            "--dialogue-engine",
            metavar="ENGINE",
            help=(
                "Audio pipeline: 'tts' synthesizes narration with Qwen3-TTS "
                "over the clips; 'h3_native' lets MiniMax H3 synthesize the "
                "dialogue inside each clip's native A/V pass (Gemini plan "
                "route only — the local Director route stays on 'tts')."
            ),
        ),
    ] = "tts",
    grade_preset: GradePresetOpt = "none",
    subtitle_style: SubtitleStyleOpt = "karaoke",
    show_hook: ShowHookOpt = True,
    letterbox: LetterboxOpt = False,
    tiktok_frame: TiktokFrameOpt = False,
    color_atmosphere: ColorAtmosphereOpt = "",
    style_bible: StyleBibleOpt = "",
) -> None:
    """Adapt an existing video into a new episode (Bloque 7: Wan VACE v2v).

    With ``GEMINI_API_KEY`` set (the default route), the multimodal Gemini
    director watches the FULL video (image + audio): it infers the most epic
    65-88s section when no ``--start``/``--end`` is given, picks the iconic
    scenes and their sharpest frames, listens to the real dialogue and writes
    the whole plan; only that section is then downloaded with yt-dlp and cut
    locally. Pass ``--local-director`` (or leave the key empty) for the local
    pipeline: fetch the source into ``00_source/`` (local copy or yt-dlp),
    segment it into clean 16 fps clips with scene-cut detection and whisper
    transcript hints, describe every representative frame with the local VLM
    (Bloque 8 "Ojos del Director"; ``--no-vision`` skips that pass) and run
    the v2v Director (one scene per segment, ``visual_hint`` stamped as ground
    truth). Renders then go through the normal stages: ``studio cast`` ->
    ``studio render`` (Qwen Edit keyframes + Wan VACE clips).
    """
    settings = get_settings()
    if tiktok_frame:
        # Cinema v7: the widescreen-in-vertical format is produced at native
        # 16:9; assembly pads the 1080x608 content into the 1080x1920 canvas.
        aspect = "16:9"
    plan = None
    if plan_json is not None:
        # Bring-Your-Own-Plan: the plan was produced by hand (AI Studio web via
        # `studio plan-prompt`); no Gemini API call, no local Director, no
        # GEMINI_API_KEY and no --idea required.
        try:
            plan = load_plan_from_json(plan_json)
        except GeminiDirectorError as exc:
            console.print(f"[red]--plan-json failed:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
        use_gemini = False
    else:
        use_gemini = bool((settings.gemini_api_key or "").strip()) and not local_director
        if not use_gemini and not idea.strip():
            console.print(
                "[red]--idea is required on the local Director route[/red] — the local "
                "pipeline needs a creative brief. Set GEMINI_API_KEY in .env for the "
                "video-native Gemini director (it infers the idea, the section and "
                "the scenes from the video itself), or pass --idea."
            )
            raise typer.Exit(code=1)

    if plan is not None:
        route_label = f"Bring-Your-Own-Plan ({escape(str(plan_json))})"
    elif use_gemini:
        route_label = f"Gemini multimodal director ({escape(settings.gemini_model)})"
    else:
        route_label = (
            f"Local Director {escape(settings.llm_model)} @ {escape(settings.llm_base_url)}"
        )
    if idea.strip():
        idea_line = escape(idea)
    elif plan is not None:
        idea_line = "(plan loaded from --plan-json)"
    else:
        idea_line = "(inferred by Gemini from the video)"
    console.print(
        Panel(
            f"Route: [bold]{route_label}[/bold]\n"
            f"Source: {escape(source)}\n"
            f"Idea: {idea_line}",
            title="studio from-video",
            expand=False,
        )
    )

    # Early folder-collision check when the slug is already known (avoid a
    # wasted Gemini call); re-checked below once the plan may propose the slug.
    if slug or idea.strip():
        early_dir = settings.projects_dir / (slug or slug_from_idea(idea))
        if (early_dir / "manifest.json").exists():
            console.print(
                f"[red]Project already exists: {early_dir}[/red] — pick another --slug"
            )
            raise typer.Exit(code=1)

    if use_gemini:
        try:
            with console.status(
                "Gemini watching the source video (image + audio analysis)..."
            ):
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
                console.print(
                    f"[red]Gemini director failed:[/red] {escape(str(exc))}"
                )
                raise typer.Exit(code=1) from exc
            # Quota/capacity (429/503): fall back to Bring-Your-Own-Plan.
            # NOTHING was created yet (the project folder is made below), so
            # write the full manual prompt and exit 2 without a trace.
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
            console.print(
                Panel(
                    f"[yellow]Gemini hit its quota/capacity limit — switching to the "
                    f"bring-your-own-plan (BYOP) route.[/yellow]\n\n"
                    f"A ready-to-paste director prompt was written to:\n"
                    f"  [bold]{prompt_path}[/bold]\n\n"
                    f"1. Open {AI_STUDIO_PROMPT_URL} and attach the source video.\n"
                    f"2. Paste the prompt file contents and send.\n"
                    f"3. Save the returned JSON as "
                    f"[bold]{escape(fallback_slug)}_plan.json[/bold] and run:\n"
                    f"  [bold]uv run studio from-video {escape(source)} "
                    f"--plan-json {escape(fallback_slug)}_plan.json[/bold]",
                    title="Gemini quota — manual plan fallback",
                    expand=False,
                )
            )
            raise typer.Exit(code=2) from exc

    # The plan may propose the slug (no --slug and no --idea): folder slug
    # wins over the LLM suggestion, same as every other route.
    project_slug = (
        slug or (slugify_name(plan.project_id) if plan else "") or slug_from_idea(idea)
    )
    project_dir = settings.projects_dir / project_slug
    if (project_dir / "manifest.json").exists():
        console.print(
            f"[red]Project already exists: {project_dir}[/red] — pick another --slug"
        )
        raise typer.Exit(code=1)
    # The source dir exists before the Director runs: fetch/segment write into
    # it, and scaffold_project_dir completes the project afterwards.
    (project_dir / SOURCE_SUBDIR).mkdir(parents=True, exist_ok=True)
    is_url = source.strip().lower().startswith(("http://", "https://"))
    try:
        if plan is not None:
            if is_url:
                # Gemini streamed the FULL video; download ONLY the planned
                # section (the user's window wins when given).
                fetch_start = start or plan.section_start
                fetch_end = end or plan.section_end
                section_start_sec = timestamp_to_sec(start or plan.section_start)
            else:
                # Local file: the copy on disk IS the whole file, so the
                # plan's timestamps are already clip-relative.
                fetch_start = fetch_end = None
                section_start_sec = 0.0
            with console.status("fetching source video (planned section only)..."):
                fetch_source_video(project_dir, source, start=fetch_start, end=fetch_end)
            with console.status("cutting Gemini-planned segments (ffmpeg)..."):
                seg_overrides: dict[str, float] = {}
                if dialogue_engine == "h3_native":
                    # MiniMax H3 native multi-shot blocks run up to 15 s;
                    # the Wan VACE 5 s planned-window trim would gut them.
                    seg_overrides["max_seg_sec"] = comfy.H3_MAX_CLIP_SEC
                segments = extract_planned_segments(
                    project_dir,
                    plan.scenes,
                    section_start_sec=section_start_sec,
                    aspect_ratio=aspect,
                    **seg_overrides,
                )
        else:
            with console.status("fetching source video..."):
                fetch_source_video(project_dir, source, start=start, end=end)
            with console.status("segmenting source video (ffmpeg + faster-whisper)..."):
                segments = segment_source_video(
                    project_dir,
                    aspect_ratio=aspect,
                    describe_visuals=not no_vision,
                    max_segments=max_scenes,
                    vision_context=idea,
                    # --no-vision skips EVERY VLM pass, forensic included:
                    # the flag is an opt-in on top of the vision route.
                    forensic_vision=forensic_vision and not no_vision,
                )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        console.print(f"[red]from-video failed:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]{len(segments)} source segments ready.[/green]")
    if plan is not None:
        try:
            manifest = plan_to_manifest(
                plan,
                segments,
                project_slug=project_slug,
                language=lang,
                aspect_ratio=aspect,
                style_mode=style,
                subtitle_language=subtitle_lang,
                source_video_path=f"{SOURCE_SUBDIR}/source.mp4",
                # Live-Action Actor-First default; --strict-v2v opts into the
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
        except ValueError as exc:  # pydantic ValidationError is a ValueError
            console.print(
                f"[red]Gemini manifest stamping failed:[/red] {escape(str(exc))}"
            )
            raise typer.Exit(code=1) from exc
    else:
        if dialogue_engine == "h3_native":
            console.print(
                "[yellow]--dialogue-engine h3_native needs the Gemini plan "
                "route; the local Director route renders with the 'tts' "
                "engine.[/yellow]"
            )
        try:
            manifest = generate_v2v_manifest(
                idea,
                segments,
                language=lang,
                slug=project_slug,
                source_video_path=f"{SOURCE_SUBDIR}/source.mp4",
                thinking=None if not no_think else False,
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
        except DirectorError as exc:
            console.print(f"[red]Director failed:[/red] {escape(str(exc))}")
            raise typer.Exit(code=1) from exc
    # The project folder was pre-created for the source assets, so the slug is
    # forced (the LLM only saw it as a suggestion).
    manifest.project_id = project_slug
    manifest = ProjectManifest.model_validate(manifest.model_dump(mode="json"))
    project_dir = scaffold_project_dir(settings.projects_dir, manifest)
    _print_summary(manifest, project_dir)
    _print_scenes_table(manifest)
    console.print(f"[green]Project created:[/green] {project_dir}")


@app.command("plan-prompt")
def plan_prompt(
    idea: Annotated[
        str,
        typer.Option("--idea", help="Creative brief for the adaptation (optional)."),
    ] = "",
    lang: Annotated[
        Literal["en", "es", "ja"],
        typer.Option("--lang", help="Narration language of the reel."),
    ] = "ja",
    subtitle_lang: Annotated[
        Literal["en", "es"] | None,
        typer.Option("--subtitle-lang", help="Subtitle language for 'ja' reels."),
    ] = "es",
    style: Annotated[
        Literal["story", "trailer"],
        typer.Option("--style", help="Creative style mode."),
    ] = "trailer",
    aspect: Annotated[
        Literal["9:16", "16:9"],
        typer.Option("--aspect", help="Output aspect ratio."),
    ] = "9:16",
    max_scenes: Annotated[
        int,
        typer.Option("--max-scenes", help="Maximum number of scenes to plan."),
    ] = 18,
    start: Annotated[
        str | None,
        typer.Option("--start", help="Optional source window start (video time)."),
    ] = None,
    end: Annotated[
        str | None,
        typer.Option("--end", help="Optional source window end (video time)."),
    ] = None,
    script: Annotated[
        str | None,
        typer.Option("--script", help="Exact narration lines (one per scene)."),
    ] = None,
    local_file: Annotated[
        bool,
        typer.Option(
            "--local-file",
            help="The source is a local file (timestamps are clip-relative), not a URL.",
        ),
    ] = False,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="Save the prompt to this UTF-8 file instead of stdout."
        ),
    ] = None,
    color_atmosphere: ColorAtmosphereOpt = "",
    style_bible: StyleBibleOpt = "",
) -> None:
    """Print (or save) a copy-paste prompt for Google AI Studio web (BYO-Plan).

    Builds the full director prompt — system rules, your brief and the exact
    GeminiVideoPlan JSON schema — so pasting your video plus this prompt into
    AI Studio yields a plan that ``studio from-video --plan-json`` loads with
    zero API quota. The cinematic-look flags (``--grade``, ``--subtitle-style``,
    ``--hook/--no-hook``, ``--letterbox``) are NOT plan fields: pass them to
    ``studio from-video --plan-json`` so they get stamped onto the manifest.
    """
    prompt = build_manual_plan_prompt(
        idea=idea,
        language=lang,
        subtitle_language=subtitle_lang,
        style_mode=style,
        aspect_ratio=aspect,
        max_scenes=max_scenes,
        start=start,
        end=end,
        script=script,
        is_url=not local_file,
        color_atmosphere=color_atmosphere,
        style_bible=style_bible or None,
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(prompt, encoding="utf-8")
        console.print(f"[green]Plan prompt saved to {out}[/green]")
    else:
        typer.echo(prompt)


@app.command()
def validate(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help=(
                "Exit 1 when the anti-hallucination linter reports any "
                "error-severity issue (warnings never fail the run)."
            ),
        ),
    ] = False,
) -> None:
    """Validate a project's manifest.json against the ProjectManifest schema.

    Also runs the deterministic anti-hallucination linter
    (:func:`studio.linter.lint_manifest`): profile contradictions, I2V
    motion poisons, off-canon combat attacks and unclosed subtitle signs are
    printed in a Rich table. ``--strict`` turns error-severity findings into
    exit code 1 (CI gate); without it the run still exits 0 and only reports.
    """
    manifest = _load_manifest(project_dir)
    total = sum(scene.duration_sec for scene in manifest.scenes)
    console.print(f"[green]OK[/green] {escape(manifest.project_id)}: manifest is valid")
    console.print(f"  title: {escape(manifest.title)}")
    console.print(f"  scenes: {len(manifest.scenes)}")
    console.print(f"  total duration: {total:.1f}s (target {manifest.target_duration_sec}s)")
    issues = lint_manifest(manifest)
    if not issues:
        console.print("[green]Lint: no anti-hallucination issues.[/green]")
        return
    table = Table(title="Anti-hallucination lint")
    table.add_column("scene")
    table.add_column("severity")
    table.add_column("code")
    table.add_column("message", max_width=80)
    errors = 0
    for issue in issues:
        if issue.severity == "error":
            errors += 1
            style = "red"
        else:
            style = "yellow"
        table.add_row(
            f"scene {issue.scene_id:02d}" if issue.scene_id is not None else "(manifest)",
            f"[{style}]{issue.severity}[/{style}]",
            issue.code,
            escape(issue.message),
        )
    console.print(table)
    console.print(
        f"[yellow]{errors} error(s), {len(issues) - errors} warning(s).[/yellow]"
        + (" [red]--strict: failing.[/red]" if strict and errors else "")
    )
    if strict and errors:
        raise typer.Exit(code=1)


@app.command()
def inspect(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
) -> None:
    """Show project summary, real duration, per-asset status and file presence."""
    manifest = _load_manifest(project_dir)
    _print_summary(manifest, project_dir)

    table = Table(title=f"asset status - {manifest.project_id}")
    table.add_column("scene", justify="right")
    table.add_column("dur (s)", justify="right")
    table.add_column("image")
    table.add_column("clip")
    table.add_column("audio")
    for scene in manifest.scenes:
        table.add_row(
            str(scene.scene_id),
            f"{scene.duration_sec:.1f}",
            _status_cell(scene.image_status, scene.image_path, project_dir),
            _status_cell(scene.clip_status, scene.clip_path, project_dir),
            _status_cell(scene.audio_status, scene.audio_path, project_dir),
        )
    console.print(table)


def _print_results(title: str, rows: list[tuple[str, str, str]]) -> int:
    """Print one result table; returns the number of failed rows."""
    table = Table(title=title)
    table.add_column("item")
    table.add_column("status")
    table.add_column("detail", max_width=64)
    failures = 0
    for label, status, detail in rows:
        style = _RESULT_STYLES.get(status, "white")
        if status == "failed":
            failures += 1
        table.add_row(label, f"[{style}]{status}[/{style}]", escape(detail))
    console.print(table)
    return failures


def _comfy_preflight(settings) -> None:
    """Fail fast with an actionable message when ComfyUI is not running."""
    try:
        vram.check_comfyui_health(settings=settings)
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc


def _result_rows(results, label_of) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for result in results:
        detail = result.detail or (str(result.path) if result.path else "")
        rows.append((label_of(result), result.status, detail))
    return rows


def _print_reconcile_summary(report: dict) -> None:
    """adult_gon_vs_meruem v2 fix 4b: reconcile failures were invisible — an
    unparseable VLM answer passed silently as OK and the wrong sheet reached
    the portrait prompt. Print ONE line per reconciled character:
    parse_error / corrected / discrepancy (advisory) / OK (precedence)
    + observed traits when present. "corrected" is printed ONLY for a real
    rewrite (``profile_rewritten=true``): since the advisory default, a
    reported discrepancy usually keeps the existing sheet, and the CLI must
    never claim a correction that never happened (mahoraga_casting fix).
    """
    for slug, row in report.items():
        if row.get("parse_error") == "true":
            status = "[red]parse_error[/red]"
        elif row.get("discrepancy") == "true" and row.get("profile_rewritten") == "true":
            status = "[yellow]corrected[/yellow]"
        elif row.get("discrepancy") == "true":
            status = "[yellow]discrepancy (advisory, profile kept)[/yellow]"
        else:
            status = "[green]OK[/green]"
        line = f"Reconcile {slug}: {status}"
        traits = str(row.get("observed_traits", "")).strip()
        if traits:
            line += f" — traits: {escape(traits)}"
        console.print(line)


@app.command()
def refs(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
) -> None:
    """Fetch anime references into 00_refs/ (Safebooru settei, Jikan pictures, then AniList/Jikan)."""
    manifest = _load_manifest(project_dir)
    if not manifest.characters:
        console.print("[yellow]manifest.characters is empty - nothing to fetch.[/yellow]")
        raise typer.Exit(code=0)
    console.print(
        f"Fetching anime references for {len(manifest.characters)} character(s) "
        f"into {project_dir / '00_refs'} ..."
    )
    results = ensure_character_refs(
        manifest.characters,
        project_dir,
        context=manifest.anime_series or manifest.title,
        character_contexts=manifest.character_series or None,
    )
    failures = _print_results(
        "references", _result_rows(results, lambda r: r.name)
    )
    if failures:
        console.print(f"[red]{failures} reference(s) could not be fetched.[/red]")
        raise typer.Exit(code=1)


@app.command()
def previs(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    apply_prompts: Annotated[
        bool,
        typer.Option(
            "--apply-prompts/--no-apply-prompts",
            help=(
                "Vestigial no-op kept for backward compatibility: the Framing "
                "clause is now injected in-memory at render time, never "
                "stamped into the manifest."
            ),
        ),
    ] = True,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render pre-vis assets even when they already exist."),
    ] = False,
) -> None:
    """FASE B: build the 3D spatial pre-vis (depth + blocking PNGs, Three.js viewer)."""
    plan = build_previs(project_dir, apply_prompts=apply_prompts, force=force)
    console.print(
        f"[green]Pre-vis built:[/green] {len(plan.scenes)} shot(s) blocked in "
        f"{project_dir / '00_previs'} (open viewer.html to review the staging)."
    )


@app.command()
def cast(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-cast even if *_real.png already exists."),
    ] = False,
    character: Annotated[
        str | None,
        typer.Option(
            "--character",
            help="Cast only this character (display name or slug); default: all.",
        ),
    ] = None,
    note: Annotated[
        str | None,
        typer.Option(
            "--note",
            help=(
                "Puntual casting note for --character (e.g. 'youthful 19yo "
                "face, zero wrinkles'); appended last to the casting prompt."
            ),
        ),
    ] = None,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
    body_sheets: Annotated[
        bool,
        typer.Option(
            "--body-sheets",
            help=(
                "Also render a headless full-body costume sheet "
                "(00_refs/<slug>_body.png) per cast portrait for Ref2VA "
                "wardrobe/silhouette reference."
            ),
        ),
    ] = False,
    from_profile: Annotated[
        bool,
        typer.Option(
            "--from-profile",
            help=(
                "Cast from the Director's character_profiles sheet via "
                "Z-Image-Turbo, IGNORING the on-disk 00_refs/ references "
                "(use when the web reference is bad; needs a profile per "
                "cast character)."
            ),
        ),
    ] = False,
    no_reconcile: Annotated[
        bool,
        typer.Option(
            "--no-reconcile",
            help=(
                "Skip the VLM reconciliation of the casting sheets against "
                "the official references on disk: the profiles are used "
                "exactly as the Director wrote them."
            ),
        ),
    ] = False,
    rewrite_profiles: Annotated[
        bool,
        typer.Option(
            "--rewrite-profiles",
            help=(
                "Overwrite a casting sheet when the references contradict "
                "it (default: advisory — the discrepancy is reported but "
                "the existing sheet is kept; only EMPTY sheets are filled)."
            ),
        ),
    ] = False,
) -> None:
    """Stage A: turn anime references into live-action portraits (00_refs/<slug>_real.png)."""
    # Bonus --note validation runs BEFORE the manifest loads: a puntual
    # casting note only makes sense narrowed to one character.
    if note is not None and not character:
        console.print(
            "[red]--note requires --character: a puntual casting note only "
            "makes sense for a single character.[/red]"
        )
        raise typer.Exit(code=1)
    manifest = _load_manifest(project_dir)
    if not manifest.characters:
        console.print("[red]manifest.characters is empty - nothing to cast.[/red]")
        raise typer.Exit(code=1)
    characters = manifest.characters
    if character:
        target = slugify_name(character)
        characters = [c for c in characters if slugify_name(c) == target]
        if not characters:
            console.print(
                f"[red]no character matching '{character}' in manifest.characters "
                f"(available: {', '.join(manifest.characters)}).[/red]"
            )
            raise typer.Exit(code=1)
    settings = get_settings()
    _comfy_preflight(settings)
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    # Character fidelity: reconcile the Director's casting sheets against
    # the official references on disk BEFORE casting (the gorilla cast
    # shipped a wiki-memory sheet that contradicted the settei sheet).
    # `studio cast` never fetches web refs itself — references come from
    # `studio refs` or by hand (contract unchanged).
    from studio.vision import reconcile_character_profiles

    # Re-casting ONE character only re-audits THAT character (the whole cast
    # would cost one VLM load per reference for nothing). --no-reconcile
    # skips the audit entirely: the sheets are used exactly as written.
    reconcile_report: dict = {}
    if not no_reconcile:
        reconcile_report = reconcile_character_profiles(
            project_dir,
            manifest,
            settings=settings,
            no_unload=no_unload,
            rewrite_profiles=rewrite_profiles,
            characters=[character] if character else None,
        )
    # adult_gon_vs_meruem v2 fix 4b: one visible line per character — an
    # unparseable reconcile verdict must never pass silently as OK.
    _print_reconcile_summary(reconcile_report)
    client = comfy.default_client()
    try:
        results = comfy.cast_characters(
            project_dir,
            characters,
            settings=settings,
            client=client,
            force=force,
            character_profiles=manifest.character_profiles,
            note=note,
            with_body_sheets=body_sheets,
            ignore_refs=from_profile,
        )
        # Multi-state casting: derive the manifest's casting states from the
        # just-cast base portraits (same client, same VRAM session).
        # --character narrows the states to those whose base matches the
        # targeted character (a state of ANOTHER character never re-casts).
        if manifest.character_states:
            state_specs = {
                slug: spec
                for slug, spec in manifest.character_states.items()
                if not character or spec.base == slugify_name(character)
            }
            if state_specs:
                state_results = comfy.cast_character_states(
                    project_dir,
                    state_specs,
                    settings=settings,
                    client=client,
                    force=force,
                    with_body_sheets=body_sheets,
                )
                results = [*results, *state_results]
    finally:
        client.close()
    failures = _print_results("casting", _result_rows(results, lambda r: r.name))
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    if failures:
        raise typer.Exit(code=1)


@app.command()
def render(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    stage: Annotated[
        Literal["all", "images", "clips"],
        typer.Option(
            "--stage",
            metavar="STAGE",
            help="Which render stage to run: 'all' (default), 'images' or 'clips'.",
        ),
    ] = "all",
    scene: Annotated[
        int | None,
        typer.Option(
            "--scene",
            metavar="NUM",
            min=1,
            help="Process only this scene, even if it is already rendered.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render every scene regardless of status."),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
    width: Annotated[
        int | None,
        typer.Option(
            "--width",
            metavar="PX",
            min=64,
            help="Clip width (Wan/H3 backends; min 64; default follows aspect ratio and --hq).",
        ),
    ] = None,
    height: Annotated[
        int | None,
        typer.Option(
            "--height",
            metavar="PX",
            min=64,
            help="Clip height (Wan/H3 backends; min 64; default follows aspect ratio and --hq).",
        ),
    ] = None,
    hq: Annotated[
        bool,
        typer.Option(
            "--hq",
            help=(
                "Cinema HQ clips: Wan 20 steps, CFG 3.5, no 4-step LoRAs; "
                "MiniMax H3 turbo LoRA OFF (full-quality 20-step route). "
                "720x1280 (9:16) / 1280x720 (16:9)."
            ),
        ),
    ] = False,
    upscale: Annotated[
        bool | None,
        typer.Option(
            "--upscale/--no-upscale",
            help=(
                "MiniMax H3 native latent upscale, DECOUPLED from --hq: "
                "--upscale forces the 1.5x refine pass ON, --no-upscale "
                "forces it OFF (refine at base size). Default (neither "
                "flag) follows --hq: ON with --hq, OFF without."
            ),
        ),
    ] = None,
    vace: Annotated[
        bool,
        typer.Option(
            "--vace",
            help=(
                "Opt into the Wan VACE route (source segment -> clip) in "
                "v2v_mode projects. Default is the safe Wan 2.2 I2V route "
                "(keyframe -> clip): the VACE depth preprocessor can misread "
                "burned-in subtitles/2D art as deformed 3D bumps."
            ),
        ),
    ] = False,
    backend: Annotated[
        Literal["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
        typer.Option(
            "--backend",
            metavar="BACKEND",
            help=(
                "Clip video backend: 'auto' (default) uses MiniMax H3 when its "
                "workflows are installed — hybrid per-scene routing: scenes with "
                "2+ character_refs whose cast portraits are all on disk animate "
                "the portraits directly through Ref2VA (no keyframe, no Qwen "
                "Edit face-fusion), the rest keep the FL2VA keyframe route — "
                "native stereo audio replaces MMAudio foley; 'wan' pins the "
                "Wan 2.2 I2V/VACE/FLF2V routes; 'minimax_h3' forces the H3 "
                "FL2VA keyframe route; 'minimax_h3_ref2va' forces direct "
                "portrait animation (1+ reference, keyframe-free). The H3 "
                "backends fall back to Wan when their workflow is not "
                "installed."
            ),
        ),
    ] = "auto",
    h3_model: Annotated[
        Literal["workflow", "prism", "nvfp4", "singularity"],
        typer.Option(
            "--h3-model",
            metavar="MODEL",
            help=(
                "MiniMax H3 Ref2VA checkpoint preset: 'workflow' (default) "
                "renders whatever workflows/minimax_h3_ref2va_api.json "
                "carries; 'prism' (8 steps, euler/beta, turbo LoRA OFF), "
                "'nvfp4' (20 steps HQ / 4-step turbo LoRA fast route) and "
                "'singularity' (8 steps, euler/beta, turbo LoRA OFF) pin the "
                "checkpoint AND its validated sampler/scheduler/steps, so "
                "the render no longer depends on the disk state."
            ),
        ),
    ] = "workflow",
    sigma_shift_video: Annotated[
        float | None,
        typer.Option(
            "--sigma-shift-video",
            metavar="VALUE",
            help=(
                "MiniMax H3 sigma-shift video strength for Ref2VA renders "
                "(>= 0; continuum default 12.0). Omitting BOTH shift flags "
                "leaves the workflow's own schedule untouched; providing "
                "only one falls back to the template default for the other."
            ),
        ),
    ] = None,
    sigma_shift_audio: Annotated[
        float | None,
        typer.Option(
            "--sigma-shift-audio",
            metavar="VALUE",
            help=(
                "MiniMax H3 sigma-shift audio strength for Ref2VA renders "
                "(>= 0; continuum default 3.0). Omitting BOTH shift flags "
                "leaves the workflow's own schedule untouched; providing "
                "only one falls back to the template default for the other."
            ),
        ),
    ] = None,
    candidates: Annotated[
        int,
        typer.Option(
            "--candidates",
            help=(
                "Best-of-N takes per target scene (1 = default single take, "
                "allowed range 1-5). With N > 1 the HOOK (first) and CLIMAX "
                "(last) scenes render N independent takes (fresh seeds) — or "
                "every scene when the reel has <= 4 scenes, or exactly "
                "--scene N — parking them in 02_clips/candidates/ and writing "
                "02_clips/review_candidates.html; candidate 1 is auto-"
                "promoted and the winner is swappable with `studio pick`."
            ),
        ),
    ] = 1,
    candidates_all: Annotated[
        bool,
        typer.Option(
            "--candidates-all",
            help=(
                "Extend --candidates to EVERY selected scene instead of the "
                "HOOK/CLIMAX bookends (and the <= 4-scene all-scenes rule): "
                "each scene renders N independent takes. Costs N x the "
                "full-episode GPU budget."
            ),
        ),
    ] = False,
    no_qa: Annotated[
        bool,
        typer.Option(
            "--no-qa",
            help=(
                "Skip the auto-QA keyframe audit (VLM defect check + one "
                "smart retry per failed keyframe) that normally runs after "
                "the images stage."
            ),
        ),
    ] = False,
    no_clip_qa: Annotated[
        bool,
        typer.Option(
            "--no-clip-qa",
            help=(
                "Skip the clip-level auto-QA (three-frame VLM defect check "
                "+ one smart retry per failed clip) that normally runs after "
                "the clips stage."
            ),
        ),
    ] = False,
    supervise: Annotated[
        bool,
        typer.Option(
            "--supervise",
            help=(
                "Run the hybrid visual supervisor after the images stage: "
                "keyframes are verified against the cast identity portraits "
                "and the script (Gemini when GEMINI_API_KEY is set, local "
                "Qwen3-VL otherwise) and mismatched scenes are auto-fixed "
                "and re-rendered."
            ),
        ),
    ] = False,
    no_refs: Annotated[
        bool,
        typer.Option(
            "--no-refs",
            help=(
                "Render v2v keyframes from picture 1 (the source frame) "
                "only: skip uploading the 00_refs/*_real.png cast portraits "
                "as picture 2/3."
            ),
        ),
    ] = False,
    no_web_refs: Annotated[
        bool,
        typer.Option(
            "--no-web-refs",
            help=(
                "Skip the default web-reference fetch. Web refs are ON by "
                "default: references for ALL characters land in 00_refs/ "
                "first (the series — or the title — as search context), the "
                "casting sheets are reconciled against them, and only then "
                "are the actors cast; existing references are never "
                "overwritten."
            ),
        ),
    ] = False,
    no_reconcile: Annotated[
        bool,
        typer.Option(
            "--no-reconcile",
            help=(
                "Skip the VLM reconciliation of the casting sheets against "
                "the official references on disk: the profiles are used "
                "exactly as the Director wrote them."
            ),
        ),
    ] = False,
    rewrite_profiles: Annotated[
        bool,
        typer.Option(
            "--rewrite-profiles",
            help=(
                "Overwrite a casting sheet when the references contradict "
                "it (default: advisory — the discrepancy is reported but "
                "the existing sheet is kept; only EMPTY sheets are filled)."
            ),
        ),
    ] = False,
    depth_mode: Annotated[
        Literal["lite", "full"],
        typer.Option(
            "--depth-mode",
            help=(
                "FASE B depth-ControlNet model patch for character-less "
                "pre-vis keyframes: 'lite' (default) is the 8-step distilled "
                "ControlNet sheet the workflow installs, 'full' the "
                "full-quality variant."
            ),
        ),
    ] = "lite",
) -> None:
    """Full pipeline: refs -> cast -> keyframes (images) -> Wan 2.2 clips (clips)."""
    if not 1 <= candidates <= 5:
        raise typer.BadParameter(
            "--candidates must be between 1 and 5.",
            param_hint="--candidates",
        )
    manifest = _load_manifest(project_dir)
    settings = get_settings()
    _comfy_preflight(settings)
    if hq and upscale is False:
        console.print(
            "[yellow]--hq with --no-upscale: the MiniMax H3 turbo LoRA stays "
            "OFF (full-quality 20-step route) but the native latent upscale "
            "is forced OFF too — the refine pass runs at base size.[/yellow]"
        )
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    failures = 0
    client = comfy.default_client()
    try:
        # Bloque 7 (computed BEFORE the fetch): a healthy v2v project is
        # driven by the source video — the default web-refs fetch must never
        # run for it (never auto-download anime refs behind the user's back).
        v2v_frames_ready = manifest.v2v_mode and all(
            scene.source_frame_path
            and (project_dir / scene.source_frame_path).is_file()
            for scene in manifest.scenes
        )
        # Web refs ON by default (character-fidelity fix): fetch references
        # for ALL characters — profiled or not — BEFORE casting, so the
        # official references reach BOTH the casting-sheet reconciliation
        # and cast_characters. The gorilla cast shipped because profiled
        # characters skipped the fetch and cast from a text-only sheet;
        # --no-web-refs opts out of ALL fetching.
        web_refs_active = (
            not no_web_refs
            and not v2v_frames_ready
            and stage in ("all", "images")
            and bool(manifest.characters)
        )
        if web_refs_active:
            console.print("Fetching web references for all characters ...")
            web_ref_results = ensure_character_refs(
                manifest.characters,
                project_dir,
                context=manifest.anime_series or manifest.title,
                character_contexts=manifest.character_series or None,
            )
            failures += _print_results(
                "web-refs", _result_rows(web_ref_results, lambda r: r.name)
            )
        if manifest.characters:
            if v2v_frames_ready:
                # Bloque 7: a healthy v2v project is driven by the source
                # video — never auto-download anime refs behind the user's
                # back. Existing portraits in 00_refs/ join keyframes as
                # picture 2/3; an EMPTY 00_refs/ no longer skips casting:
                # the v2v cast route crops each character from its own source
                # frames, so keyframes get real portraits instead of
                # hallucinated faces (--no-refs still opts out entirely).
                refs_dir = project_dir / "00_refs"
                refs_present = refs_dir.is_dir() and any(refs_dir.iterdir())
                if refs_present or no_refs:
                    console.print(
                        "[green]v2v project: source frames on disk - "
                        "skipping refs/cast preflight.[/green]"
                    )
                else:
                    console.print(
                        "[green]v2v project with empty 00_refs/: "
                        "auto-casting from source frames ...[/green]"
                    )
                    cast_results = comfy.cast_characters(
                        project_dir,
                        manifest.characters,
                        settings=settings,
                        client=client,
                        character_profiles=manifest.character_profiles,
                    )
                    failures += _print_results(
                        "casting", _result_rows(cast_results, lambda r: r.name)
                    )
            elif stage in ("all", "images"):
                # Character fidelity: reconcile the Director's casting
                # sheets against the official references on disk BEFORE
                # casting — a wiki-memory sheet (the "gorilla" profile the
                # levi_vs_beast run shipped) must never reach the portrait
                # prompt when the settei sheet says otherwise. Fail-open;
                # one VLM load for every reference of every character.
                from studio.vision import reconcile_character_profiles

                # --no-reconcile skips the audit entirely: the sheets are
                # used exactly as the Director wrote them.
                reconcile_report: dict = {}
                if not no_reconcile:
                    reconcile_report = reconcile_character_profiles(
                        project_dir, manifest, settings=settings,
                        no_unload=no_unload, rewrite_profiles=rewrite_profiles,
                    )
                # adult_gon_vs_meruem v2 fix 4b: one visible line per
                # character (OK / corrected / parse_error + observed traits).
                _print_reconcile_summary(reconcile_report)
                console.print("Casting characters missing a live-action portrait ...")
                cast_results = comfy.cast_characters(
                    project_dir,
                    manifest.characters,
                    settings=settings,
                    client=client,
                    character_profiles=manifest.character_profiles,
                )
                failures += _print_results("casting", _result_rows(cast_results, lambda r: r.name))
            elif stage == "clips":
                # Audit fix (clips stage): keyframes and approved portraits
                # already exist — never re-audit the casting sheets (a VLM
                # load for nothing) and never re-cast approved *_real.png
                # portraits (casting can delete base refs and overwrite the
                # approved actor). Only characters genuinely MISSING a
                # portrait are cast, so clips still get their references.
                missing = [
                    name
                    for name in manifest.characters
                    if not (
                        project_dir / "00_refs" / f"{slugify_name(name)}_real.png"
                    ).is_file()
                ]
                if missing:
                    console.print("Casting characters missing a live-action portrait ...")
                    cast_results = comfy.cast_characters(
                        project_dir,
                        missing,
                        settings=settings,
                        client=client,
                        character_profiles=manifest.character_profiles,
                    )
                    failures += _print_results("casting", _result_rows(cast_results, lambda r: r.name))
        # Multi-state casting: derive the manifest's casting states from their
        # base portraits (idempotent: existing state portraits are skipped
        # unless --force or a newer base portrait). Sibling of the casting
        # preflight — outside the v2v_frames_ready branch, states are a
        # manifest-level concern.
        if manifest.character_states:
            console.print("Deriving casting states (multi-state casting) ...")
            state_results = comfy.cast_character_states(
                project_dir,
                manifest.character_states,
                settings=settings,
                client=client,
                # Only the keyframe-producing stages re-derive states:
                # --stage clips --force must NOT overwrite approved state
                # portraits (the clips consume them as-is).
                force=force if stage in ("all", "images") else False,
            )
            failures += _print_results(
                "casting states", _result_rows(state_results, lambda r: r.name)
            )
        # FASE A Continuity Engine: render the empty environment anchor plates
        # (00_refs/env_<slug>.png) BEFORE the keyframes, so every shot living
        # in a master location grounds its sky/lighting/palette on the same
        # zero-people plate. Sibling of the casting preflight (outside the
        # v2v_frames_ready branch): plates are a manifest-level continuity
        # concern, and the env_ prefix never contaminates character casting.
        if (manifest.locations or manifest.location_phases) and stage in (
            "all",
            "images",
        ):
            console.print("Rendering environment anchor plates (Continuity Engine) ...")
            env_results = comfy.render_environments(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                force=force,
            )
            failures += _print_results(
                "environments", _result_rows(env_results, lambda r: r.name)
            )
        if stage in ("all", "images"):
            console.print("Rendering keyframes (stage: images) ...")
            image_results = comfy.render_images(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                scene=scene,
                force=force,
                use_refs=not no_refs,
                video_backend=backend,
                depth_mode=depth_mode,
            )
            failures += _print_results(
                "images", _result_rows(image_results, lambda r: f"scene {r.scene_id:02d}")
            )
            # Auto-QA: audit every keyframe with the local VLM and smart-retry
            # the failures once (targeted positive reinforcement + fresh seed)
            # BEFORE any clip spends GPU time on a defective keyframe. Single
            # --scene runs skip it: a targeted re-render is already deliberate.
            # Runs that rendered nothing new skip it too: keyframes already
            # approved on disk are never re-audited, so no VLM is loaded
            # (v6 lesson: users should not have to remember --no-qa).
            if not no_qa and scene is None and settings.vision_enabled:
                if any(r.status == "rendered" for r in image_results):
                    console.print("Auto-QA: auditing keyframes (one VLM load) ...")
                    verdicts, retries = comfy.run_keyframe_qa(
                        project_dir,
                        manifest,
                        settings=settings,
                        no_unload=no_unload,
                        client=client,
                    )
                    failed = [verdict for verdict in verdicts if not verdict["pass"]]
                    if not verdicts:
                        console.print(
                            "[yellow]Auto-QA: no keyframes on disk to audit.[/yellow]"
                        )
                    elif not failed:
                        console.print(
                            f"[green]Auto-QA: {len(verdicts)} keyframe(s) passed.[/green]"
                        )
                    else:
                        console.print(
                            f"[yellow]Auto-QA: {len(failed)} keyframe(s) failed — "
                            "smart-retrying once ...[/yellow]"
                        )
                        for verdict in failed:
                            console.print(
                                f"  scene {verdict['scene_id']:02d}: "
                                f"[red]{verdict['defect']}[/red] — {verdict['reason']}"
                            )
                        failures += _print_results(
                            "qa retry",
                            _result_rows(retries, lambda r: f"scene {r.scene_id:02d}"),
                        )
                else:
                    console.print("Auto-QA: skipped (no new keyframes rendered).")
            # Hybrid visual supervisor: the second quality gate — keyframe
            # identity vs the 00_refs cast portraits, story vs the script
            # ground truth and objective sanity. Mismatched scenes get their
            # image_prompt rewritten (color atmosphere preserved), are marked
            # needs_redo and are re-rendered one by one BEFORE any clip
            # spends GPU time on a defective keyframe. Single --scene runs
            # skip it: a targeted re-render is already deliberate.
            if supervise and scene is None:
                console.print("Supervisor: hybrid visual supervision ...")
                sup_result = supervisor.supervise_keyframes(
                    project_dir,
                    manifest,
                    settings=settings,
                    client=client,
                    no_unload=no_unload,
                )
                sup_backend = sup_result.get("backend", "?")
                sup_fixed = sup_result.get("fixed_scenes", [])
                sup_issues = sup_result.get("issues", [])
                if sup_backend == "skipped":
                    console.print(
                        "[yellow]Supervisor: skipped (no backend available).[/yellow]"
                    )
                elif sup_fixed:
                    console.print(
                        f"[green]Supervisor ({sup_backend}): fixed "
                        f"{len(sup_fixed)} scene(s) "
                        f"({', '.join(f'{s:02d}' for s in sup_fixed)}) — "
                        "re-rendered.[/green]"
                    )
                elif sup_issues:
                    console.print(
                        f"[yellow]Supervisor ({sup_backend}): {len(sup_issues)} "
                        "issue(s) reported (no fix applied).[/yellow]"
                    )
                else:
                    console.print(
                        f"[green]Supervisor ({sup_backend}): all keyframes "
                        "match.[/green]"
                    )
            # Storyboard review gallery: point the operator at the one-file
            # approval page (refreshed by render_images at the end of the
            # stage) so the whole storyboard gets a human eyeball BEFORE any
            # clip spends GPU time on it.
            review_page = project_dir / "01_images" / "review.html"
            if review_page.is_file():
                console.print(
                    f"[green]Storyboard review: {review_page}[/green] — "
                    "xdg-open it and approve every keyframe before clips."
                )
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
                console.print(
                    "Topping up missing environment anchor plates "
                    "(Continuity Engine) ..."
                )
                env_results = comfy.render_environments(
                    project_dir,
                    manifest,
                    settings=settings,
                    client=client,
                    force=False,
                )
                failures += _print_results(
                    "environments", _result_rows(env_results, lambda r: r.name)
                )
        if stage in ("all", "clips"):
            console.print(f"Rendering clips (stage: clips, backend: {backend}) ...")
            clip_results = comfy.render_clips(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                scene=scene,
                force=force,
                width=width,
                height=height,
                hq=hq,
                upscale=upscale,
                use_vace=vace,
                video_backend=backend,
                candidates=candidates,
                candidates_scope="all" if candidates_all else "bookends",
                h3_model=h3_model,
                sigma_shift_video=sigma_shift_video,
                sigma_shift_audio=sigma_shift_audio,
            )
            failures += _print_results(
                "clips", _result_rows(clip_results, lambda r: f"scene {r.scene_id:02d}")
            )
            if candidates > 1:
                # Best-of-N: the winning candidate among N is a HUMAN decision
                # (open review_candidates.html, compare, `studio pick`), so the
                # automatic VLM clip-QA below is skipped — it would audit N
                # candidates and "smart-retry" away the very variety the user
                # asked for.
                review_page = project_dir / "02_clips" / "review_candidates.html"
                console.print(
                    "[yellow]Best-of-N: clip auto-QA is skipped — selecting "
                    "the winning candidate is a human decision.[/yellow]"
                )
                if review_page.is_file():
                    console.print(
                        f"[green]Candidates review: {review_page}[/green] — "
                        "xdg-open it and swap any winner with `studio pick`."
                    )
            # Clip-level auto-QA: audit every rendered clip with the local VLM
            # (three frames per clip at 20%/55%/85% of the real duration) and
            # smart-retry the failures ONCE (fresh seed; aggressive eye/mouth
            # motion clauses stripped for eye/physics defects) BEFORE the clip
            # feeds the assembly. Single --scene runs skip it: a targeted
            # re-render is already deliberate. Best-of-N runs (candidates > 1)
            # skip it too: picking the winner among N is a human decision
            # (review_candidates.html + `studio pick`), announced above. Runs
            # that rendered nothing new skip it too: clips already approved on
            # disk are never re-audited, so no VLM is loaded.
            if (
                not no_clip_qa
                and scene is None
                and candidates <= 1
                and settings.vision_enabled
            ):
                if any(r.status == "rendered" for r in clip_results):
                    console.print("Clip auto-QA: auditing clips (one VLM load) ...")
                    verdicts, retries = comfy.run_clip_qa(
                        project_dir,
                        manifest,
                        settings=settings,
                        no_unload=no_unload,
                        client=client,
                        width=width,
                        height=height,
                        hq=hq,
                        upscale=upscale,
                        use_vace=vace,
                        video_backend=backend,
                    )
                    failed = [verdict for verdict in verdicts if not verdict["pass"]]
                    if not verdicts:
                        console.print(
                            "[yellow]Clip auto-QA: no clips on disk to audit.[/yellow]"
                        )
                    elif not failed:
                        console.print(
                            f"[green]Clip auto-QA: {len(verdicts)} clip(s) "
                            "passed.[/green]"
                        )
                    else:
                        console.print(
                            f"[yellow]Clip auto-QA: {len(failed)} clip(s) failed "
                            "— smart-retrying once ...[/yellow]"
                        )
                        for verdict in failed:
                            console.print(
                                f"  scene {verdict['scene_id']:02d}: "
                                f"[red]{verdict['defect']}[/red] — {verdict['reason']}"
                            )
                        failures += _print_results(
                            "clip qa retry",
                            _result_rows(retries, lambda r: f"scene {r.scene_id:02d}"),
                        )
                else:
                    console.print("Clip auto-QA: skipped (no new clips rendered).")
    finally:
        client.close()
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    if failures:
        console.print(f"[red]{failures} item(s) failed - see the tables above.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]Render complete.[/green]")


@app.command()
def audit(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Auto-QA: audit every keyframe with the local VLM and mark failures needs_redo.

    One VLM load reviews every ``01_images/scene_XX.png`` for four objective
    defects (stray person, extra person, doll/laser eyes, burned-in text).
    Failed scenes are marked ``needs_redo`` and the manifest is persisted;
    ``studio build`` (or ``studio render --stage images``) then re-renders
    exactly those scenes with a targeted positive reinforcement and a fresh
    seed. Verdicts are reported one line per keyframe.
    """
    from studio.vision import audit_keyframes

    manifest = _load_manifest(project_dir)
    settings = get_settings()
    if not settings.vision_enabled:
        console.print(
            "[yellow]Vision is disabled (VISION_ENABLED=false): "
            "nothing to audit.[/yellow]"
        )
        return
    console.print("Auto-QA: auditing keyframes (one VLM load) ...")
    try:
        verdicts = audit_keyframes(
            project_dir, manifest, settings=settings, no_unload=no_unload
        )
    except Exception as exc:  # CLI boundary: report, don't traceback
        console.print(f"[red]Auto-QA failed: {escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    if not verdicts:
        console.print("[yellow]No keyframes on disk to audit.[/yellow]")
        return
    table = Table(title="Keyframe audit")
    table.add_column("scene")
    table.add_column("verdict")
    table.add_column("defect")
    table.add_column("reason", max_width=72)
    failed = 0
    for verdict in verdicts:
        if verdict["pass"]:
            style, label = "green", "pass"
        else:
            failed += 1
            style, label = "red", "FAIL"
        table.add_row(
            f"scene {verdict['scene_id']:02d}",
            f"[{style}]{label}[/{style}]",
            verdict["defect"],
            escape(verdict["reason"]),
        )
    console.print(table)
    if failed:
        console.print(
            f"[yellow]{failed} keyframe(s) failed and were marked "
            "[bold]needs_redo[/bold]. Run [bold]studio build[/bold] to "
            "smart-retry them once.[/yellow]"
        )
    else:
        console.print(f"[green]All {len(verdicts)} keyframe(s) passed.[/green]")


@app.command("audit-clips")
def audit_clips_cmd(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Clip auto-QA: audit every rendered clip with the local VLM, mark failures needs_redo.

    One VLM load reviews every clip on disk through three extracted frames
    (20% / 55% / 85% of the clip's real duration) against the cast reference
    portraits, checking five mid-clip defects (identity_drift, eye_artifact,
    wardrobe_morph, ghost_cut, physics_or_mouth_glitch). Failed clips are
    marked ``needs_redo`` and the manifest is persisted; ``studio build``
    (or ``studio render --stage clips``) then re-animates exactly those
    clips once with a fresh seed (aggressive eye/mouth motion clauses
    stripped for eye/physics defects). Verdicts are reported one line per
    clip. This command is a pure audit: it never re-renders anything itself.
    """
    from studio.vision import audit_clips

    manifest = _load_manifest(project_dir)
    settings = get_settings()
    if not settings.vision_enabled:
        console.print(
            "[yellow]Vision is disabled (VISION_ENABLED=false): "
            "nothing to audit.[/yellow]"
        )
        return
    console.print("Clip auto-QA: auditing clips (one VLM load) ...")
    try:
        verdicts = audit_clips(
            project_dir, manifest, settings=settings, no_unload=no_unload
        )
    except Exception as exc:  # CLI boundary: report, don't traceback
        console.print(f"[red]Clip auto-QA failed: {escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    if not verdicts:
        console.print("[yellow]No clips on disk to audit.[/yellow]")
        return
    table = Table(title="Clip audit")
    table.add_column("scene")
    table.add_column("verdict")
    table.add_column("defect")
    table.add_column("reason", max_width=72)
    failed = 0
    for verdict in verdicts:
        if verdict["pass"]:
            style, label = "green", "pass"
        else:
            failed += 1
            style, label = "red", "FAIL"
        table.add_row(
            f"scene {verdict['scene_id']:02d}",
            f"[{style}]{label}[/{style}]",
            verdict["defect"],
            escape(verdict["reason"]),
        )
    console.print(table)
    if failed:
        console.print(
            f"[yellow]{failed} clip(s) failed and were marked "
            "[bold]needs_redo[/bold]. Run [bold]studio build[/bold] to "
            "smart-retry them once.[/yellow]"
        )
    else:
        console.print(f"[green]All {len(verdicts)} clip(s) passed.[/green]")


@app.command()
def supervise(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    local_only: Annotated[
        bool,
        typer.Option(
            "--local-only",
            help="Skip Gemini: run the local Qwen3-VL supervisor directly.",
        ),
    ] = False,
    no_fix: Annotated[
        bool,
        typer.Option(
            "--no-fix",
            help="Report the issues without rewriting prompts or re-rendering.",
        ),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Hybrid visual supervisor: verify keyframes against cast identities and the script.

    Gemini (route B) supervises the episode through labeled contact sheets
    (keyframes ``S01..``, cast ``REF: <slug>``, optional source frames) when
    ``GEMINI_API_KEY`` is set; ANY API failure (429/503/quota/auth) or the
    missing key falls back to the local Qwen3-VL supervisor (route A), which
    compares ``[portrait_real, source_frame, keyframe]`` per scene in one
    inference. Mismatched scenes get their ``image_prompt`` rewritten (the
    identity pinned to the REF portrait, the ``Color atmosphere:`` suffix
    preserved), are marked ``needs_redo`` and are re-rendered one by one —
    only the flagged scenes spend GPU time. ``--local-only`` forces route A,
    ``--no-fix`` is a pure inspection (no ComfyUI client, no VRAM handshake).
    """
    manifest = _load_manifest(project_dir)
    settings = get_settings()
    use_gemini = False if local_only else None
    auto_fix = not no_fix
    client = None
    if auto_fix:
        _comfy_preflight(settings)
        if not no_unload:
            console.print("Unloading Strata from VRAM ...")
            vram.unload_strata(settings=settings)
        client = comfy.default_client()
    try:
        result = supervisor.supervise_keyframes(
            project_dir,
            manifest,
            settings=settings,
            use_gemini=use_gemini,
            auto_fix=auto_fix,
            no_unload=no_unload,
            client=client,
        )
    except Exception as exc:  # CLI boundary: report, don't traceback
        console.print(f"[red]Supervisor failed: {escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        # VRAM is handed back even on halfway failure (same rule as render).
        if client is not None:
            client.close()
        if auto_fix:
            console.print("Freeing ComfyUI memory ...")
            vram.free_comfyui(settings=settings)
    backend = result.get("backend", "?")
    if backend == "skipped":
        console.print(
            "[yellow]Supervisor: nothing to supervise (no keyframes on disk, "
            "or no vision backend available).[/yellow]"
        )
        return
    issues = result.get("issues", [])
    table = Table(title=f"Visual supervisor ({backend})")
    table.add_column("scene")
    table.add_column("defect")
    table.add_column("reason", max_width=72)
    table.add_column("fix")
    for issue in issues:
        table.add_row(
            f"scene {issue['scene_id']:02d}",
            f"[red]{issue['defect']}[/red]",
            escape(str(issue.get("reason", ""))),
            "rewritten" if issue.get("fixed_image_prompt") else "none",
        )
    console.print(table)
    fixed = result.get("fixed_scenes", [])
    retried = result.get("retried", [])
    if fixed:
        console.print(
            f"[green]{len(fixed)} scene(s) fixed and re-rendered: "
            f"{', '.join(f'{s:02d}' for s in fixed)}.[/green]"
        )
    elif issues:
        console.print(
            f"[yellow]{len(issues)} issue(s) reported; no fix applied "
            "(--no-fix or no corrected prompt).[/yellow]"
        )
    else:
        console.print(
            "[green]All keyframes match the cast identities and the script.[/green]"
        )
    if retried:
        retry_table = Table(title="Supervisor re-renders")
        retry_table.add_column("scene")
        retry_table.add_column("status")
        retry_table.add_column("detail", max_width=72)
        for row in retried:
            retry_table.add_row(
                f"scene {row['scene_id']:02d}",
                row.get("status", "?"),
                escape(str(row.get("detail", ""))),
            )
        console.print(retry_table)


@app.command()
def music(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    tags: Annotated[
        str | None,
        typer.Option("--tags", help="ACE-Step style tags (default: manifest.music_mood)."),
    ] = None,
    lyrics: Annotated[
        str | None,
        typer.Option("--lyrics", help="ACE-Step lyrics/structure (default: manifest.music_lyrics)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render even if manifest.music_path already exists."),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Render an original soundtrack bed with ACE-Step 1.5 into 03_audio/bgm.<ext>."""
    if comfy.music_workflow_path() is None:
        console.print(
            "[yellow]ACE-Step workflow not found "
            "(workflows/ace_step_music_api.json) - nothing to render.[/yellow]"
        )
        raise typer.Exit(code=0)
    settings = get_settings()
    _comfy_preflight(settings)
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        path = comfy.render_music(
            project_dir,
            tags=tags,
            lyrics=lyrics,
            force=force,
            settings=settings,
            client=client,
        )
    finally:
        client.close()
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    if path is None:
        console.print("[yellow]No soundtrack was rendered.[/yellow]")
    else:
        console.print(f"[green]Soundtrack rendered:[/green] {path}")


@app.command()
def foley(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    scene: Annotated[
        int | None,
        typer.Option(
            "--scene",
            min=1,
            help="Render foley only for this scene, even if already rendered.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-render foley for every scene with a clip."),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Render per-clip MMAudio foley from each scene's sfx_cue (Bloque 6)."""
    if comfy.mmaudio_workflow_path() is None:
        console.print(
            "[yellow]MMAudio workflow not found "
            "(workflows/mmaudio_api.json) - nothing to render.[/yellow]"
        )
        raise typer.Exit(code=0)
    settings = get_settings()
    _comfy_preflight(settings)
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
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
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    failures = _print_results(
        "foley", _result_rows(results, lambda r: f"scene {r.scene_id:02d}")
    )
    if failures:
        raise typer.Exit(code=1)
    console.print("[green]Foley complete.[/green]")


def _run_upscale_stage(
    project_dir: Path,
    *,
    scene: int | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> bool:
    """Run the optional RealESRGAN upscale stage (shared by CLI + build).

    Returns False when any scene failed (the caller decides whether to
    exit); the workflow-missing case is the caller's guard (this helper
    assumes the workflow exists).
    """
    settings = get_settings()
    _comfy_preflight(settings)
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        results = comfy.upscale_clips(
            project_dir,
            _load_manifest(project_dir),
            settings=settings,
            client=client,
            scene=scene,
            force=force,
        )
    finally:
        client.close()
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    failures = _print_results(
        "upscale", _result_rows(results, lambda r: f"scene {r.scene_id:02d}")
    )
    return failures == 0


@app.command()
def upscale(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    scene: Annotated[
        int | None,
        typer.Option(
            "--scene",
            min=1,
            help="Upscale only this scene, even if already upscaled.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-upscale every scene with a clip on disk."),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Neural RealESRGAN x2 upscale for rendered clips (optional stage)."""
    if comfy.video_upscale_workflow_path() is None:
        console.print(
            "[yellow]Video upscale workflow not found "
            "(workflows/video_upscale_api.json) - nothing to upscale; the "
            "assembly rides the native-resolution clips.[/yellow]"
        )
        raise typer.Exit(code=0)
    if not _run_upscale_stage(
        project_dir, scene=scene, force=force, no_unload=no_unload
    ):
        raise typer.Exit(code=1)
    console.print(
        "[green]Upscale complete.[/green] The assembly prefers the upscaled "
        "clips (02_clips/scene_XX_hq.mp4) over the native ones."
    )


@app.command()
def pick(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    scene: Annotated[
        int,
        typer.Option("--scene", min=1, help="Scene whose candidate to promote."),
    ],
    candidate: Annotated[
        int,
        typer.Option("--candidate", min=1, help="Candidate number to promote (1-based)."),
    ],
) -> None:
    """Promote a Best-of-N candidate to the scene's active clip."""
    try:
        promoted = comfy.pick_clip_candidate(project_dir, scene, candidate)
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Candidate promoted.[/green] Scene {scene:02d} now uses "
        f"candidate {candidate}: {promoted}"
    )
    console.print(
        "Re-run `studio assemble` (or `studio build`) to rebuild the reel "
        "with the new clip; the old upscale was cleared."
    )


@app.command()
def revise(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    feedback: Annotated[
        str,
        typer.Option("--feedback", help="Human feedback describing what to change."),
    ],
    scene: Annotated[
        int | None,
        typer.Option("--scene", min=1, help="Revise only this scene (default: all)."),
    ] = None,
) -> None:
    """Apply human feedback with the Director and mark affected assets needs_redo."""
    try:
        manifest = revise_scenes(
            project_dir,
            feedback,
            scene_ids=None if scene is None else [scene],
        )
    except DirectorError as exc:
        console.print(f"[red]Director failed:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from exc
    _print_summary(manifest, project_dir)
    _print_scenes_table(manifest)
    console.print(
        "[green]Revision applied.[/green] Modified scenes are marked needs_redo "
        "(audio only when narration changed)."
    )


@app.command()
def tts(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    scene: Annotated[
        int | None,
        typer.Option("--scene", min=1, help="Synthesize only this scene, even if rendered."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-synthesize every narrated scene."),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Synthesize narration with Qwen3-TTS into 03_audio/ (voice design from the manifest)."""
    settings = get_settings()
    try:
        manifest = render_audio(
            project_dir,
            settings=settings,
            scene=scene,
            force=force,
            no_unload=no_unload,
        )
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    rendered = sum(1 for item in manifest.scenes if item.audio_status == "rendered")
    console.print(
        f"[green]TTS complete.[/green] {rendered}/{len(manifest.scenes)} scene(s) rendered."
    )


@app.command()
def subtitles(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    style: Annotated[
        str | None,
        typer.Option(
            "--style",
            help=(
                "Subtitle style: 'karaoke' (word-level highlight), 'cinema' "
                "(one static line per scene, no whisper pass) or 'none' "
                "(remove subtitles). Overrides manifest.subtitle_style."
            ),
        ),
    ] = None,
) -> None:
    """Align narration word-by-word with faster-whisper into 04_subtitles/captions.ass."""
    settings = get_settings()
    try:
        captions = render_subtitles(project_dir, settings=settings, style=style)
    except (RuntimeError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Subtitles written:[/green] {captions}")


@app.command()
def assemble(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    music: Annotated[
        Path | None,
        typer.Option(
            "--music",
            exists=True,
            dir_okay=False,
            help="Explicit music track (overrides the deterministic assets/music pick).",
        ),
    ] = None,
    fast_nvenc: Annotated[
        bool,
        typer.Option(
            "--fast-nvenc",
            help="Encode with h264_nvenc (GPU) instead of the default libx264 HQ CPU encode.",
        ),
    ] = False,
    no_cinema_grade: Annotated[
        bool,
        typer.Option(
            "--no-cinema-grade",
            help="Skip the Bloque 6 35mm grade (contrast/vignette/grain) before subtitles.",
        ),
    ] = False,
    grade_preset: Annotated[
        str | None,
        typer.Option(
            "--grade",
            help=(
                "Cinematic color-grade preset for this assembly: 'none', "
                "'amber_epic', 'cold_noir' or 'blockbuster_vfx'. Overrides "
                "manifest.grade_preset."
            ),
        ),
    ] = None,
    letterbox: Annotated[
        bool | None,
        typer.Option(
            "--letterbox/--no-letterbox",
            help=(
                "Cinematic letterbox bars for this assembly (2.39:1 inner "
                "frame). Overrides manifest.letterbox."
            ),
        ),
    ] = None,
    tiktok_frame: Annotated[
        bool | None,
        typer.Option(
            "--tiktok-frame/--no-tiktok-frame",
            help=(
                "Widescreen-in-vertical TikTok format for this assembly: "
                "1080x608 content padded into a 1080x1920 portrait canvas "
                "(zero crop). Overrides manifest.tiktok_frame."
            ),
        ),
    ] = None,
    no_music: Annotated[
        bool,
        typer.Option(
            "--no-music",
            help=(
                "Clean-audio assembly: skip the music bed entirely (no real "
                "bed, no synthesized drone/rain fallback). The reel keeps its "
                "audio tracks only — h3_native reels assemble with their "
                "native H3 audio."
            ),
        ),
    ] = False,
    native_audio_deharsh: Annotated[
        bool,
        typer.Option(
            "--native-audio-deharsh",
            help=(
                "Softens MiniMax H3 native-audio harshness (sibilance and "
                "brittle highs): a gentle presence cut plus high-shelf BEFORE "
                "the final loudnorm, so loudness lands on the same -14 LUFS "
                "target either way."
            ),
        ),
    ] = False,
) -> None:
    """Assemble the studio draft reel 05_output/draft.mp4 with FFmpeg."""
    settings = get_settings()
    try:
        manifest = render_final(
            project_dir,
            settings=settings,
            music=music,
            fast_nvenc=fast_nvenc,
            cinema_grade=not no_cinema_grade,
            grade_preset=grade_preset,
            letterbox=letterbox,
            tiktok_frame=tiktok_frame,
            no_music=no_music,
            native_audio_deharsh=native_audio_deharsh,
        )
    except (RuntimeError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Draft assembled:[/green] {project_dir / manifest.final_video_path}"
    )


def _music_pending(project_dir: Path, *, stage_all: bool) -> bool:
    """True when the ACE-Step workflow exists and the bed is missing (or --stage-all).

    An operator-provided ``00_music/`` bed wins over everything: when one
    exists ACE-Step never runs — not even with ``--stage-all`` (the drop-in
    track IS the soundtrack the operator chose).
    """
    if comfy.music_workflow_path() is None:
        return False
    if find_project_music(project_dir) is not None:
        return False
    if stage_all:
        return True
    manifest = _load_manifest(project_dir)
    return not (
        manifest.music_path and (project_dir / manifest.music_path).is_file()
    )


@app.command()
def build(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    stage_all: Annotated[
        bool,
        typer.Option(
            "--stage-all",
            help="Force full re-processing of every scene (default: pending work only).",
        ),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshakes."),
    ] = False,
    fast_nvenc: Annotated[
        bool,
        typer.Option(
            "--fast-nvenc",
            help="Encode the final assembly with h264_nvenc (GPU) instead of libx264 HQ CPU.",
        ),
    ] = False,
    hq: Annotated[
        bool,
        typer.Option(
            "--hq",
            help=(
                "Cinema HQ clips: Wan 20 steps, CFG 3.5, no 4-step LoRAs; "
                "MiniMax H3 turbo LoRA OFF (full-quality 20-step route)."
            ),
        ),
    ] = False,
    upscale: Annotated[
        bool | None,
        typer.Option(
            "--upscale/--no-upscale",
            help=(
                "MiniMax H3 native latent upscale, DECOUPLED from --hq: "
                "--upscale forces the 1.5x refine pass ON, --no-upscale "
                "forces it OFF (refine at base size). Default (neither "
                "flag) follows --hq: ON with --hq, OFF without."
            ),
        ),
    ] = None,
    vace: Annotated[
        bool,
        typer.Option(
            "--vace",
            help=(
                "Opt into the Wan VACE route (source segment -> clip) in "
                "v2v_mode projects instead of the safe default Wan 2.2 I2V route."
            ),
        ),
    ] = False,
    backend: Annotated[
        Literal["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
        typer.Option(
            "--backend",
            metavar="BACKEND",
            help=(
                "Clip video backend: 'auto' (default) uses MiniMax H3 when its "
                "workflows are installed — hybrid per-scene Ref2VA/FL2VA "
                "routing (native stereo audio replaces MMAudio foley — the "
                "foley build stage is then skipped); 'wan' pins the Wan 2.2 "
                "routes; 'minimax_h3' forces the H3 FL2VA keyframe route; "
                "'minimax_h3_ref2va' forces direct portrait animation "
                "(1+ reference, keyframe-free; falls back to Wan when the "
                "workflow is not installed)."
            ),
        ),
    ] = "auto",
    h3_model: Annotated[
        Literal["workflow", "prism", "nvfp4", "singularity"],
        typer.Option(
            "--h3-model",
            metavar="MODEL",
            help=(
                "MiniMax H3 Ref2VA checkpoint preset for the clips stage: "
                "'workflow' (default) renders whatever the on-disk ref2va "
                "workflow JSON carries; 'prism' / 'nvfp4' / 'singularity' "
                "pin the validated checkpoint plus its sampler, scheduler "
                "and step count (the render command carries the same "
                "presets plus matching sigma-shift knobs)."
            ),
        ),
    ] = "workflow",
    sigma_shift_video: Annotated[
        float | None,
        typer.Option(
            "--sigma-shift-video",
            metavar="VALUE",
            help=(
                "MiniMax H3 sigma-shift video strength for the clips stage "
                "(>= 0; continuum default 12.0; the render command carries "
                "the matching knob)."
            ),
        ),
    ] = None,
    sigma_shift_audio: Annotated[
        float | None,
        typer.Option(
            "--sigma-shift-audio",
            metavar="VALUE",
            help=(
                "MiniMax H3 sigma-shift audio strength for the clips stage "
                "(>= 0; continuum default 3.0; the render command carries "
                "the matching knob)."
            ),
        ),
    ] = None,
    candidates: Annotated[
        int,
        typer.Option(
            "--candidates",
            help=(
                "Best-of-N takes (1-5) for the HOOK and CLIMAX scenes (or "
                "every scene when the reel has <= 4 scenes; see `studio "
                "render --candidates`). Candidate 1 is auto-promoted; the "
                "review gallery at 02_clips/review_candidates.html and "
                "`studio pick` swap the winners."
            ),
        ),
    ] = 1,
    candidates_all: Annotated[
        bool,
        typer.Option(
            "--candidates-all",
            help=(
                "Extend --candidates to EVERY scene of the build instead of "
                "the HOOK/CLIMAX bookends. Costs N x the full-episode GPU "
                "budget."
            ),
        ),
    ] = False,
    upscale_clips: Annotated[
        bool,
        typer.Option(
            "--upscale-clips",
            help=(
                "Run the optional neural RealESRGAN x2 upscale over the "
                "rendered clips (workflows/video_upscale_api.json) after the "
                "clips stage. The assembly then prefers the upscaled clips; "
                "skipped with a warning when the workflow is not installed."
            ),
        ),
    ] = False,
    dialogue_engine: Annotated[
        Literal["tts", "h3_native"] | None,
        typer.Option(
            "--dialogue-engine",
            metavar="ENGINE",
            help=(
                "Voice engine for the episode (default: inherit the manifest's "
                "dialogue_engine). 'tts' renders the "
                "Qwen3-TTS narration before the clips; 'h3_native' lets "
                "MiniMax H3 synthesize dialogue + foley + ambience in one "
                "native audio track (official H3-Context-IR prompts with "
                "<d>[...]</d> tags) — the TTS and MMAudio foley stages are "
                "skipped and the assembly rides the clips' own audio. An "
                "explicit choice is persisted in the manifest."
            ),
        ),
    ] = None,
    foley_source: Annotated[
        Literal["auto", "mmaudio", "h3"],
        typer.Option(
            "--foley-source",
            metavar="SOURCE",
            help=(
                "Which sound-design source owns the foley bed: 'auto' "
                "(default) runs the MMAudio foley pass when its workflow is "
                "installed and no H3 native audio replaces it, otherwise "
                "keeps H3 native audio; 'mmaudio' always runs the MMAudio "
                "pass; 'h3' never runs it (H3 native audio is the foley "
                "source)."
            ),
        ),
    ] = "auto",
    music_track: Annotated[
        Path | None,
        typer.Option(
            "--music",
            exists=True,
            dir_okay=False,
            help=(
                "Explicit music track for the final assembly (overrides the "
                "00_music/ bed, the ACE-Step bed and the assets/music pick). "
                "Given this option the ACE-Step render stage is skipped."
            ),
        ),
    ] = None,
    no_music: Annotated[
        bool,
        typer.Option(
            "--no-music",
            help=(
                "Clean-audio build: skip the ACE-Step render AND the music "
                "bed entirely (no real bed, no synthesized drone/rain "
                "fallback). The reel keeps its audio tracks only — h3_native "
                "reels assemble with their native H3 audio."
            ),
        ),
    ] = False,
    native_audio_deharsh: Annotated[
        bool,
        typer.Option(
            "--native-audio-deharsh",
            help=(
                "Soften MiniMax H3 native-audio harshness in the final "
                "assembly (same flag on the assemble command)."
            ),
        ),
    ] = False,
    stop_after_images: Annotated[
        bool,
        typer.Option(
            "--stop-after-images",
            help=(
                "Render ONLY the keyframes (stage=images) and stop: review them "
                "with 'studio inspect', mark bad scenes needs_redo, then run "
                "build again to animate. No clips, foley, music, tts, subtitles "
                "or assembly."
            ),
        ),
    ] = False,
    no_cinema_grade: Annotated[
        bool,
        typer.Option(
            "--no-cinema-grade",
            help="Skip the Bloque 6 35mm grade in the final assembly.",
        ),
    ] = False,
    no_qa: Annotated[
        bool,
        typer.Option(
            "--no-qa",
            help=(
                "Skip the auto-QA keyframe audit (VLM defect check + one "
                "smart retry per failed keyframe)."
            ),
        ),
    ] = False,
    no_clip_qa: Annotated[
        bool,
        typer.Option(
            "--no-clip-qa",
            help=(
                "Skip the clip-level auto-QA (three-frame VLM defect check "
                "+ one smart retry per failed clip) after the clips stage."
            ),
        ),
    ] = False,
    supervise: Annotated[
        bool,
        typer.Option(
            "--supervise",
            help=(
                "Run the hybrid visual supervisor after the images stage "
                "(see 'studio render --supervise')."
            ),
        ),
    ] = False,
    previs_step: Annotated[
        bool,
        typer.Option(
            "--previs/--no-previs",
            help="Run FASE B 3D spatial pre-vis before rendering keyframes.",
        ),
    ] = False,
    depth_mode: Annotated[
        Literal["lite", "full"],
        typer.Option(
            "--depth-mode",
            help=(
                "FASE B depth-ControlNet model patch for character-less "
                "pre-vis keyframes: 'lite' (default) is the 8-step distilled "
                "ControlNet sheet the workflow installs, 'full' the "
                "full-quality variant."
            ),
        ),
    ] = "lite",
) -> None:
    """Run everything pending: images -> tts -> clips -> foley -> music -> subtitles -> assemble."""
    if not 1 <= candidates <= 5:
        raise typer.BadParameter(
            "--candidates must be between 1 and 5.",
            param_hint="--candidates",
        )
    if dialogue_engine is None:
        # No explicit choice: inherit the engine persisted in the manifest
        # (h3_native reels stay native across rebuilds; tts is the default).
        dialogue_engine = _load_manifest(project_dir).dialogue_engine
    if dialogue_engine == "h3_native":
        # Persist the engine choice FIRST: every downstream stage (clip render,
        # foley gate, assembly plan) reads manifest.dialogue_engine.
        manifest = _load_manifest(project_dir)
        if manifest.dialogue_engine != "h3_native":
            manifest.dialogue_engine = "h3_native"
            comfy.persist_manifest(project_dir, manifest)
            console.print(
                "[green]dialogue_engine=h3_native[/green] — MiniMax H3 will "
                "render dialogue + foley + ambience in one native audio track; "
                "TTS and MMAudio foley stages are skipped."
            )
    if previs_step:
        build_previs(project_dir)
    render(
        project_dir,
        stage="images",
        scene=None,
        force=stage_all,
        no_unload=no_unload,
        hq=hq,
        vace=vace,
        backend=backend,
        no_qa=no_qa,
        supervise=supervise,
        depth_mode=depth_mode,
    )
    if stop_after_images:
        console.print(
            "[green]Keyframes rendered.[/green] Review them with "
            "[bold]studio inspect projects/<slug>[/bold], mark bad scenes "
            "[bold]needs_redo[/bold], then run [bold]studio build[/bold] "
            "again to animate."
        )
        return
    # Cinema v5 exact TTS -> clip timing: the narration renders BEFORE the
    # clips so every clip route can size itself to the wav on disk
    # (comfy._effective_clip_duration = wav + NARRATION_TAIL_SEC). The
    # assembly's eff_dur then equals the clip length natively: the setpts
    # stretch ratio stays exactly 1.0 and clips play at native speed
    # (the levi_vs_beast_v5 slow-motion drift is gone).
    # H3 native A/V mode skips TTS entirely: MiniMax H3 synthesizes the
    # dialogue inside the clip's native audio track (H3-Context-IR prompts
    # with <d>[...]</d> tags), so there is no wav to render.
    if dialogue_engine != "h3_native":
        tts(project_dir, scene=None, force=stage_all, no_unload=no_unload)
    # MiniMax H3 renders each clip's NATIVE audio track (extracted as foley
    # during the render stage) on BOTH routes — FL2VA keyframe and Ref2VA
    # direct-portrait: with either H3 backend active the MMAudio foley pass
    # is redundant and must not run. Exception: the explicit --vace opt-in
    # keeps the Wan VACE source-segment route on v2v projects (clips carry no
    # native audio there), so the foley pass must still run.
    vace_route_active = False
    if vace:
        manifest = _load_manifest(project_dir)
        vace_route_active = (
            manifest.v2v_mode and comfy.vace_workflow_path() is not None
        )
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
        console.print(
            "[yellow]--dialogue-engine h3_native with no active H3 backend: "
            "clips will carry NO native audio (the Wan routes are silent) and "
            "the assembly will ride silent tracks. Install the H3 workflows or "
            "use --backend minimax_h3[_ref2va] (or plain tts mode).[/yellow]"
        )
    render(
        project_dir,
        stage="clips",
        scene=None,
        force=stage_all,
        no_unload=no_unload,
        hq=hq,
        vace=vace,
        backend=backend,
        no_clip_qa=no_clip_qa,
        upscale=upscale,
        candidates=candidates,
        candidates_all=candidates_all,
        h3_model=h3_model,
        sigma_shift_video=sigma_shift_video,
        sigma_shift_audio=sigma_shift_audio,
    )
    if upscale_clips:
        if comfy.video_upscale_workflow_path() is None:
            console.print(
                "[yellow]--upscale-clips requested but "
                "workflows/video_upscale_api.json is not installed - "
                "skipping the neural upscale stage.[/yellow]"
            )
        else:
            console.print("Neural clip upscale (RealESRGAN x2) ...")
            if not _run_upscale_stage(project_dir, force=stage_all, no_unload=no_unload):
                raise typer.Exit(code=1)
    # Foley source selection (--foley-source). 'auto' keeps the historical
    # behaviour: the MMAudio foley pass runs when its workflow is installed
    # AND no H3 backend is active (H3 clips carry native stereo audio that
    # replaces the foley pass on both H3 routes; the explicit --vace opt-in
    # keeps the Wan VACE source-segment route on v2v projects, whose clips
    # carry no native audio, so the foley pass must still run there).
    # 'mmaudio' always runs the MMAudio pass; 'h3' never does.
    # H3 native A/V mode NEVER runs MMAudio: the native track already owns
    # dialogue + foley + ambience, and a second sound-design layer on top of
    # it would double every hit and fight the baked-in lip-sync.
    run_foley = False
    if dialogue_engine == "h3_native":
        console.print(
            "[dim]dialogue_engine=h3_native: skipping the MMAudio foley pass "
            "(the H3 native audio track owns the full sound design).[/dim]"
        )
    elif foley_source == "auto":
        run_foley = comfy.mmaudio_workflow_path() is not None and not h3_active
    elif foley_source == "mmaudio":
        run_foley = comfy.mmaudio_workflow_path() is not None
        if not run_foley:
            console.print(
                "[yellow]--foley-source mmaudio requested but "
                "workflows/mmaudio_api.json is not installed - skipping the "
                "foley pass.[/yellow]"
            )
    else:  # h3
        if not h3_active:
            console.print(
                "[yellow]--foley-source h3 requested but no H3 backend is "
                "active - clips carry no native audio and no foley pass "
                "runs.[/yellow]"
            )
    if run_foley:
        # --foley-source mmaudio over an H3-active build must OVERWRITE the
        # foley bed even without --stage-all: the operator explicitly asked
        # for the MMAudio pass on a run that would otherwise skip it.
        foley(
            project_dir,
            scene=None,
            force=stage_all or (foley_source == "mmaudio" and h3_active),
            no_unload=no_unload,
        )
    if music_track is not None or no_music:
        # An explicit --music track or a clean-audio --no-music build owns the
        # soundtrack: the ACE-Step render stage never runs (a 00_music/ bed
        # takes the same exit via _music_pending).
        console.print(
            "[dim]build: skipping the ACE-Step music render "
            "("
            + ("explicit --music track" if music_track is not None else "--no-music")
            + ").[/dim]"
        )
    elif _music_pending(project_dir, stage_all=stage_all):
        music(project_dir, tags=None, lyrics=None, force=stage_all, no_unload=no_unload)
    subtitles(project_dir)
    assemble(
        project_dir,
        music=music_track,
        fast_nvenc=fast_nvenc,
        no_cinema_grade=no_cinema_grade,
        no_music=no_music,
        native_audio_deharsh=native_audio_deharsh,
    )
    console.print("[green]Build complete.[/green]")


@app.command("auth-tiktok")
def auth_tiktok() -> None:
    """Authorize TikTok via OAuth2 and store the local token (draft mode).

    With a local (127.0.0.1/localhost) redirect URI a temporary HTTP server
    catches the callback automatically. With an https:// redirect URI (Web
    platform, where TikTok Sandbox rejects localhost) the browser opens and you
    paste the final redirect URL back into the terminal.
    """
    settings = get_settings()

    def prompt_redirect(_expected_state: str) -> str:
        return typer.prompt("Paste the full redirect URL from your browser")

    prompt_fn = prompt_redirect if settings.tiktok_redirect_uri.startswith("https://") else None
    try:
        record = tiktok.authenticate_tiktok(settings, prompt_redirect_fn=prompt_fn)
    except tiktok.TikTokError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        Panel(
            "[green]TikTok authorized.[/green]\n"
            f"Token stored in [bold]{escape(str(settings.tiktok_token_file))}[/bold] "
            "(gitignored, owner-only permissions).\n"
            f"Scope: {escape(str(record.get('scope', tiktok.SCOPE)))}\n"
            "Next: [bold]studio upload projects/<slug>[/bold] to push a draft to your inbox.",
            title="TikTok auth",
            border_style="green",
        )
    )


@app.command("auth-youtube")
def auth_youtube() -> None:
    """Authorize YouTube via OAuth2 and store the local token.

    A temporary loopback HTTP server on ``YOUTUBE_REDIRECT_URI`` catches the
    Google callback automatically (the browser opens for the consent screen);
    tokens are stored owner-only and gitignored. ``access_type=offline`` makes
    Google return a refresh token so future uploads need no browser.
    """
    settings = get_settings()
    try:
        record = youtube.authenticate_youtube(settings)
    except youtube.YouTubeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(
        Panel(
            "[green]YouTube authorized.[/green]\n"
            f"Token stored in [bold]{escape(str(settings.youtube_token_file))}[/bold] "
            "(gitignored, owner-only permissions).\n"
            f"Scope: {escape(str(record.get('scope', youtube.SCOPE)))}\n"
            "Next: [bold]studio upload projects/<slug> --platform youtube[/bold].",
            title="YouTube auth",
            border_style="red",
        )
    )


@app.command("upload")
def upload(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
    video: Annotated[
        Path | None,
        typer.Option(
            "--video",
            exists=True,
            dir_okay=False,
            help="Explicit .mp4 to upload (defaults to the manifest draft).",
        ),
    ] = None,
    platform: Annotated[
        Literal["tiktok", "youtube", "all"],
        typer.Option(
            "--platform",
            help="Target platform: tiktok (default, inbox draft), youtube "
            "(Data API v3 resumable upload) or all (TikTok first, then YouTube).",
        ),
    ] = "tiktok",
    privacy: Annotated[
        Literal["private", "unlisted", "public"],
        typer.Option("--privacy", help="YouTube privacy status (publishAt requires private)."),
    ] = "private",
    category: Annotated[
        str,
        typer.Option("--category", help="YouTube categoryId (1 = Film & Animation)."),
    ] = "1",
    publish_at: Annotated[
        str | None,
        typer.Option(
            "--publish-at",
            help="YouTube ISO 8601 publish time, e.g. 2026-01-01T00:00:00Z (private only).",
        ),
    ] = None,
) -> None:
    """Upload the reel (TikTok inbox draft by default; YouTube via --platform)."""
    settings = get_settings()
    if platform in ("tiktok", "all"):
        _upload_tiktok(project_dir, video, settings)
    if platform in ("youtube", "all"):
        _upload_youtube(
            project_dir,
            video,
            settings,
            privacy=privacy,
            category_id=category,
            publish_at=publish_at,
        )


def _upload_tiktok(project_dir: Path, video: Path | None, settings) -> None:
    """TikTok inbox draft upload + the Rich report (historical behavior)."""
    try:
        result = tiktok.upload_draft(project_dir, video, settings=settings)
    except tiktok.TikTokAuthError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        console.print("[yellow]Tip: run [bold]studio auth-tiktok[/bold] first.[/yellow]")
        raise typer.Exit(code=1) from exc
    except tiktok.TikTokError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    table = Table(title="TikTok draft uploaded (NOT published)", show_header=False)
    table.add_row("Publish ID", str(result["publish_id"]))
    table.add_row("Status", str(result["status"]))
    table.add_row("Video", str(result["video_path"]))
    table.add_row("Title", str(result["title"]))
    table.add_row("Caption", str(result["caption"]))
    table.add_row("Hashtags", str(result["hashtags"]))
    table.add_row("CTA question", str(result["cta_comment_question"]))
    console.print(table)
    console.print(f"[yellow]{escape(str(result['aigc_reminder']))}[/yellow]")
    # Plain-text, border-free block for one-click copy into the TikTok upload form.
    console.print()
    console.print("--- Copy & paste description ---")
    console.print(escape(str(result["description_block"])))


def _upload_youtube(
    project_dir: Path,
    video: Path | None,
    settings,
    *,
    privacy: str,
    category_id: str,
    publish_at: str | None,
) -> None:
    """YouTube Data API v3 resumable upload + the Rich report."""
    try:
        result = youtube.upload_video(
            project_dir,
            video,
            privacy=privacy,
            category_id=category_id,
            publish_at=publish_at,
            settings=settings,
        )
    except youtube.YouTubeAuthError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        console.print("[yellow]Tip: run [bold]studio auth-youtube[/bold] first.[/yellow]")
        raise typer.Exit(code=1) from exc
    except youtube.YouTubeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    table = Table(title="YouTube upload complete", show_header=False)
    table.add_row("Video ID", str(result["video_id"]))
    table.add_row("URL", str(result["url"]))
    table.add_row("Studio URL", str(result["studio_url"]))
    table.add_row("Privacy", str(result["privacy_status"]))
    table.add_row(
        "Synthetic media",
        "yes (containsSyntheticMedia)" if result["contains_synthetic_media"] else "no",
    )
    console.print(table)


@app.command("h3-test")
def h3_test(
    script_file: Annotated[
        Path,
        typer.Option(
            "--script-file",
            exists=True,
            dir_okay=False,
            help=(
                "Official H3-Context-IR script: integrated_multimodal_description "
                "/ overall_soundscape / non_diegetic_music with <d>[...]</d> "
                "dialogue tags. Sent to MiniMax H3 verbatim."
            ),
        ),
    ],
    refs: Annotated[
        list[Path],
        typer.Option(
            "--refs",
            exists=True,
            dir_okay=False,
            help=(
                "Reference image(s): 1-9 portraits/plates for the Ref2VA route "
                "(default), or the keyframe + optional end frame with --fl2va. "
                "Repeatable."
            ),
        ),
    ],
    duration: Annotated[
        float,
        typer.Option(
            "--duration",
            min=4.0,
            max=15.0,
            help="Clip length in seconds (multi-shot blocks span 4-15 s).",
        ),
    ] = 10.0,
    aspect: Annotated[
        Literal["9:16", "16:9"],
        typer.Option("--aspect", help="Output aspect (H3 native sizes)."),
    ] = "16:9",
    out: Annotated[
        Path,
        typer.Option("--out", help="Destination .mp4 (native audio + lip-sync)."),
    ] = Path("h3_test.mp4"),
    hq: Annotated[
        bool,
        typer.Option(
            "--hq",
            help="Full-quality 20-step route (turbo LoRA OFF, 1.5x latent upscale).",
        ),
    ] = False,
    upscale: Annotated[
        bool | None,
        typer.Option(
            "--upscale/--no-upscale",
            help=(
                "Force the native latent upscale ON/OFF independent of --hq "
                "(default: follows --hq)."
            ),
        ),
    ] = None,
    fl2va: Annotated[
        bool,
        typer.Option(
            "--fl2va",
            help=(
                "Use the FL2VA keyframe workflow instead of Ref2VA: the first "
                "--refs image is the keyframe, an optional second one is the "
                "end frame (Auto-FLF2V)."
            ),
        ),
    ] = False,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Send an official H3-Context-IR multi-shot script straight to MiniMax H3.

    Standalone test harness for the h3_native dialogue engine — no project and
    no manifest needed: the script file is queued as-is against
    workflows/minimax_h3_ref2va_api.json (or minimax_h3_fl2va_api.json with
    --fl2va) and the rendered mp4 lands at --out with the native stereo audio
    and lip-sync H3 bakes in the same pass.
    """
    settings = get_settings()
    _comfy_preflight(settings)
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    script = script_file.read_text(encoding="utf-8")
    client = comfy.default_client()
    try:
        dest, seed = comfy.render_h3_script(
            script,
            refs,
            settings=settings,
            client=client,
            duration_sec=duration,
            aspect=aspect,
            hq=hq,
            fl2va=fl2va,
            upscale=upscale,
            dest=out,
        )
    except (RuntimeError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        client.close()
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    console.print(
        Panel(
            f"[green]H3 test clip rendered.[/green]\n"
            f"Output: [bold]{escape(str(dest))}[/bold]\n"
            f"Seed: {seed} | {duration:.1f}s | {aspect} | "
            f"{'HQ' if hq else 'fast'} | {'fl2va' if fl2va else 'ref2va'}\n"
            "Native stereo audio + lip-sync are baked into the mp4.",
            title="studio h3-test",
            border_style="green",
        )
    )


@app.command("continuum")
def continuum(
    project_dir: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Project directory (with manifest.json)."
        ),
    ],
    model: Annotated[
        Literal["fasth3", "prism"],
        typer.Option(
            "--model",
            help=(
                "Continuum model: 'fasth3' (VSA attention, 8 steps, default) or "
                "'prism' (Sol-Attn attention). Only the UNet and the attention "
                "selection change between the two."
            ),
        ),
    ] = "fasth3",
    seed: Annotated[
        int | None,
        typer.Option("--seed", min=0, help="Deterministic seed (default: random per run)."),
    ] = None,
    no_unload: Annotated[
        bool,
        typer.Option("--no-unload", help="Skip the Strata VRAM unload handshake."),
    ] = False,
) -> None:
    """Render ONE long continuous reel via H3 Continuum EZ (timeline_json).

    The whole manifest becomes a single timeline: every scene is one shot,
    the cast portraits/body sheets/environment plates share the nine-slot
    reference registry, and the H3 Continuum EZ engine renders the episode
    as one long streaming video with native stereo audio (no per-scene
    clips, no assembly of clip seams). A best-effort ``continuum_report.txt``
    (compiled prompts, shot geometry, warnings) lands next to the reel.
    """
    if comfy.continuum_workflow_path() is None:
        console.print(
            "[yellow]Continuum workflow not found "
            f"(workflows/{comfy.CONTINUUM_WORKFLOW}) - nothing to render.[/yellow]"
        )
        raise typer.Exit(code=0)
    settings = get_settings()
    _comfy_preflight(settings)
    manifest = comfy.load_manifest(project_dir)
    resolved_seed = seed if seed is not None else comfy._new_seed()
    if not no_unload:
        console.print("Unloading Strata from VRAM ...")
        vram.unload_strata(settings=settings)
    client = comfy.default_client()
    try:
        result = comfy.render_continuum_reel(
            project_dir,
            manifest,
            settings,
            client,
            model=model,
            seed=resolved_seed,
        )
    except (RuntimeError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        client.close()
    console.print("Freeing ComfyUI memory ...")
    vram.free_comfyui(settings=settings)
    console.print(
        Panel(
            f"[green]Continuum reel rendered.[/green]\n"
            f"Output: [bold]{escape(str(result))}[/bold]\n"
            f"Model: {model} | Seed: {resolved_seed} | "
            f"{len(manifest.scenes)} scenes | {manifest.aspect_ratio}\n"
            "One long continuous reel with native stereo audio; the "
            "best-effort continuum_report.txt lands next to it.",
            title="studio continuum",
            border_style="green",
        )
    )


@app.command()
def ui(
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address for the local Web UI server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Port for the local Web UI server."),
    ] = 8000,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open the browser once the server is up."),
    ] = True,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Auto-reload on source changes (development)."),
    ] = False,
) -> None:
    """Launch the local Studio Web UI (FastAPI backend + single-GPU job queue).

    Serves ``studio.api.create_app`` on http://host:port. Every GPU stage
    the UI triggers runs through ONE worker thread: jobs queue in order and
    never compete for the shared RTX 5090 VRAM (the AGENTS.md VRAM rule,
    enforced by ``studio.jobs.JobManager``). When ``web/dist/`` does not
    exist yet the root route reports the API is ready (Fase 2B builds the
    frontend).
    """
    import threading
    import webbrowser

    import uvicorn

    url = f"http://{host}:{port}"
    if open_browser:
        # Give uvicorn a moment to bind before pointing the browser at it.
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    console.print(
        Panel(
            f"[green]Studio Web UI starting on [bold]{escape(url)}[/bold][/green]\n"
            f"GPU jobs run ONE at a time (queue: studio.jobs.JobManager).\n"
            "Press CTRL+C to stop.",
            title="studio ui",
            border_style="green",
        )
    )
    uvicorn.run(
        "studio.api:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )
