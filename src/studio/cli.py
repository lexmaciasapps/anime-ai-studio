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

from studio.config import get_settings
from studio.director import DirectorError, generate_manifest, scaffold_project_dir
from studio.schemas import AssetStatus, ProjectManifest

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


@app.command()
def new(
    idea: Annotated[str, typer.Option("--idea", help="Creative idea for the reel.")],
    lang: Annotated[
        Literal["en", "es"],
        typer.Option("--lang", help="Reel language for narration, caption, hook and CTA."),
    ] = "en",
    duration: Annotated[
        int,
        typer.Option("--duration", min=15, max=95, help="Target duration in seconds (15-95)."),
    ] = 30,
    slug: Annotated[
        str | None,
        typer.Option("--slug", help="Optional project slug ([a-z0-9_]+)."),
    ] = None,
) -> None:
    """Generate a new episode project with the Director agent."""
    settings = get_settings()
    console.print(
        Panel(
            f"LLM: [bold]{escape(settings.llm_model)}[/bold] @ {escape(settings.llm_base_url)}\n"
            f"Idea: {escape(idea)}",
            title="studio new",
            expand=False,
        )
    )
    try:
        manifest = generate_manifest(idea, language=lang, duration=duration, slug=slug)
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
def validate(
    project_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="Project directory (with manifest.json)."),
    ],
) -> None:
    """Validate a project's manifest.json against the ProjectManifest schema."""
    manifest = _load_manifest(project_dir)
    total = sum(scene.duration_sec for scene in manifest.scenes)
    console.print(f"[green]OK[/green] {escape(manifest.project_id)}: manifest is valid")
    console.print(f"  title: {escape(manifest.title)}")
    console.print(f"  scenes: {len(manifest.scenes)}")
    console.print(f"  total duration: {total:.1f}s (target {manifest.target_duration_sec}s)")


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
