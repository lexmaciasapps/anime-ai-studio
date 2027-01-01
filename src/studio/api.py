"""Local FastAPI backend for the Studio Web UI (Fase 2A).

``create_app(settings, job_manager)`` builds the local server that fronts the
whole pipeline for the browser UI (Fase 2B lives in ``web/``):

- **System**: ``GET /api/capabilities`` (the declarative catalog) and
  ``GET /api/health`` (services + the running job + queue length).
- **Projects**: listing with thumbnails, Director creation (queued — the LLM
  takes seconds), detail with the REAL on-disk file inventory, whitelisted
  PATCH edits (shared contract in :mod:`studio.edits`), validation and the
  ``revise_scenes`` feedback loop (queued).
- **Assets**: a Range-capable file server (``206 Partial Content`` so the
  ``<video>`` players seek instantly) plus Pillow-verified reference uploads,
  one-click body-sheet copies and ``00_music/`` bed uploads.
- **Pipeline actions**: every GPU stage is a ``JobManager`` job returning
  ``202 + JobRecord`` — the single-worker queue guarantees ONE job touches
  the shared RTX 5090 at a time (never a VRAM race). Best-of-N candidate
  promotion (``scenes/{id}/pick``) is synchronous: it is a file swap.
- **Job tracking**: ``GET /api/jobs`` polling and ``GET /api/jobs/{id}/events``
  SSE (``log``/``status``/``done`` events until the job finishes).
- **Frontend**: when ``web/dist/index.html`` exists the SPA is served with a
  catch-all fallback; otherwise ``/`` reports the API is ready.

Security: every project/file path is resolved INSIDE ``settings.projects_dir``
(path traversal and symlink escapes are rejected); uploads are verified
(Pillow images, ``MUSIC_EXTENSIONS`` audio). The server binds 127.0.0.1 by
default (``studio ui``) — it is a LOCAL tool, never exposed to the network.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import queue
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from studio import mcp_server
from studio.assemble import MUSIC_EXTENSIONS, PROJECT_MUSIC_SUBDIR
from studio.capabilities import _service_report, get_studio_capabilities
from studio.comfy import load_manifest
from studio.config import Settings, get_settings
from studio.director import revise_scenes
from studio.edits import lint_rows, update_project_manifest, update_scene_manifest
from studio.jobs import JobManager
from studio.linter import lint_manifest
from studio.refs import ensure_character_refs
from studio.subtitles import SUBTITLE_STYLES

#: Vite dev server (Fase 2B) + the local API itself.
_CORS_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:8000",
)

#: Image extensions accepted by ``refs/upload``.
_REF_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

#: Reference upload kinds -> ``00_refs/`` filename template.
_REF_KINDS = ("base", "real", "body", "env")

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _sse(event: dict[str, Any]) -> str:
    """One Server-Sent Events frame (``event:`` + JSON ``data:``)."""
    return f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"


def _safe_stem(name: str) -> str:
    """Filesystem-safe slug from an uploaded filename (no traversal, no dots)."""
    stem = Path(name).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned


def _rel_within(project_dir: Path, path: Path) -> str | None:
    """``path`` relative to ``project_dir`` when inside it, else ``None``."""
    try:
        return str(path.resolve().relative_to(project_dir.resolve()))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class CreateProjectBody(BaseModel):
    idea: str
    lang: str = "en"
    duration: int = 30
    slug: str | None = None
    style: str = "story"
    aspect: str = "9:16"
    subtitle_lang: str | None = None
    grade_preset: str = "none"
    subtitle_style: str = "karaoke"
    show_hook: bool = True
    letterbox: bool = False
    tiktok_frame: bool = False
    color_atmosphere: str = ""
    style_bible: str = ""
    dialogue_engine: str = "tts"
    refs_dir: str | None = None


class FromVideoBody(BaseModel):
    """POST /api/projects/from-video — mirrors ``mcp_server.create_from_video``."""

    source: str
    idea: str = ""
    slug: str | None = None
    start: str | None = None
    end: str | None = None
    lang: str = "ja"
    subtitle_lang: str | None = None
    aspect: str = "9:16"
    style: str = "story"
    strict_v2v: bool = False
    use_gemini: bool | None = None
    plan_json: str | None = None
    grade_preset: str = "none"
    subtitle_style: str = "karaoke"
    show_hook: bool = True
    letterbox: bool = False
    tiktok_frame: bool = False
    color_atmosphere: str = ""
    style_bible: str = ""
    dialogue_engine: str = "tts"


class ReviseBody(BaseModel):
    feedback: str
    scene_ids: list[int] | None = None


class CopyBodySheetBody(BaseModel):
    source_slug: str
    target_slug: str


class CastBody(BaseModel):
    character: str | None = None
    note: str | None = None
    body_sheets: bool = False
    force: bool = False
    no_unload: bool = False
    no_reconcile: bool = False
    rewrite_profiles: bool = False


class RenderBody(BaseModel):
    stage: str = "all"
    scene: int | None = None
    force: bool = False
    hq: bool = True
    upscale: bool | None = None
    video_backend: str = "auto"
    candidates: int = 1
    candidates_scope: Literal["bookends", "all"] = "bookends"
    h3_model: str = "workflow"
    auto_qa: bool = True
    auto_clip_qa: bool = True
    supervise: bool = False
    no_refs: bool = False
    web_refs: bool = True
    depth_mode: str = "lite"
    no_unload: bool = False
    no_reconcile: bool = False
    rewrite_profiles: bool = False


class SceneOptionalBody(BaseModel):
    """Shared body for the per-scene GPU stages (tts / foley / upscale)."""

    scene: int | None = None
    force: bool = False
    no_unload: bool = False


class MusicBody(BaseModel):
    tags: str | None = None
    lyrics: str | None = None
    force: bool = False
    no_unload: bool = False


class SubtitlesBody(BaseModel):
    style: str | None = None


class AssembleBody(BaseModel):
    music: str | None = None
    grade_preset: str | None = None
    letterbox: bool | None = None
    tiktok_frame: bool | None = None
    no_music: bool = False
    cinema_grade: bool = True
    fast_nvenc: bool = False


class BuildBody(BaseModel):
    stage_all: bool = False
    no_unload: bool = False
    fast_nvenc: bool = False
    hq: bool = False
    upscale: bool | None = None
    vace: bool = False
    backend: str = "auto"
    candidates: int = 1
    candidates_scope: Literal["bookends", "all"] = "bookends"
    h3_model: str = "workflow"
    upscale_clips: bool = False
    dialogue_engine: str | None = None
    foley_source: str = "auto"
    music: str | None = None
    no_music: bool = False
    stop_after_images: bool = False
    cinema_grade: bool = True
    auto_qa: bool = True
    auto_clip_qa: bool = True
    supervise: bool = False
    previs: bool = False
    depth_mode: str = "lite"


class ContinuumBody(BaseModel):
    model: str = "fasth3"
    seed: int | None = None
    no_unload: bool = False


class PrevisBody(BaseModel):
    apply_prompts: bool = True
    force: bool = False


class UploadTikTokBody(BaseModel):
    video: str | None = None


class UploadYouTubeBody(BaseModel):
    video: str | None = None
    privacy: str = "private"
    category_id: str = "1"
    publish_at: str | None = None


class PickBody(BaseModel):
    candidate: int


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(
    settings: Settings | None = None,
    job_manager: JobManager | None = None,
) -> FastAPI:
    """Build the Studio Web UI backend.

    Parameters
    ----------
    settings:
        Injected settings (tests); defaults to :func:`get_settings`.
    job_manager:
        Injected job queue (tests); defaults to a fresh single-worker
        :class:`~studio.jobs.JobManager`.
    """
    settings = settings or get_settings()
    jm = job_manager or JobManager()
    projects_root = settings.projects_dir.resolve()

    app = FastAPI(title="Anime AI Studio", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(_CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Boundary helpers
    # ------------------------------------------------------------------

    def resolve(project_id: str) -> Path:
        """Resolve a project INSIDE ``projects/`` or 404 (no traversal)."""
        candidate = Path(project_id)
        if not candidate.is_absolute():
            candidate = projects_root / candidate
        resolved = candidate.resolve()
        if (
            not resolved.is_relative_to(projects_root)
            or not (resolved / "manifest.json").is_file()
        ):
            msg = f"project not found: {project_id}"
            raise HTTPException(status_code=404, detail=msg)
        return resolved

    def submit_job(
        kind: str,
        project_id: str,
        func: Callable[..., dict],
        params: dict[str, Any],
    ) -> dict:
        """Queue ``func(project_id, **params)`` as a job; return the record.

        The job function emits start/finish markers around the real pipeline
        call; the worker captures warnings and serializes GPU access.
        """

        def run(emit: Callable[[str], None]) -> dict:
            emit(f"job {kind} started")
            result = func(project_id, **params)
            emit(f"job {kind} finished")
            return result

        record = jm.submit(kind=kind, project_id=project_id, fn=run, params=params)
        return record.to_dict()

    def _thumbnail_url(project_id: str, project_dir: Path, manifest: Any) -> str | None:
        """First existing keyframe URL, falling back to a cast portrait."""
        for scene in manifest.scenes:
            image = getattr(scene, "image_path", None)
            if not image:
                continue
            # ``image_path`` is normally project-relative ("01_images/scene_01.png");
            # resolve it against the project dir before the boundary check.
            candidate = Path(image) if Path(image).is_absolute() else (project_dir / image)
            rel = _rel_within(project_dir, candidate)
            if rel and (project_dir / rel).is_file():
                return f"/api/projects/{project_id}/files/{rel}"
        refs_dir = project_dir / "00_refs"
        if refs_dir.is_dir():
            for portrait in sorted(refs_dir.glob("*_real.png")):
                return f"/api/projects/{project_id}/files/00_refs/{portrait.name}"
        return None

    def _inventory(project_dir: Path) -> dict[str, Any]:
        """REAL on-disk inventory per pipeline folder (no manifest guessing)."""

        def names(subdir: str) -> list[str]:
            directory = project_dir / subdir
            if not directory.is_dir():
                return []
            return sorted(path.name for path in directory.iterdir() if path.is_file())

        ref_groups: dict[str, list[str]] = {"base": [], "real": [], "body": [], "env": []}
        refs_dir = project_dir / "00_refs"
        if refs_dir.is_dir():
            for path in sorted(refs_dir.iterdir()):
                if not path.is_file():
                    continue
                name = path.name
                if name.startswith("env_"):
                    ref_groups["env"].append(name)
                elif "_real." in name:
                    ref_groups["real"].append(name)
                elif "_body." in name:
                    ref_groups["body"].append(name)
                else:
                    ref_groups["base"].append(name)

        candidates_dir = project_dir / "02_clips" / "candidates"
        candidate_files: list[str] = []
        candidate_meta: list[str] = []
        if candidates_dir.is_dir():
            for path in sorted(candidates_dir.iterdir()):
                if not path.is_file():
                    continue
                if path.name.endswith("_meta.json"):
                    candidate_meta.append(path.name)
                else:
                    candidate_files.append(path.name)

        return {
            "00_refs": ref_groups,
            PROJECT_MUSIC_SUBDIR: names(PROJECT_MUSIC_SUBDIR),
            "01_images": names("01_images"),
            "02_clips": {
                "clips": names("02_clips"),
                "candidates": candidate_files,
                "candidate_meta": candidate_meta,
                "gallery": "review_candidates.html"
                if (project_dir / "02_clips" / "review_candidates.html").is_file()
                else None,
            },
            "03_audio": names("03_audio"),
            "04_subtitles": names("04_subtitles"),
            "05_output": names("05_output"),
        }

    # ------------------------------------------------------------------
    # 1. System: capabilities + health
    # ------------------------------------------------------------------

    @app.get("/api/capabilities")
    def capabilities(check_services: bool = False) -> dict[str, Any]:
        """The declarative capability catalog (``grade_looks`` included)."""
        return get_studio_capabilities(settings=settings, check_services=check_services)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Server + services state, the running job and the queue length."""
        current = jm.current_job()
        return {
            "status": "ok",
            "services": _service_report(settings),
            "current_job": current.to_dict() if current else None,
            "queued_jobs": jm.queue_length(),
        }

    # ------------------------------------------------------------------
    # 2. Projects
    # ------------------------------------------------------------------

    @app.get("/api/projects")
    def list_projects() -> dict[str, Any]:
        """Every project with its pipeline summary + UI display fields."""
        listing = mcp_server.list_episodes()
        rows: list[dict[str, Any]] = []
        for row in listing["episodes"]:
            if "error" in row:
                rows.append(row)
                continue
            project_dir = projects_root / row["project_id"]
            try:
                manifest = load_manifest(project_dir)
            except Exception:  # noqa: BLE001 -- listing must survive corrupt rows
                rows.append(row)
                continue
            row["style_mode"] = manifest.style_mode
            row["grade_preset"] = manifest.grade_preset
            row["tiktok_frame"] = manifest.tiktok_frame
            row["thumbnail_url"] = _thumbnail_url(row["project_id"], project_dir, manifest)
            rows.append(row)
        return {"projects_dir": str(projects_root), "projects": rows}

    @app.post("/api/projects", status_code=202)
    def create_project(body: CreateProjectBody) -> dict[str, Any]:
        """Queue the Director scaffolding (the LLM call takes seconds)."""
        params = body.model_dump()

        def run(emit: Callable[[str], None]) -> dict:
            emit(f"creating episode: {body.idea[:80]}")
            result = mcp_server.create_episode(**params)
            emit("episode created")
            return result

        record = jm.submit(
            kind="create_episode", project_id=params.get("slug") or "", fn=run, params=params
        )
        return record.to_dict()

    @app.post("/api/projects/from-video", status_code=202)
    def create_project_from_video(body: FromVideoBody) -> dict[str, Any]:
        """Queue the Bloque 7 v2v adaptation (download + VLM + Director take a while)."""
        params = body.model_dump()

        def run(emit: Callable[[str], None]) -> dict:
            emit(f"adapting video: {body.source[:120]}")
            result = mcp_server.create_from_video(**params)
            emit("video adaptation complete")
            return result

        record = jm.submit(
            kind="create_from_video",
            project_id=params.get("slug") or "",
            fn=run,
            params=params,
        )
        return record.to_dict()

    @app.get("/api/projects/{project_id}")
    def project_detail(project_id: str) -> dict[str, Any]:
        """Full manifest + lint + the REAL on-disk file inventory."""
        project_dir = resolve(project_id)
        manifest = load_manifest(project_dir)
        return {
            "project_id": manifest.project_id,
            "manifest": manifest.model_dump(mode="json"),
            "lint": lint_rows(lint_manifest(manifest)),
            "inventory": _inventory(project_dir),
            "thumbnail_url": _thumbnail_url(manifest.project_id, project_dir, manifest),
        }

    @app.patch("/api/projects/{project_id}")
    def patch_project(
        project_id: str, updates: Annotated[dict[str, Any], Body()]
    ) -> dict[str, Any]:
        """Whitelisted project-level edits (shared contract: studio.edits)."""
        project_dir = resolve(project_id)
        try:
            manifest, applied, issues = update_project_manifest(project_dir, updates)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "project_id": manifest.project_id,
            "updated": applied,
            "manifest": manifest.model_dump(mode="json"),
            "lint": lint_rows(issues),
        }

    @app.patch("/api/projects/{project_id}/scenes/{scene_id}")
    def patch_scene(
        project_id: str,
        scene_id: int,
        updates: Annotated[dict[str, Any], Body()],
    ) -> dict[str, Any]:
        """Whitelisted scene edits with ``needs_redo`` auto-marking."""
        project_dir = resolve(project_id)
        try:
            manifest, scene_dump, flipped, scene_issues = update_scene_manifest(
                project_dir, scene_id, updates
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "project_id": manifest.project_id,
            "scene": scene_dump,
            "auto_marked_needs_redo": flipped,
            "lint": lint_rows(scene_issues),
        }

    @app.post("/api/projects/{project_id}/validate")
    def validate_project(project_id: str) -> dict[str, Any]:
        """Manifest validation + full lint report (CPU, instant)."""
        resolve(project_id)
        return mcp_server.validate_episode(project_id)

    @app.post("/api/projects/{project_id}/revise", status_code=202)
    def revise_project(project_id: str, body: ReviseBody) -> dict[str, Any]:
        """Queue the Director feedback loop (``revise_scenes``)."""
        project_dir = resolve(project_id)

        def run(emit: Callable[[str], None]) -> dict[str, Any]:
            emit(f"revise: {body.feedback[:80]}")
            manifest = revise_scenes(project_dir, body.feedback, body.scene_ids)
            emit("revision saved")
            return {
                "project_id": manifest.project_id,
                "scene_ids": [scene.scene_id for scene in manifest.scenes],
            }

        record = jm.submit(
            kind="revise",
            project_id=project_id,
            fn=run,
            params={"feedback": body.feedback, "scene_ids": body.scene_ids},
        )
        return record.to_dict()

    # ------------------------------------------------------------------
    # 3. Assets: Range file server, reference + music uploads
    # ------------------------------------------------------------------

    @app.get("/api/projects/{project_id}/files/{rel_path:path}")
    def project_file(project_id: str, rel_path: str, request: Request) -> Response:
        """Serve any file inside the project with full HTTP Range support.

        ``206 Partial Content`` + ``Content-Range`` + ``Accept-Ranges: bytes``
        let the browser ``<video>`` players seek instantly; ``Cache-Control:
        no-cache`` guarantees a re-rendered frame is never served stale.
        """
        project_dir = resolve(project_id)
        target = (project_dir / rel_path).resolve()
        if not target.is_relative_to(project_dir) or not target.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        size = target.stat().st_size
        media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}

        range_header = request.headers.get("range")
        if range_header:
            spec = range_header.strip().lower()
            if not spec.startswith("bytes="):
                msg = "unsupported range unit"
                raise HTTPException(
                    status_code=416, detail=msg, headers={"Content-Range": f"bytes */{size}"}
                )
            span = spec[len("bytes=") :].split(",")[0].strip()
            start_text, _, end_text = span.partition("-")
            try:
                if start_text:
                    start = int(start_text)
                    end = int(end_text) if end_text else size - 1
                elif end_text:  # suffix range: the last N bytes
                    start = max(size - int(end_text), 0)
                    end = size - 1
                else:
                    raise ValueError("empty range")
            except ValueError:
                msg = "malformed range"
                raise HTTPException(
                    status_code=416, detail=msg, headers={"Content-Range": f"bytes */{size}"}
                ) from None
            if start >= size or end < start:
                msg = "range not satisfiable"
                raise HTTPException(
                    status_code=416, detail=msg, headers={"Content-Range": f"bytes */{size}"}
                )
            end = min(end, size - 1)
            with target.open("rb") as handle:
                handle.seek(start)
                data = handle.read(end - start + 1)
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            return Response(content=data, status_code=206, headers=headers, media_type=media_type)

        data = target.read_bytes()
        return Response(content=data, headers=headers, media_type=media_type)

    @app.post("/api/projects/{project_id}/refs/upload")
    async def upload_ref(
        project_id: str,
        file: Annotated[UploadFile, File()],
        slug: Annotated[str | None, Form()] = None,
        kind: Annotated[str, Form()] = "base",
        filename: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        """Save a Pillow-verified image into ``00_refs/`` (base/real/body/env)."""
        project_dir = resolve(project_id)
        if kind not in _REF_KINDS:
            raise HTTPException(
                status_code=422, detail=f"kind must be one of: {', '.join(_REF_KINDS)}"
            )
        source_name = slug or filename or file.filename or ""
        stem = _safe_stem(source_name)
        if not stem:
            raise HTTPException(status_code=422, detail="could not derive a slug from the upload")
        suffix = Path(filename or file.filename or "").suffix.lower()
        if suffix not in _REF_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"image extension must be one of: {', '.join(sorted(_REF_IMAGE_EXTENSIONS))}",
            )
        name = {
            "base": f"{stem}{suffix}",
            "real": f"{stem}_real{suffix}",
            "body": f"{stem}_body{suffix}",
            "env": f"env_{stem}{suffix}",
        }[kind]
        refs_dir = project_dir / "00_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        dest = refs_dir / name
        data = await file.read()
        dest.write_bytes(data)
        try:
            with Image.open(dest) as image:
                image.verify()
        except (UnidentifiedImageError, OSError, ValueError):
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422, detail="uploaded file is not a valid image"
            ) from None
        return {"path": f"00_refs/{name}", "kind": kind, "bytes": len(data)}

    @app.post("/api/projects/{project_id}/refs/copy-body-sheet")
    def copy_body_sheet(project_id: str, body: CopyBodySheetBody) -> dict[str, Any]:
        """One-click ``<source>_body.png`` -> ``<target>_body.png`` (no GPU)."""
        project_dir = resolve(project_id)
        source = _safe_stem(body.source_slug)
        target = _safe_stem(body.target_slug)
        if not source or not target:
            raise HTTPException(status_code=422, detail="slugs must contain usable characters")
        refs_dir = project_dir / "00_refs"
        source_path = refs_dir / f"{source}_body.png"
        if not source_path.is_file():
            raise HTTPException(
                status_code=404, detail=f"body sheet not found: {source_path.name}"
            )
        target_path = refs_dir / f"{target}_body.png"
        shutil.copy2(source_path, target_path)
        return {"path": f"00_refs/{target_path.name}", "copied_from": source_path.name}

    @app.post("/api/projects/{project_id}/music/upload")
    async def upload_music(
        project_id: str, file: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        """Save an operator-provided music bed into ``00_music/``."""
        project_dir = resolve(project_id)
        source_name = file.filename or "bed"
        suffix = Path(source_name).suffix.lower()
        if suffix not in MUSIC_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"music extension must be one of: {', '.join(sorted(MUSIC_EXTENSIONS))}",
            )
        stem = _safe_stem(source_name) or "bed"
        music_dir = project_dir / PROJECT_MUSIC_SUBDIR
        music_dir.mkdir(parents=True, exist_ok=True)
        dest = music_dir / f"{stem}{suffix}"
        data = await file.read()
        dest.write_bytes(data)
        return {"path": f"{PROJECT_MUSIC_SUBDIR}/{dest.name}", "bytes": len(data)}

    # ------------------------------------------------------------------
    # 4. Pipeline actions (queued; 202 + JobRecord)
    # ------------------------------------------------------------------

    @app.post("/api/projects/{project_id}/jobs/refs", status_code=202)
    def job_refs(project_id: str) -> dict[str, Any]:
        """Fetch the missing anime references into ``00_refs/``."""
        project_dir = resolve(project_id)

        def run(emit: Callable[[str], None]) -> dict[str, Any]:
            manifest = load_manifest(project_dir)
            characters = list(manifest.characters)
            if not characters:
                return {"refs": [], "detail": "no characters in the manifest"}
            emit(f"fetching references for: {', '.join(characters)}")
            context = getattr(manifest, "anime_series", "") or manifest.title
            results = ensure_character_refs(characters, project_dir, context=context)
            emit("reference fetch finished")
            return {
                "refs": [
                    {
                        "name": result.name,
                        "slug": result.slug,
                        "status": result.status,
                        "path": str(result.path) if result.path else None,
                        "source": result.source,
                        "detail": result.detail,
                    }
                    for result in results
                ]
            }

        record = jm.submit(kind="refs", project_id=project_id, fn=run, params={})
        return record.to_dict()

    @app.post("/api/projects/{project_id}/jobs/cast", status_code=202)
    def job_cast(project_id: str, body: CastBody) -> dict[str, Any]:
        """Live-action portraits from ``00_refs/`` (Qwen Edit)."""
        resolve(project_id)
        return submit_job("cast", project_id, mcp_server.cast_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/render", status_code=202)
    def job_render(project_id: str, body: RenderBody) -> dict[str, Any]:
        """Keyframes + clips through ComfyUI (stage: all|images|clips)."""
        resolve(project_id)
        kind = {"images": "render_images", "clips": "render_clips"}.get(body.stage, "render")
        return submit_job(kind, project_id, mcp_server.render_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/upscale", status_code=202)
    def job_upscale(project_id: str, body: SceneOptionalBody) -> dict[str, Any]:
        """RealESRGAN x2 refine pass over rendered clips."""
        resolve(project_id)
        return submit_job("upscale", project_id, mcp_server.upscale_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/tts", status_code=202)
    def job_tts(project_id: str, body: SceneOptionalBody) -> dict[str, Any]:
        """Qwen3-TTS narration."""
        resolve(project_id)
        return submit_job("tts", project_id, mcp_server.generate_tts, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/foley", status_code=202)
    def job_foley(project_id: str, body: SceneOptionalBody) -> dict[str, Any]:
        """Per-clip MMAudio foley."""
        resolve(project_id)
        return submit_job("foley", project_id, mcp_server.generate_foley, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/music", status_code=202)
    def job_music(project_id: str, body: MusicBody) -> dict[str, Any]:
        """ACE-Step original soundtrack bed."""
        resolve(project_id)
        return submit_job("music", project_id, mcp_server.generate_music, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/subtitles", status_code=202)
    def job_subtitles(project_id: str, body: SubtitlesBody) -> dict[str, Any]:
        """Karaoke/cinema subtitles (faster-whisper alignment)."""
        resolve(project_id)
        if body.style is not None and body.style not in SUBTITLE_STYLES:
            raise HTTPException(
                status_code=422,
                detail=f"style must be one of: {', '.join(SUBTITLE_STYLES)}",
            )
        return submit_job(
            "subtitles", project_id, mcp_server.generate_subtitles, {"style": body.style}
        )

    @app.post("/api/projects/{project_id}/jobs/assemble", status_code=202)
    def job_assemble(project_id: str, body: AssembleBody) -> dict[str, Any]:
        """FFmpeg final mix -> ``05_output/draft.mp4``."""
        resolve(project_id)
        return submit_job("assemble", project_id, mcp_server.assemble_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/build", status_code=202)
    def job_build(project_id: str, body: BuildBody) -> dict[str, Any]:
        """Full end-to-end pipeline (render -> audio -> assemble)."""
        resolve(project_id)
        return submit_job("build", project_id, mcp_server.build_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/continuum", status_code=202)
    def job_continuum(project_id: str, body: ContinuumBody) -> dict[str, Any]:
        """H3 Continuum EZ: one long continuous reel."""
        resolve(project_id)
        return submit_job("continuum", project_id, mcp_server.render_continuum, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/previs", status_code=202)
    def job_previs(project_id: str, body: PrevisBody) -> dict[str, Any]:
        """FASE B 3D spatial pre-vis (CPU-only)."""
        resolve(project_id)
        return submit_job("previs", project_id, mcp_server.previs_episode, body.model_dump())

    @app.post("/api/projects/{project_id}/jobs/upload-tiktok", status_code=202)
    def job_upload_tiktok(project_id: str, body: UploadTikTokBody) -> dict[str, Any]:
        """Push the draft to the TikTok inbox (publishing stays manual)."""
        resolve(project_id)
        return submit_job(
            "upload_tiktok", project_id, mcp_server.upload_draft, {"video": body.video}
        )

    @app.post("/api/projects/{project_id}/jobs/upload-youtube", status_code=202)
    def job_upload_youtube(project_id: str, body: UploadYouTubeBody) -> dict[str, Any]:
        """Upload the reel to YouTube (official Data API v3 resumable upload)."""
        resolve(project_id)
        return submit_job(
            "upload_youtube", project_id, mcp_server.upload_youtube, body.model_dump()
        )

    @app.post("/api/projects/{project_id}/scenes/{scene_id}/pick")
    def pick_candidate(project_id: str, scene_id: int, body: PickBody) -> dict[str, Any]:
        """Promote a Best-of-N candidate (synchronous file swap, no GPU)."""
        project_dir = resolve(project_id)
        try:
            result = mcp_server.pick_candidate(project_id, scene_id, body.candidate)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        manifest = load_manifest(project_dir)
        scene = next((item for item in manifest.scenes if item.scene_id == scene_id), None)
        scene_issues = [
            issue for issue in lint_manifest(manifest) if issue.scene_id == scene_id
        ]
        return {
            **result,
            "scene": scene.model_dump(mode="json") if scene else None,
            "lint": lint_rows(scene_issues),
        }

    # ------------------------------------------------------------------
    # 5. Job tracking (polling + SSE)
    # ------------------------------------------------------------------

    @app.get("/api/jobs")
    def list_jobs(project_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        """Job records newest-first, optionally filtered by project."""
        return {
            "jobs": [
                record.to_dict() for record in jm.list_jobs(project_id=project_id, limit=limit)
            ]
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        """One job record (logs, result, error)."""
        record = jm.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        return record.to_dict()

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        """SSE stream: ``log``/``status``/``done`` events until the job ends.

        Already-recorded logs are replayed on connect (a log emitted between
        subscribe and snapshot may appear twice — harmless for the
        append-only UI log); ``done`` always arrives exactly once per
        terminal state.
        """
        record = jm.get(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail="job not found")
        subscriber = jm.subscribe(job_id)
        assert subscriber is not None  # the record exists (checked above)

        async def stream():  # async generator of SSE frames
            try:
                for line in list(record.logs):
                    yield _sse({"type": "log", "message": line, "replay": True})
                while True:
                    if record.status in ("completed", "failed") and subscriber.empty():
                        yield _sse(
                            {"type": "done", "status": record.status, "error": record.error}
                        )
                        return
                    try:
                        event = await asyncio.to_thread(subscriber.get, True, 5)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    yield _sse(event)
                    if event.get("type") == "done":
                        return
            finally:
                jm.unsubscribe(job_id, subscriber)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # 6. Frontend (Fase 2B): serve web/dist when it exists
    # ------------------------------------------------------------------

    dist_dir = _REPO_ROOT / "web" / "dist"
    if (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> Response:
            """Static file when it exists, ``index.html`` for SPA routes."""
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="not found")
            candidate = (dist_dir / full_path).resolve() if full_path else dist_dir / "index.html"
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir.resolve()):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        def api_ready() -> dict[str, str]:
            """No frontend built yet: report the API is live."""
            return {
                "api": "ready",
                "message": (
                    "Studio API is live. Build the Web UI (Fase 2B) with "
                    "`npm run build` in web/ and restart to serve it."
                ),
            }

    return app
