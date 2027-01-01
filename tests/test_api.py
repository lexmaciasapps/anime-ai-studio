"""Studio Web UI API suite (Fase 2A).

100% offline: every GPU/LLM/network dependency is mocked or monkeypatched,
every project lives under ``tmp_path``. No ComfyUI, no Strata, no downloads.

Covers the whole ``studio.api`` surface:

1. System: ``/api/capabilities`` (catalog + ``grade_looks``), ``/api/health``
   (services + running job + queue length), CORS for the Vite dev origin.
2. Projects: listing, detail (manifest + lint + REAL on-disk inventory),
   whitelisted PATCH edits (shared ``studio.edits`` contract: immutable /
   unknown / invalid rejection, ``style_bible`` resolution), validation and
   the queued ``revise`` feedback loop.
3. Assets: Range-capable file server (206/Content-Range/416/no-cache, no
   traversal), Pillow-verified reference uploads (base/real/body/env),
   one-click body-sheet copies, ``00_music/`` bed uploads.
4. Pipeline jobs: every GPU stage returns 202 + a JobRecord and runs through
   the single-worker queue (mcp_server tools mocked); synchronous candidate
   pick; job listing/get/filter; SSE replay + ``done``.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import studio.api as api_module
from studio import mcp_server
from studio.api import create_app
from studio.comfy import load_manifest
from studio.config import Settings
from studio.jobs import JobManager

DEAD_COMFYUI_URL = "http://127.0.0.1:1"
DEAD_LLM_URL = "http://127.0.0.1:1/v1"


# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------


def make_settings(projects_dir: Path, **overrides: Any) -> Settings:
    """Settings that never read the repo .env and point at dead services."""
    values: dict[str, Any] = {
        "_env_file": None,
        "comfyui_url": DEAD_COMFYUI_URL,
        "llm_base_url": DEAD_LLM_URL,
    }
    values.update(overrides)
    return Settings(projects_dir=projects_dir, **values)


def make_scene(**overrides: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "duration_sec": 3.75,
        "narration_text": "",
        "image_prompt": "gritty 35mm live-action frame, rain-soaked ruins at dusk",
        "motion_prompt": "slow push in, floating dust",
        "camera_movement": "static",
        "sfx_cue": "wind",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict[str, Any]:
    """Valid manifest dict: 4 tts scenes (the schema floor) summing to 15.0s."""
    manifest: dict[str, Any] = {
        "project_id": "ui_api_ep",
        "title": "Web UI Episode",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "hook",
        "caption": "Web UI unit-test reel.",
        "hashtags": ["ui", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "characters": [],
        "character_profiles": {},
        "scenes": [make_scene(scene_id=scene_id) for scene_id in range(1, 5)],
    }
    manifest.update(overrides)
    return manifest


def write_project(projects_dir: Path, manifest_dict: dict, name: str = "ui_api_ep") -> Path:
    """Create ``projects_dir/<name>/manifest.json`` and return the dir."""
    project = projects_dir / name
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(manifest_dict, indent=2), encoding="utf-8"
    )
    return project


def png_bytes() -> bytes:
    """A real 8x8 PNG (Pillow-verified by the upload endpoint)."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def wait_for_job(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    """Poll ``GET /api/jobs/{id}`` until the worker reaches a terminal state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} never finished")


@pytest.fixture
def projects_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "projects"
    directory.mkdir()
    return directory


@pytest.fixture
def settings(projects_dir: Path) -> Settings:
    return make_settings(projects_dir)


@pytest.fixture
def job_manager():
    manager = JobManager()
    yield manager
    manager.shutdown()


@pytest.fixture
def app(settings: Settings, job_manager: JobManager, monkeypatch: pytest.MonkeyPatch):
    # The wrapped mcp_server tools resolve projects through their own
    # get_settings(): route them at the same tmp tree the API uses.
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    return create_app(settings=settings, job_manager=job_manager)


@pytest.fixture
def client(app) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def project(projects_dir: Path) -> Path:
    return write_project(projects_dir, make_manifest())


# ---------------------------------------------------------------------------
# 1. System: capabilities + health + CORS
# ---------------------------------------------------------------------------


class TestCapabilitiesAndHealth:
    def test_capabilities_returns_catalog_with_grade_looks(self, client):
        response = client.get("/api/capabilities?check_services=false")
        assert response.status_code == 200
        data = response.json()
        assert "dialogue_engines" in data
        assert "grade_looks" in data
        assert data["grade_looks"], "grade_looks must describe the grade presets"

    def test_health_shape(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["current_job"] is None
        assert data["queued_jobs"] == 0
        assert "services" in data

    def test_cors_allows_vite_origin(self, client):
        response = client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:5173"}
        )
        assert (
            response.headers.get("access-control-allow-origin")
            == "http://127.0.0.1:5173"
        )


# ---------------------------------------------------------------------------
# 2. Projects: listing, detail, PATCH edits, validate, revise
# ---------------------------------------------------------------------------


class TestProjectsListingAndDetail:
    def test_list_projects_includes_manifest_summary(self, client, project):
        response = client.get("/api/projects")
        assert response.status_code == 200
        data = response.json()
        rows = {row["project_id"]: row for row in data["projects"]}
        assert "ui_api_ep" in rows
        assert rows["ui_api_ep"]["title"] == "Web UI Episode"
        assert "thumbnail_url" in rows["ui_api_ep"]

    def test_detail_returns_manifest_lint_inventory(self, client, project):
        response = client.get("/api/projects/ui_api_ep")
        assert response.status_code == 200
        data = response.json()
        assert data["project_id"] == "ui_api_ep"
        assert data["manifest"]["title"] == "Web UI Episode"
        assert isinstance(data["lint"], list)
        inventory = data["inventory"]
        for folder in ("00_refs", "00_music", "01_images", "03_audio"):
            assert folder in inventory
        assert inventory["01_images"] == []
        assert set(inventory["02_clips"]) == {
            "clips",
            "candidates",
            "candidate_meta",
            "gallery",
        }

    def test_detail_unknown_project_404(self, client, project):
        response = client.get("/api/projects/nope_not_here")
        assert response.status_code == 404

    def test_detail_rejects_traversal_and_absolute_paths(self, client, project):
        # Encoded "../" must not escape projects/ (Starlette decodes path
        # params AFTER routing, so the boundary check in resolve() runs).
        assert client.get("/api/projects/%2E%2E%2Fsecret").status_code == 404
        assert client.get("/api/projects/%2Fetc").status_code == 404

    def test_thumbnail_url_resolves_relative_keyframe(self, client, project):
        # ``image_path`` is normally project-relative ("01_images/scene_01.png"):
        # the listing/detail thumbnail must resolve it against the project dir.
        manifest_path = project / "manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["scenes"][0]["image_path"] = "01_images/scene_01.png"
        manifest_path.write_text(json.dumps(data), encoding="utf-8")
        images = project / "01_images"
        images.mkdir()
        (images / "scene_01.png").write_bytes(png_bytes())

        expected = "/api/projects/ui_api_ep/files/01_images/scene_01.png"
        detail = client.get("/api/projects/ui_api_ep")
        assert detail.status_code == 200
        assert detail.json()["thumbnail_url"] == expected
        rows = {
            row["project_id"]: row
            for row in client.get("/api/projects").json()["projects"]
        }
        assert rows["ui_api_ep"]["thumbnail_url"] == expected


class TestProjectPatch:
    def test_patch_title_persists(self, client, project):
        response = client.patch("/api/projects/ui_api_ep", json={"title": "New Title"})
        assert response.status_code == 200
        assert response.json()["updated"]["title"] == "New Title"
        on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        assert on_disk["title"] == "New Title"

    def test_patch_rejects_immutable_project_id(self, client, project):
        response = client.patch(
            "/api/projects/ui_api_ep", json={"project_id": "hijack"}
        )
        assert response.status_code == 422
        assert "immutable" in response.json()["detail"]

    def test_patch_rejects_unknown_field(self, client, project):
        response = client.patch("/api/projects/ui_api_ep", json={"nope": 1})
        assert response.status_code == 422
        assert "unknown project field" in response.json()["detail"]

    def test_patch_rejects_invalid_value_and_leaves_manifest(self, client, project):
        response = client.patch(
            "/api/projects/ui_api_ep", json={"target_duration_sec": 5.0}
        )
        assert response.status_code == 422
        on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        assert on_disk["target_duration_sec"] == 15.0  # nothing persisted

    def test_patch_style_bible_resolution(self, client, project):
        ok = client.patch(
            "/api/projects/ui_api_ep", json={"style_bible": "dark_anime_35mm"}
        )
        assert ok.status_code == 200
        unknown = client.patch(
            "/api/projects/ui_api_ep", json={"style_bible": "no_such_bible"}
        )
        assert unknown.status_code == 422
        empty = client.patch("/api/projects/ui_api_ep", json={"style_bible": ""})
        assert empty.status_code == 200

    def test_patch_capa1_fields_accepted(self, client, project):
        # Capa 1 polish: music_start_sec / combat_rules / cast dicts are now
        # editable through the shared contract (no more "unknown field").
        response = client.patch(
            "/api/projects/ui_api_ep",
            json={"music_start_sec": 3.5, "character_states": {}},
        )
        assert response.status_code == 200
        assert response.json()["updated"]["music_start_sec"] == 3.5


class TestScenePatch:
    def test_image_prompt_marks_needs_redo_and_cascades_clip(
        self, client, project
    ):
        response = client.patch(
            "/api/projects/ui_api_ep/scenes/2",
            json={"image_prompt": "a darker frame, rain-soaked ruins at midnight"},
        )
        assert response.status_code == 200
        flipped = response.json()["auto_marked_needs_redo"]
        assert "image_status" in flipped
        assert "clip_status" in flipped  # keyframe re-render invalidates the clip
        assert response.json()["scene"]["image_status"] == "needs_redo"

    def test_narration_marks_audio_only(self, client, project):
        response = client.patch(
            "/api/projects/ui_api_ep/scenes/1",
            json={"narration_text": "new line"},
        )
        assert response.status_code == 200
        flipped = response.json()["auto_marked_needs_redo"]
        assert flipped == ["audio_status"]

    def test_explicit_status_not_overwritten(self, client, project):
        response = client.patch(
            "/api/projects/ui_api_ep/scenes/1",
            json={"image_prompt": "an alternate keyframe, storm clouds gathering", "image_status": "rendered"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["auto_marked_needs_redo"] == []
        assert data["scene"]["image_status"] == "rendered"

    def test_missing_scene_422(self, client, project):
        response = client.patch(
            "/api/projects/ui_api_ep/scenes/99", json={"narration_text": "x"}
        )
        assert response.status_code == 422


class TestValidationAndRevise:
    def test_validate_ok(self, client, project):
        response = client.post("/api/projects/ui_api_ep/validate")
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data["errors"] == []
        assert data["scene_count"] == 4

    def test_revise_job_completes(self, client, project, monkeypatch):
        revises: list[tuple] = []

        def fake_revise(project_dir, feedback, scene_ids=None):
            revises.append((str(project_dir), feedback, scene_ids))
            return load_manifest(project_dir)

        monkeypatch.setattr(api_module, "revise_scenes", fake_revise)
        response = client.post(
            "/api/projects/ui_api_ep/revise",
            json={"feedback": "make scene 2 darker"},
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert data["result"]["project_id"] == "ui_api_ep"
        assert revises and revises[0][1] == "make scene 2 darker"

    def test_revise_unknown_project_404(self, client, project):
        response = client.post(
            "/api/projects/ghost/revise", json={"feedback": "x"}
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# 3. Assets: file server, reference uploads, body sheets, music uploads
# ---------------------------------------------------------------------------


class TestFileServer:
    def test_serve_full_file_with_no_cache(self, client, project):
        images = project / "01_images"
        images.mkdir()
        payload = png_bytes()
        (images / "scene_01.png").write_bytes(payload)
        response = client.get("/api/projects/ui_api_ep/files/01_images/scene_01.png")
        assert response.status_code == 200
        assert response.content == payload
        assert response.headers["cache-control"] == "no-cache"
        assert response.headers["accept-ranges"] == "bytes"

    def test_serve_range_206(self, client, project):
        images = project / "01_images"
        images.mkdir()
        payload = bytes(range(50))
        (images / "clip.bin").write_bytes(payload)
        url = "/api/projects/ui_api_ep/files/01_images/clip.bin"
        first = client.get(url, headers={"Range": "bytes=0-9"})
        assert first.status_code == 206
        assert first.content == payload[:10]
        assert first.headers["content-range"] == f"bytes 0-9/{len(payload)}"
        last = client.get(url, headers={"Range": "bytes=-5"})
        assert last.status_code == 206
        assert last.content == payload[-5:]
        assert last.headers["content-range"] == f"bytes 45-49/{len(payload)}"

    def test_unsatisfiable_range_416(self, client, project):
        images = project / "01_images"
        images.mkdir()
        (images / "clip.bin").write_bytes(b"0123456789")
        response = client.get(
            "/api/projects/ui_api_ep/files/01_images/clip.bin",
            headers={"Range": "bytes=999999-"},
        )
        assert response.status_code == 416
        assert response.headers["content-range"] == "bytes */10"

    def test_serve_traversal_404(self, client, project):
        response = client.get(
            "/api/projects/ui_api_ep/files/%2E%2E%2Fmanifest.json"
        )
        assert response.status_code == 404

    def test_serve_missing_404(self, client, project):
        response = client.get("/api/projects/ui_api_ep/files/01_images/nope.png")
        assert response.status_code == 404


class TestRefUpload:
    def test_upload_base_and_real_kinds(self, client, project):
        base = client.post(
            "/api/projects/ui_api_ep/refs/upload",
            files={"file": ("ref.png", io.BytesIO(png_bytes()), "image/png")},
            data={"slug": "kael", "kind": "base"},
        )
        assert base.status_code == 200
        assert base.json()["path"] == "00_refs/kael.png"
        assert (project / "00_refs" / "kael.png").is_file()
        real = client.post(
            "/api/projects/ui_api_ep/refs/upload",
            files={"file": ("ref.png", io.BytesIO(png_bytes()), "image/png")},
            data={"slug": "kael", "kind": "real"},
        )
        assert real.json()["path"] == "00_refs/kael_real.png"
        assert (project / "00_refs" / "kael_real.png").is_file()

    def test_upload_rejects_bad_extension(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/refs/upload",
            files={"file": ("note.txt", io.BytesIO(b"hi"), "text/plain")},
            data={"slug": "kael", "kind": "base"},
        )
        assert response.status_code == 422

    def test_upload_rejects_invalid_image_and_cleans_up(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/refs/upload",
            files={"file": ("bad.png", io.BytesIO(b"not an image"), "image/png")},
            data={"slug": "kael", "kind": "base"},
        )
        assert response.status_code == 422
        refs = project / "00_refs"
        assert not refs.exists() or list(refs.iterdir()) == []

    def test_upload_derives_slug_from_filename(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/refs/upload",
            files={"file": ("cool_guy.png", io.BytesIO(png_bytes()), "image/png")},
            data={"kind": "base"},
        )
        assert response.status_code == 200
        assert response.json()["path"] == "00_refs/cool_guy.png"

    def test_copy_body_sheet(self, client, project):
        refs = project / "00_refs"
        refs.mkdir()
        (refs / "hero_body.png").write_bytes(png_bytes())
        ok = client.post(
            "/api/projects/ui_api_ep/refs/copy-body-sheet",
            json={"source_slug": "hero", "target_slug": "villain"},
        )
        assert ok.status_code == 200
        assert (refs / "villain_body.png").is_file()
        missing = client.post(
            "/api/projects/ui_api_ep/refs/copy-body-sheet",
            json={"source_slug": "ghost", "target_slug": "x"},
        )
        assert missing.status_code == 404


class TestMusicUpload:
    def test_upload_mp3_to_00_music(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/music/upload",
            files={"file": ("bed.mp3", io.BytesIO(b"ID3fake"), "audio/mpeg")},
        )
        assert response.status_code == 200
        assert response.json()["path"] == "00_music/bed.mp3"
        assert (project / "00_music" / "bed.mp3").is_file()

    def test_upload_rejects_exe(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/music/upload",
            files={"file": ("virus.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# 4. Pipeline jobs (mcp_server tools mocked: no GPU, no LLM)
# ---------------------------------------------------------------------------


class TestPipelineJobs:
    def test_cast_job_mocked(self, client, project, monkeypatch):
        calls: list[tuple] = []

        def fake_cast(project_id, **kwargs):
            calls.append((project_id, kwargs))
            return {"project_id": project_id, "cast": 0}

        monkeypatch.setattr(mcp_server, "cast_episode", fake_cast)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/cast",
            json={"character": "Kael", "note": "younger face"},
        )
        assert response.status_code == 202
        record = response.json()
        assert record["kind"] == "cast"
        data = wait_for_job(client, record["job_id"])
        assert data["status"] == "completed"
        assert data["result"] == {"project_id": "ui_api_ep", "cast": 0}
        assert calls and calls[0][0] == "ui_api_ep"
        assert calls[0][1]["character"] == "Kael"
        assert calls[0][1]["note"] == "younger face"

    def test_tts_job_forwards_scene(self, client, project, monkeypatch):
        calls: list[dict] = []

        def fake_tts(project_id, **kwargs):
            calls.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(mcp_server, "generate_tts", fake_tts)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/tts", json={"scene": 2, "force": True}
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert calls and calls[0]["scene"] == 2 and calls[0]["force"] is True

    def test_render_stage_kinds(self, client, project, monkeypatch):
        monkeypatch.setattr(
            mcp_server, "render_episode", lambda project_id, **kw: {"ok": True}
        )
        for stage, kind in (
            ("images", "render_images"),
            ("clips", "render_clips"),
            ("all", "render"),
        ):
            response = client.post(
                "/api/projects/ui_api_ep/jobs/render", json={"stage": stage}
            )
            assert response.status_code == 202
            assert response.json()["kind"] == kind

    def test_render_candidates_scope_forwarding(self, client, project, monkeypatch):
        """The candidates_scope body field (RenderBody/BuildBody) defaults to
        "bookends", forwards "all" to render_episode, and rejects anything
        else with 422 before the job queue."""
        from pydantic import ValidationError

        from studio.api import BuildBody, RenderBody

        assert RenderBody().candidates_scope == "bookends"
        assert BuildBody().candidates_scope == "bookends"
        assert RenderBody(candidates_scope="all").model_dump()["candidates_scope"] == "all"
        with pytest.raises(ValidationError):
            RenderBody(candidates_scope="everybody")
        with pytest.raises(ValidationError):
            BuildBody(candidates_scope="everybody")

        calls: list[dict] = []

        def fake_render(project_id, **kwargs):
            calls.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(mcp_server, "render_episode", fake_render)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/render",
            json={"candidates": 3, "candidates_scope": "all"},
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert calls and calls[0]["candidates_scope"] == "all"
        assert calls[0]["candidates"] == 3
        # Default body: the bookends heuristic stays the default.
        response = client.post("/api/projects/ui_api_ep/jobs/render", json={})
        assert response.status_code == 202
        wait_for_job(client, response.json()["job_id"])
        assert calls[-1]["candidates_scope"] == "bookends"
        # A bad scope never reaches the job queue.
        bad = client.post(
            "/api/projects/ui_api_ep/jobs/render",
            json={"candidates_scope": "everybody"},
        )
        assert bad.status_code == 422

    def test_subtitles_style_validation(self, client, project, monkeypatch):
        monkeypatch.setattr(
            mcp_server, "generate_subtitles", lambda project_id, **kw: {"ok": True}
        )
        bad = client.post(
            "/api/projects/ui_api_ep/jobs/subtitles", json={"style": "disco"}
        )
        assert bad.status_code == 422
        good = client.post(
            "/api/projects/ui_api_ep/jobs/subtitles", json={"style": "cinema"}
        )
        assert good.status_code == 202

    def test_build_job_mocked(self, client, project, monkeypatch):
        calls: list[dict] = []

        def fake_build(project_id, **kwargs):
            calls.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(mcp_server, "build_episode", fake_build)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/build", json={"stage_all": True}
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert calls and calls[0]["stage_all"] is True

    def test_upload_tiktok_job_mocked(self, client, project, monkeypatch):
        calls: list[dict] = []

        def fake_upload(project_id, video=None):
            calls.append({"video": video})
            return {"ok": True}

        monkeypatch.setattr(mcp_server, "upload_draft", fake_upload)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/upload-tiktok", json={"video": None}
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert calls == [{"video": None}]

    def test_upload_youtube_job_mocked(self, client, project, monkeypatch):
        calls: list[dict] = []

        def fake_upload(project_id, **kwargs):
            calls.append(kwargs)
            return {"ok": True}

        monkeypatch.setattr(mcp_server, "upload_youtube", fake_upload)
        response = client.post(
            "/api/projects/ui_api_ep/jobs/upload-youtube",
            json={"privacy": "unlisted", "category_id": "22"},
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert calls == [
            {
                "video": None,
                "privacy": "unlisted",
                "category_id": "22",
                "publish_at": None,
            }
        ]

    def test_jobs_list_get_and_filter(self, client, project, monkeypatch):
        monkeypatch.setattr(
            mcp_server, "cast_episode", lambda project_id, **kw: {"ok": True}
        )
        monkeypatch.setattr(
            mcp_server, "generate_tts", lambda project_id, **kw: {"ok": True}
        )
        first = client.post("/api/projects/ui_api_ep/jobs/cast", json={})
        second = client.post("/api/projects/ui_api_ep/jobs/tts", json={})
        wait_for_job(client, first.json()["job_id"])
        wait_for_job(client, second.json()["job_id"])

        listing = client.get("/api/jobs").json()["jobs"]
        assert len(listing) >= 2
        assert all(job["project_id"] == "ui_api_ep" for job in listing)
        filtered = client.get(
            "/api/jobs", params={"project_id": "other_ep"}
        ).json()["jobs"]
        assert filtered == []
        one = client.get(f"/api/jobs/{first.json()['job_id']}")
        assert one.status_code == 200
        assert one.json()["kind"] == "cast"
        assert client.get("/api/jobs/deadbeef").status_code == 404


class TestSSE:
    def test_sse_replays_logs_then_done(self, client, project, monkeypatch):
        monkeypatch.setattr(
            mcp_server, "cast_episode", lambda project_id, **kw: {"ok": True}
        )
        response = client.post("/api/projects/ui_api_ep/jobs/cast", json={})
        job_id = response.json()["job_id"]
        finished = wait_for_job(client, job_id)
        assert finished["status"] == "completed"

        events = client.get(f"/api/jobs/{job_id}/events")
        assert events.status_code == 200
        assert "text/event-stream" in events.headers["content-type"]
        body = events.text
        assert "job cast started" in body
        assert "job cast finished" in body
        assert '"type": "done"' in body
        assert '"status": "completed"' in body

    def test_sse_unknown_job_404(self, client):
        assert client.get("/api/jobs/deadbeef/events").status_code == 404


# ---------------------------------------------------------------------------
# 5. Candidate pick (synchronous file swap)
# ---------------------------------------------------------------------------


class TestPickCandidate:
    def _seed_candidates(self, project: Path) -> None:
        cand_dir = project / "02_clips" / "candidates"
        cand_dir.mkdir(parents=True)
        meta = {
            "candidates": [
                {
                    "candidate": 1,
                    "file": "02_clips/candidates/scene_01_cand_01.mp4",
                    "seed": 12345,
                    "backend": "wan",
                }
            ]
        }
        (cand_dir / "scene_01_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (cand_dir / "scene_01_cand_01.mp4").write_bytes(b"fake-mp4")

    def test_pick_promotes_candidate(self, client, project):
        self._seed_candidates(project)
        response = client.post(
            "/api/projects/ui_api_ep/scenes/1/pick", json={"candidate": 1}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["promoted_clip"].endswith("scene_01.mp4")
        assert data["scene"]["clip_status"] == "rendered"
        assert data["scene"]["seed"] == 12345
        assert (project / "02_clips" / "scene_01.mp4").is_file()

    def test_pick_unknown_candidate_422(self, client, project):
        self._seed_candidates(project)
        response = client.post(
            "/api/projects/ui_api_ep/scenes/1/pick", json={"candidate": 2}
        )
        assert response.status_code == 422

    def test_pick_without_meta_404(self, client, project):
        response = client.post(
            "/api/projects/ui_api_ep/scenes/2/pick", json={"candidate": 1}
        )
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# 6. Project creation + root route
# ---------------------------------------------------------------------------


class TestProjectCreation:
    def test_create_episode_queued(self, client, monkeypatch):
        created: list[dict] = []

        def fake_create(**kwargs):
            created.append(kwargs)
            return {"project_id": kwargs.get("slug") or "gen", "scenes": 4}

        monkeypatch.setattr(mcp_server, "create_episode", fake_create)
        response = client.post(
            "/api/projects", json={"idea": "A dark fantasy reel", "slug": "new_ep"}
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert data["result"]["project_id"] == "new_ep"
        assert created and created[0]["slug"] == "new_ep"
        assert created[0]["idea"] == "A dark fantasy reel"

    def test_create_requires_idea(self, client):
        response = client.post("/api/projects", json={"lang": "en"})
        assert response.status_code == 422

    def test_create_from_video_queued(self, client, monkeypatch):
        created: list[dict] = []

        def fake_create(**kwargs):
            created.append(kwargs)
            return {"project_id": kwargs.get("slug") or "v2v_gen", "scenes": 6}

        monkeypatch.setattr(mcp_server, "create_from_video", fake_create)
        response = client.post(
            "/api/projects/from-video",
            json={
                "source": "https://example.com/clip.mp4",
                "idea": "A dark fantasy adaptation",
                "slug": "v2v_ep",
            },
        )
        assert response.status_code == 202
        data = wait_for_job(client, response.json()["job_id"])
        assert data["status"] == "completed"
        assert data["result"]["project_id"] == "v2v_ep"
        assert created and created[0]["slug"] == "v2v_ep"
        assert created[0]["source"] == "https://example.com/clip.mp4"

    def test_create_from_video_requires_source(self, client):
        response = client.post("/api/projects/from-video", json={"idea": "x"})
        assert response.status_code == 422

    def test_create_from_video_passes_dialogue_engine(self, client, monkeypatch):
        """S1 parity: the body field rides through model_dump() into
        mcp_server.create_from_video; the default stays 'tts'."""
        created: list[dict] = []

        def fake_create(**kwargs):
            created.append(kwargs)
            return {"project_id": kwargs.get("slug") or "v2v_h3", "scenes": 6}

        monkeypatch.setattr(mcp_server, "create_from_video", fake_create)
        response = client.post(
            "/api/projects/from-video",
            json={
                "source": "https://example.com/clip.mp4",
                "dialogue_engine": "h3_native",
            },
        )
        assert response.status_code == 202
        wait_for_job(client, response.json()["job_id"])
        assert created and created[0]["dialogue_engine"] == "h3_native"

        response = client.post(
            "/api/projects/from-video",
            json={"source": "https://example.com/clip.mp4"},
        )
        assert response.status_code == 202
        wait_for_job(client, response.json()["job_id"])
        assert created[-1]["dialogue_engine"] == "tts"


class TestRootRoute:
    def test_root_reports_api_ready_without_dist(self, client):
        dist_index = api_module._REPO_ROOT / "web" / "dist" / "index.html"
        if dist_index.is_file():
            pytest.skip("web/dist exists: the SPA fallback route is mounted")
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["api"] == "ready"

    def test_root_serves_spa_when_dist_exists(self, client):
        dist_index = api_module._REPO_ROOT / "web" / "dist" / "index.html"
        if not dist_index.is_file():
            pytest.skip("web/dist not built: run `npm run build` in web/")
        response = client.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert '<div id="root">' in response.text

    def test_spa_fallback_serves_index_for_client_routes(self, client):
        dist_index = api_module._REPO_ROOT / "web" / "dist" / "index.html"
        if not dist_index.is_file():
            pytest.skip("web/dist not built: run `npm run build` in web/")
        response = client.get("/p/some-episode/scenes")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert '<div id="root">' in response.text

    def test_spa_mount_keeps_api_404(self, client):
        dist_index = api_module._REPO_ROOT / "web" / "dist" / "index.html"
        if not dist_index.is_file():
            pytest.skip("web/dist not built: run `npm run build` in web/")
        response = client.get("/api/does-not-exist")
        assert response.status_code == 404
