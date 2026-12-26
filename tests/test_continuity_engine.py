"""FASE A — Continuity Engine suite.

Eliminates visual jumps between consecutive scenes:

1. ``schemas``: optional per-scene continuity fields (``location_id``,
   ``screen_direction``, ``damage_state``, ``continue_from_scene``) plus the
   project-level ``locations`` plate registry (slug -> English empty-environment
   description). Every field is optional with empty/None defaults: old
   manifests must load unchanged.
2. ``comfy.render_environments``: Z-Image-Turbo empty location plates
   (``00_refs/env_<slug>.png``) that NEVER contaminate character casting
   (``refs.find_character_refs`` / ``supervisor._ref_portraits``).
3. Visual chaining: ``_resolve_continuity_frame`` extracts the previous
   scene's last clip frame (or falls back to its keyframe) and both render
   routes (Qwen Edit keyframes, MiniMax H3 Ref2VA clips) upload it as an
   extra reference picture with explicit continuity clauses — never beyond
   the 3-image cap.
4. ``gemini_director``: the plan schema accepts ``locations`` and the scene
   continuity fields; ``plan_to_manifest`` stamps them (sanitizing invalid
   ``continue_from_scene``) and the system prompt documents the engine.
5. CLI/MCP preflight: ``render`` / ``render_episode`` render the environment
   plates before the images stage and top up missing plates on the clips
   stage.

Everything is mocked: no GPU, no network, no model downloads, no ffmpeg.
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage
from pydantic import ValidationError
from typer.testing import CliRunner

from studio import cli, comfy, gemini_director, mcp_server, prompts, refs, vision, vram
from studio.config import Settings
from studio.gemini_director import GeminiVideoPlan, plan_to_manifest
from studio.schemas import ProjectManifest

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None, "comfyui_url": DEAD_COMFYUI_URL}
    values.update(overrides)
    return Settings(**values)


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_scene(**overrides: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "duration_sec": 4.0,
        "narration_text": "the line",
        "image_prompt": "gritty 35mm live-action frame, rain-soaked ruins",
        "motion_prompt": "slow push in, floating dust",
        "camera_movement": "static",
        "sfx_cue": "wind",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict[str, Any]:
    """Valid manifest dict: 4 scenes summing to 16.0s."""
    manifest: dict[str, Any] = {
        "project_id": "cont_ep",
        "title": "Continuity Episode",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "hook",
        "caption": "Continuity-engine unit-test reel.",
        "hashtags": ["cont", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "characters": [],
        "character_profiles": {},
        "scenes": [
            make_scene(scene_id=scene_id) for scene_id in range(1, 5)
        ],
    }
    manifest.update(overrides)
    return manifest


def make_comfy_mock(
    *, view_content: bytes, save_key: str = "images", save_node: str = "9"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view; records every
    workflow submitted to /prompt and the upload count (per suite convention).
    """
    state: dict[str, Any] = {"uploads": 0, "prompts": 0, "workflows": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"] += 1
            return httpx.Response(
                200,
                json={
                    "name": f"upload_{state['uploads']}.png",
                    "subfolder": "",
                    "type": "input",
                },
            )
        if path == "/prompt":
            state["prompts"] += 1
            state["workflows"].append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"pid-{state['prompts']}"})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    prompt_id: {
                        "outputs": {
                            save_node: {
                                save_key: [
                                    {
                                        "filename": "result.bin",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=view_content)
        return httpx.Response(404, json={"error": f"unexpected {path}"})

    return httpx.Client(transport=httpx.MockTransport(handler)), state


def fake_ffmpeg_success(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Stand-in for ``subprocess.run``: writes the command's destination file."""
    dest = Path(cmd[-1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"RIFF-fake-wav")
    return subprocess.CompletedProcess(cmd, 0)


def _write_project(tmp_path: Path, data: dict[str, Any], *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project_dir


def _load_manifest(project_dir: Path) -> ProjectManifest:
    return ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )


# ---------------------------------------------------------------------------
# 1. schemas: locations registry + per-scene continuity fields
# ---------------------------------------------------------------------------


def test_manifest_locations_default_empty_and_backward_compatible() -> None:
    """Old manifests (no 'locations' key) load unchanged: empty dict default."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.locations == {}


def test_manifest_locations_keys_normalized_and_empty_dropped() -> None:
    data = make_manifest(
        locations={"Dojo Hall": "abandoned dojo", "": "dropped", "Ruined Street!": "rain"}
    )
    manifest = ProjectManifest.model_validate(data)
    assert manifest.locations == {
        "dojo_hall": "abandoned dojo",
        "ruined_street": "rain",
    }


def test_scene_continuity_fields_default_empty() -> None:
    scene = ProjectManifest.model_validate(make_manifest()).scenes[0]
    assert scene.location_id is None
    assert scene.screen_direction is None
    assert scene.damage_state == ""
    assert scene.continue_from_scene is None


def test_scene_location_id_normalized_empty_becomes_none() -> None:
    data = make_manifest()
    data["scenes"][0]["location_id"] = "  Dojo Hall! "
    data["scenes"][1]["location_id"] = ""
    manifest = ProjectManifest.model_validate(data)
    assert manifest.scenes[0].location_id == "dojo_hall"
    assert manifest.scenes[1].location_id is None


def test_scene_screen_direction_accepts_the_six_literals() -> None:
    valid = (
        "left_to_right",
        "right_to_left",
        "toward_camera",
        "away_from_camera",
        "top_down",
        "static",
    )
    for value in valid:
        data = make_manifest()
        data["scenes"][0]["screen_direction"] = value
        scene = ProjectManifest.model_validate(data).scenes[0]
        assert scene.screen_direction == value


def test_scene_screen_direction_rejects_unknown_values() -> None:
    data = make_manifest()
    data["scenes"][0]["screen_direction"] = "diagonal"
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_accepts_backward_reference() -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = 2  # scene 3 continues scene 2
    manifest = ProjectManifest.model_validate(data)
    assert manifest.scenes[2].continue_from_scene == 2


@pytest.mark.parametrize("bad_value", [0, -1])
def test_continue_from_scene_rejects_below_one(bad_value: int) -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = bad_value
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_rejects_self_reference() -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = 3
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_rejects_forward_reference() -> None:
    data = make_manifest()
    data["scenes"][0]["continue_from_scene"] = 2
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


# ---------------------------------------------------------------------------
# 2. comfy: environment plates (constants, discovery, render_environments)
# ---------------------------------------------------------------------------


def test_environment_prompt_constants() -> None:
    assert "{description}" in comfy.ENVIRONMENT_ANCHOR_PROMPT
    assert "zero people" in comfy.ENVIRONMENT_ANCHOR_PROMPT
    assert comfy.ENVIRONMENT_ANCHOR_PROMPT.startswith(
        "Ultra-photorealistic 35mm cinema empty location plate"
    )
    # ENV_SAFE_NEGATIVE extends the v2v safe negative with people blockers.
    assert comfy.ENV_SAFE_NEGATIVE.startswith(comfy.V2V_SAFE_NEGATIVE)
    assert comfy.ENV_SAFE_NEGATIVE.endswith(
        "person, human, character, crowd, portrait, silhouette"
    )


def test_find_environment_image_png_then_jpg_then_none(tmp_path: Path) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir()
    assert comfy._find_environment_image(tmp_path, "dojo_hall") is None
    (refs_dir / "env_dojo_hall.jpg").write_bytes(png_bytes())
    assert comfy._find_environment_image(tmp_path, "dojo_hall") == (
        refs_dir / "env_dojo_hall.jpg"
    )
    (refs_dir / "env_dojo_hall.png").write_bytes(png_bytes())
    assert comfy._find_environment_image(tmp_path, "dojo_hall") == (
        refs_dir / "env_dojo_hall.png"
    )
    # None/empty location id never resolves a plate.
    assert comfy._find_environment_image(tmp_path, None) is None
    assert comfy._find_environment_image(tmp_path, "") is None


def test_render_environments_renders_z_image_plate_per_location(
    tmp_path: Path,
) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo at dusk"}),
        name="env_render",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )

    assert [r.status for r in results] == ["rendered"]
    assert results[0].name == "dojo_hall"
    assert results[0].path == project / "00_refs" / "env_dojo_hall.png"
    assert (project / "00_refs" / "env_dojo_hall.png").is_file()
    # Z-Image-Turbo route at the 9:16 plate size, description in the prompt.
    sent = state["workflows"][0]
    latent = comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")
    assert len(latent) == 1
    assert sent[latent[0]]["inputs"]["width"] == 720
    assert sent[latent[0]]["inputs"]["height"] == 1280
    positive, negative = comfy.z_image_text_encode_nodes(sent)
    assert "abandoned wooden dojo at dusk" in sent[positive]["inputs"]["text"]
    assert sent[negative]["inputs"]["text"]


def test_render_environments_honors_16_9_aspect(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(
            aspect_ratio="16:9", locations={"Dojo Hall": "abandoned wooden dojo"}
        ),
        name="env_wide",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    latent = comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")
    assert sent[latent[0]]["inputs"]["width"] == 1280
    assert sent[latent[0]]["inputs"]["height"] == 720


def test_render_environments_appends_color_atmosphere(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(
            color_atmosphere="warm amber sunset haze",
            locations={"Dojo Hall": "abandoned wooden dojo"},
        ),
        name="env_atmo",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    positive, _negative = comfy.z_image_text_encode_nodes(sent)
    assert "Color atmosphere: warm amber sunset haze." in sent[positive]["inputs"]["text"]


def test_render_environments_skips_existing_unless_force(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="env_skip",
    )
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    assert [r.status for r in results] == ["skipped"]
    assert results[0].detail == "environment anchor exists"
    assert state["prompts"] == 0  # nothing re-rendered

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client, force=True
    )
    assert [r.status for r in results] == ["rendered"]
    assert state["prompts"] == 1


def test_environment_plates_never_contaminate_character_casting(
    tmp_path: Path,
) -> None:
    """``env_*.png`` plates are invisible to casting: find_character_refs
    probes exact character patterns only, and _ref_portraits globs
    ``*_real.*`` only."""
    from studio import supervisor

    project = _write_project(
        tmp_path,
        make_manifest(
            characters=["Levi"], locations={"Dojo Hall": "abandoned wooden dojo"}
        ),
        name="env_cast",
    )
    manifest = _load_manifest(project)
    client, _state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    refs_dir = project / "00_refs"
    assert (refs_dir / "env_dojo_hall.png").is_file()
    (refs_dir / "levi_real.png").write_bytes(png_bytes())
    (refs_dir / "levi.jpg").write_bytes(png_bytes())

    found = refs.find_character_refs(refs_dir, "levi")
    assert {p.name for p in found} <= {"levi_real.png", "levi.jpg"}
    assert not any(p.name.startswith("env_") for p in found)
    portraits = supervisor._ref_portraits(project)
    assert [(slug, path.name) for slug, path in portraits] == [("levi", "levi_real.png")]


# ---------------------------------------------------------------------------
# 3. comfy: continuity frame extraction + resolution
# ---------------------------------------------------------------------------


def test_extract_last_frame_runs_the_sseof_ffmpeg_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    dest = tmp_path / "last.png"
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        recorded.append(cmd)
        Path(cmd[-1]).write_bytes(png_bytes())
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(comfy.subprocess, "run", fake_run)
    result = comfy._extract_last_frame(clip, dest)
    assert result == dest
    assert dest.is_file()
    assert recorded == [
        ["ffmpeg", "-y", "-sseof", "-0.15", "-i", str(clip), "-frames:v", "1", str(dest)]
    ]


def test_extract_last_frame_fail_soft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    dest = tmp_path / "last.png"

    def boom(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(comfy.subprocess, "run", boom)
    assert comfy._extract_last_frame(clip, dest) is None

    # A missing clip never even invokes ffmpeg.
    missing = tmp_path / "nope.mp4"
    assert comfy._extract_last_frame(missing, dest) is None


def _continuity_project(tmp_path: Path, **scene_overrides: Any) -> tuple[Path, Any]:
    """Project whose scene 2 continues scene 1 (clip + keyframe on disk)."""
    project = tmp_path / "cont"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    (project / "02_clips").mkdir()
    (project / "02_clips" / "scene_01.mp4").write_bytes(b"fake-mp4")
    data = make_manifest()
    data["scenes"][0].update(
        {
            "clip_path": "02_clips/scene_01.mp4",
            "image_path": "01_images/scene_01.png",
        }
    )
    data["scenes"][1].update(
        {
            "continue_from_scene": 1,
            **{k: v for k, v in scene_overrides.items() if v is not None},
        }
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project, ProjectManifest.model_validate(data)


def test_resolve_continuity_frame_prefers_previous_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _continuity_project(tmp_path)
    scene = manifest.scenes[1]
    calls: list[tuple[Path, Path]] = []

    def fake_extract(clip_path: Path, dest: Path) -> Path | None:
        calls.append((clip_path, dest))
        dest.write_bytes(png_bytes())
        return dest

    monkeypatch.setattr(comfy, "_extract_last_frame", fake_extract)
    with comfy.TemporaryDirectory() as tmp_dir:
        result = comfy._resolve_continuity_frame(
            project, manifest, scene, temp_dir=Path(tmp_dir)
        )
    assert result is not None
    assert result.name == "cont_01.png"
    assert calls == [(project / "02_clips" / "scene_01.mp4", result)]


def test_resolve_continuity_frame_falls_back_to_previous_keyframe(
    tmp_path: Path,
) -> None:
    project, manifest = _continuity_project(tmp_path)
    (project / "02_clips" / "scene_01.mp4").unlink()  # clip gone, keyframe stays
    scene = manifest.scenes[1]
    with comfy.TemporaryDirectory() as tmp_dir:
        result = comfy._resolve_continuity_frame(
            project, manifest, scene, temp_dir=Path(tmp_dir)
        )
    assert result == project / "01_images" / "scene_01.png"


def test_resolve_continuity_frame_none_cases(tmp_path: Path) -> None:
    project, manifest = _continuity_project(tmp_path)
    with comfy.TemporaryDirectory() as tmp_dir:
        temp = Path(tmp_dir)
        # No continue_from_scene at all.
        plain = manifest.scenes[0]
        assert comfy._resolve_continuity_frame(project, manifest, plain, temp_dir=temp) is None
        # Self/forward reference (defensive: the schema rejects these, but the
        # helper must never chain into the future).
        self_ref = manifest.scenes[1].model_construct(
            **{**manifest.scenes[1].model_dump(), "scene_id": 2, "continue_from_scene": 2}
        )
        assert comfy._resolve_continuity_frame(project, manifest, self_ref, temp_dir=temp) is None
        # Previous scene does not exist.
        ghost = manifest.scenes[1].model_construct(
            **{**manifest.scenes[1].model_dump(), "scene_id": 2, "continue_from_scene": 9}
        )
        assert comfy._resolve_continuity_frame(project, manifest, ghost, temp_dir=temp) is None
        # Previous scene has neither clip nor keyframe on disk.
        stripped = manifest.model_construct(
            **{
                **manifest.model_dump(),
                "scenes": [
                    manifest.scenes[0].model_construct(
                        **{**manifest.scenes[0].model_dump(), "clip_path": None,
                           "image_path": None}
                    ),
                    *manifest.scenes[1:],
                ],
            }
        )
        assert (
            comfy._resolve_continuity_frame(
                project, stripped, stripped.scenes[1], temp_dir=temp
            )
            is None
        )


# ---------------------------------------------------------------------------
# 4. comfy: Ref2VA clip prompt clauses (unit level)
# ---------------------------------------------------------------------------


def _ref2va_scene(**overrides: Any) -> Any:
    return comfy.Scene.model_construct(
        **{**make_scene(scene_id=1, duration_sec=2.5), **overrides}
    )


def test_ref2va_prompt_injects_continuity_clauses() -> None:
    scene = _ref2va_scene(
        damage_state="blood on left cheek",
        screen_direction="left_to_right",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi"], env_picture=2, continuity_picture=3
    )
    assert "Continuity damage state: blood on left cheek." in prompt
    assert "Screen direction axis: left to right." in prompt
    assert "<Picture 3>" in prompt
    assert "previous shot reference" in prompt
    assert "<Picture 2>" in prompt
    assert "empty environment anchor plate" in prompt
    # The regex must not double-wrap angle-bracketed references.
    assert "<<Picture" not in prompt


def test_ref2va_prompt_identical_without_continuity_fields() -> None:
    scene = _ref2va_scene()
    prompt = comfy._ref2va_clip_prompt(scene, ["levi"])
    for marker in (
        "Continuity damage state",
        "Screen direction axis",
        "previous shot reference",
        "empty environment anchor plate",
    ):
        assert marker not in prompt


# ---------------------------------------------------------------------------
# 5. comfy: Ref2VA clip wiring through render_clips (mocked ComfyUI)
# ---------------------------------------------------------------------------


def _ref2va_project(
    tmp_path: Path,
    *,
    refs: tuple[str, ...] = ("levi", "beast"),
    name: str = "ref2va",
    **scene_data: Any,
) -> tuple[Path, ProjectManifest]:
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    for slug in refs:
        (project / "00_refs" / f"{slug}_real.png").write_bytes(png_bytes())
    scenes = [
        make_scene(scene_id=1, duration_sec=2.0, character_refs=list(refs)),
        make_scene(scene_id=2, duration_sec=4.5, character_refs=list(refs)),
        make_scene(scene_id=3, duration_sec=4.5),
        make_scene(scene_id=4, duration_sec=5.0),
    ]
    if scene_data:
        scenes[1].update(scene_data)
    # Scene 1 owns the previous-shot assets so continuity resolution can
    # find them through the manifest (not just on disk).
    scenes[0].update(
        {
            "clip_path": "02_clips/scene_01.mp4",
            "image_path": "01_images/scene_01.png",
        }
    )
    data = make_manifest(
        characters=[slug.capitalize() for slug in refs],
        scenes=scenes,
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (project / "01_images").mkdir(exist_ok=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    return project, ProjectManifest.model_validate(data)


def test_render_clips_ref2va_uploads_env_plate_as_third_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _ref2va_project(
        tmp_path,
        name="r2va_env",
        locations={"Dojo Hall": "abandoned wooden dojo"},
    )
    manifest_data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    manifest_data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    manifest_data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(manifest_data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # two portraits + the environment plate
    sent = json.dumps(state["workflows"][0])
    assert "<Picture 3>" in sent
    assert "empty environment anchor plate" in sent


def test_render_clips_ref2va_continuity_frame_beats_env_plate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, _ = _ref2va_project(
        tmp_path,
        name="r2va_cont",
        continue_from_scene=1,
    )
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    (project / "02_clips").mkdir(exist_ok=True)
    (project / "02_clips" / "scene_01.mp4").write_bytes(b"fake-mp4")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)

    def fake_extract(clip_path: Path, dest: Path) -> Path | None:
        dest.write_bytes(png_bytes())
        return dest

    monkeypatch.setattr(comfy, "_extract_last_frame", fake_extract)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # two portraits + the continuity frame
    sent = json.dumps(state["workflows"][0])
    assert "<Picture 3>" in sent
    assert "previous shot reference" in sent
    # Continuity wins: the environment plate clause is NOT added.
    assert "empty environment anchor plate" not in sent


def test_render_clips_ref2va_never_exceeds_three_uploads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 3-character scene fills the picture budget with portraits: the
    environment plate is dropped, not crammed in as a 4th upload."""
    project, _ = _ref2va_project(
        tmp_path,
        refs=("levi", "beast", "zeus"),
        name="r2va_cap",
    )
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # exactly the three portraits
    sent = json.dumps(state["workflows"][0])
    assert "empty environment anchor plate" not in sent


def test_render_clips_ref2va_without_continuity_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backward compatibility: no locations, no continuity -> two uploads and
    zero new prompt clauses (the historical Ref2VA behavior)."""
    project, manifest = _ref2va_project(tmp_path, name="r2va_plain")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2
    sent = json.dumps(state["workflows"][0])
    for marker in (
        "Continuity damage state",
        "Screen direction axis",
        "previous shot reference",
        "empty environment anchor plate",
    ):
        assert marker not in sent


# ---------------------------------------------------------------------------
# 6. comfy: Qwen Edit keyframe wiring (single-character + no-character)
# ---------------------------------------------------------------------------


def test_render_images_single_char_uploads_continuity_frame(
    tmp_path: Path,
) -> None:
    """1-character scene continuing scene 1: the previous keyframe rides as
    picture 2 with the continuity clause + the cumulative damage state."""
    project = tmp_path / "img_cont"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(characters=["Levi"])
    data["scenes"][0]["character_refs"] = ["levi"]
    data["scenes"][0]["image_path"] = "01_images/scene_01.png"
    data["scenes"][1].update(
        {
            "character_refs": ["levi"],
            "continue_from_scene": 1,
            "damage_state": "blood streak on the jaw",
        }
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # portrait + previous keyframe
    prompt = json.dumps(state["workflows"][0])
    assert (
        "Preserve exact lighting, sky, background environment, wardrobe and "
        "visible blood/damage continuity from picture 2." in prompt
    )
    assert "Visible damage/blood state: blood streak on the jaw." in prompt


def test_render_images_single_char_uploads_env_plate(
    tmp_path: Path,
) -> None:
    """1-character scene with a location plate (no continuity): the plate
    rides as picture 2 with the location clause."""
    project = tmp_path / "img_env"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    data = make_manifest(characters=["Levi"], locations={"Dojo Hall": "dojo"})
    data["scenes"][0]["character_refs"] = ["levi"]
    data["scenes"][1].update({"character_refs": ["levi"], "location_id": "dojo_hall"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # portrait + environment plate
    prompt = json.dumps(state["workflows"][0])
    assert (
        "Place the subject inside the exact location, sky, lighting and "
        "color palette shown in picture 2." in prompt
    )


def test_render_images_no_char_with_plate_uses_qwen_edit(
    tmp_path: Path,
) -> None:
    """Environment-only scene with a plate on disk grounds the shot through
    Qwen Edit (plate as picture 1) instead of pure Z-Image T2I."""
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "dojo"}),
        name="img_env_only",
    )
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["scenes"][0]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=1
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 1  # the plate, as picture 1
    sent = state["workflows"][0]
    assert comfy.find_nodes_by_class(sent, "EmptySD3LatentImage") == []
    positive, _negative = comfy.qwen_text_encode_nodes(sent)
    assert positive  # Qwen Edit text encoder present


def test_render_images_no_char_without_plate_keeps_z_image(
    tmp_path: Path,
) -> None:
    """Backward compatibility: no plate on disk -> the historical Z-Image
    T2I route with zero uploads."""
    project = _write_project(tmp_path, make_manifest(), name="img_zimage")
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=1
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 0
    sent = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")) == 1


# ---------------------------------------------------------------------------
# 7. gemini_director: plan schema, system prompt and manifest stamping
# ---------------------------------------------------------------------------


def _gemini_scene_payload(index: int, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "start_sec": 60.0 + (index - 1) * 3.0,
        "end_sec": 60.0 + index * 3.0,
        "best_frame_sec": 60.0 + (index - 1) * 3.0 + 1.5,
        "character_refs": ["Levi"] if index == 1 else [],
        "visual_hint": "",
        "narration_text": "",
        "subtitle_text": None,
        "voice_instruct": None,
        "image_prompt": "Photorealistic 35mm live-action frame of the ruins",
        "motion_prompt": "slow push-in over the source composition",
        "camera_movement": "push_in",
        "sfx_cue": "wind",
    }
    payload.update(overrides)
    return payload


def _gemini_plan_dict(**overrides: Any) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "anime_series": "Attack on Titan",
        "section_start": "01:00",
        "section_end": "02:20",
        "project_id": "cont_vs_titan",
        "title": "Continuity vs Titan",
        "hook_text_overlay": "The walls fall",
        "caption": "Continuity-engine Gemini test reel.",
        "hashtags": ["aot", "titan", "anime"],
        "music_mood": "dark orchestral",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "Would you join the scouts?",
        "voice_instruct": "deep narrator",
        "characters": ["Levi"],
        "character_profiles": [
            {
                "name": "Levi",
                "gender": "male",
                "age_appearance": "man in his thirties",
                "profile": "black undercut hair, dead flat eyes, survey corps cloak",
            }
        ],
        "scenes": [_gemini_scene_payload(index) for index in range(1, 9)],
    }
    plan.update(overrides)
    return plan


def _planned_segments(plan: GeminiVideoPlan, duration: float = 3.0) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index in range(1, len(plan.scenes) + 1):
        segments.append(
            {
                "index": index,
                "duration_sec": duration,
                "source_clip_path": f"00_source/seg_{index:02d}.mp4",
                "source_frame_path": f"00_source/frame_{index:02d}.png",
                "transcript_hint": "",
            }
        )
    return segments


def test_gemini_location_model_requires_both_fields() -> None:
    location = gemini_director.GeminiLocation(
        location_id="Dojo Hall", description="abandoned dojo"
    )
    assert location.location_id == "Dojo Hall"
    assert location.description == "abandoned dojo"
    with pytest.raises(ValidationError):
        gemini_director.GeminiLocation(location_id="Dojo Hall")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        gemini_director.GeminiLocation(description="orphan")  # type: ignore[call-arg]


def test_gemini_plan_locations_default_empty_and_parse() -> None:
    plan = GeminiVideoPlan.model_validate(_gemini_plan_dict())
    assert plan.locations == []
    plan_with = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            locations=[
                {"location_id": "Dojo Hall", "description": "abandoned wooden dojo"}
            ]
        )
    )
    assert len(plan_with.locations) == 1
    assert plan_with.locations[0].location_id == "Dojo Hall"


def test_gemini_planned_scene_accepts_continuity_fields() -> None:
    plan = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            scenes=[
                _gemini_scene_payload(1),
                _gemini_scene_payload(
                    2,
                    location_id="Dojo Hall",
                    screen_direction="left_to_right",
                    damage_state="blood on left cheek",
                    continue_from_scene=1,
                ),
                *[_gemini_scene_payload(index) for index in range(3, 9)],
            ]
        )
    )
    scene = plan.scenes[1]
    assert scene.location_id == "Dojo Hall"
    assert scene.screen_direction == "left_to_right"
    assert scene.damage_state == "blood on left cheek"
    assert scene.continue_from_scene == 1


def test_plan_json_schema_is_free_of_additional_properties() -> None:
    schema = gemini_director._plan_json_schema()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            assert "additionalProperties" not in node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert "locations" in schema["properties"]


def test_gemini_system_prompt_documents_the_continuity_engine() -> None:
    assert "CONTINUITY ENGINE" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "continue_from_scene" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "location_id" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "damage_state" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "screen_direction" in gemini_director.GEMINI_SYSTEM_PROMPT


def test_plan_to_manifest_stamps_locations_and_scene_continuity() -> None:
    plan = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            locations=[
                {"location_id": "Dojo Hall", "description": "abandoned wooden dojo"}
            ],
            scenes=[
                _gemini_scene_payload(1),
                _gemini_scene_payload(
                    2,
                    location_id="Dojo Hall",
                    screen_direction="left_to_right",
                    damage_state="blood on left cheek",
                    continue_from_scene=1,
                ),
                # Self-reference: sanitized to None.
                _gemini_scene_payload(3, continue_from_scene=3),
                # Below one: sanitized to None.
                _gemini_scene_payload(4, continue_from_scene=0),
                # Valid backward reference: kept.
                _gemini_scene_payload(5, continue_from_scene=2),
                *[_gemini_scene_payload(index) for index in range(6, 9)],
            ],
        )
    )
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="cont_vs_titan",
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert manifest.locations == {"dojo_hall": "abandoned wooden dojo"}
    assert manifest.scenes[1].location_id == "dojo_hall"
    assert manifest.scenes[1].screen_direction == "left_to_right"
    assert manifest.scenes[1].damage_state == "blood on left cheek"
    assert manifest.scenes[1].continue_from_scene == 1
    assert manifest.scenes[2].continue_from_scene is None
    assert manifest.scenes[3].continue_from_scene is None
    assert manifest.scenes[4].continue_from_scene == 2
    # Scenes without continuity data stay at the schema defaults.
    assert manifest.scenes[0].location_id is None
    assert manifest.scenes[0].damage_state == ""


def test_plan_to_manifest_without_locations_stamps_empty_registry() -> None:
    plan = GeminiVideoPlan.model_validate(_gemini_plan_dict())
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="cont_plain",
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert manifest.locations == {}
    assert all(scene.continue_from_scene is None for scene in manifest.scenes)


# ---------------------------------------------------------------------------
# 8. prompts: studio new documents the optional continuity fields
# ---------------------------------------------------------------------------


def test_director_prompt_documents_continuity_fields() -> None:
    for field in (
        "location_id",
        "screen_direction",
        "damage_state",
        "continue_from_scene",
    ):
        assert field in prompts.DIRECTOR_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 9. CLI / MCP preflight: environment plates before images, top-up on clips
# ---------------------------------------------------------------------------


def _patch_render_mocks(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple]
) -> None:
    """CLI render mocks recording environments/images/clips order."""
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        cli,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append(("ensure",)) or [],
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda *a, **kw: calls.append(("reconcile",)) or {},
    )
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **kw: calls.append(("cast",)) or [])
    monkeypatch.setattr(
        comfy,
        "render_environments",
        lambda *a, **kw: calls.append(("environments",)) or [],
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **k: calls.append(("images",)) or []
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append(("clips",)) or []
    )


def test_cli_render_images_stage_renders_environments_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="cli_env",
    )
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) in calls
    assert calls.index(("environments",)) < calls.index(("images",))


def test_cli_render_clips_stage_tops_up_missing_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stage=clips renders the plates ONLY when some env plate is missing,
    always without force (existing plates are never re-rendered)."""
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="cli_env_clips",
    )
    calls: list[tuple] = []
    captured: dict[str, Any] = {}

    def fake_render_environments(*args: Any, **kwargs: Any) -> list:
        calls.append(("environments",))
        captured.update(kwargs)
        return []

    _patch_render_mocks(monkeypatch, calls)
    monkeypatch.setattr(comfy, "render_environments", fake_render_environments)

    # Missing plate -> called with force=False.
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) in calls
    assert captured.get("force") is False

    # Plate present -> no environment pass at all.
    calls.clear()
    captured.clear()
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) not in calls


def test_cli_render_without_locations_skips_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(tmp_path, make_manifest(), name="cli_noenv")
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) not in calls
    assert ("images",) in calls


def _patch_mcp_mocks(
    monkeypatch: pytest.MonkeyPatch, projects: Path, calls: list[tuple]
) -> None:
    """MCP render_episode mocks (mirrors the CLI harness)."""
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        comfy,
        "render_environments",
        lambda *a, **kw: calls.append(("environments",)) or [],
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **k: calls.append(("images",)) or []
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append(("clips",)) or []
    )


def test_mcp_render_episode_images_stage_renders_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "00_refs").mkdir(parents=True)
    data = make_manifest(project_id="ep1", locations={"Dojo Hall": "dojo"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls: list[tuple] = []
    _patch_mcp_mocks(monkeypatch, projects, calls)

    mcp_server.render_episode("ep1", stage="images", no_unload=True, auto_qa=False)

    assert ("environments",) in calls
    assert calls.index(("environments",)) < calls.index(("images",))


def test_mcp_render_episode_clips_stage_tops_up_missing_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "00_refs").mkdir(parents=True)
    data = make_manifest(project_id="ep1", locations={"Dojo Hall": "dojo"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls: list[tuple] = []
    _patch_mcp_mocks(monkeypatch, projects, calls)

    # Missing plate -> environment pass runs.
    mcp_server.render_episode("ep1", stage="clips", no_unload=True, auto_qa=False)
    assert ("environments",) in calls

    # Plate present -> no environment pass.
    calls.clear()
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    mcp_server.render_episode("ep1", stage="clips", no_unload=True, auto_qa=False)
    assert ("environments",) not in calls