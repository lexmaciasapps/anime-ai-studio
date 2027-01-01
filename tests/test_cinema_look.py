"""Cinematic-look suite tests: grade presets, letterbox, black lead, fades,
subtitle styles, Auto-FLF2V end frames, color atmosphere and their CLI/MCP wiring.

Every test is fully mocked (no GPU, no network, no LLM): the ComfyUI HTTP
functions, the ffmpeg/ffprobe subprocess, soundfile and faster-whisper are
replaced per test. Helpers are self-contained on purpose (the suite has no
conftest.py and no cross-file test imports).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from studio import cli, comfy, mcp_server, subtitles
from studio.assemble import (
    CINEMA_GRADE_FILTERS,
    GRADE_PRESETS,
    _letterbox_inner_size,
    _music_bed_fades,
    _ScenePlan,
    _sfx_events,
    render_final,
)
from studio.config import Settings
from studio.director import _stamp_cinematic_look
from studio.gemini_director import (
    GeminiVideoPlan,
    _with_color_atmosphere,
    plan_to_manifest,
)
from studio.schemas import ProjectManifest
from studio.subtitles import SUBTITLE_STYLES, _render_ass, render_subtitles

REPO_WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"


# ---------------------------------------------------------------------------
# Shared helpers (replicated, self-contained)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def scene_dict(scene_id: int, **overrides: Any) -> dict:
    base: dict[str, Any] = {
        "scene_id": scene_id,
        "duration_sec": 4.0,
        "narration_text": f"line {scene_id}",
        "image_prompt": f"gritty 35mm battlefield scene {scene_id} at golden hour",
        "motion_prompt": "slow push in through the dust",
        "camera_movement": "static",
        "sfx_cue": "clashing steel katana blades, heavy boots skidding in dry dirt",
    }
    base.update(overrides)
    return base


def manifest_dict(**overrides: Any) -> dict:
    base: dict[str, Any] = {
        "project_id": "cinema_look_test",
        "title": "Cinema Look Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Who survives the storm?",
        "caption": "A dark fantasy reel built for the cinematic-look suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "epic dark fantasy film score, gothic choir, 72 BPM",
        "cta_comment_question": "Who would win?",
        "characters": [],
        "scenes": [scene_dict(1), scene_dict(2), scene_dict(3), scene_dict(4)],
    }
    base.update(overrides)
    return base


def manifest_with_scene(scene_id: int, **scene_overrides: Any) -> dict:
    """Valid 4-scene manifest (4×4s = 16s total) with overrides on one scene.

    A single-scene manifest can never validate: each ``duration_sec`` caps at
    6.0 while the reel total must reach 15.0, so the FLF2V/CLI tests drive a
    realistic multi-scene manifest and patch only the scene they exercise.
    """
    scenes = []
    for i in range(1, 5):
        scenes.append(scene_dict(i, **(scene_overrides if i == scene_id else {})))
    return manifest_dict(scenes=scenes)


def write_project(tmp_path: Path, data: dict, *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    return project_dir


class _FakeCompleted:
    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode


class _FakeSFInfo:
    def __init__(self, durations: dict[str, float]) -> None:
        self.durations = durations

    def __call__(self, path: object) -> SimpleNamespace:
        name = Path(str(path)).name
        return SimpleNamespace(duration=self.durations.get(name, 3.0))


def _assemble_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    audio_durations: dict[str, float] | None = None,
):
    """Patch the assemble module's subprocess/soundfile/settings (no ffmpeg)."""
    from studio import assemble as assemble_module

    ffmpeg_calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        argv = [str(arg) for arg in args]
        if argv[0] == "ffprobe":
            return _FakeCompleted(json.dumps({"format": {"duration": "5.000"}}))
        if argv[0] == "ffmpeg":
            ffmpeg_calls.append(argv)
            return _FakeCompleted("")
        raise AssertionError(f"unexpected subprocess call: {argv[0]}")

    monkeypatch.setattr(assemble_module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        assemble_module, "sf", SimpleNamespace(info=_FakeSFInfo(audio_durations or {}))
    )
    monkeypatch.setattr(
        assemble_module,
        "get_settings",
        lambda: Settings(_env_file=None, assets_dir=Path("/nonexistent-studio-assets")),
    )
    return SimpleNamespace(assemble=assemble_module, ffmpeg_calls=ffmpeg_calls)


def _graph_of(env) -> str:
    cmd = env.ffmpeg_calls[0]
    return cmd[cmd.index("-filter_complex") + 1]


def _assemble_project(
    tmp_path: Path,
    *,
    name: str = "assemble_proj",
    manifest_overrides: dict | None = None,
    scene_overrides: dict[int, dict] | None = None,
) -> Path:
    """Project with 4 scenes (5s clips, 3s audio -> eff_dur 5.0) + captions."""
    data = manifest_dict(**(manifest_overrides or {}))
    for scene in data["scenes"]:
        scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
        scene["audio_path"] = f"03_audio/scene_{scene['scene_id']:02d}.wav"
    for scene_id, overrides in (scene_overrides or {}).items():
        data["scenes"][scene_id - 1].update(overrides)
    project_dir = tmp_path / name
    for subdir in ("02_clips", "03_audio", "04_subtitles", "05_output"):
        (project_dir / subdir).mkdir(parents=True)
    for scene in data["scenes"]:
        (project_dir / scene["clip_path"]).write_bytes(b"clip")
        (project_dir / scene["audio_path"]).write_bytes(b"wav")
    (project_dir / "04_subtitles" / "captions.ass").write_text(
        "[Script Info]\n", encoding="utf-8"
    )
    (project_dir / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    return project_dir


def _workflow_fixture(tmp_path: Path, *, with_flf2v: bool = True) -> Path:
    """Tmp workflows dir: the REAL qwen_edit_api.json + an optional FLF2V stub."""
    wf_dir = tmp_path / "workflows"
    wf_dir.mkdir()
    (wf_dir / comfy.QWEN_WORKFLOW).write_text(
        (REPO_WORKFLOWS / comfy.QWEN_WORKFLOW).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    if with_flf2v:
        (wf_dir / comfy.WAN_FLF2V_WORKFLOW).write_text("{}", encoding="utf-8")
    return wf_dir


def _flf2v_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    with_flf2v: bool = True,
    upload_error: Exception | None = None,
):
    """Mock every ComfyUI HTTP touchpoint of the Auto-FLF2V end-frame render."""
    wf_dir = _workflow_fixture(tmp_path, with_flf2v=with_flf2v)
    monkeypatch.setattr(comfy, "_workflow_dir", lambda: wf_dir)
    submitted: list[dict] = []
    uploads: list[Path] = []

    def fake_render_one_image(
        project_dir, scene, settings, client, landscape, v2v, use_refs, profiles,
        use_depth=True, depth_mode="lite", manifest=None,
    ):
        keyframe = (
            project_dir / "01_images" / comfy.scene_asset_filename(scene.scene_id, "png")
        )
        keyframe.parent.mkdir(parents=True, exist_ok=True)
        keyframe.write_bytes(b"png")
        return keyframe, 123

    def fake_upload(client, base_url, path):
        if upload_error is not None:
            raise upload_error
        uploads.append(path)
        return "uploaded_key.png"

    def fake_queue(client, base_url, workflow, client_id):
        submitted.append(workflow)
        return "prompt-1"

    def fake_download(client, base_url, item, dest):
        dest.write_bytes(b"png")
        return dest

    monkeypatch.setattr(comfy, "_render_one_image", fake_render_one_image)
    monkeypatch.setattr(comfy, "upload_image", fake_upload)
    monkeypatch.setattr(comfy, "queue_prompt", fake_queue)
    monkeypatch.setattr(
        comfy,
        "wait_for_completion",
        lambda client, base_url, prompt_id, client_id: {"status": "success"},
    )
    monkeypatch.setattr(
        comfy,
        "extract_output_items",
        lambda entry: [{"filename": "end.png", "subfolder": "", "type": "output"}],
    )
    monkeypatch.setattr(comfy, "download_view", fake_download)
    return SimpleNamespace(submitted=submitted, uploads=uploads, wf_dir=wf_dir)


def _karaoke_env(monkeypatch: pytest.MonkeyPatch, script: dict[str, list]):
    """Fake faster-whisper: words come from ``script`` keyed by wav file name."""
    loaded: list[Path] = []

    def _fake_load_audio(wav: Path) -> np.ndarray:
        loaded.append(wav)
        return np.zeros(16000, dtype=np.float32)

    monkeypatch.setattr(subtitles, "_load_audio_16k_mono", _fake_load_audio)
    created: list[Any] = []

    class _FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            created.append(self)

        def transcribe(self, audio: object, **kwargs: object):
            words = script.get(loaded[-1].name, [])
            segments = [
                SimpleNamespace(
                    words=[
                        SimpleNamespace(start=start, end=end, word=text)
                        for start, end, text in words
                    ]
                )
            ]
            return iter(segments), SimpleNamespace(language="en")

    monkeypatch.setattr(subtitles, "WhisperModel", _FakeWhisperModel)
    return SimpleNamespace(created=created, loaded=loaded)


# ---------------------------------------------------------------------------
# S1 — schemas: cinematic fields, bounds, backward compatibility
# ---------------------------------------------------------------------------


def test_legacy_manifest_loads_with_cinema_defaults() -> None:
    """A manifest without ANY cinematic field still validates (defaults win)."""
    manifest = ProjectManifest.model_validate(manifest_dict())
    assert manifest.grade_preset == "none"
    assert manifest.subtitle_style == "karaoke"
    assert manifest.show_hook is True
    assert manifest.letterbox is False
    assert manifest.color_atmosphere == ""
    for scene in manifest.scenes:
        assert scene.end_image_prompt == ""
        assert scene.black_lead_sec == 0.0
        assert scene.fade_in_sec == 0.0
        assert scene.end_image_path is None


def test_scene_cinema_fields_validate_bounds() -> None:
    def _scenes(**scene1_overrides: Any) -> list[dict]:
        scenes = [scene_dict(1, **scene1_overrides)]
        scenes.extend(scene_dict(i) for i in range(2, 5))
        return scenes

    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(
            manifest_dict(scenes=_scenes(black_lead_sec=2.5))
        )
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(
            manifest_dict(scenes=_scenes(fade_in_sec=1.0))
        )
    # Boundary values are accepted.
    ok = ProjectManifest.model_validate(
        manifest_dict(
            scenes=_scenes(
                black_lead_sec=2.0,
                fade_in_sec=0.5,
                end_image_prompt="the hero falls",
            )
        )
    )
    assert ok.scenes[0].black_lead_sec == 2.0
    assert ok.scenes[0].fade_in_sec == 0.5
    assert ok.scenes[0].end_image_prompt == "the hero falls"


# ---------------------------------------------------------------------------
# S2 — Auto-FLF2V: end keyframes in the images stage
# ---------------------------------------------------------------------------


def test_end_keyframe_prompt_exact_text() -> None:
    manifest = ProjectManifest.model_validate(
        manifest_with_scene(
            1,
            end_image_prompt="  the hero falls to his knees in the ash  ",
        )
    )
    prompt = comfy._end_keyframe_prompt(manifest.scenes[0])
    assert prompt == (
        "Keep the exact same actor identity, face, hair, wardrobe, lighting, "
        "color atmosphere, camera angle and background environment from "
        "picture 1. Seamlessly evolve ONLY the pose, action and energy state "
        "into this ending moment: the hero falls to his knees in the ash"
    )


def test_render_images_auto_flf2v_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End frame rendered from the keyframe: seed +1, identity-locked prompt."""
    data = manifest_with_scene(
        1,
        seed=41,
        end_image_prompt="the hero falls to his knees in the ash",
    )
    project_dir = write_project(tmp_path, data, name="flf2v_proj")
    (project_dir / "01_images").mkdir()
    env = _flf2v_env(monkeypatch, tmp_path)
    manifest = ProjectManifest.model_validate(data)

    results = comfy.render_images(
        project_dir, manifest, settings=make_settings(), client=SimpleNamespace()
    )

    assert [r.status for r in results] == ["rendered", "rendered", "rendered", "rendered"]
    # The end keyframe landed and is recorded in the manifest (memory + disk).
    end_file = project_dir / "01_images" / "scene_01_end.png"
    assert end_file.is_file()
    assert manifest.scenes[0].end_image_path == "01_images/scene_01_end.png"
    assert manifest.scenes[0].image_status == "rendered"
    on_disk = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["scenes"][0]["end_image_path"] == "01_images/scene_01_end.png"
    # The uploaded picture 1 is the just-rendered keyframe.
    assert env.uploads == [project_dir / "01_images" / "scene_01.png"]
    # The submitted workflow: seed +1, identity-locked positive prompt, safe negative.
    assert len(env.submitted) == 1
    workflow = env.submitted[0]
    ks_ids = comfy.find_nodes_by_class(workflow, "KSampler")
    assert len(ks_ids) == 1
    assert workflow[ks_ids[0]]["inputs"]["seed"] == 42
    positive, negative = comfy.qwen_text_encode_nodes(workflow)
    assert workflow[positive]["inputs"]["prompt"] == comfy._end_keyframe_prompt(
        manifest.scenes[0]
    )
    assert workflow[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE
    load_ids = comfy.find_nodes_by_class(workflow, "LoadImage")
    assert len(load_ids) == 1
    assert workflow[load_ids[0]]["inputs"]["image"] == "uploaded_key.png"


def test_render_images_auto_flf2v_failure_warns_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed end-frame render warns and leaves the scene on plain I2V."""
    data = manifest_with_scene(
        1,
        seed=41,
        end_image_prompt="the hero falls to his knees in the ash",
    )
    project_dir = write_project(tmp_path, data, name="flf2v_fail_proj")
    (project_dir / "01_images").mkdir()
    _flf2v_env(monkeypatch, tmp_path, upload_error=RuntimeError("boom"))
    manifest = ProjectManifest.model_validate(data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = comfy.render_images(
            project_dir, manifest, settings=make_settings(), client=SimpleNamespace()
        )

    assert [r.status for r in results] == ["rendered"] * 4
    assert len(caught) == 1
    assert str(caught[0].message) == (
        "scene 01: Auto-FLF2V end frame failed (boom); "
        "falling back to the plain I2V route"
    )
    # Best-effort contract: the keyframe survives, the end frame does not exist.
    assert manifest.scenes[0].end_image_path is None
    assert manifest.scenes[0].image_status == "rendered"
    assert (project_dir / "01_images" / "scene_01.png").is_file()
    assert not (project_dir / "01_images" / "scene_01_end.png").exists()


def test_render_images_auto_flf2v_skipped_without_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No wan22_flf2v_api.json installed -> no end frame, no warning, no error."""
    data = manifest_with_scene(
        1, end_image_prompt="the hero falls to his knees in the ash"
    )
    project_dir = write_project(tmp_path, data, name="flf2v_nowf_proj")
    (project_dir / "01_images").mkdir()
    _flf2v_env(monkeypatch, tmp_path, with_flf2v=False)

    def _must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("_render_end_frame must not run without the workflow")

    monkeypatch.setattr(comfy, "_render_end_frame", _must_not_run)
    manifest = ProjectManifest.model_validate(data)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = comfy.render_images(
            project_dir, manifest, settings=make_settings(), client=SimpleNamespace()
        )

    assert [r.status for r in results] == ["rendered"] * 4
    assert not [w for w in caught if "Auto-FLF2V" in str(w.message)]
    assert manifest.scenes[0].end_image_path is None


def test_render_images_auto_flf2v_skipped_in_v2v_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2v projects keep the source frame as the single creative input."""
    data = manifest_with_scene(1, end_image_prompt="the hero falls to his knees")
    data["v2v_mode"] = True
    project_dir = write_project(tmp_path, data, name="flf2v_v2v_proj")
    (project_dir / "01_images").mkdir()
    _flf2v_env(monkeypatch, tmp_path, with_flf2v=True)
    calls: list[Any] = []

    def _recorder(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(comfy, "_render_end_frame", _recorder)
    manifest = ProjectManifest.model_validate(data)

    results = comfy.render_images(
        project_dir, manifest, settings=make_settings(), client=SimpleNamespace()
    )

    assert [r.status for r in results] == ["rendered"] * 4
    assert calls == []
    assert manifest.scenes[0].end_image_path is None


def test_render_end_frame_missing_keyframe_returns_none_quietly(
    tmp_path: Path,
) -> None:
    """_render_end_frame on a project without the keyframe: None, no warning."""
    manifest = ProjectManifest.model_validate(manifest_dict())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = comfy._render_end_frame(
            tmp_path, manifest.scenes[0], make_settings(), SimpleNamespace()
        )
    assert result is None
    assert not [w for w in caught if "Auto-FLF2V" in str(w.message)]


# ---------------------------------------------------------------------------
# S3 — grade presets in the assembly filtergraph
# ---------------------------------------------------------------------------


def test_grade_preset_constants() -> None:
    assert set(GRADE_PRESETS) == {
        "none", "amber_epic", "cold_noir", "blockbuster_vfx"
    }
    assert GRADE_PRESETS["none"] == ""
    assert GRADE_PRESETS["amber_epic"] == (
        "eq=contrast=1.06:saturation=1.12,"
        "colorbalance=rs=0.05:gs=0.01:bs=-0.05:rm=0.09:gm=0.03:bm=-0.07:"
        "rh=0.04:gh=0.01:bh=-0.03"
    )
    assert GRADE_PRESETS["cold_noir"] == (
        "eq=contrast=1.04:saturation=0.72:brightness=0.02:gamma=1.08,"
        "colorbalance=rs=-0.04:gs=-0.01:bs=0.08:rm=-0.05:gm=-0.02:bm=0.07:"
        "rh=-0.03:gh=-0.01:bh=0.04"
    )
    # Blockbuster VFX: SOFT contrast/saturation + light sharpening, ZERO grain
    # and ZERO vignette (the Bloque 6 grade's noise/vignette painted over the
    # generated VFX detail); the old punchy curve pushed AI frames toward
    # neon/2D-looking VFX, so the curve was softened (1.05/1.06/0.22).
    assert GRADE_PRESETS["blockbuster_vfx"] == (
        "eq=contrast=1.05:saturation=1.06:gamma=1.01,"
        "unsharp=5:5:0.22:5:5:0.0"
    )
    assert CINEMA_GRADE_FILTERS == (
        "eq=contrast=1.05:saturation=0.92,vignette=PI/5,noise=alls=2:allf=t+u"
    )


def test_render_final_grade_preset_replaces_cinema_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A preset REPLACES the Bloque 6 grade instead of chaining after it: two
    contrast curves in series double-contrasted the image and crushed the
    shadows to black (levi_vs_beast_v4 draft audit)."""
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, grade_preset="amber_epic")
    graph = _graph_of(env)
    assert f"[cv]{GRADE_PRESETS['amber_epic']}[cgrade]" in graph
    assert CINEMA_GRADE_FILTERS not in graph  # no double contrast
    assert "[cgrade]ass=" in graph  # grade runs BEFORE the subtitle burn


def test_render_final_cold_noir_does_not_stack_cinema_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cold_noir with the default cinema_grade=True runs ALONE: the softened
    eq keeps the shadow detail and the cold colorbalance survives."""
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, grade_preset="cold_noir")
    graph = _graph_of(env)
    assert f"[cv]{GRADE_PRESETS['cold_noir']}[cgrade]" in graph
    assert CINEMA_GRADE_FILTERS not in graph  # no double contrast
    assert "eq=contrast=1.04:saturation=0.72:brightness=0.02:gamma=1.08" in graph
    assert "colorbalance=rs=-0.04" in graph  # the cold balance is preserved


def test_render_final_preset_without_cinema_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, cinema_grade=False, grade_preset="cold_noir")
    graph = _graph_of(env)
    assert f"[cv]{GRADE_PRESETS['cold_noir']}[cgrade]" in graph
    assert CINEMA_GRADE_FILTERS not in graph


def test_render_final_unknown_grade_preset_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    _assemble_env(monkeypatch)
    with pytest.raises(ValueError) as excinfo:
        render_final(project_dir, grade_preset="bogus")
    # The available list derives from GRADE_PRESETS, so it tracks the presets.
    assert str(excinfo.value) == (
        "unknown grade_preset 'bogus' (available: "
        + ", ".join(sorted(GRADE_PRESETS))
        + ")"
    )


def test_render_final_grade_preset_falls_back_to_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(
        tmp_path,
        manifest_overrides={"grade_preset": "amber_epic", "letterbox": True},
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir)  # no kwargs: manifest values win
    graph = _graph_of(env)
    assert GRADE_PRESETS["amber_epic"] in graph
    assert "pad=1080:1920:0:(oh-ih)/2:black" in graph


# ---------------------------------------------------------------------------
# S4 — letterbox bars
# ---------------------------------------------------------------------------


def test_letterbox_inner_size_units() -> None:
    assert _letterbox_inner_size(1080, 1920) == (1080, 608)  # portrait 9:16 inner
    assert _letterbox_inner_size(1920, 1080) == (1920, 804)  # 2.39:1 scope
    assert _letterbox_inner_size(720, 1280) == (720, 406)  # 405 -> even 406
    for width, height in ((1080, 1920), (1920, 1080), (720, 1280)):
        inner_w, inner_h = _letterbox_inner_size(width, height)
        assert inner_w % 2 == 0 and inner_h % 2 == 0  # libx264 requirement
        assert inner_w <= width and inner_h <= height


def test_render_final_letterbox_portrait_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, letterbox=True)
    graph = _graph_of(env)
    assert "scale=1080:608:force_original_aspect_ratio=increase" in graph
    assert "crop=1080:608" in graph
    # setsar + fps ride INSIDE the inner frame (before the FX and the bar
    # pad), like the tiktok_frame and full-frame branches: the FX crop
    # always sees a fixed, evenly sampled inner frame.
    assert "crop=1080:608,setsar=1,fps=24,pad=1080:1920:0:(oh-ih)/2:black" in graph


def test_render_final_letterbox_landscape_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(
        tmp_path, manifest_overrides={"aspect_ratio": "16:9"}
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir, letterbox=True)
    graph = _graph_of(env)
    assert "scale=1920:804:force_original_aspect_ratio=increase" in graph
    assert "pad=1920:1080:0:(oh-ih)/2:black" in graph


def test_render_final_without_letterbox_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in graph
    assert "pad=1080:1920" not in graph
    assert "tpad" not in graph


# ---------------------------------------------------------------------------
# S5 — black lead, fade-in, music fades, SFX offsets
# ---------------------------------------------------------------------------


def test_black_lead_extends_timeline_and_mutes_music(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scene 2 with a 1s black lead: total 21.0s, delayed audio, muted bed."""
    project_dir = _assemble_project(
        tmp_path, scene_overrides={2: {"black_lead_sec": 1.0}}
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    # Video: black screen prepended AFTER fps.
    assert "tpad=start_duration=1.000:color=black" in graph
    # Audio: voice delayed to the content start, window padded to match concat.
    assert "adelay=1000:all=1" in graph
    assert "apad=whole_dur=6.000" in graph
    assert "apad=whole_dur=5.000" in graph  # the other scenes stay tight
    assert "adelay=0:all=1" not in graph
    # Music: cumulative black window (scene 2 starts at t=5.0) mutes the bed.
    assert "volume=0:enable='between(t,5.000,6.000)'" in graph
    # Unconditional fades bookend the 21.0s reel; the gain stays adjacent.
    assert "afade=t=in:st=0:d=0.35" in graph
    assert "afade=t=out:st=19.800:d=1.2" in graph
    assert "between(t,5.000,6.000)',volume=0.42[msc]" in graph
    # Total duration reaches the SFX bed trim (clean cuts, no overlap).
    assert "atrim=duration=21.000" in graph
    # Cut whooshes reference the CONTENT start: 6.0-0.18 and 16.0-0.18.
    assert "adelay=5820:all=1" in graph
    assert "adelay=15820:all=1" in graph


def test_black_lead_repaints_pure_black_after_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cinema v7 root cause: the grade's noise=alls=2 grain paints over the
    tpad black-lead frames. A labeled drawbox repaints pure black over every
    black window AFTER the grade and BEFORE the subtitle burn — riding ON the
    graded stream (a standalone unlabeled chain makes real ffmpeg reject the
    graph: every input stream is already consumed by concat)."""
    project_dir = _assemble_project(
        tmp_path, scene_overrides={2: {"black_lead_sec": 1.0}}
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    # Scene 2 starts at t=5.0: the black window is 5.000-6.000.
    assert (
        "[cgrade]drawbox=x=0:y=0:w=iw:h=ih:color=black@1:t=fill:"
        "enable='between(t,5.000,6.000)'[cblack]" in graph
    )
    # Ordering: grade -> drawbox -> subtitle burn (the ass filter reads the
    # drawbox output; bare "ass="/"pad=" would false-match lowpass=/apad=).
    assert "[cblack]ass=" in graph
    assert graph.index("[cgrade]drawbox") > graph.index("[cv]eq=contrast=1.05")


def test_no_black_lead_no_drawbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Projects without black leads never pay the drawbox cost: the graph
    stays exactly as before (no drawbox, no cblack labels)."""
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    assert "drawbox=" not in graph
    assert "[cblack" not in graph


def test_drawbox_rides_before_tiktok_pad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With tiktok_frame the pad reads the drawbox output ([cblack]), so the
    portrait bars stay pure black and the grain never touches them."""
    project_dir = _assemble_project(
        tmp_path, scene_overrides={2: {"black_lead_sec": 1.0}}
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir, tiktok_frame=True)
    graph = _graph_of(env)
    assert "[cblack]pad=" in graph
    assert "[vtik]ass=" in graph
    assert graph.index("[cgrade]drawbox") < graph.index("[cblack]pad=")


def test_fade_in_dips_video_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(
        tmp_path,
        scene_overrides={
            1: {"black_lead_sec": 1.0, "fade_in_sec": 0.4},
            3: {"fade_in_sec": 0.25},
        },
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    # Fade starts after the black lead; tpad precedes the fade in the chain.
    assert "fade=t=in:st=1.000:d=0.400" in graph
    assert graph.index("tpad=start_duration=1.000") < graph.index(
        "fade=t=in:st=1.000"
    )
    # Fade without black lead starts at 0.
    assert "fade=t=in:st=0.000:d=0.250" in graph


def test_burn_subtitles_false_skips_ass_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, burn_subtitles=False)
    graph = _graph_of(env)
    # The subtitle burn is the only producer of the [vout] label; without it
    # the graph must not carry an ass= overlay (lowpass=/highpass= also contain
    # the literal "ass=" substring, so [vout] is the reliable signal).
    assert "[vout]" not in graph
    assert "captions.ass" not in graph
    # Default (captions.ass on disk) keeps burning them.
    env.ffmpeg_calls.clear()
    render_final(project_dir)
    assert "[vout]" in _graph_of(env)
    assert "captions.ass" in _graph_of(env)


def test_music_bed_fades_unit() -> None:
    assert _music_bed_fades(20.0, [(0.0, 1.0), (5.5, 6.25)]) == (
        "afade=t=in:st=0:d=0.35,afade=t=out:st=18.800:d=1.2,"
        "volume=0:enable='between(t,0.000,1.000)',"
        "volume=0:enable='between(t,5.500,6.250)',"
    )
    # No black windows: fades only, comma-terminated for the gain tail.
    assert _music_bed_fades(10.0, []) == (
        "afade=t=in:st=0:d=0.35,afade=t=out:st=8.800:d=1.2,"
    )


def test_sfx_events_reference_content_start() -> None:
    """Whooshes on odd boundaries, impacts on climax, both at the content start."""
    plan = [
        _ScenePlan(clip=Path("c1"), audio=None, clip_dur=5.0, eff_dur=5.0),
        _ScenePlan(
            clip=Path("c2"),
            audio=None,
            clip_dur=4.0,
            eff_dur=4.0,
            impact=True,
            black_lead_sec=1.0,
        ),
        _ScenePlan(
            clip=Path("c3"), audio=None, clip_dur=5.0, eff_dur=5.0, black_lead_sec=0.5
        ),
        _ScenePlan(clip=Path("c4"), audio=None, clip_dur=3.0, eff_dur=3.0),
    ]
    events = _sfx_events(plan)
    # Whoosh only on ODD boundaries (index 1 and 3), impact on the climax scene.
    assert [kind for kind, _ in events] == ["whoosh", "impact", "whoosh"]
    # index 1: content_start = 5.0 + 1.0 black lead = 6.0.
    assert events[0][1] == pytest.approx(5.82)  # 6.0 - 0.18 whoosh lead
    assert events[1][1] == pytest.approx(6.0)  # impact rides the content start
    # index 3: content_start = 10.0 + (5.0+0.5) = 15.5 (even-index scene 3 adds
    # its eff+lead to the offset without emitting a whoosh).
    assert events[2][1] == pytest.approx(15.32)  # 15.5 - 0.18


def test_sfx_events_dropped_when_foley_exists() -> None:
    plan = [
        _ScenePlan(
            clip=Path("c1"),
            audio=None,
            clip_dur=5.0,
            eff_dur=5.0,
            foley=Path("f1.wav"),
        ),
    ]
    assert _sfx_events(plan) == []


# ---------------------------------------------------------------------------
# S6 — subtitle styles
# ---------------------------------------------------------------------------


def test_subtitle_styles_constant() -> None:
    assert SUBTITLE_STYLES == ("karaoke", "cinema", "none")


def test_render_subtitles_none_deletes_stale_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    _assemble_env(monkeypatch)
    captions = project_dir / "04_subtitles" / "captions.ass"
    assert captions.is_file()
    result = render_subtitles(project_dir, settings=make_settings(), style="none")
    assert result == captions
    assert not captions.exists()


def test_render_subtitles_invalid_style_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(tmp_path)
    _assemble_env(monkeypatch)
    with pytest.raises(ValueError) as excinfo:
        render_subtitles(project_dir, settings=make_settings(), style="bogus")
    assert str(excinfo.value) == (
        "unknown subtitle_style 'bogus' (available: karaoke, cinema, none)"
    )
    # The manifest value is validated too (style=None -> manifest wins).
    data = manifest_dict(subtitle_style="weird")
    weird_dir = write_project(tmp_path, data, name="weird_proj")
    with pytest.raises(ValueError) as excinfo:
        render_subtitles(weird_dir, settings=make_settings())
    assert str(excinfo.value) == (
        "unknown subtitle_style 'weird' (available: karaoke, cinema, none)"
    )


def test_render_subtitles_cinema_style_static_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cinema: one static Dialogue per scene, black-lead aware, NO whisper."""
    project_dir = _assemble_project(
        tmp_path,
        scene_overrides={
            1: {"subtitle_text": "The storm breaks."},
            2: {"black_lead_sec": 1.0},
        },
    )
    _assemble_env(monkeypatch)

    class _NoWhisper:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("the whisper model must never load for cinema style")

    monkeypatch.setattr(subtitles, "WhisperModel", _NoWhisper)

    captions = render_subtitles(project_dir, settings=make_settings(), style="cinema")
    text = captions.read_text(encoding="utf-8")
    # Scene 1 (subtitle_text wins): 0.0 -> 5.0.
    assert "Dialogue: 0,0:00:00.00,0:00:05.00,Captions,,0,0,0,,The storm breaks." in text
    # Scene 2 (narration fallback): content starts AFTER the 1s black lead.
    assert "Dialogue: 0,0:00:06.00,0:00:11.00,Captions,,0,0,0,,line 2" in text
    # Scene 3 keeps the timeline contiguous: 11.0 -> 16.0.
    assert "Dialogue: 0,0:00:11.00,0:00:16.00,Captions,,0,0,0,,line 3" in text
    # Cinema never shows the hook overlay.
    assert "Dialogue: 0,0:00:00.00,0:00:02.80,Hook" not in text


def test_render_subtitles_karaoke_show_hook_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _assemble_project(
        tmp_path, scene_overrides={2: {"black_lead_sec": 1.0}}
    )
    _assemble_env(monkeypatch)
    script = {
        "scene_01.wav": [(0.0, 0.4, "line"), (0.4, 0.9, "one")],
        "scene_02.wav": [(0.0, 0.5, "two"), (0.5, 1.0, "words")],
    }
    _karaoke_env(monkeypatch, script)

    captions = render_subtitles(project_dir, settings=make_settings())
    text = captions.read_text(encoding="utf-8")
    # Karaoke default: hook overlay present (manifest.show_hook True).
    assert "Dialogue: 0,0:00:00.00,0:00:02.80,Hook,,0,0,0,," in text
    assert "line" in text and "one" in text
    # Scene 2 content starts at 5.0 + 1.0 black lead = 6.0.
    assert "0:00:06.00" in text
    assert "two" in text and "words" in text

    # show_hook=False drops the hook overlay (styles stay defined).
    no_hook_dir = _assemble_project(
        tmp_path,
        manifest_overrides={"show_hook": False},
        scene_overrides={2: {"black_lead_sec": 1.0}},
        name="no_hook_proj",
    )
    captions2 = render_subtitles(no_hook_dir, settings=make_settings(), style="karaoke")
    text2 = captions2.read_text(encoding="utf-8")
    assert "Dialogue: 0,0:00:00.00,0:00:02.80,Hook" not in text2
    assert "Style: Hook," in text2  # the style definition itself remains


def test_render_ass_show_hook_unit() -> None:
    manifest = ProjectManifest.model_validate(manifest_dict())
    with_hook = _render_ass(manifest, "DejaVu Sans", [], show_hook=True)
    assert "Dialogue: 0,0:00:00.00,0:00:02.80,Hook,,0,0,0,," in with_hook
    without_hook = _render_ass(manifest, "DejaVu Sans", [], show_hook=False)
    assert "Dialogue: 0,0:00:00.00,0:00:02.80,Hook" not in without_hook
    assert "Style: Hook," in without_hook


# ---------------------------------------------------------------------------
# S7 — director stamping + color atmosphere
# ---------------------------------------------------------------------------


def test_stamp_cinematic_look() -> None:
    manifest = ProjectManifest.model_validate(manifest_dict())
    manifest.scenes[1].image_prompt = "   "  # whitespace-only: stays untouched
    original_first = manifest.scenes[0].image_prompt
    result = _stamp_cinematic_look(
        manifest,
        grade_preset="amber_epic",
        subtitle_style="cinema",
        show_hook=False,
        letterbox=True,
        color_atmosphere="  amber dusk  ",
    )
    assert result is manifest
    assert manifest.grade_preset == "amber_epic"
    assert manifest.subtitle_style == "cinema"
    assert manifest.show_hook is False
    assert manifest.letterbox is True
    assert manifest.color_atmosphere == "amber dusk"
    assert manifest.scenes[0].image_prompt == (
        f"{original_first} Color atmosphere: amber dusk."
    )
    assert manifest.scenes[1].image_prompt == "   "


def test_stamp_cinematic_look_defaults_are_noops() -> None:
    manifest = ProjectManifest.model_validate(manifest_dict())
    _stamp_cinematic_look(manifest)
    assert manifest.grade_preset == "none"
    assert manifest.subtitle_style == "karaoke"
    assert manifest.show_hook is True
    assert manifest.letterbox is False
    assert manifest.color_atmosphere == ""
    for scene in manifest.scenes:
        assert scene.image_prompt == f"gritty 35mm battlefield scene {scene.scene_id} at golden hour"


def test_with_color_atmosphere_unit() -> None:
    assert _with_color_atmosphere("plain prompt", "") == "plain prompt"
    assert _with_color_atmosphere("plain prompt  ", "warm firelight") == (
        "plain prompt Color atmosphere: warm firelight."
    )


# ---------------------------------------------------------------------------
# S8 — plan_to_manifest cinematic stamping (Gemini route)
# ---------------------------------------------------------------------------


def _plan_dict() -> dict:
    scenes = []
    for i in range(8):
        scenes.append(
            {
                "start_sec": i * 2.0,
                "end_sec": (i + 1) * 2.0,
                "best_frame_sec": i * 2.0 + 0.5,
                "character_refs": [],
                "visual_hint": "",
                "narration_text": "",
                "subtitle_text": None,
                "image_prompt": f"35mm photorealistic shot {i} with plenty of length",
                "motion_prompt": "slow dolly in through the dust",
                "camera_movement": "static",
                "sfx_cue": "wind howling",
                "end_image_prompt": (
                    "the hero raises the blade" if i == 7 else ""
                ),
            }
        )
    return {
        "anime_series": "Test Saga",
        "section_start": "00:00",
        "section_end": "00:20",
        "project_id": "test_plan",
        "title": "Test Plan Reel",
        "hook_text_overlay": "Who survives?",
        "caption": "A test reel built for plan_to_manifest stamping.",
        "hashtags": ["#a", "#b", "#c"],
        "music_mood": "dark orchestral, 70 BPM",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "Who wins?",
        "voice_instruct": "calm narrator",
        "characters": [],
        "character_profiles": [],
        "scenes": scenes,
    }


def test_plan_to_manifest_stamps_cinematic_look() -> None:
    plan = GeminiVideoPlan.model_validate(_plan_dict())
    segments = [
        {
            "duration_sec": 2.0,
            "source_clip_path": f"00_source/seg_{i:02d}.mp4",
            "source_frame_path": f"00_source/frame_{i:02d}.png",
        }
        for i in range(8)
    ]
    manifest = plan_to_manifest(
        plan,
        segments,
        project_slug="test_plan",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
        grade_preset="cold_noir",
        subtitle_style="cinema",
        show_hook=False,
        letterbox=True,
        color_atmosphere="moonlit teal",
    )
    assert manifest.grade_preset == "cold_noir"
    assert manifest.subtitle_style == "cinema"
    assert manifest.show_hook is False
    assert manifest.letterbox is True
    assert manifest.color_atmosphere == "moonlit teal"
    # The atmosphere clause rides every scene's image_prompt at generation.
    for scene in manifest.scenes:
        assert scene.image_prompt.endswith("Color atmosphere: moonlit teal.")
    # The plan's end_image_prompt rides through for the Auto-FLF2V route.
    assert manifest.scenes[7].end_image_prompt == "the hero raises the blade"
    assert manifest.scenes[0].end_image_prompt == ""
    # Real segment stamps stay mechanical (never drift from the cuts).
    assert manifest.scenes[0].source_clip_path == "00_source/seg_00.mp4"
    assert manifest.scenes[0].source_frame_path == "00_source/frame_00.png"
    assert manifest.scenes[0].duration_sec == 2.0
    assert manifest.v2v_mode is False


# ---------------------------------------------------------------------------
# S9 — CLI wiring
# ---------------------------------------------------------------------------


def test_render_cli_web_refs_default_on_and_no_web_refs_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Web refs are ON by default: refs for ALL characters are fetched
    before the images stage; --no-web-refs opts out of ALL fetching (the
    reconcile + cast and the images stage still run)."""
    project_dir = write_project(
        tmp_path, manifest_dict(characters=["Pitou"]), name="cli_render_proj"
    )
    web_ref_calls: list[Any] = []
    image_calls: list[Any] = []

    def fake_ensure_refs(characters, project, context=None, character_contexts=None):
        web_ref_calls.append((list(characters), project, context))
        return []

    def fake_render_images(project, manifest, **kwargs):
        image_calls.append((project, kwargs))
        return []

    from studio import vision

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(cli, "ensure_character_refs", fake_ensure_refs)
    monkeypatch.setattr(comfy, "render_images", fake_render_images)
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **k: [])
    monkeypatch.setattr(vision, "reconcile_character_profiles", lambda *a, **k: {})
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kwargs: None)

    runner = CliRunner()
    # Default: the fetch runs for ALL characters before the images stage.
    result = runner.invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa"],
    )
    assert result.exit_code == 0, result.output
    assert web_ref_calls == [(["Pitou"], project_dir, "Cinema Look Test Reel")]
    assert len(image_calls) == 1

    # --no-web-refs: the fetch never runs; reconcile + cast + images still do.
    web_ref_calls.clear()
    image_calls.clear()
    result = runner.invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa",
         "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert web_ref_calls == []
    assert len(image_calls) == 1


def test_subtitles_cli_style_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict(), name="cli_subs_proj")
    calls: list[Any] = []

    def fake_render_subtitles(project, *, settings=None, style=None):
        calls.append((project, style))
        return project / "04_subtitles" / "captions.ass"

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "render_subtitles", fake_render_subtitles)

    runner = CliRunner()
    result = runner.invoke(cli.app, ["subtitles", str(project_dir), "--style", "cinema"])
    assert result.exit_code == 0, result.output
    assert calls == [(project_dir, "cinema")]

    calls.clear()
    result = runner.invoke(cli.app, ["subtitles", str(project_dir)])
    assert result.exit_code == 0, result.output
    assert calls == [(project_dir, None)]

    # An invalid style surfaces as exit code 1 (no traceback).
    def fake_raise(project, *, settings=None, style=None):
        raise ValueError(
            "unknown subtitle_style 'bogus' (available: karaoke, cinema, none)"
        )

    monkeypatch.setattr(cli, "render_subtitles", fake_raise)
    result = runner.invoke(
        cli.app, ["subtitles", str(project_dir), "--style", "bogus"]
    )
    assert result.exit_code == 1


def test_assemble_cli_grade_and_letterbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict(), name="cli_assemble_proj")
    calls: list[dict] = []

    def fake_render_final(project, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(final_video_path="05_output/draft.mp4")

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "render_final", fake_render_final)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["assemble", str(project_dir), "--grade", "cold_noir", "--letterbox"],
    )
    assert result.exit_code == 0, result.output
    assert calls[-1]["grade_preset"] == "cold_noir"
    assert calls[-1]["letterbox"] is True
    assert calls[-1]["cinema_grade"] is True

    result = runner.invoke(
        cli.app,
        ["assemble", str(project_dir), "--no-cinema-grade", "--no-letterbox"],
    )
    assert result.exit_code == 0, result.output
    assert calls[-1]["cinema_grade"] is False
    assert calls[-1]["letterbox"] is False
    assert calls[-1]["grade_preset"] is None

    # An unknown preset surfaces as exit code 1 (no traceback).
    def fake_raise(project, **kwargs):
        raise ValueError(
            "unknown grade_preset 'bogus' (available: amber_epic, cold_noir, none)"
        )

    monkeypatch.setattr(cli, "render_final", fake_raise)
    result = runner.invoke(
        cli.app, ["assemble", str(project_dir), "--grade", "bogus"]
    )
    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# S10 — MCP wiring
# ---------------------------------------------------------------------------


def test_mcp_create_episode_validates_subtitle_style(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _must_not_generate(*args: object, **kwargs: object) -> None:
        raise AssertionError("generate_manifest must not run for an invalid style")

    monkeypatch.setattr(mcp_server, "generate_manifest", _must_not_generate)
    with pytest.raises(ValueError) as excinfo:
        mcp_server.create_episode("an idea", subtitle_style="bogus")
    assert str(excinfo.value) == (
        "subtitle_style must be one of: karaoke, cinema, none"
    )


def test_mcp_create_from_video_validates_subtitle_style(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: pytest.fail("must not reach settings")
    )
    with pytest.raises(ValueError) as excinfo:
        mcp_server.create_from_video("source.mp4", subtitle_style="nope")
    assert str(excinfo.value) == (
        "subtitle_style must be one of: karaoke, cinema, none"
    )


def test_mcp_assemble_episode_passes_cinematic_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "mcp_proj"
    project_dir.mkdir()
    calls: list[dict] = []

    def fake_render_final(project, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(project_id="x", final_video_path="05_output/draft.mp4")

    monkeypatch.setattr(mcp_server, "_resolve_project_dir", lambda p: project_dir)
    monkeypatch.setattr(mcp_server, "get_settings", lambda: make_settings())
    monkeypatch.setattr(mcp_server, "render_final", fake_render_final)

    result = mcp_server.assemble_episode(
        project="whatever", grade_preset="amber_epic", letterbox=True
    )
    assert result == {
        "project_id": "x",
        "final_video_path": "05_output/draft.mp4",
    }
    assert calls == [
        {
            "settings": calls[0]["settings"],
            "music": None,
            "fast_nvenc": False,
            "cinema_grade": True,
            "grade_preset": "amber_epic",
            "letterbox": True,
            "tiktok_frame": None,
            "no_music": False,
            "native_audio_deharsh": False,
        }
    ]
    assert calls[0]["settings"].assets_dir is not None

    # None keeps the manifest values (no override).
    calls.clear()
    mcp_server.assemble_episode(project="whatever")
    assert calls[0]["grade_preset"] is None
    assert calls[0]["letterbox"] is None


# ---------------------------------------------------------------------------
# S11 — audit fixes on top of a1e5b2e: web-refs ordering, cinema subtitle
# typography, Gemini cinematic suggestions, subtitle_style=none burn guard.
# ---------------------------------------------------------------------------


def _captions_style_fields(doc: str) -> list[str]:
    """Split the ``Style: Captions,...`` line of an ASS document on commas."""
    line = next(l for l in doc.splitlines() if l.startswith("Style: Captions,"))
    return line.split(",")


def _plan_segments(count: int = 8) -> list[dict]:
    """Minimal on-disk segment stubs for plan_to_manifest (one per scene)."""
    return [
        {
            "duration_sec": 2.0,
            "source_clip_path": f"00_source/seg_{i:02d}.mp4",
            "source_frame_path": f"00_source/frame_{i:02d}.png",
        }
        for i in range(count)
    ]


# --- Fix 1: --web-refs must fetch references BEFORE casting -----------------


def test_render_cli_web_refs_runs_before_casting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Web refs are ON by default: refs for ALL characters are fetched
    first, the casting sheets are reconciled, then the cast runs; the
    profileless-subset fetch is gone. --no-web-refs skips the fetch only."""
    project_dir = write_project(
        tmp_path, manifest_dict(characters=["Pitou"]), name="cli_webrefs_order"
    )
    calls: list[tuple] = []

    def fake_ensure(characters, project, *, client=None, context="", character_contexts=None):
        calls.append(("ensure", list(characters), context))
        return []

    def fake_reconcile(project, manifest, **kwargs):
        calls.append(("reconcile",))
        return {}

    def fake_cast(project, characters, **kwargs):
        calls.append(("cast", list(characters)))
        return []

    from studio import vision

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(cli, "ensure_character_refs", fake_ensure)
    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    monkeypatch.setattr(comfy, "render_images", lambda *a, **k: [])
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload",
         "--no-qa"],
    )
    assert result.exit_code == 0, result.output
    # ONE ensure (all characters, title context) -> reconcile -> cast: the
    # profileless-subset fetch is gone (web refs cover EVERY character).
    assert calls == [
        ("ensure", ["Pitou"], "Cinema Look Test Reel"),
        ("reconcile",),
        ("cast", ["Pitou"]),
    ]

    # --no-web-refs: no fetch at all, but reconcile + cast still run.
    calls.clear()
    result = runner.invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload",
         "--no-qa", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert calls == [("reconcile",), ("cast", ["Pitou"])]


def test_mcp_render_episode_web_refs_runs_before_casting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity: the web_refs fetch precedes casting and replaces the
    profileless subset fetch."""
    from studio import vram

    projects = tmp_path / "projects"
    project = projects / "webrefs"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(manifest_dict(project_id="webrefs", characters=["Pitou"])),
        encoding="utf-8",
    )
    calls: list[tuple] = []

    def fake_ensure(characters, project_dir, *, client=None, context="", character_contexts=None):
        calls.append(("ensure", list(characters), context))
        return []

    def fake_cast(project_dir, characters, **kwargs):
        calls.append(("cast", list(characters)))
        return []

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(mcp_server, "ensure_character_refs", fake_ensure)
    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    monkeypatch.setattr(comfy, "render_images", lambda *a, **k: [])
    monkeypatch.setattr(comfy, "render_clips", lambda *a, **k: [])

    mcp_server.render_episode("webrefs", stage="images", no_unload=True, web_refs=True)
    assert calls == [
        ("ensure", ["Pitou"], "Cinema Look Test Reel"),
        ("cast", ["Pitou"]),
    ]


# --- Fix 2: cinema subtitle typography --------------------------------------


def test_render_ass_cinema_typography_portrait() -> None:
    """Cinema style: white static text, 44px, thin border, shadow, low margin."""
    manifest = ProjectManifest.model_validate(manifest_dict())
    doc = _render_ass(manifest, "DejaVu Sans", [], show_hook=False, cinema_style=True)
    f = _captions_style_fields(doc)
    assert f[2] == "44"           # fontsize (9:16)
    assert f[3] == "&H00FFFFFF"   # primary white
    assert f[4] == "&H00FFFFFF"   # secondary white (no karaoke highlight)
    assert f[16] == "2"           # outline
    assert f[17] == "1"           # shadow
    assert f[21] == "160"         # marginv (9:16 without letterbox)


def test_render_ass_cinema_typography_letterbox_and_landscape() -> None:
    """Letterbox pushes captions into the lower bar; 16:9 uses 38px / margin 60."""
    lb = ProjectManifest.model_validate(manifest_dict(letterbox=True))
    f = _captions_style_fields(
        _render_ass(lb, "DejaVu Sans", [], show_hook=False, cinema_style=True)
    )
    assert f[21] == "480"
    land = ProjectManifest.model_validate(manifest_dict(aspect_ratio="16:9"))
    f2 = _captions_style_fields(
        _render_ass(land, "DejaVu Sans", [], show_hook=False, cinema_style=True)
    )
    assert f2[2] == "38"   # smaller font for widescreen
    assert f2[21] == "60"


def test_render_ass_karaoke_typography_unchanged() -> None:
    """Karaoke keeps the historical yellow/cyan 76px bold look (regression pin)."""
    manifest = ProjectManifest.model_validate(manifest_dict())
    doc = _render_ass(manifest, "DejaVu Sans", [], show_hook=True)
    f = _captions_style_fields(doc)
    assert f[2] == "76"
    assert f[3] == "&H0000FFFF"
    assert f[4] == "&H00FFFF00"
    assert f[16] == "4"
    assert f[17] == "0"
    assert f[21] == "480"


# --- Fix 3: Gemini cinematic suggestions ------------------------------------


def test_plan_to_manifest_stamps_scene_black_lead_and_fade() -> None:
    """Per-scene black_lead_sec / fade_in_sec proposed by the plan ride through."""
    plan_dict = _plan_dict()
    plan_dict["scenes"][3]["black_lead_sec"] = 0.8
    plan_dict["scenes"][3]["fade_in_sec"] = 0.2
    plan = GeminiVideoPlan.model_validate(plan_dict)
    manifest = plan_to_manifest(
        plan,
        _plan_segments(),
        project_slug="test_plan",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.scenes[3].black_lead_sec == 0.8
    assert manifest.scenes[3].fade_in_sec == 0.2
    assert manifest.scenes[0].black_lead_sec == 0.0
    assert manifest.scenes[0].fade_in_sec == 0.0


def test_plan_to_manifest_uses_plan_look_when_caller_default() -> None:
    """Plan-level grade_preset / color_atmosphere are used when the caller
    leaves its own defaults ("none" / "")."""
    plan_dict = _plan_dict()
    plan_dict["grade_preset"] = "amber_epic"
    plan_dict["color_atmosphere"] = "golden hour haze"
    plan = GeminiVideoPlan.model_validate(plan_dict)
    manifest = plan_to_manifest(
        plan,
        _plan_segments(),
        project_slug="test_plan",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.grade_preset == "amber_epic"
    assert manifest.color_atmosphere == "golden hour haze"
    for scene in manifest.scenes:
        assert scene.image_prompt.endswith("Color atmosphere: golden hour haze.")


def test_plan_to_manifest_caller_look_overrides_plan() -> None:
    """An explicit caller grade_preset / color_atmosphere always wins."""
    plan_dict = _plan_dict()
    plan_dict["grade_preset"] = "amber_epic"
    plan_dict["color_atmosphere"] = "golden hour haze"
    plan = GeminiVideoPlan.model_validate(plan_dict)
    manifest = plan_to_manifest(
        plan,
        _plan_segments(),
        project_slug="test_plan",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
        grade_preset="cold_noir",
        color_atmosphere="moonlit teal",
    )
    assert manifest.grade_preset == "cold_noir"
    assert manifest.color_atmosphere == "moonlit teal"


# --- Fix 4: subtitle_style=none never burns a stale captions.ass ------------


def test_render_final_subtitle_style_none_never_burns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """subtitle_style='none' skips the ass burn even with captions.ass on disk."""
    project_dir = _assemble_project(
        tmp_path, manifest_overrides={"subtitle_style": "none"}
    )
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    assert "[vout]" not in graph
    assert "captions.ass" not in graph
    # The stale file is left untouched (only the burn is skipped).
    assert (project_dir / "04_subtitles" / "captions.ass").is_file()


def test_render_final_karaoke_still_burns_captions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: the default karaoke style still burns captions.ass."""
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    assert "[vout]" in graph
    assert "captions.ass" in graph