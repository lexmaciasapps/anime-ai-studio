"""Audit-fix suite for the levi_vs_beast_v5 pre-build audit (4 bugs).

1. ``assemble._append_foley_branch`` referenced ``[{idx}:a]`` WITHOUT
   incrementing ``idx`` per foley scene: every scene replayed scene 1's
   foley input and foleys 2..N were silently dropped from the mix.
2. ``render --stage clips`` still ran the full reconcile+cast preflight:
   ``reconcile_character_profiles`` loaded the VLM into VRAM and
   ``cast_characters`` could delete base refs and overwrite approved
   ``*_real.png`` portraits. The clips stage must skip both (casting only
   characters genuinely MISSING a portrait), and ``reconcile_character_profiles``
   must skip characters whose portrait is already current (``force`` re-audits).
3. ``comfy.render_images`` had no ``video_backend`` awareness: in ``auto``
   mode a scene with 2+ refs and full portraits on disk must be SKIPPED
   (Ref2VA animates the portraits directly — no keyframe, no Auto-QA/Supervisor
   on Ref2VA prompts). CLI ``--backend`` and MCP ``video_backend`` propagate
   into ``render_images``.
4. ``plan_to_manifest`` reindexed "Picture N" in ``image_prompt`` /
   ``end_image_prompt`` but let ``motion_prompt`` pass through raw, and
   ``_ref2va_clip_prompt`` appended the relative-scale note even when the
   visual direction already carried "human-scale" (duplicated note).

Everything is mocked: no GPU, no network, no model downloads, no ffmpeg.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from studio import assemble, cli, comfy, mcp_server, vision, vram
from studio.config import Settings
from studio.gemini_director import GeminiVideoPlan, plan_to_manifest
from studio.schemas import ProjectManifest, Scene

# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------

_PNG = b"\x89PNG\r\n\x1a\n"


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def _manifest_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "project_id": "audit_ep",
        "title": "Audit Episode",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "hook",
        "caption": "Audit-fix unit-test reel.",
        "hashtags": ["audit", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "voice_instruct": "raspy narrator",
        "characters": [],
        "character_profiles": {},
        "scenes": [
            {
                "scene_id": scene_id,
                "duration_sec": 4.0,
                "narration_text": f"line {scene_id}",
                "image_prompt": f"gritty 35mm live-action frame of scene {scene_id}",
                "motion_prompt": "slow push in",
                "camera_movement": "static",
                "sfx_cue": "wind",
            }
            for scene_id in range(1, 5)
        ],
    }
    base.update(overrides)
    return base


def _write_project(tmp_path: Path, data: dict[str, Any], *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project_dir


def _load_manifest(project_dir: Path) -> ProjectManifest:
    return ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )


def _vlm_json(
    *,
    discrepancy: bool,
    traits: str = "pale slim man, black undercut, red eyes",
    corrected: str = "",
    gender: str = "male",
) -> str:
    return json.dumps(
        {
            "apparent_gender": gender,
            "visual_traits": traits,
            "discrepancy": discrepancy,
            "corrected_profile": corrected,
        }
    )


# ---------------------------------------------------------------------------
# 1. assemble._append_foley_branch — distinct input indices per foley scene
# ---------------------------------------------------------------------------


def _scene_plan(tmp_path: Path, index: int, *, foley: Path | None) -> assemble._ScenePlan:
    return assemble._ScenePlan(
        clip=tmp_path / f"02_clips/scene_{index:02d}.mp4",
        audio=tmp_path / f"03_audio/scene_{index:02d}.wav",
        clip_dur=2.5,
        eff_dur=2.5,
        foley=foley,
    )


def test_append_foley_branch_references_distinct_input_indices(
    tmp_path: Path,
) -> None:
    """Every foley scene consumes its OWN ``-i`` input: scene 3's filter must
    reference ``[11:a]`` and scene 4's ``[12:a]``, never scene 1's ``[10:a]``
    again (the audit bug replayed scene 1's foley for the whole reel and
    silently dropped foleys 2..N). The returned index still advances by the
    number of foley inputs appended."""
    foleys = [tmp_path / f"foley_{i}.mp3" for i in range(3)]
    plan = [
        _scene_plan(tmp_path, 1, foley=foleys[0]),
        _scene_plan(tmp_path, 2, foley=None),
        _scene_plan(tmp_path, 3, foley=foleys[1]),
        _scene_plan(tmp_path, 4, foley=foleys[2]),
    ]
    inputs: list[str] = []
    filters: list[str] = []
    next_idx, bed = assemble._append_foley_branch(inputs, filters, 10, plan, total=12.0)
    graph = ";".join(filters)
    assert "[10:a]" in graph
    assert "[11:a]" in graph
    assert "[12:a]" in graph
    assert graph.count("[10:a]") == 1  # scene 1's foley is never replayed
    assert inputs == ["-i", str(foleys[0]), "-i", str(foleys[1]), "-i", str(foleys[2])]
    assert next_idx == 10 + 3
    assert bed == "foleybed"


# ---------------------------------------------------------------------------
# 2. clips-stage preflight — no reconcile, no re-cast of approved portraits
# ---------------------------------------------------------------------------


def _patch_render_mocks(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple],
    *,
    captured_cast: list[list[str]] | None = None,
) -> None:
    """CLI render mocks recording ensure/reconcile/cast/images/clips order."""
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        cli, "ensure_character_refs", lambda chars, *a, **kw: calls.append(("ensure",)) or []
    )
    monkeypatch.setattr(
        vision, "reconcile_character_profiles", lambda *a, **kw: calls.append(("reconcile",)) or {}
    )

    def fake_cast(*args: Any, **kwargs: Any) -> list:
        if captured_cast is not None:
            captured_cast.append(list(args[1]))
        calls.append(("cast",))
        return []

    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **k: calls.append(("images",)) or []
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append(("clips",)) or []
    )


def _patch_mcp_mocks(
    monkeypatch: pytest.MonkeyPatch,
    projects: Path,
    calls: list[str],
    *,
    captured_cast: list[list[str]] | None = None,
    capture_images: dict[str, Any] | None = None,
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
        mcp_server,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append("ensure") or [],
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda *a, **kw: calls.append("reconcile") or {},
    )

    def fake_cast(*args: Any, **kwargs: Any) -> list:
        if captured_cast is not None:
            captured_cast.append(list(args[1]))
        calls.append("cast")
        return []

    monkeypatch.setattr(comfy, "cast_characters", fake_cast)

    def fake_images(*args: Any, **kwargs: Any) -> list:
        if capture_images is not None:
            capture_images.update(kwargs)
        calls.append("images")
        return []

    monkeypatch.setattr(comfy, "render_images", fake_images)
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append("clips") or []
    )


def test_render_cli_clips_stage_skips_reconcile_and_cast_when_portraits_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stage=clips with every approved ``*_real.png`` on disk must NOT run
    reconcile (a VLM load that evicts nothing but wastes minutes) and NOT
    re-cast (which could delete base refs and overwrite approved portraits)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Beast Titan"],
            character_profiles={
                "levi_ackerman": "pale slim man, black undercut",
                "beast_titan": "colossal furred giant titan",
            },
        ),
        name="clips_stage_ok",
    )
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    (project_dir / "00_refs" / "beast_titan_real.png").write_bytes(_png_bytes())
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("reconcile",) not in calls
    assert ("cast",) not in calls
    assert ("clips",) in calls


def test_render_cli_clips_stage_casts_only_missing_portraits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stage=clips with a MISSING portrait still casts — but ONLY the
    characters without a ``*_real.png`` on disk (never the approved ones,
    never via a reconcile re-audit)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Beast Titan"],
        ),
        name="clips_stage_missing",
    )
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    calls: list[tuple] = []
    captured_cast: list[list[str]] = []
    _patch_render_mocks(monkeypatch, calls, captured_cast=captured_cast)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("reconcile",) not in calls
    assert captured_cast == [["Beast Titan"]]


def test_mcp_render_episode_clips_stage_skips_reconcile_and_cast_when_portraits_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity: render_episode(stage="clips") with approved portraits on
    disk runs neither reconcile nor cast."""
    projects = tmp_path / "projects"
    project = projects / "ep1"
    (project / "00_refs").mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(
            _manifest_dict(
                project_id="ep1",
                characters=["Levi Ackerman", "Beast Titan"],
            )
        ),
        encoding="utf-8",
    )
    (project / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    (project / "00_refs" / "beast_titan_real.png").write_bytes(_png_bytes())
    calls: list[str] = []
    _patch_mcp_mocks(monkeypatch, projects, calls)
    mcp_server.render_episode("ep1", stage="clips", no_unload=True, auto_qa=False)
    assert "reconcile" not in calls
    assert "cast" not in calls
    assert "clips" in calls


def test_reconcile_skips_characters_with_current_portrait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A character whose ``*_real.png`` is at least as fresh as every base
    reference needs no sheet re-audit: reconcile must not even load the VLM
    for it (the clips-stage VRAM/time waste root cause)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
        name="reconcile_current",
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "_load_vlm must not run for a character with a current portrait"
        )

    monkeypatch.setattr(vision, "_load_vlm", _boom)
    # Portrait written AFTER the settei sheet: newer than every base ref.
    (project / "00_refs" / "levi_ackerman_real.png").write_bytes(_PNG)
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert report == {}


def test_reconcile_force_reaudits_characters_with_current_portrait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``force=True`` re-audits even a character whose portrait is current
    (the explicit user re-cast intent)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
        name="reconcile_force",
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    (project / "00_refs" / "levi_ackerman_real.png").write_bytes(_PNG)
    manifest = _load_manifest(project)
    loads: list[Any] = []

    def fake_load(model: Any, device: Any) -> tuple[Any, Any]:
        loads.append(model)
        return object(), object()

    monkeypatch.setattr(vision, "_load_vlm", fake_load)
    monkeypatch.setattr(
        vision,
        "_generate_for_images",
        lambda model, processor, paths, prompt, *, max_new_tokens=256: _vlm_json(
            discrepancy=False, traits="same man, frontal view"
        ),
    )
    report = vision.reconcile_character_profiles(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        force=True,
    )
    assert loads, "force=True must re-audit even with a current portrait"
    assert "levi_ackerman" in report


# ---------------------------------------------------------------------------
# 3. render_images Ref2VA skip + backend propagation
# ---------------------------------------------------------------------------


def test_render_images_auto_skips_ref2va_eligible_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In ``auto`` mode with the Ref2VA workflow installed, a 2-ref scene
    whose portraits are ALL on disk AND a headless body sheet is on disk is
    skipped WITHOUT a keyframe (Ref2VA animates the portraits directly),
    while a 1-ref scene, a scene with a MISSING portrait and a pure
    environment scene still render their keyframe. The skipped scene never
    reaches the keyframe renderer. (Auto routing requires the body sheet —
    only the explicit ``minimax_h3_ref2va`` backend bypasses keyframes on
    portraits alone; see test_render_images_auto_without_body_sheet_keeps_keyframe.)"""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Beast Titan", "Zeke Yeager"],
            character_profiles={
                "levi_ackerman": "young man, soldier physique",
                "beast_titan": "colossal 17-meter furred giant titan",
                "zeke_yeager": "blond man, spines, surgicalist gear",
            },
            scenes=[
                {
                    "scene_id": 1,
                    "duration_sec": 4.0,
                    "narration_text": "",
                    "image_prompt": "soldier versus titan above the ruined wall",
                    "motion_prompt": "slow push in through the dust",
                    "camera_movement": "push_in",
                    "sfx_cue": "debris",
                    "character_refs": ["levi_ackerman", "beast_titan"],
                },
                {
                    "scene_id": 2,
                    "duration_sec": 4.0,
                    "narration_text": "",
                    "image_prompt": "the soldier stands alone in the rain",
                    "motion_prompt": "static wide shot, rain falling",
                    "camera_movement": "static",
                    "sfx_cue": "rain",
                    "character_refs": ["levi_ackerman"],
                },
                {
                    "scene_id": 3,
                    "duration_sec": 4.0,
                    "narration_text": "",
                    "image_prompt": "two soldiers brace against the titan's grip",
                    "motion_prompt": "handheld shake, debris falling past",
                    "camera_movement": "handheld_shake",
                    "sfx_cue": "groaning metal",
                    # zeke has NO portrait on disk -> not Ref2VA-eligible.
                    "character_refs": ["levi_ackerman", "zeke_yeager"],
                },
                {
                    "scene_id": 4,
                    "duration_sec": 4.0,
                    "narration_text": "",
                    "image_prompt": "empty ruined street at dusk, 35mm",
                    "motion_prompt": "slow aerial drift over the rooftops",
                    "camera_movement": "push_in",
                    "sfx_cue": "wind",
                },
            ],
        ),
        name="ref2va_skip",
    )
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    (project_dir / "00_refs" / "beast_titan_real.png").write_bytes(_png_bytes())
    # Auto Ref2VA routing gate: the headless full-body costume sheet must be
    # on disk for auto to skip the keyframe route.
    (project_dir / "00_refs" / "levi_ackerman_body.png").write_bytes(_png_bytes())
    workflow = tmp_path / "minimax_h3_ref2va_api.json"
    workflow.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(comfy, "minimax_h3_ref2va_workflow_path", lambda: workflow)

    rendered: list[int] = []

    def fake_render_one(project_dir: Any, scene: Any, *args: Any, **kwargs: Any) -> Any:
        rendered.append(scene.scene_id)
        dest = project_dir / "01_images" / f"scene_{scene.scene_id:02d}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_png_bytes())
        return dest, 1234

    monkeypatch.setattr(comfy, "_render_one_image", fake_render_one)
    manifest = _load_manifest(project_dir)
    results = comfy.render_images(
        project_dir,
        manifest,
        settings=make_settings(),
        client=SimpleNamespace(close=lambda: None),
        video_backend="auto",
    )
    by_id = {result.scene_id: result for result in results}
    assert by_id[1].status == "skipped"
    assert by_id[1].detail == "routed to Ref2VA (direct portrait casting)"
    assert by_id[2].status == "rendered"
    assert by_id[3].status == "rendered"  # missing portrait -> keyframe route
    assert by_id[4].status == "rendered"  # environment shot -> keyframe route
    assert rendered == [2, 3, 4]  # scene 1 never reached the keyframe renderer


def test_render_images_auto_without_body_sheet_keeps_keyframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto routing gate: a 2-ref scene with ALL portraits on disk but NO
    headless body sheet does NOT earn the Ref2VA bypass — it renders its
    keyframe (Qwen Edit) instead. Only the explicit ``minimax_h3_ref2va``
    backend bypasses keyframes on portraits alone."""
    data = _manifest_dict(
        characters=["Levi Ackerman", "Beast Titan"],
        character_profiles={
            "levi_ackerman": "young man, soldier physique",
            "beast_titan": "colossal 17-meter furred giant titan",
        },
    )
    data["scenes"][0]["character_refs"] = ["levi_ackerman", "beast_titan"]
    project_dir = _write_project(tmp_path, data, name="auto_no_body_sheet")
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    (project_dir / "00_refs" / "beast_titan_real.png").write_bytes(_png_bytes())
    # NO levi_ackerman_body.png / beast_titan_body.png on disk.
    workflow = tmp_path / "minimax_h3_ref2va_api.json"
    workflow.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(comfy, "minimax_h3_ref2va_workflow_path", lambda: workflow)

    rendered: list[int] = []

    def fake_render_one(project_dir: Any, scene: Any, *args: Any, **kwargs: Any) -> Any:
        rendered.append(scene.scene_id)
        dest = project_dir / "01_images" / f"scene_{scene.scene_id:02d}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_png_bytes())
        return dest, 1234

    monkeypatch.setattr(comfy, "_render_one_image", fake_render_one)
    manifest = _load_manifest(project_dir)
    results = comfy.render_images(
        project_dir,
        manifest,
        settings=make_settings(),
        client=SimpleNamespace(close=lambda: None),
        video_backend="auto",
        scene=1,
    )
    assert results[0].status == "rendered"
    assert rendered == [1]  # the scene reached the keyframe renderer


def test_render_cli_passes_backend_to_render_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI wiring: ``studio render --backend X`` propagates ``video_backend=X``
    into ``comfy.render_images`` (Ref2VA routing must see the user's choice)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(characters=["Levi Ackerman"]),
        name="backend_wiring",
    )
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    captured: dict[str, Any] = {}
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    monkeypatch.setattr(
        comfy,
        "render_images",
        lambda *a, **k: captured.update(k) or calls.append(("images",)) or [],
    )
    result = CliRunner().invoke(
        cli.app,
        [
            "render",
            str(project_dir),
            "--stage",
            "images",
            "--no-unload",
            "--no-qa",
            "--no-web-refs",
            "--backend",
            "wan",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured.get("video_backend") == "wan"


def test_mcp_render_episode_passes_video_backend_to_render_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP wiring: ``render_episode(video_backend=...)`` propagates into
    ``comfy.render_images``."""
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(_manifest_dict(project_id="ep1", characters=["Levi Ackerman"])),
        encoding="utf-8",
    )
    calls: list[str] = []
    capture_images: dict[str, Any] = {}
    _patch_mcp_mocks(monkeypatch, projects, calls, capture_images=capture_images)
    mcp_server.render_episode(
        "ep1", stage="images", no_unload=True, auto_qa=False, video_backend="wan"
    )
    assert capture_images.get("video_backend") == "wan"


# ---------------------------------------------------------------------------
# 4. motion_prompt reindex + Ref2VA scale-note dedup
# ---------------------------------------------------------------------------


def _audit_plan_dict() -> dict[str, Any]:
    scenes: list[dict[str, Any]] = []
    for index in range(1, 9):
        scene: dict[str, Any] = {
            "start_sec": 60.0 + (index - 1) * 3.0,
            "end_sec": 60.0 + index * 3.0,
            "best_frame_sec": 60.0 + (index - 1) * 3.0 + 1.5,
            "character_refs": [],
            "visual_hint": "",
            "narration_text": "",
            "subtitle_text": None,
            "voice_instruct": None,
            "image_prompt": "empty rooftop at dusk, 35mm",
            "motion_prompt": "slow push-in, floating dust",
            "camera_movement": "push_in",
            "sfx_cue": "wind, distant debris",
        }
        if index == 1:
            # Gemini used the GLOBAL cast index: Levi is character #2 of
            # ["Eren Yeager", "Levi Ackerman", "Beast Titan"] but the ONLY
            # ref in this scene (scene-local picture 1) — in BOTH prompts.
            scene["character_refs"] = ["Levi Ackerman"]
            scene["image_prompt"] = "Picture 2 narrows her eyes over the ruins, 35mm"
            scene["motion_prompt"] = "Picture 2 lunges forward, blades flashing"
        scenes.append(scene)
    return {
        "anime_series": "Attack on Titan",
        "section_start": "01:00",
        "section_end": "02:20",
        "project_id": "audit_ep",
        "title": "Audit Episode",
        "hook_text_overlay": "hook",
        "caption": "caption",
        "hashtags": ["aot", "attack_on_titan", "anime"],
        "music_mood": "dark orchestral",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "question?",
        "voice_instruct": "raspy narrator",
        "characters": ["Eren Yeager", "Levi Ackerman", "Beast Titan"],
        "character_profiles": [
            {
                "name": name,
                "gender": "male",
                "age_appearance": "young man",
                "profile": f"casting sheet for {name}",
            }
            for name in ("Eren Yeager", "Levi Ackerman", "Beast Titan")
        ],
        "scenes": scenes,
    }


def _audit_segments() -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "duration_sec": 3.0,
            "source_clip_path": f"00_source/seg_{index - 1:02d}.mp4",
            "source_frame_path": f"00_source/frame_{index - 1:02d}.png",
            "transcript_hint": "",
        }
        for index in range(1, 9)
    ]


def test_plan_to_manifest_reindexes_motion_prompt_picture_refs() -> None:
    """The stamped manifest must never carry a global-index "Picture N" in
    ``motion_prompt`` either: scene 1's only ref (Levi, global Picture 2)
    becomes scene-local Picture 1 in image_prompt AND motion_prompt."""
    plan = GeminiVideoPlan.model_validate(_audit_plan_dict())
    manifest = plan_to_manifest(
        plan,
        _audit_segments(),
        project_slug="audit_ep",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="en",
        source_video_path="00_source/source.mp4",
    )
    first = manifest.scenes[0]
    assert "Picture 1 narrows" in first.image_prompt  # existing behavior holds
    assert "Picture 1 lunges" in first.motion_prompt
    assert "Picture 2" not in first.motion_prompt


def test_ref2va_clip_prompt_does_not_duplicate_the_scale_note() -> None:
    """When the visual direction already carries "human-scale", the relative
    scale note must NOT be appended a second time (duplicate-note defect)."""
    profiles = {
        "beast": "colossal 17-meter furred giant titan, gaunt pale face",
        "levi": "young man in his late teens, 1.7 m soldier physique",
    }
    scene = Scene(
        scene_id=1,
        duration_sec=2.0,
        image_prompt="The human-scale soldier dives at the colossus, 35mm",
        motion_prompt="Slow aerial drift over the ruins",
        camera_movement="push_in",
        sfx_cue="wind",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["beast", "levi"], character_profiles=profiles
    )
    assert prompt.lower().count("human-scale") == 1

# ---------------------------------------------------------------------------
# Depth-staging route prompt helpers (Bug 1: orphan picture tokens)
# ---------------------------------------------------------------------------


def test_shift_picture_refs_is_single_pass() -> None:
    """The depth base frame rides as picture 1, so portraits shift 1..N ->
    2..N+1. Cascading .replace calls would double-shift (picture 2 -> 3 ->
    4); one re.sub pass must shift every token EXACTLY once."""
    prompt = "use the exact face from picture 1 and picture 2, never picture 3"
    shifted = comfy._shift_picture_refs(prompt)
    assert shifted == (
        "use the exact face from picture 2 and picture 3, never picture 4"
    )


def test_shift_picture_refs_preserves_capitalization_and_word_boundaries() -> None:
    """``Picture 1`` keeps its capital; ``pictures``/``picture`` without a
    number are untouched (word-boundary regex, not naive replace)."""
    assert comfy._shift_picture_refs("Picture 1 is the base frame") == (
        "Picture 2 is the base frame"
    )
    assert comfy._shift_picture_refs("two pictures of the soldier") == (
        "two pictures of the soldier"
    )
    assert comfy._shift_picture_refs("no refs here") == "no refs here"


def test_depth_step1_actor_prompt_names_fighters_by_position() -> None:
    """Step 1 is pure T2I (depth map + text, NO reference images): every
    orphan ``picture N`` token must become a screen-position name instead of
    an image the model would invent."""
    two_refs = comfy._depth_step1_actor_prompt(
        "picture 1 clashes with picture 2 over the rubble", 2
    )
    assert two_refs == (
        "the left fighter clashes with the right fighter over the rubble"
    )
    one_ref = comfy._depth_step1_actor_prompt(
        "picture 1 sprints through the fog", 1
    )
    assert one_ref == "the fighter sprints through the fog"
    three_refs = comfy._depth_step1_actor_prompt(
        "picture 1 and picture 3 flank picture 2", 3
    )
    assert three_refs == "the left fighter and the fighter 3 flank the right fighter"


def test_depth_step2_identity_prompt_names_portrait_slots() -> None:
    """Step 2's identity anchor points at the portrait slots (2..N+1) because
    picture 1 is the depth-locked base frame; zero portraits returns the
    framed prompt verbatim."""
    one = comfy._depth_step2_identity_prompt("a staged fight, 35mm", 1)
    assert "picture 2's exact face" in one
    assert "picture 3" not in one
    two = comfy._depth_step2_identity_prompt("a staged fight, 35mm", 2)
    assert "picture 2 and picture 3's exact faces" in two
    assert "Keep picture 1's exact framing" in two
    assert comfy._depth_step2_identity_prompt("a staged fight, 35mm", 0) == (
        "a staged fight, 35mm"
    )


# ---------------------------------------------------------------------------
# adult_gon_vs_meruem v3 audit fixes: profile-injected step-1 actors and the
# two-portrait left/right identity pin
# ---------------------------------------------------------------------------


def test_depth_step1_actor_prompt_embeds_profile_snippets() -> None:
    """v3 fix: step 1 is pure T2I — the position names now carry each
    fighter's ``character_profiles`` snippet so step 1 never stages a generic
    faceless body that step 2 would have to fight."""
    profiles = {
        "gon": "young boy, spiky black hair, orange vest, bare arms",
        "meruem": "small beast, white fur ball-like body, deadpan face",
    }
    out = comfy._depth_step1_actor_prompt(
        "picture 1 clashes with picture 2 over the rubble",
        2,
        character_refs=["gon", "meruem"],
        character_profiles=profiles,
    )
    assert out == (
        "the left fighter (young boy, spiky black hair, orange vest, bare "
        "arms) clashes with the right fighter (small beast, white fur "
        "ball-like body, deadpan face) over the rubble"
    )
    # Single-reference scenes keep the same shape with one snippet.
    one = comfy._depth_step1_actor_prompt(
        "picture 1 sprints through the fog",
        1,
        character_refs=["gon"],
        character_profiles=profiles,
    )
    assert one == (
        "the fighter (young boy, spiky black hair, orange vest, bare arms) "
        "sprints through the fog"
    )
    # A ref without a profile entry degrades to the bare position name.
    bare = comfy._depth_step1_actor_prompt(
        "picture 1 clashes with picture 2",
        2,
        character_refs=["gon", "unknown"],
        character_profiles=profiles,
    )
    assert bare == (
        "the left fighter (young boy, spiky black hair, orange vest, bare "
        "arms) clashes with the right fighter"
    )


def test_depth_step1_profile_snippet_trims_at_word_boundary() -> None:
    """Long profiles are trimmed under the 180-char cap at a word boundary
    with an ellipsis; short profiles and messy whitespace pass through
    normalized."""
    long_profile = "word " * 100  # 499 chars once normalized
    out = comfy._depth_step1_actor_prompt(
        "picture 1 attacks picture 2",
        2,
        character_refs=["a", "b"],
        character_profiles={"a": long_profile, "b": "short"},
    )
    left = out[len("the left fighter (") : out.index(") attacks")]
    assert len(left) <= comfy._DEPTH_PROFILE_SNIPPET_MAX + 3  # cap + "..."
    assert left.endswith("...")
    assert left.startswith("word word")
    # Short profile: verbatim inside the parentheses.
    short = comfy._depth_step1_actor_prompt(
        "picture 1 moves",
        1,
        character_refs=["a"],
        character_profiles={"a": "pale slim man, black undercut"},
    )
    assert short == "the fighter (pale slim man, black undercut) moves"
    # Whitespace is collapsed (no double spaces / newlines leak in).
    messy = comfy._depth_step1_actor_prompt(
        "picture 1 moves",
        1,
        character_refs=["a"],
        character_profiles={"a": "spiky  black\n hair"},
    )
    assert messy == "the fighter (spiky black hair) moves"


def test_depth_step2_identity_prompt_two_portraits_pin_left_right() -> None:
    """v3 fix: with exactly two portraits the identity anchor pins each
    portrait to its own screen-position fighter — the route kept merging both
    faces onto one body (double collage) or duplicating the fighter. One
    portrait (or none) keeps the historical anchor untouched."""
    two = comfy._depth_step2_identity_prompt("a staged fight, 35mm", 2)
    assert "picture 2 is ONLY the left fighter's face" in two
    assert "picture 3 is ONLY the right fighter's face" in two
    assert "never merge two faces onto one fighter" in two
    assert "never duplicate a fighter" in two
    one = comfy._depth_step2_identity_prompt("a staged fight, 35mm", 1)
    assert "left fighter" not in one
    assert "duplicate" not in one


# ---------------------------------------------------------------------------
# 5. multi-state casting — --stage clips --force protects approved portraits
# ---------------------------------------------------------------------------


def test_render_cli_clips_stage_force_keeps_approved_state_portraits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--stage clips --force`` re-renders clips but must NOT re-cast the
    manifest's ``character_states``: the clips stage consumes the approved
    state portraits as-is; only the keyframe-producing stages (all/images)
    re-derive states (the cast command keeps its explicit --force)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
            character_states={
                "levi_battle_damaged": {
                    "base": "levi_ackerman",
                    "prompt": "heavy battle damage, torn cloak, blood streak on the jaw",
                }
            },
        ),
        name="states_clips_force",
    )
    (project_dir / "00_refs" / "levi_ackerman_real.png").write_bytes(_png_bytes())
    (project_dir / "00_refs" / "levi_battle_damaged_real.png").write_bytes(
        _png_bytes()
    )
    calls: list[tuple] = []
    state_force: list[bool] = []

    def fake_states(*args: Any, **kwargs: Any) -> list:
        state_force.append(bool(kwargs.get("force", False)))
        calls.append(("states",))
        return []

    _patch_render_mocks(monkeypatch, calls)
    monkeypatch.setattr(comfy, "cast_character_states", fake_states)

    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "clips", "--force"],
    )
    assert result.exit_code == 0, result.output
    # clips stage: states are NEVER re-cast, even with --force.
    assert state_force == [False]

    # The images stage still re-derives states with --force (its keyframes
    # consume the freshly derived portraits).
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--force"],
    )
    assert result.exit_code == 0, result.output
    assert state_force == [False, True]
