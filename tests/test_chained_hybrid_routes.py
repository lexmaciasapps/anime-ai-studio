"""Chained Ref2VA+FL2VA hybrid routes, multi-state casting and evolving
environment plates — the three blocks added on top of the Continuity Engine.

Covers (all mocked: no GPU, no network, no real ffmpeg):

1. ``schemas``: ``Scene.clip_route`` / ``Scene.chain_last_frame`` and the
   manifest-level ``character_states`` / ``location_phases`` registries.
   Every field is optional with backward-compatible defaults: old manifests
   load unchanged ('auto' routing, single-portrait casting, single-plate
   locations).
2. ``clip_route="fl2va"``: the keyframe is ALWAYS rendered (never skipped by
   the h3_native Ref2VA auto-route) and the clip renders through MiniMax H3
   FL2VA from that keyframe — while the same scene with 'auto' would skip
   the keyframe and ride Ref2VA.
3. ``chain_last_frame=True``: ``render_images`` skips the scene's keyframe
   ("chained from previous clip last frame (FL2VA)") and ``render_clips``
   extracts the PREVIOUS clip's last frame into
   ``01_images/scene_<id>_chained.png``, feeds it to FL2VA and persists the
   chained keyframe on the manifest. Fail-soft: a missing previous clip
   skips, an unreadable one falls back to the scene keyframe with a warning.
4. ``cast_character_states``: derives ``00_refs/<state>_real.png`` from the
   base character's cast portrait via Qwen Edit (identity locked, ONLY the
   state prompt applied); idempotent, auto-refreshes a newer base, fails
   with a clear detail when the base was never cast.
5. ``render_environments`` evolving phases: derives ``00_refs/env_<phase>.png``
   from the base plate ``00_refs/env_<base>.png`` via Qwen Edit (geography
   locked, ONLY sky/lighting/weather/destruction evolve); idempotent,
   auto-refreshes a newer base, fails when the base plate is missing.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage
from pydantic import ValidationError

from studio import comfy
from studio.config import Settings
from studio.schemas import (
    CharacterStateSpec,
    LocationPhaseSpec,
    ProjectManifest,
)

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
        "narration_text": "",
        "image_prompt": (
            "gritty 35mm live-action frame, rain-soaked ruins at dusk"
        ),
        "motion_prompt": "slow push in, floating dust",
        "camera_movement": "static",
        "sfx_cue": "wind",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict[str, Any]:
    """Valid manifest dict: 4 scenes summing to 15.0s."""
    manifest: dict[str, Any] = {
        "project_id": "chain_ep",
        "title": "Chained Routes Episode",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "hook",
        "caption": "Chained-hybrid-routes unit-test reel.",
        "hashtags": ["chain", "aigc", "dark_fantasy"],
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
    *,
    view_content: bytes,
    save_key: str = "images",
    save_node: str = "92",
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view; records every
    workflow submitted to /prompt, the upload count AND the uploaded file
    names (multipart ``filename="..."`` headers)."""
    state: dict[str, Any] = {
        "uploads": 0,
        "prompts": 0,
        "workflows": [],
        "uploaded_files": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"] += 1
            match = re.search(rb'filename="([^"]+)"', request.content)
            if match:
                state["uploaded_files"].append(match.group(1).decode())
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


def _results_by_id(results: Any) -> dict[int, Any]:
    return {row.scene_id: row for row in results}


# ---------------------------------------------------------------------------
# 1. schemas: route fields + state/phase registries (backward compatible)
# ---------------------------------------------------------------------------


def test_old_manifest_loads_with_backward_compatible_defaults() -> None:
    """An old manifest (no new keys at all) loads unchanged: 'auto' routing,
    no chaining, no states, no phases."""
    manifest = ProjectManifest.model_validate(make_manifest())
    scene = manifest.scenes[0]
    assert scene.clip_route == "auto"
    assert scene.chain_last_frame is False
    assert manifest.character_states == {}
    assert manifest.location_phases == {}


def test_scene_route_fields_accept_valid_values() -> None:
    data = make_manifest(
        scenes=[
            make_scene(scene_id=1, clip_route="fl2va"),
            make_scene(scene_id=2, clip_route="ref2va"),
            make_scene(
                scene_id=3,
                chain_last_frame=True,
                continue_from_scene=2,
            ),
            make_scene(scene_id=4),
        ]
    )
    manifest = ProjectManifest.model_validate(data)
    assert manifest.scenes[0].clip_route == "fl2va"
    assert manifest.scenes[1].clip_route == "ref2va"
    assert manifest.scenes[2].chain_last_frame is True
    assert manifest.scenes[3].clip_route == "auto"


def test_scene_clip_route_rejects_unknown_values() -> None:
    data = make_manifest(
        scenes=[
            make_scene(scene_id=1, clip_route="auto"),
            make_scene(scene_id=2, clip_route="kling"),
            make_scene(scene_id=3),
            make_scene(scene_id=4),
        ]
    )
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_character_states_keys_and_bases_slugified() -> None:
    data = make_manifest(
        characters=["Gon"],
        character_states={
            "Battle Damage": {
                "base": "Gon Freecss",
                "prompt": "heavy battle damage, torn cloak, blood streak",
            },
            "": {"base": "Gon", "prompt": "dropped empty key"},
        },
    )
    manifest = ProjectManifest.model_validate(data)
    assert list(manifest.character_states) == ["battle_damage"]
    assert manifest.character_states["battle_damage"].base == "gon_freecss"


def test_character_state_prompt_requires_minimum_length() -> None:
    with pytest.raises(ValidationError):
        CharacterStateSpec(base="gon", prompt="short")
    spec = CharacterStateSpec(base="gon", prompt="aged-up 40yo variant")
    assert spec.base == "gon"


def test_location_phases_keys_and_bases_slugified() -> None:
    data = make_manifest(
        locations={"Dojo Hall": "abandoned dojo"},
        location_phases={
            "Night Raid": {"base": "Dojo Hall", "prompt": "night, heavy rain"},
            "": {"base": "Dojo Hall", "prompt": "dropped empty key"},
        },
    )
    manifest = ProjectManifest.model_validate(data)
    assert list(manifest.location_phases) == ["night_raid"]
    assert manifest.location_phases["night_raid"].base == "dojo_hall"


def test_location_phase_prompt_requires_minimum_length() -> None:
    with pytest.raises(ValidationError):
        LocationPhaseSpec(base="dojo", prompt="rain")


# ---------------------------------------------------------------------------
# 2. clip_route="fl2va": the keyframe is NEVER skipped, clip rides FL2VA
# ---------------------------------------------------------------------------


def _fl2va_project(tmp_path: Path, name: str = "fl2va") -> tuple[Path, ProjectManifest]:
    """h3_native auto project: scene 1 (auto, 1 cast portrait) and scene 2
    (clip_route='fl2va', same portrait) — the counterfactual pair proving
    the per-scene override changes the route."""
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    data = make_manifest(
        characters=["Levi"],
        scenes=[
            make_scene(scene_id=1, duration_sec=4.0, character_refs=["levi"]),
            make_scene(
                scene_id=2,
                duration_sec=4.0,
                character_refs=["levi"],
                clip_route="fl2va",
            ),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    manifest.dialogue_engine = "h3_native"
    return project, manifest


def test_fl2va_route_never_skips_the_keyframe_on_h3_native(
    tmp_path: Path,
) -> None:
    """render_images on h3_native auto: the 'auto' scene is skipped (Ref2VA
    animates the portraits directly) while the SAME cast scene pinned to
    clip_route='fl2va' KEEPS its Qwen Edit keyframe — the override forces
    the keyframe route even when auto would bypass it."""
    project, manifest = _fl2va_project(tmp_path)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client
    )
    by_id = _results_by_id(results)
    # The counterfactual: auto + h3_native + 1 portrait skips the keyframe.
    assert by_id[1].status == "skipped"
    assert "Ref2VA" in by_id[1].detail
    # The override: fl2va keeps the keyframe and renders it via Qwen Edit.
    assert by_id[2].status == "rendered"
    assert (project / "01_images" / "scene_02.png").is_file()
    qwen_workflows = [
        wf
        for wf in state["workflows"]
        if comfy.find_nodes_by_class(wf, "TextEncodeQwenImageEditPlus")
    ]
    assert len(qwen_workflows) == 1
    positive, _negative = comfy.qwen_text_encode_nodes(qwen_workflows[0])
    assert "rain-soaked ruins" in qwen_workflows[0][positive]["inputs"]["prompt"]


def test_fl2va_route_renders_the_clip_through_fl2va(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """render_clips with the same project: the fl2va scene animates from its
    keyframe through MiniMax H3 FL2VA (never Ref2VA), while the 'auto' twin
    still rides Ref2VA from the portraits."""
    project, manifest = _fl2va_project(tmp_path, "fl2va_clips")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    # Keyframe stage first: scene 2 must have its keyframe on disk.
    client_img, _ = make_comfy_mock(view_content=png_bytes(), save_node="195")
    comfy.render_images(project, manifest, settings=make_settings(), client=client_img)
    assert (project / "01_images" / "scene_02.png").is_file()
    # Clip stage: the fl2va scene keeps FL2VA.
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
    )
    assert results[0].status == "rendered"
    assert "(minimax h3)" in results[0].detail
    assert "ref2va" not in results[0].detail
    assert "chained" not in results[0].detail
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []
    assert state["uploads"] == 1  # the keyframe, not the portraits
    # The counterfactual: the auto twin still rides Ref2VA.
    client2, state2 = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    results2 = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client2,
        scene=1,
    )
    assert results2[0].status == "rendered"
    assert "(minimax h3 ref2va)" in results2[0].detail
    assert comfy.find_nodes_by_class(state2["workflows"][0], "MiniMaxH3ReferenceToVideo")


def test_chain_last_frame_scene_never_rides_ref2va(
    tmp_path: Path,
) -> None:
    """A chain_last_frame scene is ineligible for Ref2VA even with a full
    cast on disk: the chained route needs the previous clip's real end-state
    as its FL2VA start keyframe."""
    project, manifest = _fl2va_project(tmp_path, "chain_no_ref2va")
    manifest.scenes[1].chain_last_frame = True
    manifest.scenes[1].continue_from_scene = 1
    assert comfy._ref2va_scene_refs(
        project,
        manifest.scenes[1],
        video_backend="auto",
        dialogue_engine="h3_native",
    ) is None
    # The explicit ref2va override is dropped too.
    manifest.scenes[1].clip_route = "ref2va"
    assert comfy._ref2va_scene_refs(
        project,
        manifest.scenes[1],
        video_backend="auto",
        dialogue_engine="h3_native",
    ) is None


# ---------------------------------------------------------------------------
# 3. chain_last_frame: the previous clip's last frame drives FL2VA
# ---------------------------------------------------------------------------


def _chain_project(tmp_path: Path, name: str = "chain") -> tuple[Path, ProjectManifest]:
    """Scene 1 already rendered (clip on disk); scene 2 chains from it."""
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir(parents=True)
    (project / "02_clips").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    (project / "02_clips" / "scene_01.mp4").write_bytes(b"fake-mp4")
    data = make_manifest(
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                image_status="rendered",
                image_path="01_images/scene_01.png",
                clip_status="rendered",
                clip_path="02_clips/scene_01.mp4",
            ),
            make_scene(
                scene_id=2,
                duration_sec=4.0,
                chain_last_frame=True,
                continue_from_scene=1,
            ),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project, ProjectManifest.model_validate(data)


def test_render_images_skips_keyframe_for_chained_scene(
    tmp_path: Path,
) -> None:
    """render_images: a chain_last_frame scene with a valid backward
    continue_from_scene needs NO keyframe of its own — skipped with the
    chained detail, never sent through Qwen Edit."""
    project, manifest = _chain_project(tmp_path)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )
    assert len(results) == 1
    assert results[0].status == "skipped"
    assert results[0].detail == "chained from previous clip last frame (FL2VA)"
    assert not (project / "01_images" / "scene_02.png").exists()
    assert state["workflows"] == []  # no Qwen Edit call at all


def test_render_clips_chain_extracts_previous_last_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """render_clips: the previous clip's last frame is extracted into
    01_images/scene_02_chained.png, uploaded to MiniMax H3 FL2VA as the
    start keyframe and persisted on the manifest."""
    project, manifest = _chain_project(tmp_path, "chain_render")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
    )
    assert results[0].status == "rendered"
    assert "(minimax h3 fl2va chained)" in results[0].detail
    # The chained keyframe landed on disk and was the ONLY upload.
    chained = project / "01_images" / "scene_02_chained.png"
    assert chained.is_file()
    assert state["uploaded_files"] == ["scene_02_chained.png"]
    # The manifest persisted the chained keyframe + the rendered clip.
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][1]["image_path"] == "01_images/scene_02_chained.png"
    assert persisted["scenes"][1]["clip_status"] == "rendered"
    assert persisted["scenes"][1]["clip_path"] == "02_clips/scene_02.mp4"
    assert (project / "02_clips" / "scene_02.mp4").is_file()
    # The workflow is FL2VA (keyframe route), never Ref2VA.
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []


def test_render_clips_chain_without_previous_clip_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """chain_last_frame with NO readable previous clip and no keyframe of
    its own skips with an explicit detail instead of failing."""
    project, manifest = _chain_project(tmp_path, "chain_missing")
    (project / "02_clips" / "scene_01.mp4").unlink()  # previous clip gone
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
    )
    assert results[0].status == "skipped"
    assert results[0].detail == "missing previous clip for chain_last_frame"
    assert state["workflows"] == []


def test_render_clips_chain_falls_back_to_keyframe_when_extraction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail-soft: an unreadable previous clip falls back to the scene's own
    keyframe with a warning (plain FL2VA detail, no chained image_path)."""
    project, manifest = _chain_project(tmp_path, "chain_fallback")
    # Scene 2 owns a keyframe of its own for the fallback.
    (project / "01_images" / "scene_02.png").write_bytes(png_bytes())
    manifest.scenes[1].image_path = "01_images/scene_02.png"
    manifest.scenes[1].image_status = "rendered"

    def flaky_ffmpeg(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        if "-sseof" in cmd:  # the last-frame extraction fails
            raise subprocess.CalledProcessError(1, cmd)
        return fake_ffmpeg_success(cmd, **kwargs)

    monkeypatch.setattr(comfy.subprocess, "run", flaky_ffmpeg)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    with pytest.warns(UserWarning, match="chain_last_frame"):
        results = comfy.render_clips(
            project,
            manifest,
            settings=make_settings(),
            client=client,
            scene=2,
        )
    assert results[0].status == "rendered"
    assert "(minimax h3)" in results[0].detail
    assert "chained" not in results[0].detail
    # The fallback keyframe (the scene's own) was uploaded, not a chained one.
    assert state["uploaded_files"] == ["scene_02.png"]
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][1]["image_path"] == "01_images/scene_02.png"


# ---------------------------------------------------------------------------
# 4. cast_character_states: multi-state casting via Qwen Edit
# ---------------------------------------------------------------------------


def _state_project(tmp_path: Path, name: str = "states") -> tuple[Path, ProjectManifest]:
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    data = make_manifest(
        characters=["Gon"],
        character_states={
            "battle_damage": {
                "base": "gon",
                "prompt": "heavy battle damage, torn cloak, blood streak on the jaw",
            },
        },
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project, ProjectManifest.model_validate(data)


def test_cast_character_states_derives_state_from_base_portrait(
    tmp_path: Path,
) -> None:
    """The state portrait is derived from <base>_real.png through Qwen Edit:
    the state prompt is applied, the identity/bone-structure/apparent-age
    preservation clauses are present, the safe negative protects the
    photorealistic casting style and the result lands at <state>_real.png."""
    project, manifest = _state_project(tmp_path)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.cast_character_states(
        project,
        manifest.character_states,
        settings=make_settings(),
        client=client,
    )
    assert len(results) == 1
    row = results[0]
    assert row.status == "cast"
    assert row.name == "battle_damage"
    assert row.path == project / "00_refs" / "battle_damage_real.png"
    assert row.path.is_file()
    # Exactly one upload: the base cast portrait (picture 1).
    assert state["uploads"] == 1
    assert state["uploaded_files"] == ["gon_real.png"]
    # The Qwen Edit workflow carries the state change + identity lock.
    workflow = state["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert "heavy battle damage, torn cloak, blood streak on the jaw" in text
    assert "Preserve the exact facial identity, bone structure," in text
    assert "35mm casting" in text
    assert workflow[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE
    # The detail names the base portrait the state was derived from.
    assert "derived from gon" in (row.detail or "")


def test_cast_character_states_skips_existing_portrait(
    tmp_path: Path,
) -> None:
    """Idempotency: an existing state portrait is skipped unless force or a
    newer base portrait."""
    project, manifest = _state_project(tmp_path, "states_skip")
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    comfy.cast_character_states(
        project, manifest.character_states, settings=make_settings(), client=client
    )
    results = comfy.cast_character_states(
        project, manifest.character_states, settings=make_settings(), client=client
    )
    assert results[0].status == "skipped"
    assert "exists" in results[0].detail
    assert len(state["workflows"]) == 1  # the second call rendered nothing


def test_cast_character_states_missing_base_fails_with_detail(
    tmp_path: Path,
) -> None:
    """A state whose base was never cast FAILS with a detail naming the
    missing base portrait — no hallucinated identity."""
    project, manifest = _state_project(tmp_path, "states_missing")
    manifest.character_states["aged_up"] = CharacterStateSpec(
        base="ghost", prompt="aged-up 40yo variant with gray temples"
    )
    client, _state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.cast_character_states(
        project,
        manifest.character_states,
        settings=make_settings(),
        client=client,
    )
    by_name = {row.name: row for row in results}
    assert by_name["aged_up"].status == "failed"
    assert "ghost" in by_name["aged_up"].detail
    assert "cast the base character first" in by_name["aged_up"].detail
    assert not (project / "00_refs" / "aged_up_real.png").exists()


def test_cast_character_states_refreshes_when_base_is_newer(
    tmp_path: Path,
) -> None:
    """Auto-refresh: a re-cast base portrait (newer mtime) invalidates the
    derived state — the next call re-renders it."""
    project, manifest = _state_project(tmp_path, "states_stale")
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    comfy.cast_character_states(
        project, manifest.character_states, settings=make_settings(), client=client
    )
    base = project / "00_refs" / "gon_real.png"
    future = time.time() + 10.0
    os.utime(base, (future, future))
    results = comfy.cast_character_states(
        project, manifest.character_states, settings=make_settings(), client=client
    )
    assert results[0].status == "cast"
    assert len(state["workflows"]) == 2  # re-rendered after the stale base


# ---------------------------------------------------------------------------
# 5. render_environments: evolving location phases via Qwen Edit
# ---------------------------------------------------------------------------


def _phase_project(tmp_path: Path, name: str = "phases") -> tuple[Path, ProjectManifest]:
    project = _write_project(
        tmp_path,
        make_manifest(
            locations={"dojo_hall": "abandoned wooden dojo at dusk"},
            location_phases={
                "dojo_night": {
                    "base": "dojo_hall",
                    "prompt": "night, heavy rain, lightning flashes",
                },
            },
        ),
        name=name,
    )
    return project, _load_manifest(project)


def test_render_environments_derives_phase_from_base_plate(
    tmp_path: Path,
) -> None:
    """Base plates render through Z-Image as today; each phase then derives
    env_<phase>.png from env_<base>.png through Qwen Edit with the geography
    locked and ONLY the atmospheric state changed."""
    project, manifest = _phase_project(tmp_path)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    assert [(r.name, r.status) for r in results] == [
        ("dojo_hall", "rendered"),
        ("dojo_night", "rendered"),
    ]
    base_plate = project / "00_refs" / "env_dojo_hall.png"
    phase_plate = project / "00_refs" / "env_dojo_night.png"
    assert base_plate.is_file()
    assert phase_plate.is_file()
    assert len(state["workflows"]) == 2
    # Workflow 1: the base plate — Z-Image-Turbo at the 9:16 plate size.
    base_wf = state["workflows"][0]
    assert comfy.find_nodes_by_class(base_wf, "EmptySD3LatentImage")
    # Workflow 2: the phase — Qwen Edit over the uploaded base plate.
    phase_wf = state["workflows"][1]
    assert comfy.find_nodes_by_class(phase_wf, "TextEncodeQwenImageEditPlus")
    # The Z-Image base route uploaded nothing; the phase uploaded the plate.
    assert state["uploads"] == 1
    assert state["uploaded_files"] == ["env_dojo_hall.png"]
    positive, negative = comfy.qwen_text_encode_nodes(phase_wf)
    text = phase_wf[positive]["inputs"]["prompt"]
    assert "night, heavy rain, lightning flashes" in text
    assert "SAME location" in text  # geography/horizon locked
    assert "UNCHANGED" in text
    # The phase negative prompt is the env-safe negative for THIS phase:
    # the static ENV_SAFE_NEGATIVE plus the castle blockers (neither the
    # phase prompt nor the base location description mentions a castle).
    expected = comfy._env_safe_negative(
        "night, heavy rain, lightning flashes abandoned wooden dojo at dusk"
    )
    assert phase_wf[negative]["inputs"]["prompt"] == expected
    assert expected.startswith(comfy.ENV_SAFE_NEGATIVE)
    assert "medieval castle, fairytale castle" in expected


def test_render_environments_phase_missing_base_fails(
    tmp_path: Path,
) -> None:
    """A phase whose base plate is not on disk FAILS with a detail naming
    the missing base plate."""
    project, manifest = _phase_project(tmp_path, "phases_missing")
    manifest.location_phases["ghost_phase"] = LocationPhaseSpec(
        base="ghost_hall", prompt="night, heavy rain, lightning flashes"
    )
    client, _state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    by_name = {row.name: row for row in results}
    assert by_name["ghost_phase"].status == "failed"
    assert "env_ghost_hall.png" in by_name["ghost_phase"].detail
    assert not (project / "00_refs" / "env_ghost_phase.png").exists()


def test_render_environments_phase_skips_existing(
    tmp_path: Path,
) -> None:
    """An existing phase plate is skipped unless force or a newer base."""
    project, manifest = _phase_project(tmp_path, "phases_skip")
    # Base + phase plates already on disk (phase written after base).
    refs = project / "00_refs"
    (refs / "env_dojo_hall.png").write_bytes(png_bytes())
    (refs / "env_dojo_night.png").write_bytes(png_bytes())
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    assert [(r.name, r.status) for r in results] == [
        ("dojo_hall", "skipped"),
        ("dojo_night", "skipped"),
    ]
    assert state["workflows"] == []


def test_render_environments_phase_refreshes_when_base_is_newer(
    tmp_path: Path,
) -> None:
    """Auto-refresh: a re-rendered base plate (newer mtime) invalidates the
    derived phase — only the phase re-renders (the base is skipped)."""
    project, manifest = _phase_project(tmp_path, "phases_stale")
    refs = project / "00_refs"
    (refs / "env_dojo_hall.png").write_bytes(png_bytes())
    (refs / "env_dojo_night.png").write_bytes(png_bytes())
    future = time.time() + 10.0
    os.utime(refs / "env_dojo_hall.png", (future, future))
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")
    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    assert [(r.name, r.status) for r in results] == [
        ("dojo_hall", "skipped"),
        ("dojo_night", "rendered"),
    ]
    assert len(state["workflows"]) == 1  # only the phase (Qwen Edit)
    assert state["uploaded_files"] == ["env_dojo_hall.png"]