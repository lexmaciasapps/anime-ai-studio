"""Neural clip upscale (RealESRGAN) and the Best-of-N candidate flow.

Covers the two blocks added on top of the blockbuster pipeline (all mocked:
no GPU, no network, no real ffmpeg):

1. ``patch_video_upscale_workflow`` / ``upscale_clips``: the optional
   RealESRGAN x2 stage. Structural loader discovery (VHS first, core second,
   ValueError without either), fail-soft fps retargeting (CreateVideo /
   VHS_VideoCombine / RIFE-family), deep-copied workflows, disk-driven
   selection (skip what is already upscaled, force re-upscales, scene=N
   restricts), ``[]`` when the workflow JSON is missing, and the assembly
   preference for ``upscaled_clip_path`` over ``clip_path``.
2. Best-of-N (``render_clips(..., candidates=N)``): N independent takes
   (fresh seeds) for the HOOK/CLIMAX scenes (or every scene when the reel
   has <= 4 scenes, or exactly --scene N), parked in ``02_clips/candidates/``
   with a per-scene ``scene_XX_meta.json`` seed manifest, candidate 1
   auto-promoted, ``02_clips/review_candidates.html`` written at the end and
   ``pick_clip_candidate`` swapping the winner (seed restored, foley cleared
   on h3_native, manifest persisted).
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage

from studio import assemble, comfy
from studio.config import Settings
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
        "project_id": "bestn_ep",
        "title": "Best-of-N Episode",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "hook",
        "caption": "Upscale + best-of-n unit-test reel.",
        "hashtags": ["bestn", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "characters": [],
        "character_profiles": {},
        "scenes": [make_scene(scene_id=scene_id) for scene_id in range(1, 5)],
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
                name = match.group(1).decode()
                state["uploaded_files"].append(name)
            else:
                name = f"upload_{state['uploads']}.png"
            return httpx.Response(
                200,
                json={"name": name, "subfolder": "", "type": "input"},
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


def _wan_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin render_clips to the Wan 2.2 I2V route (no H3 workflow installed)."""
    monkeypatch.setattr(comfy, "minimax_h3_workflow_path", lambda: None)
    monkeypatch.setattr(comfy, "minimax_h3_ref2va_workflow_path", lambda: None)


def _keyframed_project(tmp_path: Path, *, scenes: int = 4, name: str = "bn") -> Path:
    """Project whose scenes all have keyframes on disk (Wan I2V eligible)."""
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir(parents=True)
    scene_dicts = []
    for scene_id in range(1, scenes + 1):
        image = project / "01_images" / f"scene_{scene_id:02d}.png"
        image.write_bytes(png_bytes())
        scene_dicts.append(make_scene(scene_id=scene_id, image_path=f"01_images/{image.name}"))
    data = make_manifest(
        scenes=scene_dicts,
        target_duration_sec=scenes * 4.0,
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


# ---------------------------------------------------------------------------
# 1. patch_video_upscale_workflow: structural discovery + fail-soft fps
# ---------------------------------------------------------------------------


def test_upscale_workflow_json_installs_with_audio_passthrough() -> None:
    """The shipped workflows/video_upscale_api.json is structurally valid:
    LoadVideo -> GetVideoComponents -> RealESRGAN -> CreateVideo (WITH the
    audio passthrough so h3_native clips keep their native track) ->
    SaveVideo, and the patcher accepts it."""
    workflow = comfy.load_workflow(comfy.VIDEO_UPSCALE_WORKFLOW)
    load_id = comfy._require_single(workflow, "LoadVideo")
    components_id = comfy._require_single(workflow, "GetVideoComponents")
    model_id = comfy._require_single(workflow, "UpscaleModelLoader")
    upscale_id = comfy._require_single(workflow, "ImageUpscaleWithModel")
    create_id = comfy._require_single(workflow, "CreateVideo")
    save_id = comfy._require_single(workflow, "SaveVideo")
    assert workflow[model_id]["inputs"]["model_name"] == "RealESRGAN_x2plus.pth"
    assert workflow[upscale_id]["inputs"]["image"] == [components_id, 0]
    # Audio passthrough: CreateVideo audio <- GetVideoComponents output 1.
    assert workflow[create_id]["inputs"]["audio"] == [components_id, 1]
    assert workflow[save_id]["inputs"]["video"] == [create_id, 0]
    patched = comfy.patch_video_upscale_workflow(
        workflow, video="clip.mp4", target_fps=16.0
    )
    assert patched[load_id]["inputs"]["file"] == "clip.mp4"
    assert patched[create_id]["inputs"]["fps"] == 16.0
    # The on-disk workflow is never mutated (deep-copied).
    assert workflow[load_id]["inputs"]["file"] == ""
    assert workflow[create_id]["inputs"]["fps"] == 24


def test_patch_upscale_workflow_prefers_the_vhs_loader() -> None:
    """VHS_LoadVideo (VideoHelperSuite) wins over the core LoadVideo when
    both are present: only the VHS node receives the uploaded clip."""
    workflow = {
        "1": {"class_type": "VHS_LoadVideo", "inputs": {"video": "", "force_rate": 0}},
        "2": {"class_type": "LoadVideo", "inputs": {"file": ""}},
        "3": {"class_type": "CreateVideo", "inputs": {"fps": 24, "images": ["9", 0]}},
    }
    patched = comfy.patch_video_upscale_workflow(workflow, video="shot.mp4")
    assert patched["1"]["inputs"]["video"] == "shot.mp4"
    assert patched["2"]["inputs"]["file"] == ""  # the core loader stays untouched


def test_patch_upscale_workflow_requires_a_video_loader() -> None:
    """A workflow with neither loader cannot receive the clip: ValueError."""
    workflow = {
        "1": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "x.pth"}},
    }
    with pytest.raises(ValueError, match="no VHS_LoadVideo or LoadVideo node"):
        comfy.patch_video_upscale_workflow(workflow, video="shot.mp4")


def test_patch_upscale_workflow_fps_is_fail_soft_without_fps_nodes() -> None:
    """No fps-bearing node at all (no RIFE, no CreateVideo): target_fps is
    silently ignored — the stage must never break on such a workflow."""
    workflow = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": ""}},
        "2": {"class_type": "SaveVideo", "inputs": {"video": ["9", 0]}},
    }
    patched = comfy.patch_video_upscale_workflow(workflow, video="shot.mp4", target_fps=30.0)
    assert patched["1"]["inputs"]["file"] == "shot.mp4"


def test_patch_upscale_workflow_retargets_rife_and_vhs_cadence() -> None:
    """RIFE-family nodes (substring match) and VHS_VideoCombine join the fps
    retargeting alongside CreateVideo."""
    workflow = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": ""}},
        "2": {"class_type": "RIFE_VFI", "inputs": {"frame_rate": 16, "multiplier": 2}},
        "3": {"class_type": "CreateVideo", "inputs": {"fps": 16}},
        "4": {"class_type": "VHS_VideoCombine", "inputs": {"frame_rate": 8}},
        "5": {"class_type": "SaveVideo", "inputs": {"video": ["9", 0]}},
    }
    patched = comfy.patch_video_upscale_workflow(workflow, video="shot.mp4", target_fps=24.0)
    assert patched["2"]["inputs"]["frame_rate"] == 24.0
    assert patched["3"]["inputs"]["fps"] == 24.0
    assert patched["4"]["inputs"]["frame_rate"] == 24.0


# ---------------------------------------------------------------------------
# 2. upscale_clips: optional stage, disk-driven selection
# ---------------------------------------------------------------------------


def test_upscale_clips_missing_workflow_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without workflows/video_upscale_api.json the stage is a no-op: [] and
    the manifest is untouched (the assembly rides the native clips)."""
    monkeypatch.setattr(comfy, "video_upscale_workflow_path", lambda: None)
    project = _write_project(tmp_path, make_manifest())
    manifest = _load_manifest(project)
    assert comfy.upscale_clips(project, manifest, settings=make_settings()) == []


def test_upscale_clips_renders_skips_and_forces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk-driven selection: scenes with a clip on disk and no upscaled
    clip get one; already-upscaled scenes are skipped; force re-upscales;
    scene=N restricts; a scene without a clip is skipped with a detail."""
    project = tmp_path / "up"
    (project / "02_clips").mkdir(parents=True)
    for scene_id in (1, 2):
        (project / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(b"native")
    data = make_manifest()
    for scene in data["scenes"]:
        if scene["scene_id"] in (1, 2):
            scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(comfy, "_measure_fps", lambda path, fallback=24.0: 16.0)
    client, state = make_comfy_mock(view_content=b"upscaled-bytes", save_node="6")
    manifest = _load_manifest(project)

    results = comfy.upscale_clips(
        project, manifest, settings=make_settings(), client=client
    )
    by_id = _results_by_id(results)
    # Scenes 1+2 rendered, scene 3 skipped (no clip on disk), scene 4 skipped.
    assert by_id[1].status == "rendered"
    assert by_id[2].status == "rendered"
    assert by_id[3].status == "skipped"
    assert "no clip on disk" in by_id[3].detail
    assert state["prompts"] == 2
    assert state["uploads"] == 2
    hq1 = project / "02_clips" / "scene_01_hq.mp4"
    hq2 = project / "02_clips" / "scene_02_hq.mp4"
    assert hq1.is_file() and hq1.read_bytes() == b"upscaled-bytes"
    assert hq2.is_file()
    # The workflow saw the uploaded clip and the measured cadence.
    uploaded_workflow = state["workflows"][0]
    load_id = comfy._require_single(uploaded_workflow, "LoadVideo")
    assert uploaded_workflow[load_id]["inputs"]["file"] in set(state["uploaded_files"])
    create_id = comfy._require_single(uploaded_workflow, "CreateVideo")
    assert uploaded_workflow[create_id]["inputs"]["fps"] == 16.0
    # Manifest persisted after each scene.
    persisted = _load_manifest(project)
    assert persisted.scenes[0].upscaled_clip_path == "02_clips/scene_01_hq.mp4"
    assert persisted.scenes[3].upscaled_clip_path is None

    # Second run: everything already upscaled -> skipped, zero prompts.
    results2 = comfy.upscale_clips(
        project, persisted, settings=make_settings(), client=client
    )
    by_id2 = _results_by_id(results2)
    assert by_id2[1].status == "skipped"
    assert "already upscaled" in by_id2[1].detail
    assert state["prompts"] == 2  # nothing re-queued

    # scene=N restricts processing to exactly that scene (already upscaled
    # -> skipped; the other scenes are not even reported).
    results3 = comfy.upscale_clips(
        project,
        persisted,
        settings=make_settings(),
        client=client,
        scene=2,
    )
    assert [row.scene_id for row in results3] == [2]
    assert results3[0].status == "skipped"

    # force=True re-upscales the targeted scene.
    results4 = comfy.upscale_clips(
        project,
        persisted,
        settings=make_settings(),
        client=client,
        scene=1,
        force=True,
    )
    assert results4[0].status == "rendered"
    assert state["prompts"] == 3


def test_upscale_clips_unknown_scene_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(tmp_path, make_manifest())
    manifest = _load_manifest(project)
    # Point the workflow guard at the real installed workflow so the scene
    # validation (not the workflow guard) is what fires.
    monkeypatch.setattr(
        comfy,
        "video_upscale_workflow_path",
        lambda: Path(comfy.__file__).parents[2] / "workflows" / comfy.VIDEO_UPSCALE_WORKFLOW,
    )
    with pytest.raises(ValueError, match="scene 99 does not exist"):
        comfy.upscale_clips(project, manifest, settings=make_settings(), scene=99)


def test_assemble_plan_prefers_the_upscaled_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan_scenes: upscaled_clip_path WINS over clip_path when the file is
    on disk; a missing upscaled file falls back to the native clip."""
    project = tmp_path / "plan"
    (project / "02_clips").mkdir(parents=True)
    for scene_id in (1, 2):
        (project / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(b"native")
        (project / "02_clips" / f"scene_{scene_id:02d}_hq.mp4").write_bytes(b"upscaled")
    data = make_manifest(
        dialogue_engine="h3_native",
        target_duration_sec=16.0,
        scenes=[
            make_scene(scene_id=1, duration_sec=8.0),
            make_scene(scene_id=2, duration_sec=8.0),
        ],
    )
    for scene in data["scenes"]:
        scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
        scene["upscaled_clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}_hq.mp4"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(assemble, "_probe_duration", lambda path: 4.0)
    manifest = _load_manifest(project)

    plan = assemble.plan_scenes(manifest, project)
    assert plan[0].clip == project / "02_clips" / "scene_01_hq.mp4"
    assert plan[1].clip == project / "02_clips" / "scene_02_hq.mp4"

    # Delete the upscaled files: the plan falls back to the native clips.
    (project / "02_clips" / "scene_01_hq.mp4").unlink()
    plan2 = assemble.plan_scenes(_load_manifest(project), project)
    assert plan2[0].clip == project / "02_clips" / "scene_01.mp4"


# ---------------------------------------------------------------------------
# 3. Best-of-N: render_clips(..., candidates=N)
# ---------------------------------------------------------------------------


def test_render_clips_candidates_validation() -> None:
    """candidates is bounded to [1, 5]: 0 and 6 are rejected up front."""
    manifest = ProjectManifest.model_validate(make_manifest())
    with pytest.raises(ValueError, match="candidates must be >= 1"):
        comfy.render_clips(Path("."), manifest, candidates=0)
    with pytest.raises(ValueError, match="candidates must be <= 5"):
        comfy.render_clips(Path("."), manifest, candidates=6)


def test_render_clips_candidates_three_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 4-scene reel with candidates=3: EVERY scene gets 3 independent
    takes parked in candidates/ with fresh seeds, candidate 1 is promoted,
    the per-scene meta JSON records the seeds and review_candidates.html
    carries the exact pick commands."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path)
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project, manifest, settings=make_settings(), client=client, candidates=3
    )
    by_id = _results_by_id(results)
    assert len(results) == 4
    for scene_id in range(1, 5):
        assert by_id[scene_id].status == "rendered"
        assert "best-of-3" in by_id[scene_id].detail
        assert "candidate 1 auto-promoted" in by_id[scene_id].detail
    # 4 scenes x 3 takes = 12 renders.
    assert state["prompts"] == 12
    cand_dir = project / "02_clips" / "candidates"
    for scene_id in range(1, 5):
        for take in range(1, 4):
            assert (cand_dir / f"scene_{scene_id:02d}_cand_{take:02d}.mp4").is_file()
        # Candidate 1 promoted to the scene's active clip.
        assert (project / "02_clips" / f"scene_{scene_id:02d}.mp4").is_file()
        meta = json.loads(
            (cand_dir / f"scene_{scene_id:02d}_meta.json").read_text(encoding="utf-8")
        )
        assert meta["scene_id"] == scene_id
        assert [entry["candidate"] for entry in meta["candidates"]] == [1, 2, 3]
        seeds = [entry["seed"] for entry in meta["candidates"]]
        assert all(isinstance(seed, int) for seed in seeds)
        assert len(set(seeds)) == 3  # fresh independent seed per take
        assert meta["candidates"][0]["file"] == (
            f"02_clips/candidates/scene_{scene_id:02d}_cand_01.mp4"
        )

    # The manifest on disk carries the PROMOTED (candidate 1) seed.
    persisted = _load_manifest(project)
    for scene in persisted.scenes:
        meta = json.loads(
            (cand_dir / f"scene_{scene.scene_id:02d}_meta.json").read_text(
                encoding="utf-8"
            )
        )
        assert scene.seed == meta["candidates"][0]["seed"]
        assert scene.clip_status == "rendered"
        assert scene.clip_path == f"02_clips/scene_{scene.scene_id:02d}.mp4"

    # The review gallery exists and carries the pick commands + video tags.
    review = project / "02_clips" / "review_candidates.html"
    assert review.is_file()
    page = review.read_text(encoding="utf-8")
    assert "uv run studio pick projects/bestn_ep --scene 1 --candidate 2" in page
    assert "uv run studio pick projects/bestn_ep --scene 4 --candidate 3" in page
    assert 'src="candidates/scene_01_cand_01.mp4"' in page
    assert "candidate 1" in page and "candidate 3" in page


def test_render_clips_candidates_large_reel_hooks_and_climax_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 6-scene reel with candidates=3: only the HOOK (scene 1) and the
    CLIMAX (scene 6) get multiple takes; the middles stay single-take."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, scenes=6)
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project, manifest, settings=make_settings(), client=client, candidates=3
    )
    assert len(results) == 6
    by_id = _results_by_id(results)
    assert "best-of-3" in by_id[1].detail
    assert "best-of-3" in by_id[6].detail
    assert "best-of" not in by_id[2].detail  # middles: plain single take
    # 3 + 3 + 4x1 = 10 renders.
    assert state["prompts"] == 10
    cand_dir = project / "02_clips" / "candidates"
    assert (cand_dir / "scene_01_cand_03.mp4").is_file()
    assert (cand_dir / "scene_06_cand_03.mp4").is_file()
    assert not (cand_dir / "scene_03_cand_01.mp4").exists()
    assert not (cand_dir / "scene_03_meta.json").exists()
    assert (cand_dir / "scene_01_meta.json").is_file()
    assert (cand_dir / "scene_06_meta.json").is_file()
    # Every scene still ends up with an active clip.
    for scene_id in range(1, 7):
        assert (project / "02_clips" / f"scene_{scene_id:02d}.mp4").is_file()
    review = (project / "02_clips" / "review_candidates.html").read_text(
        encoding="utf-8"
    )
    assert "--scene 1 --candidate" in review
    assert "--scene 6 --candidate" in review
    assert "--scene 3 --candidate" not in review


def test_render_clips_candidates_explicit_scene_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scene=N + candidates=M: exactly that scene gets the takes; the rest
    of the reel is not even touched."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, scenes=6)
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=3,
        candidates=2,
    )
    assert [row.scene_id for row in results] == [3]
    assert "best-of-2" in results[0].detail
    assert state["prompts"] == 2
    cand_dir = project / "02_clips" / "candidates"
    assert (cand_dir / "scene_03_cand_01.mp4").is_file()
    assert (cand_dir / "scene_03_cand_02.mp4").is_file()
    assert not (cand_dir / "scene_01_meta.json").exists()


def test_render_clips_single_take_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """candidates=1 (default): the historical single-take behavior — no
    candidates/ directory, no meta JSON, no review gallery."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path)
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(project, manifest, settings=make_settings(), client=client)
    assert len(results) == 4
    assert state["prompts"] == 4
    assert not (project / "02_clips" / "candidates").exists()
    assert not (project / "02_clips" / "review_candidates.html").exists()
    for scene_id in range(1, 5):
        assert (project / "02_clips" / f"scene_{scene_id:02d}.mp4").is_file()


def test_render_clips_candidates_scope_validation() -> None:
    """candidates_scope is bounded to bookends/all: anything else raises
    before any GPU work."""
    manifest = ProjectManifest.model_validate(make_manifest())
    with pytest.raises(ValueError, match="unknown candidates_scope"):
        comfy.render_clips(
            Path("."), manifest, candidates=3, candidates_scope="everybody"
        )


def test_render_clips_candidates_scope_all_covers_every_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """candidates_scope="all": a 6-scene reel gives EVERY scene 3 takes
    (18 renders) — the bookends heuristic is overridden, no middle stays
    single-take."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, scenes=6)
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        candidates=3,
        candidates_scope="all",
    )
    assert len(results) == 6
    by_id = _results_by_id(results)
    for scene_id in range(1, 7):
        assert "best-of-3" in by_id[scene_id].detail
    # 6 scenes x 3 takes = 18 renders.
    assert state["prompts"] == 18
    cand_dir = project / "02_clips" / "candidates"
    for scene_id in range(1, 7):
        assert (cand_dir / f"scene_{scene_id:02d}_meta.json").is_file()
        assert (cand_dir / f"scene_{scene_id:02d}_cand_03.mp4").is_file()


# ---------------------------------------------------------------------------
# 4. pick_clip_candidate: promote the winner
# ---------------------------------------------------------------------------


def test_pick_clip_candidate_promotes_the_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pick(scene=1, candidate=2): the candidate file becomes the active
    clip, the scene seed is restored from the meta JSON, a stale upscale is
    cleared and the manifest is persisted."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, name="pick")
    manifest = _load_manifest(project)
    client, _ = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    comfy.render_clips(
        project, manifest, settings=make_settings(), client=client, candidates=3
    )
    # A stale upscale from a previous build: pick must clear it.
    stale = _load_manifest(project)
    stale.scenes[0].upscaled_clip_path = "02_clips/scene_01_hq.mp4"
    comfy.persist_manifest(project, stale)

    promoted = comfy.pick_clip_candidate(project, 1, 2)
    assert promoted == project / "02_clips" / "scene_01.mp4"
    assert promoted.is_file()
    # The parked candidate is NOT consumed (copy, not move).
    assert (project / "02_clips" / "candidates" / "scene_01_cand_02.mp4").is_file()

    persisted = _load_manifest(project)
    meta = json.loads(
        (project / "02_clips" / "candidates" / "scene_01_meta.json").read_text(
            encoding="utf-8"
        )
    )
    entry2 = next(e for e in meta["candidates"] if e["candidate"] == 2)
    assert persisted.scenes[0].seed == entry2["seed"]
    assert persisted.scenes[0].clip_path == "02_clips/scene_01.mp4"
    assert persisted.scenes[0].clip_status == "rendered"
    assert persisted.scenes[0].upscaled_clip_path is None
    # The other scenes keep their candidate-1 promotion.
    assert persisted.scenes[1].seed == json.loads(
        (project / "02_clips" / "candidates" / "scene_02_meta.json").read_text(
            encoding="utf-8"
        )
    )["candidates"][0]["seed"]


def test_pick_clip_candidate_errors(tmp_path: Path) -> None:
    """Clear errors for an unknown scene, an unknown candidate number and a
    scene that never rendered candidates."""
    project = tmp_path / "pick_err"
    (project / "02_clips" / "candidates").mkdir(parents=True)
    data = make_manifest()
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    # Scene 1 has candidates; scene 2 does not.
    (project / "02_clips" / "candidates" / "scene_01_meta.json").write_text(
        json.dumps(
            {
                "scene_id": 1,
                "candidates": [
                    {"candidate": 1, "seed": 11, "file": "02_clips/candidates/scene_01_cand_01.mp4"},
                    {"candidate": 2, "seed": 22, "file": "02_clips/candidates/scene_01_cand_02.mp4"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (project / "02_clips" / "candidates" / "scene_01_cand_01.mp4").write_bytes(b"a")
    (project / "02_clips" / "candidates" / "scene_01_cand_02.mp4").write_bytes(b"b")

    with pytest.raises(ValueError, match="scene 99 does not exist"):
        comfy.pick_clip_candidate(project, 99, 1)
    with pytest.raises(ValueError, match="no candidate 7"):
        comfy.pick_clip_candidate(project, 1, 7)
    with pytest.raises(FileNotFoundError, match="no candidates on disk"):
        comfy.pick_clip_candidate(project, 2, 1)
    with pytest.raises(ValueError, match="candidate must be >= 1"):
        comfy.pick_clip_candidate(project, 1, 0)
    # A corrupt meta JSON surfaces as a clear ValueError.
    (project / "02_clips" / "candidates" / "scene_03_meta.json").write_text(
        "{not json", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="corrupt candidate meta"):
        comfy.pick_clip_candidate(project, 3, 1)


def test_render_clips_clears_stale_upscale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh clip invalidates the previous build's neural upscale: every
    render path clears ``upscaled_clip_path`` before persisting (the same
    rule ``pick_clip_candidate`` applies), so the assembly never rides an
    upscale computed for an OLD clip."""
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, name="stale_up")
    manifest = _load_manifest(project)
    for scene in manifest.scenes:
        scene.upscaled_clip_path = f"02_clips/scene_{scene.scene_id:02d}_hq.mp4"
    comfy.persist_manifest(project, manifest)

    client, _ = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    results = comfy.render_clips(
        project, manifest, settings=make_settings(), client=client
    )
    assert all(row.status == "rendered" for row in results)
    after = _load_manifest(project)
    assert all(scene.upscaled_clip_path is None for scene in after.scenes)


def test_best_of_n_partial_failure_keeps_candidates_and_pick_syncs_foley(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two audit rules in the Best-of-N flow:

    1. A LATER take failing (take 2 of best-of-2) keeps the already-parked
       candidates: candidate 1 is promoted, ONE result row per scene (no
       duplicate failed row) and a UserWarning names the failed take.
    2. ``pick_clip_candidate`` re-extracts the foley whenever the winner
       carries one: an ``h3_native`` project, a candidate whose recorded
       ``backend`` is MiniMax H3, or a scene that already has a WAV bed.
    """
    _wan_only(monkeypatch)
    project = _keyframed_project(tmp_path, name="bon_partial")
    manifest = _load_manifest(project)

    calls = {"n": 0}

    def flaky_take(project_dir, target, keyframe, settings, client, w, h, hq):
        calls["n"] += 1
        if calls["n"] % 2 == 0:  # every second take explodes
            raise RuntimeError("take exploded")
        clip_dir = project_dir / "02_clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
        clip = clip_dir / f"scene_{target.scene_id:02d}.mp4"
        clip.write_bytes(b"mp4-bytes")
        return clip, 777

    monkeypatch.setattr(comfy, "_render_one_clip", flaky_take)
    client, _ = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")
    with pytest.warns(UserWarning, match="best-of-2 take 2 failed"):
        results = comfy.render_clips(
            project,
            manifest,
            settings=make_settings(),
            client=client,
            candidates=2,
        )
    # One row per scene, all rendered: the failed take 2 did NOT append a
    # duplicate failed row (candidate 1 was promoted instead).
    by_id = _results_by_id(results)
    assert len(results) == 4
    for scene_id in range(1, 5):
        assert by_id[scene_id].status == "rendered"
        assert (
            "best-of-2, candidate 1 auto-promoted, 1 parked" in by_id[scene_id].detail
        )
    # The meta JSON records the winning backend for pick_clip_candidate.
    meta = json.loads(
        (project / "02_clips" / "candidates" / "scene_01_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert meta["backend"] == "seed 777"
    assert len(meta["candidates"]) == 1

    # Foley sync on pick: a scene that already carries a WAV bed re-extracts.
    foley_calls: list[tuple[int, Path]] = []
    monkeypatch.setattr(
        comfy,
        "_extract_clip_foley",
        lambda pd, sc, clip: foley_calls.append((sc.scene_id, clip)),
    )
    m = _load_manifest(project)
    m.scenes[0].foley_path = "03_audio/scene_01_foley.wav"
    comfy.persist_manifest(project, m)
    comfy.pick_clip_candidate(project, 1, 1)
    assert foley_calls == [(1, project / "02_clips" / "scene_01.mp4")]

    # ... and so does a candidate whose recorded backend is MiniMax H3,
    # even without an existing bed.
    foley_calls.clear()
    m = _load_manifest(project)
    m.scenes[0].foley_path = None
    comfy.persist_manifest(project, m)
    meta_path = project / "02_clips" / "candidates" / "scene_01_meta.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data["backend"] = "seed 777 (minimax h3)"
    meta_path.write_text(json.dumps(meta_data), encoding="utf-8")
    comfy.pick_clip_candidate(project, 1, 1)
    assert foley_calls == [(1, project / "02_clips" / "scene_01.mp4")]

    # Negative control: plain Wan backend, no bed -> no re-extraction.
    foley_calls.clear()
    meta_data["backend"] = "seed 777"
    meta_path.write_text(json.dumps(meta_data), encoding="utf-8")
    comfy.pick_clip_candidate(project, 1, 1)
    assert foley_calls == []


def test_write_candidates_review_empty_state(tmp_path: Path) -> None:
    """No candidates on disk: the gallery still writes, with an empty-state
    message instead of crashing."""
    project = _write_project(tmp_path, make_manifest())
    manifest = _load_manifest(project)
    review = comfy.write_candidates_review(project, manifest)
    assert review == project / "02_clips" / "review_candidates.html"
    page = review.read_text(encoding="utf-8")
    assert "no candidates on disk" in page


# ---------------------------------------------------------------------------
# 5. CLI wiring: --candidates range validation (BadParameter, exit code 2)
# ---------------------------------------------------------------------------


def test_cli_candidates_range_validated_before_any_work(
    tmp_path: Path,
) -> None:
    """`--candidates 0` / `--candidates 9` fail fast with a clean click error
    (exit 2, no traceback): the range check runs in the command body BEFORE
    the manifest load or any GPU work. The Typer option carries no min/max on
    purpose — a range string in the help would widen the options table and
    truncate sibling option names at 80 columns (Rich collapse)."""
    from typer.testing import CliRunner

    from studio import cli

    project = tmp_path / "proj"
    project.mkdir()
    runner = CliRunner()
    for argv in (
        ["render", str(project), "--candidates", "0"],
        ["render", str(project), "--candidates", "6"],
        ["build", str(project), "--candidates", "9"],
    ):
        result = runner.invoke(cli.app, argv)
        assert result.exit_code == 2, argv
        assert "--candidates must be between 1 and 5" in result.output, argv


def test_cli_build_help_keeps_every_option_name_visible() -> None:
    """The build help must list every option name IN FULL: no ellipsis
    truncation (the --candidates range lives in the help TEXT, not in a
    type-column range string that would squeeze the table at 80 columns)."""
    from typer.testing import CliRunner

    from studio import cli

    result = CliRunner().invoke(cli.app, ["build", "--help"])
    assert result.exit_code == 0
    for name in (
        "--stop-after-images",
        "--no-cinema-grade",
        "--candidates",
        "--upscale-clips",
        "--dialogue-engine",
        "--foley-source",
    ):
        assert name in result.output, name