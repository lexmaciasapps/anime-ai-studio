"""Unit tests for the MiniMax H3 Continuum EZ backend (mocked only: no GPU,
no network, no real ffmpeg).

Covers: ``continuum_workflow_path``, the real workflow JSON (API format,
string node ids, SaveVideo consuming the Engine's video slot, embedded
schema-1 timeline placeholder), ``patch_continuum_workflow`` (deepcopy-only
purity, fasth3/prism UNet + BlockSparseAttention selection with dot-key
removal, seed/timeline wiring), ``build_continuum_timeline_json`` (three-phase
slot allocation, @R prompt rewrite, transitions, seconds clamp, hard errors),
and — when the ComfyUI-H3-Continuum-EZ node is installed — validation of the
built timeline against the node's own ``plan.normalize_plan``.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage

from studio import comfy
from studio.schemas import ProjectManifest

NODE_DIR = Path("/home/lexlucis/ComfyUI/custom_nodes/ComfyUI-H3-Continuum-EZ")
PLAN_AVAILABLE = NODE_DIR.is_dir()


# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_minimax_h3_ref2va.py)
# ---------------------------------------------------------------------------


def make_scene(**overrides: Any) -> dict:
    """Return a valid scene dict, applying any overrides."""
    scene: dict = {
        "scene_id": 1,
        "duration_sec": 3.0,
        "narration_text": "",
        "image_prompt": (
            "Photorealistic cinematic portrait in the rain, 85mm lens, detailed "
            "skin texture, dark fantasy live-action film still"
        ),
        "negative_prompt": "cartoon, anime, watermark",
        "motion_prompt": "Slow push-in on the face as rain droplets fall",
        "camera_movement": "push_in",
        "sfx_cue": "heavy rain, distant thunder",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict:
    """Return a valid manifest dict (4 scenes summing to 15.0s)."""
    manifest: dict = {
        "project_id": "test_reel",
        "title": "Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Rain never stopped",
        "caption": "Dark fantasy short shot in 1989 Shibuya.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Would you walk past him?",
        "characters": ["Ryomen Sukuna"],
        "scenes": [
            make_scene(scene_id=1, duration_sec=4.0),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    }
    manifest.update(overrides)
    return manifest


def png_bytes() -> bytes:
    import io

    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def _continuum_project(
    tmp_path: Path,
    name: str = "proj",
    *,
    portraits: tuple[str, ...] = ("levi", "erza"),
    body_sheets: tuple[str, ...] = (),
    env_plates: tuple[str, ...] = (),
    scenes: list[dict] | None = None,
    manifest_overrides: dict[str, Any] | None = None,
) -> tuple[Path, ProjectManifest, dict[str, str]]:
    """Project with 00_refs portraits/sheets/env plates + a manifest whose
    scenes carry ``character_refs``; returns (project, manifest, uploaded_refs)
    where ``uploaded_refs`` maps every local reference path to a fake server
    upload name (the builder only needs the registry, never the files)."""
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    uploaded: dict[str, str] = {}
    counter = 0
    for slug in portraits:
        path = project / "00_refs" / f"{slug}_real.png"
        path.write_bytes(png_bytes())
        counter += 1
        uploaded[str(path)] = f"upload_{counter}.png"
    for slug in body_sheets:
        path = project / "00_refs" / f"{slug}_body.png"
        path.write_bytes(png_bytes())
        counter += 1
        uploaded[str(path)] = f"upload_{counter}.png"
    for plate in env_plates:
        path = project / "00_refs" / f"env_{plate}.png"
        path.write_bytes(png_bytes())
        counter += 1
        uploaded[str(path)] = f"upload_{counter}.png"
    scene_list = scenes if scenes is not None else [
        make_scene(
            scene_id=1,
            duration_sec=4.0,
            character_refs=["levi"],
            location_id="shibuya",
        ),
        make_scene(
            scene_id=2,
            duration_sec=4.0,
            character_refs=["erza"],
            location_id="shibuya",
        ),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=3.0),
    ]
    data = make_manifest(
        characters=list(portraits),
        scenes=scene_list,
        **(manifest_overrides or {}),
    )
    return project, ProjectManifest.model_validate(data), uploaded


def _nodes_of_class(workflow: dict[str, Any], class_type: str) -> list[str]:
    return [
        node_id
        for node_id, node in workflow.items()
        if node.get("class_type") == class_type
    ]


# ---------------------------------------------------------------------------
# 1. continuum_workflow_path
# ---------------------------------------------------------------------------


def test_continuum_workflow_path_points_at_the_repo_workflow() -> None:
    path = comfy.continuum_workflow_path()
    assert path is not None
    assert path.name == comfy.CONTINUUM_WORKFLOW
    assert path.is_file()


def test_continuum_workflow_path_none_when_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(comfy, "_workflow_dir", lambda: tmp_path)
    assert comfy.continuum_workflow_path() is None
    (tmp_path / comfy.CONTINUUM_WORKFLOW).write_text("{}", encoding="utf-8")
    assert comfy.continuum_workflow_path() == (
        tmp_path / comfy.CONTINUUM_WORKFLOW
    )


# ---------------------------------------------------------------------------
# 2. the real workflow JSON (API format, topology, embedded timeline)
# ---------------------------------------------------------------------------


def test_continuum_workflow_is_valid_api_format() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    assert len(workflow) == 12
    for node_id, node in workflow.items():
        assert isinstance(node_id, str), "API format uses string node ids"
        assert "class_type" in node and "inputs" in node
    for class_type in (
        "UNETLoader",
        "H3ContinuumEZTimeline",
        "H3ContinuumEZEngine",
        "BlockSparseAttention",
        "SaveVideo",
    ):
        assert len(_nodes_of_class(workflow, class_type)) == 1, class_type


def test_continuum_workflow_saves_the_engine_video_slot() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    engine_id = _nodes_of_class(workflow, "H3ContinuumEZEngine")[0]
    save_id = _nodes_of_class(workflow, "SaveVideo")[0]
    # Only the Engine's VIDEO slot (index 4) is consumed: keeping slot 0
    # (images) unconsumed is what lets the node keep Long-video streaming
    # instead of downgrading to Images.
    assert workflow[save_id]["inputs"]["video"] == [engine_id, 4]


def test_continuum_workflow_embeds_a_valid_schema1_timeline_placeholder() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    timeline_id = _nodes_of_class(workflow, "H3ContinuumEZTimeline")[0]
    raw = workflow[timeline_id]["inputs"]["timeline_json"]
    timeline = json.loads(raw)
    assert timeline["schema"] == 1
    assert timeline["output_mode"] == "Long video"
    assert len(timeline["reference_slots"]) == 9


# ---------------------------------------------------------------------------
# 3. patch_continuum_workflow
# ---------------------------------------------------------------------------


def _bsa_inputs(patched: dict[str, Any]) -> dict[str, Any]:
    bsa_id = _nodes_of_class(patched, "BlockSparseAttention")[0]
    return patched[bsa_id]["inputs"]


def _unet_inputs(patched: dict[str, Any]) -> dict[str, Any]:
    unet_id = _nodes_of_class(patched, "UNETLoader")[0]
    return patched[unet_id]["inputs"]


def _engine_inputs(patched: dict[str, Any]) -> dict[str, Any]:
    engine_id = _nodes_of_class(patched, "H3ContinuumEZEngine")[0]
    return patched[engine_id]["inputs"]


def _timeline_inputs(patched: dict[str, Any]) -> dict[str, Any]:
    timeline_id = _nodes_of_class(patched, "H3ContinuumEZTimeline")[0]
    return patched[timeline_id]["inputs"]


def test_patch_continuum_is_deepcopy_pure() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    before = json.dumps(workflow, sort_keys=True)
    comfy.patch_continuum_workflow(
        workflow, model="prism", seed=7, timeline={"schema": 1, "shots": []}
    )
    assert json.dumps(workflow, sort_keys=True) == before


def test_patch_continuum_fasth3_pins_vsa_and_the_fasth3_unet() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    patched = comfy.patch_continuum_workflow(
        workflow, model="fasth3", seed=123, timeline={"schema": 1}
    )
    assert _unet_inputs(patched)["unet_name"] == (
        "fasth3_omniref_8step_pruned_int8_convrot.safetensors"
    )
    bsa = _bsa_inputs(patched)
    assert bsa["selection"] == "vsa"
    assert bsa["selection.keep_percent"] == 10.0
    assert bsa["start_percent"] == 0.0
    assert bsa["end_percent"] == 1.0
    assert bsa["dense_blocks"] == ""
    assert "selection.tau" not in bsa
    assert _engine_inputs(patched)["seed"] == 123
    assert json.loads(_timeline_inputs(patched)["timeline_json"]) == {"schema": 1}


def test_patch_continuum_prism_pins_sol_attn_and_the_prism_unet() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    patched = comfy.patch_continuum_workflow(
        workflow, model="prism", seed=42, timeline={"schema": 1}
    )
    assert _unet_inputs(patched)["unet_name"] == "PRISM_DMAD_PDMD_int8.safetensors"
    bsa = _bsa_inputs(patched)
    assert bsa["selection"] == "sol-attn"
    assert bsa["selection.tau"] == 1.3
    assert bsa["start_percent"] == 0.1
    assert bsa["end_percent"] == 1.0
    assert bsa["dense_blocks"] == "0,1"
    assert "selection.keep_percent" not in bsa


def test_patch_continuum_selection_switch_removes_the_other_options_keys() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    prism = comfy.patch_continuum_workflow(
        workflow, model="prism", seed=1, timeline={"schema": 1}
    )
    back = comfy.patch_continuum_workflow(
        prism, model="fasth3", seed=1, timeline={"schema": 1}
    )
    bsa = _bsa_inputs(back)
    assert bsa["selection"] == "vsa"
    assert bsa["selection.keep_percent"] == 10.0
    assert "selection.tau" not in bsa


def test_patch_continuum_rejects_unknown_models() -> None:
    workflow = comfy.load_workflow(comfy.CONTINUUM_WORKFLOW)
    with pytest.raises(ValueError, match="unknown continuum model"):
        comfy.patch_continuum_workflow(
            workflow, model="nope", seed=1, timeline={"schema": 1}
        )


# ---------------------------------------------------------------------------
# 4. build_continuum_timeline_json
# ---------------------------------------------------------------------------


def test_builder_rejects_unknown_model(tmp_path: Path) -> None:
    project, manifest, uploaded = _continuum_project(tmp_path)
    with pytest.raises(ValueError, match="unknown continuum model"):
        comfy.build_continuum_timeline_json(
            project, manifest, uploaded, model_key="nope"
        )


def test_builder_rejects_empty_scene_list(tmp_path: Path) -> None:
    project, _manifest, uploaded = _continuum_project(tmp_path)
    empty = ProjectManifest.model_construct(**make_manifest(scenes=[]))
    with pytest.raises(ValueError, match="no scenes"):
        comfy.build_continuum_timeline_json(project, empty, uploaded)


def test_builder_missing_cast_portrait_is_a_hard_error(tmp_path: Path) -> None:
    project, manifest, uploaded = _continuum_project(
        tmp_path,
        portraits=("levi",),
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["levi", "ghost"],
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=4.0),
        ],
    )
    with pytest.raises(ValueError, match="ghost"):
        comfy.build_continuum_timeline_json(project, manifest, uploaded)


def test_builder_requires_uploaded_names(tmp_path: Path) -> None:
    project, manifest, _uploaded = _continuum_project(tmp_path)
    with pytest.raises(ValueError, match="was not uploaded"):
        comfy.build_continuum_timeline_json(project, manifest, {})


def test_builder_rejects_more_than_nine_unique_portraits(tmp_path: Path) -> None:
    # One scene caps at 3 character_refs (Qwen Edit limit), so the 10-slug
    # cast spreads over four scenes; the builder's three-phase allocation
    # still sees 10 unique portraits across the reel.
    slugs = tuple(f"char{i}" for i in range(10))
    scenes = [
        make_scene(
            scene_id=index + 1,
            duration_sec=4.0,
            character_refs=list(slugs[index * 3 : index * 3 + 3]),
        )
        for index in range(4)
    ]
    project, manifest, uploaded = _continuum_project(
        tmp_path, portraits=slugs, scenes=scenes
    )
    with pytest.raises(ValueError, match="9 slots"):
        comfy.build_continuum_timeline_json(project, manifest, uploaded)


def test_builder_rejects_more_than_sixteen_shots(tmp_path: Path) -> None:
    scenes = [
        make_scene(scene_id=i, duration_sec=1.2) for i in range(1, 18)
    ]
    project, manifest, uploaded = _continuum_project(tmp_path, scenes=scenes)
    with pytest.raises(ValueError, match="16 shots"):
        comfy.build_continuum_timeline_json(project, manifest, uploaded)


def test_builder_min_clamps_short_scenes_and_chains_transitions(
    tmp_path: Path,
) -> None:
    scenes = [
        make_scene(scene_id=1, duration_sec=0.8, character_refs=["levi"]),
        make_scene(
            scene_id=2,
            duration_sec=5.0,
            character_refs=["levi"],
            chain_last_frame=True,
        ),
        make_scene(
            scene_id=3,
            duration_sec=5.0,
            character_refs=["erza"],
            continue_from_scene=2,
        ),
        make_scene(
            scene_id=4,
            duration_sec=5.0,
            character_refs=["erza"],
            continue_from_scene=1,  # not the previous scene -> cut
        ),
    ]
    project, manifest, uploaded = _continuum_project(tmp_path, scenes=scenes)
    timeline = comfy.build_continuum_timeline_json(project, manifest, uploaded)
    shots = timeline["shots"]
    assert [shot["id"] for shot in shots] == [
        "scene-01",
        "scene-02",
        "scene-03",
        "scene-04",
    ]
    # The first shot is always cut; 0.8s clamps up to the 2.0s minimum.
    assert shots[0]["transition"] == "cut"
    assert shots[0]["seconds"] == 2.0
    assert shots[1]["transition"] == "continue"  # chain_last_frame
    assert shots[2]["transition"] == "continue"  # continue_from_scene == 2
    assert shots[3]["transition"] == "cut"  # points at scene 1, not 3


def test_builder_total_duration_guard_fires_before_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenes = [
        make_scene(scene_id=i, duration_sec=6.0, character_refs=["levi"])
        for i in range(1, 5)
    ]
    project, manifest, uploaded = _continuum_project(tmp_path, scenes=scenes)
    monkeypatch.setattr(comfy, "CONTINUUM_MAX_TIMELINE_SECONDS", 10.0)
    with pytest.raises(ValueError, match="would render"):
        comfy.build_continuum_timeline_json(project, manifest, uploaded)


def test_builder_three_phase_slot_allocation(
    tmp_path: Path,
) -> None:
    scenes = [
        make_scene(
            scene_id=1,
            duration_sec=4.0,
            character_refs=["levi", "erza"],
            location_id="shibuya",
        ),
        make_scene(
            scene_id=2,
            duration_sec=4.0,
            character_refs=["levi"],
            location_id="shibuya",  # same plate -> same slot
        ),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=4.0),
    ]
    project, manifest, uploaded = _continuum_project(
        tmp_path,
        portraits=("levi", "erza"),
        body_sheets=("levi",),
        env_plates=("shibuya",),
        scenes=scenes,
    )
    timeline = comfy.build_continuum_timeline_json(project, manifest, uploaded)
    # Phase 1 portraits first (slots 1-2), then the body sheet (3), then the
    # env plate (4).
    assert timeline["reference_slots"][:4] == [
        "char_levi",
        "char_erza",
        "body_levi",
        "env_shibuya",
    ]
    assert all(slot is None for slot in timeline["reference_slots"][4:])
    shot1 = timeline["shots"][0]
    shot2 = timeline["shots"][1]
    assert shot1["refs"] == [1, 2, 3, 4]
    # Scene 2 casts levi only: his portrait (1), his body sheet (3, the same
    # file already allocated) and the shared env plate (4).
    assert shot2["refs"] == [1, 3, 4]
    asset_ids = {asset["id"] for asset in timeline["assets"]}
    assert {"char_levi", "char_erza", "body_levi", "env_shibuya"} <= asset_ids
    for asset in timeline["assets"]:
        assert asset["kind"] == "image"
        assert asset["file"]["type"] == "input"
        assert asset["file"]["name"] in uploaded.values()


def test_builder_end_image_rides_as_last_image_never_a_slot(
    tmp_path: Path,
) -> None:
    project, manifest, uploaded = _continuum_project(tmp_path)
    end_path = project / "01_images" / "scene_01_end.png"
    end_path.parent.mkdir(parents=True, exist_ok=True)
    end_path.write_bytes(png_bytes())
    manifest.scenes[0].end_image_path = "01_images/scene_01_end.png"
    uploaded[str(end_path)] = "upload_end.png"
    timeline = comfy.build_continuum_timeline_json(project, manifest, uploaded)
    shot = timeline["shots"][0]
    assert shot["last_image"] == "end_01"
    assert shot["first_image"] is None
    end_asset = next(a for a in timeline["assets"] if a["id"] == "end_01")
    assert end_asset["file"]["name"] == "upload_end.png"
    assert "end_01" not in timeline["reference_slots"]
    # The other scenes carry no last_image.
    assert all("last_image" not in s for s in timeline["shots"][1:])


def test_builder_prompt_rewrite_and_clauses(
    tmp_path: Path,
) -> None:
    scenes = [
        make_scene(
            scene_id=1,
            duration_sec=4.0,
            character_refs=["levi", "erza"],
            location_id="shibuya",
            h3_script=(
                "<Picture 1> walks toward <Picture 2> under the rain. "
                "Audio: distant thunder."
            ),
        ),
        make_scene(
            scene_id=2,
            duration_sec=4.0,
            character_refs=["levi"],
            location_id="shibuya",
        ),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=3.0),
    ]
    project, manifest, uploaded = _continuum_project(
        tmp_path,
        portraits=("levi", "erza"),
        body_sheets=("levi",),
        env_plates=("shibuya",),
        scenes=scenes,
    )
    timeline = comfy.build_continuum_timeline_json(project, manifest, uploaded)
    script_shot = timeline["shots"][0]
    visual_shot = timeline["shots"][1]
    # h3_script rides through with <Picture N> -> @R<slot> rewrite only.
    assert "@R1" in script_shot["prompt"]  # levi portrait
    assert "@R2" in script_shot["prompt"]  # erza portrait
    assert "<Picture" not in script_shot["prompt"]
    # The body-sheet clause names levi's sheet slot (@R3) since the script
    # does not mention it.
    assert "@R3" in script_shot["prompt"]
    assert "HEADLESS full-body costume" in script_shot["prompt"]
    # The env clause names the plate slot (@R4).
    assert "@R4" in script_shot["prompt"]
    assert "empty environment anchor plate" in script_shot["prompt"]
    # Non-script scenes combine image+motion and carry the Audio guard.
    assert "Slow push-in on the face" in visual_shot["prompt"]
    assert "Audio:" in visual_shot["prompt"]
    assert "no spoken dialogue" in visual_shot["prompt"]
    # The base prompts carry no <Picture N> tokens, so the visual prompt only
    # gains the mechanical @R clauses (levi's sheet @R3, the plate @R4); the
    # portrait binding itself is the node's definitions/retention wrapper in
    # assemble_prompt (it binds every ACTIVE picture the text never mentions).
    assert "@R3" in visual_shot["prompt"]
    assert "@R4" in visual_shot["prompt"]
    assert "<Picture" not in visual_shot["prompt"]
    assert timeline["resolution"] == {
        "source": "studio",
        "aspect": "9:16",
        "megapixels": comfy.CONTINUUM_MEGAPIXELS,
    }
    assert timeline["chunking"] == {"enabled": True, "seconds": 7.5}
    assert timeline["output_mode"] == "Long video"
    assert timeline["prompt_source"] == "studio"
    assert timeline["global_refs"] == []
    assert timeline["first_image"] is None


# ---------------------------------------------------------------------------
# 5. the built timeline against the node's own plan.py (installed node only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not PLAN_AVAILABLE, reason="ComfyUI-H3-Continuum-EZ not installed")
def test_built_timeline_validates_against_the_node_plan(tmp_path: Path) -> None:
    plan = _load_plan_module()
    scenes = [
        make_scene(
            scene_id=1,
            duration_sec=4.0,
            character_refs=["levi", "erza"],
            location_id="shibuya",
            chain_last_frame=False,
        ),
        make_scene(
            scene_id=2,
            duration_sec=4.0,
            character_refs=["levi"],
            location_id="shibuya",
            chain_last_frame=True,
        ),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=4.0),
    ]
    project, manifest, uploaded = _continuum_project(
        tmp_path,
        portraits=("levi", "erza"),
        body_sheets=("levi",),
        env_plates=("shibuya",),
        scenes=scenes,
    )
    timeline = comfy.build_continuum_timeline_json(project, manifest, uploaded)
    normalized = plan.normalize_plan(json.dumps(timeline))
    assert normalized["schema"] == 1
    assert normalized["output_mode"] == "Long video"
    assert normalized["resolution"] == {
        "source": "studio",
        "aspect": "9:16",
        "megapixels": comfy.CONTINUUM_MEGAPIXELS,
    }
    assert len(normalized["shots"]) == 4
    # Transitions survive normalization (the first shot is forced to cut).
    assert [s["transition"] for s in normalized["shots"]] == [
        "cut",
        "continue",
        "cut",
        "cut",
    ]
    # Seconds match the builder's values.
    assert [s["seconds"] for s in normalized["shots"]] == [4.0, 4.0, 4.0, 4.0]
    # Frame math matches plan.shot_geometry at 24 fps.
    geometry = plan.shot_geometry(normalized)
    for shot, row in zip(normalized["shots"], geometry):
        requested = round(shot["seconds"] * 24)
        if shot["transition"] == "cut":
            expected = requested + (5 - requested) % 17
        else:
            expected = max(17, ((requested + 8) // 17) * 17)
        assert row["frames"] == expected
    # Every shot's active references are its own sorted slots.
    timeline_by_id = {s["id"]: s for s in timeline["shots"]}
    for shot in normalized["shots"]:
        timeline_shot = timeline_by_id[shot["id"]]
        expected = (
            sorted(timeline_shot["refs"]) if timeline_shot["refs"] else []
        )
        assert plan.effective_references(normalized, shot) == expected
    # compile_prompt resolves every @R token (no "not active in this shot").
    for shot in normalized["shots"]:
        timeline_shot = timeline_by_id[shot["id"]]
        plan.compile_prompt(
            normalized,
            shot,
            has_first=False,
            has_last="last_image" in timeline_shot,
        )


@pytest.mark.skipif(not PLAN_AVAILABLE, reason="ComfyUI-H3-Continuum-EZ not installed")
def test_node_plan_rejects_a_stale_picture_token(tmp_path: Path) -> None:
    # Sanity check of the node contract the builder relies on: an @R token
    # pointing at an unoccupied slot is a PlanError.
    plan = _load_plan_module()
    timeline = {
        "schema": 1,
        "assets": [],
        "reference_slots": [None] * 9,
        "global_refs": [],
        "first_image": None,
        "global_prompt": "",
        "shots": [
            {
                "id": "s1",
                "seconds": 3.0,
                "transition": "cut",
                "prompt": "Someone mentions @R5 with no slot behind it.",
                "refs": None,
                "first_image": None,
            }
        ],
    }
    with pytest.raises(plan.PlanError, match="not active in this shot"):
        normalized = plan.normalize_plan(timeline)
        shot = normalized["shots"][0]
        plan.compile_prompt(normalized, shot, has_first=False)


def _load_plan_module() -> types.ModuleType:
    """Import the node's plan.py through a fake package (the node directory
    name contains hyphens, so it is not importable as a real package)."""
    pkg_name = "h3ez_fake_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(NODE_DIR)]
        sys.modules[pkg_name] = pkg
        for module in ("prompting", "plan", "enhancer", "story_tools"):
            importlib.import_module(f"{pkg_name}.{module}")
    return sys.modules[f"{pkg_name}.plan"]


# ---------------------------------------------------------------------------
# 6. CLI wiring
# ---------------------------------------------------------------------------


def test_continuum_cli_command_is_registered() -> None:
    from typer.testing import CliRunner

    from studio import cli

    runner = CliRunner()
    result = runner.invoke(cli.app, ["continuum", "--help"], env={"COLUMNS": "120"})
    assert result.exit_code == 0
    assert "--model" in result.output
    assert "fasth3" in result.output
    assert "--seed" in result.output
    assert "--no-unload" in result.output