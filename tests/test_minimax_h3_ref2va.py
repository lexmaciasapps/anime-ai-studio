"""Unit tests for the MiniMax H3 Ref2VA clip backend (mocked only: no GPU, no
network, no real ffmpeg).

Covers: ``minimax_h3_ref2va_workflow_path``, ``patch_minimax_h3_ref2va_workflow``
against the real workflow JSON (1-3 reference images with ``LoadImage`` cloning,
prompt on the linked ``PrimitiveStringMultiline``, duration/seed wiring, 32-multiple
size bypass of the ``ResolutionSelector`` with the latent-upscale math pinned,
hq turbo/upscale switches, orphan pruning, input immutability), the
``_ref2va_clip_prompt`` Picture-N conversion + colossal-scale note + native-audio
guard, ``render_clips`` hybrid routing (auto: >=2-ref scenes go Ref2VA without a
keyframe; 1-ref scenes keep FL2VA; explicit ``minimax_h3_ref2va`` forces Ref2VA
from portraits; Wan ignores both H3 routes), the CLI ``--backend`` wiring and the
``build`` foley skip, the MCP ``video_backend`` passthrough, and the Director
prompt unlock for 2-character combat scenes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage

from studio import cli, comfy, gemini_director, mcp_server, vram
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_minimax_h3.py)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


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


def make_comfy_mock(
    *, view_content: bytes, save_key: str = "images", save_node: str = "92"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view; records every
    workflow submitted to /prompt and the upload order."""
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
    """Stand-in for ``subprocess.run``: the H3 clip mp4 "has" a native audio
    track, so the ffmpeg extraction writes its destination and succeeds."""
    dest = Path(cmd[-1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"RIFF-fake-wav")
    return subprocess.CompletedProcess(cmd, 0)


def _scene(**overrides: Any) -> Scene:
    # model_construct skips min_length validation: the prompt tests need
    # empty/short motion_prompt and image_prompt values on purpose.
    return Scene.model_construct(**make_scene(**overrides))


def _ref2va_workflow() -> dict[str, Any]:
    return comfy.load_workflow(comfy.MINIMAX_H3_REF2VA_WORKFLOW)


def _patch_ref2va(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "ref_images": ["levi.png", "beast.png"],
        "prompt": "SHOT 1: the soldier launches.",
        "width": 576,
        "height": 1024,
        "duration_sec": 2.5,
        "seed": 7,
        "hq": False,
    }
    kwargs.update(overrides)
    return comfy.patch_minimax_h3_ref2va_workflow(_ref2va_workflow(), **kwargs)


def _ref2va_node(workflow: dict[str, Any]) -> str:
    return comfy._require_single(workflow, "MiniMaxH3ReferenceToVideo")


def _cast_project(
    tmp_path: Path,
    name: str = "proj",
    *,
    refs: tuple[str, ...] = ("levi", "beast"),
    portraits: tuple[str, ...] | None = None,
    body_sheets: tuple[str, ...] = (),
    keyframe: bool = False,
    character_refs: list[str] | None = None,
    character_profiles: dict[str, str] | None = None,
) -> tuple[Path, ProjectManifest]:
    """Project with 00_refs portraits (optionally partial), optional
    headless ``<slug>_body.png`` costume sheets and an optional scene-01
    keyframe; scene 1 carries ``character_refs``."""
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    for slug in portraits if portraits is not None else refs:
        (project / "00_refs" / f"{slug}_real.png").write_bytes(png_bytes())
    for slug in body_sheets:
        (project / "00_refs" / f"{slug}_body.png").write_bytes(png_bytes())
    if keyframe:
        (project / "01_images").mkdir(parents=True)
        (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    scene_refs = character_refs if character_refs is not None else list(refs)
    data = make_manifest(
        characters=list(refs),
        character_profiles=character_profiles or {},
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.0,
                character_refs=scene_refs,
                image_path="01_images/scene_01.png" if keyframe else None,
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=4.0),
        ],
    )
    return project, ProjectManifest.model_validate(data)


# ---------------------------------------------------------------------------
# 1. minimax_h3_ref2va_workflow_path
# ---------------------------------------------------------------------------


def test_ref2va_workflow_path_points_at_the_repo_workflow() -> None:
    path = comfy.minimax_h3_ref2va_workflow_path()
    assert path is not None
    assert path.name == comfy.MINIMAX_H3_REF2VA_WORKFLOW
    assert path.is_file()


def test_ref2va_workflow_path_none_when_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(comfy, "_workflow_dir", lambda: tmp_path)
    assert comfy.minimax_h3_ref2va_workflow_path() is None
    (tmp_path / comfy.MINIMAX_H3_REF2VA_WORKFLOW).write_text("{}", encoding="utf-8")
    assert comfy.minimax_h3_ref2va_workflow_path() == (
        tmp_path / comfy.MINIMAX_H3_REF2VA_WORKFLOW
    )


# ---------------------------------------------------------------------------
# 2. patch_minimax_h3_ref2va_workflow (against the REAL validated JSON)
# ---------------------------------------------------------------------------


def test_patch_ref2va_validates_the_reference_count() -> None:
    # The Ref2VA budget is 9 reference images: 0 and 10 must be rejected.
    for refs in ([], [f"r{i}.png" for i in range(10)]):
        with pytest.raises(ValueError, match="between 1 and 9"):
            comfy.patch_minimax_h3_ref2va_workflow(
                _ref2va_workflow(),
                ref_images=refs,
                prompt="p",
                width=576,
                height=1024,
                duration_sec=2.5,
                seed=7,
            )


def test_patch_ref2va_does_not_mutate_the_input_workflow() -> None:
    original = _ref2va_workflow()
    snapshot = json.dumps(original, sort_keys=True)
    _patch_ref2va()
    assert json.dumps(original, sort_keys=True) == snapshot


def test_patch_ref2va_one_ref_reuses_the_existing_load_image() -> None:
    patched = _patch_ref2va(ref_images=["levi.png"])
    load_ids = comfy.find_nodes_by_class(patched, "LoadImage")
    assert len(load_ids) == 1  # reused, never cloned for a single reference
    assert patched[load_ids[0]]["inputs"]["image"] == "levi.png"
    r2v = _ref2va_node(patched)
    assert patched[r2v]["inputs"]["ref_images.ref_image_0"] == [load_ids[0], 0]


def test_patch_ref2va_two_refs_reuse_both_existing_load_images() -> None:
    patched = _patch_ref2va(ref_images=["levi.png", "beast.png"])
    load_ids = comfy.find_nodes_by_class(patched, "LoadImage")
    # The validated JSON ships two LoadImages: both are reused, never cloned.
    assert len(load_ids) == 2
    assert all(int(node_id) < comfy._CLONE_ID_START for node_id in load_ids)
    assert sorted(patched[i]["inputs"]["image"] for i in load_ids) == [
        "beast.png",
        "levi.png",
    ]
    r2v = _ref2va_node(patched)
    wired_0 = patched[r2v]["inputs"]["ref_images.ref_image_0"]
    wired_1 = patched[r2v]["inputs"]["ref_images.ref_image_1"]
    assert wired_0 != wired_1
    assert {tuple(wired_0), tuple(wired_1)} == {(node_id, 0) for node_id in load_ids}


def test_patch_ref2va_three_refs_wire_ref_image_2() -> None:
    patched = _patch_ref2va(ref_images=["a.png", "b.png", "c.png"])
    load_ids = comfy.find_nodes_by_class(patched, "LoadImage")
    assert len(load_ids) == 3
    # Two LoadImages are reused; the third reference clones one with a
    # fresh id beyond the clone range.
    assert any(int(node_id) >= comfy._CLONE_ID_START for node_id in load_ids)
    r2v = _ref2va_node(patched)
    inputs = patched[r2v]["inputs"]
    # Every wired image is one of the three uploaded names.
    wired = [inputs[f"ref_images.ref_image_{i}"] for i in range(3)]
    assert {tuple(link) for link in wired} == {(node_id, 0) for node_id in load_ids}
    assert "ref_images.ref_image_3" not in inputs


def test_patch_ref2va_cleans_stale_ref_keys_from_the_validated_json() -> None:
    # The on-disk JSON ships ref_image_0/1 from the Levi+Beast validation run:
    # patching with a single reference must drop the stale ref_image_1 key.
    patched = _patch_ref2va(ref_images=["levi.png"])
    r2v = _ref2va_node(patched)
    ref_keys = [k for k in patched[r2v]["inputs"] if k.startswith("ref_images.")]
    assert ref_keys == ["ref_images.ref_image_0"]


def test_patch_ref2va_sets_the_prompt_on_the_linked_primitive() -> None:
    patched = _patch_ref2va(prompt="SHOT 1: extreme low angle. Audio: wind.")
    r2v = _ref2va_node(patched)
    prompt_id = comfy._link_target(patched[r2v]["inputs"]["prompt"])
    assert prompt_id is not None
    assert patched[prompt_id]["class_type"] == "PrimitiveStringMultiline"
    assert patched[prompt_id]["inputs"]["value"] == "SHOT 1: extreme low angle. Audio: wind."


def test_patch_ref2va_wires_duration_seed_and_fast_route_switches() -> None:
    patched = _patch_ref2va(
        duration_sec=3.5, seed=42, hq=False, h3_model="singularity"
    )
    duration_ids = comfy.find_nodes_by_title(patched, "Float (Duration)")
    assert len(duration_ids) == 1
    assert patched[duration_ids[0]]["inputs"]["value"] == 3.5
    noise_id = comfy._require_single(patched, "RandomNoise")
    assert patched[noise_id]["inputs"]["noise_seed"] == 42
    # Fast route on the distilled singularity (TurboFusion) preset: the
    # turbo LoRA stays OFF (the baked-in distillation is incompatible with
    # it regardless of ``hq``), latent upscale OFF, factor 1.0. The preset
    # keeps the test disk-state independent.
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert len(turbo) == 1
    assert patched[turbo[0]]["inputs"]["value"] is False
    upscale = comfy.find_nodes_by_title(patched, "Boolean (enable latent upscale)")
    assert len(upscale) == 1
    assert patched[upscale[0]]["inputs"]["value"] is False
    factor = comfy.find_nodes_by_title(patched, "Float (upscale factor)")
    assert len(factor) == 1
    assert patched[factor[0]]["inputs"]["value"] == 1.0


def test_patch_ref2va_hq_disables_turbo_and_enables_the_latent_upscale() -> None:
    patched = _patch_ref2va(hq=True)
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert patched[turbo[0]]["inputs"]["value"] is False
    upscale = comfy.find_nodes_by_title(patched, "Boolean (enable latent upscale)")
    assert patched[upscale[0]]["inputs"]["value"] is True
    factor = comfy.find_nodes_by_title(patched, "Float (upscale factor)")
    assert patched[factor[0]]["inputs"]["value"] == 1.5


def test_patch_ref2va_upscale_decouples_latent_upscale_from_hq() -> None:
    """``upscale=True`` forces the 1.5x refine pass ON even on the fast route
    (on the distilled preset the turbo LoRA stays OFF either way);
    ``upscale=False`` forces it OFF even on the full-quality route (factor
    flattened to 1.0)."""
    fast_up = _patch_ref2va(hq=False, upscale=True, h3_model="singularity")
    turbo = comfy.find_nodes_by_title(fast_up, "Boolean (Turbo mode)")
    assert fast_up[turbo[0]]["inputs"]["value"] is False
    upscale = comfy.find_nodes_by_title(fast_up, "Boolean (enable latent upscale)")
    assert fast_up[upscale[0]]["inputs"]["value"] is True
    factor = comfy.find_nodes_by_title(fast_up, "Float (upscale factor)")
    assert fast_up[factor[0]]["inputs"]["value"] == 1.5
    hq_no = _patch_ref2va(hq=True, upscale=False, h3_model="singularity")
    turbo2 = comfy.find_nodes_by_title(hq_no, "Boolean (Turbo mode)")
    assert hq_no[turbo2[0]]["inputs"]["value"] is False
    upscale2 = comfy.find_nodes_by_title(hq_no, "Boolean (enable latent upscale)")
    assert hq_no[upscale2[0]]["inputs"]["value"] is False
    factor2 = comfy.find_nodes_by_title(hq_no, "Float (upscale factor)")
    assert hq_no[factor2[0]]["inputs"]["value"] == 1.0


def test_patch_ref2va_baked_turbo_checkpoint_keeps_turbo_off_on_fast_route() -> None:
    """The singularity preset IS the TurboFusion8s distillation: patching
    with ``h3_model="singularity"`` pins that checkpoint (independent of
    whatever the on-disk JSON carries) and its baked-in distillation keeps
    the turbo LoRA OFF on the fast route too (``hq=False``)."""
    patched = _patch_ref2va(hq=False, h3_model="singularity")
    unet_ids = comfy.find_nodes_by_class(patched, "UNETLoader")
    assert len(unet_ids) == 1
    assert "TurboFusion8s" in patched[unet_ids[0]]["inputs"]["unet_name"]
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert len(turbo) == 1
    assert patched[turbo[0]]["inputs"]["value"] is False


@pytest.mark.parametrize("marker", ["PRISM", "TuRbOfUsIoN", "FASTH3"])
def test_patch_ref2va_distilled_marker_keeps_turbo_off_case_insensitively(
    marker: str,
) -> None:
    """The guard matches every distilled family case-insensitively: a
    fast-route patch on a UNet whose name carries the marker keeps the
    turbo switch OFF."""
    workflow = _ref2va_workflow()
    unet_id = comfy._require_single(workflow, "UNETLoader")
    workflow[unet_id]["inputs"]["unet_name"] = f"some_{marker}_ckpt.safetensors"
    patched = comfy.patch_minimax_h3_ref2va_workflow(
        workflow,
        ref_images=["levi.png"],
        prompt="SHOT 1: the soldier launches.",
        width=576,
        height=1024,
        duration_sec=2.5,
        seed=7,
        hq=False,
    )
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert patched[turbo[0]]["inputs"]["value"] is False


def test_patch_ref2va_plain_unet_keeps_turbo_on_fast_route() -> None:
    """Guard boundary: a UNet WITHOUT a distilled marker keeps the fast/HQ
    contract — the turbo LoRA is ON on the fast route (``hq=False``)."""
    workflow = _ref2va_workflow()
    unet_id = comfy._require_single(workflow, "UNETLoader")
    workflow[unet_id]["inputs"]["unet_name"] = "minimax_h3_ref2va_base.safetensors"
    patched = comfy.patch_minimax_h3_ref2va_workflow(
        workflow,
        ref_images=["levi.png"],
        prompt="SHOT 1: the soldier launches.",
        width=576,
        height=1024,
        duration_sec=2.5,
        seed=7,
        hq=False,
    )
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert patched[turbo[0]]["inputs"]["value"] is True


# ---------------------------------------------------------------------------
# 2b. h3_model presets (REF2VA_MODELS): disk-independent checkpoint pinning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preset", "unet_name", "steps_full", "steps_lora", "sampler", "scheduler"),
    [
        ("prism", "PRISM_DMAD_PDMD_int8.safetensors", 8, 4, "euler", "beta"),
        (
            "nvfp4",
            "minimax_h3_ref2va_pruned_nvfp4.safetensors",
            20,
            4,
            "res_multistep",
            "simple",
        ),
        (
            "singularity",
            (
                "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_"
                "TurboFusion8s_pruned_int8_convrot.safetensors"
            ),
            8,
            4,
            "euler",
            "beta",
        ),
    ],
)
def test_patch_ref2va_model_presets_pin_checkpoint_sampler_and_steps(
    preset: str,
    unet_name: str,
    steps_full: int,
    steps_lora: int,
    sampler: str,
    scheduler: str,
) -> None:
    """Every preset pins the UNet AND its validated sampler/scheduler/steps,
    so a preset render is independent of whatever the on-disk workflow JSON
    carries. The expected values are the validated production contract,
    hardcoded here on purpose (a tautology against REF2VA_MODELS would not
    catch a drifted constant)."""
    patched = _patch_ref2va(h3_model=preset)
    unet_ids = comfy.find_nodes_by_class(patched, "UNETLoader")
    assert len(unet_ids) == 1
    assert patched[unet_ids[0]]["inputs"]["unet_name"] == unet_name
    sampler_ids = comfy.find_nodes_by_class(patched, "KSamplerSelect")
    assert len(sampler_ids) == 1
    assert patched[sampler_ids[0]]["inputs"]["sampler_name"] == sampler
    scheduler_ids = comfy.find_nodes_by_class(patched, "BasicScheduler")
    assert len(scheduler_ids) == 1
    assert patched[scheduler_ids[0]]["inputs"]["scheduler"] == scheduler
    full_ids = comfy.find_nodes_by_title(patched, "Int (Full)")
    assert len(full_ids) == 1
    assert patched[full_ids[0]]["inputs"]["value"] == steps_full
    lora_ids = comfy.find_nodes_by_title(patched, "Int (Lightning LoRA)")
    assert len(lora_ids) == 1
    assert patched[lora_ids[0]]["inputs"]["value"] == steps_lora


@pytest.mark.parametrize("hq", [False, True])
def test_patch_ref2va_nvfp4_follows_the_hq_turbo_contract(hq: bool) -> None:
    """nvfp4 carries NO distillation marker: it keeps the hq contract —
    4-step turbo LoRA ON on the fast route, OFF on HQ."""
    patched = _patch_ref2va(hq=hq, h3_model="nvfp4")
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert len(turbo) == 1
    assert patched[turbo[0]]["inputs"]["value"] is (not hq)


@pytest.mark.parametrize("preset", ["prism", "singularity"])
@pytest.mark.parametrize("hq", [False, True])
def test_patch_ref2va_distilled_presets_keep_turbo_off_on_both_routes(
    preset: str, hq: bool
) -> None:
    """prism and singularity carry distillation markers: the turbo LoRA
    stays OFF on BOTH routes (baked-in distillation is incompatible with
    the turbo switch regardless of hq)."""
    patched = _patch_ref2va(hq=hq, h3_model=preset)
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert len(turbo) == 1
    assert patched[turbo[0]]["inputs"]["value"] is False


def test_patch_ref2va_rejects_an_unknown_model_preset() -> None:
    with pytest.raises(ValueError, match="unknown h3_model 'flux'"):
        _patch_ref2va(h3_model="flux")


def test_patch_ref2va_workflow_default_keeps_the_disk_checkpoint() -> None:
    """h3_model='workflow' (the default) patches ONLY the wiring: the UNet,
    sampler, scheduler and step primitives stay exactly what the on-disk
    JSON carries — whatever that is (the disk-state independence of the
    suite lives in the preset tests above)."""
    disk = _ref2va_workflow()
    patched = _patch_ref2va()
    for class_type, input_key in (
        ("UNETLoader", "unet_name"),
        ("KSamplerSelect", "sampler_name"),
        ("BasicScheduler", "scheduler"),
    ):
        assert patched[comfy._require_single(patched, class_type)]["inputs"][
            input_key
        ] == disk[comfy._require_single(disk, class_type)]["inputs"][input_key]
    for title in ("Int (Full)", "Int (Lightning LoRA)"):
        node_id = comfy.find_nodes_by_title(patched, title)[0]
        disk_id = comfy.find_nodes_by_title(disk, title)[0]
        assert patched[node_id]["inputs"]["value"] == disk[disk_id]["inputs"]["value"]


def test_patch_ref2va_pins_sizes_to_32_multiples_and_prunes_the_selector() -> None:
    patched = _patch_ref2va(width=500, height=900)
    r2v = _ref2va_node(patched)
    # H3 crashes on any size that is not an exact multiple of 32.
    assert patched[r2v]["inputs"]["width"] == 512
    assert patched[r2v]["inputs"]["height"] == 896
    assert isinstance(patched[r2v]["inputs"]["width"], int)
    assert isinstance(patched[r2v]["inputs"]["height"], int)
    # The refine upscale math (traced from MiniMaxH3LatentUpscaleWithModel)
    # is pinned to the same base size.
    upscale_id = comfy._require_single(patched, "MiniMaxH3LatentUpscaleWithModel")
    width_math = comfy._link_target(patched[upscale_id]["inputs"]["width"])
    height_math = comfy._link_target(patched[upscale_id]["inputs"]["height"])
    assert width_math is not None and height_math is not None
    assert patched[width_math]["class_type"] == "ComfyMathExpression"
    assert patched[height_math]["class_type"] == "ComfyMathExpression"
    assert patched[width_math]["inputs"]["values.a"] == 512
    assert patched[height_math]["inputs"]["values.a"] == 896
    # The ResolutionSelector is bypassed and pruned as an orphan.
    assert comfy.find_nodes_by_class(patched, "ResolutionSelector") == []
    assert "115" not in patched


# ---------------------------------------------------------------------------
# 3. _ref2va_clip_prompt
# ---------------------------------------------------------------------------


def test_ref2va_prompt_converts_picture_tokens_to_angle_brackets() -> None:
    scene = _scene(
        image_prompt="The soldier on cables rockets past Picture 1, picture 2 roars below.",
        motion_prompt="",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["levi", "beast"])
    assert "<Picture 1>" in prompt
    assert "<Picture 2>" in prompt
    assert "Picture 1," not in prompt  # bare token converted


def test_ref2va_prompt_never_double_wraps_existing_angle_brackets() -> None:
    scene = _scene(
        image_prompt="Keep <Picture 1> colossal while Picture 2 swings.",
        motion_prompt="",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["beast", "levi"])
    assert "<Picture 1>" in prompt
    assert "<<Picture" not in prompt
    assert "<Picture 2>" in prompt


def test_ref2va_prompt_combines_image_and_motion_prompts() -> None:
    scene = _scene(
        image_prompt="Stormy daylight over a ruined city.",
        motion_prompt="Camera tracks the soldier keeping him centered.",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["levi"])
    assert "Stormy daylight over a ruined city." in prompt
    assert "Camera tracks the soldier keeping him centered." in prompt
    # The visual part comes before the audio guard.
    assert prompt.index("Stormy daylight") < prompt.index("Audio:")


def test_ref2va_prompt_without_any_prompt_raises() -> None:
    scene = Scene.model_construct(
        **make_scene(image_prompt="", motion_prompt="", sfx_cue="")
    )
    with pytest.raises(ValueError, match="neither motion_prompt nor image_prompt"):
        comfy._ref2va_clip_prompt(scene, ["levi"])


def test_ref2va_prompt_adds_the_relative_scale_note_for_mixed_casts() -> None:
    profiles = {
        "beast": "colossal 17-meter furred giant titan, gaunt pale humanoid face",
        "levi": "young man in his late teens, 1.7 m soldier physique",
    }
    scene = _scene(
        image_prompt="The tiny soldier dives at the giant's arm.",
        motion_prompt="",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["beast", "levi"], character_profiles=profiles)
    assert (
        "Keep <Picture 1> as colossal ~17-meter giant and "
        "<Picture 2> as ~1.6-meter human-scale." in prompt
    )


def test_ref2va_prompt_scale_note_follows_the_picture_order() -> None:
    profiles = {
        "levi": "young man in his late teens, 1.7 m soldier",
        "beast": "towering kaiju titan",
    }
    scene = _scene(image_prompt="Soldier versus kaiju.", motion_prompt="")
    prompt = comfy._ref2va_clip_prompt(scene, ["levi", "beast"], character_profiles=profiles)
    assert (
        "Keep <Picture 2> as colossal ~17-meter giant and "
        "<Picture 1> as ~1.6-meter human-scale." in prompt
    )


def test_ref2va_prompt_no_scale_note_for_uniform_or_single_casts() -> None:
    profiles = {
        "levi": "young soldier",
        "eren": "young soldier",
    }
    scene = _scene(image_prompt="Two soldiers run.", motion_prompt="")
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi", "eren"], character_profiles=profiles
    )
    assert "human-scale" not in prompt
    single = comfy._ref2va_clip_prompt(
        scene, ["levi"], character_profiles={"levi": "colossal titan giant"}
    )
    assert "human-scale" not in single


def test_ref2va_prompt_appends_the_native_audio_guard() -> None:
    scene = _scene(
        image_prompt="The giant roars.",
        motion_prompt="",
        sfx_cue="high-pressure gas burst, blade slashes",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["beast"])
    assert prompt.endswith(
        "no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )
    assert "Audio: high-pressure gas burst, blade slashes," in prompt
    assert "diegetic foley and ambient sound effects only" in prompt


def test_ref2va_prompt_without_sfx_keeps_the_ambient_guard() -> None:
    scene = Scene.model_construct(
        **make_scene(image_prompt="The giant roars.", motion_prompt="", sfx_cue="")
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["beast"])
    # Same no-sfx fallback as the FL2VA _h3_clip_prompt contract.
    assert "subtle realistic ambient sound effects only" in prompt
    assert "no spoken dialogue, no whispers, no voice, no vocalizations, no background music." in prompt


def test_ref2va_prompt_never_duplicates_the_audio_clause() -> None:
    scene = _scene(
        image_prompt="The giant roars. Audio: distant thunder only.",
        motion_prompt="",
        sfx_cue="blade slashes",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["beast"])
    assert prompt.count("Audio:") == 1
    assert "distant thunder only." in prompt


def test_ref2va_prompt_h3_native_uses_the_official_script_format() -> None:
    """h3_native Ref2VA emits the validated SIX-section script (the
    RTX-5090-validated shape): subject_definitions / summary /
    retention_analysis / detailed_description / overall_soundscape /
    non_diegetic_music, blank-line separated. The narration rides inside
    detailed_description with the validated vocal syntax and the
    ``<Picture N>`` slot kept; non_diegetic_music stays N/A (never ghost
    music)."""
    scene = _scene(
        image_prompt="The soldier on cables rockets past Picture 1.",
        motion_prompt="",
        narration_text="I will not fall.",
        sfx_cue="high-pressure gas burst, blade slashes",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi"], dialogue_engine="h3_native", language="en"
    )
    # The six official sections, in order, blank-line separated.
    sections = prompt.split("\n\n")
    assert len(sections) == 6
    assert sections[0].startswith("subject_definitions: ")
    assert sections[1].startswith("summary: ")
    assert sections[2].startswith("retention_analysis: ")
    assert sections[3].startswith("detailed_description: ")
    assert sections[4].startswith("overall_soundscape: ")
    assert sections[5].startswith("non_diegetic_music: ")
    # The <Picture 1> slot, the mechanical <Subject N> definition and the
    # fully_preserved retention contract ride in the script; the validated
    # vocal syntax puts the voice BEFORE the <d> tag (the tag triggers H3's
    # joint lip-sync audio pass).
    assert "<Picture 1>" in prompt
    assert "<Subject 1> is the character from <Picture 1>." in prompt
    assert "fully_preserved" in prompt
    assert (
        "speaking in the reel's narrator voice (S1), says: "
        "<d>[English] I will not fall.</d>." in prompt
    )
    assert "overall_soundscape: high-pressure gas burst, blade slashes" in prompt
    assert "non_diegetic_music: N/A" in prompt
    assert "no spoken dialogue" not in prompt


def test_ref2va_prompt_h3_native_silent_scene_keeps_lips_closed() -> None:
    scene = _scene(
        image_prompt="The giant roars.",
        motion_prompt="",
        narration_text="",
        sfx_cue="high-pressure gas burst",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["beast"], dialogue_engine="h3_native", language="en"
    )
    assert "no one speaks; all characters keep their lips closed." in prompt
    assert "<d>[" not in prompt


def test_ref2va_prompt_h3_native_sends_h3_script_verbatim() -> None:
    script = (
        "integrated_multimodal_description: Wide shot of the gate. "
        "(S1) <d>[Japanese] ochitekure!</d>\n"
        "overall_soundscape: fire roar\n"
        "non_diegetic_music: N/A"
    )
    scene = _scene(h3_script=script, narration_text="ignored in verbatim mode")
    assert (
        comfy._ref2va_clip_prompt(scene, ["levi"], dialogue_engine="h3_native")
        == script
    )


# ---------------------------------------------------------------------------
# 4. render_clips hybrid routing
# ---------------------------------------------------------------------------


def test_render_clips_auto_routes_two_ref_scene_to_ref2va_without_keyframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto backend: a 2-character scene with cast portraits AND a headless
    body sheet renders through Ref2VA directly — NO keyframe required
    (zero Qwen Edit face-fusion). The body sheet is the auto-routing gate:
    without one, auto keeps the keyframe route (see
    test_render_clips_auto_two_ref_without_body_sheet_requires_keyframe)."""
    project, manifest = _cast_project(tmp_path, "auto2", body_sheets=("levi",))
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert results[0].status == "rendered"
    assert "(minimax h3 ref2va)" in results[0].detail
    workflow = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo")) == 1
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo") == []
    assert state["uploads"] == 3  # two portraits + the headless body sheet
    assert (project / "02_clips" / "scene_01.mp4").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["clip_status"] == "rendered"
    assert persisted["scenes"][0]["foley_status"] == "rendered"
    assert persisted["scenes"][0]["foley_path"] == "03_audio/scene_01_foley.wav"
    assert (project / "03_audio" / "scene_01_foley.wav").is_file()


def test_render_clips_auto_two_ref_without_body_sheet_requires_keyframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto routing gate on the clip route: a 2-character scene with the full
    cast portraits but NO headless body sheet does NOT earn the Ref2VA
    bypass — with no keyframe on disk the scene is skipped as 'render images
    first' instead of animating the portraits directly. Only the explicit
    ``minimax_h3_ref2va`` backend bypasses keyframes on portraits alone."""
    project, manifest = _cast_project(tmp_path, "auto2_nobody")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert results[0].status == "skipped"
    assert "render images first" in results[0].detail
    assert state["workflows"] == []  # no Ref2VA workflow was ever submitted


def test_render_clips_auto_one_ref_with_keyframe_keeps_fl2va(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto backend: a single-character scene with a keyframe keeps the FL2VA
    route (Ref2VA needs >=2 references to earn its keep in auto mode)."""
    project, manifest = _cast_project(
        tmp_path, "auto1", refs=("levi",), keyframe=True
    )
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert results[0].status == "rendered"
    assert "(minimax h3)" in results[0].detail
    assert "(minimax h3 ref2va)" not in results[0].detail
    workflow = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")) == 2
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []
    assert state["uploads"] == 1  # the keyframe, not the portrait


def test_render_clips_explicit_ref2va_renders_one_ref_from_portraits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit backend: Ref2VA renders even a single-reference scene straight
    from the 00_refs portraits — no keyframe on disk."""
    project, manifest = _cast_project(
        tmp_path, "explicit1", refs=("levi",), keyframe=False
    )
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
    )
    assert results[0].status == "rendered"
    assert "(minimax h3 ref2va)" in results[0].detail
    workflow = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo")) == 1
    assert state["uploads"] == 1


def test_render_clips_scene_h3_model_overrides_the_run_wide_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene pinned to a preset renders THAT checkpoint even when the
    run-wide h3_model says otherwise; an 'auto' scene inherits the run-wide
    choice (the Scene default)."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    # Scene-level override: prism wins over the run-wide nvfp4.
    project, manifest = _cast_project(tmp_path, "scene-override", refs=("levi",))
    manifest.scenes[0].h3_model = "prism"
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
        h3_model="nvfp4",
    )
    workflow = state["workflows"][0]
    unet = workflow[comfy._require_single(workflow, "UNETLoader")]["inputs"]["unet_name"]
    assert unet == comfy.REF2VA_MODELS["prism"].unet_name

    # Control: an 'auto' scene (the default) inherits the run-wide preset.
    project2, manifest2 = _cast_project(tmp_path, "auto-inherit", refs=("levi",))
    assert manifest2.scenes[0].h3_model == "auto"
    client2, state2 = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project2,
        manifest2,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client2,
        scene=1,
        video_backend="minimax_h3_ref2va",
        h3_model="nvfp4",
    )
    workflow2 = state2["workflows"][0]
    unet2 = workflow2[comfy._require_single(workflow2, "UNETLoader")]["inputs"]["unet_name"]
    assert unet2 == comfy.REF2VA_MODELS["nvfp4"].unet_name


def test_render_clips_explicit_ref2va_without_refs_falls_back_to_fl2va(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit backend without character_refs (or with a missing portrait)
    degrades to the FL2VA keyframe route instead of failing."""
    project, manifest = _cast_project(
        tmp_path, "explicit_fb", refs=("levi",), keyframe=True, character_refs=[]
    )
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
    )
    assert results[0].status == "rendered"
    assert "(minimax h3)" in results[0].detail
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []


def test_render_clips_auto_two_refs_but_missing_portrait_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto Ref2VA routing requires EVERY referenced portrait on disk: a
    missing one drops the scene to the keyframe route (skipped without one)."""
    project, manifest = _cast_project(
        tmp_path, "partial", refs=("levi", "beast"), portraits=("levi",)
    )
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert results[0].status == "skipped"
    assert "no keyframe" in results[0].detail
    assert state["workflows"] == []


# ---------------------------------------------------------------------------
# Cinema v5: headless body sheets ride the extra Ref2VA slot
# ---------------------------------------------------------------------------


def test_ref2va_body_sheet_discovery(tmp_path: Path) -> None:
    """``_ref2va_body_sheet`` finds ``00_refs/<slug>_body.*`` with an allowed
    suffix, never treats a ``*_real`` stem as a sheet, and stays None when no
    sheet exists."""
    project = tmp_path / "proj"
    (project / "00_refs").mkdir(parents=True)
    assert comfy._ref2va_body_sheet(project, ["levi"]) is None
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    assert (
        comfy._ref2va_body_sheet(project, ["levi"])
        == project / "00_refs" / "levi_body.png"
    )
    # A *_real stem is never a body sheet (the stem guard).
    other = tmp_path / "other"
    (other / "00_refs").mkdir(parents=True)
    (other / "00_refs" / "levi_body_real.png").write_bytes(png_bytes())
    assert comfy._ref2va_body_sheet(other, ["levi"]) is None
    # Suffixes outside the allow-list never match.
    weird = tmp_path / "weird"
    (weird / "00_refs").mkdir(parents=True)
    (weird / "00_refs" / "levi_body.gif").write_bytes(b"GIF89a")
    assert comfy._ref2va_body_sheet(weird, ["levi"]) is None


def test_ref2va_body_sheets_finds_every_sheet_in_slug_order(tmp_path: Path) -> None:
    """``_ref2va_body_sheets`` returns EVERY ``00_refs/<slug>_body.*`` sheet
    as ``(slug, path)`` pairs in slug order (the multi-sheet evolution of
    ``_ref2va_body_sheet``): ``*_real`` stems and non-allow-list suffixes are
    never sheets, and a missing refs directory is an empty list."""
    project = tmp_path / "proj"
    (project / "00_refs").mkdir(parents=True)
    assert comfy._ref2va_body_sheets(project, ["levi", "beast"]) == []
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    (project / "00_refs" / "beast_body.webp").write_bytes(png_bytes())
    # Casting safety guards carry over from the single-sheet finder.
    (project / "00_refs" / "levi_body_real.png").write_bytes(png_bytes())
    (project / "00_refs" / "beast_body.gif").write_bytes(b"GIF89a")
    assert comfy._ref2va_body_sheets(project, ["levi", "beast"]) == [
        ("levi", project / "00_refs" / "levi_body.png"),
        ("beast", project / "00_refs" / "beast_body.webp"),
    ]
    # Slug order wins over filename order: beast first when listed first.
    assert [slug for slug, _ in comfy._ref2va_body_sheets(project, ["beast", "levi"])] == [
        "beast",
        "levi",
    ]


def test_ref2va_scene_refs_h3_native_auto_needs_only_one_portrait(
    tmp_path: Path,
) -> None:
    """h3_native auto-routing drops the body-sheet gate and the >=2 cast bar:
    a SINGLE-cast scene with its portrait on disk earns the Ref2VA route
    (the keyframe path would just re-fuse the face), while the tts auto
    route keeps the >=2 refs + body-sheet gate untouched."""
    project, manifest = _cast_project(
        tmp_path, "native1", refs=("levi",), character_refs=["levi"]
    )
    scene = manifest.scenes[0]
    # h3_native auto: 1 portrait, NO body sheet -> eligible.
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="auto", dialogue_engine="h3_native"
    ) == [project / "00_refs" / "levi_real.png"]
    # tts auto: same project -> NOT eligible (body-sheet gate).
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="auto", dialogue_engine="tts"
    ) is None
    # A missing portrait still disqualifies h3_native auto (no half-casting).
    (project / "00_refs" / "levi_real.png").unlink()
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="auto", dialogue_engine="h3_native"
    ) is None


def test_ref2va_scene_refs_h3_native_auto_two_refs_without_body_sheet(
    tmp_path: Path,
) -> None:
    """h3_native auto with a TWO-cast scene and no body sheet routes Ref2VA
    (the tts gate would return None); explicit ``minimax_h3_ref2va`` is
    unaffected by the dialogue engine."""
    project, manifest = _cast_project(tmp_path, "native2")
    scene = manifest.scenes[0]
    portraits = [
        project / "00_refs" / "levi_real.png",
        project / "00_refs" / "beast_real.png",
    ]
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="auto", dialogue_engine="h3_native"
    ) == portraits
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="auto", dialogue_engine="tts"
    ) is None  # tts auto still demands the body sheet
    assert comfy._ref2va_scene_refs(
        project, scene, video_backend="minimax_h3_ref2va", dialogue_engine="tts"
    ) == portraits  # explicit backend: engine irrelevant


def test_ref2va_h3_native_script_lists_every_shot_in_retention() -> None:
    """Multi-shot retention: the mechanical script lists EVERY ``[Shot N]``
    marker the detailed description actually carries (deduped, in order) in
    each subject's retention line — not a hardcoded ``[Shot 1]``. A
    single-shot block still reads 'appears in [Shot 1]'."""
    scene = _scene(
        image_prompt=(
            "[Shot 1] At 00:00.000, Picture 1 charges. "
            "[Shot 2] At 00:03.500, Picture 1 slashes. "
            "[Shot 3] At 00:07.000, Picture 1 lands the hit."
        ),
        motion_prompt="",
        narration_text="",
        sfx_cue="blade slashes",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi"], dialogue_engine="h3_native", language="en"
    )
    retention = prompt.split("\n\n")[2]
    assert retention.startswith("retention_analysis: ")
    assert "appears in [Shot 1], [Shot 2], [Shot 3]" in retention
    # A marker-free visual keeps the mechanical single-shot default.
    single = _scene(
        image_prompt="Picture 1 stands in the rain.",
        motion_prompt="",
        narration_text="",
    )
    single_prompt = comfy._ref2va_clip_prompt(
        single, ["levi"], dialogue_engine="h3_native", language="en"
    )
    assert "appears in [Shot 1]" in single_prompt.split("\n\n")[2]


def test_ref2va_h3_native_script_summary_is_photorealistic() -> None:
    """S4 anti-2D-leak: the mechanical summary never says "anime" — the
    words H3 reads pull 2D styling into supposedly live-action footage, so
    the summary anchors photorealistic 35mm cinema with real human actors."""
    scene = _scene(
        image_prompt="Picture 1 stands in the rain.",
        motion_prompt="",
        narration_text="",
        sfx_cue="",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi"], dialogue_engine="h3_native", language="en"
    )
    summary = prompt.split("\n\n")[1]
    assert summary.startswith("summary: ")
    assert "photorealistic 35mm live-action" in summary
    assert "dark-fantasy cinema footage, real human actors" in summary
    assert "anime" not in summary.lower()
    # The old 2D-leak phrase is gone from the whole mechanical script.
    assert "live-action anime sequence" not in prompt


def test_ref2va_clip_prompt_multi_body_sheet_phrasing() -> None:
    """Two or more body sheets take the PLURAL phrasing (every sheet's
    wardrobe is copied, no sheet's head is used); one sheet keeps the exact
    historical singular clause."""
    scene = _scene(
        image_prompt="Picture 1 duels Picture 2 in the rain.",
        motion_prompt="",
        narration_text="",
    )
    multi = comfy._ref2va_clip_prompt(
        scene, ["levi", "beast"], {}, body_sheet_pictures=(3, 4)
    )
    assert "<Picture 3> and <Picture 4>" in multi
    assert "HEADLESS full-body costume sheets" in multi
    assert "never use the sheets' heads or faces" in multi
    single = comfy._ref2va_clip_prompt(
        scene, ["levi", "beast"], {}, body_sheet_pictures=(3,)
    )
    assert "HEADLESS full-body costume sheet:" in single
    assert "never use the sheet's head or face" in single


def test_render_clips_auto_h3_native_one_ref_no_body_sheet_routes_ref2va(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end auto routing with ``dialogue_engine="h3_native"``: a
    single-cast scene with its portrait on disk and NO body sheet animates
    through Ref2VA (no keyframe) — the tts route would skip it."""
    project, manifest = _cast_project(
        tmp_path, "native_e2e", refs=("levi",), character_refs=["levi"]
    )
    manifest.dialogue_engine = "h3_native"
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert results[0].status == "rendered"
    assert "(minimax h3 ref2va)" in results[0].detail
    assert state["uploads"] == 1  # the portrait alone: no body sheet on disk
    workflow = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo")) == 1


def test_find_character_image_never_picks_body_sheets(tmp_path: Path) -> None:
    """Casting safety: ``_find_character_image`` probes exact filenames only,
    so a body sheet on disk never contaminates the cast portrait resolution."""
    project = tmp_path / "proj"
    (project / "00_refs").mkdir(parents=True)
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    assert comfy._find_character_image(project, "levi") is None
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    assert (
        comfy._find_character_image(project, "levi")
        == project / "00_refs" / "levi_real.png"
    )


def test_render_clips_ref2va_body_sheet_rides_extra_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A headless body sheet on disk rides the LAST <Picture N> slot (under
    the 9-reference budget): the prompt copies its wardrobe/materials/silhouette
    and forbids its head — the cast portraits keep owning the faces."""
    project, manifest = _cast_project(tmp_path, "body1", refs=("levi", "beast"))
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
    )
    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # two portraits + the body sheet
    sent = json.dumps(state["workflows"][0])
    assert "HEADLESS full-body costume sheet" in sent
    assert "<Picture 3>" in sent
    assert "never use the sheet's head or face" in sent


def test_render_clips_ref2va_body_sheet_rides_with_three_portraits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 9-reference Ref2VA budget (was 3): even the maximum schema cast of
    three portraits leaves room for the headless body sheet, so it rides the
    LAST <Picture N> slot instead of being dropped."""
    project, manifest = _cast_project(
        tmp_path, "body3", refs=("levi", "beast", "zeke")
    )
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
    )
    assert results[0].status == "rendered"
    assert state["uploads"] == 4  # three portraits + the body sheet
    sent = json.dumps(state["workflows"][0])
    assert "HEADLESS full-body costume sheet" in sent
    assert "<Picture 4>" in sent
    assert "never use the sheet's head or face" in sent


def test_render_clips_wan_backend_ignores_both_h3_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _cast_project(tmp_path, "wan", keyframe=True)
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="wan",
    )
    assert results[0].status == "rendered"
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "WanImageToVideo")
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo") == []


def test_render_clips_rejects_an_unknown_backend(tmp_path: Path) -> None:
    project, manifest = _cast_project(tmp_path, "bad")
    with pytest.raises(ValueError, match="minimax_h3_ref2va"):
        comfy.render_clips(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))),
            video_backend="sora",
        )


def test_render_clips_explicit_ref2va_without_workflow_warns_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _cast_project(tmp_path, "nojson", keyframe=True)
    monkeypatch.setattr(comfy, "minimax_h3_ref2va_workflow_path", lambda: None)
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    with pytest.warns(UserWarning, match="minimax_h3_ref2va"):
        results = comfy.render_clips(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            client=client,
            scene=1,
            video_backend="minimax_h3_ref2va",
        )
    assert results[0].status == "rendered"
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ReferenceToVideo") == []


# ---------------------------------------------------------------------------
# 5. CLI + MCP wiring
# ---------------------------------------------------------------------------


def test_render_and_build_help_advertise_the_ref2va_backend() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        # Render wider than CliRunner's 80-column default: the help table
        # folds the backend choice list to the terminal width, so at 80
        # columns a new option can push 'minimax_h3_ref2va' across a
        # wrap/truncation boundary even though the option fully advertises
        # it. The assertion is about the help text, not the layout.
        result = runner.invoke(cli.app, [command, "--help"], env={"COLUMNS": "120"})
        assert result.exit_code == 0
        assert "--backend" in result.output
        assert "minimax_h3_ref2va" in result.output


def test_render_and_build_help_advertise_h3_model() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        result = runner.invoke(cli.app, [command, "--help"], env={"COLUMNS": "120"})
        assert result.exit_code == 0
        assert "--h3-model" in result.output


def test_render_and_build_help_advertise_candidates_all() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        result = runner.invoke(cli.app, [command, "--help"], env={"COLUMNS": "120"})
        assert result.exit_code == 0
        assert "--candidates-all" in result.output


def test_render_cli_passes_h3_model_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "projects" / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli.vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **kw: captured.append(kw) or []
    )
    cli.render(project, stage="clips", no_unload=True, no_qa=True, h3_model="prism")
    assert len(captured) == 1
    assert captured[0]["h3_model"] == "prism"


def test_render_cli_passes_candidates_scope_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--candidates-all maps to candidates_scope="all"; the default
    (flag off) keeps the "bookends" heuristic."""
    project = tmp_path / "projects" / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli.vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **kw: captured.append(kw) or []
    )
    cli.render(project, stage="clips", no_unload=True, no_qa=True)
    cli.render(project, stage="clips", no_unload=True, no_qa=True, candidates_all=True)
    assert [c["candidates_scope"] for c in captured] == ["bookends", "all"]


def test_build_cli_forwards_h3_model_to_the_clips_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    render_calls: list[dict[str, Any]] = []

    def fake_render(*args: Any, **kwargs: Any) -> None:
        render_calls.append(kwargs)
        calls.append("render")

    monkeypatch.setattr(cli, "render", fake_render)
    cli.build(project, stage_all=False, no_unload=False, h3_model="nvfp4")
    # The clips-stage render call carries the preset (the images stage does
    # not need it).
    assert any(c.get("h3_model") == "nvfp4" for c in render_calls)


def test_build_cli_forwards_candidates_all_to_the_clips_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    render_calls: list[dict[str, Any]] = []

    def fake_render(*args: Any, **kwargs: Any) -> None:
        render_calls.append(kwargs)
        calls.append("render")

    monkeypatch.setattr(cli, "render", fake_render)
    cli.build(project, stage_all=False, no_unload=False, candidates_all=True)
    # The clips-stage render call carries the all-scenes scope.
    assert any(c.get("candidates_all") is True for c in render_calls)


def _patch_build_steps(
    monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setattr(cli, "render", lambda *a, **kw: calls.append("render"))
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append("assemble"))
    monkeypatch.setattr(cli, "_music_pending", lambda project_dir, *, stage_all: False)


def test_build_skips_foley_when_ref2va_backend_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ref2VA clips carry the native stereo audio too: build --backend
    minimax_h3_ref2va must NOT run the MMAudio foley pass."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False, backend="minimax_h3_ref2va")
    assert calls == ["render", "tts", "render", "subtitles", "assemble"]


def test_build_auto_skips_foley_when_only_ref2va_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auto backend with ONLY the Ref2VA workflow installed still owns the
    clips' native audio: the foley pass stays skipped."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(comfy, "minimax_h3_workflow_path", lambda: None)
    monkeypatch.setattr(
        comfy,
        "minimax_h3_ref2va_workflow_path",
        lambda: Path("workflows/minimax_h3_ref2va_api.json"),
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False)
    assert calls == ["render", "tts", "render", "subtitles", "assemble"]


def test_mcp_render_episode_passes_ref2va_backend_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_render_clips(*args: Any, **kwargs: Any) -> list:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(comfy, "render_clips", fake_render_clips)
    mcp_server.render_episode(
        "ep1",
        stage="clips",
        video_backend="minimax_h3_ref2va",
        no_unload=True,
        auto_qa=False,
    )
    assert captured["video_backend"] == "minimax_h3_ref2va"


def test_mcp_render_episode_rejects_a_backend_outside_the_four(
    tmp_path: Path,
) -> None:
    projects = tmp_path / "projects"
    (projects / "ep1").mkdir(parents=True)
    (projects / "ep1" / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="minimax_h3_ref2va"):
        mcp_server.render_episode(
            "ep1", stage="clips", video_backend="runway", no_unload=True
        )


def test_mcp_render_episode_passes_h3_model_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_render_clips(*args: Any, **kwargs: Any) -> list:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(comfy, "render_clips", fake_render_clips)
    mcp_server.render_episode(
        "ep1",
        stage="clips",
        h3_model="singularity",
        no_unload=True,
        auto_qa=False,
    )
    assert captured["h3_model"] == "singularity"


def test_mcp_render_episode_passes_candidates_scope_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_render_clips(*args: Any, **kwargs: Any) -> list:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(comfy, "render_clips", fake_render_clips)
    mcp_server.render_episode(
        "ep1",
        stage="clips",
        candidates=3,
        candidates_scope="all",
        no_unload=True,
        auto_qa=False,
    )
    assert captured["candidates_scope"] == "all"
    assert captured["candidates"] == 3


def test_mcp_render_episode_rejects_an_unknown_h3_model(
    tmp_path: Path,
) -> None:
    projects = tmp_path / "projects"
    (projects / "ep1").mkdir(parents=True)
    (projects / "ep1" / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="h3_model must be one of"):
        mcp_server.render_episode(
            "ep1", stage="clips", h3_model="flux", no_unload=True
        )


def test_mcp_build_episode_forwards_h3_model_to_the_clips_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_render_episode(*args: Any, **kwargs: Any) -> dict:
        captured.update(kwargs)
        return {"clips": []}

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(mcp_server, "render_episode", fake_render_episode)
    monkeypatch.setattr(mcp_server, "generate_foley", lambda *a, **kw: {"foley": []})
    monkeypatch.setattr(mcp_server, "generate_music", lambda *a, **kw: "music")
    monkeypatch.setattr(mcp_server, "generate_subtitles", lambda *a, **kw: "subs")
    monkeypatch.setattr(mcp_server, "assemble_episode", lambda *a, **kw: "draft")
    monkeypatch.setattr(
        mcp_server, "_music_pending", lambda project_dir, *, stage_all: False
    )
    mcp_server.build_episode("ep1", no_unload=True, h3_model="nvfp4")
    # The clips-stage render_episode call carries the preset (the images
    # stage call does not).
    assert captured["h3_model"] == "nvfp4"


def test_mcp_build_episode_forwards_candidates_scope_to_the_clips_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_render_episode(*args: Any, **kwargs: Any) -> dict:
        captured.update(kwargs)
        return {"clips": []}

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(mcp_server, "render_episode", fake_render_episode)
    monkeypatch.setattr(mcp_server, "generate_foley", lambda *a, **kw: {"foley": []})
    monkeypatch.setattr(mcp_server, "generate_music", lambda *a, **kw: "music")
    monkeypatch.setattr(mcp_server, "generate_subtitles", lambda *a, **kw: "subs")
    monkeypatch.setattr(mcp_server, "assemble_episode", lambda *a, **kw: "draft")
    monkeypatch.setattr(
        mcp_server, "_music_pending", lambda project_dir, *, stage_all: False
    )
    mcp_server.build_episode(
        "ep1", no_unload=True, candidates=2, candidates_scope="all"
    )
    # The clips-stage render_episode call carries the scope (the images
    # stage call does not).
    assert captured["candidates_scope"] == "all"
    assert captured["candidates"] == 2


def test_mcp_build_episode_rejects_an_unknown_h3_model(
    tmp_path: Path,
) -> None:
    projects = tmp_path / "projects"
    (projects / "ep1").mkdir(parents=True)
    (projects / "ep1" / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="h3_model must be one of"):
        mcp_server.build_episode("ep1", h3_model="flux")


def test_mcp_build_episode_rejects_a_bad_candidates_scope(
    tmp_path: Path,
) -> None:
    projects = tmp_path / "projects"
    (projects / "ep1").mkdir(parents=True)
    (projects / "ep1" / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1")), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="candidates_scope must be one of"):
        mcp_server.build_episode("ep1", candidates_scope="everybody")


# ---------------------------------------------------------------------------
# 6. Director prompt: 2-character combat unlock
# ---------------------------------------------------------------------------


def test_gemini_prompt_unlocks_two_character_combat_sharing() -> None:
    prompt = gemini_director.GEMINI_SYSTEM_PROMPT
    # The old absolute ban on shared giant/human character_refs is gone...
    assert "NEVER share one" not in prompt
    # ...replaced by the Ref2VA combat allowance with scale + shot framing.
    assert "Ref2VA" in prompt
    assert "SHOT 1" in prompt
    assert "<Picture" in prompt


def test_gemini_prompt_keeps_single_subject_isolation_for_closeups() -> None:
    prompt = gemini_director.GEMINI_SYSTEM_PROMPT
    assert "SINGLE-SUBJECT ISOLATION" in prompt
    assert "face_portrait" in prompt

# ---------------------------------------------------------------------------
# 7. h3_script augmentation for mechanically-resolved extra refs
#    (adult_gon_vs_meruem v5: body sheets/env plates rode as pictures with
#    NO <Subject N> definition, so H3 invented their identity)
# ---------------------------------------------------------------------------


_AUGMENT_SCRIPT = (
    "subject_definitions: <Subject 1> is the character from <Picture 1>.\n"
    "\n"
    "summary: One fighter in the arena.\n"
    "\n"
    "retention_analysis: <Subject 1>: fully_preserved - face and wardrobe.\n"
    "\n"
    "detailed_description: [Shot 1] At 00:00.000, wide shot of the arena.\n"
    "\n"
    "overall_soundscape: wind\n"
    "\n"
    "non_diegetic_music: N/A"
)


def _section(script: str, label: str) -> str:
    return next(line for line in script.split("\n") if line.startswith(f"{label}:"))


def test_augment_h3_script_appends_body_sheet_and_env_subjects() -> None:
    """The body-sheet and environment-anchor subjects are appended to the
    LAST content line of their sections (the single-line space-joined shape
    _ref2va_h3_native_script produces); the Director's own cast subject and
    every other section stay verbatim."""
    augmented = comfy._augment_h3_script_with_extra_refs(
        _AUGMENT_SCRIPT, body_sheet_pictures=(2,), env_picture=3
    )
    subject_line = _section(augmented, "subject_definitions")
    retention_line = _section(augmented, "retention_analysis")
    assert "<Subject 1> is the character from <Picture 1>." in subject_line
    assert (
        "<Subject 2> is a headless full-body costume sheet from <Picture 2>: "
        "copy its wardrobe, materials and silhouette exactly; never use its "
        "head or face." in subject_line
    )
    assert (
        "<Subject 3> is the environment anchor from <Picture 3>: exact "
        "location, sky, lighting, ground and color palette." in subject_line
    )
    assert (
        "<Subject 2>: fully_preserved - wardrobe, materials and silhouette "
        "only; its head and face are never used." in retention_line
    )
    assert (
        "<Subject 3>: fully_preserved - exact location, sky, lighting, ground "
        "and color palette." in retention_line
    )
    # Everything else rides verbatim.
    assert "summary: One fighter in the arena." in augmented
    assert "detailed_description: [Shot 1] At 00:00.000, wide shot of the arena." in augmented
    assert "overall_soundscape: wind" in augmented
    assert "non_diegetic_music: N/A" in augmented


def test_augment_h3_script_never_duplicates_mentioned_slots() -> None:
    """A slot the Director already mentions keeps its own wording: no second
    definition, no second retention line. Unmentioned slots still get theirs."""
    script = _AUGMENT_SCRIPT.replace(
        "<Subject 1> is the character from <Picture 1>.",
        "<Subject 1> is the character from <Picture 1>. "
        "<Subject 2> is a headless full-body costume sheet from <Picture 2>: "
        "copy its wardrobe, materials and silhouette exactly; never use its "
        "head or face.",
    )
    # The only requested body sheet is the mentioned one: nothing appended.
    assert (
        comfy._augment_h3_script_with_extra_refs(
            script, body_sheet_pictures=(2,), env_picture=None
        )
        == script
    )
    # A second, unmentioned sheet (picture 4) is appended exactly once.
    augmented = comfy._augment_h3_script_with_extra_refs(
        script, body_sheet_pictures=(2, 4), env_picture=None
    )
    assert augmented.count("<Subject 4>") == 2  # subject + retention lines
    assert (
        augmented.count("headless full-body costume sheet from <Picture 4>") == 1
    )
    # The mentioned picture 2 keeps its own single definition.
    assert augmented.count("<Picture 2>") == script.count("<Picture 2>")


def test_augment_h3_script_without_section_labels_passes_through() -> None:
    """Scripts without BOTH Ref2VA section labels (the non-Ref2VA h3_script
    shape) pass through untouched, extra refs or not."""
    verbatim = (
        "integrated_multimodal_description: Wide shot of the gate. "
        "(S1) <d>[Japanese] ochitekure!</d>\n"
        "overall_soundscape: fire roar\n"
        "non_diegetic_music: N/A"
    )
    assert (
        comfy._augment_h3_script_with_extra_refs(
            verbatim, body_sheet_pictures=(2,), env_picture=3
        )
        == verbatim
    )
    # Half a contract is still no contract: subject_definitions alone is not
    # enough (the retention line has nowhere validated to land).
    half = "subject_definitions: <Subject 1> is the character from <Picture 1>."
    assert (
        comfy._augment_h3_script_with_extra_refs(half, env_picture=2) == half
    )


def test_ref2va_prompt_h3_native_augments_verbatim_script_with_extra_refs() -> None:
    """Integration: a filled h3_script rides the verbatim h3_native path, but
    the mechanically-resolved body sheet and environment plate still get
    their <Subject N> definitions and retention lines."""
    scene = _scene(h3_script=_AUGMENT_SCRIPT, narration_text="ignored in verbatim mode")
    prompt = comfy._ref2va_clip_prompt(
        scene,
        ["levi"],
        dialogue_engine="h3_native",
        body_sheet_pictures=(2,),
        env_picture=3,
    )
    assert (
        "<Subject 2> is a headless full-body costume sheet from <Picture 2>"
        in prompt
    )
    assert "<Subject 3> is the environment anchor from <Picture 3>" in prompt
    assert prompt.count("fully_preserved") >= 3  # cast + body sheet + env anchor
    # The Director's own cast subject and shots stay verbatim.
    assert "<Subject 1> is the character from <Picture 1>." in prompt
    assert "[Shot 1] At 00:00.000, wide shot of the arena." in prompt


# ---------------------------------------------------------------------------
# Bloque A: staged Ref2VA, sigma shift, kinetic pacing
# ---------------------------------------------------------------------------


def test_shift_h3_slot_refs_moves_subjects_and_pictures_together() -> None:
    """Both slot families shift by the same offset: the Subject<->Picture
    numbering invariant survives the staged-route slot-1 reservation."""
    text = "<Subject 1> is from <Picture 1>; <Subject 2> from <Picture 2>."
    shifted = comfy._shift_h3_slot_refs(text, 1)
    assert shifted == "<Subject 2> is from <Picture 2>; <Subject 3> from <Picture 3>."
    # Offset 0 is a no-op (and never rewrites anything).
    assert comfy._shift_h3_slot_refs(text, 0) == text


def test_scene_has_dialogue_detects_narration_and_h3_tags() -> None:
    """The pacing guard fires on either narration text or an h3_script <d>
    tag — both carry spoken content that must keep its full length."""
    assert comfy._scene_has_dialogue(_scene(narration_text="Run."))
    assert comfy._scene_has_dialogue(
        _scene(h3_script='... says: <d>[Japanese]-hashire!</d> ...')
    )
    assert not comfy._scene_has_dialogue(_scene())
    assert not comfy._scene_has_dialogue(_scene(narration_text="   "))


def test_effective_clip_duration_pacing_only_for_dialogue_free_scenes(
    tmp_path: Path,
) -> None:
    """action_pace_ratio compresses dialogue-free scenes and NEVER spoken
    ones; 1.0 (the default) keeps the historical duration untouched."""
    quiet = _scene(scene_id=1, duration_sec=4.0, action_pace_ratio=0.6)
    spoken = _scene(scene_id=2, duration_sec=4.0, action_pace_ratio=0.6,
                    narration_text="Stand and fight.")
    tagged = _scene(scene_id=3, duration_sec=4.0, action_pace_ratio=0.6,
                    h3_script="... <d>[Japanese] Ugh!</d> ...")
    neutral = _scene(scene_id=4, duration_sec=4.0)  # default 1.0
    assert comfy._effective_clip_duration(tmp_path, quiet) == pytest.approx(2.4)
    assert comfy._effective_clip_duration(tmp_path, spoken) == pytest.approx(4.0)
    assert comfy._effective_clip_duration(tmp_path, tagged) == pytest.approx(4.0)
    assert comfy._effective_clip_duration(tmp_path, neutral) == pytest.approx(4.0)


def test_schema_accepts_staged_ref2va_and_validates_pace_ratio() -> None:
    """The Scene contract carries the new route literal and the bounded
    pacing ratio; out-of-range values are rejected by Pydantic."""
    scene = Scene.model_validate(make_scene(clip_route="staged_ref2va"))
    assert scene.clip_route == "staged_ref2va"
    assert scene.action_pace_ratio == 1.0  # default keeps history untouched
    bounded = Scene.model_validate(make_scene(action_pace_ratio=0.55))
    assert bounded.action_pace_ratio == 0.55
    for bad in (0.54, 1.01, 0.0, -1.0):
        with pytest.raises(ValueError):
            Scene.model_validate(make_scene(action_pace_ratio=bad))


def test_patch_ref2va_sigma_shift_injects_one_node_and_rewires_consumers() -> None:
    """Providing either shift value injects ONE MiniMaxH3SigmaShift fed by
    the switch node, and the terminal model consumers (the validated graph's
    BasicScheduler + BasicGuider) now read the shift. Upstream nodes keep
    their original inputs: MiniMaxH3ContextWindows reads a DIFFERENT switch
    feeding the source, and rewiring it closed a dependency cycle
    (mahoraga_vs_sukuna_h3: 1000 -> 152 -> 151 -> 1000)."""
    patched = _patch_ref2va(sigma_shift_video=8.0, sigma_shift_audio=4.0)
    original = _ref2va_workflow()
    sigma_ids = comfy.find_nodes_by_class(patched, "MiniMaxH3SigmaShift")
    assert len(sigma_ids) == 1
    sigma_id = sigma_ids[0]
    switch_ids = set(comfy.find_nodes_by_class(patched, "ComfySwitchNode"))
    assert patched[sigma_id]["inputs"]["model"][0] in switch_ids
    assert patched[sigma_id]["inputs"]["shift_video"] == 8.0
    assert patched[sigma_id]["inputs"]["shift_audio"] == 4.0
    # The terminal sampling pair reads the injected shift node ...
    for class_type in ("BasicScheduler", "BasicGuider"):
        (consumer_id,) = comfy.find_nodes_by_class(patched, class_type)
        assert patched[consumer_id]["inputs"]["model"] == [sigma_id, 0]
    # ... while MiniMaxH3ContextWindows keeps the input it was validated with.
    (context_id,) = comfy.find_nodes_by_class(patched, "MiniMaxH3ContextWindows")
    assert patched[context_id]["inputs"]["model"] == original[context_id]["inputs"]["model"]


def test_patch_ref2va_sigma_shift_partial_value_falls_back_to_template_defaults() -> None:
    """One provided value is enough to inject; the other falls back to the
    continuum template defaults (video 12.0, audio 3.0)."""
    video_only = _patch_ref2va(sigma_shift_video=6.0)
    sigma = comfy.find_nodes_by_class(video_only, "MiniMaxH3SigmaShift")
    assert len(sigma) == 1
    assert video_only[sigma[0]]["inputs"]["shift_video"] == 6.0
    assert video_only[sigma[0]]["inputs"]["shift_audio"] == 3.0
    audio_only = _patch_ref2va(sigma_shift_audio=2.5)
    sigma = comfy.find_nodes_by_class(audio_only, "MiniMaxH3SigmaShift")
    assert len(sigma) == 1
    assert audio_only[sigma[0]]["inputs"]["shift_video"] == 12.0
    assert audio_only[sigma[0]]["inputs"]["shift_audio"] == 2.5


def test_patch_ref2va_no_sigma_node_without_shift_params() -> None:
    """Omitting BOTH shift flags leaves the validated workflow untouched:
    no MiniMaxH3SigmaShift is ever injected by default."""
    patched = _patch_ref2va()
    assert comfy.find_nodes_by_class(patched, "MiniMaxH3SigmaShift") == []


def test_patch_ref2va_sigma_shift_rejects_negative_values() -> None:
    for kwargs in ({"sigma_shift_video": -1.0}, {"sigma_shift_audio": -0.5}):
        with pytest.raises(ValueError, match="non-negative"):
            _patch_ref2va(**kwargs)


def _assert_workflow_is_dag(workflow: dict[str, Any]) -> None:
    """Three-color DFS cycle check over every input link of every node.

    Raises ``AssertionError`` naming the cycle when the graph is not a DAG
    (ComfyUI rejects such graphs with "Dependency cycle detected")."""
    color: dict[str, int] = dict.fromkeys(workflow, 0)  # 0 white, 1 grey, 2 black

    def visit(node_id: str, path: tuple[str, ...]) -> None:
        color[node_id] = 1
        node = workflow.get(node_id)
        if isinstance(node, dict):
            for value in (node.get("inputs") or {}).values():
                target = comfy._link_target(value)
                if target is None or target not in workflow:
                    continue
                state = color[target]
                if state == 1:  # back edge onto the current DFS path
                    start = path.index(target) if target in path else 0
                    cycle = " -> ".join([*path[start:], target])
                    raise AssertionError(f"dependency cycle detected: {cycle}")
                if state == 0:
                    visit(target, (*path, target))
        color[node_id] = 2

    for node_id in workflow:
        if color[node_id] == 0:
            visit(node_id, (node_id,))


def test_patch_ref2va_sigma_shift_keeps_the_workflow_a_dag() -> None:
    """mahoraga_vs_sukuna_h3: injecting MiniMaxH3SigmaShift at
    sigma_shift_video=12.0 / sigma_shift_audio=3.0 closed a dependency cycle
    (1000 -> 152 ComfySwitchNode -> 151 MiniMaxH3ContextWindows -> 1000)
    because the old consumer scan rewired EVERY node reading ANY switch —
    including MiniMaxH3ContextWindows, a transitive INPUT of the source
    switch (on_true). The injection now splices ONLY between the switch
    feeding BasicScheduler/BasicGuider and its downstream consumers."""
    patched = _patch_ref2va(sigma_shift_video=12.0, sigma_shift_audio=3.0)
    original = _ref2va_workflow()

    # 1. The patched graph is a DAG: zero cycles under full DFS.
    _assert_workflow_is_dag(patched)

    # 2. BasicScheduler and BasicGuider read the injected shift node ...
    sigma_ids = comfy.find_nodes_by_class(patched, "MiniMaxH3SigmaShift")
    assert len(sigma_ids) == 1
    sigma_id = sigma_ids[0]
    for class_type in ("BasicScheduler", "BasicGuider"):
        (consumer_id,) = comfy.find_nodes_by_class(patched, class_type)
        assert patched[consumer_id]["inputs"]["model"] == [sigma_id, 0]
    # ... and the shift node is fed by a switch (the source they read before).
    assert (
        patched[sigma_id]["inputs"]["model"][0]
        in comfy.find_nodes_by_class(patched, "ComfySwitchNode")
    )
    assert patched[sigma_id]["inputs"]["shift_video"] == 12.0
    assert patched[sigma_id]["inputs"]["shift_audio"] == 3.0

    # 3. MiniMaxH3ContextWindows keeps its ORIGINAL input — never rewired.
    (context_id,) = comfy.find_nodes_by_class(patched, "MiniMaxH3ContextWindows")
    assert patched[context_id]["inputs"]["model"] == original[context_id]["inputs"]["model"]
    assert patched[context_id]["inputs"]["model"][0] != sigma_id


def test_render_clips_staged_ref2va_uploads_keyframe_first_and_shifts_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """clip_route='staged_ref2va' with a keyframe on disk: the keyframe is
    uploaded FIRST (picture 1), the h3_native script's cast tokens shift one
    slot right and the keyframe claims slot 1 with its composition lock."""
    project, manifest = _cast_project(tmp_path, "staged", keyframe=True)
    manifest.scenes[0].clip_route = "staged_ref2va"
    manifest.dialogue_engine = "h3_native"
    manifest.scenes[0].h3_script = _AUGMENT_SCRIPT
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="minimax_h3_ref2va",
    )
    assert results[0].status == "rendered"
    assert "(minimax h3 ref2va)" in results[0].detail
    assert state["uploads"] == 3  # keyframe + two portraits
    workflow = state["workflows"][0]
    r2v = comfy._require_single(workflow, "MiniMaxH3ReferenceToVideo")
    prompt_node = comfy._link_target(workflow[r2v]["inputs"]["prompt"])
    prompt_text = workflow[prompt_node]["inputs"]["value"]
    # The keyframe claims slot 1 and locks the composition.
    assert (
        "<Subject 1> is the scene's reviewed keyframe from <Picture 1>"
        in prompt_text
    )
    # The Director's cast moved one slot right.
    assert "<Subject 2> is the character from <Picture 2>" in prompt_text


def test_render_clips_staged_ref2va_missing_keyframe_degrades_to_plain_ref2va(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A staged scene WITHOUT a keyframe on disk warns and renders plain
    ref2va (the first portrait becomes <Picture 1>) instead of failing."""
    project, manifest = _cast_project(tmp_path, "staged_nokey", keyframe=False)
    manifest.scenes[0].clip_route = "staged_ref2va"
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    with pytest.warns(UserWarning, match="staged_ref2va"):
        results = comfy.render_clips(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            client=client,
            scene=1,
            video_backend="minimax_h3_ref2va",
        )
    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # portraits only: no keyframe slot consumed


def test_render_images_does_not_skip_staged_ref2va_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The images-stage ref2va keyframe skip applies ONLY to plain ref2va:
    a staged_ref2va scene MUST render its keyframe (it is the composition
    anchor the clip renders FROM), even with full cast portraits on disk."""
    project, manifest = _cast_project(tmp_path, "images_staged", keyframe=False)
    manifest.scenes[0].clip_route = "staged_ref2va"
    monkeypatch.setattr(
        comfy, "minimax_h3_ref2va_workflow_path", lambda: Path("/fake/ref2va.json")
    )
    rendered: list[int] = []

    def fake_render_one_image(*args: Any, **kwargs: Any) -> tuple[Path, int]:
        rendered.append(args[1].scene_id)
        return Path("scene_01.png"), 123

    monkeypatch.setattr(comfy, "_render_one_image", fake_render_one_image)
    client, _ = make_comfy_mock(view_content=b"x")
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        force=True,
    )
    assert results[0].status == "rendered"
    assert rendered == [1]  # the keyframe WAS rendered, not skipped
    # Contrast: the SAME scene as plain ref2va IS skipped (keyframe-free).
    manifest.scenes[0].clip_route = "ref2va"
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        force=True,
    )
    assert results[0].status == "skipped"
    assert "Ref2VA" in results[0].detail


def test_ref2va_scene_refs_accepts_staged_route_with_one_ref(
    tmp_path: Path,
) -> None:
    """staged_ref2va gets the explicit ref2va eligibility: >=1 portrait, no
    body-sheet gate, backend != wan."""
    project, manifest = _cast_project(
        tmp_path, "staged_refs", refs=("levi",), keyframe=False
    )
    manifest.scenes[0].character_refs = ["levi"]
    manifest.scenes[0].clip_route = "staged_ref2va"
    refs = comfy._ref2va_scene_refs(
        project,
        manifest.scenes[0],
        video_backend="auto",
        dialogue_engine=manifest.dialogue_engine,
    )
    assert refs is not None
    assert len(refs) == 1
    assert refs[0].name == "levi_real.png"
    # The wan backend never rides Ref2VA, staged or not.
    assert (
        comfy._ref2va_scene_refs(
            project,
            manifest.scenes[0],
            video_backend="wan",
            dialogue_engine=manifest.dialogue_engine,
        )
        is None
    )


def test_ref2va_clip_prompt_staged_shifts_mechanical_path_and_scale_note() -> None:
    """Mechanical (tts) path: bare Picture tokens become slots, then the
    staged shift moves the cast right and prepends the composition lock."""
    scene = _scene(
        image_prompt="Levi slashes at the beast, Picture 1 close, Picture 2 wide.",
        motion_prompt="Fast cuts.",
    )
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi", "beast"], keyframe_picture=1
    )
    assert "reviewed keyframe <Picture 1>" in prompt
    # Cast slots shifted: the prompt references <Picture 2>/<Picture 3>.
    assert "<Picture 2>" in prompt
    assert "<Picture 1> close" not in prompt


def test_augment_h3_script_adds_keyframe_subject_pair() -> None:
    """The staged keyframe gains its own mechanical subject definition and
    fully_preserved retention line. The augmentation skips slots the script
    already mentions, so the caller shifts the cast FIRST (the real order):
    after the shift the script no longer mentions <Picture 1> and the
    keyframe pair lands for slot 1."""
    shifted = comfy._shift_h3_slot_refs(_AUGMENT_SCRIPT, 1)
    augmented = comfy._augment_h3_script_with_extra_refs(
        shifted, keyframe_picture=1
    )
    subject_line = _section(augmented, "subject_definitions")
    retention_line = _section(augmented, "retention_analysis")
    assert "<Subject 1> is the scene's reviewed keyframe from <Picture 1>" in subject_line
    assert "<Subject 1>: fully_preserved - composition" in retention_line
    # The Director's own cast subject rode the shift (slot 1 -> slot 2).
    assert "<Subject 2> is the character from <Picture 2>." in augmented
    # An UN-shifted script that already claims <Picture 1> is left alone:
    # the augmentation never duplicates a mentioned slot.
    assert (
        comfy._augment_h3_script_with_extra_refs(
            _AUGMENT_SCRIPT, keyframe_picture=1
        )
        == _AUGMENT_SCRIPT
    )


def test_ref2va_prompt_h3_native_staged_shifts_script_before_augmentation() -> None:
    """h3_native verbatim path: the Director's cast tokens shift one slot
    right and the keyframe subject pair is appended for slot 1."""
    scene = _scene(h3_script=_AUGMENT_SCRIPT, narration_text="")
    prompt = comfy._ref2va_clip_prompt(
        scene, ["levi"], dialogue_engine="h3_native", keyframe_picture=1
    )
    subject_line = _section(prompt, "subject_definitions")
    # The cast moved to slot 2; slot 1 is the keyframe.
    assert "<Subject 2> is the character from <Picture 2>" in subject_line
    assert "<Subject 1> is the scene's reviewed keyframe from <Picture 1>" in subject_line
