"""Unit tests for the MiniMax H3 FL2VA clip backend (mocked only: no GPU, no
network, no real ffmpeg).

Covers: ``minimax_h3_workflow_path``, ``patch_minimax_h3_workflow`` against
the real workflow JSON (prompt on BOTH H3 nodes, size bypass with orphan
pruning, duration/seed/turbo wiring, Auto-FLF2V ``last_frame`` clone),
``_h3_clip_prompt`` guards, native-audio extraction (``_extract_clip_foley``),
``render_clips`` backend selection (auto / minimax_h3 / wan), the CLI
``--backend`` wiring, the ``build`` foley skip when H3 owns the clips, and the
web-reference search context (series over title).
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

from studio import cli, comfy, mcp_server, vision, vram
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_block2/test_block3/test_v2v_vace)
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
    *, view_content: bytes, save_key: str = "images", save_node: str = "195"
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
    return Scene.model_validate(make_scene(**overrides))


def _raw_scene(**overrides: Any) -> Scene:
    """A Scene bypassing field validation (``model_construct``).

    Pins the DEFENSIVE branches of ``_h3_clip_prompt`` for inputs the schema
    would normally reject (empty prompts from hand-edited or legacy manifests):
    ``motion_prompt``/``sfx_cue``/``image_prompt`` carry ``min_length``
    constraints, so truly empty values can only exist via an unvalidated
    construction.
    """
    return Scene.model_construct(**make_scene(**overrides))


def _h3_workflow() -> dict[str, Any]:
    return comfy.load_workflow(comfy.MINIMAX_H3_WORKFLOW)


def _patch_h3(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "image": "start.png",
        "motion_prompt": "prompt",
        "width": 576,
        "height": 1024,
        "duration_sec": 2.5,
        "seed": 7,
        "hq": False,
    }
    kwargs.update(overrides)
    return comfy.patch_minimax_h3_workflow(_h3_workflow(), **kwargs)


def _keyframe_project(tmp_path: Path, name: str = "proj") -> Path:
    project = tmp_path / name
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    return project


# ---------------------------------------------------------------------------
# 1. minimax_h3_workflow_path
# ---------------------------------------------------------------------------


def test_minimax_h3_workflow_path_points_at_the_repo_workflow() -> None:
    path = comfy.minimax_h3_workflow_path()
    assert path is not None
    assert path.name == "minimax_h3_fl2va_api.json"
    assert path.is_file()


def test_minimax_h3_workflow_path_none_when_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(comfy, "_workflow_dir", lambda: tmp_path)
    assert comfy.minimax_h3_workflow_path() is None
    (tmp_path / comfy.MINIMAX_H3_WORKFLOW).write_text("{}", encoding="utf-8")
    assert comfy.minimax_h3_workflow_path() == tmp_path / comfy.MINIMAX_H3_WORKFLOW


# ---------------------------------------------------------------------------
# 2. _h3_clip_prompt — visual direction + native-audio "Audio:" clause
# ---------------------------------------------------------------------------


def test_h3_clip_prompt_appends_audio_clause_from_sfx_cue() -> None:
    scene = _scene(
        motion_prompt="slow push-in on the face", sfx_cue="heavy rain, distant thunder"
    )
    assert comfy._h3_clip_prompt(scene) == (
        "slow push-in on the face. Audio: heavy rain, distant thunder, "
        "diegetic foley and ambient sound effects only, no spoken dialogue, "
        "no whispers, no voice, no vocalizations, no background music."
    )


def test_h3_clip_prompt_keeps_an_existing_trailing_period() -> None:
    scene = _scene(motion_prompt="slow push-in.", sfx_cue="wind")
    assert comfy._h3_clip_prompt(scene) == (
        "slow push-in. Audio: wind, diegetic foley and ambient sound effects "
        "only, no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )


def test_h3_clip_prompt_falls_back_to_image_prompt_when_motion_missing() -> None:
    scene = _raw_scene(motion_prompt="", sfx_cue="")
    assert comfy._h3_clip_prompt(scene) == (
        make_scene()["image_prompt"]
        + ". Audio: subtle realistic ambient sound effects only, "
        "no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )


def test_h3_clip_prompt_whitespace_motion_falls_back_to_image_prompt() -> None:
    # Whitespace long enough to pass the schema min_length constraints:
    # strip() makes it "missing" for the prompt builder.
    scene = _scene(motion_prompt="           ", sfx_cue="   ")
    assert comfy._h3_clip_prompt(scene) == (
        make_scene()["image_prompt"]
        + ". Audio: subtle realistic ambient sound effects only, "
        "no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )


def test_h3_clip_prompt_without_sfx_appends_the_ambient_guard() -> None:
    # Even without a scene sfx_cue the native audio track needs the
    # anti-dialogue/anti-music guard (H3 always renders an audio track).
    scene = _scene(sfx_cue="   ")
    assert comfy._h3_clip_prompt(scene) == (
        "Slow push-in on the face as rain droplets fall. Audio: subtle "
        "realistic ambient sound effects only, no spoken dialogue, no "
        "whispers, no voice, no vocalizations, no background music."
    )


def test_h3_clip_prompt_without_any_prompt_raises() -> None:
    scene = _raw_scene(motion_prompt="", image_prompt="")
    with pytest.raises(ValueError, match="scene 1"):
        comfy._h3_clip_prompt(scene)


def test_h3_clip_prompt_never_duplicates_the_audio_clause() -> None:
    # A visual direction that ALREADY carries an "audio:" clause (the
    # Director sometimes writes one) must pass through untouched: appending
    # a second "Audio:" would double the guard and confuse H3.
    scene = _scene(
        motion_prompt="slow push-in, audio: rain on metal only",
        sfx_cue="heavy rain, distant thunder",
    )
    assert comfy._h3_clip_prompt(scene) == "slow push-in, audio: rain on metal only"


# ---------------------------------------------------------------------------
# 2b. format_h3_official_prompt + h3_native dialogue_engine (H3-Context-IR)
# ---------------------------------------------------------------------------


def test_format_h3_official_prompt_emits_the_three_fields_in_order() -> None:
    prompt = comfy.format_h3_official_prompt(
        "A knight draws his blade.", "rain on steel, distant war horns"
    )
    assert prompt == (
        "integrated_multimodal_description: A knight draws his blade.\n"
        "overall_soundscape: rain on steel, distant war horns\n"
        "non_diegetic_music: N/A"
    )


def test_format_h3_official_prompt_alignment_line_precedes_a_blank_line() -> None:
    prompt = comfy.format_h3_official_prompt(
        "A knight draws his blade.",
        "rain on steel",
        alignment_line="35mm live-action dark fantasy, consistent cast",
    )
    assert prompt == (
        "35mm live-action dark fantasy, consistent cast\n"
        "\n"
        "integrated_multimodal_description: A knight draws his blade.\n"
        "overall_soundscape: rain on steel\n"
        "non_diegetic_music: N/A"
    )


def test_format_h3_official_prompt_passes_custom_music_through() -> None:
    prompt = comfy.format_h3_official_prompt(
        "desc", "ambience", music="slow dark cello, 60 BPM"
    )
    assert prompt.endswith("non_diegetic_music: slow dark cello, 60 BPM")


def test_h3_clip_prompt_h3_native_voiced_scene_uses_the_d_tag() -> None:
    """Voiced h3_native scenes carry the narration as the validated vocal
    syntax — ``speaking in a <voice_instruct> voice (S1), says:
    <d>[<language>] ...</d>`` — inside integrated_multimodal_description,
    with the ``[Shot N] At MM:SS.mmm,`` multi-shot prefix. The vocal
    description rides BEFORE the ``<d>`` tag (the tag triggers H3's joint
    lip-sync audio pass); never the "no spoken dialogue" guard, which would
    kill the lip-sync H3 just rendered."""
    scene = _scene(
        narration_text="I will not fall.",
        voice_instruct="deep baritone narrator, slow cadence",
    )
    prompt = comfy._h3_clip_prompt(scene, dialogue_engine="h3_native", language="en")
    assert prompt == (
        "integrated_multimodal_description: [Shot 1] At 00:00.000, Slow push-in "
        "on the face as rain droplets fall. speaking in a deep baritone "
        "narrator, slow cadence voice (S1), says: <d>[English] I will not "
        "fall.</d>.\n"
        "overall_soundscape: heavy rain, distant thunder\n"
        "non_diegetic_music: N/A"
    )
    assert "no spoken dialogue" not in prompt


def test_h3_clip_prompt_h3_native_maps_the_language_tag() -> None:
    scene = _scene(narration_text="shiro to kuro no kagayaki")
    ja = comfy._h3_clip_prompt(scene, dialogue_engine="h3_native", language="ja")
    assert "<d>[Japanese] shiro to kuro no kagayaki</d>" in ja
    es = comfy._h3_clip_prompt(
        _scene(narration_text="no caigo"), dialogue_engine="h3_native", language="es"
    )
    assert "<d>[Spanish] no caigo</d>" in es


def test_h3_clip_prompt_h3_native_silent_scene_keeps_lips_closed() -> None:
    scene = _scene(narration_text="")
    prompt = comfy._h3_clip_prompt(scene, dialogue_engine="h3_native", language="en")
    assert prompt == (
        "integrated_multimodal_description: [Shot 1] At 00:00.000, Slow push-in "
        "on the face as rain droplets fall. no one speaks; all characters keep "
        "their lips closed.\n"
        "overall_soundscape: heavy rain, distant thunder\n"
        "non_diegetic_music: N/A"
    )


def test_h3_clip_prompt_h3_native_without_sfx_uses_generic_ambience() -> None:
    scene = _raw_scene(narration_text="", sfx_cue="")
    prompt = comfy._h3_clip_prompt(scene, dialogue_engine="h3_native", language="en")
    assert "overall_soundscape: subtle realistic ambient sound effects" in prompt


def test_h3_clip_prompt_h3_native_sends_h3_script_verbatim() -> None:
    """A filled scene.h3_script is the Director's own official script: it
    goes to H3 byte-for-byte (after strip), never re-formatted."""
    script = (
        "35mm dark fantasy, consistent cast\n"
        "\n"
        "integrated_multimodal_description: Wide shot of the burning gate. "
        "(S1) <d>[Japanese] tokeni ochitekure!</d>\n"
        "overall_soundscape: fire roar, collapsing timber\n"
        "non_diegetic_music: N/A"
    )
    scene = _scene(h3_script=script, narration_text="ignored in verbatim mode")
    assert comfy._h3_clip_prompt(scene, dialogue_engine="h3_native") == script


def test_h3_clip_prompt_h3_native_verbatim_does_not_apply_to_tts() -> None:
    """h3_script only overrides in h3_native mode; the tts engine keeps the
    Audio: guard clause even when a script is present."""
    scene = _scene(
        h3_script="integrated_multimodal_description: anything",
        sfx_cue="wind",
    )
    prompt = comfy._h3_clip_prompt(scene)
    assert prompt.endswith(
        "Audio: wind, diegetic foley and ambient sound effects only, "
        "no spoken dialogue, no whispers, no voice, no vocalizations, "
        "no background music."
    )
    assert "integrated_multimodal_description" not in prompt


# ---------------------------------------------------------------------------
# 3. patch_minimax_h3_workflow — against the real workflow JSON
# ---------------------------------------------------------------------------


def test_patch_h3_sets_the_prompt_on_both_i2v_nodes() -> None:
    patched = _patch_h3(motion_prompt="gritty push-in. Audio: wind.")
    nodes = comfy.find_nodes_by_class(patched, "MiniMaxH3ImageToVideo")
    assert len(nodes) == 2
    for node_id in nodes:
        assert patched[node_id]["inputs"]["prompt"] == "gritty push-in. Audio: wind."


def test_patch_h3_pins_sizes_and_prunes_selector_and_orphans() -> None:
    # 720 is NOT a multiple of 32 (H3 crashes otherwise): the patcher rounds
    # it to the nearest multiple (round(720/32)*32 = 704); 1280 is exact.
    patched = _patch_h3(width=720, height=1280)
    # The base pass takes literal ints; the refine pass keeps its math link.
    sized = [
        node_id
        for node_id in comfy.find_nodes_by_class(patched, "MiniMaxH3ImageToVideo")
        if patched[node_id]["inputs"]["width"] == 704
        and patched[node_id]["inputs"]["height"] == 1280
    ]
    assert len(sized) == 1
    # The refine pass math chain runs at the base size (values.a pinned).
    math_sizes = {
        patched[node_id]["inputs"]["values.a"]
        for node_id in comfy.find_nodes_by_class(patched, "ComfyMathExpression")
        if isinstance(patched[node_id]["inputs"].get("values.a"), int)
    }
    assert math_sizes == {704, 1280}
    # The fast route flattens the upscale factor to 1.0.
    factor = comfy.find_nodes_by_title(patched, "Float (upscale factor)")
    assert len(factor) == 1
    assert patched[factor[0]]["inputs"]["value"] == 1.0
    # The ResolutionSelector and the orphan scale/size pair are pruned.
    assert comfy.find_nodes_by_class(patched, "ResolutionSelector") == []
    assert "119" not in patched
    assert "120" not in patched
    # The save node and the LoadImage survive the prune.
    assert comfy.find_nodes_by_class(patched, "SaveVideo") == ["92"]
    assert comfy.find_nodes_by_class(patched, "LoadImage") == ["114"]


def test_patch_h3_hq_enables_latent_upscale_with_factor_1_5() -> None:
    # The workflow's native two-pass cascade: the HQ route switches the
    # latent upscale ON (factor 1.5 -> ~704x1280 refine pass); the fast
    # route (default) keeps it OFF (factor 1.0).
    hq = comfy.patch_minimax_h3_workflow(
        _h3_workflow(),
        image="kf.png",
        motion_prompt="slow push-in",
        width=480,
        height=864,
        duration_sec=2.5,
        seed=7,
        hq=True,
    )
    upscale = comfy.find_nodes_by_title(hq, "Boolean (enable latent upscale)")
    assert len(upscale) == 1
    assert hq[upscale[0]]["inputs"]["value"] is True
    factor = comfy.find_nodes_by_title(hq, "Float (upscale factor)")
    assert len(factor) == 1
    assert hq[factor[0]]["inputs"]["value"] == 1.5
    turbo = comfy.find_nodes_by_title(hq, "Boolean (Turbo mode)")
    assert turbo and hq[turbo[0]]["inputs"]["value"] is False
    # Fast route (default): upscale OFF, factor flattened, turbo ON.
    fast = _patch_h3()
    assert fast[upscale[0]]["inputs"]["value"] is False
    assert fast[factor[0]]["inputs"]["value"] == 1.0
    assert fast[turbo[0]]["inputs"]["value"] is True


def test_patch_h3_upscale_decouples_latent_upscale_from_hq() -> None:
    """``upscale=True`` forces the 1.5x refine pass ON even on the fast route
    (turbo stays ON); ``upscale=False`` forces it OFF even on the full-quality
    route (turbo stays OFF, factor flattened to 1.0). ``upscale=None`` (the
    default) keeps following ``hq`` — the behavior pinned above."""
    fast_up = _patch_h3(hq=False, upscale=True)
    turbo = comfy.find_nodes_by_title(fast_up, "Boolean (Turbo mode)")
    assert fast_up[turbo[0]]["inputs"]["value"] is True
    upscale = comfy.find_nodes_by_title(fast_up, "Boolean (enable latent upscale)")
    assert fast_up[upscale[0]]["inputs"]["value"] is True
    factor = comfy.find_nodes_by_title(fast_up, "Float (upscale factor)")
    assert fast_up[factor[0]]["inputs"]["value"] == 1.5
    hq_no = _patch_h3(hq=True, upscale=False)
    turbo2 = comfy.find_nodes_by_title(hq_no, "Boolean (Turbo mode)")
    assert hq_no[turbo2[0]]["inputs"]["value"] is False
    upscale2 = comfy.find_nodes_by_title(hq_no, "Boolean (enable latent upscale)")
    assert hq_no[upscale2[0]]["inputs"]["value"] is False
    factor2 = comfy.find_nodes_by_title(hq_no, "Float (upscale factor)")
    assert hq_no[factor2[0]]["inputs"]["value"] == 1.0


def test_resolve_h3_clip_size_defaults_are_32_multiples() -> None:
    # 480x864 is ~0.41 MP and EXACT in multiples of 32 for 9:16; 16:9
    # transposes the pair (no explicit CLI width/height needed). The base
    # size is hq-independent: the HQ route scales it via latent upscale.
    manifest = ProjectManifest.model_validate(make_manifest())
    assert comfy._resolve_h3_clip_size(manifest, None, None) == (480, 864)
    landscape = manifest.model_copy(update={"aspect_ratio": "16:9"})
    assert comfy._resolve_h3_clip_size(landscape, None, None) == (864, 480)


def test_resolve_h3_clip_size_rounds_explicit_values_to_32_multiples() -> None:
    manifest = ProjectManifest.model_validate(make_manifest())
    # 720 -> round(720/32)*32 = 704; 1280 is exact; a tiny value floors at 64.
    assert comfy._resolve_h3_clip_size(manifest, 720, 1280) == (704, 1280)
    assert comfy._resolve_h3_clip_size(manifest, 32, 16) == (64, 64)


def test_patch_h3_wires_duration_seed_and_turbo_switch() -> None:
    patched = _patch_h3(duration_sec=2.25, seed=1234, hq=False)
    duration = comfy.find_nodes_by_title(patched, "Float (duration)")
    assert len(duration) == 1
    assert patched[duration[0]]["inputs"]["value"] == 2.25
    # The frame-count math still reads the duration node.
    frames = [
        node_id
        for node_id in comfy.find_nodes_by_class(patched, "ComfyMathExpression")
        if str(patched[node_id]["inputs"].get("expression", "")).startswith(
            "max(5, round(a * 24))"
        )
    ]
    assert len(frames) == 1
    assert patched[frames[0]]["inputs"]["values.a"] == [duration[0], 0]
    noise = comfy.find_nodes_by_class(patched, "RandomNoise")
    assert len(noise) == 1
    assert patched[noise[0]]["inputs"]["noise_seed"] == 1234
    turbo = comfy.find_nodes_by_title(patched, "Boolean (Turbo mode)")
    assert len(turbo) == 1
    # Fast route: turbo ON (8-step LoRA). HQ route: turbo OFF (20 steps).
    assert patched[turbo[0]]["inputs"]["value"] is True
    assert _patch_h3(hq=True)[turbo[0]]["inputs"]["value"] is False


def test_patch_h3_auto_flf2v_clones_the_load_image_for_the_end_frame() -> None:
    patched = _patch_h3(image="start.png", end_image="end.png")
    load_images = comfy.find_nodes_by_class(patched, "LoadImage")
    assert len(load_images) == 2
    assert patched["114"]["inputs"]["image"] == "start.png"
    clones = [node_id for node_id in load_images if node_id != "114"]
    assert len(clones) == 1
    assert patched[clones[0]]["inputs"]["image"] == "end.png"
    for node_id in comfy.find_nodes_by_class(patched, "MiniMaxH3ImageToVideo"):
        assert patched[node_id]["inputs"]["last_frame"] == [clones[0], 0]


def test_patch_h3_without_end_image_has_no_last_frame() -> None:
    patched = _patch_h3()
    for node_id in comfy.find_nodes_by_class(patched, "MiniMaxH3ImageToVideo"):
        assert "last_frame" not in patched[node_id]["inputs"]


def test_patch_h3_does_not_mutate_the_input_workflow() -> None:
    original = _h3_workflow()
    baked_prompt = original["105:104"]["inputs"]["prompt"]
    _patch_h3(motion_prompt="replaced", width=999, height=999, end_image="end.png")
    assert original["105:104"]["inputs"]["prompt"] == baked_prompt
    assert comfy.find_nodes_by_class(original, "ResolutionSelector") != []
    assert "last_frame" not in original["105:104"]["inputs"]


# ---------------------------------------------------------------------------
# 4. _extract_clip_foley — native audio -> 03_audio/scene_XX_foley.wav
# ---------------------------------------------------------------------------


def test_extract_clip_foley_writes_wav_and_updates_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "02_clips").mkdir(parents=True)
    clip = project / "02_clips" / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    scene = _scene()
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        commands.append(list(cmd))
        return fake_ffmpeg_success(cmd, **kwargs)

    monkeypatch.setattr(comfy.subprocess, "run", fake_run)
    result = comfy._extract_clip_foley(project, scene, clip)
    assert result == project / "03_audio" / "scene_01_foley.wav"
    assert result.is_file()
    assert scene.foley_status == "rendered"
    assert scene.foley_path == "03_audio/scene_01_foley.wav"
    assert commands[0][:3] == ["ffmpeg", "-y", "-i"]
    assert str(clip) in commands[0]
    assert "-vn" in commands[0]


def test_extract_clip_foley_fail_soft_on_ffmpeg_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "02_clips").mkdir(parents=True)
    clip = project / "02_clips" / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    scene = _scene()

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(comfy.subprocess, "run", fake_run)
    with pytest.warns(UserWarning):
        result = comfy._extract_clip_foley(project, scene, clip)
    assert result is None
    assert scene.foley_status == "pending"
    assert scene.foley_path is None


# ---------------------------------------------------------------------------
# 5. render_clips backend selection
# ---------------------------------------------------------------------------


def _clips_project(
    tmp_path: Path, *, name: str = "proj", **scene_overrides: Any
) -> tuple[Path, ProjectManifest]:
    project = _keyframe_project(tmp_path, name=name)
    data = make_manifest(
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.0,
                image_path="01_images/scene_01.png",
                **scene_overrides,
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=4.0),
        ]
    )
    return project, ProjectManifest.model_validate(data)


def test_render_clips_auto_selects_h3_and_extracts_native_foley(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the H3 workflow installed and no explicit backend, clips render
    through MiniMax H3 and the clip's native audio track becomes the foley."""
    project, manifest = _clips_project(tmp_path)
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
    # Scenes 2-4 have no keyframe on disk: skipped, never queued.
    assert all(result.status == "skipped" for result in results[1:])
    assert "(minimax h3)" in results[0].detail
    workflow = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")) == 2
    assert comfy.find_nodes_by_class(workflow, "WanImageToVideo") == []
    assert (project / "02_clips" / "scene_01.mp4").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["clip_status"] == "rendered"
    assert persisted["scenes"][0]["foley_status"] == "rendered"
    assert persisted["scenes"][0]["foley_path"] == "03_audio/scene_01_foley.wav"
    assert (project / "03_audio" / "scene_01_foley.wav").is_file()


def test_render_clips_h3_wires_last_frame_for_an_end_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _clips_project(
        tmp_path, end_image_path="01_images/scene_01_end.png"
    )
    (project / "01_images" / "scene_01_end.png").write_bytes(png_bytes())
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
    assert state["uploads"] == 2  # start first, end second
    workflow = state["workflows"][0]
    h3_nodes = comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")
    clone_refs = {
        comfy._link_target(workflow[node_id]["inputs"].get("last_frame"))
        for node_id in h3_nodes
    }
    assert len(clone_refs) == 1
    clone_id = clone_refs.pop()
    assert clone_id is not None
    assert workflow[clone_id]["inputs"]["image"] == "upload_2.png"
    load_images = comfy.find_nodes_by_class(workflow, "LoadImage")
    assert len(load_images) == 2
    assert workflow["114"]["inputs"]["image"] == "upload_1.png"


def test_render_clips_h3_hq_disables_turbo_and_fast_enables_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    # Fast route: turbo LoRA ON (8 steps).
    project, manifest = _clips_project(tmp_path, name="fast")
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    turbo = comfy.find_nodes_by_title(state["workflows"][0], "Boolean (Turbo mode)")
    assert state["workflows"][0][turbo[0]]["inputs"]["value"] is True
    upscale = comfy.find_nodes_by_title(state["workflows"][0], "Boolean (enable latent upscale)")
    assert state["workflows"][0][upscale[0]]["inputs"]["value"] is False
    factor = comfy.find_nodes_by_title(state["workflows"][0], "Float (upscale factor)")
    assert state["workflows"][0][factor[0]]["inputs"]["value"] == 1.0
    # HQ route: turbo OFF (20 steps, full quality), latent upscale ON at 1.5x.
    project_hq, manifest_hq = _clips_project(tmp_path, name="hq")
    client_hq, state_hq = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project_hq,
        manifest_hq,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client_hq,
        scene=1,
        hq=True,
    )
    workflow_hq = state_hq["workflows"][0]
    turbo_hq = comfy.find_nodes_by_title(workflow_hq, "Boolean (Turbo mode)")
    assert workflow_hq[turbo_hq[0]]["inputs"]["value"] is False
    upscale_hq = comfy.find_nodes_by_title(workflow_hq, "Boolean (enable latent upscale)")
    assert workflow_hq[upscale_hq[0]]["inputs"]["value"] is True
    factor_hq = comfy.find_nodes_by_title(workflow_hq, "Float (upscale factor)")
    assert workflow_hq[factor_hq[0]]["inputs"]["value"] == 1.5


def test_render_clips_h3_default_sizes_are_32_multiples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without explicit width/height the H3 route renders at its native
    ~0.41 MP size — 480x864 (9:16) / 864x480 (16:9) — both exact multiples
    of 32, so no CLI override is needed to avoid the H3 size crash."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    project, manifest = _clips_project(tmp_path, name="size916")
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    workflow = state["workflows"][0]
    # The base pass takes literal ints (the refine pass keeps its math link);
    # the refine math chain is pinned to the same base size.
    sizes = {
        (workflow[node_id]["inputs"]["width"], workflow[node_id]["inputs"]["height"])
        for node_id in comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")
        if isinstance(workflow[node_id]["inputs"]["width"], int)
    }
    assert sizes == {(480, 864)}
    math_sizes = {
        workflow[node_id]["inputs"]["values.a"]
        for node_id in comfy.find_nodes_by_class(workflow, "ComfyMathExpression")
        if isinstance(workflow[node_id]["inputs"].get("values.a"), int)
    }
    assert math_sizes == {480, 864}
    # 16:9 transposes the pair.
    project_land, manifest_land = _clips_project(tmp_path, name="size169")
    manifest_land.aspect_ratio = "16:9"
    client_land, state_land = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project_land,
        manifest_land,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client_land,
        scene=1,
    )
    workflow_land = state_land["workflows"][0]
    sizes_land = {
        (workflow_land[node_id]["inputs"]["width"], workflow_land[node_id]["inputs"]["height"])
        for node_id in comfy.find_nodes_by_class(workflow_land, "MiniMaxH3ImageToVideo")
        if isinstance(workflow_land[node_id]["inputs"]["width"], int)
    }
    assert sizes_land == {(864, 480)}


def test_render_clips_vace_route_takes_precedence_over_auto_h3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit ``--vace`` opt-in on a v2v project keeps the Wan VACE
    source-segment route even though the H3 workflow JSON is installed and
    the backend is "auto" (H3 cannot consume the source segment)."""
    project, manifest = _clips_project(tmp_path, name="vace")
    manifest.v2v_mode = True
    scene = manifest.scenes[0]
    segment = project / "00_source" / "seg_01.mp4"
    segment.parent.mkdir(parents=True, exist_ok=True)
    segment.write_bytes(b"source-segment")
    scene.source_clip_path = "00_source/seg_01.mp4"
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        use_vace=True,
    )
    assert results[0].status == "rendered"
    assert "(vace)" in results[0].detail
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo") == []


def test_render_clips_explicit_wan_backend_ignores_the_installed_h3(
    tmp_path: Path,
) -> None:
    """``video_backend="wan"`` keeps the Wan 2.2 I2V route even though the H3
    workflow JSON is installed."""
    project, manifest = _clips_project(tmp_path)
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
    assert len(comfy.find_nodes_by_class(workflow, "WanImageToVideo")) == 1
    assert comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo") == []


def test_render_clips_h3_backend_without_workflow_warns_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _clips_project(tmp_path)
    monkeypatch.setattr(comfy, "minimax_h3_workflow_path", lambda: None)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    with pytest.warns(UserWarning, match="MiniMax H3"):
        results = comfy.render_clips(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            client=client,
            scene=1,
            video_backend="minimax_h3",
        )
    assert results[0].status == "rendered"
    assert len(comfy.find_nodes_by_class(state["workflows"][0], "WanImageToVideo")) == 1


def test_render_clips_rejects_an_unknown_backend(tmp_path: Path) -> None:
    project, manifest = _clips_project(tmp_path)
    with pytest.raises(ValueError, match="backend"):
        comfy.render_clips(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            scene=1,
            video_backend="sora",
        )


def test_render_clips_h3_skips_scenes_without_keyframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir(parents=True)
    manifest = ProjectManifest.model_validate(make_manifest())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert [result.status for result in results] == ["skipped"] * 4
    assert all("no keyframe" in result.detail for result in results)
    assert state["prompts"] == 0


# ---------------------------------------------------------------------------
# 6. CLI: --backend wiring and the build foley skip
# ---------------------------------------------------------------------------


def test_render_and_build_help_advertise_the_backend_option() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0
        assert "--backend" in result.output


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


def test_build_skips_foley_when_h3_backend_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H3 generates the clip's native audio: with the H3 backend active
    (default auto + installed JSON), build must NOT run MMAudio foley."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(
        comfy, "minimax_h3_workflow_path", lambda: Path("workflows/minimax_h3_fl2va_api.json")
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False)
    assert calls == ["render", "tts", "render", "subtitles", "assemble"]


def test_build_vace_route_keeps_the_foley_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build --vace`` on a v2v project keeps the Wan VACE route (clips come
    from source segments, no native audio): the H3-active foley skip must NOT
    fire, so MMAudio foley still runs."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(v2v_mode=True)), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(
        comfy, "minimax_h3_workflow_path", lambda: Path("workflows/minimax_h3_fl2va_api.json")
    )
    monkeypatch.setattr(
        comfy, "vace_workflow_path", lambda: Path("workflows/wan_vace_v2v_api.json")
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False, vace=True)
    assert calls == ["render", "tts", "render", "foley", "subtitles", "assemble"]


def test_build_wan_backend_keeps_the_foley_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json"))
    cli.build(project, stage_all=False, no_unload=False, backend="wan")
    assert calls == ["render", "tts", "render", "foley", "subtitles", "assemble"]


def test_build_h3_backend_skips_foley_even_with_mmaudio_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json"))
    cli.build(project, stage_all=False, no_unload=False, backend="minimax_h3")
    assert calls == ["render", "tts", "render", "subtitles", "assemble"]


def test_render_cli_passes_the_backend_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _keyframe_project(tmp_path)
    # ProjectManifest requires >= 4 scenes; render_clips is mocked below, so
    # only scene 1's keyframe path matters for the CLI wiring assertion.
    data = make_manifest(
        characters=[],
        scenes=[
            make_scene(scene_id=1, duration_sec=4.0, image_path="01_images/scene_01.png"),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli.vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(comfy, "default_client", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **kw: captured.append(kw) or []
    )
    cli.render(project, stage="clips", no_unload=True, no_qa=True, backend="minimax_h3")
    assert len(captured) == 1
    assert captured[0]["video_backend"] == "minimax_h3"


# ---------------------------------------------------------------------------
# 7. Web-reference search context: series over title (CLI + MCP)
# ---------------------------------------------------------------------------


def test_refs_cli_uses_the_series_context_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    data = make_manifest(anime_series="Hunter x Hunter 2011")
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    captured: dict[str, str] = {}

    def fake_ensure(
        characters: Any,
        project_dir: Any,
        *,
        context: str = "",
        character_contexts: Any = None,
    ) -> list:
        captured["context"] = context
        return []

    monkeypatch.setattr(cli, "ensure_character_refs", fake_ensure)
    cli.refs(project)
    assert captured["context"] == "Hunter x Hunter 2011"


def test_refs_cli_falls_back_to_the_title_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(json.dumps(make_manifest()), encoding="utf-8")
    captured: dict[str, str] = {}

    def fake_ensure(
        characters: Any,
        project_dir: Any,
        *,
        context: str = "",
        character_contexts: Any = None,
    ) -> list:
        captured["context"] = context
        return []

    monkeypatch.setattr(cli, "ensure_character_refs", fake_ensure)
    cli.refs(project)
    assert captured["context"] == "Test Reel"


def test_mcp_render_episode_uses_the_series_context_for_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    data = make_manifest(
        project_id="ep1",
        characters=["Levi Ackerman"],
        anime_series="Attack on Titan",
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    captured: dict[str, str] = {}

    def fake_ensure(
        characters: Any, *args: Any, context: str = "", character_contexts: Any = None
    ) -> list:
        captured["context"] = context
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
    monkeypatch.setattr(
        vision, "reconcile_character_profiles", lambda project, manifest, **kw: {}
    )
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **kw: [])
    monkeypatch.setattr(comfy, "render_images", lambda *a, **kw: [])
    mcp_server.render_episode("ep1", stage="images", no_unload=True, auto_qa=False)
    assert captured["context"] == "Attack on Titan"


def test_mcp_render_episode_passes_video_backend_to_render_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP ``render_episode`` exposes the clip backend (Bloque 9 parity with
    the CLI ``--backend``): "wan" must reach ``comfy.render_clips``."""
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
        "ep1", stage="clips", video_backend="wan", no_unload=True, auto_qa=False
    )
    assert captured["video_backend"] == "wan"


def test_mcp_render_episode_rejects_invalid_video_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(project_id="ep1", characters=[])), encoding="utf-8"
    )
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    with pytest.raises(ValueError, match="video_backend"):
        mcp_server.render_episode(
            "ep1", stage="clips", video_backend="sora", no_unload=True, auto_qa=False
        )


def test_mcp_cast_episode_uses_the_series_context_for_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    data = make_manifest(
        project_id="ep1",
        characters=["Levi Ackerman"],
        anime_series="Attack on Titan",
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    captured: dict[str, str] = {}

    def fake_ensure(
        characters: Any, *args: Any, context: str = "", character_contexts: Any = None
    ) -> list:
        captured["context"] = context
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
    monkeypatch.setattr(
        vision, "reconcile_character_profiles", lambda project, manifest, **kw: {}
    )
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **kw: [])
    mcp_server.cast_episode("ep1", no_unload=True)
    assert captured["context"] == "Attack on Titan"

# ---------------------------------------------------------------------------
# h3_native dialogue engine: build wiring + studio h3-test command
# ---------------------------------------------------------------------------


def test_build_help_advertises_dialogue_engine() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["build", "--help"])
    assert result.exit_code == 0
    assert "--dialogue-engine" in result.output


def test_h3_test_help_advertises_its_options() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["h3-test", "--help"])
    assert result.exit_code == 0
    for option in ("--script-file", "--refs", "--duration", "--aspect", "--out", "--hq", "--fl2va"):
        assert option in result.output, option


def test_build_h3_native_persists_engine_and_skips_tts_and_foley(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build --dialogue-engine h3_native`` persists the engine in the
    manifest and skips BOTH the TTS and the MMAudio foley stages: MiniMax H3
    renders dialogue + foley + ambience in the clips' native audio track."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(
        comfy, "minimax_h3_workflow_path", lambda: Path("workflows/minimax_h3_fl2va_api.json")
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False, dialogue_engine="h3_native")
    assert calls == ["render", "render", "subtitles", "assemble"]
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["dialogue_engine"] == "h3_native"


def test_build_h3_native_never_runs_mmaudio_even_when_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even ``--foley-source mmaudio`` cannot resurrect the foley pass in
    h3_native mode: a second sound-design layer would double every hit on
    top of the native track."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json"))
    cli.build(
        project,
        stage_all=False,
        no_unload=False,
        dialogue_engine="h3_native",
        foley_source="mmaudio",
    )
    assert "foley" not in calls
    assert "tts" not in calls


def test_build_inherits_dialogue_engine_from_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build`` WITHOUT --dialogue-engine inherits the engine persisted in
    the manifest: an h3_native reel stays native across rebuilds (no TTS, no
    MMAudio foley) without repeating the flag."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest(dialogue_engine="h3_native")), encoding="utf-8"
    )
    calls: list[str] = []
    _patch_build_steps(monkeypatch, calls)
    monkeypatch.setattr(
        comfy, "minimax_h3_workflow_path", lambda: Path("workflows/minimax_h3_fl2va_api.json")
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False)
    assert calls == ["render", "render", "subtitles", "assemble"]
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["dialogue_engine"] == "h3_native"


def test_build_help_advertises_music_and_upscale_options() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["build", "--help"])
    assert result.exit_code == 0
    for option in ("--music", "--no-music", "--upscale", "--no-upscale"):
        assert option in result.output


def test_build_music_flag_skips_ace_step_and_reaches_assemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build --music <track>`` owns the soundtrack: the ACE-Step render
    stage never runs (even when a bed would be pending) and the explicit
    track reaches the assembly."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    assemble_kwargs: dict[str, Any] = {}
    _patch_build_steps(monkeypatch, calls)

    def fake_assemble(project_dir: Path, **kwargs: Any) -> None:
        calls.append("assemble")
        assemble_kwargs.update(kwargs)

    monkeypatch.setattr(cli, "assemble", fake_assemble)
    # The bed would otherwise be pending: --music must still skip ACE-Step.
    monkeypatch.setattr(cli, "_music_pending", lambda project_dir, *, stage_all: True)
    explicit = tmp_path / "custom.mp3"
    explicit.write_bytes(b"custom")
    cli.build(project, stage_all=False, no_unload=False, music_track=explicit)
    assert "music" not in calls
    assert assemble_kwargs["music"] == explicit
    assert assemble_kwargs["no_music"] is False


def test_build_no_music_flag_is_a_clean_audio_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build --no-music`` skips the ACE-Step render AND passes the
    clean-audio flag to the assembly (no real bed, no drone/rain fallback)."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    calls: list[str] = []
    assemble_kwargs: dict[str, Any] = {}
    _patch_build_steps(monkeypatch, calls)

    def fake_assemble(project_dir: Path, **kwargs: Any) -> None:
        calls.append("assemble")
        assemble_kwargs.update(kwargs)

    monkeypatch.setattr(cli, "assemble", fake_assemble)
    monkeypatch.setattr(cli, "_music_pending", lambda project_dir, *, stage_all: True)
    cli.build(project, stage_all=False, no_unload=False, no_music=True)
    assert "music" not in calls
    assert assemble_kwargs["no_music"] is True
    assert assemble_kwargs["music"] is None


def test_build_upscale_flag_reaches_the_clips_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``build --upscale/--no-upscale`` decouples the native latent upscale
    from --hq and forwards it to the clips render stage (the images stage
    never receives it)."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(
        json.dumps(make_manifest()), encoding="utf-8"
    )
    render_calls: list[dict[str, Any]] = []

    def fake_render(project_dir: Path, **kwargs: Any) -> None:
        render_calls.append(kwargs)

    _patch_build_steps(monkeypatch, [])
    monkeypatch.setattr(cli, "render", fake_render)
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    cli.build(project, stage_all=False, no_unload=False, upscale=False)
    images = [c for c in render_calls if c.get("stage") == "images"]
    clips = [c for c in render_calls if c.get("stage") == "clips"]
    assert images and clips
    assert clips[0]["upscale"] is False
    assert "upscale" not in images[0]


def _h3_script_file(tmp_path: Path) -> Path:
    script = tmp_path / "script.txt"
    script.write_text(
        "integrated_multimodal_description: A lone swordsman draws steel.\n"
        "overall_soundscape: rain, distant thunder\n"
        "non_diegetic_music: N/A\n",
        encoding="utf-8",
    )
    return script


def _ref_image(tmp_path: Path, name: str = "ref.png") -> Path:
    path = tmp_path / name
    PILImage.new("RGB", (64, 64), (10, 20, 30)).save(path)
    return path


def test_render_h3_script_rejects_an_empty_script(tmp_path: Path) -> None:
    ref = _ref_image(tmp_path)
    with pytest.raises(ValueError, match="empty"):
        comfy.render_h3_script("   ", [ref], settings=make_settings(), dest=tmp_path / "o.mp4")


def test_render_h3_script_rejects_a_bad_aspect(tmp_path: Path) -> None:
    ref = _ref_image(tmp_path)
    with pytest.raises(ValueError, match="aspect"):
        comfy.render_h3_script(
            "integrated_multimodal_description: x",
            [ref],
            settings=make_settings(),
            aspect="4:3",
            dest=tmp_path / "o.mp4",
        )


def test_render_h3_script_ref2va_accepts_1_to_9_refs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Ref2VA budget is 9 reference images (RTX-5090 validated multi-shot
    # mode): 10 must be rejected, 1-9 accepted.
    refs = [_ref_image(tmp_path, f"r{i}.png") for i in range(10)]
    with pytest.raises(ValueError, match="1-9"):
        comfy.render_h3_script(
            "integrated_multimodal_description: x",
            refs,
            settings=make_settings(),
            dest=tmp_path / "o.mp4",
        )


def test_render_h3_script_fl2va_accepts_1_to_2_images_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = [_ref_image(tmp_path, f"r{i}.png") for i in range(3)]
    with pytest.raises(ValueError, match="1-2"):
        comfy.render_h3_script(
            "integrated_multimodal_description: x",
            refs,
            settings=make_settings(),
            fl2va=True,
            dest=tmp_path / "o.mp4",
        )


def test_render_h3_script_ref2va_happy_path_sends_script_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The official script text reaches the workflow prompt UNCHANGED, and the
    mp4 is downloaded to --out."""
    script_text = _h3_script_file(tmp_path).read_text(encoding="utf-8")
    ref = _ref_image(tmp_path)
    captured: dict[str, Any] = {}

    def fake_upload(client, base_url, path):
        return f"up_{Path(path).name}"

    def fake_queue(client, base_url, workflow, client_id):
        captured["workflow"] = workflow
        return "prompt-1"

    def fake_wait(client, base_url, prompt_id, *, client_id=None):
        return {"outputs": {}}

    def fake_items(entry):
        return [{"filename": "out.mp4", "subfolder": "", "type": "output"}]

    def fake_download(client, base_url, item, dest):
        Path(dest).write_bytes(b"mp4")
        return Path(dest)

    monkeypatch.setattr(comfy, "upload_image", fake_upload)
    monkeypatch.setattr(comfy, "queue_prompt", fake_queue)
    monkeypatch.setattr(comfy, "wait_for_completion", fake_wait)
    monkeypatch.setattr(comfy, "extract_output_items", fake_items)
    monkeypatch.setattr(comfy, "download_view", fake_download)
    dest, seed = comfy.render_h3_script(
        script_text,
        [ref],
        settings=make_settings(),
        duration_sec=10.0,
        aspect="16:9",
        dest=tmp_path / "clip.mp4",
    )
    assert dest.read_bytes() == b"mp4"
    assert isinstance(seed, int)
    # The verbatim script lands on the workflow's prompt primitive.
    found = False
    for node in captured["workflow"].values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if inputs.get("value") == script_text or inputs.get("prompt") == script_text:
            found = True
            break
    assert found, "the official H3-Context-IR script must reach the workflow verbatim"


def test_render_h3_script_fl2va_happy_path_uses_the_fl2va_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_text = _h3_script_file(tmp_path).read_text(encoding="utf-8")
    keyframe = _ref_image(tmp_path, "key.png")
    end_frame = _ref_image(tmp_path, "end.png")
    captured: dict[str, Any] = {}

    monkeypatch.setattr(comfy, "upload_image", lambda client, base_url, path: f"up_{Path(path).name}")
    monkeypatch.setattr(
        comfy, "queue_prompt",
        lambda client, base_url, workflow, client_id: captured.setdefault("workflow", workflow) or "p",
    )
    monkeypatch.setattr(comfy, "wait_for_completion", lambda client, base_url, prompt_id, *, client_id=None: {"outputs": {}})
    monkeypatch.setattr(
        comfy, "extract_output_items",
        lambda entry: [{"filename": "out.mp4", "subfolder": "", "type": "output"}],
    )
    monkeypatch.setattr(
        comfy, "download_view",
        lambda client, base_url, item, dest: (Path(dest).write_bytes(b"mp4"), Path(dest))[1],
    )
    dest, _seed = comfy.render_h3_script(
        script_text,
        [keyframe, end_frame],
        settings=make_settings(),
        fl2va=True,
        dest=tmp_path / "clip.mp4",
    )
    assert dest.exists()
    # FL2VA's Auto-FLF2V: the end frame is wired as last_frame on both i2v nodes.
    last_frame_wired = False
    for node in captured["workflow"].values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if "last_frame" in inputs:
            last_frame_wired = True
            break
    assert last_frame_wired


# ---------------------------------------------------------------------------
# h3_native alignment lines (I2VA single-reference / Auto-FLF2V marks) and
# the --upscale/--no-upscale decoupling (S2)
# ---------------------------------------------------------------------------


def _h3_workflow_prompt(workflow: dict[str, Any]) -> str:
    """The prompt as submitted to ComfyUI (both H3 i2v nodes share it)."""
    nodes = comfy.find_nodes_by_class(workflow, "MiniMaxH3ImageToVideo")
    assert len(nodes) == 2
    return workflow[nodes[0]]["inputs"]["prompt"]


def test_render_clips_h3_native_i2va_prepends_the_alignment_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The h3_native I2VA route (single keyframe, no end image) prepends the
    official single-reference anchor: ``<Picture 1> (from [Shot 1])`` fully
    referenced at 0.00 s, then a blank line, then the H3-Context-IR script."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    project, manifest = _clips_project(tmp_path, name="i2va-align")
    manifest.dialogue_engine = "h3_native"
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    prompt = _h3_workflow_prompt(state["workflows"][0])
    assert prompt.startswith(
        "For the target video, at 0.00 seconds into the target video, "
        "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    )
    assert "integrated_multimodal_description:" in prompt


def test_render_clips_h3_native_fl2va_alignment_line_names_both_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Auto-FLF2V route (end image on disk) swaps the single-reference
    anchor for the start/end second marks: Picture 1 at 0.00 s, Picture 2 at
    the clip's duration mark (scene 1 plans 2.0 s -> ``2.00-second``)."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    project, manifest = _clips_project(
        tmp_path, name="fl2va-align", end_image_path="01_images/scene_01_end.png"
    )
    (project / "01_images" / "scene_01_end.png").write_bytes(png_bytes())
    manifest.dialogue_engine = "h3_native"
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    prompt = _h3_workflow_prompt(state["workflows"][0])
    assert prompt.startswith(
        "How the reference pictures align with the target video — "
        "Picture 1 (from Shot 1) aligns with the 0.00-second mark of "
        "the target video; Picture 2 (from Shot 1) aligns with the "
        "2.00-second mark of the target video.\n\n"
    )


def test_render_clips_tts_mode_carries_no_alignment_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backward compatibility: the tts engine never sees an alignment line —
    the H3-Context-IR anchors exist only for h3_native multi-shot blocks."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    project, manifest = _clips_project(tmp_path, name="tts-noalign")
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    prompt = _h3_workflow_prompt(state["workflows"][0])
    assert "fully referenced" not in prompt
    assert "aligns with the" not in prompt
    # The tts prompt is the plain visual direction + Audio guard clause.
    assert prompt.startswith("Slow push-in on the face")


def test_render_clips_upscale_decouples_latent_upscale_from_hq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--upscale/--no-upscale`` decouple the native latent upscale from
    ``--hq``: the fast route with ``upscale=True`` keeps the turbo LoRA but
    forces the 1.5x refine pass ON; ``--hq`` with ``upscale=False`` keeps the
    full-quality 20-step route but forces the refine pass OFF (factor 1.0)."""
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    # Fast route + forced upscale: turbo ON, latent upscale ON, factor 1.5.
    project, manifest = _clips_project(tmp_path, name="fast-up")
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        hq=False,
        upscale=True,
    )
    workflow = state["workflows"][0]
    turbo = comfy.find_nodes_by_title(workflow, "Boolean (Turbo mode)")
    assert workflow[turbo[0]]["inputs"]["value"] is True
    upscale = comfy.find_nodes_by_title(workflow, "Boolean (enable latent upscale)")
    assert workflow[upscale[0]]["inputs"]["value"] is True
    factor = comfy.find_nodes_by_title(workflow, "Float (upscale factor)")
    assert workflow[factor[0]]["inputs"]["value"] == 1.5
    # HQ + forced no-upscale: turbo OFF, latent upscale OFF, factor 1.0.
    project2, manifest2 = _clips_project(tmp_path, name="hq-noup")
    client2, state2 = make_comfy_mock(view_content=b"mp4-bytes")
    comfy.render_clips(
        project2,
        manifest2,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client2,
        scene=1,
        hq=True,
        upscale=False,
    )
    workflow2 = state2["workflows"][0]
    turbo2 = comfy.find_nodes_by_title(workflow2, "Boolean (Turbo mode)")
    assert workflow2[turbo2[0]]["inputs"]["value"] is False
    upscale2 = comfy.find_nodes_by_title(workflow2, "Boolean (enable latent upscale)")
    assert workflow2[upscale2[0]]["inputs"]["value"] is False
    factor2 = comfy.find_nodes_by_title(workflow2, "Float (upscale factor)")
    assert workflow2[factor2[0]]["inputs"]["value"] == 1.0


def test_render_and_assemble_help_advertise_the_new_flags() -> None:
    """The CLI surfaces the decoupled upscale and the clean-audio flag."""
    from typer.testing import CliRunner

    render_help = CliRunner().invoke(cli.app, ["render", "--help"])
    assert render_help.exit_code == 0
    assert "--upscale" in render_help.output
    assert "--no-upscale" in render_help.output
    assemble_help = CliRunner().invoke(cli.app, ["assemble", "--help"])
    assert assemble_help.exit_code == 0
    assert "--no-music" in assemble_help.output
