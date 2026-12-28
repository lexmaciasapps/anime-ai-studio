"""Bloque 6 tests: "Calidad Cine Pro / Estilo Seedance".

Covers (mocked httpx/subprocess/soundfile only: no GPU, no real network):
  S1 schemas: aspect_ratio ("9:16"/"16:9"), style_mode ("story"/"trailer") and
     per-scene foley_status/foley_path, 100% backward compatible with old files.
  S2 prompts/director: TRAILER_STYLE_RULES 35mm aesthetic, trailer + 16:9
     instruction plumbing through generate_manifest/_build_user_prompt.
  S3 comfy: patch_wan_i2v_workflow(hq=True) against the REAL Wan workflow JSON
     (master switch OFF, 4-step LoRAs zeroed, 20 steps / CFG 3.5 / split 10),
     patch_mmaudio_workflow against the REAL MMAudio workflow JSON, and
     render_foley end-to-end (upload -> queue -> history -> /view download,
     manifest persistence, selection semantics).
  S4 assemble: foley layer replaces the synthetic cut whooshes, cinema grade
     on/off, voice clarity EQ, 1920x1080 output for 16:9 reels.
  S5 subtitles: 16:9 ASS geometry (PlayRes 1920x1080, Hook MarginV=90,
     Captions Fontsize=58 MarginV=80).
  S6 cli/mcp: `studio foley`, --hq, --style/--aspect, --no-cinema-grade, the
     build foley hook and the generate_foley MCP tool (VRAM freed on failure).
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from studio import cli, comfy, prompts
from studio.config import Settings
from studio.director import _build_user_prompt
from studio.schemas import ProjectManifest
from studio.subtitles import _render_ass

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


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
    """Valid manifest: 4 scenes summing to 15.0s (Bloque 6 defaults)."""
    base: dict[str, Any] = {
        "project_id": "cinema_pro_test",
        "title": "Cinema Pro Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Who survives the storm?",
        "caption": "A dark fantasy reel built for the Bloque 6 suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "epic dark fantasy film score, gothic choir, 72 BPM",
        "cta_comment_question": "Who would win?",
        "characters": [],
        "scenes": [scene_dict(1), scene_dict(2), scene_dict(3), scene_dict(4)],
    }
    base.update(overrides)
    return base


def write_project(tmp_path: Path, data: dict, *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    project_dir.mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def nodes_of(workflow: dict, class_type: str) -> list[str]:
    return [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


# ---------------------------------------------------------------------------
# S1 — schemas: aspect_ratio, style_mode, foley fields, backward compatibility
# ---------------------------------------------------------------------------


def test_legacy_manifest_loads_with_bloque6_defaults() -> None:
    """A manifest without any Bloque 6 field still validates (defaults win)."""
    manifest = ProjectManifest.model_validate(manifest_dict())
    assert manifest.aspect_ratio == "9:16"
    assert manifest.style_mode == "story"
    for scene in manifest.scenes:
        assert scene.foley_status == "pending"
        assert scene.foley_path is None


def test_trailer_widescreen_manifest_validates() -> None:
    data = manifest_dict(aspect_ratio="16:9", style_mode="trailer")
    data["scenes"][0]["foley_path"] = "03_audio/scene_01_foley.mp3"
    data["scenes"][0]["foley_status"] = "rendered"
    manifest = ProjectManifest.model_validate(data)
    assert manifest.aspect_ratio == "16:9"
    assert manifest.style_mode == "trailer"
    assert manifest.scenes[0].foley_path == "03_audio/scene_01_foley.mp3"
    assert manifest.scenes[0].foley_status == "rendered"


def test_aspect_and_style_reject_unknown_values() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(manifest_dict(aspect_ratio="4:3"))
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(manifest_dict(style_mode="cinematic"))


# ---------------------------------------------------------------------------
# S2 — prompts/director: trailer style + aspect plumbing
# ---------------------------------------------------------------------------


def test_trailer_style_rules_carry_the_35mm_aesthetic() -> None:
    rules = prompts.TRAILER_STYLE_RULES.lower()
    for fragment in (
        "35mm",
        "volumetric dust",
        "stormy rim",
        "anamorphic",
        "weathered",
    ):
        assert fragment in rules, f"missing trailer aesthetic fragment: {fragment}"
    # Pure-action share and iconic-phrase budget must be explicit.
    assert "50-70%" in prompts.TRAILER_STYLE_RULES
    assert "sfx_cue" in prompts.TRAILER_STYLE_RULES


def test_trailer_style_rules_forbid_ragdoll_choreography() -> None:
    """adult_gon_vs_meruem v3 audit: upside-down flips render as frozen
    ragdoll poses and two fighters running side by side collapse the sacred
    180-degree axis into one merged blob — both are explicitly forbidden."""
    lowered = prompts.TRAILER_STYLE_RULES.lower()
    assert "upside-down flip" in lowered
    assert "running side by side" in lowered
    assert "frozen" in lowered
    assert "180-degree axis" in lowered


def test_trailer_style_rules_carry_three_act_architecture() -> None:
    """adult_gon_vs_meruem v3 audit: the trailer stacked threats and burned
    the signature attack early — the rules now pin the three-act budget
    (villain's domain 25-30% / turn+escalation 40-45% / single climax
    25-30%) and reserve the signature attack for Act 3."""
    rules = " ".join(prompts.TRAILER_STYLE_RULES.split())
    assert "THREE-ACT NARRATIVE ARCHITECTURE" in rules
    assert "ACT 1 — THE VILLAIN'S DOMAIN (25-30% of the scenes)" in rules
    assert "ACT 2 — THE TURN + ESCALATION (40-45%)" in rules
    assert "ACT 3 — THE SINGLE CLIMAX (25-30%)" in rules
    assert "signature/ultimate attack is ALWAYS saved for Act 3" in rules
    # v2v keeps the source chronology: acts are cast, never reordered.
    assert "never reorder shots" in rules


def test_trailer_style_rules_carry_80_20_shot_rule() -> None:
    """75-85% single-character/empty scenes, at most 3-5 cleanly separated
    two-character scenes, canonical [fighter_1, fighter_2] order with
    picture 1 LEFT / picture 2 RIGHT, and shot_type always filled."""
    rules = " ".join(prompts.TRAILER_STYLE_RULES.split())
    assert "80/20 SHOT RULE" in rules
    assert "75-85% of the scenes are SINGLE-character or EMPTY" in rules
    assert "At most 3-5 TWO-character scenes" in rules
    assert "never back-to-back" in rules
    assert "[fighter_1, fighter_2] order" in rules
    assert "picture 1 is framed on screen LEFT, picture 2 on screen RIGHT" in rules
    assert "shot_type is ALWAYS filled on EVERY scene" in rules


def test_trailer_style_rules_pins_varied_rhythm_bands() -> None:
    """The audit trailer ran a metronome: bands tighten to 1.5-2.1 s impacts
    / 2.2-2.8 s dialogue and no duration may repeat more than 3 scenes in a
    row."""
    rules = " ".join(prompts.TRAILER_STYLE_RULES.split())
    assert "dashes / attacks / impacts 1.5-2.1 s" in rules
    assert "iconic dialogue beats 2.2-2.8 s" in rules
    assert "never repeat the same duration_sec for more than 3 consecutive scenes" in rules


def test_user_prompt_requests_widescreen_and_trailer_mode() -> None:
    text = _build_user_prompt(
        "epic battle", "en", 30, "epic_battle", style_mode="trailer", aspect_ratio="16:9"
    ).lower()
    assert "16:9" in text
    assert "trailer" in text
    # The story-mode default prompt must NOT mention either instruction.
    default_text = _build_user_prompt("epic battle", "en", 30, "epic_battle").lower()
    assert "16:9" not in default_text
    assert "trailer" not in default_text


# ---------------------------------------------------------------------------
# S3 — comfy: Wan HQ patch + MMAudio patch + render_foley
# ---------------------------------------------------------------------------


def _patched_wan(hq: bool) -> dict:
    workflow = comfy.load_workflow(comfy.WAN_WORKFLOW)
    return comfy.patch_wan_i2v_workflow(
        workflow,
        image="key.png",
        motion_prompt="slow push in",
        width=720,
        height=1280,
        duration_sec=4.0,
        seed=11,
        hq=hq,
    )


def test_wan_hq_mode_pins_the_full_quality_route() -> None:
    workflow = comfy.load_workflow(comfy.WAN_WORKFLOW)
    original = json.loads(json.dumps(workflow))
    patched = _patched_wan(hq=True)
    # The input workflow is never mutated (deepcopy contract).
    assert workflow == original
    # 1. the master "Enable 4steps LoRA?" boolean is OFF.
    masters = comfy.find_nodes_by_class(patched, "PrimitiveBoolean")
    master = [
        nid for nid in masters
        if (patched[nid].get("_meta") or {}).get("title") == "Enable 4steps LoRA?"
    ]
    assert len(master) == 1
    assert patched[master[0]]["inputs"]["value"] is False
    # 2. both lightx2v 4-step LoRAs are zeroed anyway.
    loras = comfy.find_nodes_by_class(patched, "LoraLoaderModelOnly")
    turbo = [
        nid for nid in loras
        if "lightx2v" in str(patched[nid]["inputs"].get("lora_name", ""))
    ]
    assert len(turbo) == 2
    for nid in turbo:
        assert patched[nid]["inputs"]["strength_model"] == 0.0
    # 3. the on_false primitives hold the HQ route: 20 steps / CFG 3.5 / split 10.
    switches = {
        (patched[nid].get("_meta") or {}).get("title"): nid
        for nid in comfy.find_nodes_by_class(patched, "ComfySwitchNode")
    }
    expected = {"Switch (Steps)": 20, "Switch (CFG)": 3.5, "Switch (Split Step)": 10}
    for title, value in expected.items():
        on_false = comfy._link_target(patched[switches[title]]["inputs"]["on_false"])
        assert patched[on_false]["inputs"]["value"] == value, title


def test_wan_default_mode_keeps_the_committed_workflow_untouched() -> None:
    """hq=False must not rewrite any sampling primitive (backward compatibility)."""
    patched = _patched_wan(hq=False)
    loras = comfy.find_nodes_by_class(patched, "LoraLoaderModelOnly")
    for nid in loras:
        # Strengths keep their committed values (never zeroed on the fast route).
        assert patched[nid]["inputs"]["strength_model"] != 0.0
    steps_id = comfy.find_nodes_by_title(patched, "Float (Duration)")[0]
    assert patched[steps_id]["inputs"]["value"] == 4.0


def test_patch_mmaudio_workflow_targets_real_nodes() -> None:
    workflow = comfy.load_workflow(comfy.MMAUDIO_WORKFLOW)
    original = json.loads(json.dumps(workflow))
    patched = comfy.patch_mmaudio_workflow(
        workflow,
        video="scene_01.mp4",
        prompt="clashing steel katana blades, roaring battlefield wind",
        duration_sec=4.25,
        seed=99,
    )
    assert workflow == original  # deepcopy contract
    loader = comfy._require_single(patched, "VHS_LoadVideo")
    sampler = comfy._require_single(patched, "MMAudioSampler")
    assert patched[loader]["inputs"]["video"] == "scene_01.mp4"
    assert (
        patched[sampler]["inputs"]["prompt"]
        == "clashing steel katana blades, roaring battlefield wind"
    )
    # The negative guard keeps music/voice out of the foley bed.
    assert "music" in patched[sampler]["inputs"]["negative_prompt"]
    assert "speech" in patched[sampler]["inputs"]["negative_prompt"]
    # The literal clip duration REPLACES the VHS_VideoInfo link.
    assert patched[sampler]["inputs"]["duration"] == 4.25
    assert patched[sampler]["inputs"]["seed"] == 99


def test_mmaudio_negative_blocks_the_v3_sharp_artifacts() -> None:
    """adult_gon_vs_meruem v3 audit: the foley bed kept hallucinating sharp
    artifacts that pierce the -14 LUFS mix (steam hiss, kettle whistle,
    applause, machine-gun bursts, static) — every one of them now rides the
    MMAudio negative prompt."""
    for token in (
        "steam hiss",
        "kettle whistle",
        "sharp screech",
        "applause",
        "clapping",
        "machine gun",
        "repetitive clicking",
        "static noise",
    ):
        assert token in comfy.MMAUDIO_NEGATIVE_PROMPT, token


class _FakeCompleted:
    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode


def make_foley_mock(
    *, filename: str = "foley_out.mp3", content: bytes = b"foley-bytes"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view for MMAudio foley."""
    state: dict[str, Any] = {"prompts": 0, "workflows": [], "uploads": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"].append(request.url.params.get("name") or "clip.mp4")
            return httpx.Response(200, json={"name": "scene_clip.mp4", "subfolder": ""})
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
                            "107": {
                                "audio": [
                                    {
                                        "filename": filename,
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
            return httpx.Response(200, content=content)
        return httpx.Response(404, json={"error": f"unexpected {path}"})

    return httpx.Client(transport=httpx.MockTransport(handler)), state


def _foley_project(tmp_path: Path, *, data: dict | None = None) -> Path:
    """Project dir with real clip files on disk for every scene."""
    payload = data or manifest_dict()
    project_dir = tmp_path / "foley_proj"
    (project_dir / "02_clips").mkdir(parents=True)
    (project_dir / "03_audio").mkdir(parents=True)
    for scene in payload["scenes"]:
        scene.setdefault("clip_path", f"02_clips/scene_{scene['scene_id']:02d}.mp4")
        clip = project_dir / scene["clip_path"]
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"clip-bytes")
    (project_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return project_dir


@pytest.fixture()
def fake_ffprobe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every ffprobe probe reports a 4.0s clip (deterministic durations)."""

    def run(args, **kwargs):
        return _FakeCompleted(json.dumps({"format": {"duration": "4.000"}}))

    monkeypatch.setattr(comfy.subprocess, "run", run)


def test_render_foley_without_workflow_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: None)
    project_dir = _foley_project(tmp_path)
    results = comfy.render_foley(
        project_dir, settings=make_settings(comfyui_url=DEAD_COMFYUI_URL)
    )
    assert results == []


def test_render_foley_end_to_end_persists_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_ffprobe: None
) -> None:
    project_dir = _foley_project(tmp_path)
    client, state = make_foley_mock()
    # skip_voiced=False: the fixture scenes are voiced (narration_text set)
    # and this test pins the MMAudio render path itself; the voiced-scene
    # gate has its own test below.
    results = comfy.render_foley(
        project_dir,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        skip_voiced=False,
    )
    assert [result.status for result in results] == ["rendered"] * 4
    # The foley lands next to the narration with the server's real extension.
    foley = project_dir / "03_audio" / "scene_01_foley.mp3"
    assert foley.is_file()
    assert foley.read_bytes() == b"foley-bytes"
    manifest = ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    assert manifest.scenes[0].foley_path == "03_audio/scene_01_foley.mp3"
    assert manifest.scenes[0].foley_status == "rendered"
    # The submitted workflow carries the uploaded clip, the sfx_cue prompt and
    # the measured literal duration (not the VHS_VideoInfo link).
    sent = state["workflows"][0]
    loader = comfy._require_single(sent, "VHS_LoadVideo")
    sampler = comfy._require_single(sent, "MMAudioSampler")
    assert sent[loader]["inputs"]["video"] == "scene_clip.mp4"
    assert sent[sampler]["inputs"]["prompt"] == manifest.scenes[0].sfx_cue
    assert sent[sampler]["inputs"]["duration"] == 4.0
    assert isinstance(sent[sampler]["inputs"]["seed"], int)


def test_render_foley_skips_rendered_and_clipless_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_ffprobe: None
) -> None:
    data = manifest_dict()
    data["scenes"][0]["foley_status"] = "rendered"
    data["scenes"][2]["clip_path"] = "02_clips/scene_03.mp4"
    project_dir = _foley_project(tmp_path, data=data)
    (project_dir / "02_clips" / "scene_03.mp4").unlink()  # scene 3: no clip
    client, state = make_foley_mock()
    results = comfy.render_foley(
        project_dir,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        skip_voiced=False,  # selection logic only; the voiced gate is separate
    )
    by_id = {result.scene_id: result for result in results}
    assert by_id[1].status == "skipped"  # already rendered
    assert by_id[2].status == "rendered"  # pending + clip on disk
    # Batch selection filters clip-less scenes out (select_scenes path_attr).
    assert by_id[3].status == "skipped"
    # Scenes 2 and 4 are the only pending ones with a clip on disk.
    assert state["prompts"] == 2


def test_render_foley_scene_ids_override_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_ffprobe: None
) -> None:
    data = manifest_dict()
    for scene in data["scenes"]:
        scene["foley_status"] = "rendered"
    project_dir = _foley_project(tmp_path, data=data)
    (project_dir / "02_clips" / "scene_03.mp4").unlink()  # scene 3: no clip
    client, state = make_foley_mock()
    results = comfy.render_foley(
        project_dir,
        scene_ids=[2, 3],
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        skip_voiced=False,  # scene_ids/clipless logic only; voiced gate separate
    )
    by_id = {result.scene_id: result for result in results}
    assert by_id[2].status == "rendered"  # forced despite "rendered"
    assert by_id[3].status == "skipped"  # explicit id without a clip
    assert "no clip on disk" in by_id[3].detail
    assert by_id[1].status == "skipped"
    assert state["prompts"] == 1


def test_render_foley_rejects_unknown_scene_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _foley_project(tmp_path)
    with pytest.raises(ValueError, match="do not exist"):
        comfy.render_foley(
            project_dir,
            scene_ids=[99],
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        )


def test_render_foley_skip_voiced_default_protects_narration_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_ffprobe: None
) -> None:
    """skip_voiced=True (default) never runs MMAudio over voiced scenes:
    Synchformer reads the narration's own speech as motion and hallucinates
    phantom vocal foley over it ("I bet" / "like sugar" artifacts). Voiced
    scenes report skipped; silent scenes still render."""
    data = manifest_dict(
        scenes=[
            scene_dict(1),  # voiced
            scene_dict(2, narration_text=""),  # silent
            scene_dict(3, narration_text=""),  # silent
            scene_dict(4),  # voiced
        ]
    )
    project_dir = _foley_project(tmp_path, data=data)
    client, state = make_foley_mock()
    results = comfy.render_foley(
        project_dir,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    by_id = {result.scene_id: result for result in results}
    assert by_id[1].status == "skipped"
    assert "voiced scene" in by_id[1].detail
    assert by_id[4].status == "skipped"
    assert "voiced scene" in by_id[4].detail
    assert by_id[2].status == "rendered"
    assert by_id[3].status == "rendered"
    # Only the two silent scenes reached the GPU.
    assert state["prompts"] == 2


def test_render_foley_skip_voiced_false_renders_voiced_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_ffprobe: None
) -> None:
    """The explicit opt-out keeps the old render-everything behavior for
    callers that want MMAudio over a voiced scene."""
    data = manifest_dict(
        scenes=[
            scene_dict(1),
            scene_dict(2, narration_text=""),
            scene_dict(3),
            scene_dict(4),
        ]
    )
    project_dir = _foley_project(tmp_path, data=data)
    client, state = make_foley_mock()
    results = comfy.render_foley(
        project_dir,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        skip_voiced=False,
    )
    by_id = {result.scene_id: result for result in results}
    assert by_id[1].status == "rendered"
    assert by_id[4].status == "rendered"
    assert state["prompts"] == 4


# ---------------------------------------------------------------------------
# S4 — assemble: foley layer, cinema grade, voice EQ, 16:9 output
# ---------------------------------------------------------------------------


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


def _make_assemble_project(
    tmp_path: Path,
    *,
    manifest_overrides: dict | None = None,
    foley_scenes: list[int] = (),
    impact_last: bool = False,
) -> Path:
    data = manifest_dict(**(manifest_overrides or {}))
    for scene in data["scenes"]:
        scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
        scene["audio_path"] = f"03_audio/scene_{scene['scene_id']:02d}.wav"
    if impact_last:
        # sfx_cue/motion_prompt keywords mark impact/climax beats (_ScenePlan).
        data["scenes"][-1]["sfx_cue"] = "climax: the katana blade shatters, deep boom"
    project_dir = tmp_path / "assemble_proj"
    for subdir in ("02_clips", "03_audio", "04_subtitles", "05_output"):
        (project_dir / subdir).mkdir(parents=True)
    for scene in data["scenes"]:
        (project_dir / scene["clip_path"]).write_bytes(b"clip")
        (project_dir / scene["audio_path"]).write_bytes(b"wav")
    (project_dir / "04_subtitles" / "captions.ass").write_text(
        "[Script Info]\n", encoding="utf-8"
    )
    for scene_id in foley_scenes:
        foley = project_dir / "03_audio" / f"scene_{scene_id:02d}_foley.mp3"
        foley.write_bytes(b"foley")
        data["scenes"][scene_id - 1]["foley_path"] = f"03_audio/{foley.name}"
        data["scenes"][scene_id - 1]["foley_status"] = "rendered"
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def test_assemble_foley_layer_replaces_entire_synthetic_bed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(
        tmp_path, foley_scenes=[1, 2, 3, 4], impact_last=True
    )
    env = _assemble_env(monkeypatch, audio_durations={"scene_01.wav": 3.0})
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    # The foley bed exists, trimmed to 0.55 (Cinema v6: 0.22 drowned the
    # sword cuts) and delayed onto each scene start.
    assert "[foleybed]" in graph
    assert "volume=0.55," in graph
    assert "volume=0.65," not in graph  # the old loud gain must not leak
    assert "volume=0.45," not in graph  # the levi_vs_beast_v4 gain must not leak
    assert "volume=0.22," not in graph  # the v5 muzzle gain must not leak
    # The foley bed is spectrally shaped before the mix: Cinema v6 opens a
    # WIDEBAND cinema chain (50 Hz - 10 kHz) so the sub-graves of impacts/
    # roars and the metallic edge of blades/ODM gas survive, with a soft
    # -2 dB notch at 2.5 kHz opening the vocal band and alimiter=0.88
    # stopping the bed saturating the voice/music mix.
    assert (
        "highpass=f=50,lowpass=f=10000,"
        "equalizer=f=2500:t=q:w=1.2:g=-2.0,alimiter=limit=0.88," in graph
    )
    assert "highpass=f=120,lowpass=f=4500" not in graph  # v5 muzzle band gone
    assert "highpass=f=40,lowpass=f=10000," not in graph  # old wide band gone
    # Scenes are 5.0s each: foley 2/3/4 start at 5s/10s/15s.
    assert "adelay=5000:all=1" in graph
    assert "adelay=10000:all=1" in graph
    assert "adelay=15000:all=1" in graph
    # Bloque 7 "Audio Limpio": when foley exists the WHOLE synthetic bed is
    # dropped — no cut whooshes AND no 55 Hz impacts (foley owns the design).
    assert "volume=0.18," not in graph
    assert "volume=0.9," not in graph
    assert "[sfxbed]" not in graph
    # 3-way final mix: voice + twice-ducked music + the DUCKED foley copy
    # (Cinema v6: hard voice-side duck on the foley, then the SFX peaks duck
    # the score a second time).
    assert "[ca_mix][ducked][foley_mix]amix=inputs=3" in graph


def test_foley_volume_rides_a_present_gain() -> None:
    """MMAudio foley sits BETWEEN voice and music at a present 0.55 gain:
    the v5 0.22 + narrow band drowned the sword cuts and roars of the
    levi_vs_beast_v5 follow-up audit — the hard voice-side duck (not a
    muzzle on the bed) is what keeps the layers apart."""
    from studio import assemble as assemble_module

    assert assemble_module.FOLEY_VOLUME == 0.55


def test_assemble_without_foley_keeps_synthetic_whooshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch, audio_durations={"scene_01.wav": 3.0})
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[foleybed]" not in graph
    assert "volume=0.18," in graph  # whoosh fallback intact
    assert "[ca_mix][ducked][sfxbed]amix=inputs=3" in graph


def test_assemble_cinema_grade_default_on_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    env.assemble.render_final(project_dir)
    graph = env.ffmpeg_calls[0]
    graph = graph[graph.index("-filter_complex") + 1]
    # Default: the 35mm grade runs BEFORE the subtitle burn.
    assert "eq=contrast=1.05:saturation=0.92" in graph
    assert "vignette=PI/5" in graph
    assert "noise=alls=2:allf=t+u" in graph
    assert re.search(r"\[cgrade\]ass=", graph)
    # Opt-out: no grade at all, subtitles burn straight from the concat.
    env2 = _assemble_env(monkeypatch)
    env2.assemble.render_final(project_dir, cinema_grade=False)
    graph2 = env2.ffmpeg_calls[0]
    graph2 = graph2[graph2.index("-filter_complex") + 1]
    assert "vignette" not in graph2
    assert re.search(r"\[cv\]ass=", graph2)


def test_assemble_voice_clarity_eq_before_ducking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[ca]highpass=f=85,equalizer=f=3000:t=q:w=1.5:g=2.0[ca_eq]" in graph
    assert "[ca_eq]asplit=2[ca_sc][ca_mix]" in graph


def test_assemble_16_9_renders_widescreen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(
        tmp_path, manifest_overrides={"aspect_ratio": "16:9"}
    )
    env = _assemble_env(monkeypatch)
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "scale=1920:1080:force_original_aspect_ratio=increase" in graph
    assert "crop=1920:1080" in graph


# ---------------------------------------------------------------------------
# S5 — subtitles: 16:9 ASS geometry
# ---------------------------------------------------------------------------


def test_ass_16_9_landscape_geometry() -> None:
    manifest = ProjectManifest.model_validate(
        manifest_dict(aspect_ratio="16:9", style_mode="trailer")
    )
    ass = _render_ass(manifest, "TestFont", [])
    assert "PlayResX: 1920" in ass
    assert "PlayResY: 1080" in ass
    hook = next(line for line in ass.splitlines() if line.startswith("Style: Hook"))
    hfields = hook.split(",")
    assert hfields[21] == "90"  # MarginV
    captions = next(line for line in ass.splitlines() if line.startswith("Style: Captions"))
    cfields = captions.split(",")
    assert cfields[2] == "58"  # Fontsize
    assert cfields[21] == "80"  # MarginV


def test_ass_9_16_geometry_unchanged() -> None:
    manifest = ProjectManifest.model_validate(manifest_dict())
    ass = _render_ass(manifest, "TestFont", [])
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    hook = next(line for line in ass.splitlines() if line.startswith("Style: Hook"))
    assert hook.split(",")[21] == "210"
    captions = next(line for line in ass.splitlines() if line.startswith("Style: Captions"))
    cfields = captions.split(",")
    assert cfields[2] == "76"
    assert cfields[21] == "480"


# ---------------------------------------------------------------------------
# S6 — cli/mcp: foley command, new flags, build hook, generate_foley tool
# ---------------------------------------------------------------------------


def test_cli_registers_foley_command() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "foley" in result.output


def test_cli_new_exposes_style_and_aspect() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["new", "--help"])
    assert result.exit_code == 0
    assert "--style" in result.output
    assert "--aspect" in result.output


def test_cli_render_and_build_expose_hq() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0, command
        assert "--hq" in result.output, command


def test_cli_assemble_and_build_expose_no_cinema_grade() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("assemble", "build"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0, command
        assert "--no-cinema-grade" in result.output, command


def test_cli_foley_command_wires_render_and_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    project_dir = _foley_project(tmp_path)
    rendered: list[dict] = []
    freed: list[dict] = []
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json"))
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: True)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: freed.append(kw) or True)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )

    def fake_render_foley(project, **kwargs):
        rendered.append(kwargs)
        return []

    monkeypatch.setattr(comfy, "render_foley", fake_render_foley)
    result = CliRunner().invoke(cli.app, ["foley", str(project_dir), "--scene", "2"])
    assert result.exit_code == 0, result.output
    assert len(rendered) == 1
    assert rendered[0]["scene_ids"] == [2]
    assert len(freed) == 1


def test_build_skips_foley_when_workflow_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    calls: list[str] = []
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: None)
    monkeypatch.setattr(cli, "render", lambda *a, **kw: calls.append("render"))
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append("assemble"))
    cli.build(project_dir, stage_all=False, no_unload=False)
    assert "foley" not in calls
    # Cinema v5 order: images -> tts -> clips -> foley (skipped) -> music.
    assert calls == ["render", "tts", "render", "music", "subtitles", "assemble"]


def test_mcp_registers_generate_foley() -> None:
    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "generate_foley" in names


def _mcp_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from studio import mcp_server

    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(json.dumps(manifest_dict()), encoding="utf-8")
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    return projects


def test_mcp_generate_foley_without_workflow_returns_detail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import comfy, mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: None)
    result = mcp_server.generate_foley("ep1")
    assert result["foley"] == []
    assert "MMAudio" in result["detail"]


def test_mcp_generate_foley_frees_vram_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import comfy, mcp_server, vram

    _mcp_projects(monkeypatch, tmp_path)
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    freed: list[dict] = []
    closed: list[bool] = []
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: freed.append(kw))
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: closed.append(True))
    )

    def boom(*args, **kwargs):
        raise RuntimeError("foley exploded")

    monkeypatch.setattr(comfy, "render_foley", boom)
    with pytest.raises(RuntimeError, match="foley exploded"):
        mcp_server.generate_foley("ep1")
    assert closed == [True]
    assert len(freed) == 1


def test_mcp_create_episode_rejects_unknown_style_or_aspect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="style"):
        mcp_server.create_episode("idea", style="cinematic")
    with pytest.raises(ValueError, match="aspect"):
        mcp_server.create_episode("idea", aspect="4:3")
