"""Cinema v5 upgrades suite (levi_vs_beast_v5 audit):

1. Foley ducking under the voice + anti-whisper guard + 9:16 letterbox warning.
2. Exact TTS -> clip timing (clips render at the narration length, no setpts
   slow-motion) + build order tts-before-clips.
3. Numeric style bibles (--style-bible) across Director / Gemini / CLI / MCP.
4. Optional headless body-sheet support in MiniMax H3 Ref2VA.

Fully hermetic: no GPU, no network, no LLM. Helpers are self-contained on
purpose (the suite has no conftest.py and no cross-file test imports).
"""

from __future__ import annotations

import inspect
import json
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

from studio import assemble, cli, comfy, director, gemini_director, mcp_server
from studio.config import Settings
from studio.schemas import ProjectManifest
from studio.styles import list_style_bibles, load_style_bible

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _scene_dict(scene_id: int, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "scene_id": scene_id,
        "duration_sec": 4.0,
        "narration_text": f"line {scene_id}",
        "image_prompt": f"photorealistic dark rainy street scene {scene_id}",
        "motion_prompt": "slow push in through the rain",
        "camera_movement": "static",
        "sfx_cue": "heavy rain, distant thunder",
    }
    base.update(overrides)
    return base


def _manifest_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "project_id": "v5_test",
        "title": "Cinema V5 Test Reel",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "Who survives?",
        "caption": "A dark fantasy reel built for the test suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "dark ambient cinematic",
        "cta_comment_question": "Who would win?",
        "characters": ["Test Character"],
        "character_profiles": {"test_character": "young man, dark hair"},
        "scenes": [_scene_dict(index) for index in range(1, 5)],
    }
    base.update(overrides)
    return base


def _segment(index: int, duration: float = 4.0) -> dict[str, Any]:
    return {
        "index": index,
        "duration_sec": duration,
        "source_clip_path": f"00_source/seg_{index:02d}.mp4",
        "source_frame_path": f"00_source/frame_{index:02d}.png",
        "transcript_hint": "",
        "visual_hint": "",
    }


def _write_wav(path: Path, seconds: float, rate: int = 48000) -> None:
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(rate * seconds), dtype=np.float32), rate)


# ---------------------------------------------------------------------------
# 3. numeric style bibles — loader
# ---------------------------------------------------------------------------


def test_load_style_bible_empty_values_return_none() -> None:
    assert load_style_bible(None) is None
    assert load_style_bible("") is None
    assert load_style_bible("   ") is None
    assert load_style_bible("none") is None
    assert load_style_bible("NONE") is None


def test_load_style_bible_reads_the_bundled_dark_anime_35mm() -> None:
    content = load_style_bible("dark_anime_35mm")
    assert content is not None
    # The bible is NUMERIC: focal lengths, temperatures, ratios, percentages.
    assert re.search(r"\d+(\.\d+)?\s*mm", content)
    assert re.search(r"\d{4}\s*K", content)
    assert "35mm" in content


def test_dark_anime_35mm_is_listed_and_has_numeric_rules() -> None:
    assert "dark_anime_35mm" in list_style_bibles()
    content = load_style_bible("dark_anime_35mm")
    assert content is not None
    # Every rule line carries at least one number (no vague adjectives only).
    rule_lines = [
        line for line in content.splitlines() if line.strip().startswith("- ")
    ]
    assert rule_lines
    for line in rule_lines:
        assert re.search(r"\d", line), f"non-numeric rule line: {line}"


def test_load_style_bible_custom_file(tmp_path: Path) -> None:
    bible = tmp_path / "my_look.md"
    bible.write_text("SENTINEL_BIBLE: 85mm f/1.4, 3200K rim.", encoding="utf-8")
    assert load_style_bible(str(bible)) == bible.read_text(encoding="utf-8")


def test_load_style_bible_unknown_name_raises_with_available_list() -> None:
    with pytest.raises(ValueError, match="unknown style bible"):
        load_style_bible("does_not_exist_bible")


# ---------------------------------------------------------------------------
# 3. style bible prompt injection (local Director)
# ---------------------------------------------------------------------------


def test_director_user_prompt_embeds_style_bible(tmp_path: Path) -> None:
    bible = tmp_path / "look.md"
    bible.write_text("SENTINEL_BIBLE_RULE: 35mm f/1.8, 5600K key.", encoding="utf-8")
    prompt = director._build_user_prompt(
        "an idea", "en", 30, None, style_bible=str(bible)
    )
    assert "NUMERIC STYLE BIBLE" in prompt
    assert "SENTINEL_BIBLE_RULE" in prompt


def test_v2v_user_prompt_embeds_style_bible(tmp_path: Path) -> None:
    bible = tmp_path / "look.md"
    bible.write_text("SENTINEL_V2V_RULE: 24mm f/4, 1:8 key:fill.", encoding="utf-8")
    prompt = director._build_v2v_user_prompt(
        "an idea",
        [_segment(1)],
        "ja",
        None,
        "story",
        "9:16",
        "es",
        style_bible=str(bible),
    )
    assert "NUMERIC STYLE BIBLE" in prompt
    assert "SENTINEL_V2V_RULE" in prompt


def test_director_prompt_without_style_bible_has_no_bible_block() -> None:
    prompt = director._build_user_prompt("an idea", "en", 30, None)
    assert "NUMERIC STYLE BIBLE" not in prompt


def test_finalize_v2v_manifest_stamps_style_bible() -> None:
    payload = _manifest_dict()
    manifest = director._finalize_v2v_manifest(
        payload,
        [_segment(index) for index in range(1, 5)],
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path=None,
        style_bible="dark_anime_35mm",
    )
    assert manifest.style_bible == "dark_anime_35mm"


def test_finalize_v2v_manifest_style_bible_defaults_none() -> None:
    payload = _manifest_dict()
    manifest = director._finalize_v2v_manifest(
        payload,
        [_segment(index) for index in range(1, 5)],
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path=None,
    )
    assert manifest.style_bible is None


def test_project_manifest_style_bible_defaults_none() -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    assert manifest.style_bible is None


# ---------------------------------------------------------------------------
# 3. style bible — Gemini director prompts
# ---------------------------------------------------------------------------


def test_gemini_user_prompt_embeds_style_bible(tmp_path: Path) -> None:
    bible = tmp_path / "look.md"
    bible.write_text("SENTINEL_GEMINI_RULE: 85mm f/1.4, teal shadows.", encoding="utf-8")
    prompt = gemini_director._build_user_prompt(
        idea="an idea",
        language="ja",
        subtitle_language="es",
        style_mode="trailer",
        aspect_ratio="9:16",
        max_scenes=14,
        start=None,
        end=None,
        script=None,
        is_url=True,
        style_bible=str(bible),
    )
    assert "NUMERIC STYLE BIBLE" in prompt
    assert "SENTINEL_GEMINI_RULE" in prompt


def test_manual_plan_prompt_embeds_style_bible(tmp_path: Path) -> None:
    bible = tmp_path / "look.md"
    bible.write_text("SENTINEL_MANUAL_RULE: 35mm f/2.8, 2200K practicals.", encoding="utf-8")
    prompt = gemini_director.build_manual_plan_prompt(style_bible=str(bible))
    assert "SENTINEL_MANUAL_RULE" in prompt


def test_gemini_user_prompt_without_style_bible_has_no_bible_block() -> None:
    prompt = gemini_director._build_user_prompt(
        idea="an idea",
        language="ja",
        subtitle_language="es",
        style_mode="trailer",
        aspect_ratio="9:16",
        max_scenes=14,
        start=None,
        end=None,
        script=None,
        is_url=True,
    )
    assert "NUMERIC STYLE BIBLE" not in prompt


# ---------------------------------------------------------------------------
# 3. style bible — CLI / MCP wiring
# ---------------------------------------------------------------------------


def test_new_command_lists_style_bible_option() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["new", "--help"])
    assert result.exit_code == 0
    assert "--style-bible" in result.output


def test_from_video_command_lists_style_bible_option() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["from-video", "--help"])
    assert result.exit_code == 0
    assert "--style-bible" in result.output


def test_plan_prompt_command_lists_style_bible_option() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["plan-prompt", "--help"])
    assert result.exit_code == 0
    assert "--style-bible" in result.output


def test_mcp_create_episode_accepts_style_bible() -> None:
    params = inspect.signature(mcp_server.create_episode).parameters
    assert "style_bible" in params
    assert params["style_bible"].default == ""


def test_mcp_create_from_video_accepts_style_bible() -> None:
    params = inspect.signature(mcp_server.create_from_video).parameters
    assert "style_bible" in params
    assert params["style_bible"].default == ""


# ---------------------------------------------------------------------------
# 1. foley ducking under the voice + anti-whisper guard
# ---------------------------------------------------------------------------


def _graph_for_plan(tmp_path: Path, plan: list[assemble._ScenePlan]) -> str:
    _, graph, _ = assemble._build_graph(
        plan,
        total=sum(item.eff_dur for item in plan),
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
    )
    return graph


def _plan_item(tmp_path: Path, *, foley: Path | None = None) -> assemble._ScenePlan:
    clip = tmp_path / "c1.mp4"
    clip.write_bytes(b"clip")
    return assemble._ScenePlan(
        clip=clip, audio=None, clip_dur=5.0, eff_dur=5.0, foley=foley
    )


def test_build_graph_ducks_foley_under_the_voice(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # The voice is split THREE ways when a foley bed exists (music trigger,
    # a DEDICATED foley trigger, final mix). Cinema v6: the foley trigger
    # gets its own pad — no second-hand label reuse.
    assert "[ca_eq]asplit=3[ca_sc][ca_foley_sc][ca_mix]" in graph
    # The foley bed is ducked by the voice sidechain — bed FIRST, trigger
    # SECOND (sidechaincompress keeps the first stream).
    assert "[foleybed][ca_foley_sc]sidechaincompress=" in graph
    # The DUCKED foley copy rides the final mix (the raw bed never does).
    assert "[ca_mix][ducked][foley_mix]amix=inputs=3" in graph


def test_build_graph_foley_duck_is_the_hard_anti_whisper_ratio(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # Anti-whisper guard (Cinema v6): the foley duck is HARD under the voice
    # (threshold=0.05:ratio=8:attack=12:release=220) — with the wideband
    # 0.55-gain bed a gentle duck let the foley morph into a second vocal
    # track; the isolation now comes from the duck, not from muzzling the
    # bed. The ducked copy is split again so its peaks drive the music's
    # second, gentle duck stage.
    duck = graph.split("[foleybed][ca_foley_sc]sidechaincompress=")[1].split(
        "[foley_ducked]"
    )[0]
    assert duck == "threshold=0.05:ratio=8:attack=12:release=220"
    assert "[foley_ducked]asplit=2[foley_sc][foley_mix]" in graph


def test_build_graph_without_foley_keeps_the_two_way_split(tmp_path: Path) -> None:
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path)])
    assert "[ca_eq]asplit=2[ca_sc][ca_mix]" in graph
    assert "[ca_sc2]" not in graph
    assert "sidechaincompress" not in graph.split("[ducked]")[1]


# ---------------------------------------------------------------------------
# 1. 9:16 letterbox warning
# ---------------------------------------------------------------------------


def test_letterbox_warning_flags_portrait_and_passes_landscape() -> None:
    warning = assemble._letterbox_warning(1080, 1920)
    assert warning is not None
    assert "16:9" in warning
    assert "1080x608" in warning
    assert assemble._letterbox_warning(1920, 1080) is None


def test_render_final_warns_on_portrait_letterbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict(letterbox=True))
    monkeypatch.setattr(assemble, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(
        assemble,
        "plan_scenes",
        lambda _m, _d: [_plan_item(tmp_path)],
    )
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(
        assemble, "_build_graph", lambda *a, **k: ([], "", "[cv]")
    )
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda *a, **k: None)
    with pytest.warns(UserWarning, match="letterbox"):
        assemble.render_final(tmp_path)


def test_render_final_no_letterbox_warning_on_16_9(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = ProjectManifest.model_validate(
        _manifest_dict(letterbox=True, aspect_ratio="16:9")
    )
    monkeypatch.setattr(assemble, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(
        assemble,
        "plan_scenes",
        lambda _m, _d: [_plan_item(tmp_path)],
    )
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(
        assemble, "_build_graph", lambda *a, **k: ([], "", "[cv]")
    )
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda *a, **k: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # The music-fallback notice is an expected side effect of stubbing
        # ``_resolve_music`` to None here; this test pins the LETTERBOX
        # contract, so only that warning may turn into an error.
        warnings.filterwarnings("ignore", message="no music bed available")
        assemble.render_final(tmp_path)


# ---------------------------------------------------------------------------
# 2. exact TTS -> clip timing
# ---------------------------------------------------------------------------


def test_effective_clip_duration_falls_back_to_scene_duration(
    tmp_path: Path,
) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    assert comfy._effective_clip_duration(tmp_path, scene) == scene.duration_sec


def test_effective_clip_duration_uses_the_narration_wav(tmp_path: Path) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 5.0)
    # audio 5.0 s + the assembly tail (0.35 s) = 5.35 s: longer than the
    # planned scene (4.0 s) and below the 6.0 s cap, so the narration drives
    # the clip length and eff_dur == clip_dur (setpts ratio stays exactly 1.0).
    assert comfy._effective_clip_duration(tmp_path, scene) == pytest.approx(5.35)


def test_effective_clip_duration_never_shrinks_below_the_scene(tmp_path: Path) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 2.0)
    # audio 2.0 s + tail = 2.35 s is SHORTER than the planned 4.0 s scene:
    # the clip must keep the scene plan length. Shrinking below the scene
    # would truncate the scene and force a setpts slow-motion stretch.
    assert comfy._effective_clip_duration(tmp_path, scene) == pytest.approx(4.0)


def test_effective_clip_duration_capped_at_six_seconds(tmp_path: Path) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 7.0)
    # audio 7.0 s + tail = 7.35 s: past what the Wan 2.2 I2V workflow can
    # render in one pass, so the effective duration clamps at 6.0 s and the
    # assembly's setpts stretches the clip to cover the narration.
    assert comfy._effective_clip_duration(tmp_path, scene) == pytest.approx(6.0)


def test_effective_clip_duration_h3_cap_allows_long_narration(
    tmp_path: Path,
) -> None:
    """The MiniMax H3 routes pass ``max_duration=H3_MAX_CLIP_SEC`` (15.0 s):
    a native multi-shot block can carry narration well past the Wan 6.0 s
    single-pass cap without a setpts stretch."""
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 12.0)
    # audio 12.0 s + tail = 12.35 s: under the 15.0 s H3 block cap, so the
    # narration drives the clip length untouched.
    assert comfy._effective_clip_duration(
        tmp_path, scene, max_duration=comfy.H3_MAX_CLIP_SEC
    ) == pytest.approx(12.35)


def test_effective_clip_duration_h3_cap_clamps_at_fifteen(tmp_path: Path) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 20.0)
    # audio 20.0 s + tail: past even the 15.0 s native block ceiling.
    assert comfy._effective_clip_duration(
        tmp_path, scene, max_duration=comfy.H3_MAX_CLIP_SEC
    ) == pytest.approx(15.0)


def test_effective_clip_duration_missing_wav_falls_back(tmp_path: Path) -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"  # declared but NOT on disk
    assert comfy._effective_clip_duration(tmp_path, scene) == scene.duration_sec


def test_render_one_clip_sizes_the_workflow_to_the_narration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_render_one_clip hands the narration-derived duration to the workflow."""
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    scene.audio_path = "03_audio/scene_01.wav"
    # 5.0 s narration + 0.35 s tail = 5.35 s: above the 4.0 s scene and below
    # the 6.0 s cap, so the clamp keeps the narration-driven length.
    _write_wav(tmp_path / "03_audio" / "scene_01.wav", 5.0)
    keyframe = tmp_path / "01_images" / "scene_01.png"
    keyframe.parent.mkdir(parents=True)
    keyframe.write_bytes(b"png")

    captured: dict[str, Any] = {}

    def fake_patch(*args: Any, **kwargs: Any) -> dict:
        captured["duration_sec"] = kwargs["duration_sec"]
        return {}

    monkeypatch.setattr(comfy, "patch_wan_i2v_workflow", fake_patch)
    monkeypatch.setattr(comfy, "load_workflow", lambda _name: {})
    monkeypatch.setattr(comfy, "upload_image", lambda client, base_url, path: "up.png")
    monkeypatch.setattr(comfy, "queue_prompt", lambda client, base_url, wf, cid: "pid")
    monkeypatch.setattr(
        comfy, "wait_for_completion", lambda client, base_url, pid, client_id=None: {}
    )
    monkeypatch.setattr(comfy, "extract_output_items", lambda entry: [object()])

    def fake_download(client, base_url, item, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"mp4")
        return dest

    monkeypatch.setattr(comfy, "download_view", fake_download)
    settings = Settings(_env_file=None)
    path, _seed = comfy._render_one_clip(
        tmp_path, scene, keyframe, settings, object(), 576, 1024
    )
    assert path.name == "scene_01.mp4"
    assert captured["duration_sec"] == pytest.approx(5.35)


# ---------------------------------------------------------------------------
# 2. build order: tts BEFORE clips
# ---------------------------------------------------------------------------


def test_build_runs_tts_before_the_clips_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import cli as cli_module

    # ACE-Step bed already on disk -> the music step is skipped.
    data = _manifest_dict(music_path="03_audio/bgm.mp3")
    (tmp_path / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "03_audio").mkdir()
    (tmp_path / "03_audio" / "bgm.mp3").write_bytes(b"bed")

    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(
        cli_module,
        "render",
        lambda *args, **kwargs: calls.append(("render", kwargs.get("stage"))),
    )
    monkeypatch.setattr(
        cli_module.comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(cli_module, "foley", lambda *a, **k: calls.append(("foley", None)))
    monkeypatch.setattr(cli_module, "music", lambda *a, **k: calls.append(("music", None)))
    monkeypatch.setattr(cli_module, "tts", lambda *a, **k: calls.append(("tts", None)))
    monkeypatch.setattr(
        cli_module, "subtitles", lambda *a, **k: calls.append(("subtitles", None))
    )
    monkeypatch.setattr(cli_module, "assemble", lambda *a, **k: calls.append(("assemble", None)))
    cli_module.build(tmp_path, stage_all=False, no_unload=False, backend="wan")
    # Exact TTS -> clip timing: keyframes first, then the narration, THEN the
    # clips (sized to the narration), then foley/music/subtitles/assembly.
    assert calls == [
        ("render", "images"),
        ("tts", None),
        ("render", "clips"),
        ("foley", None),
        ("subtitles", None),
        ("assemble", None),
    ]


# ---------------------------------------------------------------------------
# 4. Ref2VA headless body sheet
# ---------------------------------------------------------------------------


def test_ref2va_body_sheet_finds_the_body_file(tmp_path: Path) -> None:
    refs = tmp_path / "00_refs"
    refs.mkdir()
    body = refs / "levi_body.png"
    body.write_bytes(b"png")
    assert comfy._ref2va_body_sheet(tmp_path, ["levi"]) == body


def test_ref2va_body_sheet_none_when_absent(tmp_path: Path) -> None:
    (tmp_path / "00_refs").mkdir()
    assert comfy._ref2va_body_sheet(tmp_path, ["levi"]) is None


def test_ref2va_prompt_adds_the_headless_costume_clause() -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    prompt = comfy._ref2va_clip_prompt(
        scene, ["test_character"], {}, body_sheet_pictures=(2,)
    )
    assert "<Picture 2>" in prompt
    assert "HEADLESS" in prompt
    assert "costume sheet" in prompt


def test_ref2va_prompt_without_body_sheet_is_unchanged() -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    scene = manifest.scenes[0]
    prompt = comfy._ref2va_clip_prompt(scene, ["test_character"], {})
    assert "HEADLESS" not in prompt
    assert "costume sheet" not in prompt

# ---------------------------------------------------------------------------
# 8. Mechanical flag stamping + VLM reference hints (adult_gon_vs_meruem v5:
#    the LLM dropped style_mode/aspect_ratio from its JSON, and the Director
#    cast characters from anime-wiki memory instead of the real refs)
# ---------------------------------------------------------------------------


class _FakeCompletions:
    """Minimal stand-in for client.chat.completions: records every call and
    replies with one fixed content string."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return type(
            "_Response",
            (),
            {
                "choices": [
                    type(
                        "_Choice",
                        (),
                        {"message": type("_Message", (), {"content": self.content})()},
                    )()
                ]
            },
        )()


class _FakeDirectorClient:
    def __init__(self, content: str) -> None:
        self.completions = _FakeCompletions(content)
        self.chat = type("_Chat", (), {"completions": self.completions})()


def _director_client(payload: dict[str, Any]) -> _FakeDirectorClient:
    return _FakeDirectorClient(json.dumps(payload))


def test_generate_manifest_stamps_style_mode_and_aspect_ratio() -> None:
    """The LLM's JSON never carries style_mode/aspect_ratio (the v5 run dropped
    them): generate_manifest stamps BOTH mechanically BEFORE validation, so
    the manifest can never drift from the CLI flags."""
    payload = _manifest_dict()
    payload.pop("style_mode", None)
    payload.pop("aspect_ratio", None)
    manifest = director.generate_manifest(
        "a duel",
        settings=Settings(_env_file=None),
        client=_director_client(payload),
        style_mode="trailer",
        aspect_ratio="16:9",
    )
    assert manifest.style_mode == "trailer"
    assert manifest.aspect_ratio == "16:9"


def test_generate_manifest_tiktok_frame_forces_16_9_stamp() -> None:
    """tiktok_frame=True stamps native 16:9 even when the caller asked for
    9:16 — matching _stamp_cinematic_look's post-validation behavior."""
    payload = _manifest_dict()
    manifest = director.generate_manifest(
        "a duel",
        settings=Settings(_env_file=None),
        client=_director_client(payload),
        style_mode="story",
        aspect_ratio="9:16",
        tiktok_frame=True,
    )
    assert manifest.aspect_ratio == "16:9"
    assert manifest.tiktok_frame is True


def test_generate_manifest_stamps_dialogue_engine_before_validation() -> None:
    """dialogue_engine rides the same pre-validation stamp: the h3_native
    2-3-scene rule fires inside the self-correction loop, not after it."""
    payload = _manifest_dict()  # tts-shaped: 4 scenes
    client = _director_client(payload)
    manifest = director.generate_manifest(
        "a duel",
        settings=Settings(_env_file=None),
        client=client,
        dialogue_engine="h3_native",
    )
    assert manifest.dialogue_engine == "h3_native"


def test_build_user_prompt_injects_reference_ground_truth() -> None:
    """Hints produce the CHARACTER VISUAL GROUND TRUTH block (one '- key:
    hint' line each, blank hints skipped); without hints the block is absent
    and the prompt is byte-identical to the old behavior."""
    without = director._build_user_prompt("a duel", "en", 30, None)
    assert "CHARACTER VISUAL GROUND TRUTH" not in without
    with_hints = director._build_user_prompt(
        "a duel",
        "en",
        30,
        None,
        reference_hints={"gon": "spiky black hair, dark skin", "meruem": ""},
    )
    assert "CHARACTER VISUAL GROUND TRUTH" in with_hints
    assert "- gon: spiky black hair, dark skin" in with_hints
    # A blank hint contributes no line (nothing to ground truth against).
    assert "- meruem:" not in with_hints
    # The block never leaks into the no-hints prompt.
    assert with_hints != without


def test_generate_manifest_reference_hints_reach_the_llm_user_message() -> None:
    """End-to-end: generate_manifest passes reference_hints through to
    _build_user_prompt, so the LLM actually SEES the VLM ground truth."""
    client = _director_client(_manifest_dict())
    director.generate_manifest(
        "a duel",
        settings=Settings(_env_file=None),
        client=client,
        reference_hints={"gon": "spiky black hair"},
    )
    user_message = client.completions.calls[0]["messages"][1]["content"]
    assert "CHARACTER VISUAL GROUND TRUTH" in user_message
    assert "- gon: spiky black hair" in user_message


# ---------------------------------------------------------------------------
# 9. studio new --refs-dir (local VLM reference hints, fail-open)
# ---------------------------------------------------------------------------


def test_new_command_lists_refs_dir_option() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["new", "--help"])
    assert result.exit_code == 0
    assert "--refs-dir" in result.output


def _refs_dir_cli_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, vision_enabled: bool
) -> Settings:
    settings = Settings(
        _env_file=None,
        projects_dir=tmp_path / "projects",
        vision_enabled=vision_enabled,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    return settings


def test_new_refs_dir_passes_vlm_hints_to_the_director(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--refs-dir + VISION_ENABLED: the VLM describes the images once and the
    hints ride into generate_manifest as reference_hints."""
    from typer.testing import CliRunner

    import studio.vision as vision_module

    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir()
    _refs_dir_cli_settings(tmp_path, monkeypatch, vision_enabled=True)
    captured: dict[str, Any] = {}

    def fake_generate(idea: str, **kwargs: Any) -> ProjectManifest:
        captured.update(kwargs)
        return ProjectManifest.model_validate(_manifest_dict(project_id="refs_dir_reel"))

    monkeypatch.setattr(cli, "generate_manifest", fake_generate)
    monkeypatch.setattr(
        vision_module,
        "describe_reference_images",
        lambda path: {"gon": "spiky black hair, dark skin"},
    )
    result = CliRunner().invoke(
        cli.app, ["new", "--idea", "a duel", "--refs-dir", str(refs_dir)]
    )
    assert result.exit_code == 0, result.output
    assert captured["reference_hints"] == {"gon": "spiky black hair, dark skin"}


def test_new_refs_dir_vlm_failure_is_fail_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A VLM error NEVER blocks generation: the CLI warns and continues with
    reference_hints=None (the Director simply runs without ground truth)."""
    from typer.testing import CliRunner

    import studio.vision as vision_module

    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir()
    _refs_dir_cli_settings(tmp_path, monkeypatch, vision_enabled=True)
    captured: dict[str, Any] = {}

    def fake_generate(idea: str, **kwargs: Any) -> ProjectManifest:
        captured.update(kwargs)
        return ProjectManifest.model_validate(_manifest_dict(project_id="refs_dir_fail"))

    def boom(path: Path) -> dict[str, str]:
        raise RuntimeError("CUDA OOM in the VLM")

    monkeypatch.setattr(cli, "generate_manifest", fake_generate)
    monkeypatch.setattr(vision_module, "describe_reference_images", boom)
    result = CliRunner().invoke(
        cli.app, ["new", "--idea", "a duel", "--refs-dir", str(refs_dir)]
    )
    assert result.exit_code == 0, result.output
    assert captured["reference_hints"] is None
    assert "Warning" in result.output


def test_new_refs_dir_ignored_when_vision_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VISION_ENABLED=false: the VLM is never loaded (no call at all) and the
    CLI says the flag was ignored."""
    from typer.testing import CliRunner

    import studio.vision as vision_module

    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir()
    _refs_dir_cli_settings(tmp_path, monkeypatch, vision_enabled=False)
    captured: dict[str, Any] = {}

    def fake_generate(idea: str, **kwargs: Any) -> ProjectManifest:
        captured.update(kwargs)
        return ProjectManifest.model_validate(_manifest_dict(project_id="refs_dir_off"))

    def never(path: Path) -> dict[str, str]:
        raise AssertionError("describe_reference_images must not run with VISION_ENABLED=false")

    monkeypatch.setattr(cli, "generate_manifest", fake_generate)
    monkeypatch.setattr(vision_module, "describe_reference_images", never)
    result = CliRunner().invoke(
        cli.app, ["new", "--idea", "a duel", "--refs-dir", str(refs_dir)]
    )
    assert result.exit_code == 0, result.output
    assert captured["reference_hints"] is None
    assert "VISION_ENABLED=false" in result.output
