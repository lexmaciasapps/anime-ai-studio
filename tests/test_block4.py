"""Bloque 4 tests: Buzzy pacing, cut SFX, TikTok draft upload, CLI/MCP wiring.

Everything is mocked (httpx MockTransport, fake ffmpeg subprocess, local OAuth
callback on a free port, https manual-paste Web mode); no GPU, network or model
downloads are required.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import socket
import threading
import time
import webbrowser
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from studio import prompts
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene
from studio.subtitles import _absorb_orphan_tail, _block_words, _render_ass, _scene_events


def _normalized_prompt() -> str:
    return " ".join(prompts.DIRECTOR_SYSTEM_PROMPT.split())


# ---------------------------------------------------------------------------
# S1 — schema: Buzzy scene-duration floor
# ---------------------------------------------------------------------------


def _scene_kwargs(**overrides: object) -> dict:
    base: dict[str, object] = {
        "scene_id": 1,
        "duration_sec": 2.0,
        "image_prompt": "photorealistic dark rainy street at night, cinematic 85mm",
        "motion_prompt": "slow push in through the rain",
        "camera_movement": "static",
        "sfx_cue": "heavy rain, distant thunder",
    }
    base.update(overrides)
    return base


def test_duration_1_2_accepted() -> None:
    scene = Scene(**_scene_kwargs(duration_sec=1.2))
    assert scene.duration_sec == 1.2


def test_duration_0_8_accepted() -> None:
    """Buzzy pacing floor lowered to 0.8 s (snap-cut scenes)."""
    scene = Scene(**_scene_kwargs(duration_sec=0.8))
    assert scene.duration_sec == 0.8


def test_duration_below_floor_rejected() -> None:
    with pytest.raises(ValidationError):
        Scene(**_scene_kwargs(duration_sec=0.7))


def test_duration_ceiling_kept() -> None:
    # The ceiling rose 6.0 -> 15.0 s so the MiniMax H3 native multi-shot
    # route can render one clip as a single block (Seedance 2.0 / Kling 3.0
    # style). The Wan routes still clamp at 6.0 s at render time via
    # _effective_clip_duration's default max_duration.
    Scene(**_scene_kwargs(duration_sec=15.0))
    with pytest.raises(ValidationError):
        Scene(**_scene_kwargs(duration_sec=15.1))


# ---------------------------------------------------------------------------
# S2 — Director prompt: Buzzy AI retention rules
# ---------------------------------------------------------------------------


def test_buzzy_scene_count_rule() -> None:
    text = _normalized_prompt()
    assert "10 AND 14 dynamic scenes of 1.5 to 2.8 seconds" in text


def test_buzzy_word_cap_and_visual_scenes() -> None:
    text = _normalized_prompt()
    assert "AT MOST 7 TO 10 WORDS per scene that has voice" in text
    assert "1-2 key scenes of pure visual/SFX impact with no voice" in text


def test_mouth_closed_rule() -> None:
    text = _normalized_prompt()
    assert "mouth closed, no talking, subtle natural breathing and eye movement only" in text


# ---------------------------------------------------------------------------
# S3 — subtitles: orphan-block fix and Bloque 4 styles
# ---------------------------------------------------------------------------


def _word(index: int) -> tuple[float, float, str]:
    return (float(index), float(index) + 0.3, f"w{index}")


def test_orphan_tail_rebalanced_4_1_to_3_2() -> None:
    blocks = [[_word(1), _word(2), _word(3), _word(4)], [_word(5)]]
    result = _absorb_orphan_tail(blocks)
    assert [len(block) for block in result] == [3, 2]
    flat = [word[2] for block in result for word in block]
    assert flat == ["w1", "w2", "w3", "w4", "w5"]


def test_orphan_tail_merged_when_prev_fits() -> None:
    blocks = [[_word(1), _word(2), _word(3)], [_word(4)]]
    result = _absorb_orphan_tail(blocks)
    assert len(result) == 1
    assert len(result[0]) == 4


def test_block_words_closes_on_pause_without_orphans() -> None:
    words = [
        (0.0, 0.3, "a"),
        (0.4, 0.7, "b"),
        (0.8, 1.1, "c"),
        (2.0, 2.3, "d"),  # 0.9s gap > PAUSE_GAP closes the block early.
    ]
    blocks = _block_words(words)
    assert len(blocks) == 1
    assert len(blocks[0]) == 4


def test_rendered_events_never_single_word() -> None:
    words = [
        (0.0, 0.3, "one"),
        (0.4, 0.7, "two"),
        (0.8, 1.1, "three"),
        (1.2, 1.5, "four"),
        (1.6, 1.9, "five"),
    ]
    events = _scene_events(words, offset=0.0)
    assert len(events) >= 2
    for event in events:
        assert event.count("{\\kf") >= 2


def _manifest_dict() -> dict:
    scenes = []
    for scene_id in range(1, 5):
        narrated = scene_id in (1, 2)
        scenes.append(
            {
                "scene_id": scene_id,
                "duration_sec": 4.0,
                "narration_text": f"line {scene_id}" if narrated else "",
                "image_prompt": f"photorealistic dark rainy shibuya scene {scene_id} at night",
                "motion_prompt": "slow push in through the rain",
                "camera_movement": "static",
                "sfx_cue": "heavy rain, distant thunder",
                "image_status": "rendered",
                "clip_status": "rendered",
                "audio_status": "rendered" if narrated else "pending",
                "image_path": f"01_images/scene_{scene_id:02d}.png",
                "clip_path": f"02_clips/scene_{scene_id:02d}.mp4",
                "audio_path": f"03_audio/scene_{scene_id:02d}.wav" if narrated else None,
            }
        )
    return {
        "project_id": "block4_test",
        "title": "Block 4 Test Reel",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "Who survives Shibuya?",
        "caption": "A dark fantasy reel for the Block 4 suite.",
        "hashtags": ["#anime", "#darkfantasy", "#shibuya"],
        "music_mood": "dark ambient cinematic",
        "cta_comment_question": "Who would win?",
        "characters": [],
        "character_profiles": {},
        "is_aigc": True,
        "scenes": scenes,
    }


def test_ass_styles_bloque4() -> None:
    manifest = ProjectManifest.model_validate(_manifest_dict())
    ass = _render_ass(manifest, "TestFont", [])
    hook = next(line for line in ass.splitlines() if line.startswith("Style: Hook"))
    fields = hook.split(",")
    assert fields[2] == "64"  # Fontsize
    assert fields[7] == "-1"  # Bold
    assert fields[16] == "4"  # Outline
    assert fields[17] == "0"  # Shadow
    assert fields[21] == "210"  # MarginV
    captions = next(line for line in ass.splitlines() if line.startswith("Style: Captions"))
    cfields = captions.split(",")
    assert cfields[2] == "76"  # Fontsize
    assert cfields[7] == "-1"  # Bold
    assert cfields[16] == "4"  # Outline
    assert cfields[17] == "0"  # Shadow


# ---------------------------------------------------------------------------
# Assemble fixtures (fake ffmpeg/ffprobe/soundfile)
# ---------------------------------------------------------------------------


def _make_project(tmp_path: Path, *, scene_cues: dict[int, str] | None = None) -> Path:
    data = _manifest_dict()
    for scene in data["scenes"]:
        cue = (scene_cues or {}).get(scene["scene_id"])
        if cue:
            scene["sfx_cue"] = cue
    project_dir = tmp_path / "block4_proj"
    for subdir in ("01_images", "02_clips", "03_audio", "04_subtitles", "05_output"):
        (project_dir / subdir).mkdir(parents=True)
    for scene in data["scenes"]:
        (project_dir / scene["clip_path"]).write_bytes(b"clip")
        if scene["audio_path"]:
            (project_dir / scene["audio_path"]).write_bytes(b"wav")
    (project_dir / "04_subtitles" / "captions.ass").write_text("[Script Info]\n", encoding="utf-8")
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


class _FakeCompleted:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


class _FakeFFmpeg:
    """Fake subprocess.run: ffprobe durations + ffmpeg command capture."""

    def __init__(
        self, clip_durations: dict[Path, float] | None = None, *, fail_nvenc: bool = False
    ) -> None:
        self.clip_durations = clip_durations or {}
        self.fail_nvenc = fail_nvenc
        self.ffmpeg_calls: list[list[str]] = []

    def __call__(self, args, **kwargs):
        argv = [str(arg) for arg in args]
        if argv[0] == "ffprobe":
            duration = self.clip_durations.get(Path(argv[-1]), 5.0)
            return _FakeCompleted(json.dumps({"format": {"duration": f"{duration:.3f}"}}))
        if argv[0] == "ffmpeg":
            self.ffmpeg_calls.append(argv)
            if self.fail_nvenc and "h264_nvenc" in argv and len(self.ffmpeg_calls) == 1:
                return _FakeCompleted("", returncode=1, stderr="nvenc unavailable")
            return _FakeCompleted("")
        raise AssertionError(f"unexpected subprocess call: {argv[0]}")


class _FakeSFInfo:
    def __init__(self, durations: dict[str, float]) -> None:
        self.durations = durations

    def __call__(self, path: object) -> SimpleNamespace:
        name = Path(str(path)).name
        return SimpleNamespace(duration=self.durations.get(name, 3.0))


def _assemble_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    clip_durations: dict[Path, float] | None = None,
    audio_durations: dict[str, float] | None = None,
    fail_nvenc: bool = False,
):
    from studio import assemble

    ffmpeg = _FakeFFmpeg(clip_durations, fail_nvenc=fail_nvenc)
    monkeypatch.setattr(assemble.subprocess, "run", ffmpeg)
    monkeypatch.setattr(
        assemble, "sf", SimpleNamespace(info=_FakeSFInfo(audio_durations or {}))
    )
    # Hermetic settings: assemble must never pick up real music/SFX beds from
    # the developer's assets/ dir (an assets/music/*.mp3 would silently switch
    # the FFmpeg fallback-bed branch and skew SFX/graph assertions).
    monkeypatch.setattr(
        assemble,
        "get_settings",
        lambda: Settings(_env_file=None, assets_dir=Path("/nonexistent-studio-assets")),
    )
    return SimpleNamespace(assemble=assemble, ffmpeg=ffmpeg)


def _graph_of(env) -> str:
    cmd = env.ffmpeg.ffmpeg_calls[0]
    return cmd[cmd.index("-filter_complex") + 1]


def _sfx_label_count(graph: str) -> int:
    # Each SFX event creates one [sfxN] label (referenced twice: creation + amix input).
    return len(set(re.findall(r"\[(sfx\d+)\]", graph)))


_AUDIO_TWO = {"scene_01.wav": 3.0, "scene_02.wav": 4.0}


# ---------------------------------------------------------------------------
# S4 — corrupt/zero-length clip guard
# ---------------------------------------------------------------------------


def test_corrupt_clip_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    clip = project_dir / "02_clips" / "scene_01.mp4"
    env = _assemble_env(monkeypatch, clip_durations={clip: 0.01})
    with pytest.raises(RuntimeError, match="corrupt or has zero duration"):
        env.assemble.render_final(project_dir)


def test_missing_clip_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    (project_dir / "02_clips" / "scene_02.mp4").unlink()
    env = _assemble_env(monkeypatch)
    with pytest.raises(RuntimeError, match="missing clip for scene 2"):
        env.assemble.render_final(project_dir)


# ---------------------------------------------------------------------------
# S5 — cut SFX: whoosh on spaced boundaries, impacts, custom files, exact sync
# ---------------------------------------------------------------------------


def test_whoosh_on_spaced_boundaries_with_lead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir)
    graph = _graph_of(env)
    # 4 scenes of 5.0s -> boundaries at 5/10/15s. Bloque 5: whooshes only on
    # spaced (odd) boundaries — after scenes 1 and 3 — leading by 0.18s.
    assert "adelay=4820:all=1" in graph
    assert "adelay=14820:all=1" in graph
    assert "adelay=9820:all=1" not in graph
    # Bloque 5: the whoosh is a subtle touch (0.18), never louder than the voice.
    assert "volume=0.18," in graph
    # 2 whoosh + 2 impacts (scenes 3-4 are voice-less) = 4 SFX events.
    assert _sfx_label_count(graph) == 4


def test_music_bed_gain_and_soft_ducking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir)
    graph = _graph_of(env)
    # Bloque 5: the music bed is explicit and present (0.42 gain, Cinema v6:
    # 0.70 crushed the SFX and the voice) ...
    assert "volume=0.42[msc]" in graph
    # ... and the ducking leaves the score breathing behind the voice
    # (threshold=0.05:ratio=5.5:attack=20:release=320). The bed is the
    # FIRST input (it survives); the voice is the second, discarded trigger.
    assert (
        "[msc_eq][ca_sc]sidechaincompress="
        "threshold=0.05:ratio=5.5:attack=20:release=320[ducked]"
        in graph
    )


def test_impact_on_voiceless_scenes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir)
    graph = _graph_of(env)
    assert "adelay=10000:all=1" in graph
    assert "adelay=15000:all=1" in graph


def test_impact_keyword_scene_adds_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path, scene_cues={1: "massive impact boom"})
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir)
    graph = _graph_of(env)
    assert "adelay=0:all=1" in graph
    assert _sfx_label_count(graph) == 5  # 2 spaced whoosh + 3 impacts


def test_custom_sfx_files_override_generated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    assets = tmp_path / "assets"
    (assets / "sfx").mkdir(parents=True)
    (assets / "sfx" / "whoosh_fresh.wav").write_bytes(b"w")
    (assets / "sfx" / "impact_deep.mp3").write_bytes(b"i")
    settings = Settings(_env_file=None, assets_dir=assets)
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir, settings=settings)
    full_cmd = " ".join(env.ffmpeg.ffmpeg_calls[0])
    assert "whoosh_fresh.wav" in full_cmd
    assert "impact_deep.mp3" in full_cmd
    # The generated SFX sources (0.42s whoosh noise / 0.6s sub-bass) are gone.
    assert "duration=0.42" not in full_cmd
    assert "duration=0.6," not in full_cmd


def test_clean_cuts_preserve_duration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch, audio_durations=_AUDIO_TWO)
    env.assemble.render_final(project_dir)
    graph = _graph_of(env)
    # Clean cuts: no xfade overlap anywhere, so captions.ass stays frame-accurate.
    assert "xfade" not in graph
    # SFX bed rides on top of the ducked mix without changing its length.
    assert "[ca_mix][ducked][sfxbed]amix=inputs=3:duration=first:normalize=0[mixed]" in graph
    # The SFX bed is trimmed to the exact total duration (4 scenes x 5.0s).
    assert "atrim=duration=20.000" in graph


# ---------------------------------------------------------------------------
# S6 — encoding: libx264 HQ default, --fast-nvenc opt-in with fallback
# ---------------------------------------------------------------------------


def test_default_encode_libx264_hq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch)
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    assert "libx264" in cmd
    assert cmd[cmd.index("-preset") + 1] == "slow"
    assert cmd[cmd.index("-crf") + 1] == "16"
    assert "yuv420p" in cmd
    assert "h264_nvenc" not in cmd


def test_fast_nvenc_uses_nvenc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch)
    env.assemble.render_final(project_dir, fast_nvenc=True)
    assert len(env.ffmpeg.ffmpeg_calls) == 1
    assert "h264_nvenc" in env.ffmpeg.ffmpeg_calls[0]


def test_fast_nvenc_falls_back_to_libx264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_project(tmp_path)
    env = _assemble_env(monkeypatch, fail_nvenc=True)
    env.assemble.render_final(project_dir, fast_nvenc=True)
    assert len(env.ffmpeg.ffmpeg_calls) == 2
    assert "h264_nvenc" in env.ffmpeg.ffmpeg_calls[0]
    assert "libx264" in env.ffmpeg.ffmpeg_calls[1]


# ---------------------------------------------------------------------------
# S7 — MCP server: upload_draft tool + VRAM freed on render failure
# ---------------------------------------------------------------------------


def test_mcp_registers_upload_draft() -> None:
    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "upload_draft" in names
    assert "render_episode" in names


def _mcp_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from studio import mcp_server

    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(json.dumps(_manifest_dict()), encoding="utf-8")
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    return projects


def test_mcp_upload_draft_rejects_video_outside_projects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="inside"):
        mcp_server.upload_draft("ep1", video=str(outside))


def test_mcp_render_episode_frees_vram_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import comfy, mcp_server, vram

    _mcp_projects(monkeypatch, tmp_path)
    freed: list[dict] = []
    closed: list[bool] = []
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: freed.append(kw))
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: closed.append(True))
    )

    def boom(*args, **kwargs):
        raise RuntimeError("render exploded")

    monkeypatch.setattr(comfy, "render_images", boom)
    with pytest.raises(RuntimeError, match="render exploded"):
        mcp_server.render_episode("ep1", stage="images")
    assert closed == [True]
    assert len(freed) == 1


def test_mcp_render_episode_skips_refs_cast_when_v2v_frames_ready(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Bloque 7 guard (mirrors the CLI): a v2v project whose source frames AND
    # cast portraits are on disk must never auto-download anime refs or
    # re-cast portraits (an EMPTY 00_refs/ now auto-casts from source frames
    # — covered in tests/test_v2v_vace.py).
    from studio import comfy, mcp_server, vram

    projects = tmp_path / "projects"
    project = projects / "ep1"
    (project / "00_source").mkdir(parents=True)
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_freecss_real.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    data = _manifest_dict()
    data["v2v_mode"] = True
    data["characters"] = ["Gon Freecss"]
    for scene in data["scenes"]:
        frame = f"00_source/frame_{scene['scene_id']:02d}.png"
        (project / frame).write_bytes(b"\x89PNG\r\n\x1a\n")
        scene["source_frame_path"] = frame
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    calls: list[str] = []
    monkeypatch.setattr(
        mcp_server, "ensure_character_refs", lambda *a, **kw: calls.append("refs") or []
    )

    def fake_cast(*args, **kwargs):
        calls.append("cast")
        return []

    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    rendered: list[str] = []

    def fake_render_images(*args, **kwargs):
        rendered.append("images")
        return []

    monkeypatch.setattr(comfy, "render_images", fake_render_images)

    summary = mcp_server.render_episode("ep1", stage="images")
    assert calls == []  # refs/cast preflight skipped entirely
    assert rendered == ["images"]
    assert summary["casting"][0]["status"] == "skipped"


def test_mcp_render_episode_fetches_refs_for_profiled_cast_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Character fidelity (MCP parity): web refs are ON by default — a fully
    profiled cast STILL gets its official references fetched first (casting
    from the text sheet alone once shipped a gorilla), reconciled, then
    cast. ``web_refs=False`` opts out of the fetch; reconcile + cast still
    run."""
    from studio import comfy, mcp_server, vision, vram

    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    data = _manifest_dict()
    data["characters"] = ["Nefer Pitou"]
    data["character_profiles"] = {
        "nefer_pitou": "12-year-old girl. Pale skin, white hair, red eyes"
    }
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    seen: list[list[str]] = []
    monkeypatch.setattr(
        mcp_server,
        "ensure_character_refs",
        lambda chars, *a, **kw: seen.append(list(chars)) or [],
    )
    monkeypatch.setattr(vision, "reconcile_character_profiles", lambda *a, **kw: {})
    calls: list[str] = []
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append("cast") or []
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **kw: calls.append("images") or []
    )

    mcp_server.render_episode("ep1", stage="images")
    # Default: the profiled cast STILL gets its official refs fetched.
    assert seen == [["Nefer Pitou"]]
    assert calls == ["cast", "images"]

    # web_refs=False: no fetch at all; reconcile + cast + images still run.
    seen.clear()
    calls.clear()
    mcp_server.render_episode("ep1", stage="images", web_refs=False)
    assert seen == []
    assert calls == ["cast", "images"]


# ---------------------------------------------------------------------------
# VRAM handshake: unload_strata settle pause (Strata/ComfyUI OOM race)
# ---------------------------------------------------------------------------


def test_unload_strata_settle_sec_defaults_to_4_0() -> None:
    import inspect

    from studio import vram

    param = inspect.signature(vram.unload_strata).parameters["settle_sec"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default == 4.0


def test_unload_strata_sleeps_settle_sec_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio import vram

    events: list[str] = []
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        events.append("post")
        return httpx.Response(200, json={"status": "ok"})

    def fake_sleep(sec: float) -> None:
        slept.append(sec)
        events.append("sleep")

    monkeypatch.setattr(time, "sleep", fake_sleep)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(_env_file=None, llm_base_url="http://127.0.0.1:8080/v1")
    assert vram.unload_strata(settings=settings, client=client, settle_sec=0.7) is True
    # The pause happens strictly AFTER the 200 OK, never before the request.
    assert events == ["post", "sleep"]
    assert slept == [0.7]


def test_unload_strata_zero_settle_does_not_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio import vram

    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda sec: slept.append(sec))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(_env_file=None)
    assert vram.unload_strata(settings=settings, client=client, settle_sec=0.0) is True
    assert slept == []


def test_unload_strata_failure_never_sleeps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from studio import vram

    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda sec: slept.append(sec))

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(_env_file=None)
    with pytest.warns(UserWarning):
        assert vram.unload_strata(settings=settings, client=client) is False
    assert slept == []


# ---------------------------------------------------------------------------
# S8 — TikTok Content Posting API v2 (draft mode)
# ---------------------------------------------------------------------------

MB = 1024 * 1024


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_build_auth_url_scope_and_params() -> None:
    from studio import tiktok

    settings = Settings(
        _env_file=None,
        tiktok_client_key="key123",
        tiktok_redirect_uri="http://127.0.0.1:8765/callback",
    )
    url = tiktok.build_auth_url(settings, state="st1")
    assert url.startswith(tiktok.AUTH_URL)
    assert "client_key=key123" in url
    assert "scope=video.upload" in url
    assert "response_type=code" in url
    assert "state=st1" in url
    assert "redirect_uri=" in url


def test_build_auth_url_requires_client_key() -> None:
    from studio import tiktok

    settings = Settings(_env_file=None, tiktok_client_key="")
    with pytest.raises(tiktok.TikTokAuthError, match="TIKTOK_CLIENT_KEY"):
        tiktok.build_auth_url(settings)


def test_chunk_plan_rules() -> None:
    from studio import tiktok

    assert tiktok.chunk_plan(1 * MB) == (1 * MB, 1)
    assert tiktok.chunk_plan(64 * MB) == (64 * MB, 1)
    assert tiktok.chunk_plan(25 * MB) == (25 * MB, 1)
    # Multi-chunk: TikTok validates total_chunk_count == floor(size / chunk),
    # NOT ceil — a 65 MB video declares 6 chunks (the 7th would break the
    # floor invariant with a 10 MB chunk size).
    assert tiktok.chunk_plan(65 * MB) == (10 * MB, 6)
    # Exact multiple: floor keeps the natural count, remainder is zero.
    assert tiktok.chunk_plan(70 * MB) == (10 * MB, 7)
    # The real gon_vs_pitou draft size that failed with a ceil'd count of 10.
    assert tiktok.chunk_plan(94389931) == (10 * MB, 9)
    # Invariant pinned for every multi-chunk size: count == floor(size / chunk).
    for size in (65 * MB, 94389931, 123 * MB, 500 * MB):
        chunk, count = tiktok.chunk_plan(size)
        assert size // chunk == count


def _tiktok_project(tmp_path: Path, *, video_bytes: bytes = b"x" * 200):
    project = tmp_path / "proj"
    (project / "05_output").mkdir(parents=True)
    (project / "05_output" / "draft.mp4").write_bytes(video_bytes)
    (project / "manifest.json").write_text(json.dumps(_manifest_dict()), encoding="utf-8")
    token_file = tmp_path / "tok.json"
    token_file.write_text(
        json.dumps(
            {"access_token": "acc", "refresh_token": "ref", "expires_at": time.time() + 3600}
        ),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        tiktok_client_key="k",
        tiktok_client_secret="s",
        tiktok_token_file=token_file,
    )
    return project, settings, token_file


def test_upload_draft_single_chunk_flow(tmp_path: Path) -> None:
    from studio import tiktok

    project, settings, _token_file = _tiktok_project(tmp_path)
    calls: list[tuple[str, str]] = []
    init_bodies: list[dict] = []
    put_ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append((request.method, url))
        if "inbox/video/init" in url:
            init_bodies.append(json.loads(request.content))
            # Real TikTok v2 answers a successful init with an "ok" error object,
            # not null: {"error": {"code": "ok", "message": "OK"}}.
            return httpx.Response(
                200,
                json={
                    "data": {"publish_id": "pub_1", "upload_url": "https://up.example/x"},
                    "error": {"code": "ok", "message": "OK"},
                },
            )
        if "status/fetch" in url:
            return httpx.Response(200, json={"data": {"status": "SEND_TO_USER_INBOX"}, "error": None})
        if request.method == "PUT":
            put_ranges.append(request.headers["Content-Range"])
            assert request.headers["Content-Type"] == "video/mp4"
            return httpx.Response(200)
        raise AssertionError(f"unexpected {request.method} {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = tiktok.upload_draft(project, settings=settings, client=client, poll_interval=0.01)

    assert result["publish_id"] == "pub_1"
    assert result["status"] == "SEND_TO_USER_INBOX"
    assert result["title"] == "Block 4 Test Reel"
    assert result["caption"] == "A dark fantasy reel for the Block 4 suite."
    assert result["hashtags"] == "#anime #darkfantasy #shibuya"
    assert result["cta_comment_question"] == "Who would win?"
    assert result["aigc_reminder"]
    # Copy-paste-ready plain-text block for the TikTok upload form.
    assert result["description_block"] == (
        "Who survives Shibuya?\n\nA dark fantasy reel for the Block 4 suite.\n\n"
        "Who would win?\n\n#anime #darkfantasy #shibuya"
    )
    source_info = init_bodies[0]["source_info"]
    assert source_info["source"] == "FILE_UPLOAD"
    assert source_info["video_size"] == 200
    assert source_info["chunk_size"] == 200
    assert source_info["total_chunk_count"] == 1
    assert put_ranges == ["bytes 0-199/200"]
    assert ("POST", tiktok.INIT_URL) in calls
    assert any("status/fetch" in url for _, url in calls)


def test_upload_chunks_multi_chunk_content_range(tmp_path: Path) -> None:
    from studio import tiktok

    video = tmp_path / "v.bin"
    video.write_bytes(b"0123456789ABCDEF")  # 16 bytes -> 2 chunks of 10.
    ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ranges.append(request.headers["Content-Range"])
        assert request.headers["Content-Type"] == "video/mp4"
        return httpx.Response(200)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tiktok._upload_chunks(client, "https://up.example/x", video, 16, 10, 2)
    assert ranges == ["bytes 0-9/16", "bytes 10-15/16"]


def test_upload_chunks_last_chunk_carries_remainder(tmp_path: Path) -> None:
    """The final chunk must reach EOF even when it grows past chunk_size.

    TikTok's count is floor(size / chunk), so the last chunk absorbs the
    remainder; a loop that ended every chunk at a chunk_size boundary would
    leave the file tail un-uploaded (the gon_vs_pitou 94389931-byte draft).
    """
    from studio import tiktok

    video = tmp_path / "v.bin"
    video.write_bytes(bytes(range(25)))  # 25 bytes, 10-byte chunks -> 2 chunks.
    bodies: list[bytes] = []
    ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ranges.append(request.headers["Content-Range"])
        bodies.append(request.content)
        return httpx.Response(200)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tiktok._upload_chunks(client, "https://up.example/x", video, 25, 10, 2)
    assert ranges == ["bytes 0-9/25", "bytes 10-24/25"]
    assert len(bodies[0]) == 10
    assert len(bodies[1]) == 15  # chunk_size + remainder, up to EOF
    assert b"".join(bodies) == bytes(range(25))  # full coverage, no gaps


def test_upload_draft_poll_timeout(tmp_path: Path) -> None:
    from studio import tiktok

    project, settings, _token_file = _tiktok_project(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "inbox/video/init" in url:
            return httpx.Response(
                200,
                json={
                    "data": {"publish_id": "pub_1", "upload_url": "https://up.example/x"},
                    "error": None,
                },
            )
        if "status/fetch" in url:
            return httpx.Response(
                200, json={"data": {"status": "PUBLISH_CHECKING"}, "error": None}
            )
        if request.method == "PUT":
            return httpx.Response(200)
        raise AssertionError(f"unexpected {request.method} {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok.upload_draft(
            project, settings=settings, client=client, poll_timeout=0.05, poll_interval=0.01
        )
    assert exc_info.value.code == "poll_timeout"


def test_upload_draft_api_error_raises(tmp_path: Path) -> None:
    from studio import tiktok

    project, settings, _token_file = _tiktok_project(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": None,
                "error": {"code": "access_token_invalid", "message": "token expired"},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok.upload_draft(project, settings=settings, client=client)
    assert exc_info.value.code == "access_token_invalid"


def test_upload_draft_empty_video_rejected(tmp_path: Path) -> None:
    from studio import tiktok

    project, settings, _token_file = _tiktok_project(tmp_path, video_bytes=b"")

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request expected for an empty video")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(tiktok.TikTokAPIError, match="empty"):
        tiktok.upload_draft(project, settings=settings, client=client)


def test_refresh_when_expired_persists_new_tokens(tmp_path: Path) -> None:
    from studio import tiktok

    token_file = tmp_path / "tok.json"
    token_file.write_text(
        json.dumps({"access_token": "old", "refresh_token": "ref", "expires_at": time.time() - 10}),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        tiktok_client_key="k",
        tiktok_client_secret="s",
        tiktok_token_file=token_file,
    )
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(
            dict(part.split("=", 1) for part in request.content.decode().split("&"))
        )
        return httpx.Response(
            200,
            json={
                "data": {"access_token": "new", "refresh_token": "newref", "expires_in": 86400},
                "error": None,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = tiktok.refresh_access_token_if_needed(settings, client=client)
    assert record["access_token"] == "new"
    assert bodies[0]["grant_type"] == "refresh_token"
    assert bodies[0]["refresh_token"] == "ref"
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "new"
    assert saved["refresh_token"] == "newref"


def test_refresh_skipped_when_valid(tmp_path: Path) -> None:
    from studio import tiktok

    token_file = tmp_path / "tok.json"
    token_file.write_text(
        json.dumps({"access_token": "valid", "refresh_token": "ref", "expires_at": time.time() + 3600}),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        tiktok_client_key="k",
        tiktok_client_secret="s",
        tiktok_token_file=token_file,
    )
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(request)
        return httpx.Response(200, json={"data": {}, "error": None})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = tiktok.refresh_access_token_if_needed(settings, client=client)
    assert record["access_token"] == "valid"
    assert calls == []


def test_refresh_without_token_file_raises(tmp_path: Path) -> None:
    from studio import tiktok

    settings = Settings(
        _env_file=None,
        tiktok_client_key="k",
        tiktok_client_secret="s",
        tiktok_token_file=tmp_path / "missing.json",
    )
    with pytest.raises(tiktok.TikTokAuthError, match="auth-tiktok"):
        tiktok.refresh_access_token_if_needed(settings)


def test_corrupt_token_file_raises(tmp_path: Path) -> None:
    from studio import tiktok

    token_file = tmp_path / "tok.json"
    token_file.write_text("not-json{{{", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        tiktok_client_key="k",
        tiktok_client_secret="s",
        tiktok_token_file=token_file,
    )
    with pytest.raises(tiktok.TikTokAuthError, match="corrupt"):
        tiktok.refresh_access_token_if_needed(settings)


def _run_auth_flow(
    tmp_path: Path,
    *,
    callback_query: str,
    exchange_status: int = 200,
) -> tuple[Settings, Path, list[dict]]:
    """Start the real local OAuth server, hit the callback, exchange the code."""
    from studio import tiktok

    port = _free_port()
    token_file = tmp_path / "tok.json"
    settings = Settings(
        _env_file=None,
        tiktok_client_key="key123",
        tiktok_client_secret="sec",
        tiktok_redirect_uri=f"http://127.0.0.1:{port}/callback",
        tiktok_token_file=token_file,
    )
    exchanged: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        exchanged.append(
            dict(part.split("=", 1) for part in request.content.decode().split("&"))
        )
        if exchange_status >= 400:
            return httpx.Response(
                200,
                json={"data": None, "error": {"code": "invalid_grant", "message": "bad code"}},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "access_token": "A",
                    "refresh_token": "R",
                    "expires_in": 86400,
                    "open_id": "oid",
                    "scope": "video.upload",
                },
                "error": None,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))

    def hit() -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                httpx.get(f"http://127.0.0.1:{port}/callback?{callback_query}", timeout=2.0)
                return
            except httpx.HTTPError:
                time.sleep(0.05)

    threading.Thread(target=hit, daemon=True).start()
    record = tiktok.authenticate_tiktok(settings, client=client, open_browser=False, timeout=10)
    assert record is not None
    return settings, token_file, exchanged


def test_authenticate_stores_tokens_owner_only(tmp_path: Path) -> None:
    _settings, token_file, exchanged = _run_auth_flow(tmp_path, callback_query="code=CODE123")
    assert exchanged[0]["grant_type"] == "authorization_code"
    assert exchanged[0]["code"] == "CODE123"
    assert exchanged[0]["client_key"] == "key123"
    saved = json.loads(token_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "A"
    assert saved["refresh_token"] == "R"
    assert token_file.stat().st_mode & 0o777 == 0o600


def test_authenticate_state_mismatch_rejected(tmp_path: Path) -> None:
    from studio import tiktok

    with pytest.raises(tiktok.TikTokAuthError, match="state mismatch"):
        _run_auth_flow(tmp_path, callback_query="code=CODE123&state=WRONG")


def test_authenticate_error_callback_rejected(tmp_path: Path) -> None:
    from studio import tiktok

    with pytest.raises(tiktok.TikTokAuthError, match="access_denied"):
        _run_auth_flow(tmp_path, callback_query="error=access_denied")


def test_authenticate_opens_browser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from studio import tiktok

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    port = _free_port()
    settings = Settings(
        _env_file=None,
        tiktok_client_key="key123",
        tiktok_client_secret="sec",
        tiktok_redirect_uri=f"http://127.0.0.1:{port}/callback",
        tiktok_token_file=tmp_path / "tok.json",
    )
    # No callback arrives: the flow times out, but the browser must have opened.
    with pytest.raises(tiktok.TikTokAuthError, match="callback"):
        tiktok.authenticate_tiktok(settings, open_browser=True, timeout=0.3)
    assert opened and "video.upload" in opened[0]


# ---------------------------------------------------------------------------
# S10 — TikTok Web mode: https redirect, manual paste flow, optional PKCE
# ---------------------------------------------------------------------------

WEB_REDIRECT_URI = "https://github.com/lexmaciasapps/anime-ai-studio"


def _ok_token_exchange_handler(exchanged: list[dict]):
    """MockTransport handler that records the token exchange and returns tokens."""

    def handler(request: httpx.Request) -> httpx.Response:
        params = {key: values[0] for key, values in parse_qs(request.content.decode()).items()}
        exchanged.append(params)
        return httpx.Response(
            200,
            json={
                "data": {
                    "access_token": "A",
                    "refresh_token": "R",
                    "expires_in": 86400,
                    "open_id": "oid",
                    "scope": "video.upload",
                },
                "error": None,
            },
        )

    return handler


def _https_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        tiktok_client_key="key123",
        tiktok_client_secret="sec",
        tiktok_redirect_uri=WEB_REDIRECT_URI,
        tiktok_token_file=tmp_path / "tok.json",
        **overrides,
    )


def test_extract_code_from_full_redirect_url() -> None:
    from studio import tiktok

    pasted = f"{WEB_REDIRECT_URI}?code=abc&state=xyz"
    assert tiktok.extract_code_from_redirect(pasted) == "abc"
    assert tiktok.extract_code_from_redirect(pasted, expected_state="xyz") == "abc"


def test_extract_code_bare_code_and_query_string() -> None:
    from studio import tiktok

    assert tiktok.extract_code_from_redirect("abc123") == "abc123"
    assert tiktok.extract_code_from_redirect("  abc123  ") == "abc123"
    assert tiktok.extract_code_from_redirect("code=abc123&state=st") == "abc123"


def test_extract_code_state_mismatch_raises() -> None:
    from studio import tiktok

    pasted = f"{WEB_REDIRECT_URI}?code=abc&state=WRONG"
    with pytest.raises(tiktok.TikTokAuthError, match="state mismatch"):
        tiktok.extract_code_from_redirect(pasted, expected_state="xyz")


def test_extract_code_tiktok_error_raises() -> None:
    from studio import tiktok

    pasted = f"{WEB_REDIRECT_URI}?error=access_denied&state=xyz"
    with pytest.raises(tiktok.TikTokAuthError, match="access_denied"):
        tiktok.extract_code_from_redirect(pasted, expected_state="xyz")


def test_extract_code_without_code_raises() -> None:
    from studio import tiktok

    with pytest.raises(tiktok.TikTokAuthError, match="authorization code"):
        tiktok.extract_code_from_redirect(WEB_REDIRECT_URI)
    with pytest.raises(tiktok.TikTokAuthError, match="empty redirect input"):
        tiktok.extract_code_from_redirect("")


def test_build_auth_url_pkce_challenge_optional() -> None:
    from studio import tiktok

    settings = Settings(_env_file=None, tiktok_client_key="key123")
    plain = tiktok.build_auth_url(settings, state="st1")
    assert "code_challenge" not in plain
    pkce = tiktok.build_auth_url(
        settings, state="st1", code_challenge="abc123", code_challenge_method="S256"
    )
    assert "code_challenge=abc123" in pkce
    assert "code_challenge_method=S256" in pkce


def test_authenticate_https_manual_mode_stores_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """https:// redirect: browser opens, user pastes the redirect URL, no local server."""
    from studio import tiktok

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    exchanged: list[dict] = []
    settings = _https_settings(tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(_ok_token_exchange_handler(exchanged)))

    record = tiktok.authenticate_tiktok(
        settings,
        client=client,
        open_browser=True,
        prompt_redirect_fn=lambda state: f"{WEB_REDIRECT_URI}?code=CODEWEB&state={state}",
    )

    assert record["access_token"] == "A"
    assert record["refresh_token"] == "R"
    assert exchanged[0]["code"] == "CODEWEB"
    assert exchanged[0]["redirect_uri"] == WEB_REDIRECT_URI
    assert exchanged[0]["grant_type"] == "authorization_code"
    assert "code_verifier" not in exchanged[0]  # PKCE is off by default
    assert opened and "client_key=key123" in opened[0]
    assert "code_challenge" not in opened[0]
    saved = json.loads(settings.tiktok_token_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "A"
    assert settings.tiktok_token_file.stat().st_mode & 0o777 == 0o600


def test_authenticate_https_pkce_sends_challenge_and_verifier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import tiktok

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    exchanged: list[dict] = []
    settings = _https_settings(tmp_path, tiktok_use_pkce=True)
    client = httpx.Client(transport=httpx.MockTransport(_ok_token_exchange_handler(exchanged)))

    tiktok.authenticate_tiktok(
        settings,
        client=client,
        open_browser=True,
        prompt_redirect_fn=lambda state: f"{WEB_REDIRECT_URI}?code=CODEPKCE&state={state}",
    )

    verifier = exchanged[0].get("code_verifier")
    assert verifier, "PKCE enabled: the token exchange must carry code_verifier"
    # TikTok Login Kit deviates from RFC 7636: the challenge is the raw hex
    # SHA-256 digest of the verifier, not base64url.
    assert f"code_challenge={hashlib.sha256(verifier.encode('utf-8')).hexdigest()}" in opened[0]
    assert "code_challenge_method=S256" in opened[0]
    assert exchanged[0]["code"] == "CODEPKCE"


def test_authenticate_https_state_mismatch_via_prompt_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import tiktok

    monkeypatch.setattr(webbrowser, "open", lambda url: True)
    settings = _https_settings(tmp_path)
    with pytest.raises(tiktok.TikTokAuthError, match="state mismatch"):
        tiktok.authenticate_tiktok(
            settings,
            open_browser=False,
            prompt_redirect_fn=lambda state: f"{WEB_REDIRECT_URI}?code=CODEWEB&state=WRONG",
        )


def test_authenticate_https_without_prompt_fn_raises(tmp_path: Path) -> None:
    from studio import tiktok

    settings = _https_settings(tmp_path)
    with pytest.raises(tiktok.TikTokAuthError, match="https"):
        tiktok.authenticate_tiktok(settings, open_browser=False)


# ---------------------------------------------------------------------------
# S13 — Real TikTok v2 OAuth response shapes (flat JSON tokens, flat errors)
# ---------------------------------------------------------------------------


def test_token_payload_to_record_accepts_flat_and_wrapped() -> None:
    """Real TikTok v2 returns the token JSON flat; the wrapped form stays supported."""
    from studio import tiktok

    flat = {
        "access_token": "FLAT_A",
        "refresh_token": "FLAT_R",
        "expires_in": 86400,
        "open_id": "flat_oid",
        "scope": "video.upload",
    }
    record = tiktok._token_payload_to_record(flat)
    assert record["access_token"] == "FLAT_A"
    assert record["refresh_token"] == "FLAT_R"
    assert record["open_id"] == "flat_oid"

    wrapped = {
        "data": {"access_token": "WRAPPED_A", "refresh_token": "WRAPPED_R"},
        "error": None,
    }
    assert tiktok._token_payload_to_record(wrapped)["access_token"] == "WRAPPED_A"


def test_authenticate_accepts_flat_token_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end: the real flat token JSON is exchanged and stored without "data"."""
    from studio import tiktok

    monkeypatch.setattr(webbrowser, "open", lambda url: True)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "FLAT_A",
                "refresh_token": "FLAT_R",
                "expires_in": 86400,
                "open_id": "flat_oid",
                "scope": "video.upload",
                "refresh_expires_in": 15552000,
            },
        )

    settings = _https_settings(tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = tiktok.authenticate_tiktok(
        settings,
        client=client,
        open_browser=True,
        prompt_redirect_fn=lambda state: f"{WEB_REDIRECT_URI}?code=FLATCODE&state={state}",
    )
    assert record["access_token"] == "FLAT_A"
    assert record["refresh_token"] == "FLAT_R"
    assert record["open_id"] == "flat_oid"
    assert "refresh_expires_at" in record
    saved = json.loads(settings.tiktok_token_file.read_text(encoding="utf-8"))
    assert saved["access_token"] == "FLAT_A"


def test_decode_flat_oauth_error_raises_with_description() -> None:
    """OAuth2 v2 errors are flat strings; the real reason must always surface."""
    from studio import tiktok

    response = httpx.Response(
        400, json={"error": "invalid_grant", "error_description": "Code has expired"}
    )
    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok._decode(response, tiktok.TOKEN_URL)
    assert exc_info.value.code == "invalid_grant"
    assert "Code has expired" in str(exc_info.value)

    # Even a 200 with a flat error must not pass silently.
    ok_status = httpx.Response(
        200, json={"error": "invalid_request", "error_description": "bad request"}
    )
    with pytest.raises(tiktok.TikTokAPIError, match="invalid_request"):
        tiktok._decode(ok_status, tiktok.TOKEN_URL)


def test_authenticate_flat_oauth_error_is_not_hidden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import tiktok

    monkeypatch.setattr(webbrowser, "open", lambda url: True)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "Code has expired or was already used",
            },
        )

    settings = _https_settings(tmp_path)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok.authenticate_tiktok(
            settings,
            client=client,
            open_browser=False,
            prompt_redirect_fn=lambda state: f"{WEB_REDIRECT_URI}?code=EXPIRED&state={state}",
        )
    assert exc_info.value.code == "invalid_grant"
    assert "Code has expired or was already used" in str(exc_info.value)


# ---------------------------------------------------------------------------
# S14 — Real TikTok init success shape: {"error": {"code": "ok", "message": "OK"}}
# ---------------------------------------------------------------------------


def test_decode_accepts_ok_and_success_codes_case_insensitive() -> None:
    """TikTok answers 200 with {"error": {"code": "ok", "message": "OK"}} on success."""
    from studio import tiktok

    payload = {"data": {"publish_id": "p1"}, "error": {"code": "ok", "message": "OK"}}
    decoded = tiktok._decode(httpx.Response(200, json=payload), tiktok.INIT_URL)
    assert decoded == payload  # returned as-is, no exception raised

    for code in ("OK", "Ok", "oK", "success", "SUCCESS", "Success"):
        resp = httpx.Response(200, json={"error": {"code": code, "message": "fine"}})
        assert tiktok._decode(resp, tiktok.INIT_URL)["error"]["code"] == code

    # Flat string forms are legitimate too (and empty/None error stay quiet).
    for flat in ("ok", "OK", "success", "Success"):
        resp = httpx.Response(200, json={"error": flat})
        assert tiktok._decode(resp, tiktok.INIT_URL)["error"] == flat
    assert tiktok._decode(httpx.Response(200, json={"error": None}), tiktok.INIT_URL)
    assert tiktok._decode(httpx.Response(200, json={"data": {}}), tiktok.INIT_URL)


def test_decode_ok_code_still_raises_on_http_failure() -> None:
    """An "ok" code does not excuse an HTTP >= 400 response."""
    from studio import tiktok

    resp = httpx.Response(400, json={"error": {"code": "ok", "message": "OK"}})
    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok._decode(resp, tiktok.INIT_URL)
    assert exc_info.value.code == "ok"


def test_decode_real_errors_still_raise() -> None:
    """Regression guard: widening the success set never hides real errors (S13)."""
    from studio import tiktok

    with pytest.raises(tiktok.TikTokAPIError) as exc_info:
        tiktok._decode(
            httpx.Response(200, json={"error": {"code": "access_token_invalid", "message": "expired"}}),
            tiktok.INIT_URL,
        )
    assert exc_info.value.code == "access_token_invalid"
    with pytest.raises(tiktok.TikTokAPIError, match="access_denied"):
        tiktok._decode(httpx.Response(200, json={"error": "access_denied"}), tiktok.TOKEN_URL)


# ---------------------------------------------------------------------------
# S9 — CLI: auth-tiktok / upload commands and --fast-nvenc flags
# ---------------------------------------------------------------------------


def test_cli_registers_bloque4_commands() -> None:
    from studio import cli

    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "auth-tiktok" in result.output
    assert "upload" in result.output


def test_cli_assemble_and_build_have_fast_nvenc() -> None:
    from studio import cli

    runner = CliRunner()
    for command in ("assemble", "build"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0
        assert "--fast-nvenc" in result.output


# ---------------------------------------------------------------------------
# Casting refresh: a replaced anime reference re-casts without --force (mtime)
# ---------------------------------------------------------------------------


def test_cast_characters_recasts_when_reference_is_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing the anime reference ("cambié la foto" / "re-castea") must re-cast the
    live-action portrait even without --force, because the reference mtime is newer
    than the existing portrait. cast_characters auto-detects the stale portrait."""
    import os

    from studio import comfy
    from studio.schemas import slugify_name

    name = "Ryomen Sukuna"
    slug = slugify_name(name)
    project = tmp_path / "proj"
    refs_dir = project / "00_refs"
    refs_dir.mkdir(parents=True)
    real_path = refs_dir / f"{slug}_real.png"
    ref_path = refs_dir / f"{slug}.jpg"
    real_path.write_bytes(b"old live-action portrait")
    ref_path.write_bytes(b"new anime reference")
    # Anime reference NEWER than the existing portrait -> stale -> must re-cast.
    os.utime(real_path, (1000, 1000))
    os.utime(ref_path, (2000, 2000))

    # Isolate the staleness decision: stub every ComfyUI side effect so no network,
    # workflow file or GPU is touched. download_view is the only writer of the
    # portrait, so it running at all proves the re-cast happened.
    monkeypatch.setattr(comfy, "upload_image", lambda client, base_url, path: "up.png")
    monkeypatch.setattr(comfy, "load_workflow", lambda wf_name: {"1": {"class_type": "X"}})
    monkeypatch.setattr(comfy, "patch_qwen_edit_workflow", lambda workflow, **kw: workflow)
    monkeypatch.setattr(comfy, "queue_prompt", lambda c, b, w, cid: "pid-1")
    monkeypatch.setattr(
        comfy, "wait_for_completion", lambda c, b, pid, client_id=None: {"outputs": {}}
    )
    monkeypatch.setattr(
        comfy, "extract_output_items", lambda entry: [{"filename": "result.png"}]
    )

    def fake_download(client, base_url, item, dest: Path) -> Path:
        dest.write_bytes(b"regenerated live-action portrait")
        return dest

    monkeypatch.setattr(comfy, "download_view", fake_download)

    settings = Settings(_env_file=None, comfyui_url="http://127.0.0.1:8188")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    )
    results = comfy.cast_characters(
        project, [name], settings=settings, client=client, force=False
    )

    assert results[0].status == "cast", "a stale reference must re-cast without --force"
    assert real_path.read_bytes() == b"regenerated live-action portrait"