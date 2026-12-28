"""Bloque 3 tests: cinematic rules, revise, TTS, subtitles, assembly, MCP server.

All heavy dependencies (Qwen3-TTS, faster-whisper, FFmpeg) are mocked; no GPU or
model downloads are required.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from studio import prompts
from studio.config import Settings
from studio.director import DirectorError, revise_scenes


def _normalized_prompt() -> str:
    return " ".join(prompts.DIRECTOR_SYSTEM_PROMPT.split())


def test_rule_anti_burial_present() -> None:
    text = _normalized_prompt()
    assert "medium shot" in text
    assert "medium close-up" in text
    assert "close-up" in text
    assert "NEVER mention the ground" in text
    assert "full-body wide shot from head to toe" in text


def test_rule_consistent_lighting_present() -> None:
    text = _normalized_prompt()
    assert "time of day" in text
    assert (
        "at night in dark rainy 1989 Shibuya with glowing cyan and red neon lights" in text
    )


def test_rule_villain_presence_present() -> None:
    text = _normalized_prompt()
    expected = (
        "sharp angular jawline, heavy shadowed brow, narrowed cold predatory eyes, "
        "ruthless expression"
    )
    assert expected in text
    assert "never passive or childlike faces" in text


def test_rule_accessory_coherence_present() -> None:
    text = _normalized_prompt()
    assert "dark sunglasses" in text
    assert "no sunglasses" in text


def test_cinematic_rules_constant_reusable() -> None:
    assert prompts.CINEMATIC_CONTINUITY_RULES.strip()
    assert prompts.CINEMATIC_CONTINUITY_RULES in prompts.DIRECTOR_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# revise_scenes() helpers
# ---------------------------------------------------------------------------


def _scene_dict(scene_id: int, **overrides: object) -> dict:
    base: dict[str, object] = {
        "scene_id": scene_id,
        "duration_sec": 4.0,
        "narration_text": f"line {scene_id}",
        "image_prompt": f"photorealistic dark rainy shibuya street scene {scene_id} at night",
        "motion_prompt": "slow push in through the rain",
        "camera_movement": "static",
        "sfx_cue": "heavy rain, distant thunder",
    }
    base.update(overrides)
    return base


def _manifest_dict(**overrides: object) -> dict:
    base: dict[str, object] = {
        "project_id": "revise_test",
        "title": "Revision Test Reel",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "Who survives Shibuya?",
        "caption": "A dark fantasy reel built for the test suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "dark ambient cinematic",
        "cta_comment_question": "Who would win?",
        "characters": ["Ryomen Sukuna"],
        "character_profiles": {
            "ryomen_sukuna": "young Japanese man, pink-salmon hair, red eyes"
        },
        "scenes": [_scene_dict(1), _scene_dict(2), _scene_dict(3), _scene_dict(4)],
    }
    base.update(overrides)
    return base


def _make_revise_project(tmp_path: Path, manifest_dict: dict) -> Path:
    project_dir = tmp_path / "revise_test"
    project_dir.mkdir()
    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_dict, indent=2), encoding="utf-8")
    return project_dir


class _FakeCompletions:
    def __init__(self, payloads: list[str]) -> None:
        self.payloads = payloads
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        message = SimpleNamespace(content=payload)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _FakeOpenAIClient:
    def __init__(self, payloads: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))


def _settings() -> Settings:
    return Settings(_env_file=None)


def test_revise_updates_only_requested_scene_and_marks_needs_redo(tmp_path: Path) -> None:
    data = _manifest_dict()
    scene2 = data["scenes"][1]
    scene2["image_status"] = "rendered"
    scene2["clip_status"] = "rendered"
    scene2["audio_status"] = "rendered"
    scene2["image_path"] = "01_images/scene_02.png"
    scene2["clip_path"] = "02_clips/scene_02.mp4"
    scene2["audio_path"] = "03_audio/scene_02.wav"
    project_dir = _make_revise_project(tmp_path, data)
    revision = {
        "scenes": [
            {
                "scene_id": 2,
                "image_prompt": (
                    "medium close-up of Sukuna, sharp angular jawline, ruthless expression, "
                    "at night in dark rainy 1989 Shibuya with glowing cyan and red neon lights, "
                    "no sunglasses"
                ),
            }
        ]
    }
    client = _FakeOpenAIClient([json.dumps(revision)])
    manifest = revise_scenes(
        project_dir, "que Sukuna se vea malvado", scene_ids=[2], client=client, settings=_settings()
    )
    revised = manifest.scenes[1]
    assert "ruthless expression" in revised.image_prompt
    assert revised.image_status == "needs_redo"
    assert revised.clip_status == "needs_redo"
    assert revised.audio_status == "rendered"
    assert revised.image_path == "01_images/scene_02.png"
    for index in (0, 2, 3):
        scene = manifest.scenes[index]
        assert scene.image_status == "pending"
        assert scene.clip_status == "pending"
        assert scene.audio_status == "pending"
    persisted = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "ruthless expression" in persisted["scenes"][1]["image_prompt"]
    assert persisted["scenes"][1]["audio_status"] == "rendered"


def test_revise_marks_audio_needs_redo_only_when_narration_changes(tmp_path: Path) -> None:
    data = _manifest_dict()
    for scene in data["scenes"]:
        scene["audio_status"] = "rendered"
    project_dir = _make_revise_project(tmp_path, data)
    revision = {"scenes": [{"scene_id": 1, "narration_text": "a brand new line of narration"}]}
    client = _FakeOpenAIClient([json.dumps(revision)])
    manifest = revise_scenes(
        project_dir, "cambia la narracion", scene_ids=[1], client=client, settings=_settings()
    )
    scene1 = manifest.scenes[0]
    assert scene1.narration_text == "a brand new line of narration"
    assert scene1.audio_status == "needs_redo"
    assert scene1.image_status == "needs_redo"
    assert scene1.clip_status == "needs_redo"
    assert manifest.scenes[1].audio_status == "rendered"
    assert manifest.scenes[1].image_status == "pending"


def test_revise_retries_with_thinking_disabled_on_bad_json(tmp_path: Path) -> None:
    project_dir = _make_revise_project(tmp_path, _manifest_dict())
    good = json.dumps({"scenes": [{"scene_id": 3, "sfx_cue": "wind howling through ruins"}]})
    client = _FakeOpenAIClient(["this is not json", good])
    manifest = revise_scenes(
        project_dir, "ajusta el sfx", scene_ids=[3], client=client, settings=_settings()
    )
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert calls[0]["temperature"] == 1.0
    assert calls[1]["temperature"] == 0.7
    scene3 = manifest.scenes[2]
    assert scene3.sfx_cue == "wind howling through ruins"
    assert scene3.image_status == "needs_redo"
    assert scene3.audio_status == "pending"


def test_revise_respects_thinking_false(tmp_path: Path) -> None:
    project_dir = _make_revise_project(tmp_path, _manifest_dict())
    good = json.dumps({"scenes": [{"scene_id": 1, "sfx_cue": "rain intensifies"}]})
    client = _FakeOpenAIClient([good])
    revise_scenes(
        project_dir, "ajusta el sfx", thinking=False, client=client, settings=_settings()
    )
    assert client.chat.completions.calls[0]["temperature"] == 0.7


def test_revise_raises_director_error_on_unknown_scene_and_keeps_manifest(tmp_path: Path) -> None:
    data = _manifest_dict()
    project_dir = _make_revise_project(tmp_path, data)
    bad = json.dumps({"scenes": [{"scene_id": 99, "sfx_cue": "unknown scene"}]})
    client = _FakeOpenAIClient([bad])
    with pytest.raises(DirectorError):
        revise_scenes(
            project_dir, "escena fantasma", client=client, settings=_settings()
        )
    assert len(client.chat.completions.calls) == 3
    persisted = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["image_prompt"] == data["scenes"][0]["image_prompt"]


def test_revise_can_update_character_profiles_globally(tmp_path: Path) -> None:
    project_dir = _make_revise_project(tmp_path, _manifest_dict())
    revision = {
        "scenes": [{"scene_id": 1, "image_prompt": "medium shot of Sukuna with black hair"}],
        "character_profiles": {
            "ryomen_sukuna": "young Japanese man, black spiky hair, red eyes"
        },
    }
    client = _FakeOpenAIClient([json.dumps(revision)])
    manifest = revise_scenes(
        project_dir,
        "cambio global: pelo negro",
        client=client,
        settings=_settings(),
    )
    assert manifest.character_profiles["ryomen_sukuna"] == (
        "young Japanese man, black spiky hair, red eyes"
    )


# ---------------------------------------------------------------------------
# tts.render_audio() helpers
# ---------------------------------------------------------------------------


def _make_tts_project(tmp_path: Path, **manifest_overrides: object) -> Path:
    data = _manifest_dict(**manifest_overrides)
    project_dir = tmp_path / "tts_test"
    project_dir.mkdir()
    (project_dir / "03_audio").mkdir()
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def _rewrite_manifest(project_dir: Path, mutate) -> None:
    manifest_path = project_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(data)
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class _FakeSF:
    """Records soundfile writes and snapshots the manifest at write time."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.calls: list[tuple[Path, object, int]] = []
        self.snapshots: list[dict] = []

    def write(self, path: object, data: object, sample_rate: int) -> None:
        self.calls.append((Path(str(path)), data, sample_rate))
        persisted = json.loads(
            (self.project_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.snapshots.append(persisted)


def _make_fake_qwen() -> type:
    class _FakeQwen3TTS:
        loads: ClassVar[list[tuple[str, dict, object]]] = []

        def __init__(self, name: str, **kwargs: object) -> None:
            self.name = name
            self.kwargs = kwargs
            self.generate_calls: list[dict] = []

        @classmethod
        def from_pretrained(cls, name: str, **kwargs: object) -> _FakeQwen3TTS:
            instance = cls(name, **kwargs)
            cls.loads.append((name, kwargs, instance))
            return instance

        def generate_voice_design(self, **kwargs: object) -> tuple[list[np.ndarray], int]:
            self.generate_calls.append(kwargs)
            # A loud 1s tone: no silence to trim, far below any loop-guard
            # limit, so pre-Bloque-5 tests keep their exact behavior.
            return ([np.full(24000, 0.25, dtype=np.float32)], 24000)

    return _FakeQwen3TTS


def _tts_env(monkeypatch: pytest.MonkeyPatch, project_dir: Path, *, tts_device: str = "cuda:0"):
    from studio import tts

    fake_qwen = _make_fake_qwen()
    fake_sf = _FakeSF(project_dir)
    unload: list[dict] = []
    free: list[dict] = []
    cache: list[str] = []
    monkeypatch.setattr(tts, "Qwen3TTSModel", fake_qwen)
    monkeypatch.setattr(tts, "sf", fake_sf)
    monkeypatch.setattr(
        tts,
        "torch",
        SimpleNamespace(
            bfloat16="BF16-SENTINEL",
            cuda=SimpleNamespace(empty_cache=lambda: cache.append("empty_cache")),
        ),
    )
    monkeypatch.setattr(tts, "unload_strata", lambda **kw: unload.append(kw) or True)
    monkeypatch.setattr(tts, "free_comfyui", lambda **kw: free.append(kw) or True)
    settings = Settings(_env_file=None, tts_device=tts_device)
    return SimpleNamespace(
        tts=tts,
        fake_qwen=fake_qwen,
        fake_sf=fake_sf,
        unload=unload,
        free=free,
        cache=cache,
        settings=settings,
    )


def _generated_texts(env) -> list[str]:
    _, _, model = env.fake_qwen.loads[0]
    return [call["text"] for call in model.generate_calls]


def test_tts_cuda_handshake_sdpa_generation_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    env = _tts_env(monkeypatch, project_dir)
    manifest = env.tts.render_audio(project_dir, settings=env.settings)

    assert len(env.unload) == 1
    assert len(env.free) == 1
    assert len(env.fake_qwen.loads) == 1
    name, kwargs, model = env.fake_qwen.loads[0]
    assert name == "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    assert kwargs == {
        "device_map": "cuda:0",
        "dtype": "BF16-SENTINEL",
        "attn_implementation": "sdpa",
    }
    assert len(model.generate_calls) == 4
    for index, call in enumerate(model.generate_calls, start=1):
        assert call == {
            "text": f"line {index}",
            "language": "English",
            "instruct": manifest.voice_instruct,
        }
    assert [path.name for path, _, _ in env.fake_sf.calls] == [
        "scene_01.wav",
        "scene_02.wav",
        "scene_03.wav",
        "scene_04.wav",
    ]
    assert all(sample_rate == 24000 for _, _, sample_rate in env.fake_sf.calls)
    # Per-scene persistence: at scene 2's write, scene 1 is already rendered.
    snapshot2 = env.fake_sf.snapshots[1]
    assert snapshot2["scenes"][0]["audio_status"] == "rendered"
    assert snapshot2["scenes"][1]["audio_status"] == "pending"
    assert [scene.audio_status for scene in manifest.scenes] == ["rendered"] * 4
    assert manifest.scenes[0].audio_path == "03_audio/scene_01.wav"
    persisted = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][3]["audio_path"] == "03_audio/scene_04.wav"
    assert env.cache == ["empty_cache"]


def test_tts_no_unload_skips_strata_but_still_frees_comfyui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    env = _tts_env(monkeypatch, project_dir)
    env.tts.render_audio(project_dir, settings=env.settings, no_unload=True)
    assert env.unload == []
    assert len(env.free) == 1


def test_tts_cpu_device_skips_handshake_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    env = _tts_env(monkeypatch, project_dir, tts_device="cpu")
    env.tts.render_audio(project_dir, settings=env.settings)
    assert env.unload == []
    assert env.free == []
    assert env.cache == []
    _, kwargs, _ = env.fake_qwen.loads[0]
    assert kwargs["device_map"] == "cpu"


def test_tts_skips_scenes_without_narration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    _rewrite_manifest(project_dir, lambda data: data["scenes"][1].update(narration_text=""))
    env = _tts_env(monkeypatch, project_dir)
    manifest = env.tts.render_audio(project_dir, settings=env.settings)
    assert _generated_texts(env) == ["line 1", "line 3", "line 4"]
    assert manifest.scenes[1].audio_status == "pending"
    assert manifest.scenes[1].audio_path is None
    assert [path.name for path, _, _ in env.fake_sf.calls] == [
        "scene_01.wav",
        "scene_03.wav",
        "scene_04.wav",
    ]


def test_tts_batch_skips_already_rendered_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    _rewrite_manifest(
        project_dir,
        lambda data: data["scenes"][0].update(audio_status="rendered"),
    )
    env = _tts_env(monkeypatch, project_dir)
    manifest = env.tts.render_audio(project_dir, settings=env.settings)
    assert _generated_texts(env) == ["line 2", "line 3", "line 4"]
    assert manifest.scenes[0].audio_status == "rendered"


def test_tts_scene_override_renders_explicit_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    _rewrite_manifest(
        project_dir,
        lambda data: data["scenes"][2].update(audio_status="rendered"),
    )
    env = _tts_env(monkeypatch, project_dir)
    manifest = env.tts.render_audio(project_dir, settings=env.settings, scene=3)
    assert _generated_texts(env) == ["line 3"]
    assert manifest.scenes[2].audio_status == "rendered"


def test_tts_force_rerenders_every_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path)
    _rewrite_manifest(
        project_dir,
        lambda data: [scene.update(audio_status="rendered") for scene in data["scenes"]],
    )
    env = _tts_env(monkeypatch, project_dir)
    env.tts.render_audio(project_dir, settings=env.settings, force=True)
    assert _generated_texts(env) == ["line 1", "line 2", "line 3", "line 4"]


def test_tts_maps_spanish_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_tts_project(tmp_path, language="es")
    env = _tts_env(monkeypatch, project_dir)
    env.tts.render_audio(project_dir, settings=env.settings)
    _, _, model = env.fake_qwen.loads[0]
    assert {call["language"] for call in model.generate_calls} == {"Spanish"}


# ---------------------------------------------------------------------------
# assemble.render_final()
# ---------------------------------------------------------------------------


def _make_assemble_project(tmp_path: Path) -> Path:
    """4 scenes: 1 and 2 have narration audio, 3 and 4 are silent (empty text)."""
    data = _manifest_dict(project_id="assemble_test")
    for scene_id in range(1, 5):
        scene = data["scenes"][scene_id - 1]
        narrated = scene_id in (1, 2)
        scene["narration_text"] = f"line {scene_id}" if narrated else ""
        scene["image_status"] = "rendered"
        scene["clip_status"] = "rendered"
        scene["image_path"] = f"01_images/scene_{scene_id:02d}.png"
        scene["clip_path"] = f"02_clips/scene_{scene_id:02d}.mp4"
        scene["audio_status"] = "rendered" if narrated else "pending"
        scene["audio_path"] = f"03_audio/scene_{scene_id:02d}.wav" if narrated else None
    project_dir = tmp_path / "assemble_test"
    for subdir in ("01_images", "02_clips", "03_audio", "04_subtitles", "05_output"):
        (project_dir / subdir).mkdir(parents=True)
    for scene_id in range(1, 5):
        (project_dir / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(b"clip")
        if scene_id in (1, 2):
            (project_dir / "03_audio" / f"scene_{scene_id:02d}.wav").write_bytes(b"wav")
    (project_dir / "04_subtitles" / "captions.ass").write_text("[Script Info]", encoding="utf-8")
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


class _FakeFFmpeg:
    """Fake subprocess.run: ffprobe durations + ffmpeg command capture."""

    def __init__(self, clip_durations: dict[Path, float], *, fail_nvenc: bool = False) -> None:
        self.clip_durations = clip_durations
        self.fail_nvenc = fail_nvenc
        self.ffmpeg_calls: list[list[str]] = []

    def __call__(self, args, **kwargs):
        argv = [str(arg) for arg in args]
        if argv[0] == "ffprobe":
            path = Path(argv[-1])
            duration = self.clip_durations.get(path, 5.0)
            return _FakeCompleted(json.dumps({"format": {"duration": f"{duration:.3f}"}}))
        if argv[0] == "ffmpeg":
            self.ffmpeg_calls.append(argv)
            if self.fail_nvenc and "h264_nvenc" in argv and len(self.ffmpeg_calls) == 1:
                return _FakeCompleted("", returncode=1, stderr="nvenc unavailable")
            return _FakeCompleted("")
        raise AssertionError(f"unexpected subprocess call: {argv[0]}")


class _FakeCompleted:
    def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


class _FakeSFInfo:
    """soundfile.info replacement: wav durations by scene."""

    def __init__(self, durations: dict[str, float]) -> None:
        self.durations = durations

    def __call__(self, path: object) -> SimpleNamespace:
        name = Path(str(path)).name
        return SimpleNamespace(duration=self.durations.get(name, 3.0))


def _assemble_env(
    monkeypatch: pytest.MonkeyPatch,
    project_dir: Path,
    *,
    clip_durations: dict[Path, float] | None = None,
    audio_durations: dict[str, float] | None = None,
    fail_nvenc: bool = False,
):
    from studio import assemble

    ffmpeg = _FakeFFmpeg(clip_durations or {}, fail_nvenc=fail_nvenc)
    monkeypatch.setattr(assemble.subprocess, "run", ffmpeg)
    monkeypatch.setattr(
        assemble, "sf", SimpleNamespace(info=_FakeSFInfo(audio_durations or {}))
    )
    # Hermetic settings: assemble must never pick up real music/SFX beds from
    # the developer's assets/ dir (an assets/music/*.mp3 would silently switch
    # the FFmpeg fallback-bed assertions to the real-bed branch).
    monkeypatch.setattr(
        assemble,
        "get_settings",
        lambda: Settings(_env_file=None, assets_dir=project_dir.parent / "no_assets"),
    )
    return SimpleNamespace(assemble=assemble, ffmpeg=ffmpeg)


def test_assemble_core_ffmpeg_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(
        monkeypatch,
        project_dir,
        audio_durations={"scene_01.wav": 3.0, "scene_02.wav": 4.0},
    )
    manifest = env.assemble.render_final(project_dir)

    assert len(env.ffmpeg.ffmpeg_calls) == 1
    cmd = env.ffmpeg.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    # Vertical 1080x1920 normalization on every scene.
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in graph
    assert "crop=1080:1920" in graph
    assert "setsar=1" in graph
    assert "fps=24" in graph
    # Sequential concat of the 4 scenes.
    assert "concat=n=4:v=1:a=1" in graph
    # Music ducking + loudness normalization.
    assert "sidechaincompress=" in graph
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in graph
    # Subtitles burned in.
    assert "ass=" in graph
    # Empty-narration scenes get silent audio.
    assert "anullsrc=r=48000:cl=mono" in graph
    # No music assets -> deterministic FFmpeg fallback bed (lavfi inputs).
    full_cmd = " ".join(cmd)
    assert "sine=frequency=55" in full_cmd
    assert "anoisesrc" in full_cmd
    assert "highpass=f=400" in graph
    assert "lowpass=f=4000" in graph
    # Bloque 4: libx264 HQ is the default encode (Ryzen 9950X3D); NVENC only
    # with --fast-nvenc.
    assert "libx264" in cmd
    assert cmd[cmd.index("-preset") + 1] == "slow"
    assert cmd[cmd.index("-crf") + 1] == "16"
    assert "yuv420p" in cmd
    assert "h264_nvenc" not in cmd
    assert str(project_dir / "05_output" / "draft.mp4") in cmd
    # Manifest updated + persisted.
    assert manifest.final_video_path == "05_output/draft.mp4"
    persisted = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["final_video_path"] == "05_output/draft.mp4"


def test_assemble_speed_adjusts_video_when_audio_is_longer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    # Scene 2: clip 3.0s but audio 4.0s -> effective 4.35s -> setpts ratio 1.45.
    clip = project_dir / "02_clips" / "scene_02.mp4"
    env = _assemble_env(
        monkeypatch,
        project_dir,
        clip_durations={clip: 3.0},
        audio_durations={"scene_01.wav": 3.0, "scene_02.wav": 4.0},
    )
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "setpts=1.4500*PTS" in graph
    # Scene 1 (clip 5.0s >= audio 3.35s) is NOT sped up.
    assert graph.count("setpts=") == 1


def test_assemble_explicit_music_is_looped_and_trimmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    music = tmp_path / "custom_bed.mp3"
    music.write_bytes(b"music")
    env = _assemble_env(monkeypatch, project_dir)
    env.assemble.render_final(project_dir, music=music)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    assert "-stream_loop" in cmd
    assert str(music) in cmd
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "atrim=duration=" in graph
    # The fallback bed (55 Hz drone + filtered rain) is replaced by the explicit
    # track. Bloque 4 SFX impacts also use a 55 Hz sine, so the rain chain is
    # the unambiguous marker of the fallback bed.
    assert "highpass=f=400" not in graph
    assert "lowpass=f=4000" not in graph


def test_assemble_selects_music_deterministically_from_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    assets = tmp_path / "assets"
    (assets / "music").mkdir(parents=True)
    (assets / "music" / "b_track.wav").write_bytes(b"b")
    (assets / "music" / "a_track.wav").write_bytes(b"a")
    env = _assemble_env(monkeypatch, project_dir)
    settings = Settings(_env_file=None, assets_dir=assets)
    env.assemble.render_final(project_dir, settings=settings)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    # Deterministic pick: sorted order wins regardless of filesystem order.
    assert str(assets / "music" / "a_track.wav") in cmd


def test_assemble_fast_nvenc_flag_falls_back_to_libx264(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch, project_dir, fail_nvenc=True)
    manifest = env.assemble.render_final(project_dir, fast_nvenc=True)
    assert len(env.ffmpeg.ffmpeg_calls) == 2
    assert "h264_nvenc" in env.ffmpeg.ffmpeg_calls[0]
    assert "libx264" in env.ffmpeg.ffmpeg_calls[1]
    assert manifest.final_video_path == "05_output/draft.mp4"


def test_assemble_fast_nvenc_flag_uses_nvenc_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch, project_dir)
    env.assemble.render_final(project_dir, fast_nvenc=True)
    assert len(env.ffmpeg.ffmpeg_calls) == 1
    assert "h264_nvenc" in env.ffmpeg.ffmpeg_calls[0]


def test_assemble_rejects_missing_clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_dir = _make_assemble_project(tmp_path)
    (project_dir / "02_clips" / "scene_03.mp4").unlink()
    env = _assemble_env(monkeypatch, project_dir)
    with pytest.raises(RuntimeError, match="scene 3"):
        env.assemble.render_final(project_dir)
    assert env.ffmpeg.ffmpeg_calls == []


def test_assemble_rejects_missing_audio_for_narrated_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    (project_dir / "03_audio" / "scene_01.wav").unlink()
    env = _assemble_env(monkeypatch, project_dir)
    with pytest.raises(RuntimeError, match="scene 1"):
        env.assemble.render_final(project_dir)
    assert env.ffmpeg.ffmpeg_calls == []


# ---------------------------------------------------------------------------
# subtitles.render_subtitles()
# ---------------------------------------------------------------------------


def _subtitles_env(
    monkeypatch: pytest.MonkeyPatch,
    project_dir: Path,
    *,
    script: dict[str, list[tuple[float, float, str]]],
    clip_durations: dict[Path, float] | None = None,
    audio_durations: dict[str, float] | None = None,
):
    from studio import assemble, subtitles

    ffmpeg = _FakeFFmpeg(clip_durations or {})
    monkeypatch.setattr(assemble.subprocess, "run", ffmpeg)
    monkeypatch.setattr(
        assemble, "sf", SimpleNamespace(info=_FakeSFInfo(audio_durations or {}))
    )
    created: list = []
    loaded: list[Path] = []

    def _fake_load_audio(wav: Path) -> np.ndarray:
        # The fixture wavs are placeholder bytes, so the real soundfile decode
        # is replaced here; the loader call itself is what the tests assert on.
        loaded.append(wav)
        return np.zeros(16000, dtype=np.float32)

    monkeypatch.setattr(subtitles, "_load_audio_16k_mono", _fake_load_audio)

    class _FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs: object) -> None:
            self.model_name = model_name
            self.kwargs = kwargs
            self.transcribe_calls: list[tuple[object, dict]] = []
            created.append(self)

        def transcribe(self, audio: object, **kwargs: object):
            self.transcribe_calls.append((audio, kwargs))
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
    return SimpleNamespace(
        subtitles=subtitles, assemble=assemble, ffmpeg=ffmpeg, created=created, loaded=loaded
    )


def _script_two_scenes() -> dict[str, list[tuple[float, float, str]]]:
    return {
        "scene_01.wav": [
            (0.0, 0.4, "line"),
            (0.5, 0.9, "one"),
            (1.0, 1.4, "two"),
        ],
        "scene_02.wav": [
            (0.0, 0.4, "alpha"),
            (0.5, 0.9, "beta"),
            (1.0, 1.4, "gamma"),
            (1.5, 1.9, "delta"),
            (2.4, 2.8, "epsilon"),
            (2.9, 3.3, "zeta"),
        ],
    }


def _ass_lines(ass_path: Path, style: str) -> list[str]:
    return [
        line
        for line in ass_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("Dialogue:") and f",{style}," in line
    ]


def test_subtitles_model_init_and_transcribe_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    env.subtitles.render_subtitles(project_dir, settings=_settings())
    assert len(env.created) == 1
    model = env.created[0]
    assert model.model_name == "small"
    assert model.kwargs == {"device": "cpu", "compute_type": "int8"}
    # Only the two narrated scenes are transcribed, with word timestamps.
    assert len(model.transcribe_calls) == 2
    for audio, kwargs in model.transcribe_calls:
        assert kwargs == {"word_timestamps": True, "language": "en"}
        # BUG 1: the model receives decoded samples, never a path string.
        assert isinstance(audio, np.ndarray)
    assert [wav.name for wav in env.loaded] == ["scene_01.wav", "scene_02.wav"]


def test_subtitles_ass_resolution_and_styles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    assert out == project_dir / "04_subtitles" / "captions.ass"
    text = out.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in text
    assert "PlayResY: 1920" in text
    # Style fields: 1 Fontname, 7 Bold, 16 Outline, 18 Alignment, 21 MarginV.
    hook = next(line for line in text.splitlines() if line.startswith("Style: Hook,"))
    hook_fields = hook.split(",")
    assert hook_fields[1] == "DejaVu Sans"
    assert hook_fields[7] == "-1"  # bold
    assert hook_fields[16] == "4"  # thick black border
    assert hook_fields[18] == "8"  # top-aligned
    assert hook_fields[21] == "210"  # Bloque 4: above the face, not covering the head
    captions = next(line for line in text.splitlines() if line.startswith("Style: Captions,"))
    captions_fields = captions.split(",")
    assert captions_fields[18] == "2"  # bottom-aligned
    assert captions_fields[21] == "480"
    # Karaoke colors: yellow base, cyan active-word highlight.
    assert captions_fields[3] == "&H0000FFFF"
    assert captions_fields[4] == "&H00FFFF00"


def test_subtitles_hook_overlay_covers_first_2_8_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    hooks = _ass_lines(out, "Hook")
    assert len(hooks) == 1
    assert hooks[0].startswith("Dialogue: 0,0:00:00.00,0:00:02.80,Hook,")
    assert "Who survives Shibuya?" in hooks[0]


def test_subtitles_offsets_accumulate_effective_durations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    # Scene 1: audio 6.0s -> effective max(5.0, 6.0 + 0.35) = 6.35s, so scene 2
    # starts at 6.35s and its first word (start 0.0) lands at 0:06:06.35.
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script=_script_two_scenes(),
        audio_durations={"scene_01.wav": 6.0, "scene_02.wav": 4.0},
    )
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    captions = _ass_lines(out, "Captions")
    # captions[0] is scene 1 (offset 0); scene 2 starts at 6.35s.
    assert captions[1].startswith("Dialogue: 0,0:00:06.35,")


def test_subtitles_word_blocks_are_2_to_4_with_karaoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    captions = _ass_lines(out, "Captions")
    # Scene 1: 3 words -> one block. Scene 2: 6 words -> 4 + 2 blocks.
    assert len(captions) == 3
    first_words = captions[0].count("\\kf")
    assert first_words == 3
    assert captions[1].count("\\kf") == 4
    assert captions[2].count("\\kf") == 2
    # Karaoke timings are centiseconds of each word.
    assert "{\\kf40}line " in captions[0]
    # Scene 2 blocks are offset by scene 1's effective duration (5.0s).
    assert captions[1].startswith("Dialogue: 0,0:00:05.00,0:00:06.90,Captions,")
    # v6 lesson: the 0.9s "epsilon zeta" block is shorter than
    # MIN_BLOCK_DURATION, so it extends to the scene end (5.0 + 5.0 = 10.0s)
    # instead of blinking out; karaoke centis stay the word's own duration.
    assert captions[2].startswith("Dialogue: 0,0:00:07.40,0:00:10.00,Captions,")


def test_subtitles_skips_scenes_without_narration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    env.subtitles.render_subtitles(project_dir, settings=_settings())
    assert [wav.name for wav in env.loaded] == ["scene_01.wav", "scene_02.wav"]


def test_subtitles_missing_narration_audio_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_assemble_project(tmp_path)
    (project_dir / "03_audio" / "scene_01.wav").unlink()
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    with pytest.raises(RuntimeError, match="scene 1"):
        env.subtitles.render_subtitles(project_dir, settings=_settings())


# ---------------------------------------------------------------------------
# Bloque 3 GPU bugfix regressions (real run on the Sukuna episode)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sample_rate", [48000, 24000])
@pytest.mark.parametrize("channels", [1, 2])
def test_load_audio_16k_mono_resamples_real_wavs(
    tmp_path: Path, sample_rate: int, channels: int
) -> None:
    """BUG 1: soundfile decode + resample to 16 kHz mono float32 ndarray."""
    import soundfile as sf

    from studio.subtitles import WHISPER_SAMPLE_RATE, _load_audio_16k_mono

    frames = sample_rate  # exactly 1.0 second
    if channels == 1:
        data = np.full(frames, 0.6, dtype=np.float32)
    else:
        # Left/right amplitudes average to 0.6, proving the channels are mixed.
        data = np.stack(
            [np.full(frames, 0.8, dtype=np.float32), np.full(frames, 0.4, dtype=np.float32)],
            axis=1,
        )
    wav = tmp_path / "narration.wav"
    sf.write(str(wav), data, sample_rate)

    audio = _load_audio_16k_mono(wav)

    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    expected_len = round(frames * WHISPER_SAMPLE_RATE / sample_rate)
    assert abs(len(audio) - expected_len) <= 2
    # Constant amplitude survives the resampler (skip edge transients).
    assert abs(float(np.mean(audio[100:-100])) - 0.6) < 5e-3


def test_render_subtitles_passes_ndarray_to_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG 1: faster-whisper must receive an ndarray, never a path string.

    The installed PyAV build raises TypeError inside faster-whisper's own
    ``decode_audio`` (``av.open(..., metadata_errors=...)``), so the pipeline
    decodes with soundfile and hands the model a ready waveform.
    """
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    env.subtitles.render_subtitles(project_dir, settings=_settings())
    model = env.created[0]
    assert model.transcribe_calls
    for audio, _kwargs in model.transcribe_calls:
        assert isinstance(audio, np.ndarray)
        assert not isinstance(audio, str)


# ---------------------------------------------------------------------------
# gon_vs_pitou_v6 lessons: readable minimum spans for short subtitle_text
# windows ("¡Pitou!" shouts) and for short caption blocks.
# ---------------------------------------------------------------------------


def _dialogue_times(line: str) -> tuple[float, float]:
    """(start, end) seconds parsed from one ASS Dialogue line."""
    fields = line.split(",")

    def _parse(ts: str) -> float:
        hours, minutes, rest = ts.strip().split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(rest)

    return _parse(fields[1]), _parse(fields[2])


def _make_shout_project(tmp_path: Path) -> Path:
    """_make_assemble_project with scene 1 carrying subtitle_text "¡Pitou!"."""
    project_dir = _make_assemble_project(tmp_path)
    manifest_path = project_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["scenes"][0]["subtitle_text"] = "¡Pitou!"
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def test_subtitle_text_short_window_expands_to_min_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A short detected window (a shout like "¡Pitou!") must not flash by:
    the subtitle_text window expands to MIN_SUBTITLE_SPAN, clamped by the
    scene's effective duration."""
    from studio.subtitles import MIN_SUBTITLE_SPAN

    project_dir = _make_shout_project(tmp_path)
    clip = project_dir / "02_clips" / "scene_01.mp4"
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script={"scene_01.wav": [(0.5, 0.9, "pitou")]},
        clip_durations={clip: 2.5},
        audio_durations={"scene_01.wav": 2.0},
    )
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    lines = _ass_lines(out, "Captions")
    assert len(lines) == 1
    # eff_dur = max(2.5, 2.0 + 0.35) = 2.5; the detected window (0.5, 0.9) is
    # 0.4s < MIN_SUBTITLE_SPAN, so it expands to (0.5, 0.5 + 1.4), which fits
    # under the scene bound eff_dur - 0.1 = 2.4.
    start, end = _dialogue_times(lines[0])
    assert start == pytest.approx(0.5)
    assert end == pytest.approx(0.5 + MIN_SUBTITLE_SPAN)


def test_subtitle_text_window_slide_back_when_scene_too_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the expanded window does not fit before the scene ends, the
    subtitle slides back to the scene start instead of clipping to a flash."""
    from studio.subtitles import MIN_SUBTITLE_SPAN

    project_dir = _make_shout_project(tmp_path)
    clip = project_dir / "02_clips" / "scene_01.mp4"
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script={"scene_01.wav": [(2.0, 2.3, "pitou")]},
        clip_durations={clip: 2.5},
        audio_durations={"scene_01.wav": 2.0},
    )
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    lines = _ass_lines(out, "Captions")
    assert len(lines) == 1
    start, end = _dialogue_times(lines[0])
    # Target end 2.0 + 1.4 = 3.4 > eff_dur - 0.1 = 2.4: the start slides back
    # to 0.0 and the end keeps the detected speech end, clamped to the bound.
    assert start == pytest.approx(0.0)
    assert end == pytest.approx(2.3)
    assert end - start >= MIN_SUBTITLE_SPAN


def test_scene_events_extends_short_blocks_without_overlap() -> None:
    """Blocks shorter than MIN_BLOCK_DURATION extend toward the next block
    start (or the scene end for the last one), never overlapping the next
    block: short shout captions stay readable instead of blinking out."""
    from studio.subtitles import MIN_BLOCK_DURATION, _scene_events

    words = [
        (0.0, 0.3, "uno"),
        (0.4, 0.7, "dos"),
        (0.8, 1.0, "tres"),
        (1.5, 1.8, "cuatro"),
        (1.9, 2.2, "cinco"),
        (2.3, 2.6, "seis"),
    ]
    events = _scene_events(words, offset=10.0, scene_end=15.0)
    assert len(events) == 2
    start1, end1 = _dialogue_times(events[0])
    start2, end2 = _dialogue_times(events[1])
    # Block 1 (1.0s < 1.2s) extends to the next block start (11.5), never past.
    assert start1 == pytest.approx(10.0)
    assert end1 == pytest.approx(11.5)
    assert end1 - start1 >= MIN_BLOCK_DURATION
    # The last block extends to the scene end (no overlap with the next scene).
    assert start2 == pytest.approx(11.5)
    assert end2 == pytest.approx(15.0)


def test_scene_events_backward_compatible_without_scene_end() -> None:
    """Without scene_end the timings stay exactly as before (no extension)."""
    from studio.subtitles import _scene_events

    words = [
        (0.0, 0.3, "uno"),
        (0.4, 0.7, "dos"),
        (0.8, 1.0, "tres"),
    ]
    events = _scene_events(words, offset=0.0)
    start, end = _dialogue_times(events[0])
    assert start == pytest.approx(0.0)
    assert end == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# h3_native subtitles (S3): whisper over the clip's NATIVE audio track
# ---------------------------------------------------------------------------


def _make_native_subtitles_project(tmp_path: Path, *, foley: tuple[int, ...] = ()) -> Path:
    """A 4-scene h3_native project: every scene has its clip on disk; the
    scenes in ``foley`` additionally carry the extracted native-audio wav
    (``foley_path``), the rest fall back to the temp clip demux."""
    data = _manifest_dict(project_id="native_subs_test", dialogue_engine="h3_native")
    for scene_id in range(1, 5):
        scene = data["scenes"][scene_id - 1]
        scene["clip_status"] = "rendered"
        scene["clip_path"] = f"02_clips/scene_{scene_id:02d}.mp4"
        scene["audio_status"] = "pending"
        scene["audio_path"] = None
        if scene_id in foley:
            scene["foley_status"] = "rendered"
            scene["foley_path"] = f"03_audio/scene_{scene_id:02d}_foley.wav"
    project_dir = tmp_path / "native_subs_test"
    for subdir in ("02_clips", "03_audio", "04_subtitles"):
        (project_dir / subdir).mkdir(parents=True)
    for scene_id in range(1, 5):
        (project_dir / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(b"clip")
        if scene_id in foley:
            (project_dir / "03_audio" / f"scene_{scene_id:02d}_foley.wav").write_bytes(b"wav")
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def _patch_native_demux(monkeypatch: pytest.MonkeyPatch, env: SimpleNamespace) -> None:
    """``subtitles.subprocess.run`` fake for the h3_native temp demux: it
    CREATES the temp wav the real ffmpeg would produce (the fixture clips are
    placeholder bytes) and records every invocation."""
    calls: list[list[str]] = []

    def fake_demux(cmd, **kwargs):
        argv = [str(arg) for arg in cmd]
        calls.append(argv)
        Path(argv[-1]).write_bytes(b"RIFF-fake-wav")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(env.subtitles, "subprocess", SimpleNamespace(run=fake_demux))
    env.demux_calls = calls


def test_subtitles_h3_native_karaoke_prefers_the_foley_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """h3_native karaoke whispers the clip's NATIVE audio: the foley
    extraction already on disk when present (no demux needed), and the temp
    demux wavs of the remaining blocks are unlinked after transcription."""
    project_dir = _make_native_subtitles_project(tmp_path, foley=(1, 2))
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script={
            "scene_01_foley.wav": [(0.0, 0.4, "katana"), (0.5, 0.9, "drawn")],
            "scene_02_foley.wav": [(0.0, 0.5, "steel")],
        },
    )
    _patch_native_demux(monkeypatch, env)
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    # Scenes 1-2 whisper their foley wav (the native audio H3 rendered);
    # scenes 3-4 demux to silence (script miss -> no events).
    assert [wav.name for wav in env.loaded[:2]] == [
        "scene_01_foley.wav",
        "scene_02_foley.wav",
    ]
    assert all(not wav.exists() for wav in env.loaded[2:])
    captions = _ass_lines(out, "Captions")
    assert captions, "the native speech must karaoke"
    assert "katana" in out.read_text(encoding="utf-8")


def test_subtitles_h3_native_demuxes_clip_audio_when_no_foley(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a foley extraction on disk, the block's audio is demuxed from
    the clip itself (mono 16 kHz temp wav) and whispered like any other
    narration: every scene gets karaoke events over its real native speech."""
    project_dir = _make_native_subtitles_project(tmp_path, foley=())
    env = _subtitles_env(monkeypatch, project_dir, script={})
    _patch_native_demux(monkeypatch, env)

    words = [(0.0, 0.4, "hola"), (0.5, 0.9, "mundo")]

    class _AnyWordsModel:
        """Whisper fake answering with ``words`` for ANY wav (the temp demux
        names are random mkstemp names, so the script dict cannot key them)."""

        def __init__(self, model_name: str, **kwargs: object) -> None:
            env.created.append(self)

        def transcribe(self, audio: object, **kwargs: object):
            segments = [
                SimpleNamespace(
                    words=[
                        SimpleNamespace(start=start, end=end, word=text)
                        for start, end, text in words
                    ]
                )
            ]
            return iter(segments), SimpleNamespace(language="en")

    monkeypatch.setattr(env.subtitles, "WhisperModel", _AnyWordsModel)
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    # One demux per scene, always from the clip itself.
    assert len(env.demux_calls) == 4
    for argv in env.demux_calls:
        assert argv[argv.index("-i") + 1].endswith(".mp4")
    assert len(env.loaded) == 4
    assert len(_ass_lines(out, "Captions")) == 4  # one karaoke block per scene


def test_subtitles_h3_native_silent_block_gets_no_subtitles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fully-silent native block (no detected speech) gets NO subtitles —
    never a flash of text over silence."""
    project_dir = _make_native_subtitles_project(tmp_path, foley=(1,))
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script={"scene_01_foley.wav": [(0.0, 0.4, "katana"), (0.5, 0.9, "drawn")]},
    )
    _patch_native_demux(monkeypatch, env)
    out = env.subtitles.render_subtitles(project_dir, settings=_settings())
    captions = _ass_lines(out, "Captions")
    # Only scene 1 gets karaoke events (2 words -> one block); 2-4 are silent.
    assert len(captions) == 1
    assert "katana" in captions[0]


def test_subtitles_cinema_native_block_follows_the_speech_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cinema style on an h3_native project whispers each block's native
    audio and pins the static line to the REAL speech window (expanded to
    MIN_SUBTITLE_SPAN when shorter), loading the model lazily ONCE."""
    from studio.subtitles import MIN_SUBTITLE_SPAN

    project_dir = _make_native_subtitles_project(tmp_path, foley=(1,))
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script={"scene_01_foley.wav": [(0.5, 0.9, "line"), (1.0, 1.5, "two")]},
    )
    _patch_native_demux(monkeypatch, env)
    out = env.subtitles.render_subtitles(project_dir, style="cinema", settings=_settings())
    lines = _ass_lines(out, "Captions")
    # Only scene 1 has detected speech; its line starts at the first word
    # (0.5s) and its 1.0s window expands to MIN_SUBTITLE_SPAN (1.4s).
    assert len(lines) == 1
    start, end = _dialogue_times(lines[0])
    assert start == pytest.approx(0.5)
    assert end == pytest.approx(0.5 + MIN_SUBTITLE_SPAN)
    # One whisper model, loaded lazily inside the loop and reused.
    assert len(env.created) == 1


def test_subtitles_cinema_tts_manifest_never_loads_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lazy-whisper contract holds for tts-only manifests too: the cinema
    style never instantiates the model when no native block exists."""
    project_dir = _make_assemble_project(tmp_path)
    env = _subtitles_env(monkeypatch, project_dir, script=_script_two_scenes())
    out = env.subtitles.render_subtitles(project_dir, style="cinema", settings=_settings())
    assert env.created == []
    # Scenes 1-2 carry narration text; the silent 3-4 contribute no lines.
    assert len(_ass_lines(out, "Captions")) == 2


def test_assemble_graph_splits_concat_audio_for_ducking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG 2: the concat audio label must be split before double consumption."""
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch, project_dir)
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    # Bloque 6: the concatenated voice gets the clarity EQ first; [ca_eq] then
    # feeds the sidechain detector and the mix, split exactly once.
    assert "[ca]highpass=f=85,equalizer=f=3000:t=q:w=1.5:g=2.0[ca_eq]" in graph
    assert "[ca_eq]asplit=2[ca_sc][ca_mix]" in graph
    # FFmpeg sidechaincompress keeps and outputs the FIRST stream and discards
    # the SECOND (the trigger), so the music bed must be first; reversed, the
    # bed is dropped and the reel has no music at all. Cinema v6 carves the
    # bed's vocal band first ([msc] -> [msc_eq]) before the duck.
    assert "[msc_eq][ca_sc]sidechaincompress=" in graph
    # Bloque 4: the SFX bed rides on top of the ducked mix (scenes 3-4 are
    # voice-less, so they always contribute an impact hit).
    assert "[ca_mix][ducked][sfxbed]amix=inputs=3:duration=first:normalize=0[mixed]" in graph
    # [ca] is defined once (concat output) and consumed once (asplit input);
    # any extra occurrence would be a second consumer, which ffmpeg rejects.
    assert graph.count("[ca]") == 2
    assert "[ca][msc]sidechaincompress" not in graph
    assert "[ca_sc][msc]sidechaincompress" not in graph
    assert "[ca][ducked]amix" not in graph


def test_assemble_silent_scene_audio_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG 3: silent-scene branches must be cut; anullsrc never ends by itself.

    ``apad`` only inserts padding after the input reaches EOF, which the
    infinite ``anullsrc`` source never does; the unbounded branch stalled the
    whole filtergraph (ffmpeg pinned the CPU and grew past 19 GB RSS on a
    3.7 s reel). ``atrim`` caps the silence at the scene duration instead.
    """
    project_dir = _make_assemble_project(tmp_path)
    env = _assemble_env(monkeypatch, project_dir)
    env.assemble.render_final(project_dir)
    cmd = env.ffmpeg.ffmpeg_calls[0]
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count("anullsrc=") == 2  # scenes 3 and 4 have no narration
    assert re.search(r"anullsrc=r=48000:cl=mono,atrim=duration=[\d.]+,aformat=", graph)


def test_escape_filter_path_escapes_filtergraph_specials() -> None:
    """BUG 2 hardening: brackets, comma and semicolon must be escaped too."""
    from studio.assemble import _escape_filter_path

    raw = "/tmp/a[b],c;d:e'f\\g"
    escaped = _escape_filter_path(Path(raw))
    assert escaped == "/tmp/a\\[b\\]\\,c\\;d\\:e\\'f\\\\g"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not in PATH")
def test_assemble_filtergraph_accepted_by_real_ffmpeg(tmp_path: Path) -> None:
    """BUG 2 end-to-end: real ffmpeg must accept the generated filtergraph.

    Builds tiny real media, runs the full ``render_final`` (real ffprobe,
    soundfile and ffmpeg) and would fail with the exact "Error binding
    filtergraph" the GPU run hit while [ca] was consumed twice.
    """
    import subprocess

    import soundfile as sf

    from studio import assemble
    from studio.comfy import load_manifest
    from studio.subtitles import _render_ass

    project_dir = _make_assemble_project(tmp_path)
    # Black lead on scene 2: the real-ffmpeg run must also accept the labeled
    # drawbox chain that repaints pure black over the black windows AFTER the
    # grade (a standalone unlabeled chain is rejected by filter_complex:
    # "Cannot find an unused video input stream").
    manifest_path = project_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["scenes"][1]["black_lead_sec"] = 0.8
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    # Replace the placeholder clips with tiny real videos (video-only).
    for scene_id in (1, 2, 3, 4):
        clip = project_dir / "02_clips" / f"scene_{scene_id:02d}.mp4"
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=64x64:r=24:d=0.5",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                str(clip),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    # Replace the placeholder wavs with 1 s of real silence at 48 kHz.
    for scene_id in (1, 2):
        wav = project_dir / "03_audio" / f"scene_{scene_id:02d}.wav"
        sf.write(str(wav), np.zeros(48000, dtype=np.float32), 48000)
    # Real production captions so the ass filter is exercised too.
    captions = project_dir / "04_subtitles" / "captions.ass"
    captions.write_text(
        _render_ass(load_manifest(project_dir), "DejaVu Sans", []), encoding="utf-8"
    )

    settings = Settings(_env_file=None, assets_dir=tmp_path / "assets")
    manifest = assemble.render_final(project_dir, settings=settings)

    assert manifest.final_video_path == "05_output/draft.mp4"
    assert (project_dir / "05_output" / "draft.mp4").is_file()


# ---------------------------------------------------------------------------
# CLI: Bloque 3 commands
# ---------------------------------------------------------------------------


def test_cli_registers_block3_commands() -> None:
    from typer.testing import CliRunner

    from studio.cli import app

    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("revise", "tts", "subtitles", "assemble", "build"):
        assert command in result.output


def test_build_runs_all_stages_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import cli

    # The project already has its ACE-Step bed on disk: the music step is
    # skipped. Cinema v5 exact TTS -> clip timing: keyframes first, then the
    # narration, THEN the clips (sized to the wav on disk), then the rest.
    data = _manifest_dict(music_path="03_audio/bgm.mp3")
    (tmp_path / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (tmp_path / "03_audio").mkdir()
    (tmp_path / "03_audio" / "bgm.mp3").write_bytes(b"bed")
    calls: list[str] = []
    monkeypatch.setattr(cli, "render", lambda *args, **kwargs: calls.append("render"))
    # Bloque 6: the foley stage runs after render whenever the MMAudio workflow
    # is installed; patched here so the test is hermetic either way.
    monkeypatch.setattr(
        cli.comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(cli, "foley", lambda *args, **kwargs: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *args, **kwargs: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *args, **kwargs: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *args, **kwargs: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *args, **kwargs: calls.append("assemble"))
    cli.build(tmp_path, stage_all=False, no_unload=False, backend="wan")
    # render(images) -> tts -> render(clips) -> foley -> subtitles -> assemble.
    assert calls == ["render", "tts", "render", "foley", "subtitles", "assemble"]


def test_build_stage_all_forces_full_reprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import cli

    forces: list[bool] = []
    monkeypatch.setattr(
        cli, "render", lambda *args, **kwargs: forces.append(kwargs.get("force", False))
    )
    monkeypatch.setattr(
        cli.comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(
        cli, "foley", lambda *args, **kwargs: forces.append(kwargs.get("force", False))
    )
    monkeypatch.setattr(
        cli, "music", lambda *args, **kwargs: forces.append(kwargs.get("force", False))
    )
    monkeypatch.setattr(cli, "tts", lambda *args, **kwargs: forces.append(kwargs.get("force", False)))
    monkeypatch.setattr(cli, "subtitles", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "assemble", lambda *args, **kwargs: None)
    # build() now fail-fasts on a missing manifest (it reads it to inherit
    # dialogue_engine), so give it a valid one. stage_all still forces the
    # music step via _music_pending(stage_all=True) even with no bed on disk.
    data = _manifest_dict()
    (tmp_path / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    cli.build(tmp_path, stage_all=True, no_unload=False, backend="wan")
    # Cinema v5 order: render(images), tts, render(clips), foley and music all
    # receive force=True from --stage-all (tts moved before the clips stage).
    assert forces == [True, True, True, True, True]


def _build_foley_source_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    mmaudio_installed: bool,
) -> tuple[object, list[str], list[str]]:
    """Hermetic ``cli.build`` env: every heavy stage records into ``calls``,
    the MMAudio workflow presence is patched, and console output is captured.
    Returns ``(cli_module, calls, printed_lines)``."""
    from studio import cli

    data = _manifest_dict()
    (tmp_path / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(cli, "render", lambda *a, **k: calls.append("render"))
    monkeypatch.setattr(cli, "tts", lambda *a, **k: calls.append("tts"))
    monkeypatch.setattr(cli, "foley", lambda *a, **k: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **k: calls.append("music"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **k: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **k: calls.append("assemble"))
    monkeypatch.setattr(cli, "_music_pending", lambda project_dir, *, stage_all: False)
    monkeypatch.setattr(
        cli.comfy,
        "mmaudio_workflow_path",
        lambda: Path("workflows/mmaudio_api.json") if mmaudio_installed else None,
    )
    # Keep the H3 auto-detection hermetic too (backend="wan" evaluates it).
    monkeypatch.setattr(cli.comfy, "minimax_h3_workflow_path", lambda: None)
    monkeypatch.setattr(cli.comfy, "minimax_h3_ref2va_workflow_path", lambda: None)
    printed: list[str] = []

    class _FakeConsole:
        def print(self, *args: object, **kwargs: object) -> None:
            printed.append(" ".join(str(a) for a in args))

    monkeypatch.setattr(cli, "console", _FakeConsole())
    return cli, calls, printed


def test_build_foley_source_auto_skips_foley_under_h3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'auto' (default) keeps the historical gate: H3 native audio replaces
    the foley pass even when the MMAudio workflow is installed."""
    cli, calls, _printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="minimax_h3", foley_source="auto",
    )
    assert "foley" not in calls
    assert calls.count("render") == 2  # images + clips still run


def test_build_foley_source_mmaudio_overrides_h3_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'mmaudio' ALWAYS runs the foley pass when the workflow is installed,
    even under an active H3 backend (the operator opted into MMAudio foley)."""
    cli, calls, _printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="minimax_h3", foley_source="mmaudio",
    )
    assert "foley" in calls


def test_build_foley_source_mmaudio_forces_under_h3_without_stage_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression pin: ``--foley-source mmaudio`` over an H3-active build runs
    the foley pass with ``force=True`` even WITHOUT ``--stage-all`` — the
    operator explicitly opted into the MMAudio pass, so an existing foley bed
    must be OVERWRITTEN, not skipped as already-rendered."""
    cli, calls, _printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    forces: list[bool | None] = []

    def _fake_foley(*args: object, **kwargs: object) -> None:
        calls.append("foley")
        forces.append(kwargs.get("force"))  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "foley", _fake_foley)
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="minimax_h3", foley_source="mmaudio",
    )
    assert calls.count("foley") == 1
    assert forces == [True]


def test_build_foley_auto_under_wan_does_not_force_without_stage_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'auto' without an H3 backend keeps the historical smart-skip: the foley
    pass runs with ``force=stage_all`` (False here), so already-rendered beds
    are not recomputed."""
    cli, calls, _printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    forces: list[bool | None] = []

    def _fake_foley(*args: object, **kwargs: object) -> None:
        calls.append("foley")
        forces.append(kwargs.get("force"))  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "foley", _fake_foley)
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="wan", foley_source="auto",
    )
    assert calls.count("foley") == 1
    assert forces == [False]


def test_build_foley_source_mmaudio_without_workflow_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'mmaudio' without workflows/mmaudio_api.json: no foley pass + a
    yellow warning instead of a silent skip."""
    cli, calls, printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=False
    )
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="wan", foley_source="mmaudio",
    )
    assert "foley" not in calls
    assert any("not installed" in line for line in printed)


def test_build_foley_source_h3_silent_when_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'h3' with an active H3 backend: no foley pass and NO warning (the
    requested source is exactly what is running)."""
    cli, calls, printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="minimax_h3", foley_source="h3",
    )
    assert "foley" not in calls
    assert not any("no H3 backend" in line for line in printed)


def test_build_foley_source_h3_without_backend_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'h3' without any H3 backend: no foley pass + a yellow warning (the
    clips carry no native audio, so no sound design runs at all)."""
    cli, calls, printed = _build_foley_source_env(
        monkeypatch, tmp_path, mmaudio_installed=True
    )
    cli.build(  # type: ignore[attr-defined]
        tmp_path, stage_all=False, no_unload=False,
        backend="wan", foley_source="h3",
    )
    assert "foley" not in calls
    assert any("no H3 backend is active" in line for line in printed)


def test_cli_build_exposes_foley_source_option() -> None:
    """--foley-source is a documented build option with the three choices."""
    from typer.testing import CliRunner

    from studio import cli

    result = CliRunner().invoke(cli.app, ["build", "--help"])
    assert result.exit_code == 0
    assert "--foley-source" in result.output


# ---------------------------------------------------------------------------
# mcp_server
# ---------------------------------------------------------------------------


def _mcp_projects_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    return projects


def test_mcp_server_registers_block3_tools() -> None:
    import asyncio

    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert {
        "create_episode",
        "inspect_episode",
        "revise_scene",
        "render_episode",
        "assemble_episode",
    } <= names


def test_mcp_resolves_project_slugs_inside_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _mcp_projects_env(monkeypatch, tmp_path)
    from studio import mcp_server

    project = projects / "ep1"
    project.mkdir()
    (project / "manifest.json").write_text("{}", encoding="utf-8")
    assert mcp_server._resolve_project_dir("ep1") == project.resolve()
    assert mcp_server._resolve_project_dir(str(project)) == project.resolve()


def test_mcp_rejects_paths_outside_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = _mcp_projects_env(monkeypatch, tmp_path)
    from studio import mcp_server

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="inside"):
        mcp_server._resolve_project_dir(str(outside))
    with pytest.raises(ValueError, match="inside"):
        mcp_server._resolve_project_dir("../outside")
    with pytest.raises(ValueError, match="manifest.json"):
        mcp_server._resolve_project_dir("ghost")
    assert projects.is_dir()