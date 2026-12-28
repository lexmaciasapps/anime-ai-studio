"""Unit tests for Japanese narration + ACE-Step 1.5 original soundtracks.

Covers (mocked httpx/soundfile/whisper only: no GPU, no real network):
  S1 schemas: language "ja", subtitle_language, music_lyrics, music_path and
     per-scene subtitle_text, with 100% backward compatibility for old files.
  S2 tts: LANGUAGE_NAMES["ja"] -> "Japanese" passed to generate_voice_design.
  S3 subtitles: subtitle_text scenes karaoke the English translation inside
     the whisper-detected speech window (no Japanese on screen), with a
     duration fallback when whisper returns no tokens; None keeps the
     whisper word-by-word flow untouched.
  S4 comfy: patch_ace_step_workflow against the REAL workflow JSON and
     render_music end-to-end (queue/history/view, extension-aware download,
     manifest.music_path persisted, existing bed respected unless force).
  S5 assemble: _resolve_music priority explicit > project bed > assets > None.
  S6 cli/mcp: `studio music`, `--lang ja`, the build music hook and the
     generate_music MCP tool (VRAM freed even on failure).
  Bloque 5 (post-review of pain_destroys_konoha draft): hiragana/katakana
     phonetics for ja narration, flexible ethnicity, English metadata for ja
     reels, strict physical chronology, TTS silence trim + anti-loop guard,
     and the present-music / subtle-whoosh mix.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from studio import assemble, cli, comfy, prompts, subtitles, tts
from studio.config import Settings
from studio.schemas import ProjectManifest

DEAD_COMFYUI_URL = "http://127.0.0.1:9"

# CJK/kana range: must NEVER appear in karaoke subtitle lines.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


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
        "image_prompt": f"photorealistic dark rainy shibuya street scene {scene_id} at night",
        "motion_prompt": "slow push in through the rain",
        "camera_movement": "static",
        "sfx_cue": "heavy rain, distant thunder",
    }
    base.update(overrides)
    return base


def manifest_dict(**overrides: Any) -> dict:
    """Valid manifest: 4 scenes summing to 15.0s, no new Bloque 5 fields."""
    base: dict[str, Any] = {
        "project_id": "music_ja_test",
        "title": "Music JA Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Who survives Shibuya?",
        "caption": "A dark fantasy reel built for the test suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "epic dark fantasy film score, gothic choir, 72 BPM",
        "cta_comment_question": "Who would win?",
        "characters": ["Ryomen Sukuna"],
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
# S1 — schemas: ja fields + backward compatibility
# ---------------------------------------------------------------------------


def test_legacy_manifest_loads_with_new_field_defaults() -> None:
    manifest = ProjectManifest.model_validate(manifest_dict())
    assert manifest.language == "en"
    assert manifest.subtitle_language is None
    assert manifest.music_lyrics == "[Instrumental]"
    assert manifest.music_path is None
    assert all(scene.subtitle_text is None for scene in manifest.scenes)


def test_japanese_manifest_validates() -> None:
    data = manifest_dict(language="ja", subtitle_language="en")
    data["scenes"][0]["subtitle_text"] = "Feel pain."
    manifest = ProjectManifest.model_validate(data)
    assert manifest.language == "ja"
    assert manifest.subtitle_language == "en"
    assert manifest.scenes[0].subtitle_text == "Feel pain."


def test_language_literal_rejects_unknown_language() -> None:
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(manifest_dict(language="fr"))


def test_subtitle_language_rejects_japanese() -> None:
    # Subtitles are en/es only: a ja reel subtitles IN english, never in ja.
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(manifest_dict(subtitle_language="ja"))


# ---------------------------------------------------------------------------
# Director prompt contract
# ---------------------------------------------------------------------------


def _normalized_prompt() -> str:
    return " ".join(prompts.DIRECTOR_SYSTEM_PROMPT.split())


def test_prompt_documents_japanese_narration_and_subtitles() -> None:
    text = _normalized_prompt()
    assert "JA" in text or "japanese" in text.lower()
    assert "Feel pain." in text
    assert "subtitle_text" in text
    assert "subtitle_language" in text


def test_prompt_documents_ace_step_music_lyrics() -> None:
    text = _normalized_prompt()
    assert "ACE-Step" in text
    assert "[Instrumental]" in text
    assert "[Choir - Haunting Dark Chants]" in text


# ---------------------------------------------------------------------------
# S2 — tts: Japanese voice language
# ---------------------------------------------------------------------------


def test_language_names_include_japanese() -> None:
    assert tts.LANGUAGE_NAMES == {"en": "English", "es": "Spanish", "ja": "Japanese"}


class _FakeQwen3TTS:
    loads: ClassVar[list[tuple[str, dict, Any]]] = []
    #: Per-call waveform queue (popped FIFO); empty -> default loud 1s tone.
    queue: ClassVar[list[np.ndarray]] = []

    def __init__(self, name: str, **kwargs: Any) -> None:
        self.name = name
        self.kwargs = kwargs
        self.generate_calls: list[dict] = []

    @classmethod
    def from_pretrained(cls, name: str, **kwargs: Any) -> _FakeQwen3TTS:
        instance = cls(name, **kwargs)
        cls.loads.append((name, kwargs, instance))
        return instance

    def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.generate_calls.append(kwargs)
        wave = (
            _FakeQwen3TTS.queue.pop(0)
            if _FakeQwen3TTS.queue
            else np.full(24000, 0.25, dtype=np.float32)
        )
        return ([wave], 24000)


class _FakeSFWrite:
    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.calls: list[tuple[Path, np.ndarray, int]] = []

    def write(self, path: Any, data: Any, sample_rate: int) -> None:
        audio_path = Path(str(path))
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        self.calls.append((audio_path, np.asarray(data), sample_rate))
        audio_path.write_bytes(b"wav-placeholder")


def _tts_env(monkeypatch: pytest.MonkeyPatch, project_dir: Path) -> SimpleNamespace:
    _FakeQwen3TTS.loads.clear()
    _FakeQwen3TTS.queue.clear()
    monkeypatch.setattr(tts, "Qwen3TTSModel", _FakeQwen3TTS)
    fake_sf = _FakeSFWrite(project_dir)
    monkeypatch.setattr(tts, "sf", fake_sf)
    monkeypatch.setattr(
        tts,
        "torch",
        SimpleNamespace(
            bfloat16="BF16-SENTINEL",
            cuda=SimpleNamespace(empty_cache=lambda: None),
        ),
    )
    monkeypatch.setattr(tts, "unload_strata", lambda **kw: True)
    monkeypatch.setattr(tts, "free_comfyui", lambda **kw: True)
    return SimpleNamespace(
        tts=tts, fake_sf=fake_sf, settings=make_settings(tts_device="cuda:0")
    )


def test_tts_renders_japanese_narration_with_japanese_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Natural Japanese (kanji + kana) narration reaches Qwen3-TTS
    PHONETICIZED: the deterministic pykakasi conversion runs right before
    synthesis, so the model only ever sees clean hiragana readings."""
    data = manifest_dict(language="ja")
    for index, scene in enumerate(data["scenes"], start=1):
        scene["narration_text"] = ["痛みを感じろ。", "神羅天征！", "闇に沈め。", "覚悟しろ！"][index - 1]
    project_dir = write_project(tmp_path, data)
    env = _tts_env(monkeypatch, project_dir)
    env.tts.render_audio(project_dir, settings=env.settings)
    _, _, model = _FakeQwen3TTS.loads[0]
    assert {call["language"] for call in model.generate_calls} == {"Japanese"}
    assert [call["text"] for call in model.generate_calls] == [
        "いたみをかんじろ。",
        "しんらてんせい！",
        "やみにしずめ。",
        "かくごしろ！",
    ]


# ---------------------------------------------------------------------------
# S3 — subtitles: subtitle_text inside the Japanese speech window
# ---------------------------------------------------------------------------


def _make_subtitle_project(tmp_path: Path, *, with_subtitles: bool) -> Path:
    """4 scenes: 1-2 narrated (audio on disk), 3-4 silent."""
    data = manifest_dict(project_id="sub_ja_test", language="ja")
    for scene_id in range(1, 5):
        scene = data["scenes"][scene_id - 1]
        narrated = scene_id in (1, 2)
        scene["narration_text"] = "痛みを感じろ。" if narrated else ""
        scene["image_status"] = "rendered"
        scene["clip_status"] = "rendered"
        scene["image_path"] = f"01_images/scene_{scene_id:02d}.png"
        scene["clip_path"] = f"02_clips/scene_{scene_id:02d}.mp4"
        scene["audio_status"] = "rendered" if narrated else "pending"
        scene["audio_path"] = f"03_audio/scene_{scene_id:02d}.wav" if narrated else None
        if narrated and with_subtitles:
            scene["subtitle_text"] = (
                "Feel pain. Walk on." if scene_id == 1 else "Almighty Push!"
            )
    project_dir = tmp_path / "sub_ja_test"
    for subdir in ("01_images", "02_clips", "03_audio", "04_subtitles"):
        (project_dir / subdir).mkdir(parents=True)
    for scene_id in range(1, 5):
        (project_dir / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(b"clip")
        if scene_id in (1, 2):
            (project_dir / "03_audio" / f"scene_{scene_id:02d}.wav").write_bytes(b"wav")
    (project_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project_dir


def _subtitles_env(
    monkeypatch: pytest.MonkeyPatch,
    project_dir: Path,
    *,
    script: dict[str, list[tuple[float, float, str]]],
    audio_durations: dict[str, float] | None = None,
) -> SimpleNamespace:
    ffmpeg_calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        argv = [str(arg) for arg in args]
        if argv[0] == "ffprobe":
            # Default clip duration 5.0s for every scene clip.
            return SimpleNamespace(stdout=json.dumps({"format": {"duration": "5.000"}}))
        ffmpeg_calls.append(argv)
        return SimpleNamespace(stdout="")

    durations = audio_durations or {}

    def fake_info(path: Any) -> SimpleNamespace:
        name = Path(str(path)).name
        return SimpleNamespace(duration=durations.get(name, 3.0))

    monkeypatch.setattr(assemble.subprocess, "run", fake_run)
    monkeypatch.setattr(assemble, "sf", SimpleNamespace(info=fake_info))
    # subtitles.sf.info backs the no-token speech-window fallback.
    monkeypatch.setattr(subtitles, "sf", SimpleNamespace(info=fake_info))
    loaded: list[Path] = []

    def fake_load(wav: Path) -> np.ndarray:
        loaded.append(wav)
        return np.zeros(16000, dtype=np.float32)

    monkeypatch.setattr(subtitles, "_load_audio_16k_mono", fake_load)

    class _FakeWhisperModel:
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            self.model_name = model_name
            self.kwargs = kwargs

        def transcribe(self, audio: Any, **kwargs: Any):
            words = script.get(loaded[-1].name, [])
            segments = [
                SimpleNamespace(
                    words=[
                        SimpleNamespace(start=start, end=end, word=text)
                        for start, end, text in words
                    ]
                )
            ]
            return iter(segments), SimpleNamespace(language="ja")

    monkeypatch.setattr(subtitles, "WhisperModel", _FakeWhisperModel)
    return SimpleNamespace(
        subtitles=subtitles, loaded=loaded, ffmpeg_calls=ffmpeg_calls
    )


def _ass_dialogue(ass_path: Path, style: str) -> list[str]:
    return [
        line
        for line in ass_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("Dialogue:") and f",{style}," in line
    ]


def test_subtitle_text_scenes_karaoke_english_inside_speech_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_subtitle_project(tmp_path, with_subtitles=True)
    # Whisper detects the REAL Japanese speech window; its tokens are only
    # timing anchors, never subtitle text.
    script = {
        "scene_01.wav": [
            (0.3, 0.9, "イタミ"),
            (1.0, 1.6, "ヲ"),
            (1.7, 2.6, "カンジテ"),
        ],
        "scene_02.wav": [],  # no tokens -> duration fallback window
    }
    env = _subtitles_env(
        monkeypatch,
        project_dir,
        script=script,
        audio_durations={"scene_01.wav": 2.6, "scene_02.wav": 3.0},
    )
    out = env.subtitles.render_subtitles(project_dir, settings=make_settings())
    captions = _ass_dialogue(out, "Captions")
    text = " ".join(captions)
    # The English translation is on screen, the Japanese narration is not.
    assert "Feel" in text and "pain." in text
    assert "Walk" in text and "on." in text
    assert "Almighty" in text and "Push!" in text
    assert not _CJK_RE.search(text), f"Japanese leaked into subtitles: {text}"
    # Scene 1 words are spread inside the whisper window [0.3, 2.6].
    first = captions[0]
    assert ",0:00:00.30," in first, first
    # No single-word karaoke blocks (orphan absorption still applies).
    for line in captions:
        words = re.sub(r"\{\\kf\d+\}", "", line.split(",,", 1)[-1]).split()
        assert len(words) >= 2, f"single-word block: {line}"
    # Scene 2 offset: both scenes are 5.0s effective (clip 5.0 >= audio+0.35).
    scene2_lines = [line for line in captions if "Almighty" in line or "Push!" in line]
    assert scene2_lines and ",0:00:05.10," in scene2_lines[0], scene2_lines


def test_subtitle_text_none_keeps_whisper_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _make_subtitle_project(tmp_path, with_subtitles=False)
    script = {"scene_01.wav": [(0.2, 1.0, "イタミ"), (1.1, 2.0, "ヲ")]}
    env = _subtitles_env(monkeypatch, project_dir, script=script)
    out = env.subtitles.render_subtitles(project_dir, settings=make_settings())
    captions = _ass_dialogue(out, "Captions")
    text = " ".join(captions)
    assert "イタミ" in text and "ヲ" in text


# ---------------------------------------------------------------------------
# S4 — comfy: ACE-Step patching + render_music
# ---------------------------------------------------------------------------


def test_patch_ace_step_workflow_targets_real_nodes() -> None:
    workflow = comfy.load_workflow(comfy.ACE_STEP_WORKFLOW)
    original = json.loads(json.dumps(workflow))
    patched = comfy.patch_ace_step_workflow(
        workflow,
        tags="epic gothic choir, 72 BPM",
        lyrics="[Instrumental]",
        duration_sec=60.0,
        seed=7,
    )
    text_node = nodes_of(patched, "TextEncodeAceStepAudio1.5")[0]
    latent_node = nodes_of(patched, "EmptyAceStep1.5LatentAudio")[0]
    sampler_node = nodes_of(patched, "KSampler")[0]
    assert patched[text_node]["inputs"]["tags"] == "epic gothic choir, 72 BPM"
    assert patched[text_node]["inputs"]["lyrics"] == "[Instrumental]"
    # Duration must agree between the text encoder and the empty latent.
    assert patched[text_node]["inputs"]["duration"] == 60.0
    assert patched[latent_node]["inputs"]["seconds"] == 60.0
    # The seed lands on BOTH the text encoder and the KSampler.
    assert patched[text_node]["inputs"]["seed"] == 7
    assert patched[sampler_node]["inputs"]["seed"] == 7
    # The input workflow is never mutated (deepcopy contract).
    assert workflow == original


def test_patch_ace_step_workflow_dynamic_bpm_from_tags() -> None:
    """An explicit '<n> bpm' marker in tags patches the text encoder's bpm
    input; without the marker the workflow's fixed default BPM survives."""
    workflow = comfy.load_workflow(comfy.ACE_STEP_WORKFLOW)
    text_node = nodes_of(workflow, "TextEncodeAceStepAudio1.5")[0]
    default_bpm = workflow[text_node]["inputs"]["bpm"]

    # Marker present -> bpm patched.
    patched = comfy.patch_ace_step_workflow(workflow, tags="driving 140bpm battle theme")
    assert patched[text_node]["inputs"]["bpm"] == 140

    # Case-insensitive, optional space, 2-3 digit numbers.
    patched = comfy.patch_ace_step_workflow(workflow, tags="slow, 68 BPM dirge")
    assert patched[text_node]["inputs"]["bpm"] == 68
    patched = comfy.patch_ace_step_workflow(workflow, tags="hybrid 99bpm trap")
    assert patched[text_node]["inputs"]["bpm"] == 99

    # No marker -> the fixed default BPM is untouched.
    patched = comfy.patch_ace_step_workflow(workflow, tags="epic gothic choir")
    assert patched[text_node]["inputs"]["bpm"] == default_bpm

    # No tags at all -> untouched.
    patched = comfy.patch_ace_step_workflow(workflow, lyrics="[Instrumental]")
    assert patched[text_node]["inputs"]["bpm"] == default_bpm


def test_patch_ace_step_workflow_bpm_clamped_to_60_180() -> None:
    """Out-of-range BPM markers clamp to the musically valid 60-180 range."""
    workflow = comfy.load_workflow(comfy.ACE_STEP_WORKFLOW)
    text_node = nodes_of(workflow, "TextEncodeAceStepAudio1.5")[0]

    patched = comfy.patch_ace_step_workflow(workflow, tags="extreme 300bpm speedcore")
    assert patched[text_node]["inputs"]["bpm"] == 180
    patched = comfy.patch_ace_step_workflow(workflow, tags="ultra slow 12bpm drone")
    assert patched[text_node]["inputs"]["bpm"] == 60
    # Boundary values stay as-is.
    patched = comfy.patch_ace_step_workflow(workflow, tags="exactly 60bpm")
    assert patched[text_node]["inputs"]["bpm"] == 60
    patched = comfy.patch_ace_step_workflow(workflow, tags="exactly 180bpm")
    assert patched[text_node]["inputs"]["bpm"] == 180


def make_music_mock(
    *, filename: str = "bgm_out.mp3", content: bytes = b"music-bytes"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating prompt/history/view for ACE-Step."""
    state: dict[str, Any] = {"prompts": 0, "workflows": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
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
                            "106": {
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


def test_render_music_end_to_end_persists_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    client, state = make_music_mock()
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    path = comfy.render_music(
        project_dir, settings=settings, client=client
    )
    assert path == project_dir / "03_audio" / "bgm.mp3"
    assert path.read_bytes() == b"music-bytes"
    assert state["prompts"] == 1
    manifest = ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    assert manifest.music_path == "03_audio/bgm.mp3"
    # The submitted workflow carries the manifest mood/lyrics and a bed long
    # enough for the reel: max(45, 15 + 10) = 45s.
    sent = state["workflows"][0]
    text_node = nodes_of(sent, "TextEncodeAceStepAudio1.5")[0]
    latent_node = nodes_of(sent, "EmptyAceStep1.5LatentAudio")[0]
    assert sent[text_node]["inputs"]["tags"] == manifest_dict()["music_mood"]
    assert sent[text_node]["inputs"]["lyrics"] == "[Instrumental]"
    assert sent[text_node]["inputs"]["duration"] == comfy.MUSIC_MIN_DURATION
    assert sent[latent_node]["inputs"]["seconds"] == comfy.MUSIC_MIN_DURATION
    # A random seed was applied to both nodes and is reproducible per run.
    seed = sent[text_node]["inputs"]["seed"]
    assert isinstance(seed, int)
    assert sent[nodes_of(sent, "KSampler")[0]]["inputs"]["seed"] == seed


def test_render_music_duration_scales_with_reel(tmp_path: Path) -> None:
    # 10 scenes x 5.0s = 50s reel -> bed 60s (> 45s floor).
    scenes = [scene_dict(i, duration_sec=5.0) for i in range(1, 11)]
    data = manifest_dict(scenes=scenes, target_duration_sec=50.0)
    project_dir = write_project(tmp_path, data)
    client, state = make_music_mock()
    comfy.render_music(
        project_dir, settings=make_settings(comfyui_url=DEAD_COMFYUI_URL), client=client
    )
    sent = state["workflows"][0]
    text_node = nodes_of(sent, "TextEncodeAceStepAudio1.5")[0]
    latent_node = nodes_of(sent, "EmptyAceStep1.5LatentAudio")[0]
    assert sent[text_node]["inputs"]["duration"] == 60.0
    assert sent[latent_node]["inputs"]["seconds"] == 60.0


def test_render_music_follows_real_output_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    client, _ = make_music_mock(filename="track.wav", content=b"riff")
    path = comfy.render_music(
        project_dir, settings=make_settings(comfyui_url=DEAD_COMFYUI_URL), client=client
    )
    assert path == project_dir / "03_audio" / "bgm.wav"
    manifest = ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )
    assert manifest.music_path == "03_audio/bgm.wav"


def test_render_music_respects_existing_bed_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    existing = project_dir / "03_audio" / "bgm.mp3"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"old-bed")
    manifest_data = manifest_dict(music_path="03_audio/bgm.mp3")
    (project_dir / "manifest.json").write_text(
        json.dumps(manifest_data, indent=2), encoding="utf-8"
    )
    client, state = make_music_mock()
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    path = comfy.render_music(project_dir, settings=settings, client=client)
    assert path == existing
    assert state["prompts"] == 0
    assert existing.read_bytes() == b"old-bed"
    # --force re-renders and overwrites the bed.
    path = comfy.render_music(project_dir, force=True, settings=settings, client=client)
    assert state["prompts"] == 1
    assert path.read_bytes() == b"music-bytes"


def test_render_music_without_workflow_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    monkeypatch.setattr(comfy, "music_workflow_path", lambda: None)
    client, state = make_music_mock()
    path = comfy.render_music(
        project_dir,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert path is None
    assert state["prompts"] == 0


# ---------------------------------------------------------------------------
# S5 — assemble: music priority
# ---------------------------------------------------------------------------


def test_resolve_music_priority_explicit_over_project_bed_over_assets(
    tmp_path: Path,
) -> None:
    settings = make_settings(assets_dir=tmp_path / "assets")
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    project_bed = project_dir / "03_audio" / "bgm.mp3"
    project_bed.parent.mkdir(parents=True)
    project_bed.write_bytes(b"bed")
    assets = settings.assets_dir / "music"
    assets.mkdir(parents=True)
    (assets / "track.wav").write_bytes(b"assets-track")
    manifest = ProjectManifest.model_validate(manifest_dict())

    # 1. explicit --music wins over everything.
    explicit = tmp_path / "custom.mp3"
    explicit.write_bytes(b"custom")
    assert assemble._resolve_music(settings, explicit, project_dir, manifest) == explicit

    # 2. the project's own bed beats assets/music.
    manifest.music_path = "03_audio/bgm.mp3"
    assert assemble._resolve_music(settings, None, project_dir, manifest) == project_bed

    # 3. a dangling music_path falls through to assets/music.
    manifest.music_path = "03_audio/gone.mp3"
    assert assemble._resolve_music(settings, None, project_dir, manifest) == assets / "track.wav"

    # 4. nothing anywhere -> None (procedural drone fallback).
    manifest.music_path = None
    (assets / "track.wav").unlink()
    assert assemble._resolve_music(settings, None, project_dir, manifest) is None

    # A missing explicit path is a hard error, never a silent fallback.
    with pytest.raises(RuntimeError, match="music file not found"):
        assemble._resolve_music(settings, tmp_path / "missing.mp3", project_dir, manifest)


def test_find_project_music_picks_the_first_sorted_track(tmp_path: Path) -> None:
    """``find_project_music`` returns the FIRST (sorted) audio file inside
    ``00_music/`` (the operator's drop-in override); non-audio files, a
    missing directory and an empty one all return None."""
    project_dir = tmp_path / "proj"
    (project_dir / "00_music").mkdir(parents=True)
    # No tracks yet -> None.
    assert assemble.find_project_music(project_dir) is None
    # Non-audio files never count as a bed.
    (project_dir / "00_music" / "notes.txt").write_text("not audio", encoding="utf-8")
    assert assemble.find_project_music(project_dir) is None
    # First sorted audio file wins (alpha.wav < zebra.mp3).
    (project_dir / "00_music" / "zebra.mp3").write_bytes(b"z")
    (project_dir / "00_music" / "alpha.wav").write_bytes(b"a")
    assert (
        assemble.find_project_music(project_dir)
        == project_dir / "00_music" / "alpha.wav"
    )
    # A missing 00_music/ directory is None, never an error.
    other = tmp_path / "other"
    other.mkdir()
    assert assemble.find_project_music(other) is None


def test_resolve_music_priority_00_music_over_project_bed_over_assets(
    tmp_path: Path,
) -> None:
    """Full priority: explicit --music > 00_music/ drop-in > the project's
    ACE-Step bed (manifest.music_path) > assets/music > None."""
    settings = make_settings(assets_dir=tmp_path / "assets")
    project_dir = tmp_path / "proj"
    (project_dir / "00_music").mkdir(parents=True)
    project_bed = project_dir / "03_audio" / "bgm.mp3"
    project_bed.parent.mkdir(parents=True)
    project_bed.write_bytes(b"bed")
    assets = settings.assets_dir / "music"
    assets.mkdir(parents=True)
    (assets / "track.wav").write_bytes(b"assets-track")
    manifest = ProjectManifest.model_validate(manifest_dict())
    manifest.music_path = "03_audio/bgm.mp3"

    # 1. The explicit --music track still wins over everything.
    explicit = tmp_path / "custom.mp3"
    explicit.write_bytes(b"custom")
    assert assemble._resolve_music(settings, explicit, project_dir, manifest) == explicit

    # 2. The 00_music/ drop-in beats BOTH the ACE-Step bed and assets/music.
    drop_in = project_dir / "00_music" / "score.wav"
    drop_in.write_bytes(b"drop-in")
    assert assemble._resolve_music(settings, None, project_dir, manifest) == drop_in

    # 3. Without a 00_music/ bed the project's own ACE-Step bed wins.
    drop_in.unlink()
    assert assemble._resolve_music(settings, None, project_dir, manifest) == project_bed

    # 4. With neither, assets/music is the deterministic fallback.
    manifest.music_path = "03_audio/gone.mp3"
    assert assemble._resolve_music(settings, None, project_dir, manifest) == assets / "track.wav"


def test_music_pending_false_when_00_music_bed_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drop-in ``00_music/`` bed IS the soundtrack the operator chose: the
    ACE-Step gate flips OFF even under ``--stage-all`` (without a bed the
    gate is pending in both modes)."""
    monkeypatch.setattr(
        comfy, "music_workflow_path", lambda: Path("workflows/ace_step_music_api.json")
    )
    project_dir = write_project(tmp_path, manifest_dict())
    # No 00_music/ and no bed on disk: ACE-Step is pending (both modes).
    assert cli._music_pending(project_dir, stage_all=False) is True
    assert cli._music_pending(project_dir, stage_all=True) is True
    # The drop-in bed flips the gate OFF, even with --stage-all.
    music_dir = project_dir / "00_music"
    music_dir.mkdir()
    (music_dir / "score.wav").write_bytes(b"drop-in")
    assert cli._music_pending(project_dir, stage_all=False) is False
    assert cli._music_pending(project_dir, stage_all=True) is False


def test_build_skips_ace_step_when_00_music_bed_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``studio build --stage-all`` with a ``00_music/`` bed never re-renders
    the ACE-Step soundtrack: the drop-in track IS the chosen score, so the
    music stage is skipped while every other stage still runs."""
    project_dir = write_project(tmp_path, manifest_dict())
    (project_dir / "00_music").mkdir()
    (project_dir / "00_music" / "score.wav").write_bytes(b"drop-in")
    calls: list[str] = []
    monkeypatch.setattr(cli, "render", lambda *a, **kw: calls.append("render"))
    monkeypatch.setattr(
        comfy, "music_workflow_path", lambda: Path("workflows/ace_step_music_api.json")
    )
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append("assemble"))
    cli.build(project_dir, stage_all=True, no_unload=False, backend="wan")
    assert "music" not in calls
    assert calls == ["render", "tts", "render", "foley", "subtitles", "assemble"]


# ---------------------------------------------------------------------------
# S6 — cli + mcp
# ---------------------------------------------------------------------------


def test_cli_registers_music_command() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "music" in result.output


def test_cli_new_accepts_japanese_lang() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["new", "--help"])
    assert result.exit_code == 0
    assert "ja" in result.output


def test_build_runs_music_step_when_bed_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    calls: list[str] = []
    monkeypatch.setattr(cli, "render", lambda *a, **kw: calls.append("render"))
    # Bloque 6: the foley stage runs after render whenever the MMAudio workflow
    # is installed; patched here so the test is hermetic either way.
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append("assemble"))
    cli.build(project_dir, stage_all=False, no_unload=False, backend="wan")
    # Cinema v5 order: images -> tts -> clips -> foley -> music.
    assert calls == ["render", "tts", "render", "foley", "music", "subtitles", "assemble"]


def test_build_skips_music_when_project_bed_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = manifest_dict(music_path="03_audio/bgm.mp3")
    project_dir = write_project(tmp_path, data)
    (project_dir / "03_audio").mkdir()
    (project_dir / "03_audio" / "bgm.mp3").write_bytes(b"bed")
    calls: list[str] = []
    monkeypatch.setattr(cli, "render", lambda *a, **kw: calls.append("render"))
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append("foley"))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append("music"))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append("tts"))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: calls.append("subtitles"))
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append("assemble"))
    cli.build(project_dir, stage_all=False, no_unload=False, backend="wan")
    assert calls == ["render", "tts", "render", "foley", "subtitles", "assemble"]


def test_build_stage_all_forces_music_rerender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_project(tmp_path, manifest_dict())
    forces: list[bool] = []
    monkeypatch.setattr(cli, "render", lambda *a, **kw: forces.append(kw.get("force", False)))
    monkeypatch.setattr(
        comfy, "mmaudio_workflow_path", lambda: Path("workflows/mmaudio_api.json")
    )
    monkeypatch.setattr(
        cli, "foley", lambda *a, **kw: forces.append(kw.get("force", False))
    )
    monkeypatch.setattr(
        cli, "music", lambda *a, **kw: forces.append(kw.get("force", False))
    )
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: forces.append(kw.get("force", False)))
    monkeypatch.setattr(cli, "subtitles", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: None)
    cli.build(project_dir, stage_all=True, no_unload=False, backend="wan")
    # Cinema v5 order: render(images), tts, render(clips), foley, music —
    # all five GPU/pipeline stages receive force=True from --stage-all.
    assert forces == [True, True, True, True, True]


def test_cli_music_command_wires_render_and_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    project_dir = write_project(tmp_path, manifest_dict())
    rendered: list[dict] = []
    freed: list[dict] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: True)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: freed.append(kw) or True)
    monkeypatch.setattr(
        cli.comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )

    def fake_render_music(project, **kwargs):
        rendered.append(kwargs)
        return project / "03_audio" / "bgm.mp3"

    monkeypatch.setattr(cli.comfy, "render_music", fake_render_music)
    result = CliRunner().invoke(
        cli.app,
        ["music", str(project_dir), "--tags", "dark choir", "--lyrics", "[Instrumental]"],
    )
    assert result.exit_code == 0, result.output
    assert len(rendered) == 1
    assert rendered[0]["tags"] == "dark choir"
    assert rendered[0]["lyrics"] == "[Instrumental]"
    assert rendered[0]["force"] is False
    assert len(freed) == 1


def test_mcp_registers_generate_music() -> None:
    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "generate_music" in names


def _mcp_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from studio import mcp_server

    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(manifest_dict()), encoding="utf-8"
    )
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    return projects


def test_mcp_generate_music_without_workflow_returns_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    monkeypatch.setattr(comfy, "music_workflow_path", lambda: None)
    result = mcp_server.generate_music("ep1")
    assert result["project_id"] == "music_ja_test"
    assert result["music_path"] is None


def test_mcp_generate_music_frees_vram_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server, vram

    _mcp_projects(monkeypatch, tmp_path)
    freed: list[dict] = []
    closed: list[bool] = []
    monkeypatch.setattr(comfy, "music_workflow_path", lambda: Path("fake.json"))
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: freed.append(kw))
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: closed.append(True))
    )

    def boom(*args, **kwargs):
        raise RuntimeError("music exploded")

    monkeypatch.setattr(comfy, "render_music", boom)
    with pytest.raises(RuntimeError, match="music exploded"):
        mcp_server.generate_music("ep1")
    assert closed == [True]
    assert len(freed) == 1


# ---------------------------------------------------------------------------
# Bloque 5 — Director prompt: natural Japanese narration (pipeline
# phoneticizes it), flexible ethnicity, English metadata for ja reels,
# strict physical chronology
# ---------------------------------------------------------------------------


def test_prompt_allows_natural_japanese_for_ja_narration() -> None:
    """The Director writes NATURAL Japanese (kanji + kana) and the pipeline
    phoneticizes every line for the TTS: the hand-written-katakana
    obligation is gone, the natural-script examples and the anti-phonetics
    rule stay pinned."""
    text = _normalized_prompt()
    assert "NATURAL script: kanji + kana" in text
    assert "NEVER hand-write hiragana/katakana phonetics" in text
    assert "神羅天征！" in text
    assert "この世界に痛みを。" in text
    # The old hand-written-katakana obligation is gone.
    assert "HIRAGANA/KATAKANA" not in text
    assert "NEVER in kanji" not in text


def test_prompt_requires_english_metadata_for_ja_reels() -> None:
    text = _normalized_prompt()
    assert "ALL audience-facing text" in text
    assert (
        "subtitle_text, hook_text_overlay, caption, cta_comment_question and "
        "hashtags" in text
    )
    # The old "metadata stays in the reel language" rule is gone for ja.
    assert (
        "Caption, hook_text_overlay and cta_comment_question stay in the reel "
        "language" not in text
    )


def test_prompt_ethnicity_is_flexible_not_a_template() -> None:
    text = _normalized_prompt()
    assert "ETHNICITY IS FLEXIBLE, NEVER A DEFAULT TEMPLATE" in text
    assert 'never force "young Japanese man"' in text
    assert (
        "European Caucasian man with sharp chiseled facial structure, high "
        "straight nose bridge, pale porcelain skin" in text
    )


def test_prompt_requires_strict_physical_chronology() -> None:
    text = _normalized_prompt()
    assert "STRICT PHYSICAL CHRONOLOGY" in text
    assert "NEVER jump backwards" in text


# ---------------------------------------------------------------------------
# Bloque 5 — tts: silence trim + anti-loop guard
# ---------------------------------------------------------------------------


def _single_narration_project(
    tmp_path: Path, duration_sec: float, *, name: str = "tts_guard"
) -> Path:
    """4-scene manifest where only scene 1 has narration (others are skipped).

    Scene 1 gets ``duration_sec``; scenes 2-4 keep the 4.0s default. With
    ``duration_sec=3.0`` the total is exactly 15.0s (schema minimum) and the
    loop-guard limit is max(7.0, 3.0*3.0) = 9.0s.
    """
    data = manifest_dict(project_id="tts_guard_test")
    data["scenes"][0]["duration_sec"] = duration_sec
    for scene in data["scenes"][1:]:
        scene["narration_text"] = ""
    return write_project(tmp_path, data, name=name)


def test_tts_trims_leading_and_trailing_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 24000
    pad = int(tts.SILENCE_MARGIN_SEC * sr)  # 0.15s -> 3600 samples
    tone = np.full(sr, 0.8, dtype=np.float32)  # 1.0s of voice
    silence = np.zeros(sr // 2, dtype=np.float32)  # 0.5s of silence per side
    project_dir = _single_narration_project(tmp_path, duration_sec=3.0)
    env = _tts_env(monkeypatch, project_dir)  # clears the queue, so enqueue after
    _FakeQwen3TTS.queue.append(np.concatenate([silence, tone, silence]))
    env.tts.render_audio(project_dir, settings=env.settings)
    path, data, rate = env.fake_sf.calls[0]
    assert path.name == "scene_01.wav"
    assert rate == sr
    # 1.0s of voice + exactly the 0.15s pad on each side: the 0.5s tails are gone.
    assert data.size == sr + 2 * pad
    assert np.all(data[:pad] == 0.0)
    assert np.all(data[-pad:] == 0.0)
    assert np.all(data[pad:-pad] == 0.8)


def test_tts_anti_loop_retries_runaway_take(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 24000
    # Scene 3.0s -> limit max(7.0, 9.0) = 9.0s; a 10s take is a runaway loop.
    runaway = np.full(int(10.0 * sr), 0.8, dtype=np.float32)
    clean = np.full(sr, 0.8, dtype=np.float32)
    project_dir = _single_narration_project(tmp_path, duration_sec=3.0)
    env = _tts_env(monkeypatch, project_dir)  # clears the queue, so enqueue after
    _FakeQwen3TTS.queue.extend([runaway, clean])
    with pytest.warns(RuntimeWarning, match="retrying 1/2"):
        env.tts.render_audio(project_dir, settings=env.settings)
    _, _, model = _FakeQwen3TTS.loads[0]
    assert len(model.generate_calls) == 2  # runaway + one retry
    _, data, _ = env.fake_sf.calls[0]
    assert data.size == sr  # the clean retry was saved


def test_tts_anti_loop_accepts_with_warning_when_limit_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = 24000
    runaway = np.full(int(10.0 * sr), 0.8, dtype=np.float32)
    project_dir = _single_narration_project(tmp_path, duration_sec=3.0)
    env = _tts_env(monkeypatch, project_dir)  # clears the queue, so enqueue after
    _FakeQwen3TTS.queue.extend([runaway, runaway, runaway])
    with pytest.warns(RuntimeWarning, match="accepting the take anyway"):
        env.tts.render_audio(project_dir, settings=env.settings)
    _, _, model = _FakeQwen3TTS.loads[0]
    # 1 initial take + 2 retries, then accepted anyway with the warning.
    assert len(model.generate_calls) == 3
    _, data, _ = env.fake_sf.calls[0]
    assert data.size == int(10.0 * sr)


# ---------------------------------------------------------------------------
# Bloque 5 — assemble: present music bed, spaced subtle whoosh
# ---------------------------------------------------------------------------


def test_bloque5_mix_constants() -> None:
    assert assemble.MUSIC_VOLUME == 0.42
    assert assemble.WHOOSH_VOLUME == 0.18
    assert assemble.IMPACT_VOLUME == 0.9


def test_music_branch_applies_explicit_gain_to_real_and_fallback_beds(
    tmp_path: Path,
) -> None:
    # Real ACE-Step bed: looped input, trimmed, explicit MUSIC_VOLUME gain.
    bed = tmp_path / "bgm.mp3"
    bed.write_bytes(b"bed")
    inputs: list[str] = []
    filters: list[str] = []
    nxt = assemble._append_music_branch(inputs, filters, 0, 30.0, bed)
    assert nxt == 1
    assert inputs[:3] == ["-stream_loop", "-1", "-i"]
    assert any("atrim=duration=30.000" in f and "volume=0.42[msc]" in f for f in filters)

    # FFmpeg fallback drone/rain bed: same explicit gain (was 0.5).
    inputs_fb: list[str] = []
    filters_fb: list[str] = []
    assemble._append_music_branch(inputs_fb, filters_fb, 0, 30.0, None)
    assert any("volume=0.42[msc]" in f for f in filters_fb)


def test_sfx_events_place_whoosh_on_spaced_boundaries_only() -> None:
    plan = [
        assemble._ScenePlan(
            clip=Path(f"scene_{i:02d}.mp4"),
            audio=Path(f"scene_{i:02d}.wav") if i < 2 else None,
            clip_dur=5.0,
            eff_dur=5.0,
            impact=i >= 2,
        )
        for i in range(4)
    ]
    events = assemble._sfx_events(plan)
    whoosh = [start for kind, start in events if kind == "whoosh"]
    # Only odd boundaries (after scenes 1 and 3), each leading by 0.18s.
    assert whoosh == [
        5.0 - assemble.CUT_WHOOSH_LEAD,
        15.0 - assemble.CUT_WHOOSH_LEAD,
    ]
    impacts = [start for kind, start in events if kind == "impact"]
    assert impacts == [10.0, 15.0]