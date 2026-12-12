"""Bloque 3 tests: cinematic rules, revise, TTS, subtitles, assembly, MCP server.

All heavy dependencies (Qwen3-TTS, faster-whisper, FFmpeg) are mocked; no GPU or
model downloads are required.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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