"""Clip-level auto-QA tests (``vision.audit_clips`` + ``comfy.qa_retry_clips``
/ ``comfy.run_clip_qa``) and the deterministic Japanese phonetics converter
(``tts._to_japanese_phonetics``).

Root causes pinned here:

1. Wan 2.2 / H3 clips could ship MID-CLIP defects the still-frame keyframe
   audit cannot see (identity drift, rolled-back/laser eyes, wardrobe morphs,
   ghost cuts, fire-spitting mouths). ``vision.audit_clips`` now extracts
   three frames per clip (20%/55%/85% of the clip's REAL duration), judges
   them against the cast portraits in ONE VLM load (fail-open everywhere),
   marks failures ``clip_status = "needs_redo"`` and persists the manifest.
2. ``comfy.qa_retry_clips`` gives each failed clip a fresh seed and — for
   ``eye_artifact`` / ``physics_or_mouth_glitch`` — strips the aggressive
   eye/mouth/fire clauses from ``motion_prompt`` so the single retry never
   re-demands the motion that glitched.
3. Japanese narration forced the Director to hand-write hiragana/katakana
   phonetics. ``tts._to_japanese_phonetics`` now converts natural Japanese
   (kanji + kana) to a clean phonetic hiragana reading via pykakasi right
   before synthesis, preserving the Japanese punctuation set and failing
   open when pykakasi is not installed.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

from studio import comfy, tts, vision
from studio.config import Settings
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures (self-contained per suite convention)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def png_bytes(color: tuple[int, int, int] = (140, 20, 20)) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeInputs(dict):
    """dict of generate kwargs + .to()/.input_ids like a BatchFeature."""

    def __init__(self, prompt_len: int = 3) -> None:
        ids = np.ones((1, prompt_len), dtype=np.int64)
        super().__init__(input_ids=ids)
        self.input_ids = ids

    def to(self, device: str) -> _FakeInputs:
        return self


class _FakeModel:
    device = "cpu"

    def generate(self, **kwargs: Any) -> np.ndarray:
        return np.tile(np.arange(10), (1, 1))  # shape (1, 10)


class _VerdictProcessor:
    """Fake processor: one queued verdict per VLM call, recording every prompt
    text and the image count of each call."""

    def __init__(self, verdicts: list[str]) -> None:
        self._verdicts = list(verdicts)
        self.prompts: list[str] = []
        self.image_counts: list[int] = []

    def apply_chat_template(
        self, messages: Any, *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        text = ""
        for part in messages[0]["content"]:
            if isinstance(part, dict) and part.get("type") == "text":
                text = str(part.get("text", ""))
        self.prompts.append(text)
        return "<formatted-prompt>"

    def __call__(self, *, text: Any, images: Any, return_tensors: str) -> _FakeInputs:
        self.image_counts.append(len(list(images)))
        return _FakeInputs()

    def batch_decode(self, sequences: Any, *, skip_special_tokens: bool) -> list[str]:
        return [self._verdicts.pop(0)]


_PASS_VERDICT = '{"pass": true, "defect": "none", "reason": "clean clip"}'
_IDENTITY_FAIL_VERDICT = (
    '{"pass": false, "defect": "identity_drift", '
    '"reason": "the bald character grew a mane mid-clip"}'
)


def _scene_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 4.0,
        "narration_text": "",
        "image_prompt": (
            "Photorealistic 35mm medium shot of a pale man in dark clothing"
        ),
        "motion_prompt": "slow push-in",
        "camera_movement": "static",
        "sfx_cue": "wind",
        "character_refs": [],
        "image_status": "rendered",
        "clip_status": "rendered",
        "clip_path": "02_clips/scene_01.mp4",
        "seed": 777,
    }
    base.update(overrides)
    return base


def _manifest(scenes: list[dict[str, Any]], **overrides: Any) -> ProjectManifest:
    # ProjectManifest requires >= 4 scenes and a total duration in range.
    def _filler(offset: int) -> dict[str, Any]:
        return {
            "scene_id": len(scenes) + 1 + offset,
            "duration_sec": 4.0,
            "narration_text": "",
            "image_prompt": "Photorealistic 35mm frame, dark fantasy",
            "motion_prompt": "slow push-in",
            "camera_movement": "static",
            "sfx_cue": "wind",
            "character_refs": [],
            "image_status": "pending",
            "clip_status": "pending",
            "seed": None,
        }

    filled = list(scenes)
    filled.extend(_filler(i) for i in range(max(0, 4 - len(filled))))
    base: dict[str, Any] = {
        "project_id": "clip_qa",
        "title": "Clip QA unit test reel",
        "target_duration_sec": max(15.0, len(filled) * 4.0),
        "hook_text_overlay": "The darkness answers",
        "caption": "Clip QA unit test reel.",
        "hashtags": ["darkfantasy", "aigc", "animeedit", "cinematic"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "What would you do in the dark?",
        "scenes": filled,
    }
    base.update(overrides)
    return ProjectManifest.model_validate(base)


def _project(
    tmp_path: Path,
    manifest: ProjectManifest,
    *,
    clips: dict[int, bytes] | None = None,
    portraits: list[str] | None = None,
) -> Path:
    """Materialize a project dir: manifest.json + clips + cast portraits."""
    project = tmp_path / "proj"
    project.mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "02_clips").mkdir()
    (project / "00_refs").mkdir()
    (project / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    for scene_id, data in (clips or {}).items():
        (project / "02_clips" / f"scene_{scene_id:02d}.mp4").write_bytes(data)
    for slug in portraits or []:
        (project / "00_refs" / f"{slug}_real.png").write_bytes(png_bytes())
    return project


def _real_frames(tmp_path: Path, count: int = 3) -> list[Path]:
    """Real PNG files standing in for the three extracted audit frames."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir(exist_ok=True)
    frames = []
    for index in range(count):
        path = frames_dir / f"frame_{index}.png"
        path.write_bytes(png_bytes())
        frames.append(path)
    return frames


# ---------------------------------------------------------------------------
# vision.py — clip audit defect vocabulary + audit_clips
# ---------------------------------------------------------------------------


def test_clip_audit_defect_vocabulary() -> None:
    """The mid-clip defect vocabulary exists in BOTH the defect tuple and the
    audit prompts — the VLM can only answer with what the prompts spell out.
    The standard three-frame prompt carries the five historical defects; the
    Bloque B detailed prompt adds ``world_state_mismatch`` (six frames)."""
    expected = {
        "none",
        "identity_drift",
        "eye_artifact",
        "wardrobe_morph",
        "ghost_cut",
        "physics_or_mouth_glitch",
        "world_state_mismatch",
    }
    assert set(vision.CLIP_AUDIT_DEFECTS) == expected
    for defect in expected:
        assert defect in vision.CLIP_AUDIT_PROMPT_DETAILED
    for defect in expected - {"world_state_mismatch"}:
        assert defect in vision.CLIP_AUDIT_PROMPT


def test_audit_clips_pass_fail_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two clips audited in ONE VLM load: the passing clip keeps ``rendered``
    while the failing one flips to ``needs_redo`` and the manifest is
    persisted. Image order is cast portraits FIRST (ground-truth identity),
    then the three frames in playback order."""
    manifest = _manifest(
        [
            _scene_dict(scene_id=1, character_refs=["levi"]),
            _scene_dict(scene_id=2, clip_path="02_clips/scene_02.mp4"),
        ]
    )
    project = _project(
        tmp_path, manifest, clips={1: b"clip", 2: b"clip"}, portraits=["levi"]
    )
    frames = _real_frames(tmp_path)
    monkeypatch.setattr(
        vision,
        "_extract_clip_frames",
        lambda clip, temp, ratios=vision.CLIP_AUDIT_FRAME_RATIOS: list(frames),
    )
    processor = _VerdictProcessor([_PASS_VERDICT, _IDENTITY_FAIL_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )

    assert [result["scene_id"] for result in results] == [1, 2]
    assert results[0]["pass"] is True
    assert results[1]["pass"] is False
    assert results[1]["defect"] == "identity_drift"
    # Only the failing clip flips to needs_redo, and the manifest reflects it.
    assert manifest.scenes[0].clip_status == "rendered"
    assert manifest.scenes[1].clip_status == "needs_redo"
    saved = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved["scenes"][0]["clip_status"] == "rendered"
    assert saved["scenes"][1]["clip_status"] == "needs_redo"
    # Scene 1: 1 portrait + 3 frames = 4 images; scene 2: 3 frames only.
    assert processor.image_counts == [4, 3]
    # The prompt spells out the image roles and the playback order.
    assert "FRAME 20%" in processor.prompts[0]
    assert "FRAME 85%" in processor.prompts[0]


_GHOST_CUT_VERDICT = (
    '{"pass": false, "defect": "ghost_cut", '
    '"reason": "an unrequested hard cut inserts another shot mid-clip"}'
)


def test_audit_clips_h3_native_suppresses_ghost_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """h3_native clips are MULTI-SHOT blocks: a ``ghost_cut`` verdict is an
    intended internal edit, so it is suppressed mechanically (pass, defect
    'none', the suppression noted in the reason) and the clip keeps its
    ``rendered`` status instead of flipping to ``needs_redo``."""
    manifest = _manifest(
        [_scene_dict(scene_id=1, character_refs=["levi"])],
        dialogue_engine="h3_native",
    )
    project = _project(tmp_path, manifest, clips={1: b"clip"}, portraits=["levi"])
    frames = _real_frames(tmp_path)
    monkeypatch.setattr(
        vision,
        "_extract_clip_frames",
        lambda clip, temp, ratios=vision.CLIP_AUDIT_FRAME_RATIOS: list(frames),
    )
    processor = _VerdictProcessor([_GHOST_CUT_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results[0]["pass"] is True
    assert results[0]["defect"] == "none"
    assert "suppressed" in results[0]["reason"]
    assert "multi-shot" in results[0]["reason"]
    # The suppressed verdict never re-renders the clip.
    assert manifest.scenes[0].clip_status == "rendered"
    # The context brief tells the inspector up front that the internal cuts
    # are intentional and ghost_cut must never be reported.
    assert "MULTI-SHOT BLOCK" in processor.prompts[0]
    assert "never" in processor.prompts[0]


def test_audit_clips_tts_keeps_the_ghost_cut_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tts clips are single-shot: the full defect vocabulary stays active —
    a ``ghost_cut`` verdict fails the clip and flips it to ``needs_redo``
    (and the context carries NO multi-shot note)."""
    manifest = _manifest([_scene_dict(scene_id=1, character_refs=["levi"])])
    project = _project(tmp_path, manifest, clips={1: b"clip"}, portraits=["levi"])
    frames = _real_frames(tmp_path)
    monkeypatch.setattr(
        vision,
        "_extract_clip_frames",
        lambda clip, temp, ratios=vision.CLIP_AUDIT_FRAME_RATIOS: list(frames),
    )
    processor = _VerdictProcessor([_GHOST_CUT_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results[0]["pass"] is False
    assert results[0]["defect"] == "ghost_cut"
    assert manifest.scenes[0].clip_status == "needs_redo"
    assert "MULTI-SHOT BLOCK" not in processor.prompts[0]


_WORLD_STATE_MISMATCH_VERDICT = (
    '{"pass": false, "defect": "world_state_mismatch", '
    '"reason": "the contract grounds the character but the clip renders '
    'him flying"}'
)


def test_audit_clips_detailed_world_state_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bloque B detailed audit (``detailed=True``): SIX frames at the
    detailed ratios, the world_state contract rides the context brief, and a
    ``world_state_mismatch`` verdict flips the clip to ``needs_redo`` with
    the manifest persisted — the render contradicts the ground truth."""
    world_state = {
        "environment_zone": "ruined rooftop, night rain",
        "characters": {
            "levi": {
                "location": "roof ridge",
                "altitude": "grounded",
                "form": "",
                "weapon": "",
                "on_screen": True,
                "facing": "camera left",
            }
        },
        "allies": [["levi"]],
        "opponents": [],
        "transition_delta": "rain intensified",
    }
    manifest = _manifest(
        [
            _scene_dict(scene_id=1, character_refs=["levi"], world_state=world_state),
            _scene_dict(scene_id=2, clip_path="02_clips/scene_02.mp4"),
        ]
    )
    project = _project(
        tmp_path, manifest, clips={1: b"clip", 2: b"clip"}, portraits=["levi"]
    )
    frames = _real_frames(tmp_path, count=6)
    seen_ratios: list[tuple[float, ...]] = []

    def fake_extract(clip: Path, temp: Path, ratios: tuple[float, ...]) -> list[Path]:
        seen_ratios.append(tuple(ratios))
        return list(frames)

    monkeypatch.setattr(vision, "_extract_clip_frames", fake_extract)
    processor = _VerdictProcessor([_WORLD_STATE_MISMATCH_VERDICT, _PASS_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
        detailed=True,
    )

    assert [result["scene_id"] for result in results] == [1, 2]
    assert results[0]["pass"] is False
    assert results[0]["defect"] == "world_state_mismatch"
    # Only the mismatching clip flips; the plain clip keeps rendered.
    assert manifest.scenes[0].clip_status == "needs_redo"
    assert manifest.scenes[1].clip_status == "rendered"
    saved = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved["scenes"][0]["clip_status"] == "needs_redo"
    # SIX frames at the DETAILED ratios for every clip.
    assert seen_ratios == [vision.CLIP_AUDIT_FRAME_RATIOS_DETAILED] * 2
    # The detailed prompt + the contract facts ride the brief.
    prompt = processor.prompts[0]
    assert "SIX frames extracted" in prompt
    assert "FRAME 5%" in prompt and "FRAME 95%" in prompt
    assert "Check these six objective defects" in prompt
    assert "WORLD CONTINUITY CONTRACT" in prompt
    assert "Environment zone: ruined rooftop, night rain" in prompt
    assert (
        "'levi': location: roof ridge, altitude: grounded, weapon: unarmed, "
        "facing: camera left" in prompt
    )
    assert "Allies (same side)" in prompt
    assert "Changed since the previous scene: rain intensified" in prompt
    assert "The remaining 6 images" in prompt
    # Image order: one portrait first, then the six frames.
    assert processor.image_counts == [7, 6]


def test_audit_clips_detailed_default_off_keeps_three_frame_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``detailed`` defaults to False: the historical three-frame audit
    (20/55/85%) and the five-defect prompt stay untouched, even on a scene
    that carries a world_state contract (the contract facts ride the brief,
    but the historical verdict vocabulary does not grow)."""
    manifest = _manifest(
        [
            _scene_dict(
                scene_id=1,
                character_refs=["levi"],
                world_state={"characters": {"levi": {"altitude": "grounded"}}},
            )
        ]
    )
    project = _project(tmp_path, manifest, clips={1: b"clip"}, portraits=["levi"])
    frames = _real_frames(tmp_path)
    seen_ratios: list[tuple[float, ...]] = []

    def fake_extract(clip: Path, temp: Path, ratios: tuple[float, ...]) -> list[Path]:
        seen_ratios.append(tuple(ratios))
        return list(frames)

    monkeypatch.setattr(vision, "_extract_clip_frames", fake_extract)
    processor = _VerdictProcessor([_PASS_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results[0]["pass"] is True
    assert seen_ratios == [vision.CLIP_AUDIT_FRAME_RATIOS]
    prompt = processor.prompts[0]
    assert "THREE frames extracted" in prompt
    assert "SIX frames extracted" not in prompt
    assert "Check these five objective defects" in prompt
    assert "Check these six objective defects" not in prompt


def test_clip_audit_context_multishot_note_only_for_h3_native() -> None:
    """``_clip_audit_context`` appends the multi-shot brief for h3_native
    clips only: tts context stays the plain image-order map."""
    scene_dict = _scene_dict(scene_id=1, character_refs=["levi"])
    from studio.schemas import Scene

    scene = Scene.model_validate(scene_dict)
    tts_context = vision._clip_audit_context(scene, 1, dialogue_engine="tts")
    native_context = vision._clip_audit_context(scene, 1, dialogue_engine="h3_native")
    assert "MULTI-SHOT BLOCK" not in tts_context
    assert "INTENTIONAL" in native_context
    assert "ghost_cut" in native_context


def test_clip_audit_context_world_state_facts() -> None:
    """``_clip_audit_context`` folds the world_state contract into the
    brief: environment zone, per-character facts (unarmed when the weapon
    is empty, OFF-SCREEN when on_screen=False), factions and the frame
    count. Scenes WITHOUT a contract carry no world section at all — the
    historical brief for old manifests."""
    from studio.schemas import Scene

    plain = vision._clip_audit_context(
        Scene.model_validate(_scene_dict(scene_id=1)), 0
    )
    assert "WORLD CONTINUITY CONTRACT" not in plain

    scene = Scene.model_validate(
        _scene_dict(
            scene_id=1,
            character_refs=["levi", "kite"],
            world_state={
                "environment_zone": "flooded street",
                "characters": {
                    "levi": {"altitude": "grounded", "weapon": "odachi"},
                    "kite": {"altitude": "airborne", "on_screen": False},
                },
                "allies": [["levi"]],
                "opponents": [["kite"]],
                "transition_delta": "",
            },
        )
    )
    brief = vision._clip_audit_context(
        scene, 2, frame_ratios=vision.CLIP_AUDIT_FRAME_RATIOS_DETAILED
    )
    assert "WORLD CONTINUITY CONTRACT" in brief
    assert "Environment zone: flooded street" in brief
    assert "'levi': altitude: grounded, weapon: odachi" in brief
    assert (
        "'kite': altitude: airborne, weapon: unarmed, "
        "OFF-SCREEN (must NOT be visibly rendered)" in brief
    )
    assert "Allies (same side)" in brief
    assert "Opponents (fighting each other)" in brief
    # An empty transition_delta rides no line; the frame line follows the
    # ratios the caller passes (six detailed moments here).
    assert "Changed since the previous scene" not in brief
    assert "The remaining 6 images" in brief
    assert "5%, 24%" in brief


def test_audit_clips_no_clip_on_disk_is_noop(tmp_path: Path) -> None:
    """No clip on disk -> no targets, no VLM inference, empty verdicts."""
    manifest = _manifest([_scene_dict(clip_path=None, clip_status="pending")])
    project = _project(tmp_path, manifest)
    processor = _VerdictProcessor([_PASS_VERDICT])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results == []
    assert processor.prompts == []


def test_audit_clips_vision_disabled_is_noop(tmp_path: Path) -> None:
    """VISION_ENABLED=false: the audit is a no-op returning []."""
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    results = vision.audit_clips(
        project, manifest, settings=make_settings(vision_enabled=False)
    )
    assert results == []


def test_audit_clips_fails_open_on_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clip whose frames cannot be extracted (corrupt file) PASSES with the
    failure noted: auto-QA never blocks the pipeline over tooling hiccups and
    never burns a VLM inference on a clip it cannot see."""

    def _boom(clip: Path, temp: Path, ratios: tuple[float, ...]) -> list[Path]:
        raise RuntimeError("ffmpeg frame export failed: invalid data")

    monkeypatch.setattr(vision, "_extract_clip_frames", _boom)
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"corrupt"})
    processor = _VerdictProcessor([])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert len(results) == 1
    assert results[0]["pass"] is True
    assert results[0]["defect"] == "none"
    assert "fail-open" in results[0]["reason"]
    assert manifest.scenes[0].clip_status == "rendered"
    assert processor.prompts == []


def test_audit_clips_fails_open_on_unparseable_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prose instead of JSON fails open (pass=True, defect 'none')."""
    frames = _real_frames(tmp_path)
    monkeypatch.setattr(
        vision,
        "_extract_clip_frames",
        lambda clip, temp, ratios=vision.CLIP_AUDIT_FRAME_RATIOS: list(frames),
    )
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    processor = _VerdictProcessor(["I think the clip looks fine, honestly."])
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results[0]["pass"] is True
    assert results[0]["defect"] == "none"
    assert "fail-open" in results[0]["reason"]
    assert manifest.scenes[0].clip_status == "rendered"


def test_audit_clips_unknown_defect_degrades_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verdict naming a defect OUTSIDE the clip vocabulary degrades to
    'none' but keeps pass=False (the VLM clearly saw something wrong)."""
    frames = _real_frames(tmp_path)
    monkeypatch.setattr(
        vision,
        "_extract_clip_frames",
        lambda clip, temp, ratios=vision.CLIP_AUDIT_FRAME_RATIOS: list(frames),
    )
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    processor = _VerdictProcessor(
        ['{"pass": false, "defect": "stray_person", "reason": "wrong vocab"}']
    )
    results = vision.audit_clips(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )
    assert results[0]["pass"] is False
    assert results[0]["defect"] == "none"
    assert manifest.scenes[0].clip_status == "needs_redo"


def test_extract_clip_frames_seeks_at_audit_ratios(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three frames are extracted at 20%/55%/85% of the clip's REAL
    duration: one ffmpeg seek per ratio on the clip's own timeline."""
    clip = tmp_path / "scene_01.mp4"
    clip.write_bytes(b"clip")
    monkeypatch.setattr(vision, "_clip_duration", lambda path: 4.0)
    calls: list[list[str]] = []

    def _fake_run(
        command: list[str], capture_output: bool, text: bool, check: bool
    ) -> SimpleNamespace:
        calls.append([str(part) for part in command])
        Path(command[-1]).write_bytes(png_bytes())
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(vision, "subprocess", SimpleNamespace(run=_fake_run))
    temp = tmp_path / "temp"
    temp.mkdir()
    frames = vision._extract_clip_frames(clip, temp)

    assert [frame.name for frame in frames] == [
        "frame_0.png",
        "frame_1.png",
        "frame_2.png",
    ]
    assert len(calls) == 3
    for call, ratio in zip(calls, vision.CLIP_AUDIT_FRAME_RATIOS):
        assert call[0] == "ffmpeg"
        assert call[call.index("-ss") + 1] == f"{ratio * 4.0:.3f}"
        assert call[call.index("-i") + 1] == str(clip)
        assert "-frames:v" in call


# ---------------------------------------------------------------------------
# comfy.py — motion-prompt sanitizer + qa_retry_clips + run_clip_qa
# ---------------------------------------------------------------------------


def test_sanitize_motion_prompt_strips_aggressive_clauses() -> None:
    """Eye/mouth/fire clauses are stripped; harmless direction survives."""
    result = comfy._sanitize_motion_prompt_for_clip_retry(
        "slow push-in, eyes glow red, mouth screams, camera drifts left"
    )
    assert "eye" not in result.lower()
    assert "mouth" not in result.lower()
    assert "slow push-in" in result
    assert "camera drifts left" in result


def test_sanitize_motion_prompt_fallback_when_all_aggressive() -> None:
    """When every clause is aggressive, the neutral fallback keeps the retry
    valid (>= 10 chars, the Scene contract minimum)."""
    result = comfy._sanitize_motion_prompt_for_clip_retry(
        "mouth screams, eyes glow, fire erupts"
    )
    assert result == comfy._CLIP_QA_MOTION_FALLBACK
    assert len(result) >= 10


def test_sanitize_motion_prompt_fallback_when_remainder_too_short() -> None:
    """A remainder shorter than the 10-char Scene minimum also falls back."""
    result = comfy._sanitize_motion_prompt_for_clip_retry("slow pan, eyes glow")
    assert result == comfy._CLIP_QA_MOTION_FALLBACK


def test_qa_retry_clips_clears_seed_and_rerenders_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed clip retries EXACTLY ONCE through render_clips(force=True)
    with the seed cleared, and the manifest is persisted BEFORE the retry
    (an interrupted run never re-renders an already-fixed clip twice)."""
    manifest = _manifest([_scene_dict(seed=777)])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    calls: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    def _fake_render(
        project_dir: Path, manifest: ProjectManifest, **kwargs: Any
    ) -> list[Any]:
        calls.append(kwargs)
        saved = json.loads(
            (project_dir / "manifest.json").read_text(encoding="utf-8")
        )
        snapshots.append(saved["scenes"][0])
        return []

    monkeypatch.setattr(comfy, "render_clips", _fake_render)
    results = comfy.qa_retry_clips(
        project,
        manifest,
        audit_results=[
            {
                "scene_id": 1,
                "pass": False,
                "defect": "identity_drift",
                "reason": "face mutated mid-clip",
            }
        ],
        settings=make_settings(),
        client=object(),
    )

    assert results == []
    assert len(calls) == 1
    assert calls[0]["scene"] == 1
    assert calls[0]["force"] is True
    # Seed cleared, status needs_redo — and BOTH persisted before the retry.
    assert manifest.scenes[0].seed is None
    assert snapshots[0]["seed"] is None
    assert snapshots[0]["clip_status"] == "needs_redo"
    # identity_drift is NOT a motion-strip defect: the prompt is untouched.
    assert manifest.scenes[0].motion_prompt == "slow push-in"


def test_qa_retry_clips_sanitizes_eye_and_physics_defects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eye_artifact and physics_or_mouth_glitch retries strip the aggressive
    eye/mouth/fire clauses; every other defect leaves motion_prompt alone."""
    manifest = _manifest(
        [
            _scene_dict(
                scene_id=1,
                motion_prompt="slow push-in, eyes glow red, mouth screams",
            ),
            _scene_dict(
                scene_id=2,
                clip_path="02_clips/scene_02.mp4",
                motion_prompt="camera drifts, fire erupts from his mouth",
            ),
        ]
    )
    project = _project(tmp_path, manifest, clips={1: b"clip", 2: b"clip"})

    def _fake_render(
        project_dir: Path, manifest: ProjectManifest, **kwargs: Any
    ) -> list[Any]:
        return []

    monkeypatch.setattr(comfy, "render_clips", _fake_render)
    comfy.qa_retry_clips(
        project,
        manifest,
        audit_results=[
            {
                "scene_id": 1,
                "pass": False,
                "defect": "eye_artifact",
                "reason": "rolled-back eyes",
            },
            {
                "scene_id": 2,
                "pass": False,
                "defect": "physics_or_mouth_glitch",
                "reason": "mouth spitting fire",
            },
        ],
        settings=make_settings(),
        client=object(),
    )

    scene_1, scene_2 = manifest.scenes[0], manifest.scenes[1]
    assert scene_1.motion_prompt == "slow push-in"
    assert scene_2.motion_prompt == "camera drifts"
    assert scene_1.seed is None
    assert scene_2.seed is None


def test_qa_retry_clips_passing_verdict_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing verdicts never touch the seed, the status or the GPU."""

    def _boom(*args: Any, **kwargs: Any) -> list[Any]:
        raise AssertionError("render_clips must not run on passing verdicts")

    monkeypatch.setattr(comfy, "render_clips", _boom)
    manifest = _manifest([_scene_dict(seed=777)])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    results = comfy.qa_retry_clips(
        project,
        manifest,
        audit_results=[
            {"scene_id": 1, "pass": True, "defect": "none", "reason": "clean"}
        ],
        settings=make_settings(),
        client=object(),
    )
    assert results == []
    assert manifest.scenes[0].seed == 777
    assert manifest.scenes[0].clip_status == "rendered"


def test_run_clip_qa_orchestrates_audit_then_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_clip_qa audits first (one VLM load), then smart-retries every
    failed clip exactly once."""
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    audit_calls: list[Any] = []

    def _fake_audit(
        project_dir: Path, manifest: ProjectManifest, **kwargs: Any
    ) -> list[dict[str, Any]]:
        audit_calls.append(kwargs)
        return [
            {
                "scene_id": 1,
                "pass": False,
                "defect": "ghost_cut",
                "reason": "unrequested hard cut",
            }
        ]

    monkeypatch.setattr(vision, "audit_clips", _fake_audit)
    renders: list[int] = []

    def _fake_render(
        project_dir: Path, manifest: ProjectManifest, **kwargs: Any
    ) -> list[Any]:
        renders.append(int(kwargs["scene"]))
        return []

    monkeypatch.setattr(comfy, "render_clips", _fake_render)
    verdicts, retries = comfy.run_clip_qa(
        project, manifest, settings=make_settings(), client=object()
    )
    assert len(audit_calls) == 1
    assert verdicts[0]["defect"] == "ghost_cut"
    assert renders == [1]
    assert retries == []


def test_run_clip_qa_skips_retry_when_all_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All clips pass: the audit runs, the retry never touches the GPU."""
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, clips={1: b"clip"})
    monkeypatch.setattr(
        vision,
        "audit_clips",
        lambda project_dir, manifest, **kwargs: [
            {"scene_id": 1, "pass": True, "defect": "none", "reason": "clean"}
        ],
    )

    def _boom(*args: Any, **kwargs: Any) -> list[Any]:
        raise AssertionError("qa_retry_clips must not run when all clips pass")

    monkeypatch.setattr(comfy, "qa_retry_clips", _boom)
    verdicts, retries = comfy.run_clip_qa(
        project, manifest, settings=make_settings(), client=object()
    )
    assert len(verdicts) == 1
    assert retries == []


# ---------------------------------------------------------------------------
# tts.py — deterministic kanji -> phonetic hiragana conversion
# ---------------------------------------------------------------------------


def test_to_japanese_phonetics_converts_kanji() -> None:
    """Kanji become their clean hiragana reading (the exact example the old
    hand-written-katakana rule used)."""
    assert tts._to_japanese_phonetics("神羅天征！") == "しんらてんせい！"


def test_to_japanese_phonetics_preserves_punctuation() -> None:
    """The Japanese punctuation set (！？。、…) survives the conversion."""
    result = tts._to_japanese_phonetics("神羅天征！走れ？痛み、感じる…行こう。")
    for punct in tts.JA_PHONETIC_PUNCTUATION:
        assert punct in result
    assert "しんらてんせい" in result


def test_to_japanese_phonetics_passes_kana_and_spaces_through() -> None:
    """Already-phonetic text (kana + spaces) is returned unchanged."""
    assert tts._to_japanese_phonetics("いたみを かんじろ") == "いたみを かんじろ"


def test_to_japanese_phonetics_fallback_without_pykakasi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pykakasi missing -> the text is returned UNCHANGED (fail-open: a
    mispronounced kanji take beats a crashed pipeline)."""
    monkeypatch.setitem(sys.modules, "pykakasi", None)
    assert tts._to_japanese_phonetics("神羅天征！") == "神羅天征！"


def _ja_manifest_dict() -> dict[str, Any]:
    def _scene(scene_id: int, narration: str, subtitle: str | None) -> dict[str, Any]:
        return {
            "scene_id": scene_id,
            "duration_sec": 4.0,
            "narration_text": narration,
            "subtitle_text": subtitle,
            "image_prompt": "Photorealistic 35mm frame, dark fantasy battle",
            "motion_prompt": "slow push-in",
            "camera_movement": "static",
            "sfx_cue": "wind",
            "character_refs": [],
        }

    return {
        "project_id": "ja_phonetics",
        "title": "Japanese phonetics test reel",
        "language": "ja",
        "subtitle_language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "The darkness answers",
        "caption": "Phonetics unit test reel.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "dark ambient cinematic",
        "cta_comment_question": "Who would win?",
        "characters": ["Ryomen Sukuna"],
        "scenes": [
            _scene(1, "神羅天征！", "Almighty Push!"),
            _scene(2, "", None),
            _scene(3, "", None),
            _scene(4, "", None),
        ],
    }


def test_render_one_ja_phoneticizes_narration_before_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 'ja' reel hands Qwen3-TTS the PHONETIC reading, not the raw kanji
    line; other languages pass through untouched."""
    data = _ja_manifest_dict()
    project = tmp_path / "ja_proj"
    project.mkdir()
    (project / "03_audio").mkdir()
    (project / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    generated: list[dict[str, Any]] = []

    class _FakeTTSModel:
        def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            generated.append(kwargs)
            return ([np.full(24000, 0.25, dtype=np.float32)], 24000)

    writes: list[Any] = []
    monkeypatch.setattr(
        tts, "sf", SimpleNamespace(write=lambda *a, **k: writes.append(a))
    )
    monkeypatch.setattr(
        tts,
        "Qwen3TTSModel",
        SimpleNamespace(from_pretrained=lambda name, **kw: _FakeTTSModel()),
    )
    monkeypatch.setattr(
        tts,
        "torch",
        SimpleNamespace(
            bfloat16="BF16-SENTINEL",
            cuda=SimpleNamespace(empty_cache=lambda: None),
        ),
    )
    settings = Settings(_env_file=None, tts_device="cpu")
    manifest = tts.render_audio(project, settings=settings)

    # Only scene 1 has narration; it reached the TTS phoneticized.
    assert len(generated) == 1
    assert generated[0]["text"] == "しんらてんせい！"
    assert generated[0]["language"] == "Japanese"
    assert manifest.scenes[0].audio_status == "rendered"


def test_render_one_en_reel_passes_narration_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-ja reels never touch the phonetic converter."""
    data = _ja_manifest_dict()
    data["language"] = "en"
    data["subtitle_language"] = None
    data["scenes"][0]["narration_text"] = "Almighty Push!"
    data["scenes"][0]["subtitle_text"] = None
    project = tmp_path / "en_proj"
    project.mkdir()
    (project / "03_audio").mkdir()
    (project / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    generated: list[dict[str, Any]] = []

    class _FakeTTSModel:
        def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
            generated.append(kwargs)
            return ([np.full(24000, 0.25, dtype=np.float32)], 24000)

    monkeypatch.setattr(
        tts, "sf", SimpleNamespace(write=lambda *a, **k: None)
    )
    monkeypatch.setattr(
        tts,
        "Qwen3TTSModel",
        SimpleNamespace(from_pretrained=lambda name, **kw: _FakeTTSModel()),
    )
    monkeypatch.setattr(
        tts,
        "torch",
        SimpleNamespace(
            bfloat16="BF16-SENTINEL",
            cuda=SimpleNamespace(empty_cache=lambda: None),
        ),
    )
    settings = Settings(_env_file=None, tts_device="cpu")
    tts.render_audio(project, settings=settings)

    assert len(generated) == 1
    assert generated[0]["text"] == "Almighty Push!"
    assert generated[0]["language"] == "English"