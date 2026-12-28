"""Keyframe QA hardening tests (Auto-QA absurd_artifact + Auto-FLF2V end-frame
safety + supervisor end-frame coverage + Director prompt rules).

Root causes pinned here (audit of the levi_vs_beast_v5 keyframes and the
``*_end.png`` frames):

1. ``GEMINI_SYSTEM_PROMPT`` leaked colored smoke/objects through
   ``color_atmosphere``, propulsion metaphors ("rocketing", "gas exhaust"),
   "polished"/"gleaming" blades (MiniMax H3 turns them into laser sabers),
   "organic slits" holes in cheeks, weapons aimed at the camera in
   single-character ``face_portrait`` shots, and ``end_image_prompt``
   morph corruption (new monsters/shadows/firearms outside the source frame).
2. ``vision.audit_keyframes`` never looked at ``scene.end_image_path``: a
   broken end frame (black hole in the cheek, sword stabbed into the chin)
   poisoned the FLF2V clip. The audit now discards broken end frames safely
   (Auto-FLF2V degrades cleanly to the plain I2V route) WITHOUT touching a
   passing main keyframe, and ``comfy.qa_retry_keyframes`` never burns a
   smart retry on an ``is_end_frame`` verdict.
3. The hybrid supervisor ignored end frames entirely and its contact-sheet
   thumbnails (320x568) were too small to spot anatomy defects; ``_apply_fixes``
   now deletes the stale ``*_end.png`` when an issue carries no corrected
   ending prompt so the next render does not regenerate the same broken frame.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

from studio import comfy, supervisor, vision
from studio.config import Settings
from studio.gemini_director import GEMINI_SYSTEM_PROMPT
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
        self.moved_to: str | None = None

    def to(self, device: str) -> _FakeInputs:
        self.moved_to = device
        return self


class _FakeModel:
    device = "cpu"

    def generate(self, **kwargs: Any) -> np.ndarray:
        return np.tile(np.arange(10), (1, 1))  # shape (1, 10)


class _VerdictProcessor:
    """Fake processor: one queued verdict per VLM call, recording every prompt
    text and the image count of each call (the audit/supervisor assertions)."""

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


def _scene_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 4.0,
        "narration_text": "",
        "image_prompt": (
            "Photorealistic 35mm medium shot of a pale man with intact skin, "
            "dark matte steel blades held at his side"
        ),
        "motion_prompt": "slow push-in",
        "camera_movement": "static",
        "sfx_cue": "wind, distant debris",
        "character_refs": [],
        "image_status": "rendered",
        "seed": 777,
    }
    base.update(overrides)
    return base


def _manifest(scenes: list[dict[str, Any]], **overrides: Any) -> ProjectManifest:
    # ProjectManifest requires >= 4 scenes and target_duration_sec >= 15.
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
            "seed": None,
        }

    filled = list(scenes)
    filled.extend(_filler(i) for i in range(max(0, 4 - len(scenes))))
    base: dict[str, Any] = {
        "project_id": "qa_hardening",
        "title": "QA hardening stub episode",
        "target_duration_sec": max(15.0, len(filled) * 4.0),
        "hook_text_overlay": "The darkness answers",
        "caption": "QA hardening unit test reel.",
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
    keyframes: dict[int, bytes],
    end_frames: dict[int, bytes] | None = None,
) -> Path:
    """Materialize a project dir: manifest.json + keyframes (+ end frames)."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    for scene_id, data in keyframes.items():
        (project / "01_images" / f"scene_{scene_id:02d}.png").write_bytes(data)
    for scene_id, data in (end_frames or {}).items():
        (project / "01_images" / f"scene_{scene_id:02d}_end.png").write_bytes(data)
    return project


_PASS_VERDICT = '{"pass": true, "defect": "none", "reason": "clean frame"}'
_END_FAIL_VERDICT = (
    '{"pass": false, "defect": "absurd_artifact", '
    '"reason": "black hole perforating the cheek"}'
)

# ---------------------------------------------------------------------------
# Fix 2a: vision.py — absurd_artifact defect + end-frame audit/discard
# ---------------------------------------------------------------------------


def test_absurd_artifact_is_a_known_audit_defect() -> None:
    """The six-defect QC contract: absurd_artifact (grotesque obvious defects
    — black holes in cheeks, swords stabbed into the own chin, rockets instead
    of blades, knives from hips, unrequested scaly anatomy, black stains over
    the face) must exist in BOTH the defect tuple and the audit prompt."""
    assert "absurd_artifact" in vision.AUDIT_DEFECTS
    assert "absurd_artifact" in vision.AUDIT_PROMPT


def test_audit_prompt_names_the_v3_collage_artifacts() -> None:
    """adult_gon_vs_meruem v3 audit: the keyframe audit PASSED frames with a
    split collage (the same character twice), a floating disembodied head and
    a fighter frozen mid-air — absurd_artifact now names all three
    explicitly so the inspector can no longer wave them through."""
    assert "split collage" in vision.AUDIT_PROMPT
    assert "floating disembodied head" in vision.AUDIT_PROMPT
    assert "frozen mid-air" in vision.AUDIT_PROMPT


def test_audit_discards_broken_end_frame_and_keeps_main_keyframe(
    tmp_path: Path,
) -> None:
    """A FAILING ``*_end.png`` is discarded safely within the SAME VLM load:
    the file is deleted, ``end_image_path``/``end_image_prompt`` are cleared
    and persisted (Auto-FLF2V degrades cleanly to the plain I2V route), the
    verdict is tagged ``is_end_frame`` — and the PASSING main keyframe keeps
    its ``rendered`` status (it must NOT be dragged into needs_redo)."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man lowers his blade, breathing steady",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )
    end_file = project / "01_images" / "scene_01_end.png"
    assert end_file.is_file()

    processor = _VerdictProcessor([_PASS_VERDICT, _END_FAIL_VERDICT])
    results = vision.audit_keyframes(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )

    # ONE VLM load audited the keyframe AND the end frame (2 inferences).
    assert len(processor.image_counts) == 2
    # The broken end frame is discarded...
    assert not end_file.exists()
    scene = manifest.scenes[0]
    assert scene.end_image_path is None
    assert scene.end_image_prompt == ""
    # ...while the passing main keyframe is untouched.
    assert scene.image_status == "rendered"
    # The verdict is tagged is_end_frame so qa_retry never chases it.
    end_verdicts = [v for v in results if v.get("is_end_frame") is True]
    assert len(end_verdicts) == 1
    assert end_verdicts[0]["scene_id"] == 1
    assert end_verdicts[0]["pass"] is False
    assert end_verdicts[0]["defect"] == "absurd_artifact"
    # The manifest on disk reflects the discard.
    saved = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved["scenes"][0]["end_image_path"] is None
    assert saved["scenes"][0]["end_image_prompt"] == ""


def test_audit_keeps_passing_end_frame(tmp_path: Path) -> None:
    """A PASSING end frame survives: it IS audited (2 inferences, same load)
    but no verdict is emitted for it and no field is touched."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man lowers his blade, breathing steady",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )
    end_file = project / "01_images" / "scene_01_end.png"

    processor = _VerdictProcessor([_PASS_VERDICT, _PASS_VERDICT])
    results = vision.audit_keyframes(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )

    assert len(processor.image_counts) == 2  # end frame WAS audited
    assert end_file.exists()  # ...and kept
    scene = manifest.scenes[0]
    assert scene.end_image_path == "01_images/scene_01_end.png"
    assert scene.end_image_prompt == "the man lowers his blade, breathing steady"
    assert scene.image_status == "rendered"
    # Only the main-frame verdict is reported.
    assert len(results) == 1
    assert all(v.get("is_end_frame") is not True for v in results)


# ---------------------------------------------------------------------------
# Fix 2b: comfy.py — qa_retry ignores end-frame verdicts + reinforcement
# ---------------------------------------------------------------------------


def test_qa_retry_skips_end_frame_verdicts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ``is_end_frame`` verdict NEVER triggers a smart retry: the audit
    already discarded the broken ``*_end.png`` and cleared its prompt, so
    re-rendering the MAIN keyframe would chase a frame that is fine."""
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, keyframes={1: png_bytes()})

    rendered: list[int] = []

    def _fake_render(
        project_dir: Path,
        scene: Any,
        settings: Any,
        client: Any,
        landscape: bool,
        v2v_mode: bool,
        use_refs: bool,
        character_profiles: dict[str, str],
        *,
        qa_note: str = "",
    ) -> tuple[Path, int]:
        rendered.append(scene.scene_id)
        return project_dir / "01_images" / "scene_01.png", 123

    monkeypatch.setattr(comfy, "_render_one_image", _fake_render)
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[
            {
                "scene_id": 1,
                "pass": False,
                "defect": "absurd_artifact",
                "reason": "black hole in the cheek",
                "is_end_frame": True,
            }
        ],
        settings=make_settings(),
        client=object(),
    )

    assert results == []
    assert rendered == []
    assert manifest.scenes[0].image_status == "rendered"
    assert manifest.scenes[0].seed == 777


def test_qa_retry_reinforces_absurd_artifact_positively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The absurd_artifact reinforcement is 100% positive (clean anatomy,
    intact skin, matte steel weapons held cleanly) and rides through qa_note
    into the re-render prompt like every other defect reinforcement."""
    manifest = _manifest([_scene_dict()])
    project = _project(tmp_path, manifest, keyframes={1: png_bytes()})

    captured_notes: list[str] = []

    def _fake_render(
        project_dir: Path,
        scene: Any,
        settings: Any,
        client: Any,
        landscape: bool,
        v2v_mode: bool,
        use_refs: bool,
        character_profiles: dict[str, str],
        *,
        qa_note: str = "",
        manifest: Any = None,
    ) -> tuple[Path, int]:
        captured_notes.append(qa_note)
        return project_dir / "01_images" / "scene_01.png", 123

    monkeypatch.setattr(comfy, "_render_one_image", _fake_render)
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[
            {
                "scene_id": 1,
                "pass": False,
                "defect": "absurd_artifact",
                "reason": "knives sprouting from the hips",
            }
        ],
        settings=make_settings(),
        client=object(),
    )

    assert [result.status for result in results] == ["rendered"]
    reinforcement = comfy._QA_DEFECT_REINFORCEMENTS.get("absurd_artifact", "")
    assert reinforcement, "absurd_artifact needs a reinforcement entry"
    assert reinforcement.startswith(", ")  # positive-append convention
    assert "intact skin" in reinforcement
    assert captured_notes == [reinforcement]


# ---------------------------------------------------------------------------
# Fix 3: supervisor.py — thumb size, end-frame coverage, stale end cleanup
# ---------------------------------------------------------------------------


def test_default_thumb_size_is_480_by_854() -> None:
    """320x568 thumbnails hid the anatomy defects the supervisor exists to
    catch; the contact-sheet cells are now 480x854 (same 9:16 portrait)."""
    assert supervisor.DEFAULT_THUMB_SIZE == (480, 854)


class _FakeGeminiClient:
    """Minimal google-genai client double: records calls, replies with text."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[dict[str, Any]] = []
        self.models = self  # client.models.generate_content(...)

    def generate_content(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._text)


def test_gemini_contact_sheet_includes_end_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Gemini keyframe contact sheet labels every existing ``*_end.png``
    ``S{id:02d}_END`` so the supervisor can flag broken end frames too."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man lowers his blade, breathing steady",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )

    captured_sheets: list[list[tuple[str, Path]]] = []

    def _fake_sheet(entries: Any, dest: Path, **kwargs: Any) -> Path:
        captured_sheets.append(list(entries))
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        PILImage.new("RGB", (8, 8), (10, 10, 10)).save(dest, format="JPEG")
        return dest

    monkeypatch.setattr(supervisor, "build_contact_sheet", _fake_sheet)
    client = _FakeGeminiClient('{"issues": [], "summary": "ok"}')
    report = supervisor._supervise_with_gemini(
        project,
        manifest,
        settings=make_settings(gemini_api_key="test-key"),
        client=client,
    )

    assert report.issues == []
    labels = {label: path for sheet in captured_sheets for label, path in sheet}
    assert "S01" in labels
    assert labels.get("S01_END") == project / "01_images" / "scene_01_end.png"


def test_local_vlm_supervisor_reviews_end_frame(tmp_path: Path) -> None:
    """The local-Qwen3-VL route sends ``[keyframe, end_frame]`` in ONE
    inference per scene and its brief names the ENDING KEYFRAME explicitly."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man lowers his blade, breathing steady",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )

    processor = _VerdictProcessor(['{"pass": true, "reason": "ok"}'])
    report = supervisor._supervise_with_local_vlm(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
        no_unload=True,
    )

    assert report.issues == []
    assert processor.image_counts == [2]  # keyframe + end frame, one inference
    assert "ENDING KEYFRAME" in processor.prompts[0]


def test_apply_fixes_discards_stale_end_frame_without_fixed_end_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a flagged scene gets a corrected image prompt but NO corrected
    ending prompt, the stale ``*_end.png`` is deleted and the end fields
    cleared — otherwise render_images would regenerate the SAME broken
    end frame from the old prompt."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man raises his blade overhead",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )
    end_file = project / "01_images" / "scene_01_end.png"
    monkeypatch.setattr(comfy, "render_images", lambda *args, **kwargs: [])

    issue = supervisor.SupervisorIssue(
        scene_id=1,
        defect="absurd_artifact",
        reason="sword stabbed into the chin",
        fixed_image_prompt="Photorealistic 35mm medium shot, blade held at the side",
        fixed_end_image_prompt="",
    )
    fixed, _retried = supervisor._apply_fixes(
        project,
        manifest,
        [issue],
        auto_fix=True,
        settings=make_settings(),
        client=None,
    )

    assert fixed == [1]
    scene = manifest.scenes[0]
    assert scene.image_prompt.startswith("Photorealistic 35mm medium shot")
    assert scene.end_image_prompt == ""
    assert scene.end_image_path is None
    assert not end_file.exists()
    saved = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert saved["scenes"][0]["end_image_path"] is None
    assert saved["scenes"][0]["end_image_prompt"] == ""


def test_apply_fixes_keeps_provided_fixed_end_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard: when the supervisor DOES provide a corrected ending
    prompt, it is stamped onto the scene as before (the end frame re-renders
    from the new prompt instead of being discarded)."""
    manifest = _manifest(
        [
            _scene_dict(
                end_image_prompt="the man raises his blade overhead",
                end_image_path="01_images/scene_01_end.png",
            )
        ]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes={1: png_bytes()},
        end_frames={1: png_bytes((90, 10, 10))},
    )
    monkeypatch.setattr(comfy, "render_images", lambda *args, **kwargs: [])

    issue = supervisor.SupervisorIssue(
        scene_id=1,
        defect="identity_mismatch",
        reason="face drifted from the cast portrait",
        fixed_image_prompt="Photorealistic 35mm medium shot, exact cast face",
        fixed_end_image_prompt="the man sheathes his blade",
    )
    fixed, _retried = supervisor._apply_fixes(
        project,
        manifest,
        [issue],
        auto_fix=True,
        settings=make_settings(),
        client=None,
    )

    assert fixed == [1]
    scene = manifest.scenes[0]
    assert scene.end_image_prompt == "the man sheathes his blade"
    assert scene.end_image_path is None


# ---------------------------------------------------------------------------
# Fix 1: gemini_director.py — GEMINI_SYSTEM_PROMPT hardening rules
# ---------------------------------------------------------------------------


def test_system_prompt_pins_keyframe_qa_hardening_rules() -> None:
    """The Director prompt must keep the levi_vs_beast_v5 lessons: palette-only
    color_atmosphere, literal non-launching gear with matte non-glowing blades,
    no organic slits on faces, no weapons aimed at the camera in single-
    subject face portraits, and end_image_prompt as a subtle evolution of the
    SAME in-frame subject."""
    # Normalize whitespace: the prompt wraps long phrases across lines, and
    # the pins must survive reflowing.
    prompt = " ".join(GEMINI_SYSTEM_PROMPT.split())
    for needle in (
        # color_atmosphere describes EXCLUSIVELY lighting/palette, never
        # colored smoke, flares or objects.
        "EXCLUSIVELY lighting",
        "green smoke",
        # LITERAL GEAR ONLY: no propulsion/weapon metaphors...
        "rocketing",
        "gas exhaust",
        "grappling hooks firing",
        # ...and blades are matte dark gunmetal, NEVER glowing/laser-like.
        "matte dark gunmetal steel blades",
        "non-glowing",
        # Human faces never grow organic slits/holes/cavities.
        "organic slits",
        # Single-subject face_portrait isolation: no weapons aimed at camera.
        "aimed at the camera",
        "looking along a sword blade",
        # end_image_prompt: subtle evolution of the SAME in-frame subject.
        "SAME in-frame subject",
    ):
        assert needle in prompt, needle