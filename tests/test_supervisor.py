"""Hybrid Autonomous Visual Supervisor tests (Opción B Gemini + Opción A local).

The supervisor is the second quality gate after the auto-QA audit: it checks
that every generated keyframe still matches (1) the cast identity portraits
``00_refs/*_real.png``, (2) the source frame / ``visual_hint`` / ``image_prompt``
narrative ground truth and (3) objective sanity (no absurd artifacts, no
human-scale titans). Route B sends contact sheets + a manifest summary to
Gemini; route A (automatic fallback on 429/503 or when no ``GEMINI_API_KEY``
is configured) compares ``[portrait_real, source_frame, keyframe]`` side by
side with the local Qwen3-VL in ONE inference per scene.

Also pins the levi_vs_beast_v4 scene-08 regression: ``scene_is_colossal``
must NOT let a human scene (Levi) whose ``image_prompt`` happens to mention
"giant" turn Levi into a 17-meter giant — the referenced
``character_profiles`` decide when they exist.
"""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

from studio import cli, comfy, mcp_server, supervisor, vision, vram
from studio.comfy import SceneRenderResult
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene
from studio.supervisor import (
    DEFAULT_THUMB_SIZE,
    LABEL_BAND_PX,
    build_contact_sheet,
    supervise_keyframes,
)

BEAST_TITAN_PROFILE = (
    "towering 17-meter humanoid giant, gaunt pale human-like face, "
    "shaggy dark brown fur, impossibly long lanky furry arms"
)
LEVI_PROFILE = "pale slim man, black undercut, stern red eyes, swarthy arms"
ATMOSPHERE = "warm amber sunset haze"


# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_vision_v2v / test_colossal_scale)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None, "comfyui_url": "http://127.0.0.1:8188"}
    values.update(overrides)
    return Settings(**values)


#: The verbatim PRIORITY RULE (adult_gon_vs_meruem v2 fix 4c): the REF:
#: <slug> cast portrait is the ABSOLUTE ground truth over the Intended
#: prompt — the v2 run passed keyframes whose lion mane / wrong skin color /
#: different outfit contradicted the cast portraits because the Intended
#: prompt mentioned them.
REF_PRIORITY_RULE = (
    "PRIORITY RULE: The REF: <slug> cast identity portrait is the ABSOLUTE "
    "visual ground truth over Intended prompt whenever they contradict on "
    "face, age, skin color, species, headgear, or wardrobe. A keyframe "
    "showing a lion mane, different species, wrong skin color, or completely "
    "different jacket/outfit than its REF portrait MUST fail with "
    "identity_mismatch, even if Intended prompt mentions it."
)


def test_supervisor_prompts_pin_ref_portrait_priority_rule() -> None:
    """The PRIORITY RULE rides VERBATIM in BOTH the Gemini system prompt and
    the local per-scene instructions — whichever route judges the frame, the
    REF portrait outranks the Intended prompt on identity."""
    normalized_rule = " ".join(REF_PRIORITY_RULE.split())
    assert normalized_rule in " ".join(supervisor.SUPERVISOR_SYSTEM_PROMPT.split())
    assert normalized_rule in " ".join(supervisor.SUPERVISOR_LOCAL_INSTRUCTIONS.split())


def test_supervisor_prompts_name_the_v3_absurd_artifacts() -> None:
    """adult_gon_vs_meruem v3 audit: split collages, floating disembodied
    heads and frozen mid-air poses slipped past the supervisor — BOTH prompt
    routes now name them under absurd_artifact."""
    for prompt in (
        supervisor.SUPERVISOR_SYSTEM_PROMPT,
        supervisor.SUPERVISOR_LOCAL_INSTRUCTIONS,
    ):
        assert "split collage" in prompt
        assert "floating disembodied head" in prompt
        assert "frozen mid-air" in prompt


def _png_bytes(color: tuple[int, int, int] = (140, 20, 20)) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _scene(**overrides: Any) -> Scene:
    base: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 4.0,
        "image_prompt": (
            "Photorealistic 35mm medium shot of the pale slim man with a "
            "black undercut and red eyes, green hooded cloak. "
            f"Color atmosphere: {ATMOSPHERE}."
        ),
        "motion_prompt": "slow push-in",
        "camera_movement": "static",
        "sfx_cue": "wind",
        "character_refs": ["levi_ackerman"],
        "image_status": "rendered",
        "seed": 4242,
    }
    base.update(overrides)
    return Scene(**base)


def _manifest(scenes: list[dict[str, Any]], **overrides: Any) -> ProjectManifest:
    # ProjectManifest requires >= 4 scenes and target_duration_sec >= 15.
    def _filler(offset: int) -> dict[str, Any]:
        return {
            "scene_id": len(scenes) + 1 + offset,
            "duration_sec": 4.0,
            "narration_text": "",
            "image_prompt": "Photorealistic 35mm frame, dark fantasy",
            "motion_prompt": "slow push-in over the composition",
            "camera_movement": "static",
            "sfx_cue": "wind",
            "character_refs": [],
            "image_status": "rendered",
            "seed": 100 + offset,
        }

    scenes = [*scenes, *(_filler(i) for i in range(4 - len(scenes)))]
    base: dict[str, Any] = {
        "project_id": "supervisor_stub",
        "title": "Hybrid supervisor unit test episode",
        "target_duration_sec": sum(scene["duration_sec"] for scene in scenes),
        "hook_text_overlay": "The ground shakes",
        "caption": "Supervisor unit test reel.",
        "hashtags": ["darkfantasy", "aigc", "animeedit", "cinematic"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Lo harías?",
        "characters": ["Levi"],
        "character_profiles": {
            "levi_ackerman": LEVI_PROFILE,
            "beast_titan": BEAST_TITAN_PROFILE,
        },
        "color_atmosphere": ATMOSPHERE,
        "scenes": scenes,
    }
    base.update(overrides)
    return ProjectManifest.model_validate(base)


def _project(
    tmp_path: Path,
    manifest: ProjectManifest,
    *,
    keyframes: tuple[int, ...] = (1,),
    keyframe_colors: dict[int, tuple[int, int, int]] | None = None,
    refs: tuple[str, ...] = ("levi_ackerman",),
    source_frames: tuple[int, ...] = (),
) -> Path:
    """Materialize a project dir: manifest.json + keyframes + refs (+ source frames)."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "00_refs").mkdir(parents=True)
    (project / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    colors = keyframe_colors or {}
    for scene_id in keyframes:
        color = colors.get(scene_id, (30, 30, 200))
        (project / "01_images" / f"scene_{scene_id:02d}.png").write_bytes(
            _png_bytes(color)
        )
    for slug in refs:
        (project / "00_refs" / f"{slug}_real.png").write_bytes(
            _png_bytes((200, 30, 30))
        )
    if source_frames:
        (project / "00_source").mkdir(parents=True)
        for scene_id in source_frames:
            (project / "00_source" / f"frame_{scene_id:02d}.png").write_bytes(
                _png_bytes((30, 200, 30))
            )
    return project


# ---------------------------------------------------------------------------
# Fake Gemini client (same shape as test_gemini_director's fakes)
# ---------------------------------------------------------------------------


class _FakeAPIError(Exception):
    """Mimics google-genai errors.APIError shape (``.code`` int)."""

    def __init__(self, code: int, message: str = "boom") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _FakeModels:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class _FakeGeminiClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = _FakeModels(responses)


def _gemini_response(issues: list[dict[str, Any]], summary: str = "ok") -> Any:
    return SimpleNamespace(
        text=json.dumps({"issues": issues, "summary": summary})
    )


# ---------------------------------------------------------------------------
# Fake local VLM (same patterns as test_vision_v2v's fakes)
# ---------------------------------------------------------------------------


class _FakeInputs(dict):
    """dict of generate kwargs + .to()/.input_ids like a BatchFeature."""

    def __init__(self, prompt_len: int = 3) -> None:
        ids = np.ones((1, prompt_len), dtype=np.int64)
        super().__init__(input_ids=ids)
        self.input_ids = ids

    def to(self, device: str) -> _FakeInputs:
        return self


class _FakeVLMModel:
    device = "cpu"

    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> np.ndarray:
        self.generate_calls.append(kwargs)
        return np.tile(np.arange(10), (1, 1))  # shape (1, 10)


class _QueueVLMProcessor:
    """Processor whose batch_decode returns one queued verdict per chat call.

    Records the chat messages and the image list of every call so tests can
    assert the multi-image order [ref, source_frame, keyframe].
    """

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.chat_calls: list[list[dict[str, Any]]] = []
        self.image_lists: list[list[Any]] = []

    def apply_chat_template(
        self, messages: Any, *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        self.chat_calls.append(messages)
        return "<formatted-prompt>"

    def __call__(self, *, text: Any, images: Any, return_tensors: str) -> _FakeInputs:
        self.image_lists.append(list(images))
        return _FakeInputs()

    def batch_decode(self, sequences: Any, *, skip_special_tokens: bool) -> list[str]:
        index = len(self.chat_calls) - 1
        return [self.responses[min(index, len(self.responses) - 1)]]


def _local_verdict(defect: str = "identity_mismatch", fixed: str = "fixed prompt") -> str:
    return json.dumps(
        {
            "pass": False,
            "defect": defect,
            "reason": "the face does not match the REF portrait",
            "fixed_image_prompt": fixed,
        }
    )


def _record_render(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fake comfy.render_images: records the scene= kwarg of every call."""
    rendered: list[int] = []

    def fake_render(project_dir: Path, manifest: ProjectManifest, **kwargs: Any) -> list[SceneRenderResult]:
        scene_id = kwargs.get("scene")
        rendered.append(scene_id)
        return [SceneRenderResult(scene_id, "rendered", detail="fake re-render")]

    monkeypatch.setattr(comfy, "render_images", fake_render)
    return rendered


# ---------------------------------------------------------------------------
# 1. scene_is_colossal: character_profiles beat stray prompt markers
# ---------------------------------------------------------------------------


def test_scene_is_colossal_prefers_profiles_over_prompt_markers() -> None:
    """levi_vs_beast_v4 scene-08 regression: a HUMAN scene whose image_prompt
    mentions "giant" (e.g. 'giant ankle') must NOT be classified colossal when
    the manifest carries a human profile for the cast — otherwise the broken_scale
    retry turned Levi into a 17-meter giant. The referenced character_profiles
    decide when they exist; the bare image_prompt regex is the uncatalogued fallback."""
    levi = _scene(
        image_prompt=(
            "Photorealistic 35mm medium shot of Levi standing next to a "
            "giant ankle, stern eyes, green hooded cloak"
        ),
        character_refs=["levi_ackerman"],
    )
    assert (
        vision.scene_is_colossal(levi, {"levi_ackerman": LEVI_PROFILE}) is False
    )
    # A colossal subject IS detected through its profile even when the
    # image_prompt carries no marker at all.
    plain_titan = _scene(
        image_prompt="Photorealistic 35mm wide shot of a furred creature in the mist",
        character_refs=["beast_titan"],
    )
    assert vision.scene_is_colossal(plain_titan, {"beast_titan": BEAST_TITAN_PROFILE}) is True
    # Fallback: refs without any profile -> the image_prompt regex decides.
    assert vision.scene_is_colossal(levi) is True
    assert (
        vision.scene_is_colossal(
            _scene(
                image_prompt="Photorealistic 35mm quiet frame of the empty courtyard",
                character_refs=["levi_ackerman"],
            )
        )
        is False
    )


# ---------------------------------------------------------------------------
# 2. build_contact_sheet: deterministic grid geometry
# ---------------------------------------------------------------------------


def test_build_contact_sheet_creates_valid_jpeg_grid(tmp_path: Path) -> None:
    """5 labeled synthetic images at cols=4 -> 2 rows; the sheet is a valid
    JPEG of exactly cols*thumb_w x rows*(thumb_h + label band) pixels."""
    entries: list[tuple[str, Path]] = []
    for index in range(5):
        source = tmp_path / f"cell_{index}.png"
        PILImage.new("RGB", (64, 96), (index * 40 % 255, 10, 10)).save(source)
        entries.append((f"S{index + 1:02d}", source))
    dest = tmp_path / "sheet.jpg"
    out = build_contact_sheet(entries, dest, cols=4)
    assert out == dest and dest.is_file()
    with PILImage.open(dest) as sheet:
        assert sheet.format == "JPEG"
        assert sheet.size == (
            4 * DEFAULT_THUMB_SIZE[0],
            2 * (DEFAULT_THUMB_SIZE[1] + LABEL_BAND_PX),
        )


def test_build_contact_sheet_handles_empty_input(tmp_path: Path) -> None:
    """No labeled images still produces a valid (single blank cell) JPEG —
    the caller never has to special-case an empty sheet."""
    dest = tmp_path / "empty.jpg"
    build_contact_sheet([], dest)
    with PILImage.open(dest) as sheet:
        assert sheet.format == "JPEG"


# ---------------------------------------------------------------------------
# 3. _apply_color_atmosphere: the suffix survives prompt rewrites
# ---------------------------------------------------------------------------


def test_apply_color_atmosphere_appends_once() -> None:
    atmosphere = "warm amber sunset haze"
    assert supervisor._apply_color_atmosphere("raw prompt", atmosphere) == (
        "raw prompt Color atmosphere: warm amber sunset haze."
    )
    already = f"raw prompt Color atmosphere: {atmosphere}."
    assert supervisor._apply_color_atmosphere(already, atmosphere) == already
    assert supervisor._apply_color_atmosphere("raw prompt", "") == "raw prompt"


# ---------------------------------------------------------------------------
# 4. Route B (Gemini): sheets + schema + rewrite + targeted re-render
# ---------------------------------------------------------------------------


def test_supervise_gemini_route_rewrites_and_rerenders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Gemini route builds the keyframe + ref contact sheets, sends the
    manifest summary, parses the SupervisorReport, rewrites scene.image_prompt
    (re-stamping the color atmosphere), clears seed, marks needs_redo, persists
    manifest.json and re-renders ONLY the flagged scenes."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,), refs=("levi_ackerman",))
    settings = make_settings(
        gemini_api_key="test-key", gemini_model="gemini-test", vision_device="cpu"
    )
    fixed_prompt = (
        "Photorealistic 35mm medium shot of the pale slim man with a black "
        "undercut and stern red eyes, exact face from the REF: levi_ackerman "
        "portrait, green hooded cloak"
    )
    client = _FakeGeminiClient(
        [
            _gemini_response(
                [
                    {
                        "scene_id": 1,
                        "defect": "identity_mismatch",
                        "reason": "the face does not match the REF portrait",
                        "fixed_image_prompt": fixed_prompt,
                    }
                ]
            )
        ]
    )
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        gemini_client=client,
    )

    assert result["backend"] == "gemini"
    assert result["fixed_scenes"] == [1]
    assert rendered == [1]  # only the flagged scene re-rendered
    assert json.dumps(result)  # JSON-safe

    # The Gemini call: 2 image parts (keyframes + refs sheets) + 1 text part
    # carrying the manifest summary; structured-output schema on.
    call = client.models.calls[0]
    contents = call["contents"]
    image_parts = [p for p in contents if getattr(p, "inline_data", None) is not None]
    text_parts = [p for p in contents if getattr(p, "text", None)]
    assert len(image_parts) == 2
    assert len(text_parts) == 1
    assert "character_profiles" in text_parts[0].text
    assert "levi_ackerman" in text_parts[0].text
    config = call["config"]
    assert config.response_mime_type == "application/json"
    assert "VISUAL SUPERVISOR" in str(config.system_instruction)
    schema = config.response_schema
    schema_dict = schema.to_json_dict() if hasattr(schema, "to_json_dict") else schema
    assert "identity_mismatch" in json.dumps(schema_dict)
    assert call["model"] == "gemini-test"

    # The scene was rewritten (atmosphere re-stamped), unseeded, needs_redo ...
    scene = manifest.scenes[0]
    assert scene.image_prompt == f"{fixed_prompt} Color atmosphere: {ATMOSPHERE}."
    assert scene.seed is None
    assert scene.image_status == "needs_redo"
    # ... and manifest.json on disk reflects it.
    on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    stored = on_disk["scenes"][0]
    assert stored["image_prompt"] == scene.image_prompt
    assert stored["seed"] is None
    assert stored["image_status"] == "needs_redo"


def test_supervise_gemini_clean_report_renders_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty issues list is a valid answer: nothing is rewritten, nothing
    is re-rendered, the manifest stays untouched."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    settings = make_settings(gemini_api_key="k", gemini_model="gemini-test")
    client = _FakeGeminiClient([_gemini_response([], summary="all keyframes match")])
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(project, manifest, settings=settings, gemini_client=client)

    assert result["backend"] == "gemini"
    assert result["issues"] == []
    assert result["fixed_scenes"] == []
    assert rendered == []
    assert manifest.scenes[0].image_status == "rendered"
    assert manifest.scenes[0].seed is not None


# ---------------------------------------------------------------------------
# 3b. fixed_motion_prompt: clip-direction fixes ride the same issue flow
# ---------------------------------------------------------------------------


def test_supervisor_prompts_carry_fixed_motion_prompt() -> None:
    """``fixed_motion_prompt`` is pinned in BOTH prompt routes and the Gemini
    structured-output schema: whichever backend judges the clip, it can emit
    a replacement motion_prompt (ghost cut, wrong screen direction,
    aggressive eye/mouth motion)."""
    assert "fixed_motion_prompt" in supervisor.SUPERVISOR_SYSTEM_PROMPT
    assert "fixed_motion_prompt" in supervisor.SUPERVISOR_LOCAL_INSTRUCTIONS
    schema = supervisor._gemini_issue_schema()
    props = schema["properties"]["issues"]["items"]["properties"]
    assert "fixed_motion_prompt" in props
    # Optional field: issues without it stay valid (backward compatibility).
    assert "fixed_motion_prompt" not in schema["properties"]["issues"]["items"]["required"]


def test_supervise_motion_only_fix_rewrites_motion_without_rerendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An issue carrying ONLY ``fixed_motion_prompt`` (the keyframe itself is
    fine, the clip direction is defective) rewrites ``motion_prompt`` and
    flips ``clip_status`` to ``needs_redo`` — NO keyframe re-render, but the
    manifest IS persisted (a motion-only fix must survive the process)."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,), refs=("levi_ackerman",))
    settings = make_settings(
        gemini_api_key="test-key", gemini_model="gemini-test", vision_device="cpu"
    )
    fixed_motion = (
        "single continuous slow push-in, the soldier holds his ground while "
        "the titan's hand descends; no cut, no camera reversal"
    )
    client = _FakeGeminiClient(
        [
            _gemini_response(
                [
                    {
                        "scene_id": 1,
                        "defect": "absurd_artifact",
                        "reason": "ghost cut into the ending frame",
                        "fixed_image_prompt": "",
                        "fixed_motion_prompt": fixed_motion,
                    }
                ]
            )
        ]
    )
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        gemini_client=client,
    )

    assert result["backend"] == "gemini"
    assert result["fixed_scenes"] == []  # no image rewrite -> no image re-render
    assert rendered == []
    scene = manifest.scenes[0]
    assert scene.motion_prompt == fixed_motion
    assert scene.clip_status == "needs_redo"
    # The image side stays untouched (the keyframe was fine).
    assert scene.image_status == "rendered"
    assert scene.seed == 4242
    # ... and the motion fix survived on disk.
    on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["scenes"][0]["motion_prompt"] == fixed_motion
    assert on_disk["scenes"][0]["clip_status"] == "needs_redo"


def test_supervise_combined_fix_applies_image_and_motion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An issue carrying BOTH corrected prompts rewrites the image prompt
    (atmosphere re-stamped, needs_redo, re-rendered) AND the motion prompt
    (clip_status needs_redo) in one pass."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,), refs=("levi_ackerman",))
    settings = make_settings(
        gemini_api_key="test-key", gemini_model="gemini-test", vision_device="cpu"
    )
    fixed_prompt = "Photorealistic 35mm medium shot, exact face from the REF: levi_ackerman"
    fixed_motion = "one continuous defensive block, no ghost cut"
    client = _FakeGeminiClient(
        [
            _gemini_response(
                [
                    {
                        "scene_id": 1,
                        "defect": "identity_mismatch",
                        "reason": "the face does not match the REF portrait",
                        "fixed_image_prompt": fixed_prompt,
                        "fixed_motion_prompt": fixed_motion,
                    }
                ]
            )
        ]
    )
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        gemini_client=client,
    )

    assert result["fixed_scenes"] == [1]
    assert rendered == [1]
    scene = manifest.scenes[0]
    assert scene.image_prompt == f"{fixed_prompt} Color atmosphere: {ATMOSPHERE}."
    assert scene.motion_prompt == fixed_motion
    assert scene.image_status == "needs_redo"
    assert scene.clip_status == "needs_redo"


def test_local_vlm_verdict_carries_fixed_motion_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local VLM route parses ``fixed_motion_prompt`` from the verdict
    JSON exactly like ``fixed_image_prompt`` and applies it through the same
    ``_apply_fixes`` path (motion-only: no keyframe re-render)."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    settings = make_settings(vision_device="cpu", vision_model="test/vlm")
    fixed_motion = "continuous lateral tracking shot, no direction reversal"
    processor = _QueueVLMProcessor(
        [
            json.dumps(
                {
                    "pass": False,
                    "defect": "absurd_artifact",
                    "reason": "ghost cut mid-clip",
                    "fixed_image_prompt": "",
                    "fixed_motion_prompt": fixed_motion,
                }
            )
        ]
    )
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        use_gemini=False,
        vlm_model=_FakeVLMModel(),
        vlm_processor=processor,
    )

    assert result["backend"] == "local_vlm"
    assert result["fixed_scenes"] == []
    assert rendered == []
    scene = manifest.scenes[0]
    assert scene.motion_prompt == fixed_motion
    assert scene.clip_status == "needs_redo"


def _fake_sheet_recorder(
    built: list[tuple[int, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replace ``build_contact_sheet`` with a recorder: (n_cells, dest name)
    per call, writing a tiny real JPEG so ``Part.from_bytes`` stays happy."""

    def _fake_sheet(entries: Any, dest: Path, **kwargs: Any) -> Path:
        built.append((len(entries), Path(dest).name))
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        PILImage.new("RGB", (8, 8), (10, 10, 10)).save(dest, format="JPEG")
        return dest

    monkeypatch.setattr(supervisor, "build_contact_sheet", _fake_sheet)


def test_gemini_keyframe_sheets_split_at_sixteen_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Episodes with more than 16 keyframes split the keyframe contact sheet
    into several sheets (keyframes_sheet_1.jpg, keyframes_sheet_2.jpg, ...)
    of at most 16 cells each — beyond that density Gemini stops reading the
    faces at sheet scale. Sheet order, image-part count and the sheet_note
    numbering follow the split."""
    scenes = [_scene(scene_id=i, duration_sec=2.5).model_dump() for i in range(1, 25)]
    manifest = _manifest(scenes)
    project = _project(tmp_path, manifest, keyframes=tuple(range(1, 25)))
    settings = make_settings(gemini_api_key="k", gemini_model="gemini-test")

    built: list[tuple[int, str]] = []
    _fake_sheet_recorder(built, monkeypatch)
    client = _FakeGeminiClient([_gemini_response([], summary="all keyframes match")])

    result = supervise_keyframes(
        project, manifest, settings=settings, gemini_client=client
    )

    assert result["backend"] == "gemini"
    # 24 keyframes -> 2 keyframe sheets (16 + 8) + 1 cast sheet.
    assert built == [
        (16, "keyframes_sheet_1.jpg"),
        (8, "keyframes_sheet_2.jpg"),
        (1, "refs_sheet.jpg"),
    ]
    contents = client.models.calls[0]["contents"]
    image_parts = [p for p in contents if getattr(p, "inline_data", None) is not None]
    text_parts = [p for p in contents if getattr(p, "text", None)]
    assert len(image_parts) == 3  # 2 keyframe sheets + 1 cast sheet
    note = text_parts[0].text
    assert "Images 1-2: KEYFRAME contact sheets" in note
    assert "at most 16 cells each" in note
    assert "Image 3: CAST IDENTITY contact sheet" in note


def test_gemini_keyframe_sheet_boundary_16_stays_single(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exactly 16 keyframes is still ONE sheet (the historical name
    keyframes_sheet.jpg): the split only fires BEYOND the 16-cell cap."""
    scenes = [_scene(scene_id=i, duration_sec=2.5).model_dump() for i in range(1, 17)]
    manifest = _manifest(scenes)
    project = _project(tmp_path, manifest, keyframes=tuple(range(1, 17)))
    settings = make_settings(gemini_api_key="k", gemini_model="gemini-test")

    built: list[tuple[int, str]] = []
    _fake_sheet_recorder(built, monkeypatch)
    client = _FakeGeminiClient([_gemini_response([], summary="all keyframes match")])

    result = supervise_keyframes(
        project, manifest, settings=settings, gemini_client=client
    )

    assert result["backend"] == "gemini"
    assert built == [(16, "keyframes_sheet.jpg"), (1, "refs_sheet.jpg")]
    contents = client.models.calls[0]["contents"]
    text_parts = [p for p in contents if getattr(p, "text", None)]
    assert "Image 1: KEYFRAME contact sheet" in text_parts[0].text
    assert "Image 2: CAST IDENTITY contact sheet" in text_parts[0].text


# ---------------------------------------------------------------------------
# 5. Automatic fallback: 429/503 -> local Qwen3-VL multi-image pass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [429, 503])
def test_supervise_falls_back_to_local_vlm_on_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """Gemini 429/503: a warning fires and the local Qwen3-VL supervisor takes
    over with the multi-image pass [portrait_real, source_frame, keyframe] in
    ONE inference, still applying the fix (backend == "local_vlm")."""
    manifest = _manifest(
        [_scene(source_frame_path="00_source/frame_01.png").model_dump()]
    )
    project = _project(
        tmp_path,
        manifest,
        keyframes=(1,),
        keyframe_colors={1: (30, 30, 200)},
        refs=("levi_ackerman",),
        source_frames=(1,),
    )
    settings = make_settings(
        gemini_api_key="k",
        gemini_model="gemini-test",
        vision_device="cpu",
        vision_model="test/vlm",
    )
    gemini_client = _FakeGeminiClient([_FakeAPIError(code, "RESOURCE_EXHAUSTED")])
    model = _FakeVLMModel()
    fixed_prompt = "Photorealistic 35mm shot matching the REF portrait exactly"
    processor = _QueueVLMProcessor([_local_verdict(fixed=fixed_prompt)])
    rendered = _record_render(monkeypatch)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = supervise_keyframes(
            project,
            manifest,
            settings=settings,
            use_gemini=None,
            gemini_client=gemini_client,
            vlm_model=model,
            vlm_processor=processor,
        )

    assert result["backend"] == "local_vlm"
    assert any(
        "falling back to local Qwen3-VL" in str(w.message) for w in caught
    ), [str(w.message) for w in caught]
    # ONE inference for the single keyframed scene, with the 3 images in the
    # documented order: red ref portrait, green source frame, blue keyframe.
    assert len(processor.image_lists) == 1
    images = processor.image_lists[0]
    assert len(images) == 3
    assert images[0].getpixel((0, 0)) == (200, 30, 30)
    assert images[1].getpixel((0, 0)) == (30, 200, 30)
    assert images[2].getpixel((0, 0)) == (30, 30, 200)
    # The verdict prompt carried the scene ground truth.
    text_block = processor.chat_calls[0][0]["content"][-1]["text"]
    assert "levi_ackerman" in text_block
    # The fix landed exactly like the Gemini route.
    assert result["fixed_scenes"] == [1]
    assert rendered == [1]
    assert manifest.scenes[0].image_prompt == (
        f"{fixed_prompt} Color atmosphere: {ATMOSPHERE}."
    )
    assert manifest.scenes[0].seed is None
    assert manifest.scenes[0].image_status == "needs_redo"


def test_supervise_local_vlm_unparseable_verdict_fails_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A garbage local verdict never re-renders: fail-open like the auto-QA
    audit parser (a false negative costs at most one keyframe)."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    settings = make_settings(vision_device="cpu", vision_model="test/vlm")
    processor = _QueueVLMProcessor(["I cannot see any JSON here"])
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        use_gemini=False,
        vlm_model=_FakeVLMModel(),
        vlm_processor=processor,
    )

    assert result["backend"] == "local_vlm"
    assert result["issues"] == []
    assert result["fixed_scenes"] == []
    assert rendered == []
    assert manifest.scenes[0].image_status == "rendered"


# ---------------------------------------------------------------------------
# 6. Direct local route + skipped backend
# ---------------------------------------------------------------------------


def test_supervise_without_gemini_key_goes_straight_to_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No GEMINI_API_KEY (use_gemini=None): no Gemini attempt at all — the
    local Qwen3-VL supervisor runs directly."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    settings = make_settings(vision_device="cpu", vision_model="test/vlm")
    processor = _QueueVLMProcessor([json.dumps({"pass": True})])
    rendered = _record_render(monkeypatch)

    result = supervise_keyframes(
        project,
        manifest,
        settings=settings,
        vlm_model=_FakeVLMModel(),
        vlm_processor=processor,
    )

    assert result["backend"] == "local_vlm"
    assert result["issues"] == []
    assert rendered == []


def test_supervise_skipped_when_vision_disabled_and_no_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VISION_ENABLED=false and no key: backend "skipped", nothing loads."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    settings = make_settings(vision_enabled=False)

    result = supervise_keyframes(project, manifest, settings=settings)

    assert result["backend"] == "skipped"
    assert result["issues"] == []
    assert result["fixed_scenes"] == []


def test_supervise_skipped_without_keyframes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No keyframe on disk: nothing to supervise, no backend is even tried."""
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(), refs=())
    settings = make_settings(gemini_api_key="k", gemini_model="gemini-test")

    result = supervise_keyframes(project, manifest, settings=settings)

    assert result["backend"] == "skipped"
    assert result["issues"] == []


# ---------------------------------------------------------------------------
# 7. MCP tool: delegation + ComfyUI health + VRAM release
# ---------------------------------------------------------------------------


def test_mcp_supervise_episode_delegates_and_frees_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    # Move the project inside the configured projects boundary.
    target = projects / "supervisor_stub"
    target.parent.mkdir(parents=True)
    project.rename(target)

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    recorded: dict[str, Any] = {}

    def fake_supervise(project_dir: Path, loaded: ProjectManifest, **kwargs: Any) -> dict:
        recorded["project_dir"] = project_dir
        recorded.update(kwargs)
        return {
            "backend": "gemini",
            "issues": [],
            "fixed_scenes": [],
            "retried": [],
        }

    monkeypatch.setattr(supervisor, "supervise_keyframes", fake_supervise)
    events: list[str] = []
    monkeypatch.setattr(
        vram, "check_comfyui_health", lambda **kwargs: events.append("health")
    )
    monkeypatch.setattr(vram, "free_comfyui", lambda **kwargs: events.append("free"))

    class _FakeComfyClient:
        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(comfy, "default_client", lambda: _FakeComfyClient())

    result = mcp_server.supervise_episode(
        "supervisor_stub", auto_fix=True, use_gemini=None, no_unload=True
    )

    assert result["project_id"] == "supervisor_stub"
    assert result["backend"] == "gemini"
    assert recorded["project_dir"] == target
    assert recorded["auto_fix"] is True
    assert recorded["use_gemini"] is None
    assert recorded["no_unload"] is True
    # ComfyUI health checked first, client closed and VRAM freed even though
    # the faked supervision succeeded.
    assert events == ["health", "close", "free"]


def test_mcp_supervise_episode_no_fix_skips_comfy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """auto_fix=False: pure inspection — no ComfyUI health check, no client,
    no VRAM freeing (nothing touched the GPU render path)."""
    projects = tmp_path / "projects"
    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    target = projects / "supervisor_stub"
    target.parent.mkdir(parents=True)
    project.rename(target)

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    recorded: dict[str, Any] = {}

    def fake_supervise(project_dir: Path, loaded: ProjectManifest, **kwargs: Any) -> dict:
        recorded.update(kwargs)
        return {"backend": "local_vlm", "issues": [], "fixed_scenes": [], "retried": []}

    monkeypatch.setattr(supervisor, "supervise_keyframes", fake_supervise)
    monkeypatch.setattr(
        vram, "check_comfyui_health", lambda **kwargs: pytest.fail("must not run")
    )

    result = mcp_server.supervise_episode("supervisor_stub", auto_fix=False)

    assert result["backend"] == "local_vlm"
    assert recorded["auto_fix"] is False


# ---------------------------------------------------------------------------
# 8. CLI: supervise command + render/build --supervise passthrough
# ---------------------------------------------------------------------------


def test_cli_supervise_local_no_fix_delegates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    recorded: dict[str, Any] = {}

    def fake_supervise(project_dir: Path, loaded: ProjectManifest, **kwargs: Any) -> dict:
        recorded.update(kwargs)
        return {
            "backend": "local_vlm",
            "issues": [
                {
                    "scene_id": 1,
                    "defect": "identity_mismatch",
                    "reason": "the face does not match the REF portrait",
                    "fixed_image_prompt": "x",
                }
            ],
            "fixed_scenes": [],
            "retried": [],
        }

    monkeypatch.setattr(supervisor, "supervise_keyframes", fake_supervise)
    monkeypatch.setattr(
        comfy,
        "default_client",
        lambda: pytest.fail("no-fix supervision must not open a ComfyUI client"),
    )

    result = CliRunner().invoke(
        cli.app, ["supervise", str(project), "--local-only", "--no-fix"]
    )

    assert result.exit_code == 0, result.output
    assert recorded["use_gemini"] is False
    assert recorded["auto_fix"] is False
    assert "identity_mismatch" in result.output


def test_cli_supervise_fix_path_preflights_and_frees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    manifest = _manifest([_scene().model_dump()])
    project = _project(tmp_path, manifest, keyframes=(1,))
    recorded: dict[str, Any] = {}
    events: list[str] = []

    def fake_supervise(project_dir: Path, loaded: ProjectManifest, **kwargs: Any) -> dict:
        recorded.update(kwargs)
        return {
            "backend": "gemini",
            "issues": [
                {
                    "scene_id": 1,
                    "defect": "broken_scale",
                    "reason": "human-scale titan",
                    "fixed_image_prompt": "x",
                }
            ],
            "fixed_scenes": [1],
            "retried": [{"scene_id": 1, "status": "rendered", "detail": "fake"}],
        }

    monkeypatch.setattr(supervisor, "supervise_keyframes", fake_supervise)
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: events.append("preflight"))
    monkeypatch.setattr(
        vram, "unload_strata", lambda **kwargs: events.append("unload")
    )
    monkeypatch.setattr(vram, "free_comfyui", lambda **kwargs: events.append("free"))

    class _FakeComfyClient:
        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr(comfy, "default_client", lambda: _FakeComfyClient())

    result = CliRunner().invoke(cli.app, ["supervise", str(project), "--no-unload"])

    assert result.exit_code == 0, result.output
    assert recorded["auto_fix"] is True
    assert recorded["use_gemini"] is None
    assert recorded["no_unload"] is True
    assert events[0] == "preflight"
    assert "unload" not in events  # --no-unload skips the Strata handshake
    assert events[-2:] == ["close", "free"]
    assert "broken_scale" in result.output


def test_render_and_build_expose_supervise_flag() -> None:
    """Zero-regression contract: --supervise exists on render and build and
    defaults to False (existing pipelines keep their exact behavior)."""
    from typer.main import get_command

    command = get_command(cli.app)
    for name in ("render", "build"):
        assert name in command.commands
        params = {param.name: param for param in command.commands[name].params}
        assert "supervise" in params, f"{name} must expose --supervise"
        assert params["supervise"].default is False