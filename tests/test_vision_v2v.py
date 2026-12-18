"""Unit tests for Bloque 8 "Ojos del Director" (mocked only: no GPU, no model
downloads, no network).

Covers: ``studio.vision.describe_frames`` (empty/disabled short-circuits, the
CUDA VRAM handshake, SDPA + bfloat16 loading, VRAM release on success AND on
failure), the ``visual_hint`` pass inside ``segment_source_video`` (stored,
blank hints omitted, skipped with ``describe_visuals=False``), the v2v
Director prompt injection + mechanical stamping (LLM-invented hints are
overridden), the CLI ``from-video --no-vision`` flag and the MCP
``create_from_video`` ``no_vision`` opt-out.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image as PILImage

from studio import cli, director, v2v, vision
from studio.config import Settings
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_v2v_vace)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._index = 0
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        content = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


# ---------------------------------------------------------------------------
# Bloque 8: studio.vision.describe_frames
# ---------------------------------------------------------------------------


def test_describe_frames_empty_paths_returns_empty_list() -> None:
    assert vision.describe_frames([]) == []
    assert vision.describe_frames([], settings=make_settings(vision_enabled=False)) == []


def test_describe_frames_disabled_returns_blanks_without_gpu(tmp_path: Path) -> None:
    # VISION_ENABLED=false: no handshake, no model load, one "" per frame.
    paths = [tmp_path / "frame_01.png", tmp_path / "frame_02.png"]
    settings = make_settings(vision_enabled=False, vision_device="cuda:0")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("disabled vision must not touch the GPU stack")

    original_load = vision._load_vlm
    vision._load_vlm = _boom  # type: ignore[assignment]
    original_unload = vision.unload_strata
    vision.unload_strata = _boom  # type: ignore[assignment]
    try:
        assert vision.describe_frames(paths, settings=settings) == ["", ""]
    finally:
        vision._load_vlm = original_load  # type: ignore[assignment]
        vision.unload_strata = original_unload  # type: ignore[assignment]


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
    device = "cuda:0"

    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> np.ndarray:
        self.generate_calls.append(kwargs)
        return np.tile(np.arange(10), (1, 1))  # shape (1, 10)


class _FakeProcessor:
    def __init__(self, description: str) -> None:
        self.description = description
        self.chat_calls: list[tuple[Any, bool, bool]] = []
        self.last_images: list[Any] = []

    def apply_chat_template(
        self, messages: Any, *, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        self.chat_calls.append((messages, tokenize, add_generation_prompt))
        return "<formatted-prompt>"

    def __call__(self, *, text: Any, images: Any, return_tensors: str) -> _FakeInputs:
        self.last_images = list(images)
        return _FakeInputs()

    def batch_decode(self, sequences: Any, *, skip_special_tokens: bool) -> list[str]:
        return [self.description]


def test_describe_frames_cuda_handshake_sdpa_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Full path with fakes: CUDA handshake order, model loaded from
    # settings.vision_model, strict prompt + generation cap, VRAM released.
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    settings = make_settings(vision_model="test/vlm", vision_device="cuda:0")

    calls: list[str] = []
    load_args: list[tuple[str, str]] = []
    model = _FakeModel()
    processor = _FakeProcessor("A small child with spiky black hair stands in the rain.")

    def fake_unload(*, settings: Any) -> bool:
        calls.append("unload_strata")
        return True

    def fake_free(*, settings: Any) -> bool:
        calls.append("free_comfyui")
        return True

    def fake_load(model_id: str, device: str) -> tuple[Any, Any]:
        load_args.append((model_id, device))
        return model, processor

    cache_calls: list[int] = []
    monkeypatch.setattr(vision, "unload_strata", fake_unload)
    monkeypatch.setattr(vision, "free_comfyui", fake_free)
    monkeypatch.setattr(vision, "_load_vlm", fake_load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    result = vision.describe_frames([frame], settings=settings)

    assert result == ["A small child with spiky black hair stands in the rain."]
    assert calls == ["unload_strata", "free_comfyui"]  # Strata first, then ComfyUI
    assert load_args == [("test/vlm", "cuda:0")]
    # The chat template carries the image + the strict analytical prompt.
    messages, tokenize, add_prompt = processor.chat_calls[0]
    assert tokenize is False and add_prompt is True
    assert messages[0]["content"][0] == {"type": "image"}
    assert messages[0]["content"][1]["text"] == vision.VISION_PROMPT
    # The old prompt's worked example ("faceless pitch-black shadow silhouette
    # with glowing white eyes") made the 4B VLM echo glowing eyes into every
    # dark frame; glowing eyes are now reported only when literally drawn.
    assert (
        "faceless pitch-black shadow silhouette with glowing white eyes"
        not in vision.VISION_PROMPT
    )
    assert "never invent eyes in torso-only or headless shots" in vision.VISION_PROMPT
    assert "2-3 short sentences" in vision.VISION_PROMPT
    # Dark-frame object hallucination: the VLM must report ambiguity instead
    # of guessing weapons/objects that are not literally visible.
    assert (
        "Never guess objects, weapons, or details that are not clearly visible"
        in vision.VISION_PROMPT
    )
    # Generation is capped and deterministic.
    gen = model.generate_calls[0]
    assert gen["max_new_tokens"] == 120
    assert gen["do_sample"] is False
    assert cache_calls == [1]  # VRAM handed back in finally


def test_describe_frames_no_unload_skips_strata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    settings = make_settings(vision_device="cuda:0")
    calls: list[str] = []
    monkeypatch.setattr(vision, "unload_strata", lambda **kwargs: calls.append("unload") or True)
    monkeypatch.setattr(vision, "free_comfyui", lambda **kwargs: calls.append("free") or True)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model_id, device: (_FakeModel(), _FakeProcessor("ok"))
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    assert vision.describe_frames([frame], settings=settings, no_unload=True) == ["ok"]
    assert calls == ["free"]  # Strata stays loaded; ComfyUI still freed


def test_describe_frames_cpu_device_skips_handshake_and_cache_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    settings = make_settings(vision_device="cpu")
    calls: list[str] = []
    cache_calls: list[int] = []

    def _boom(*args: Any, **kwargs: Any) -> Any:
        calls.append("gpu")
        raise AssertionError("cpu vision must not run the CUDA handshake")

    monkeypatch.setattr(vision, "unload_strata", _boom)
    monkeypatch.setattr(vision, "free_comfyui", _boom)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model_id, device: (_FakeModel(), _FakeProcessor("ok"))
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    assert vision.describe_frames([frame], settings=settings) == ["ok"]
    assert calls == []
    assert cache_calls == []  # no CUDA cache to clear on cpu


def test_describe_frames_releases_vram_when_frame_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A frame that cannot be read must not strand VRAM: the exception
    # propagates but the finally block still clears the CUDA cache.
    settings = make_settings(vision_device="cuda:0")
    cache_calls: list[int] = []
    monkeypatch.setattr(vision, "unload_strata", lambda **kwargs: True)
    monkeypatch.setattr(vision, "free_comfyui", lambda **kwargs: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    with pytest.raises(FileNotFoundError):
        vision.describe_frames(
            [tmp_path / "missing.png"],
            settings=settings,
            model=_FakeModel(),
            processor=_FakeProcessor("ok"),
        )
    assert cache_calls == [1]


def test_describe_frames_injected_model_skips_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    settings = make_settings(vision_device="cpu")
    monkeypatch.setattr(
        vision,
        "_load_vlm",
        lambda *args: pytest.fail("injected model/processor must not trigger a load"),
    )
    model, processor = _FakeModel(), _FakeProcessor("ok")

    hints = vision.describe_frames([frame], settings=settings, model=model, processor=processor)
    assert hints == ["ok"]


def test_load_vlm_uses_bfloat16_and_sdpa(monkeypatch: pytest.MonkeyPatch) -> None:
    # The loader must pin SDPA (flash_attention_2 is not installed here) and
    # bfloat16, and resolve the model family through AutoModelForImageTextToText.
    import transformers

    received: dict[str, Any] = {}
    eval_calls: list[int] = []

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> Any:
            received.update({"model_id": model_id, **kwargs})
            return SimpleNamespace(eval=lambda: eval_calls.append(1))

    class _FakeAutoProcessor:
        @staticmethod
        def from_pretrained(model_id: str) -> Any:
            return SimpleNamespace(name=model_id)

    monkeypatch.setattr(transformers, "AutoModelForImageTextToText", _FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoProcessor", _FakeAutoProcessor)

    model, processor = vision._load_vlm("Qwen/Qwen3-VL-4B-Instruct", "cuda:0")

    assert received["model_id"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert received["device_map"] == "cuda:0"
    assert received["dtype"] is torch.bfloat16
    assert received["attn_implementation"] == "sdpa"
    assert "flash" not in str(received["attn_implementation"])
    assert eval_calls == [1]
    assert processor.name == "Qwen/Qwen3-VL-4B-Instruct"
    assert model is not None


# ---------------------------------------------------------------------------
# Bloque 8: visual_hint inside segment_source_video
# ---------------------------------------------------------------------------


def _segmentation_mocks(
    monkeypatch: pytest.MonkeyPatch, cuts: list[float], duration: float = 10.0
) -> None:
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: duration)
    monkeypatch.setattr(v2v, "_detect_scene_cuts", lambda p, threshold, d: cuts)
    monkeypatch.setattr(v2v, "_load_whisper", lambda settings: object())
    monkeypatch.setattr(
        v2v,
        "_export_segment",
        lambda source, dest, start, length, *, aspect_ratio="9:16": dest.write_bytes(b"seg"),
    )
    monkeypatch.setattr(v2v, "_export_frame", lambda video, dest, length: dest.write_bytes(b"frame"))
    monkeypatch.setattr(v2v, "_transcribe_segment", lambda source, start, length, *, model: "hola mundo")


def _make_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "source.mp4").write_bytes(b"x")
    return project


def test_segment_source_video_stores_visual_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[2.5, 5.0, 7.5])
    seen: list[list[Path]] = []
    contexts: list[str] = []

    def fake_describe(
        paths: Any, *, settings: Any = None, no_unload: bool = False, context: str = ""
    ) -> list[str]:
        seen.append([Path(p) for p in paths])
        contexts.append(context)
        # One blank hint: it must be omitted, keeping Bloque 7-shaped segments.
        return ["young boy in the rain", "", "faceless shadow specter", ""]

    monkeypatch.setattr(vision, "describe_frames", fake_describe)

    segments = v2v.segment_source_video(project, settings=make_settings())

    assert len(seen) == 1
    assert [p.name for p in seen[0]] == [
        "frame_01.png",
        "frame_02.png",
        "frame_03.png",
        "frame_04.png",
    ]
    assert segments[0]["visual_hint"] == "young boy in the rain"
    assert "visual_hint" not in segments[1]
    assert segments[2]["visual_hint"] == "faceless shadow specter"
    assert "visual_hint" not in segments[3]
    # No vision_context passed: the continuity context stays empty.
    assert contexts == [""]
    # Bloque 7 fields are untouched.
    assert segments[0]["source_frame_path"] == "00_source/frame_01.png"
    assert segments[0]["transcript_hint"] == "hola mundo"


def test_segment_source_video_passes_vision_context_to_describe_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``vision_context`` (the episode idea) reaches the VLM pass verbatim so
    the Director's continuity brief conditions every frame description."""
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[2.5, 5.0, 7.5])
    contexts: list[str] = []

    def fake_describe(
        paths: Any, *, settings: Any = None, no_unload: bool = False, context: str = ""
    ) -> list[str]:
        contexts.append(context)
        return ["hint"] * len(list(paths))

    monkeypatch.setattr(vision, "describe_frames", fake_describe)

    v2v.segment_source_video(
        project, settings=make_settings(), vision_context="Gon vs Pitou in the rain"
    )

    assert contexts == ["Gon vs Pitou in the rain"]


def test_segment_source_video_describe_visuals_false_skips_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[2.5, 5.0, 7.5])

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("describe_visuals=False must not run the VLM pass")

    monkeypatch.setattr(vision, "describe_frames", _boom)

    segments = v2v.segment_source_video(project, describe_visuals=False)

    assert len(segments) == 4
    assert all("visual_hint" not in segment for segment in segments)


# ---------------------------------------------------------------------------
# Bloque 8: v2v Director prompt injection + mechanical stamping
# ---------------------------------------------------------------------------

_GROUND_TRUTH_RULE = (
    "The `visual_hint` is ground truth observed directly from the actual frame "
    "pixels. NEVER contradict it from anime wiki memory: if `visual_hint` says "
    "a character is a child, keep them a child; if it says feminine, keep them "
    "feminine; if it says a faceless pitch-black shadow silhouette with glowing "
    "white eyes and NO visible human face, write `image_prompt` as a faceless "
    "shadow specter with NO human facial features."
)


def _v2v_segments_with_hints() -> list[dict[str, Any]]:
    # Six 2.5 s segments (15.0 s total, inside the 15-95 s manifest window and
    # the per-scene [1.2, 6.0] s bound). Segments 1-2 carry VLM hints (a child
    # and a faceless specter); 3-6 are blank to prove blanks stay omitted.
    def seg(index: int, visual_hint: str | None) -> dict[str, Any]:
        segment: dict[str, Any] = {
            "index": index,
            "duration_sec": 2.5,
            "source_clip_path": f"00_source/seg_{index:02d}.mp4",
            "source_frame_path": f"00_source/frame_{index:02d}.png",
            "transcript_hint": "(no speech detected)",
        }
        if visual_hint is not None:
            segment["visual_hint"] = visual_hint
        return segment

    return [
        seg(1, "A small child with spiky black hair, clearly a young boy."),
        seg(
            2,
            "Faceless pitch-black shadow silhouette with glowing white eyes, "
            "NO visible human face.",
        ),
        seg(3, None),
        seg(4, None),
        seg(5, None),
        seg(6, None),
    ]


def _v2v_payload(scene_count: int) -> dict[str, Any]:
    scenes = []
    for index in range(1, scene_count + 1):
        scenes.append(
            {
                "narration_text": "",
                "subtitle_text": None,
                "image_prompt": (
                    "Photorealistic 35mm live-action frame, gritty chiaroscuro "
                    "lighting, detailed skin texture, dark fantasy film still"
                ),
                "negative_prompt": "cartoon, anime, watermark",
                "motion_prompt": "slow push-in over the source composition",
                "camera_movement": "push_in",
                "sfx_cue": "wind, distant debris",
                # The LLM invents a hint; the stamp must override it.
                "visual_hint": "The LLM invented an adult warrior with cat ears",
            }
        )
    return {
        "project_id": "gon_v2v",
        "title": "Gon v2v",
        "language": "ja",
        "subtitle_language": "es",
        "target_duration_sec": scene_count * 2.5,
        "hook_text_overlay": "El dolor despierta",
        "caption": "Reel de prueba Bloque 8.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Lo harías?",
        "characters": ["Gon"],
        "scenes": scenes,
    }


def test_v2v_prompt_injects_visual_hints_and_ground_truth_rule() -> None:
    segments = _v2v_segments_with_hints()
    client = _FakeOpenAIClient([json.dumps(_v2v_payload(6))])
    manifest = director.generate_v2v_manifest(
        "Gon vs Pitou",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
        subtitle_language="es",
    )
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    # Every non-blank hint reaches the prompt verbatim...
    assert (
        'visual_hint (observed from the frame): "A small child with spiky black hair, '
        'clearly a young boy."'
    ) in user_prompt
    assert "faceless pitch-black shadow silhouette with glowing white eyes" in user_prompt
    # ...together with the exact ground-truth rule.
    assert _GROUND_TRUTH_RULE in user_prompt
    # Mechanical stamping: the LLM-invented hint is overridden per scene.
    assert manifest.scenes[0].visual_hint == segments[0]["visual_hint"]
    assert manifest.scenes[1].visual_hint == segments[1]["visual_hint"]
    assert "invented" not in (manifest.scenes[0].visual_hint or "")
    # Segments without a hint stamp None (the LLM invention never leaks).
    assert manifest.scenes[2].visual_hint is None


def test_v2v_prompt_injects_aura_and_real_glowing_eye_rules() -> None:
    segments = _v2v_segments_with_hints()
    client = _FakeOpenAIClient([json.dumps(_v2v_payload(6))])
    director.generate_v2v_manifest(
        "Gon vs Pitou",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
        subtitle_language="es",
    )
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    # Cartoon doll eyes are banned; confirmed glowing eyes get the flare wording.
    assert "flat opaque milky-white oval eye-lights" in user_prompt
    assert (
        "piercing blinding white light flares blazing inside deep shadowed eye sockets"
        in user_prompt
    )
    # Torso-only / no-face hints forbid inventing eyes or a face.
    assert "FORBIDDEN to invent eyes or a face" in user_prompt


def test_v2v_prompt_without_visual_hints_omits_rule() -> None:
    segments = [
        {key: value for key, value in segment.items() if key != "visual_hint"}
        for segment in _v2v_segments_with_hints()
    ]
    client = _FakeOpenAIClient([json.dumps(_v2v_payload(6))])
    manifest = director.generate_v2v_manifest(
        "Gon vs Pitou",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
    )
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "ground truth" not in user_prompt
    assert "visual_hint (observed from the frame)" not in user_prompt
    # Scenes validate with visual_hint=None (Bloque 7 shape preserved).
    assert all(scene.visual_hint is None for scene in manifest.scenes)


# ---------------------------------------------------------------------------
# Bloque 8: CLI (--no-vision) and MCP (no_vision)
# ---------------------------------------------------------------------------


def test_cli_from_video_help_lists_no_vision() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(cli.app, ["from-video", "--help"])
    assert result.exit_code == 0
    assert "--no-vision" in result.output


def _cli_v2v_mocks(
    monkeypatch: pytest.MonkeyPatch, projects: Path, seen: list[dict[str, Any]]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(
        cli,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: (
            project_dir / "00_source" / "source.mp4"
        ),
    )

    def fake_segment(project_dir: Path, **kwargs: Any) -> list[dict[str, Any]]:
        seen.append(kwargs)
        return _v2v_segments_with_hints()

    monkeypatch.setattr(cli, "segment_source_video", fake_segment)
    monkeypatch.setattr(
        cli, "generate_v2v_manifest", lambda *args, **kwargs: _v2v_manifest_stub()
    )


def _v2v_manifest_stub() -> ProjectManifest:
    # A valid, fully-stamped manifest (the mocked generate_v2v_manifest return
    # value): _v2v_payload produces LLM-shaped scenes, so stamp the mechanical
    # fields the Director would add (scene_id, duration_sec, source paths).
    data = _v2v_payload(6)
    data["project_id"] = "gon_vs_pitou_stub"
    data["v2v_mode"] = True
    data["source_video_path"] = "00_source/source.mp4"
    for index, scene in enumerate(data["scenes"], start=1):
        scene["scene_id"] = index
        scene["duration_sec"] = 2.5
        scene["source_clip_path"] = f"00_source/seg_{index:02d}.mp4"
        scene["source_frame_path"] = f"00_source/frame_{index:02d}.png"
    return ProjectManifest.model_validate(data)


def test_cli_from_video_passes_describe_visuals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    seen: list[dict[str, Any]] = []
    _cli_v2v_mocks(monkeypatch, projects, seen)
    runner = CliRunner()

    default_run = runner.invoke(
        cli.app, ["from-video", "/videos/source.mp4", "--idea", "Pain returns"]
    )
    assert default_run.exit_code == 0, default_run.output
    assert seen[-1]["describe_visuals"] is True

    no_vision_run = runner.invoke(
        cli.app,
        ["from-video", "/videos/source.mp4", "--idea", "Naruto defends", "--no-vision"],
    )
    assert no_vision_run.exit_code == 0, no_vision_run.output
    assert seen[-1]["describe_visuals"] is False


def test_mcp_create_from_video_no_vision_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    seen: list[dict[str, Any]] = []

    def fake_segment(project_dir: Path, **kwargs: Any) -> list[dict[str, Any]]:
        seen.append(kwargs)
        return _v2v_segments_with_hints()

    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(
        mcp_server,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: (
            project_dir / "00_source" / "source.mp4"
        ),
    )
    monkeypatch.setattr(mcp_server, "segment_source_video", fake_segment)
    monkeypatch.setattr(
        mcp_server, "generate_v2v_manifest", lambda *args, **kwargs: _v2v_manifest_stub()
    )

    mcp_server.create_from_video("/videos/source.mp4", "Pain returns", no_vision=True)
    assert seen[-1]["describe_visuals"] is False

    mcp_server.create_from_video("/videos/source.mp4", "Naruto defends")
    assert seen[-1]["describe_visuals"] is True


# ---------------------------------------------------------------------------
# Vision continuity: _frame_context wording + previous-hint chaining
# ---------------------------------------------------------------------------


def test_frame_context_wording() -> None:
    only_context = vision._frame_context("Gon vs Pitou in the rain", "")
    assert only_context == (
        "Episode context (for character/room continuity only — describe "
        "ONLY what is literally visible in THIS frame): Gon vs Pitou in the rain"
    )

    only_prev = vision._frame_context("", "A young man with orange hair")
    assert only_prev == (
        "Previous shot context (for character/room continuity only — "
        "describe ONLY what is literally visible in THIS frame): "
        "A young man with orange hair"
    )

    both = vision._frame_context("idea", "prev")
    assert both.startswith("Episode context")
    assert "\n\nPrevious shot context" in both
    assert both.endswith(": prev")

    assert vision._frame_context("", "") == ""


def test_describe_frames_chains_previous_hint_from_same_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each frame after the first receives the PREVIOUS frame's description
    # from the SAME describe_frames pass, under the continuity-only wording.
    frames = [tmp_path / f"frame_{index:02d}.png" for index in range(1, 4)]
    for frame in frames:
        frame.write_bytes(png_bytes())
    settings = make_settings(vision_device="cpu")
    model = _FakeModel()
    processor = _FakeProcessor("A small child with spiky black hair stands in the rain.")

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cpu vision must not run the VRAM handshake")

    monkeypatch.setattr(vision, "unload_strata", _boom)
    monkeypatch.setattr(vision, "free_comfyui", _boom)

    hints = vision.describe_frames(
        frames,
        settings=settings,
        model=model,
        processor=processor,
        context="Gon vs Pitou in the rain",
    )
    assert hints == ["A small child with spiky black hair stands in the rain."] * 3

    texts = [call[0][0]["content"][1]["text"] for call in processor.chat_calls]
    assert len(texts) == 3
    # First frame: episode context only.
    assert "Episode context (for character/room continuity only" in texts[0]
    assert "Previous shot context" not in texts[0]
    # Later frames: episode context + the previous frame's hint.
    for text in texts[1:]:
        assert "Episode context (for character/room continuity only" in text
        assert (
            "Previous shot context (for character/room continuity only — "
            "describe ONLY what is literally visible in THIS frame): "
            "A small child with spiky black hair stands in the rain."
        ) in text