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

from studio import cli, comfy, director, v2v, vision
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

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

    # Deterministic frame winners: every segment's kept frame sits at 40% of
    # the segment, so the source timestamps are start + 0.4 * length.
    def fake_export_frame(video: Path, dest: Path, length: float) -> float:
        dest.write_bytes(b"frame")
        return 0.4

    monkeypatch.setattr(v2v, "_export_frame", fake_export_frame)

    timestamps: list[float] = []
    temp_dirs: list[Path] = []

    def fake_full_frames(
        source: Path,
        ts: list[float],
        dest_dir: Path,
        *,
        fallback_paths: list[Path] | None = None,
    ) -> list[Path]:
        timestamps.extend(ts)
        temp_dirs.append(dest_dir)
        return [dest_dir / f"full_{index:02d}.png" for index in range(len(ts))]

    monkeypatch.setattr(v2v, "_export_full_frames_for_vlm", fake_full_frames)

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
    # The VLM sees the UNCROPPED full-aspect frames, never the 9:16 crops on
    # disk (gon_vs_pitou_v4: the crops hid Kite's head and Adult Gon's body).
    assert [p.name for p in seen[0]] == [
        "full_00.png",
        "full_01.png",
        "full_02.png",
        "full_03.png",
    ]
    # Each full frame is the winning moment's SOURCE timestamp: the four
    # segments are (0,2.5),(2.5,5),(5,7.5),(7.5,10) at the 0.4 ratio.
    assert timestamps == [1.0, 3.5, 6.0, 8.5]
    # The cropped frames Qwen Edit consumes stay on disk, untouched.
    assert [
        (project / "00_source" / f"frame_{i:02d}.png").read_bytes()
        for i in range(1, 5)
    ] == [b"frame"] * 4
    # The temporary full-frame directory is deleted once describe_frames ends.
    assert temp_dirs and not temp_dirs[0].exists()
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
    monkeypatch.setattr(
        v2v,
        "_export_full_frames_for_vlm",
        lambda source, ts, dest_dir, *, fallback_paths=None: [
            Path(dest_dir) / f"full_{index:02d}.png" for index in range(len(ts))
        ],
    )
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
# Bloque B: forensic multi-frame world-state extraction
# ---------------------------------------------------------------------------


_VERDICT_JSON = json.dumps(
    {
        "environment_zone": "ruined rooftop, night rain",
        "characters": [
            {
                "name": "Levi",
                "location": "roof ridge",
                "altitude": "grounded",
                "form": "human",
                "weapon": "",
                "on_screen": True,
                "facing": "camera left",
            }
        ],
        "allies": [["Levi"]],
        "opponents": [],
        "transition_delta": "",
    }
)


def test_describe_segment_forensics_parses_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One VLM call per group over the THREE frames, with the forensic
    prompt capped at RECONCILE_MAX_NEW_TOKENS; the strict-JSON verdict is
    parsed into one dict per group, in order."""
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    calls: list[dict[str, Any]] = []

    def fake_generate(
        model: Any,
        processor: Any,
        image_paths: Any,
        prompt_text_block: str,
        *,
        max_new_tokens: int = 256,
    ) -> str:
        calls.append(
            {
                "n_images": len(list(image_paths)),
                "prompt": prompt_text_block,
                "max_new_tokens": max_new_tokens,
            }
        )
        return _VERDICT_JSON

    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)

    hints = vision.describe_segment_forensics(
        [[frame, frame, frame]],
        settings=make_settings(vision_device="cpu"),
    )

    assert len(calls) == 1
    assert calls[0]["n_images"] == 3
    assert calls[0]["prompt"] == vision.FORENSIC_PROMPT
    assert calls[0]["max_new_tokens"] == vision.RECONCILE_MAX_NEW_TOKENS
    assert hints == [json.loads(_VERDICT_JSON)]


def test_describe_segment_forensics_fails_open_per_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unparseable verdict or a per-group generation error yields {}
    for THAT group only; an empty group never reaches generation; the
    forensic pass must never abort segmentation."""
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    generated: list[int] = []

    def fake_generate(
        model: Any,
        processor: Any,
        image_paths: Any,
        prompt_text_block: str,
        *,
        max_new_tokens: int = 256,
    ) -> str:
        n = len(list(image_paths))
        generated.append(n)
        if n == 1:
            raise RuntimeError("CUDA hiccup on a corrupt frame")
        return "I cannot answer that. (no JSON here)"

    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)

    hints = vision.describe_segment_forensics(
        [[frame, frame, frame], [frame], []],
        settings=make_settings(vision_device="cpu"),
    )

    # Garbage verdict -> {}, generation error -> {}, empty group -> {}
    # (and the empty group never reached the VLM).
    assert hints == [{}, {}, {}]
    assert generated == [3, 1]


def test_describe_segment_forensics_disabled_returns_blanks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VISION_ENABLED=false: no handshake, no model load, one {} per group."""
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("disabled vision must not touch the GPU stack")

    original_load = vision._load_vlm
    vision._load_vlm = _boom  # type: ignore[assignment]
    try:
        hints = vision.describe_segment_forensics(
            [[frame, frame, frame]],
            settings=make_settings(vision_enabled=False, vision_device="cuda:0"),
        )
    finally:
        vision._load_vlm = original_load  # type: ignore[assignment]
    assert hints == [{}]


def test_describe_segment_forensics_cuda_handshake_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same VRAM discipline as describe_frames: Strata unloaded first, then
    ComfyUI freed, model loaded from settings, VRAM released in finally."""
    frame = tmp_path / "frame_01.png"
    frame.write_bytes(png_bytes())
    settings = make_settings(vision_model="test/vlm", vision_device="cuda:0")

    calls: list[str] = []
    model = _FakeModel()
    processor = _FakeProcessor(_VERDICT_JSON)

    def fake_unload(*, settings: Any) -> bool:
        calls.append("unload_strata")
        return True

    def fake_free(*, settings: Any) -> bool:
        calls.append("free_comfyui")
        return True

    def fake_load(model_id: str, device: str) -> tuple[Any, Any]:
        calls.append(f"load:{model_id}")
        return model, processor

    cache_calls: list[int] = []
    monkeypatch.setattr(vision, "unload_strata", fake_unload)
    monkeypatch.setattr(vision, "free_comfyui", fake_free)
    monkeypatch.setattr(vision, "_load_vlm", fake_load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    hints = vision.describe_segment_forensics(
        [[frame, frame, frame]], settings=settings
    )

    assert hints == [json.loads(_VERDICT_JSON)]
    assert calls[:2] == ["unload_strata", "free_comfyui"]
    assert "load:test/vlm" in calls
    # The generation carries the forensic prompt's JSON cap.
    assert model.generate_calls[0]["max_new_tokens"] == vision.RECONCILE_MAX_NEW_TOKENS
    assert cache_calls == [1]  # VRAM released after the pass


def _forensic_segment_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[list[float]], list[list[Path]]]:
    """Segmentation + full-frame export mocks for the forensic pass:
    records every _export_full_frames_for_vlm timestamp batch (call order:
    Bloque 8 description pass first, forensic pass second)."""
    timestamps_batches: list[list[float]] = []
    temp_dirs: list[Path] = []

    def fake_export_frame(video: Path, dest: Path, length: float) -> float:
        dest.write_bytes(b"frame")
        return 0.4

    monkeypatch.setattr(v2v, "_export_frame", fake_export_frame)

    def fake_full_frames(
        source: Path,
        ts: list[float],
        dest_dir: Path,
        *,
        fallback_paths: list[Path] | None = None,
    ) -> list[Path]:
        timestamps_batches.append(list(ts))
        temp_dirs.append(dest_dir)
        return [dest_dir / f"full_{index:02d}.png" for index in range(len(ts))]

    monkeypatch.setattr(v2v, "_export_full_frames_for_vlm", fake_full_frames)
    return timestamps_batches, temp_dirs


def test_segment_source_video_forensic_vision_attaches_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """forensic_vision=True: THREE uncropped frames per segment at 15%/50%/
    85% of the segment's OWN duration, ONE describe_segment_forensics load
    for ALL groups; the strict-JSON verdict attaches as forensic_hint and
    enriches visual_hint (blank verdicts stay omitted)."""
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[2.5, 5.0, 7.5])
    timestamps_batches, _temp_dirs = _forensic_segment_mocks(monkeypatch)

    # Bloque 8 description pass stays: segment 1 gets a visual_hint the
    # forensic facts are APPENDED to; segments 2-4 stay blank.
    monkeypatch.setattr(
        vision,
        "describe_frames",
        lambda paths, **kwargs: ["young boy in the rain", "", "", ""],
    )

    groups_seen: list[list[list[Path]]] = []
    verdicts: list[dict[str, Any]] = [
        json.loads(_VERDICT_JSON),
        {},  # blank verdict: the segment stays forensic-free
        {"environment_zone": "rooftop"},
        {},
    ]

    def fake_forensics(
        frame_groups: Any, *, settings: Any = None, no_unload: bool = False
    ) -> list[dict[str, Any]]:
        groups_seen.append([[Path(p) for p in group] for group in frame_groups])
        return verdicts

    monkeypatch.setattr(vision, "describe_segment_forensics", fake_forensics)

    segments = v2v.segment_source_video(
        project, settings=make_settings(), forensic_vision=True
    )

    assert len(segments) == 4
    # ONE VLM load for ALL groups: three frames per segment, in order.
    assert len(groups_seen) == 1
    assert len(groups_seen[0]) == 4
    assert all(len(group) == 3 for group in groups_seen[0])
    # Two export batches: the Bloque 8 winning frames (0.4 ratio) first,
    # then the forensic 15%/50%/85% timestamps of each segment's OWN span.
    assert len(timestamps_batches) == 2
    assert timestamps_batches[0] == pytest.approx([1.0, 3.5, 6.0, 8.5])
    assert timestamps_batches[1] == pytest.approx(
        [
            0.375, 1.25, 2.125,  # seg 1: (0, 2.5)
            2.875, 3.75, 4.625,  # seg 2: (2.5, 5)
            5.375, 6.25, 7.125,  # seg 3: (5, 7.5)
            7.875, 8.75, 9.625,  # seg 4: (7.5, 10)
        ]
    )
    # Verdict 1: forensic_hint attached, visual_hint ENRICHED (base kept).
    assert segments[0]["forensic_hint"] == json.loads(_VERDICT_JSON)
    assert segments[0]["visual_hint"].startswith("young boy in the rain")
    assert "Forensic world state:" in segments[0]["visual_hint"]
    assert "roof ridge" in segments[0]["visual_hint"]
    # Verdict 2 (blank): no forensic_hint, no enrichment.
    assert "forensic_hint" not in segments[1]
    assert "visual_hint" not in segments[1]
    # Verdict 3: no Bloque 8 base, so the forensic summary stands alone.
    assert segments[2]["forensic_hint"] == {"environment_zone": "rooftop"}
    assert segments[2]["visual_hint"] == "Forensic world state: rooftop"
    # Verdict 4 (blank): untouched Bloque 7 shape.
    assert "forensic_hint" not in segments[3]
    assert "visual_hint" not in segments[3]


def test_segment_source_video_forensic_vision_fails_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed forensic frame export leaves every segment Bloque-7-shaped:
    no forensic_hint, no enrichment, no abort (describe_visuals=False keeps
    the forensic pass as the only VLM consumer)."""
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[5.0])

    def fake_export_frame(video: Path, dest: Path, length: float) -> float:
        dest.write_bytes(b"frame")
        return 0.4

    monkeypatch.setattr(v2v, "_export_frame", fake_export_frame)

    def boom(
        source: Path,
        ts: list[float],
        dest_dir: Path,
        *,
        fallback_paths: list[Path] | None = None,
    ) -> list[Path]:
        raise RuntimeError("ffmpeg frame export failed: invalid data")

    monkeypatch.setattr(v2v, "_export_full_frames_for_vlm", boom)

    def _boom_forensics(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the forensic VLM must not run after a failed export")

    monkeypatch.setattr(vision, "describe_segment_forensics", _boom_forensics)

    segments = v2v.segment_source_video(
        project, describe_visuals=False, forensic_vision=True
    )

    assert len(segments) == 2
    assert all("forensic_hint" not in segment for segment in segments)
    assert all("visual_hint" not in segment for segment in segments)


def test_segment_source_video_forensic_vision_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """forensic_vision defaults to False: the forensic pass never runs and
    segments keep the exact Bloque 7/8 shape."""
    project = _make_project(tmp_path)
    _segmentation_mocks(monkeypatch, cuts=[5.0])
    _forensic_segment_mocks(monkeypatch)

    def _boom_forensics(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("forensic_vision=False must not run the pass")

    monkeypatch.setattr(vision, "describe_segment_forensics", _boom_forensics)
    monkeypatch.setattr(
        vision, "describe_frames", lambda paths, **kwargs: ["hint"] * 2
    )

    segments = v2v.segment_source_video(project, settings=make_settings())

    assert len(segments) == 2
    assert all("forensic_hint" not in segment for segment in segments)
    assert segments[0]["visual_hint"] == "hint"


def test_forensic_hint_summary_is_deterministic() -> None:
    """_forensic_hint_summary folds the verdict into one stable line: zone
    first, then one parenthesised fact bundle per character; unknown/empty
    tokens are dropped and off-screen characters are called out."""
    summary = v2v._forensic_hint_summary(
        {
            "environment_zone": "ruined rooftop, night rain",
            "characters": [
                {
                    "name": "Levi",
                    "location": "roof ridge",
                    "altitude": "grounded",
                    "form": "",
                    "weapon": "",
                    "on_screen": True,
                    "facing": "camera left",
                },
                {
                    "name": "Kite",
                    "location": "unknown",
                    "altitude": "unknown",
                    "form": "shadow specter",
                    "weapon": "axe",
                    "on_screen": False,
                    "facing": "",
                },
                {"name": ""},  # nameless entry: dropped
                "not-a-dict",  # malformed entry: dropped
            ],
            "allies": [["Levi"]],
            "opponents": [],
            "transition_delta": "rain intensified",
        }
    )
    assert summary == (
        "ruined rooftop, night rain; "
        "Levi (location=roof ridge, altitude=grounded, facing=camera left); "
        "Kite (form=shadow specter, weapon=axe, off-screen)"
    )
    # Same dict -> same line (order-stable).
    assert v2v._forensic_hint_summary(
        {
            "environment_zone": "ruined rooftop, night rain",
            "characters": [
                {
                    "name": "Levi",
                    "location": "roof ridge",
                    "altitude": "grounded",
                    "form": "",
                    "weapon": "",
                    "on_screen": True,
                    "facing": "camera left",
                },
                {
                    "name": "Kite",
                    "location": "unknown",
                    "altitude": "unknown",
                    "form": "shadow specter",
                    "weapon": "axe",
                    "on_screen": False,
                    "facing": "",
                },
            ],
        }
    ) == summary
    # An empty verdict folds to nothing.
    assert v2v._forensic_hint_summary({}) == ""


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
    # Bloque B: the forensic world-state pass is an explicit opt-in flag.
    assert "--forensic-vision" in result.output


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

    forensic_run = runner.invoke(
        cli.app,
        [
            "from-video",
            "/videos/source.mp4",
            "--idea",
            "Pain returns again",
            "--forensic-vision",
        ],
    )
    assert forensic_run.exit_code == 0, forensic_run.output
    assert seen[-1]["forensic_vision"] is True

    # --no-vision skips EVERY VLM pass, forensic included.
    both_run = runner.invoke(
        cli.app,
        [
            "from-video",
            "/videos/source.mp4",
            "--idea",
            "Pain returns thrice",
            "--no-vision",
            "--forensic-vision",
        ],
    )
    assert both_run.exit_code == 0, both_run.output
    assert seen[-1]["forensic_vision"] is False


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

    # Bloque B: the forensic world-state pass is an explicit opt-in.
    mcp_server.create_from_video(
        "/videos/source.mp4", "Pain returns again", forensic_vision=True
    )
    assert seen[-1]["forensic_vision"] is True

    # no_vision=True skips EVERY VLM pass, forensic included.
    mcp_server.create_from_video(
        "/videos/source.mp4",
        "Pain returns thrice",
        no_vision=True,
        forensic_vision=True,
    )
    assert seen[-1]["forensic_vision"] is False


# ---------------------------------------------------------------------------
# Vision continuity: _frame_context wording + previous-hint chaining
# ---------------------------------------------------------------------------


def test_frame_context_never_injects_the_episode_idea() -> None:
    # The free-form idea text contaminated the descriptions (the VLM echoed
    # invented bodies, poses and objects instead of the actual pixels), so
    # `context` is kept for back-compat and deliberately NEVER injected.
    # Only the previous frame's hint survives, under hard guard wording.
    assert vision._frame_context("Gon vs Pitou in the rain", "") == ""

    only_prev = vision._frame_context("", "A young man with orange hair")
    assert only_prev == (
        "Previous shot context (for character identity continuity ONLY — "
        "describe ONLY what is literally visible in THIS frame; NEVER copy "
        "bodies, poses, or objects from the previous shot): "
        "A young man with orange hair"
    )

    both = vision._frame_context("Gon vs Pitou", "prev")
    assert "Gon vs Pitou" not in both
    assert both.startswith("Previous shot context")
    assert both.endswith(": prev")

    assert vision._frame_context("", "") == ""


def test_describe_frames_chains_previous_hint_from_same_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each frame after the first receives the PREVIOUS frame's description
    # from the SAME describe_frames pass, under the identity-continuity
    # guard wording. The episode idea never reaches any frame's prompt.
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
    # First frame: no continuity block at all (and never the episode idea).
    assert "Previous shot context" not in texts[0]
    assert "Episode context" not in texts[0]
    assert "Gon vs Pitou" not in texts[0]
    # Later frames: the previous hint under the hard guard wording.
    for text in texts[1:]:
        assert "Gon vs Pitou" not in text
        assert (
            "Previous shot context (for character identity continuity ONLY — "
            "describe ONLY what is literally visible in THIS frame; NEVER copy "
            "bodies, poses, or objects from the previous shot): "
            "A small child with spiky black hair stands in the rain."
        ) in text


# ---------------------------------------------------------------------------
# Auto-QA: keyframe audit (vision.audit_keyframes) + smart retry (comfy)
# ---------------------------------------------------------------------------


def _qa_scene(scene_id: int, **overrides: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "scene_id": scene_id,
        "duration_sec": 4.0,
        "narration_text": "",
        "image_prompt": "Photorealistic 35mm live-action frame, dark fantasy film still",
        "motion_prompt": "slow push-in over the composition",
        "camera_movement": "static",
        "sfx_cue": "wind, distant debris",
        "character_refs": [],
        "image_status": "rendered",
        "seed": 777,
    }
    scene.update(overrides)
    return scene


def _qa_manifest(scenes: list[dict[str, Any]]) -> ProjectManifest:
    return ProjectManifest.model_validate(
        {
            "project_id": "qa_stub",
            "title": "QA stub episode",
            "target_duration_sec": len(scenes) * 4.0,
            "hook_text_overlay": "The darkness answers",
            "caption": "Auto-QA unit test reel.",
            "hashtags": ["darkfantasy", "aigc", "animeedit", "cinematic"],
            "music_mood": "slow dark orchestral, royalty-free",
            "cta_comment_question": "Lo harías?",
            "characters": [],
            "scenes": scenes,
        }
    )


class _QueueProcessor(_FakeProcessor):
    """Processor whose batch_decode returns one queued verdict per chat call."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses[0])
        self.responses = responses

    def batch_decode(self, sequences: Any, *, skip_special_tokens: bool) -> list[str]:
        index = len(self.chat_calls) - 1
        return [self.responses[min(index, len(self.responses) - 1)]]


def test_parse_audit_response_variants() -> None:
    ok = vision._parse_audit_response('{"pass": true, "defect": "none", "reason": "clean frame"}')
    assert ok == {"pass": True, "defect": "none", "reason": "clean frame"}

    wrapped = vision._parse_audit_response(
        'Sure, here is the verdict:\n{"pass": false, "defect": "stray_person", '
        '"reason": "a child appears"}\nHope that helps!'
    )
    assert wrapped == {"pass": False, "defect": "stray_person", "reason": "a child appears"}

    # pass=true with a named defect is contradictory: the defect collapses.
    forced = vision._parse_audit_response('{"pass": true, "defect": "extra_person", "reason": "x"}')
    assert forced["defect"] == "none"

    # Unknown defect names normalize to none (the verdict itself stands).
    unknown = vision._parse_audit_response('{"pass": false, "defect": "wat", "reason": "x"}')
    assert unknown["defect"] == "none"
    assert unknown["pass"] is False

    # Unparseable garbage FAILS OPEN: auto-QA never re-renders on a parser
    # hiccup, and a false negative costs at most one keyframe.
    garbage = vision._parse_audit_response("I cannot see any JSON here")
    assert garbage["pass"] is True
    assert garbage["defect"] == "none"
    assert "fail-open" in garbage["reason"]


def test_audit_scene_context_reports_mechanical_facts() -> None:
    def scene(**overrides: Any) -> Scene:
        base: dict[str, Any] = {
            "scene_id": 1,
            "duration_sec": 2.0,
            "image_prompt": "Photorealistic 35mm live-action frame, dark fantasy film still",
            "motion_prompt": "slow push-in over the composition",
            "camera_movement": "static",
            "sfx_cue": "wind",
        }
        base.update(overrides)
        return Scene(**base)

    assert "ZERO people are allowed" in vision._audit_scene_context(scene(), ("faceless",))
    assert "EXACTLY ONE person is allowed" in vision._audit_scene_context(
        scene(character_refs=["gon"]), ("faceless",)
    )
    assert "3 people are allowed" in vision._audit_scene_context(
        scene(character_refs=["a", "b", "c"]), ("faceless",)
    )
    assert "faceless/dark-silhouette shot" in vision._audit_scene_context(
        scene(image_prompt="faceless dark aura, no head visible, photorealistic film still"),
        ("faceless",),
    )
    assert "Source-frame ground truth: 1 person visible" in vision._audit_scene_context(
        scene(character_refs=["gon"], visual_hint="1 person visible"), ("faceless",)
    )


def test_audit_scene_context_faceless_exemption_reads_hint_and_metadata() -> None:
    """scene_08 sabotage chain: its image_prompt carried NO faceless marker
    while its Bloque 8 visual_hint said "faceless", so the doll-eyes exemption
    never fired and auto-QA rewrote the intended light flares. The exemption
    must read the hint AND the shot metadata (has_clear_face / shot_type)."""
    def scene(**overrides: Any) -> Scene:
        base: dict[str, Any] = {
            "scene_id": 1,
            "duration_sec": 2.0,
            "image_prompt": "Photorealistic 35mm live-action frame, dark fantasy film still",
            "motion_prompt": "slow push-in over the composition",
            "camera_movement": "static",
            "sfx_cue": "wind",
        }
        base.update(overrides)
        return Scene(**base)

    # The visual_hint carries the marker even though image_prompt does not.
    assert "faceless/dark-silhouette shot" in vision._audit_scene_context(
        scene(
            character_refs=["gon"],
            visual_hint="1 person visible: faceless shadow specter, no visible face",
        ),
        ("faceless",),
    )
    # Explicit metadata: has_clear_face=False or a faceless shot_type.
    assert "faceless/dark-silhouette shot" in vision._audit_scene_context(
        scene(character_refs=["gon"], has_clear_face=False), ("faceless",)
    )
    for shot_type in ("silhouette", "back_view"):
        assert "faceless/dark-silhouette shot" in vision._audit_scene_context(
            scene(character_refs=["gon"], shot_type=shot_type), ("faceless",)
        )
    # A frontal face shot (or a face_portrait) keeps the exemption OFF.
    frontal = vision._audit_scene_context(
        scene(
            character_refs=["gon"],
            visual_hint="1 person visible: close-up of a young man's face with amber eyes",
            shot_type="face_portrait",
            has_clear_face=True,
        ),
        ("faceless",),
    )
    assert "faceless/dark-silhouette shot" not in frontal


def test_audit_keyframes_marks_failures_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One VLM load audits every existing keyframe; failed scenes flip to
    # needs_redo and the manifest is persisted. Scenes without a keyframe on
    # disk are skipped.
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest(
        [
            _qa_scene(1),
            _qa_scene(2, character_refs=["gon"], visual_hint="1 person visible"),
            _qa_scene(3),  # no keyframe on disk -> skipped
            _qa_scene(4, character_refs=["gon", "pitou"]),
        ]
    )
    for scene_id in (1, 2, 4):
        (project / "01_images" / f"scene_{scene_id:02d}.png").write_bytes(png_bytes())
    responses = [
        '{"pass": true, "defect": "none", "reason": "clean frame"}',
        '{"pass": false, "defect": "extra_person", "reason": "extra body on the floor"}',
        '{"pass": true, "defect": "none", "reason": "clean frame"}',
    ]
    processor = _QueueProcessor(responses)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cpu vision must not run the VRAM handshake")

    monkeypatch.setattr(vision, "unload_strata", _boom)
    monkeypatch.setattr(vision, "free_comfyui", _boom)

    results = vision.audit_keyframes(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        model=_FakeModel(),
        processor=processor,
    )

    assert [verdict["scene_id"] for verdict in results] == [1, 2, 4]
    assert results[1]["pass"] is False
    assert results[1]["defect"] == "extra_person"
    # Only the failed scene flips; the manifest is persisted with the marking.
    assert manifest.scenes[1].image_status == "needs_redo"
    assert manifest.scenes[0].image_status == "rendered"
    persisted = json.loads((project / "manifest.json").read_text())
    assert persisted["scenes"][1]["image_status"] == "needs_redo"
    # One VLM load -> exactly one call per existing keyframe (scene 3 skipped).
    assert len(processor.chat_calls) == 3
    # The prompt carries the strict QC instructions + the mechanical brief.
    first_text = processor.chat_calls[0][0][0]["content"][1]["text"]
    assert vision.AUDIT_PROMPT in first_text
    assert "ZERO people are allowed" in first_text
    solo_text = processor.chat_calls[1][0][0]["content"][1]["text"]
    assert "EXACTLY ONE person is allowed" in solo_text
    assert "Source-frame ground truth: 1 person visible" in solo_text


def test_audit_keyframes_disabled_and_empty_short_circuits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("short-circuits must not touch the VLM or VRAM")

    monkeypatch.setattr(vision, "_load_vlm", _boom)
    monkeypatch.setattr(vision, "unload_strata", _boom)
    monkeypatch.setattr(vision, "free_comfyui", _boom)

    # Vision disabled: no-op.
    assert (
        vision.audit_keyframes(
            project,
            manifest,
            settings=make_settings(vision_enabled=False),
            model=_FakeModel(),
            processor=_FakeProcessor("x"),
        )
        == []
    )
    # Vision enabled but no keyframes on disk: no-op, nothing persisted.
    assert (
        vision.audit_keyframes(
            project,
            manifest,
            settings=make_settings(vision_device="cpu"),
            model=_FakeModel(),
            processor=_FakeProcessor("x"),
        )
        == []
    )
    assert not (project / "manifest.json").exists()


def test_audit_keyframes_cuda_handshake_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same VRAM discipline as describe_frames: Strata unloaded first, then
    # ComfyUI freed, model loaded once, VRAM released in finally.
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    manifest = _qa_manifest([_qa_scene(1), _qa_scene(2), _qa_scene(3), _qa_scene(4)])
    calls: list[str] = []
    load_args: list[tuple[str, str]] = []
    cache_calls: list[int] = []

    monkeypatch.setattr(
        vision, "unload_strata", lambda **kwargs: calls.append("unload_strata") or True
    )
    monkeypatch.setattr(
        vision, "free_comfyui", lambda **kwargs: calls.append("free_comfyui") or True
    )

    def fake_load(model_id: str, device: str) -> tuple[Any, Any]:
        load_args.append((model_id, device))
        return _FakeModel(), _QueueProcessor(['{"pass": true, "defect": "none", "reason": "ok"}'])

    monkeypatch.setattr(vision, "_load_vlm", fake_load)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    results = vision.audit_keyframes(
        project, manifest, settings=make_settings(vision_model="test/vlm", vision_device="cuda:0")
    )

    assert len(results) == 1
    assert calls == ["unload_strata", "free_comfyui"]  # Strata first, then ComfyUI
    assert load_args == [("test/vlm", "cuda:0")]  # ONE VLM load for the whole audit
    assert cache_calls == [1]  # VRAM handed back in finally


def test_qa_retry_keyframes_applies_targeted_reinforcements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every defect gets its targeted fix ONCE: stray_person clears the cast
    # (pure people-free route, no text), the rest route 100% positive
    # reinforcements through qa_note (image_prompt is never the carrier
    # anymore — the pure-translation v2v prompt never injects it); every
    # failed scene gets a fresh seed and is re-rendered.
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest(
        [
            _qa_scene(1, character_refs=["gon"]),
            _qa_scene(2, character_refs=["gon"]),
            _qa_scene(3, character_refs=["gon"]),
            _qa_scene(4, character_refs=["gon"]),
        ]
    )
    original_prompts = [scene.image_prompt for scene in manifest.scenes]
    audit_results = [
        {"scene_id": 1, "pass": False, "defect": "doll_or_laser_eyes", "reason": "lasers"},
        {"scene_id": 2, "pass": False, "defect": "stray_person", "reason": "a child appears"},
        {"scene_id": 3, "pass": False, "defect": "extra_person", "reason": "extra body"},
        {"scene_id": 4, "pass": False, "defect": "burned_text", "reason": "burned text"},
    ]
    rendered: list[int] = []
    use_refs_by_scene: dict[int, bool] = {}
    qa_note_by_scene: dict[int, str] = {}

    def fake_render(project_dir: Path, scene: Scene, settings: Any, client: Any,
                    landscape: bool = False, v2v_mode: bool = False,
                    use_refs: bool = True,
                    character_profiles: dict[str, str] | None = None,
                    qa_note: str = "",
                    manifest: Any = None) -> tuple[Path, int]:
        rendered.append(scene.scene_id)
        use_refs_by_scene[scene.scene_id] = use_refs
        qa_note_by_scene[scene.scene_id] = qa_note
        dest = project_dir / "01_images" / comfy.scene_asset_filename(scene.scene_id, "png")
        dest.write_bytes(b"png")
        return dest, 4242

    monkeypatch.setattr(comfy, "_render_one_image", fake_render)

    results = comfy.qa_retry_keyframes(
        project, manifest, audit_results=audit_results,
        settings=make_settings(), client=object(),
    )

    assert rendered == [1, 2, 3, 4]  # each failed scene re-rendered exactly once
    # Fix 6b: extra_person (scene 3) re-renders WITHOUT portrait injection
    # (use_refs=False cuts the picture-2/3 bodies); every other defect keeps
    # the refs (stray_person's fix is the mechanical cast clear, not the refs).
    assert use_refs_by_scene == {1: True, 2: True, 3: False, 4: True}
    assert [result.status for result in results] == ["rendered"] * 4
    # image_prompt is NEVER the reinforcement carrier anymore.
    assert [scene.image_prompt for scene in manifest.scenes] == original_prompts
    # doll_or_laser_eyes: positive eye reinforcement via qa_note, cast untouched.
    assert qa_note_by_scene[1] == (
        ", natural normal-sized human eyes catching soft dim ambient light"
    )
    assert manifest.scenes[0].character_refs == ["gon"]
    # stray_person: cast cleared (people-free route), NO text reinforcement.
    assert manifest.scenes[1].character_refs == []
    assert qa_note_by_scene[2] == ""
    # extra_person: solo-subject reinforcement via qa_note.
    assert qa_note_by_scene[3] == (
        ", single solo subject only, completely empty floor and background around them"
    )
    # burned_text: clean-bottom-edge reinforcement via qa_note.
    assert qa_note_by_scene[4] == (
        ", completely clean bottom frame edge with uninterrupted floor surface"
    )
    # The old seed (which reproduced the defect) is gone; statuses persisted.
    assert all(scene.seed is None for scene in manifest.scenes)
    assert all(scene.image_status == "rendered" for scene in manifest.scenes)
    persisted = json.loads((project / "manifest.json").read_text())
    assert all(item["image_status"] == "rendered" for item in persisted["scenes"])


def test_qa_retry_keyframes_skips_doll_eyes_reinforcement_for_faceless_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scene_08: the inspector read the INTENDED white light flares of a
    faceless shadow specter as doll_or_laser_eyes. Routing ", natural
    normal-sized human eyes catching soft dim ambient light" to a faceless
    shot destroys it — the reinforcement is skipped for faceless scenes
    (hint marker or shot metadata), while the scene still gets a fresh seed
    and one re-render. Clear-face scenes keep the reinforcement, and
    face-agnostic defects (extra_person) still reinforce faceless scenes:
    the guard is scoped to the eye reinforcement ONLY."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest(
        [
            _qa_scene(
                1,
                character_refs=["specter"],
                visual_hint="1 person visible: faceless shadow specter, white light flares",
            ),
            _qa_scene(
                2,
                character_refs=["gon"],
                shot_type="silhouette",
            ),
            _qa_scene(3, character_refs=["gon"]),  # control: clear face
            _qa_scene(  # faceless + face-agnostic defect: still reinforced
                4,
                character_refs=["gon"],
                has_clear_face=False,
            ),
        ]
    )
    original_prompts = [scene.image_prompt for scene in manifest.scenes]
    audit_results = [
        {"scene_id": 1, "pass": False, "defect": "doll_or_laser_eyes", "reason": "flares"},
        {"scene_id": 2, "pass": False, "defect": "doll_or_laser_eyes", "reason": "flares"},
        {"scene_id": 3, "pass": False, "defect": "doll_or_laser_eyes", "reason": "lasers"},
        {"scene_id": 4, "pass": False, "defect": "extra_person", "reason": "extra body"},
    ]
    rendered: list[int] = []
    qa_note_by_scene: dict[int, str] = {}

    def fake_render(project_dir: Path, scene: Scene, settings: Any, client: Any,
                    landscape: bool = False, v2v_mode: bool = False,
                    use_refs: bool = True,
                    character_profiles: dict[str, str] | None = None,
                    qa_note: str = "",
                    manifest: Any = None) -> tuple[Path, int]:
        rendered.append(scene.scene_id)
        qa_note_by_scene[scene.scene_id] = qa_note
        dest = project_dir / "01_images" / comfy.scene_asset_filename(scene.scene_id, "png")
        dest.write_bytes(b"png")
        return dest, 4242

    monkeypatch.setattr(comfy, "_render_one_image", fake_render)

    results = comfy.qa_retry_keyframes(
        project, manifest, audit_results=audit_results,
        settings=make_settings(), client=object(),
    )

    assert rendered == [1, 2, 3, 4]  # every failed scene still re-renders once
    assert [result.status for result in results] == ["rendered"] * 4
    # image_prompt is NEVER the reinforcement carrier anymore.
    assert [scene.image_prompt for scene in manifest.scenes] == original_prompts
    # Faceless scenes (visual_hint marker / shot_type silhouette): eye
    # reinforcement SKIPPED (empty qa_note).
    assert qa_note_by_scene[1] == ""
    assert qa_note_by_scene[2] == ""
    # Clear-face control: the eye reinforcement still applies.
    assert qa_note_by_scene[3] == (
        ", natural normal-sized human eyes catching soft dim ambient light"
    )
    # Faceless + face-agnostic defect: the extra_person reinforcement STILL
    # applies (the guard is scoped to doll_or_laser_eyes only).
    assert qa_note_by_scene[4] == (
        ", single solo subject only, completely empty floor and background "
        "around them"
    )
    # Fresh seed + persisted statuses, as in the normal retry path.
    assert all(scene.seed is None for scene in manifest.scenes)
    assert all(scene.image_status == "rendered" for scene in manifest.scenes)
    persisted = json.loads((project / "manifest.json").read_text())
    assert all(item["image_status"] == "rendered" for item in persisted["scenes"])


def test_qa_retry_keyframes_pass_verdicts_are_noop(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    audit_results = [
        {"scene_id": i, "pass": True, "defect": "none", "reason": "clean"}
        for i in range(1, 5)
    ]
    assert (
        comfy.qa_retry_keyframes(
            project, manifest, audit_results=audit_results,
            settings=make_settings(), client=object(),
        )
        == []
    )
    # Nothing re-rendered, nothing persisted.
    assert not (project / "manifest.json").exists()
    assert all(scene.image_status == "rendered" for scene in manifest.scenes)


def test_qa_retry_keyframes_render_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])

    def fake_render(project_dir: Path, scene: Scene, settings: Any, client: Any,
                    landscape: bool = False, v2v_mode: bool = False,
                    use_refs: bool = True,
                    character_profiles: dict[str, str] | None = None,
                    qa_note: str = "",
                    manifest: Any = None) -> tuple[Path, int]:
        raise RuntimeError("ComfyUI exploded")

    monkeypatch.setattr(comfy, "_render_one_image", fake_render)
    audit_results = [
        {"scene_id": 1, "pass": False, "defect": "extra_person", "reason": "extra body"},
    ]
    results = comfy.qa_retry_keyframes(
        project, manifest, audit_results=audit_results,
        settings=make_settings(), client=object(),
    )
    assert len(results) == 1
    assert results[0].status == "failed"
    assert "ComfyUI exploded" in results[0].detail


def test_run_keyframe_qa_chains_audit_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    verdicts = [
        {"scene_id": 1, "pass": True, "defect": "none", "reason": "clean"},
        {"scene_id": 2, "pass": False, "defect": "extra_person", "reason": "extra body"},
        {"scene_id": 3, "pass": True, "defect": "none", "reason": "clean"},
        {"scene_id": 4, "pass": True, "defect": "none", "reason": "clean"},
    ]
    monkeypatch.setattr(vision, "audit_keyframes", lambda *args, **kwargs: verdicts)
    retry_calls: list[list[dict[str, Any]]] = []

    def fake_retry(project_dir: Path, manifest: ProjectManifest, *,
                   audit_results: list[dict[str, Any]], settings: Any = None,
                   client: Any = None) -> list[comfy.SceneRenderResult]:
        retry_calls.append(audit_results)
        return []

    monkeypatch.setattr(comfy, "qa_retry_keyframes", fake_retry)

    got_verdicts, got_retries = comfy.run_keyframe_qa(
        project, manifest, settings=make_settings()
    )
    assert got_verdicts == verdicts
    assert retry_calls == [verdicts]  # failures present: retry ran once
    assert got_retries == []

    # All-pass audit: no retry at all.
    retry_calls.clear()
    monkeypatch.setattr(
        vision,
        "audit_keyframes",
        lambda *args, **kwargs: [
            {"scene_id": i, "pass": True, "defect": "none", "reason": "clean"}
            for i in range(1, 5)
        ],
    )
    comfy.run_keyframe_qa(project, manifest, settings=make_settings())
    assert retry_calls == []


def test_cli_audit_command_reports_verdicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    project = projects / "qa_stub"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    comfy.persist_manifest(project, manifest)
    for scene_id in (1, 2):
        (project / "01_images" / f"scene_{scene_id:02d}.png").write_bytes(png_bytes())
    # Drive the REAL audit_keyframes so the needs_redo marking + persist
    # actually run; only the VLM load is faked (cpu device: no VRAM
    # handshake, no model download).
    monkeypatch.setattr(
        cli, "get_settings",
        lambda: make_settings(projects_dir=projects, vision_device="cpu"),
    )
    monkeypatch.setattr(
        vision,
        "_load_vlm",
        lambda model_id, device: (
            _FakeModel(),
            _QueueProcessor(
                [
                    '{"pass": true, "defect": "none", "reason": "clean frame"}',
                    '{"pass": false, "defect": "stray_person", "reason": "a doll appears"}',
                ]
            ),
        ),
    )

    result = CliRunner().invoke(cli.app, ["audit", str(project)])
    assert result.exit_code == 0, result.output
    assert "scene 01" in result.output
    assert "scene 02" in result.output
    assert "FAIL" in result.output
    assert "stray_person" in result.output
    # The failed scene was marked needs_redo for the next build.
    persisted = json.loads((project / "manifest.json").read_text())
    assert persisted["scenes"][1]["image_status"] == "needs_redo"


def test_cli_render_and_build_expose_no_qa() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    for command in ("render", "build"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0
        assert "--no-qa" in result.output


def _qa_cli_render_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    image_statuses: list[str],
    qa_calls: list[dict[str, Any]],
) -> Path:
    """Wire a ``studio render --stage images`` run with mocked ComfyUI/VRAM.

    ``image_statuses`` drives the fake ``render_images`` result statuses;
    ``qa_calls`` records every ``run_keyframe_qa`` invocation.
    """
    projects = tmp_path / "projects"
    project = projects / "qa_stub"
    project.mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    comfy.persist_manifest(project, manifest)
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.comfy, "default_client", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kwargs: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kwargs: True)
    monkeypatch.setattr(cli, "ensure_character_refs", lambda *args, **kwargs: [])
    monkeypatch.setattr(cli.comfy, "cast_characters", lambda *args, **kwargs: [])
    monkeypatch.setattr(cli.comfy, "render_clips", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        comfy,
        "run_keyframe_qa",
        lambda *args, **kwargs: qa_calls.append(kwargs) or ([], []),
    )
    monkeypatch.setattr(
        cli.comfy,
        "render_images",
        lambda *args, **kwargs: [
            comfy.SceneRenderResult(scene_id=i, status=status)
            for i, status in enumerate(image_statuses, start=1)
        ],
    )
    return project


def test_cli_render_skips_auto_qa_when_nothing_new_rendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v6 lesson: re-rendering an episode whose keyframes are all approved
    must not load the VLM — Auto-QA only audits freshly rendered keyframes."""
    from typer.testing import CliRunner

    qa_calls: list[dict[str, Any]] = []
    project = _qa_cli_render_harness(
        tmp_path,
        monkeypatch,
        image_statuses=["skipped"] * 4,
        qa_calls=qa_calls,
    )
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    assert qa_calls == []
    assert "Auto-QA: skipped (no new keyframes rendered)." in result.output


def test_cli_render_runs_auto_qa_when_anything_rendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At least one freshly rendered keyframe triggers the VLM audit."""
    from typer.testing import CliRunner

    qa_calls: list[dict[str, Any]] = []
    project = _qa_cli_render_harness(
        tmp_path,
        monkeypatch,
        image_statuses=["rendered", "skipped", "skipped", "skipped"],
        qa_calls=qa_calls,
    )
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    assert len(qa_calls) == 1


def test_mcp_render_episode_auto_qa_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    project = projects / "qa_stub"
    project.mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    comfy.persist_manifest(project, manifest)
    monkeypatch.setattr(mcp_server, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(mcp_server.vram, "check_comfyui_health", lambda **kwargs: None)
    monkeypatch.setattr(mcp_server.vram, "unload_strata", lambda **kwargs: True)
    monkeypatch.setattr(mcp_server.vram, "free_comfyui", lambda **kwargs: True)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        comfy,
        "render_images",
        lambda *args, **kwargs: [
            comfy.SceneRenderResult(scene_id=i, status="rendered") for i in range(1, 5)
        ],
    )
    monkeypatch.setattr(comfy, "render_clips", lambda *args, **kwargs: [])
    qa_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        comfy,
        "run_keyframe_qa",
        lambda *args, **kwargs: qa_calls.append(kwargs) or ([], []),
    )

    # auto_qa defaults True and at least one keyframe rendered: the audit runs.
    summary = mcp_server.render_episode("qa_stub", stage="images")
    assert len(qa_calls) == 1
    assert summary["qa_audit"] == []
    assert summary["qa_retry"] == []
    # v6 lesson: when every keyframe was already on disk (all "skipped"), the
    # VLM audit is skipped too — approved keyframes are never re-audited.
    qa_calls.clear()
    monkeypatch.setattr(
        comfy,
        "render_images",
        lambda *args, **kwargs: [
            comfy.SceneRenderResult(scene_id=i, status="skipped") for i in range(1, 5)
        ],
    )
    skipped = mcp_server.render_episode("qa_stub", stage="images")
    assert qa_calls == []
    assert "qa_audit" not in skipped
    # auto_qa=False opts out entirely, even when keyframes rendered.
    qa_calls.clear()
    monkeypatch.setattr(
        comfy,
        "render_images",
        lambda *args, **kwargs: [
            comfy.SceneRenderResult(scene_id=i, status="rendered") for i in range(1, 5)
        ],
    )
    mcp_server.render_episode("qa_stub", stage="images", auto_qa=False)
    assert qa_calls == []


def test_mcp_audit_episode_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    project = projects / "qa_stub"
    (project / "01_images").mkdir(parents=True)
    manifest = _qa_manifest([_qa_scene(i) for i in range(1, 5)])
    comfy.persist_manifest(project, manifest)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    verdicts = [{"scene_id": 1, "pass": False, "defect": "burned_text", "reason": "text"}]
    monkeypatch.setattr(mcp_server, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(vision, "audit_keyframes", lambda *args, **kwargs: verdicts)

    out = mcp_server.audit_episode("qa_stub")
    assert out["project_id"] == "qa_stub"
    assert out["audited"] == 1
    assert out["failed"] == 1
    assert out["verdicts"] == verdicts

    # Vision disabled: honest no-op with an explanatory detail.
    monkeypatch.setattr(
        mcp_server, "get_settings",
        lambda: make_settings(projects_dir=projects, vision_enabled=False),
    )
    out = mcp_server.audit_episode("qa_stub")
    assert out["audited"] == 0
    assert out["verdicts"] == []
    assert "disabled" in out["detail"]

# ---------------------------------------------------------------------------
# validate_character_ref: VLM gate for downloaded casting references (mocked)
# ---------------------------------------------------------------------------


def test_validate_character_ref_missing_file_never_loads_vlm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vision, "_load_vlm", lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("missing file must not load the VLM")
    ))
    usable, reason = vision.validate_character_ref(
        tmp_path / "nope.jpg", "Kite", "scarred man with long white hair",
        settings=make_settings(vision_device="cpu"),
    )
    assert usable is False
    assert "not found" in reason


def test_validate_character_ref_disabled_accepts_unvalidated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vision, "_load_vlm", lambda *a, **kw: (_ for _ in ()).throw(
        AssertionError("disabled vision must not load the VLM")
    ))
    image = tmp_path / "kite.jpg"
    image.write_bytes(b"fake-bytes")
    usable, reason = vision.validate_character_ref(
        image, "Kite", "scarred man", settings=make_settings(vision_enabled=False)
    )
    assert usable is True
    assert "disabled" in reason


def test_validate_character_ref_parses_verdict_and_fails_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "kite.jpg"
    image.write_bytes(b"fake-bytes")
    responses = [
        '{"usable": true, "reason": "clear single person, matches brief"}',
        '{"usable": false, "reason": "group shot, character unidentifiable"}',
        'Sure:\n{"usable": true, "reason": ""}\nbye',  # wrapped + empty reason
        "I cannot see any JSON here",  # garbage -> fail-open
    ]
    prompts_seen: list[str] = []

    def fake_generate(model: Any, processor: Any, path: Path, prompt: str) -> str:
        prompts_seen.append(prompt)
        return responses[min(len(prompts_seen) - 1, len(responses) - 1)]

    monkeypatch.setattr(vision, "_generate_for_image", fake_generate)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("cpu vision must not run the VRAM handshake")

    monkeypatch.setattr(vision, "unload_strata", _boom)
    monkeypatch.setattr(vision, "free_comfyui", _boom)

    settings = make_settings(vision_device="cpu")
    assert vision.validate_character_ref(
        image, "Kite", "scarred man with white hair", settings=settings,
        model=_FakeModel(), processor=_FakeProcessor("x"),
    ) == (True, "clear single person, matches brief")
    assert vision.validate_character_ref(
        image, "Kite", "scarred man with white hair", settings=settings,
        model=_FakeModel(), processor=_FakeProcessor("x"),
    ) == (False, "group shot, character unidentifiable")
    wrapped_usable, wrapped_reason = vision.validate_character_ref(
        image, "Kite", "", settings=settings,
        model=_FakeModel(), processor=_FakeProcessor("x"),
    )
    assert wrapped_usable is True
    assert wrapped_reason == "usable reference"  # empty reason defaults
    garbage_usable, garbage_reason = vision.validate_character_ref(
        image, "Kite", "scarred man", settings=settings,
        model=_FakeModel(), processor=_FakeProcessor("x"),
    )
    assert garbage_usable is True
    assert "fail-open" in garbage_reason

    # The prompt carries the character name and the Director's brief.
    assert "Kite" in prompts_seen[0]
    assert "scarred man with white hair" in prompts_seen[0]
    assert "(no brief provided)" in prompts_seen[2]


def test_validate_character_ref_prompt_accepts_shadowed_faces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root-cause fix (gon_vs_pitou_v5): the old template rejected "a
    different character" and judged the image against the brief, so it
    FALSELY rejected frame_01.png — Gon's real face in deep dramatic shadow.
    The gate now accepts ANY clearly visible single face (dark, dramatic
    shadow, clothing or expression differing from the brief) and rejects
    ONLY frames with no usable face at all."""
    image = tmp_path / "frame_01.png"
    image.write_bytes(b"fake-bytes")
    prompts_seen: list[str] = []

    def fake_generate(model: Any, processor: Any, path: Path, prompt: str) -> str:
        prompts_seen.append(prompt)
        return '{"usable": true, "reason": "ok"}'

    monkeypatch.setattr(vision, "_generate_for_image", fake_generate)
    settings = make_settings(vision_device="cpu")
    vision.validate_character_ref(
        image, "Gon Freecss", "spiky black hair, amber eyes",
        settings=settings, model=_FakeModel(), processor=_FakeProcessor("x"),
    )
    prompt = prompts_seen[0]
    # A clearly visible single face is usable EVEN in dark/dramatic shadow
    # and even when clothing/expression/lighting differ from the brief.
    assert "ONE person's face or head is clearly" in prompt
    assert "dark or dramatic shadow" in prompt
    assert "different clothing" in prompt
    # The false-rejection rule ("a different character") is gone.
    assert "different character" not in prompt
    # usable=false ONLY for genuinely unusable-face frames.
    assert "usable=false ONLY" in prompt
    for unusable in (
        "hand",
        "headless torso",
        "back of a body",
        "fully black silhouette",
        "crowd",
        "pure text",
        "logo",
        "blurry/white",
    ):
        assert unusable in prompt
    # The name + brief placeholders keep working (retrocompat).
    assert "Gon Freecss" in prompt
    assert "spiky black hair, amber eyes" in prompt


def test_validate_character_ref_cuda_handshake_and_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same VRAM discipline as describe_frames: handshake before, release in
    finally — even when generation raises."""
    image = tmp_path / "kite.jpg"
    image.write_bytes(b"fake-bytes")
    calls: list[str] = []
    cache_calls: list[int] = []

    monkeypatch.setattr(
        vision, "unload_strata", lambda **kwargs: calls.append("unload_strata") or True
    )
    monkeypatch.setattr(
        vision, "free_comfyui", lambda **kwargs: calls.append("free_comfyui") or True
    )
    monkeypatch.setattr(
        vision,
        "_load_vlm",
        lambda model_id, device: (_FakeModel(), _FakeProcessor(
            '{"usable": true, "reason": "ok"}'
        )),
    )
    monkeypatch.setattr(
        vision,
        "_generate_for_image",
        lambda model, processor, path, prompt: '{"usable": true, "reason": "ok"}',
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_calls.append(1))

    settings = make_settings(vision_model="test/vlm", vision_device="cuda:0")
    usable, _ = vision.validate_character_ref(
        image, "Kite", "scarred man", settings=settings
    )
    assert usable is True
    assert calls == ["unload_strata", "free_comfyui"]
    assert cache_calls == [1]

    # Generation crash: VRAM is still handed back in the finally block.
    def _crash(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("VLM exploded")

    monkeypatch.setattr(vision, "_generate_for_image", _crash)
    with pytest.raises(RuntimeError, match="VLM exploded"):
        vision.validate_character_ref(image, "Kite", "scarred man", settings=settings)
    # One release per call: the finally block ran even on the crash path.
    assert cache_calls == [1, 1]


# ---------------------------------------------------------------------------
# Point 5: anonymous-extras detection (v2v_scene_has_people + audit brief)
# ---------------------------------------------------------------------------


def _extras_scene(**overrides: Any) -> Scene:
    base: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 2.0,
        "image_prompt": "Photorealistic 35mm live-action frame, dark fantasy",
        "motion_prompt": "slow push-in",
        "camera_movement": "static",
        "sfx_cue": "wind",
        "character_refs": [],
    }
    base.update(overrides)
    return Scene(**base)


def test_v2v_scene_has_people_reads_the_block8_hint() -> None:
    # The requirement's canonical extras case.
    assert (
        vision.v2v_scene_has_people(
            _extras_scene(visual_hint="3 people visible: nameless soldiers looking up")
        )
        is True
    )
    # Explicit counts decide directly.
    assert vision.v2v_scene_has_people(_extras_scene(visual_hint="1 person visible")) is True
    assert vision.v2v_scene_has_people(_extras_scene(visual_hint="0 people visible")) is False
    # No count: literal zero-person declarations still mark an empty shot.
    assert (
        vision.v2v_scene_has_people(
            _extras_scene(visual_hint="no face or person is visible, only darkness")
        )
        is False
    )
    assert vision.v2v_scene_has_people(_extras_scene(visual_hint="nobody around")) is False
    # No count and no zero marker: a described figure means people.
    assert (
        vision.v2v_scene_has_people(
            _extras_scene(visual_hint="a lone figure standing in the rain")
        )
        is True
    )
    # Empty hint (vision disabled / --no-vision): treated as empty shot.
    assert vision.v2v_scene_has_people(_extras_scene()) is False
    assert vision.v2v_scene_has_people(_extras_scene(visual_hint="")) is False


def test_vlm_people_count_reads_singular_person() -> None:
    """The count regex accepts the SINGULAR "person" too.

    gon_vs_pitou_v4: the back-view and torso-only hints came back as
    "1 person visible", which the old ``people?``-only pattern missed (it
    matches "people"/"peopl", never "person"). The count silently fell
    through to the zero-marker fallback, where a singular "0 person visible"
    wrongly defaulted to "has people" (no marker matches it either)."""
    assert (
        vision._VLM_PEOPLE_COUNT_RE.search("1 person visible: back of a head")
        is not None
    )
    # Singular counts decide directly, both polarities.
    assert (
        vision.v2v_scene_has_people(
            _extras_scene(visual_hint="1 person visible: torso-only, face not visible")
        )
        is True
    )
    assert (
        vision.v2v_scene_has_people(_extras_scene(visual_hint="0 person visible"))
        is False
    )
    # Plural keeps working (no regression on the canonical forms).
    assert (
        vision.v2v_scene_has_people(
            _extras_scene(visual_hint="2 people visible: two fighters facing off")
        )
        is True
    )
    assert (
        vision.v2v_scene_has_people(_extras_scene(visual_hint="0 people visible"))
        is False
    )


def test_vision_prompt_counts_any_humanoid_body_part() -> None:
    """gon_vs_pitou_v4: the VLM saw Kite's bare back and Adult Gon's shadowed
    torso, found no normal face, and answered "0 people visible" — sending
    both characters to the concrete-texture branch. The prompt must count ANY
    visible human or humanoid body part as one person, noting the face
    visibility separately, and reserve "0 people visible" for literally empty
    frames."""
    prompt = vision.VISION_PROMPT
    assert "IMPORTANT COUNTING RULE" in prompt
    assert (
        "ALWAYS counts as '1 person visible' (note 'face not visible', "
        "'back view', 'torso-only', or 'faceless silhouette')" in prompt
    )
    assert (
        "ONLY write '0 people visible' when there is literally NO body, "
        "NO limb, NO humanoid silhouette, and NO eyes anywhere in the frame"
        in prompt
    )


def test_audit_scene_context_extras_vs_empty_shot() -> None:
    """character_refs == [] splits in two audit briefs: anonymous extras keep
    stray_person OFF; a truly empty shot keeps it ON."""
    extras = vision._audit_scene_context(
        _extras_scene(visual_hint="3 people visible: nameless soldiers looking up"),
        ("faceless",),
    )
    assert "ANONYMOUS EXTRAS only" in extras
    assert "stray_person does NOT apply" in extras
    assert "ZERO people are allowed" not in extras
    # The Bloque 8 ground truth still rides along.
    assert "Source-frame ground truth: 3 people visible" in extras

    empty = vision._audit_scene_context(
        _extras_scene(visual_hint="0 people visible: empty street"), ("faceless",)
    )
    assert "ZERO people are allowed" in empty
    assert "ANONYMOUS EXTRAS" not in empty

    no_hint = vision._audit_scene_context(_extras_scene(), ("faceless",))
    assert "ZERO people are allowed" in no_hint


# ---------------------------------------------------------------------------
# Auto-QA false-positive hardening: manifest-derived exemptions override a
# VLM verdict that contradicts the mechanical scene facts
# ---------------------------------------------------------------------------


def _audit_frame_verdict(
    tmp_path: Path, scene: Scene, defect: str, *, reason: str = "inspector verdict"
) -> dict[str, Any]:
    """One ``_audit_one_frame`` call with a queued FAIL verdict from the VLM.

    The inspector always answers ``pass=false`` with ``defect``; the filter
    under test decides whether the manifest exempts that defect.
    """
    frame = tmp_path / "scene_01.png"
    frame.write_bytes(png_bytes())
    processor = _FakeProcessor(
        json.dumps({"pass": False, "defect": defect, "reason": reason})
    )
    return vision._audit_one_frame(
        _FakeModel(), processor, frame, scene, comfy._FACELESS_SHOT_MARKERS
    )


def test_audit_filter_suppresses_stray_person_when_the_manifest_has_people(
    tmp_path: Path,
) -> None:
    """stray_person is only real on a shot the manifest says is EMPTY: cast
    characters or Bloque 8 people in the hint mean the frame legitimately
    contains people, so the verdict is a false positive and is suppressed."""
    # Cast characters present: the brief allowed people.
    cast = _extras_scene(character_refs=["gon", "pitou"])
    verdict = _audit_frame_verdict(tmp_path, cast, "stray_person")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    assert verdict["scene_id"] == 1
    assert "suppressed" in verdict["reason"]
    # Zero refs but the Bloque 8 hint shows people (anonymous extras): the
    # source frame literally has people.
    extras = _extras_scene(visual_hint="3 people visible: nameless soldiers")
    verdict = _audit_frame_verdict(tmp_path, extras, "stray_person")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"


def test_audit_filter_keeps_stray_person_on_truly_empty_shots(tmp_path: Path) -> None:
    # Zero refs AND a zero-person hint: the shot really must be empty, so a
    # stray_person verdict is a REAL defect and survives.
    empty = _extras_scene(visual_hint="0 people visible: empty street")
    verdict = _audit_frame_verdict(tmp_path, empty, "stray_person")
    assert verdict["pass"] is False
    assert verdict["defect"] == "stray_person"
    # No hint at all: treated as a pure environment shot (unchanged).
    no_hint = _extras_scene()
    verdict = _audit_frame_verdict(tmp_path, no_hint, "stray_person")
    assert verdict["pass"] is False
    assert verdict["defect"] == "stray_person"


def test_audit_filter_suppresses_extra_person_when_headcount_is_not_one(
    tmp_path: Path,
) -> None:
    """extra_person is defined for exactly-one-person shots; on any other
    headcount the verdict contradicts the mechanical brief and is dropped."""
    # Two cast characters: the brief allows 2 people.
    duo = _extras_scene(character_refs=["gon", "pitou"])
    verdict = _audit_frame_verdict(tmp_path, duo, "extra_person")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    # Anonymous extras (zero refs, people in the hint): same suppression.
    extras = _extras_scene(visual_hint="4 people visible: a crowd")
    verdict = _audit_frame_verdict(tmp_path, extras, "extra_person")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"


def test_audit_filter_keeps_extra_person_on_single_character_shots(
    tmp_path: Path,
) -> None:
    # Exactly one cast character: extra_person is the REAL defect -> survives.
    solo = _extras_scene(character_refs=["gon"])
    verdict = _audit_frame_verdict(tmp_path, solo, "extra_person")
    assert verdict["pass"] is False
    assert verdict["defect"] == "extra_person"


def test_audit_filter_suppresses_doll_eyes_on_faceless_shots(tmp_path: Path) -> None:
    """scene_08 sabotage: on a faceless/silhouette shot the eyes are the
    INTENDED light flares — doll_or_laser_eyes is suppressed by every
    faceless signal (prompt marker, hint marker, has_clear_face metadata)."""
    faceless_prompt = _extras_scene(
        image_prompt=(
            "Faceless shadow specter of pure darkness, no visible human face, "
            "piercing blinding white light flares in deep shadow"
        ),
        character_refs=["kite"],
    )
    verdict = _audit_frame_verdict(tmp_path, faceless_prompt, "doll_or_laser_eyes")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    # The hint carries the marker even though image_prompt does not.
    faceless_hint = _extras_scene(
        character_refs=["kite"],
        visual_hint="1 person visible: faceless shadow specter, no visible face",
    )
    verdict = _audit_frame_verdict(tmp_path, faceless_hint, "doll_or_laser_eyes")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    # Explicit metadata: has_clear_face=False.
    meta = _extras_scene(character_refs=["kite"], has_clear_face=False)
    verdict = _audit_frame_verdict(tmp_path, meta, "doll_or_laser_eyes")
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"


def test_audit_filter_keeps_real_defects_untouched(tmp_path: Path) -> None:
    # A frontal clear-face shot with doll eyes: REAL defect -> survives.
    frontal = _extras_scene(
        character_refs=["gon"],
        shot_type="face_portrait",
        has_clear_face=True,
        visual_hint="1 person visible: close-up of a young man's face",
    )
    verdict = _audit_frame_verdict(tmp_path, frontal, "doll_or_laser_eyes")
    assert verdict["pass"] is False
    assert verdict["defect"] == "doll_or_laser_eyes"
    # burned_text has no manifest exemption: survives everywhere.
    burned = _extras_scene(character_refs=["gon"])
    verdict = _audit_frame_verdict(tmp_path, burned, "burned_text")
    assert verdict["pass"] is False
    assert verdict["defect"] == "burned_text"


def test_audit_filter_never_touches_a_passing_verdict(tmp_path: Path) -> None:
    frame = tmp_path / "scene_01.png"
    frame.write_bytes(png_bytes())
    processor = _FakeProcessor(
        json.dumps({"pass": True, "defect": "none", "reason": "clean frame"})
    )
    verdict = vision._audit_one_frame(
        _FakeModel(),
        processor,
        frame,
        _extras_scene(character_refs=["gon"]),
        comfy._FACELESS_SHOT_MARKERS,
    )
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    assert verdict["reason"] == "clean frame"


# ---------------------------------------------------------------------------
# describe_reference_images: casting-reference ground truth (studio new
# --refs-dir). ONE VLM load covers the whole directory; the CLI caller owns
# the fail-open policy.
# ---------------------------------------------------------------------------


def test_describe_reference_images_missing_or_empty_dir_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[Path]] = []
    monkeypatch.setattr(
        vision, "describe_frames", lambda paths, **kw: calls.append(list(paths)) or ["" for _ in paths]
    )
    settings = make_settings(vision_enabled=True)
    assert vision.describe_reference_images(tmp_path / "nope", settings=settings) == {}
    empty = tmp_path / "empty"
    empty.mkdir()
    assert vision.describe_reference_images(empty, settings=settings) == {}
    # No VLM load happened for either case.
    assert calls == []


def test_describe_reference_images_disabled_vision_never_loads_vlm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[Path]] = []
    monkeypatch.setattr(
        vision, "describe_frames", lambda paths, **kw: calls.append(list(paths)) or ["" for _ in paths]
    )
    ref = tmp_path / "gon.jpg"
    ref.write_bytes(png_bytes())
    settings = make_settings(vision_enabled=False)
    assert vision.describe_reference_images(tmp_path, settings=settings) == {}
    assert calls == []


def test_describe_reference_images_filters_cast_portraits_and_non_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only source casting references ride the ground truth: <slug>_real.*
    are casting OUTPUTS (skipped), non-image files are skipped, subdirectories
    are not recursed into, and the results key by image stem sorted by
    filename (studio naming keeps one character's images adjacent)."""
    seen: list[list[Path]] = []

    def fake_describe(paths: list[Path], **kwargs: Any) -> list[str]:
        seen.append(list(paths))
        return [f"description of {path.name}" for path in paths]

    monkeypatch.setattr(vision, "describe_frames", fake_describe)
    (tmp_path / "gon.jpg").write_bytes(png_bytes())
    (tmp_path / "gon_real.png").write_bytes(png_bytes())  # casting output: skipped
    (tmp_path / "meruem_settei.webp").write_bytes(png_bytes())
    (tmp_path / "notes.txt").write_text("not an image")  # skipped
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.png").write_bytes(png_bytes())  # not recursive
    settings = make_settings(vision_enabled=True)
    hints = vision.describe_reference_images(tmp_path, settings=settings)
    assert seen == [[tmp_path / "gon.jpg", tmp_path / "meruem_settei.webp"]]
    assert list(hints) == ["gon", "meruem_settei"]
    assert hints["gon"] == "description of gon.jpg"


def test_describe_reference_images_drops_blank_descriptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "gon.jpg").write_bytes(png_bytes())
    (tmp_path / "meruem.png").write_bytes(png_bytes())
    monkeypatch.setattr(
        vision,
        "describe_frames",
        lambda paths, **kw: ["a young man with spiky hair", "   "],
    )
    hints = vision.describe_reference_images(
        tmp_path, settings=make_settings(vision_enabled=True)
    )
    # A blank VLM reply contributes no key (the Director gets no empty hint).
    assert list(hints) == ["gon"]


def test_describe_reference_images_propagates_vlm_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VLM failures PROPAGATE — the fail-open policy lives in the caller
    (studio new --refs-dir warns and continues without hints)."""
    (tmp_path / "gon.jpg").write_bytes(png_bytes())

    def boom(paths: list[Path], **kwargs: Any) -> list[str]:
        raise RuntimeError("CUDA OOM while loading the VLM")

    monkeypatch.setattr(vision, "describe_frames", boom)
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        vision.describe_reference_images(
            tmp_path, settings=make_settings(vision_enabled=True)
        )
