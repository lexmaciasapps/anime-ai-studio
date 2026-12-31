"""Unit tests for Bloque 7 (mocked only: no GPU, no ffmpeg/yt-dlp/whisper, no network).

Covers: Audio Limpio (the whole synthetic SFX bed is dropped when any foley
track exists), per-scene ``voice_instruct`` in TTS, the subtitle-language
directive for "ja" reels, v2v source ingestion (local copy, yt-dlp flags,
ffmpeg segmentation, temporary whisper wav), ``patch_vace_workflow`` against
the real workflow JSON, the v2v keyframe/clip render routes through
httpx.MockTransport, the v2v auto-cast fallback (offline casting from source
frames), the CLI ``from-video`` command + ``--subtitle-lang``, and the MCP
``create_from_video`` tool.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import re
import shutil as real_shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf
from PIL import Image as PILImage

from studio import assemble, cli, comfy, director, tts, v2v
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene, slug_from_idea

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_block2/test_block3)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def make_scene(**overrides: Any) -> dict:
    """Return a valid scene dict, applying any overrides."""
    scene: dict = {
        "scene_id": 1,
        "duration_sec": 3.0,
        "narration_text": "",
        "image_prompt": (
            "Photorealistic cinematic portrait in the rain, 85mm lens, detailed "
            "skin texture, dark fantasy live-action film still"
        ),
        "negative_prompt": "cartoon, anime, watermark",
        "motion_prompt": "Slow push-in on the face as rain droplets fall",
        "camera_movement": "push_in",
        "sfx_cue": "heavy rain, distant thunder",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict:
    """Return a valid manifest dict (4 scenes summing to 15.0s)."""
    manifest: dict = {
        "project_id": "test_reel",
        "title": "Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Rain never stopped",
        "caption": "Dark fantasy short shot in 1989 Shibuya.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Would you walk past him?",
        "characters": ["Ryomen Sukuna"],
        "scenes": [
            make_scene(scene_id=1, duration_sec=4.0),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    }
    manifest.update(overrides)
    return manifest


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


def make_comfy_mock(
    *, view_content: bytes, save_key: str = "images", save_node: str = "195"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view; records every
    workflow submitted to /prompt and the upload order."""
    state: dict[str, Any] = {"uploads": 0, "prompts": 0, "workflows": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"] += 1
            return httpx.Response(
                200,
                json={
                    "name": f"upload_{state['uploads']}.png",
                    "subfolder": "",
                    "type": "input",
                },
            )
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
                            save_node: {
                                save_key: [
                                    {
                                        "filename": "result.bin",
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
            return httpx.Response(200, content=view_content)
        return httpx.Response(404, json={"error": f"unexpected {path}"})

    return httpx.Client(transport=httpx.MockTransport(handler)), state


def _single(workflow: dict[str, Any], class_type: str) -> str:
    """The single node id of ``class_type`` in ``workflow`` (asserts uniqueness)."""
    ids = comfy.find_nodes_by_class(workflow, class_type)
    assert len(ids) == 1, f"expected one {class_type} node, got {ids}"
    return ids[0]


# ---------------------------------------------------------------------------
# Bloque 7 "Audio Limpio": the synthetic bed dies entirely with any foley
# ---------------------------------------------------------------------------


def _plan_item(
    foley: Path | None = None, impact: bool = False, dur: float = 2.0
) -> assemble._ScenePlan:
    return assemble._ScenePlan(
        clip=Path("02_clips/scene_01.mp4"),
        audio=None,
        clip_dur=dur,
        eff_dur=dur,
        impact=impact,
        foley=foley,
    )


def test_sfx_events_keep_synthetic_bed_without_foley() -> None:
    plan = [_plan_item(), _plan_item(), _plan_item(impact=True), _plan_item()]
    events = assemble._sfx_events(plan)
    kinds = [kind for kind, _ in events]
    # Bloque 5 spacing: a whoosh on every OTHER boundary (indices 1 and 3).
    assert kinds.count("whoosh") == 2
    assert "impact" in kinds


def test_sfx_events_drop_entire_synthetic_bed_when_any_foley_present() -> None:
    plan = [
        _plan_item(),
        _plan_item(),
        _plan_item(impact=True),
        _plan_item(foley=Path("03_audio/scene_04_foley.mp3")),
    ]
    assert assemble._sfx_events(plan) == []


def test_sfx_events_drop_bed_even_when_foley_is_on_the_first_scene() -> None:
    plan = [_plan_item(foley=Path("03_audio/scene_01_foley.mp3")), _plan_item(impact=True)]
    assert assemble._sfx_events(plan) == []


# ---------------------------------------------------------------------------
# Bloque 7: per-scene voice_instruct in TTS
# ---------------------------------------------------------------------------


class _FakeTTSModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_voice_design(self, **kwargs: Any) -> tuple[list[np.ndarray], int]:
        self.calls.append(kwargs)
        # A loud 1s tone: nothing to trim, far below any loop-guard limit.
        return ([np.full(24000, 0.25, dtype=np.float32)], 24000)


def _tts_project(tmp_path: Path, manifest_dict: dict) -> Path:
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    (project_dir / "manifest.json").write_text(
        json.dumps(manifest_dict), encoding="utf-8"
    )
    return project_dir


def test_tts_scene_voice_instruct_overrides_manifest_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_manifest(language="ja", voice_instruct="calm documentary narrator")
    project_dir = _tts_project(tmp_path, data)
    manifest = ProjectManifest.model_validate(data)
    scene = Scene.model_validate(
        make_scene(
            narration_text="pain ga kaeru.",
            voice_instruct="raspy old villain voice",
        )
    )
    monkeypatch.setattr(
        tts, "sf", SimpleNamespace(write=lambda path, data, sr: None)
    )
    model = _FakeTTSModel()
    tts._render_one(project_dir, manifest, scene, "ja", model)
    assert model.calls[0]["text"] == "pain ga kaeru."
    assert model.calls[0]["language"] == "ja"
    assert model.calls[0]["instruct"] == "raspy old villain voice"
    assert scene.audio_status == "rendered"


def test_tts_falls_back_to_manifest_voice_when_scene_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_manifest(language="ja", voice_instruct="calm documentary narrator")
    project_dir = _tts_project(tmp_path, data)
    manifest = ProjectManifest.model_validate(data)
    scene = Scene.model_validate(make_scene(narration_text="konnichiwa."))
    monkeypatch.setattr(
        tts, "sf", SimpleNamespace(write=lambda path, data, sr: None)
    )
    model = _FakeTTSModel()
    tts._render_one(project_dir, manifest, scene, "ja", model)
    assert model.calls[0]["instruct"] == "calm documentary narrator"


# ---------------------------------------------------------------------------
# Bloque 7: subtitle language for "ja" reels
# ---------------------------------------------------------------------------


def test_subtitle_language_line_only_for_ja_reels() -> None:
    assert director._subtitle_language_line("en", "es") is None
    assert director._subtitle_language_line("es", "es") is None
    assert director._subtitle_language_line("ja", None) is None
    es = director._subtitle_language_line("ja", "es")
    assert es is not None
    assert "Subtitle language: es" in es
    assert "SPANISH" in es
    assert "never Japanese, never kanji" in es
    en = director._subtitle_language_line("ja", "en")
    assert en is not None
    assert "Subtitle language: en" in en
    assert "ENGLISH" in en


def ja_manifest_dict(**overrides: Any) -> dict:
    """A valid 'ja' reel with Spanish audience-facing metadata."""
    data = make_manifest(
        language="ja",
        subtitle_language="es",
        hook_text_overlay="El dolor nunca muere",
        caption="Cortometraje de fantasía oscura en Shibuya.",
        cta_comment_question="¿Caminarías pasado de largo?",
    )
    data["scenes"] = [
        make_scene(
            scene_id=index,
            duration_sec=duration,
            narration_text="pain ga kaeru.",
            subtitle_text="El dolor regresa.",
        )
        for index, duration in ((1, 4.0), (2, 4.0), (3, 4.0), (4, 3.0))
    ]
    data.update(overrides)
    return data


def test_generate_manifest_ja_es_asks_spanish_audience_fields() -> None:
    client = _FakeOpenAIClient([json.dumps(ja_manifest_dict())])
    manifest = director.generate_manifest(
        "idea",
        language="ja",
        subtitle_language="es",
        settings=make_settings(),
        client=client,
    )
    assert manifest.language == "ja"
    assert manifest.subtitle_language == "es"
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Subtitle language: es" in user_prompt
    assert "SPANISH" in user_prompt
    assert "never Japanese, never kanji" in user_prompt


def test_generate_manifest_en_reel_has_no_subtitle_directive() -> None:
    client = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest("idea", settings=make_settings(), client=client)
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "Subtitle language" not in user_prompt


# ---------------------------------------------------------------------------
# Bloque 7: slug derivation from the idea
# ---------------------------------------------------------------------------


def test_slug_from_idea_caps_words_and_falls_back() -> None:
    assert slug_from_idea("Pain destroys Konoha again") == "pain_destroys_konoha_again"
    assert slug_from_idea("!!! ???") == "from_video"
    assert slug_from_idea("", max_words=3) == "from_video"
    assert slug_from_idea("one two three four five six", max_words=3) == "one_two_three"


# ---------------------------------------------------------------------------
# Bloque 7: fetch_source_video (local copy + yt-dlp, all mocked)
# ---------------------------------------------------------------------------


def _fake_tools_shutil(which_path: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        which=lambda name: which_path,
        copy2=real_shutil.copy2,
        rmtree=real_shutil.rmtree,
    )


def test_fetch_source_video_copies_local_file(tmp_path: Path) -> None:
    src = tmp_path / "source.mkv"
    src.write_bytes(b"fake-video-bytes")
    project = tmp_path / "proj"
    dest = v2v.fetch_source_video(project, str(src))
    assert dest == project / "00_source" / "source.mp4"
    assert dest.read_bytes() == b"fake-video-bytes"


def test_fetch_source_video_missing_local_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        v2v.fetch_source_video(tmp_path / "proj", str(tmp_path / "nope.mp4"))


def test_fetch_source_video_url_requires_yt_dlp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil(None))
    with pytest.raises(FileNotFoundError, match="yt-dlp"):
        v2v.fetch_source_video(tmp_path / "proj", "https://example.com/v.mp4")


def test_fetch_source_video_url_uses_yt_dlp_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        Path(command[command.index("-o") + 1]).write_bytes(b"downloaded")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil("/usr/bin/yt-dlp"))
    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    project = tmp_path / "proj"
    dest = v2v.fetch_source_video(project, "https://example.com/watch?v=1")
    assert dest.is_file()
    command = commands[0]
    assert command[0] == "/usr/bin/yt-dlp"
    assert v2v._YTDLP_FORMAT in command
    assert command[command.index("--merge-output-format") + 1] == "mp4"
    assert "--download-sections" not in command
    assert "--force-keyframes-at-cuts" not in command
    assert command[-1] == "https://example.com/watch?v=1"


def test_fetch_source_video_url_section_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        Path(command[command.index("-o") + 1]).write_bytes(b"downloaded")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil("/usr/bin/yt-dlp"))
    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    v2v.fetch_source_video(
        tmp_path / "proj",
        "https://example.com/watch?v=1",
        start="00:01:30",
        end="00:02:00",
    )
    command = commands[0]
    assert command[command.index("--download-sections") + 1] == "*00:01:30-00:02:00"
    assert "--force-keyframes-at-cuts" in command


def test_fetch_source_video_yt_dlp_failure_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(command: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(returncode=1, stderr="ERROR: boom")

    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil("/usr/bin/yt-dlp"))
    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    with pytest.raises(RuntimeError, match="yt-dlp failed"):
        v2v.fetch_source_video(tmp_path / "proj", "https://example.com/v.mp4")


def test_fetch_source_video_recovers_complete_file_after_yt_dlp_cleanup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real-world failure: yt-dlp finishes the merge, writes the full file,
    # then exits non-zero on ENOENT while cleaning its own .part file. The
    # artifact is complete and container-valid, so the fetch must succeed
    # instead of discarding the download.
    def fake_run(command: list[str], **kwargs: Any) -> Any:
        dest = Path(command[command.index("-o") + 1])
        dest.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 128)
        return SimpleNamespace(
            returncode=1,
            stderr=(
                "ERROR: Unable to download video: [Errno 2] No such file or "
                "directory: 'projects/p/00_source/source.mp4.part'"
            ),
        )

    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil("/usr/bin/yt-dlp"))
    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    dest = v2v.fetch_source_video(tmp_path / "proj", "https://example.com/v.mp4")
    assert dest.is_file()


def test_fetch_source_video_yt_dlp_failure_with_truncated_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Non-zero exit WITHOUT a complete container must still fail loudly:
    # a partial or non-mp4 file would poison every later stage.
    def fake_run(command: list[str], **kwargs: Any) -> Any:
        dest = Path(command[command.index("-o") + 1])
        dest.write_bytes(b"not-a-video-at-all")
        return SimpleNamespace(returncode=1, stderr="ERROR: boom")

    monkeypatch.setattr(v2v, "shutil", _fake_tools_shutil("/usr/bin/yt-dlp"))
    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    with pytest.raises(RuntimeError, match="yt-dlp failed"):
        v2v.fetch_source_video(tmp_path / "proj", "https://example.com/v.mp4")


# ---------------------------------------------------------------------------
# Bloque 7: segmentation (boundary cleaning, exports, whisper temp wav)
# ---------------------------------------------------------------------------


def test_clean_boundaries_splits_long_span_without_cuts() -> None:
    bounds = v2v._clean_boundaries([], 10.0, 1.6, 3.2)
    assert bounds == [(0.0, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 10.0)]


def test_clean_boundaries_merges_short_leading_segment() -> None:
    bounds = v2v._clean_boundaries([0.5], 5.0, 1.6, 3.2)
    assert bounds == [(0.0, 2.5), (2.5, 5.0)]


def test_clean_boundaries_folds_trailing_remainder_back() -> None:
    bounds = v2v._clean_boundaries([4.7], 5.0, 1.6, 3.2)
    assert bounds == [(0.0, 2.5), (2.5, 5.0)]


def test_clean_boundaries_returns_uncapped_windows() -> None:
    # The cap moved OUT of _clean_boundaries into the quality-gated Top-K
    # selection (_select_top_windows): cleaning only produces the full set of
    # valid windows, never a blind even-stride subsample.
    cuts = [2.0 * i for i in range(1, 12)]  # 11 cuts -> 12 raw segments
    bounds = v2v._clean_boundaries(cuts, 25.0, 1.6, 3.2)
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == 25.0
    assert len(bounds) == 12
    assert all(stop - start <= 3.2 for start, stop in bounds)


def test_clean_boundaries_92s_source_returns_all_thirty_three_windows() -> None:
    # 92 s source, cuts every 2.75 s -> 33 cleaned segments (the trailing
    # 1.25 s remainder folds back into the last 2.75 s segment -> 4.0 s).
    # Uncapped cleaning keeps ALL of them; the max_segments cap is applied
    # afterwards by _select_top_windows on measured quality.
    cuts = [2.75 * i for i in range(1, 34)]  # 2.75 .. 90.75
    bounds = v2v._clean_boundaries(cuts, 92.0, 2.5, 5.0)
    assert len(bounds) == 33
    assert all(stop - start <= 5.0 for start, stop in bounds)
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == 92.0


# ---------------------------------------------------------------------------
# Quality-gated Top-K selection (replaces the old even-stride cap)
# ---------------------------------------------------------------------------


def test_window_scores_flags_unreadable_windows_dead() -> None:
    metrics = [
        v2v._WindowMetrics(0.0, 0.0, None, False),
        v2v._WindowMetrics(500.0, 128.0, None, True),
    ]
    scores = v2v._window_scores(metrics)
    assert scores[0].dead is True
    assert scores[0].score == -1.0
    assert scores[1].dead is False
    assert scores[1].score > 0.0


def test_window_scores_dead_for_blurry_frames() -> None:
    # sharpness below _DEAD_SHARPNESS: a blurry/motion-smeared window is never
    # forced into the selection even when its exposure is fine. The floor is
    # 4.0 (recalibrated for dark anime footage); 3.9 is still dead smear.
    metrics = [v2v._WindowMetrics(3.9, 128.0, None, True)]
    assert v2v._window_scores(metrics)[0].dead is True


def test_dead_sharpness_floor_calibrated_for_anime() -> None:
    # gon_vs_pitou_v3 regression: the old 25.0 floor (calibrated for
    # live-action) killed 13 of 22 windows of dark anime footage. 4.0 keeps
    # dark-but-real frames alive while 3.9 (motion smear) stays dead.
    assert v2v._DEAD_SHARPNESS == 4.0
    alive = v2v._window_scores([v2v._WindowMetrics(10.0, 128.0, None, True)])[0]
    assert alive.dead is False
    dead = v2v._window_scores([v2v._WindowMetrics(3.9, 128.0, None, True)])[0]
    assert dead.dead is True


def test_window_scores_penalize_out_of_band_exposure() -> None:
    # Same sharpness/distinction, one window inside the luma band and one
    # blown: the blown window scores strictly lower (exposure penalty).
    good = v2v._WindowMetrics(500.0, 128.0, None, True)
    blown = v2v._WindowMetrics(500.0, 250.0, None, True)
    good_score, blown_score = v2v._window_scores([good, blown])
    assert not good_score.dead and not blown_score.dead
    assert blown_score.score < good_score.score


def test_window_scores_dead_at_black_and_blown_extremes() -> None:
    # _EXPOSURE_BAND_CAP = 12.0 saturates exactly at the 0-255 scale edges:
    # a fully black frame (luma 0) or fully blown frame (luma 255) reaches
    # exposure == 1.0 and is dead. Regression: with the old 60.0 cap the max
    # exposure was 12/60 = 0.2, so the "exposure >= 1.0" dead gate was
    # unreachable dead code and black/white sources were never gated.
    black = v2v._WindowMetrics(500.0, 0.0, None, True)
    blown = v2v._WindowMetrics(500.0, 255.0, None, True)
    edge_low = v2v._WindowMetrics(500.0, v2v._FRAME_MIN_MEAN_LUMA, None, True)
    edge_high = v2v._WindowMetrics(500.0, v2v._FRAME_MAX_MEAN_LUMA, None, True)
    scores = v2v._window_scores([black, blown, edge_low, edge_high])
    assert scores[0].dead is True  # luma 0 -> exposure (12-0)/12 == 1.0
    assert scores[1].dead is True  # luma 255 -> exposure (255-243)/12 == 1.0
    assert scores[2].dead is False  # exactly at the floor: inside the band
    assert scores[3].dead is False  # exactly at the ceiling: inside the band


def test_window_scores_collapse_identical_neighbor_histograms() -> None:
    # A repeated flash / blurry transition: identical luma histograms against
    # the temporal neighbors collapse the distinction term to zero. Windows
    # 1-2 share the same histogram; window 0 differs from both.
    same = (0.25, 0.25, 0.25, 0.25)
    other = (0.5, 0.0, 0.5, 0.0)
    metrics = [
        v2v._WindowMetrics(500.0, 128.0, other, True),
        v2v._WindowMetrics(500.0, 128.0, same, True),
        v2v._WindowMetrics(500.0, 128.0, same, True),
    ]
    scores = v2v._window_scores(metrics)
    # Window 1 keeps its full distinction only against window 0, but window 2
    # (identical to window 1) collapses to distinction 0; window 0 differs
    # from its only neighbor and keeps distinction 0.5.
    assert scores[2].score < scores[0].score
    assert scores[1].score < scores[0].score


def test_histogram_distance_is_bounded_l1() -> None:
    assert v2v._histogram_distance((0.5, 0.5), (0.5, 0.5)) == pytest.approx(0.0)
    assert v2v._histogram_distance((1.0, 0.0), (0.0, 1.0)) == pytest.approx(1.0)


def test_measure_windows_extracts_png_frames_with_crop_and_survives_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One representative frame per window, straight from the source: single
    # PNG extractions with the project crop filter (never extra .mp4 encodes),
    # and a failed ffmpeg run marks the window dead instead of raising.
    from PIL import Image

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        dest = Path(command[-1])
        assert dest.suffix == ".png"
        assert "-frames:v" in command
        assert command[command.index("-vf") + 1] == v2v._crop_filter("9:16")
        if "fail" in str(command[command.index("-i") + 1]):
            return SimpleNamespace(returncode=1, stderr="ERROR: boom")
        # Gradient variance in BOTH axes so the Laplacian sharpness is
        # measurable (> 0); a single-axis ramp cancels out in the kernel.
        img = Image.new("L", (64, 64))
        img.putdata(
            [(x * 4 + y * 13) % 256 for y in range(64) for x in range(64)]
        )
        img.convert("RGB").save(dest)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    bounds = [(0.0, 2.0), (2.0, 4.0)]
    metrics = v2v._measure_windows(tmp_path / "source.mp4", bounds, tmp_path)
    assert len(metrics) == 2
    assert all(m.readable for m in metrics)
    assert all(m.sharpness > 0.0 for m in metrics)
    assert all(m.histogram is not None for m in metrics)

    # Failure path: unreadable windows are flagged dead, never raised.
    metrics = v2v._measure_windows(tmp_path / "fail.mp4", bounds, tmp_path)
    assert all(not m.readable for m in metrics)
    assert all(score.dead for score in v2v._window_scores(metrics))


def test_pick_top_windows_strict_cap_bookends_and_chronology() -> None:
    # 33 windows over 92 s (the gon_pitou_full shape), uniform scores: the cap
    # stays STRICT, the story bookends (first + last) are kept and the result
    # is in strict chronological order.
    bounds = v2v._clean_boundaries(
        [2.75 * i for i in range(1, 34)], 92.0, 2.5, 5.0
    )
    assert len(bounds) == 33
    scores = [v2v._WindowScore(1.0, False)] * len(bounds)
    picked = v2v._pick_top_windows(bounds, scores, 14)
    assert len(picked) == 14
    assert picked[0] == bounds[0]
    assert picked[-1] == bounds[-1]
    assert picked == sorted(picked, key=lambda window: window[0])


def test_pick_top_windows_never_forces_dead_windows() -> None:
    # Fewer ALIVE windows than the cap: the selection yields the alive ones
    # only — dead/blurry scenes are never forced in to fill the quota.
    # (2.5 s windows on purpose: the 7 alive windows cover 17.5 s, so the
    # minimum-guarantee floors — 4 windows / 15 s — are already met and the
    # backfill must NOT force any dead window in.)
    bounds = [(i * 2.5, i * 2.5 + 2.5) for i in range(10)]
    scores = [v2v._WindowScore(1.0, False)] * len(bounds)
    scores[3] = v2v._WindowScore(-1.0, True)
    scores[5] = v2v._WindowScore(-1.0, True)
    scores[7] = v2v._WindowScore(-1.0, True)
    picked = v2v._pick_top_windows(bounds, scores, 14)
    assert len(picked) == 7  # 10 windows - 3 dead: the alive ones only
    dead_windows = {bounds[3], bounds[5], bounds[7]}
    assert not (dead_windows & set(picked))


def test_pick_top_windows_backfills_minimum_on_dark_sources() -> None:
    # ProjectManifest rejects fewer than 4 scenes (and target_duration_sec
    # >= 15 s): a very dark source whose alive set is tiny must still yield
    # at least _MIN_PICK_WINDOWS windows covering _MIN_PICK_TOTAL_SEC seconds.
    # Backfill order: alive windows first, then dead ones (they score -1.0),
    # best-scored first, separation relaxed.
    bounds = [(i * 5.0, i * 5.0 + 5.0) for i in range(8)]  # 8 x 5 s = 40 s span
    scores = [v2v._WindowScore(-1.0, True)] * len(bounds)
    scores[1] = v2v._WindowScore(1.5, False)
    scores[6] = v2v._WindowScore(1.2, False)
    picked = v2v._pick_top_windows(bounds, scores, 14)
    assert len(picked) == 4  # floors met exactly: 4 x 5 s = 20 s >= 15 s
    assert bounds[1] in picked and bounds[6] in picked  # the alive ones win
    assert picked == sorted(picked, key=lambda window: window[0])


def test_pick_top_windows_backfill_never_exceeds_cap() -> None:
    # The cap stays STRICT even against the minimum guarantee: with short
    # 2 s windows the 15 s floor is unreachable, but the backfill must stop
    # exactly at max_segments.
    bounds = [(i * 2.0, i * 2.0 + 2.0) for i in range(8)]  # 16 s span
    scores = [v2v._WindowScore(-1.0, True)] * len(bounds)
    scores[1] = v2v._WindowScore(1.5, False)
    picked = v2v._pick_top_windows(bounds, scores, 4)
    assert len(picked) == 4  # cap stops the backfill at max_segments


def test_pick_top_windows_no_backfill_for_short_sources() -> None:
    # Sources shorter than _MIN_PICK_TOTAL_SEC can never reach the 15 s
    # floor: the guarantee is skipped and the pick stays as small as the
    # alive set (bookends + greedy only).
    bounds = [(i * 2.0, i * 2.0 + 2.0) for i in range(6)]  # 12 s span < 15 s
    scores = [v2v._WindowScore(-1.0, True)] * len(bounds)
    scores[0] = v2v._WindowScore(1.0, False)
    picked = v2v._pick_top_windows(bounds, scores, 14)
    assert picked == [bounds[0]]  # span < 15 s: no backfill


def test_pick_top_windows_respects_minimum_separation() -> None:
    # Tight 0.6 s windows (midpoints 0.6 s apart): picks must never cluster —
    # every pair of chosen windows stays >= _MIN_PICK_SEPARATION_SEC apart.
    bounds = [(round(i * 0.6, 3), round(i * 0.6 + 0.6, 3)) for i in range(10)]
    scores = [v2v._WindowScore(1.0, False)] * len(bounds)
    picked = v2v._pick_top_windows(bounds, scores, 10)
    midpoints = [(start + stop) / 2.0 for start, stop in picked]
    for i, left in enumerate(midpoints):
        for right in midpoints[i + 1 :]:
            assert abs(left - right) >= v2v._MIN_PICK_SEPARATION_SEC


def test_pick_top_windows_all_dead_falls_back_to_something() -> None:
    # A genuinely dark/blurry source: every window dead still yields a
    # chronological, capped selection rather than exporting nothing.
    bounds = [(float(i), float(i + 2)) for i in range(0, 20, 2)]
    scores = [v2v._WindowScore(-1.0, True)] * len(bounds)
    picked = v2v._pick_top_windows(bounds, scores, 14)
    assert 0 < len(picked) <= 14
    assert picked == sorted(picked, key=lambda window: window[0])
    assert picked[0] == bounds[0]
    assert picked[-1] == bounds[-1]


def test_select_top_windows_fast_path_skips_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bounds = [(float(i), float(i + 2)) for i in range(0, 10, 2)]

    def explode(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("must not extract frames on the fast path")

    monkeypatch.setattr(v2v, "_measure_windows", explode)
    # No cap (<= 0) and cap >= window count both return the bounds untouched.
    assert v2v._select_top_windows(tmp_path / "s.mp4", bounds, 0) is bounds
    assert v2v._select_top_windows(tmp_path / "s.mp4", bounds, 5) is bounds
    assert v2v._select_top_windows(tmp_path / "s.mp4", bounds, 10) is bounds


def test_select_top_windows_scores_and_keeps_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8 windows, window 3 unreadable (dead): bookends 0 + 7 plus the three
    # highest-scoring alive windows win; the dead window never appears.
    bounds = [(float(i), float(i + 2)) for i in range(0, 16, 2)]
    metrics = [
        v2v._WindowMetrics(sharpness=100.0 * (i + 1), luma=128.0, histogram=None, readable=True)
        for i in range(8)
    ]
    metrics[3] = v2v._WindowMetrics(0.0, 0.0, None, False)
    monkeypatch.setattr(v2v, "_measure_windows", lambda *a, **k: metrics)
    picked = v2v._select_top_windows(tmp_path / "s.mp4", bounds, 5)
    assert len(picked) == 5
    assert picked[0] == bounds[0] and picked[-1] == bounds[7]
    assert bounds[3] not in picked
    assert picked == sorted(picked, key=lambda window: window[0])


def test_topk_dynamic_separation_balances_coverage() -> None:
    # 8 x 2 s windows (span 16 s), cap 4: dynamic_sep = max(1.0, 16/4*0.6) =
    # 2.4 s. Scores peak at windows 5/6 (the "best visual moment" the old
    # fixed 1.0 s separation stacked onto). Bookends 0/7 + pass 1 under 2.4 s
    # spread the picks: 5 (mid 11) joins, 6 (mid 13, only 2 s from 15) and 4
    # (only 2 s from 11) are rejected, 3 (mid 7) fills the last slot.
    bounds = [(float(2 * i), float(2 * i + 2)) for i in range(8)]
    scores = [
        v2v._WindowScore(score=float(i), dead=False) for i in range(8)
    ]
    scores[5] = v2v._WindowScore(score=7.5, dead=False)
    scores[6] = v2v._WindowScore(score=7.4, dead=False)
    picked = v2v._pick_top_windows(bounds, scores, 4)
    # {0, 3, 5, 7} -> starts [0, 6, 10, 14]: coverage across the whole span,
    # not 5 consecutive scenes around the peak.
    assert [start for start, _ in picked] == [0.0, 6.0, 10.0, 14.0]
    assert bounds[6] not in picked  # clustered next to bookend 7 under 2.4 s


def test_topk_second_pass_relaxes_separation_to_fill_slots() -> None:
    # 10 x 4 s windows (span 40 s), cap 5: dynamic_sep = max(1.0, 40/5*0.6) =
    # 4.8 s. Only windows {0, 1, 2, 9} are alive; 1 scores below 2 (the fill
    # pass must rescue it, not drop it). Bookends 0/9; pass 1 takes 2 (mid 10,
    # 8 s from bookend 0) but rejects 1 (mid 6, only 4 s from bookend 0 <
    # 4.8 s); pass 2 relaxes to the 1.0 s floor and rescues 1.
    bounds = [(float(4 * i), float(4 * i + 4)) for i in range(10)]
    scores = [v2v._WindowScore(score=-1.0, dead=True) for _ in range(10)]
    scores[0] = v2v._WindowScore(score=1.0, dead=False)
    scores[9] = v2v._WindowScore(score=5.0, dead=False)
    scores[2] = v2v._WindowScore(score=4.0, dead=False)
    scores[1] = v2v._WindowScore(score=3.0, dead=False)
    picked = v2v._pick_top_windows(bounds, scores, 5)
    # {0, 1, 2, 9} -> starts [0, 4, 8, 36]: the relaxed floor fills the slot
    # the dynamic separation would have left empty.
    assert [start for start, _ in picked] == [0.0, 4.0, 8.0, 36.0]


def test_segment_source_video_exports_only_top_k_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end: 12 cleaned windows over 24 s, max_segments=5, three windows
    # dead. Only the five winners are exported (segments, frames and whisper),
    # in strict chronological order — dead/blurry trams never reach the reel.
    assert inspect.signature(v2v.segment_source_video).parameters["max_segments"].default == 14
    project = tmp_path / "proj"
    source_dir = project / "00_source"
    source_dir.mkdir(parents=True)
    (source_dir / "source.mp4").write_bytes(b"x")
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: 24.0)
    monkeypatch.setattr(v2v, "_detect_scene_cuts", lambda p, t, d: [2.0 * i for i in range(1, 12)])
    monkeypatch.setattr(v2v, "_load_whisper", lambda settings: object())
    # Deterministic quality: sharpness grows with the window index; windows
    # 2, 5 and 9 are unreadable (dead).
    metrics = [
        v2v._WindowMetrics(sharpness=100.0 * (i + 1), luma=128.0, histogram=None, readable=True)
        for i in range(12)
    ]
    for dead_index in (2, 5, 9):
        metrics[dead_index] = v2v._WindowMetrics(0.0, 0.0, None, False)
    monkeypatch.setattr(v2v, "_measure_windows", lambda *a, **k: metrics)
    exported: list[float] = []
    transcribed: list[float] = []
    frames: list[str] = []

    def fake_export_segment(
        source: Path, dest: Path, start: float, length: float, *, aspect_ratio: str = "9:16"
    ) -> None:
        exported.append(start)
        dest.write_bytes(b"seg")

    monkeypatch.setattr(v2v, "_export_segment", fake_export_segment)

    def fake_export_frame(video: Path, dest: Path, length: float) -> None:
        frames.append(video.name)
        dest.write_bytes(b"frame")

    monkeypatch.setattr(v2v, "_export_frame", fake_export_frame)
    monkeypatch.setattr(
        v2v,
        "_transcribe_segment",
        lambda source, start, length, *, model: transcribed.append(start) or "",
    )

    segments = v2v.segment_source_video(
        project, describe_visuals=False, max_segments=5, min_seg_sec=1.6
    )
    # Balanced Top-K: bookends 0 and 11, dynamic_sep = max(1.0, 24/5*0.6) =
    # 2.88 s. Pass 1 spreads the picks: 10 (mid 21) is only 2 s from bookend
    # 11 (mid 23) -> rejected; 8, 6 and 4 fill the remaining slots under the
    # dynamic separation -> winners 0, 4, 6, 8, 11. The old fixed 1.0 s
    # separation stacked 7/8/10 around the peak (the gon_vs_pitou_v3
    # clustering pathology); the dynamic value forces coverage instead.
    assert exported == [0.0, 8.0, 12.0, 16.0, 22.0]
    assert transcribed == [0.0, 8.0, 12.0, 16.0, 22.0]  # whisper over winners only
    assert frames == ["seg_01.mp4", "seg_02.mp4", "seg_03.mp4", "seg_04.mp4", "seg_05.mp4"]
    assert len(segments) == 5
    assert [segment["index"] for segment in segments] == [1, 2, 3, 4, 5]
    assert all(segment["duration_sec"] == 2.0 for segment in segments)
    # Only five winners exported: no seg_06..seg_12, no frames beyond them.
    assert not (source_dir / "seg_06.mp4").exists()
    assert not (source_dir / "frame_06.png").exists()


def test_segment_source_video_92s_long_source_keeps_segments_within_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bloque 7 (Gon vs Pitou, 1:32): a full 92 s source must segment with the
    # new DEFAULT cap (14) into short cuts only - never a segment longer than
    # the 5.0 s effective cap, even where the trailing remainder or the stride
    # cap would be tempted to stretch one.
    assert inspect.signature(v2v.segment_source_video).parameters["max_segments"].default == 14
    project = tmp_path / "proj"
    source_dir = project / "00_source"
    source_dir.mkdir(parents=True)
    (source_dir / "source.mp4").write_bytes(b"x")
    duration = 92.0
    # Cuts every 2.75 s (binary-exact, inside the 2.5-5.0 s band): 33 cuts.
    # The trailing 1.25 s remainder folds back into the last 2.75 s segment
    # (4.0 s).
    cuts = [2.75 * i for i in range(1, 34)]  # 2.75 .. 90.75
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: duration)
    monkeypatch.setattr(v2v, "_detect_scene_cuts", lambda p, threshold, d: cuts)
    monkeypatch.setattr(v2v, "_load_whisper", lambda settings: object())
    exported: list[tuple[float, float]] = []
    aspects: list[str] = []

    def fake_export_segment(
        source: Path, dest: Path, start: float, length: float, *, aspect_ratio: str = "9:16"
    ) -> None:
        exported.append((start, length))
        aspects.append(aspect_ratio)
        dest.write_bytes(b"seg")

    monkeypatch.setattr(v2v, "_export_segment", fake_export_segment)
    monkeypatch.setattr(
        v2v, "_export_frame", lambda video, dest, length: dest.write_bytes(b"frame")
    )
    monkeypatch.setattr(v2v, "_transcribe_segment", lambda source, start, length, *, model: "")

    # describe_visuals=False: these tests cover segmentation mechanics only;
    # the Bloque 8 vision pass is mocked in tests/test_vision_v2v.py.
    # Explicit max_segments=40 keeps the whole source: with 33 cleaned
    # segments the stride cap never fires, so the exports stay contiguous and
    # cover the full 92 s within the 5.0 s cap.
    segments = v2v.segment_source_video(
        project, aspect_ratio="16:9", describe_visuals=False, max_segments=40
    )
    assert set(aspects) == {"16:9"}  # the project aspect reaches every segment export
    assert len(segments) <= 40
    assert all(segment["duration_sec"] <= 5.0 for segment in segments)
    assert sum(segment["duration_sec"] for segment in segments) == 92.0
    # Full source coverage, in order: the exported windows chain without gaps.
    cursor = 0.0
    for start, length in exported:
        assert start == cursor
        cursor += length
    assert cursor == 92.0


def test_segment_source_video_exports_segments_and_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    source_dir = project / "00_source"
    source_dir.mkdir(parents=True)
    (source_dir / "source.mp4").write_bytes(b"x")
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: 10.0)
    monkeypatch.setattr(
        v2v, "_detect_scene_cuts", lambda p, threshold, duration: [2.5, 5.0, 7.5]
    )
    monkeypatch.setattr(v2v, "_load_whisper", lambda settings: object())
    exported: list[tuple[float, float]] = []
    frames: list[tuple[str, float]] = []
    aspects: list[str] = []

    def fake_export_segment(
        source: Path, dest: Path, start: float, length: float, *, aspect_ratio: str = "9:16"
    ) -> None:
        exported.append((start, length))
        aspects.append(aspect_ratio)
        dest.write_bytes(b"seg")

    def fake_export_frame(video: Path, dest: Path, length: float) -> None:
        frames.append((video.name, length))
        dest.write_bytes(b"frame")

    monkeypatch.setattr(v2v, "_export_segment", fake_export_segment)
    monkeypatch.setattr(v2v, "_export_frame", fake_export_frame)
    monkeypatch.setattr(
        v2v,
        "_transcribe_segment",
        lambda source, start, length, *, model: "hola mundo",
    )

    # describe_visuals=False: segmentation mechanics only (vision is mocked
    # in tests/test_vision_v2v.py).
    segments = v2v.segment_source_video(project, describe_visuals=False)
    assert len(segments) == 4
    assert [segment["index"] for segment in segments] == [1, 2, 3, 4]
    assert all(segment["duration_sec"] == 2.5 for segment in segments)
    assert segments[0]["source_clip_path"] == "00_source/seg_01.mp4"
    assert segments[3]["source_frame_path"] == "00_source/frame_04.png"
    assert all(segment["transcript_hint"] == "hola mundo" for segment in segments)
    assert exported == [(0.0, 2.5), (2.5, 2.5), (5.0, 2.5), (7.5, 2.5)]
    assert set(aspects) == {"9:16"}  # default project aspect, no explicit override
    # Each representative frame is picked from 4 candidates (20/40/60/80%)
    # inside seg_XX.mp4, whose own timeline starts at 0: _export_frame
    # receives the segment LENGTH and derives every seek from it, so the
    # source time never leaks in (a source-time seek would land past the
    # segment's end for every segment after the first - ffmpeg exits 0
    # writing nothing).
    assert frames[0][0] == "seg_01.mp4"
    assert all(length == pytest.approx(2.5) for _, length in frames)
    assert (source_dir / "seg_01.mp4").is_file()
    assert (source_dir / "frame_04.png").is_file()


def test_segment_source_video_requires_fetched_source(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="fetch_source_video"):
        v2v.segment_source_video(tmp_path / "proj")


def test_export_segment_is_silent_16fps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    v2v._export_segment(Path("src.mp4"), Path("dest.mp4"), 1.5, 2.5)
    command = commands[0]
    assert command[0] == "ffmpeg"
    # Bloque 7: the source audio NEVER reaches the segment (-an) and the
    # export runs at Wan VACE's native 16 fps.
    assert "-an" in command
    assert command[command.index("-r") + 1] == "16"
    assert command[command.index("-ss") + 1] == "1.500"
    assert command[command.index("-t") + 1] == "2.500"
    assert command[-1] == "dest.mp4"
    # Native 9:16 crop by default: no stretching, anchor-aware crop to 720x1280.
    assert command[command.index("-vf") + 1] == (
        "scale=720:1280:force_original_aspect_ratio=increase,"
        "crop=720:1280:(iw-ow)/2:0,setsar=1"
    )


def test_export_segment_crops_16_9_and_rejects_unknown_aspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    v2v._export_segment(
        Path("src.mp4"), Path("dest.mp4"), 0.0, 2.5, aspect_ratio="16:9"
    )
    command = commands[0]
    assert command[command.index("-vf") + 1] == (
        "scale=1280:720:force_original_aspect_ratio=increase,"
        "crop=1280:720:(iw-ow)/2:0,setsar=1"
    )
    with pytest.raises(ValueError, match="unsupported aspect_ratio"):
        v2v._crop_filter("1:1")


@pytest.mark.parametrize(
    ("aspect", "anchor", "x_expr"),
    [
        ("9:16", "left", "0"),
        ("9:16", "center", "(iw-ow)/2"),
        ("9:16", "right", "iw-ow"),
        ("16:9", "left", "0"),
        ("16:9", "center", "(iw-ow)/2"),
        ("16:9", "right", "iw-ow"),
    ],
)
def test_crop_filter_honors_anchor(aspect: str, anchor: str, x_expr: str) -> None:
    """The horizontal crop offset is anchor-driven in BOTH aspect branches:
    'left' pins the frame edge, 'right' the opposite edge, 'center' the
    symmetric midpoint (the historical behavior)."""
    width, height = ("720", "1280") if aspect == "9:16" else ("1280", "720")
    assert v2v._crop_filter(aspect, anchor=anchor) == (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}:{x_expr}:0,setsar=1"
    )


def test_crop_filter_defaults_to_center_anchor() -> None:
    """Backward compatibility: callers that pass no anchor (segment_source_video,
    _measure_windows, old manifests) keep the symmetric center crop."""
    assert v2v._crop_filter("9:16") == v2v._crop_filter("9:16", anchor="center")
    assert v2v._crop_filter("16:9") == v2v._crop_filter("16:9", anchor="center")


def test_crop_filter_rejects_unknown_anchor() -> None:
    with pytest.raises(ValueError, match="unsupported crop_anchor"):
        v2v._crop_filter("9:16", anchor="diagonal")


def test_export_segment_passes_crop_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))
    v2v._export_segment(
        Path("src.mp4"), Path("dest.mp4"), 0.0, 2.5, crop_anchor="left"
    )
    command = commands[0]
    assert command[command.index("-vf") + 1] == (
        "scale=720:1280:force_original_aspect_ratio=increase,"
        "crop=720:1280:0:0,setsar=1"
    )


def test_transcribe_segment_deletes_temp_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        # A real silent mono 16 kHz wav so the soundfile decode path works.
        sf.write(command[-1], np.zeros(1600, dtype=np.float32), 16000)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))

    class _FakeModel:
        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, Any]:
            # Regression: faster-whisper must receive a decoded float32
            # ndarray, never a file path — its built-in PyAV decoder raises
            # TypeError on av.open(..., metadata_errors=...) with the
            # installed av build (same workaround as subtitles.py).
            assert isinstance(audio, np.ndarray)
            assert audio.dtype == np.float32
            # VAD skips silence (silent segments keep an empty hint instead
            # of hallucinating speech) and condition_on_previous_text=False
            # stops the hallucination loop short windows feed on themselves.
            assert kwargs == {"vad_filter": True, "condition_on_previous_text": False}
            return (
                iter([SimpleNamespace(text="  hola mundo "), SimpleNamespace(text="que tal")]),
                None,
            )

    hint = v2v._transcribe_segment(Path("src.mp4"), 0.0, 2.0, model=_FakeModel())
    assert hint == "hola mundo que tal"
    command = commands[0]
    # The transcript hint wav is mono 16 kHz (whisper's native rate).
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    wav = Path(command[-1])
    assert not wav.exists()
    assert not wav.parent.exists()


def test_export_frame_raises_when_ffmpeg_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ffmpeg can exit 0 without writing the PNG when the -ss seek lands past
    # the end of the input. A silent no-op here once shipped a project with 35
    # missing source frames (every keyframe fell back to the cast-portrait
    # path), so a missing output file must fail loudly instead.
    monkeypatch.setattr(
        v2v,
        "subprocess",
        SimpleNamespace(
            run=lambda command, **kwargs: SimpleNamespace(returncode=0, stderr="")
        ),
    )
    dest = tmp_path / "frame_01.png"
    with pytest.raises(RuntimeError, match="no file"):
        v2v._export_frame(tmp_path / "seg_01.mp4", dest, 0.875)
    assert not dest.exists()


def test_export_frame_returns_winning_candidate_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # _export_frame reports WHICH of the four candidates won (20/40/60/80% of
    # the segment) so segment_source_video can map the kept frame back to its
    # SOURCE timestamp and the Bloque 8 VLM pass can re-extract that exact
    # moment UNCROPPED (gon_vs_pitou_v4: the cropped on-disk frames hid
    # Kite's head and Adult Gon's body from the vision pass).
    def fake_run_tool(command: list[str], what: str) -> str:
        Path(command[-1]).write_bytes(b"frame")
        return ""

    def fake_score(path: Path) -> tuple[float, float]:
        # candidate_1 is the sharpest visible frame -> the 40% candidate wins.
        if path.name == "candidate_1.png":
            return (50.0, 128.0)
        return (10.0, 128.0)

    monkeypatch.setattr(v2v, "_run_tool", fake_run_tool)
    monkeypatch.setattr(v2v, "_score_frame", fake_score)

    dest = tmp_path / "frame_01.png"
    ratio = v2v._export_frame(tmp_path / "seg_01.mp4", dest, 2.5)

    assert ratio == v2v._FRAME_CANDIDATE_RATIOS[1]
    assert ratio in v2v._FRAME_CANDIDATE_RATIOS
    assert dest.read_bytes() == b"frame"


def test_export_full_frames_for_vlm_extracts_uncropped_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The VLM pass sees the FULL source aspect: no -vf crop filter may appear
    # (the 9:16 center crop is exactly what hid Kite's head and Adult Gon's
    # silhouette), and each frame lands at its winning timestamp in the
    # caller's temporary directory.
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    dest_dir = tmp_path / "vlm"
    dest_dir.mkdir()
    commands: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: Any) -> Any:
        commands.append(list(command))
        Path(command[-1]).write_bytes(b"full")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(v2v, "subprocess", SimpleNamespace(run=fake_run))

    paths = v2v._export_full_frames_for_vlm(source, [1.0, 3.5], dest_dir)

    assert [p.name for p in paths] == ["full_00.png", "full_01.png"]
    assert all(p.read_bytes() == b"full" for p in paths)
    assert all(p.parent == dest_dir for p in paths)
    for command in commands:
        assert command[0] == "ffmpeg"
        assert "-vf" not in command  # UNCROPPED: never the project-aspect crop
        assert command[command.index("-ss") + 1] in {"1.000", "3.500"}


def test_export_full_frames_for_vlm_falls_back_to_cropped_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One unreadable timestamp must never abort segmentation: the cropped
    # on-disk frame is the per-frame fallback.
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    dest_dir = tmp_path / "vlm"
    dest_dir.mkdir()
    fallback = tmp_path / "frame_01.png"
    fallback.write_bytes(b"cropped")

    monkeypatch.setattr(
        v2v,
        "subprocess",
        SimpleNamespace(
            run=lambda command, **kwargs: SimpleNamespace(returncode=1, stderr="boom")
        ),
    )

    paths = v2v._export_full_frames_for_vlm(
        source, [1.0, 3.5], dest_dir, fallback_paths=[fallback, fallback]
    )
    assert paths == [fallback, fallback]


def test_export_full_frames_for_vlm_fails_loudly_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No fallback available and ffmpeg failed: a silent no-op here would ship
    # a vision pass over missing frames, so the call fails loudly.
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    dest_dir = tmp_path / "vlm"
    dest_dir.mkdir()

    monkeypatch.setattr(
        v2v,
        "subprocess",
        SimpleNamespace(
            run=lambda command, **kwargs: SimpleNamespace(returncode=1, stderr="boom")
        ),
    )

    with pytest.raises(RuntimeError, match="full-frame VLM export failed"):
        v2v._export_full_frames_for_vlm(source, [1.0], dest_dir)


# ---------------------------------------------------------------------------
# Bloque 7: Wan VACE workflow patching (against the REAL workflow JSON)
# ---------------------------------------------------------------------------


def test_vace_frame_length_clamps_to_25_81() -> None:
    assert comfy.vace_frame_length(2.5) == 41  # round(2.5*16)+1
    assert comfy.vace_frame_length(0.5) == 25  # 9 frames -> clamped up
    assert comfy.vace_frame_length(10.0) == 81  # 161 frames -> clamped down


def test_patch_vace_workflow_fast_route_keeps_causvid_defaults() -> None:
    original = comfy.load_workflow("wan_vace_v2v_api.json")
    original_snapshot = json.dumps(original, sort_keys=True)
    patched = comfy.patch_vace_workflow(
        original,
        video="seg_01.mp4",
        image="frame_01.png",
        motion_prompt="slow push-in on the face",
        width=544,
        height=960,
        duration_sec=2.5,
        seed=12345,
        hq=False,
    )
    assert patched[_single(patched, "LoadVideo")]["inputs"]["file"] == "seg_01.mp4"
    assert patched[_single(patched, "LoadImage")]["inputs"]["image"] == "frame_01.png"
    vace = _single(patched, "WanVaceToVideo")
    assert patched[vace]["inputs"]["width"] == 544
    assert patched[vace]["inputs"]["height"] == 960
    assert patched[vace]["inputs"]["length"] == 41
    positive = comfy._link_target(patched[vace]["inputs"]["positive"])
    assert positive is not None
    assert patched[positive]["inputs"]["text"] == comfy.VACE_MOTION_PREFIX + "slow push-in on the face"
    ksampler = _single(patched, "KSampler")
    assert patched[ksampler]["inputs"]["seed"] == 12345
    # Fast route: the workflow's own 4-step / CFG 1.0 CausVid defaults survive.
    assert patched[ksampler]["inputs"]["steps"] == 4
    assert patched[ksampler]["inputs"]["cfg"] == 1
    lora = _single(patched, "LoraLoader")
    # The fast route leaves the workflow's own CausVid strengths untouched.
    assert patched[lora]["inputs"]["strength_model"] == original[lora]["inputs"]["strength_model"]
    assert patched[lora]["inputs"]["strength_clip"] == original[lora]["inputs"]["strength_clip"]
    # The loaded workflow is never mutated in place.
    assert json.dumps(original, sort_keys=True) == original_snapshot


def test_patch_vace_workflow_hq_disables_causvid_and_boosts_sampler() -> None:
    patched = comfy.patch_vace_workflow(
        comfy.load_workflow("wan_vace_v2v_api.json"),
        video="seg.mp4",
        image="frame.png",
        motion_prompt="slow pan",
        width=720,
        height=1280,
        duration_sec=6.0,
        seed=777,
        hq=True,
    )
    ksampler = _single(patched, "KSampler")
    assert patched[ksampler]["inputs"]["steps"] == 20
    assert patched[ksampler]["inputs"]["cfg"] == 6.0
    assert patched[ksampler]["inputs"]["seed"] == 777
    lora = _single(patched, "LoraLoader")
    assert patched[lora]["inputs"]["strength_model"] == 0.0
    assert patched[lora]["inputs"]["strength_clip"] == 0.0
    vace = _single(patched, "WanVaceToVideo")
    assert patched[vace]["inputs"]["length"] == 81  # 6s * 16 + 1 clamped to 81


def test_resolve_vace_clip_size_aspect_and_hq() -> None:
    manifest = ProjectManifest.model_validate(make_manifest())
    assert comfy._resolve_vace_clip_size(manifest, None, None, False) == (544, 960)
    assert comfy._resolve_vace_clip_size(manifest, None, None, True) == (720, 1280)
    wide = ProjectManifest.model_validate(make_manifest(aspect_ratio="16:9"))
    assert comfy._resolve_vace_clip_size(wide, None, None, False) == (960, 544)
    assert comfy._resolve_vace_clip_size(wide, None, None, True) == (1280, 720)
    # Explicit sizes always win.
    assert comfy._resolve_vace_clip_size(manifest, 100, 200, True) == (100, 200)


# ---------------------------------------------------------------------------
# Bloque 7: v2v keyframe rendering (Qwen Edit over the source frame)
# ---------------------------------------------------------------------------


def test_v2v_keyframe_prompt_normal_branch_is_pure_translation() -> None:
    """Root-cause fix (gon_vs_pitou_v5): the old prompt injected ~300 words
    of T2I text (the Gemini image_prompt + character_profiles with clothing
    and androgynous traits) and Qwen Edit IGNORED picture 1, inventing an
    alternate cast and location (castillos, cabezotas en ventanas de piedra,
    Pitou as a man). The normal-character branch is now a pure shot-for-shot
    translation of picture 1: composition, framing, zoom, pose, apparent age,
    gender, hairstyle, clothing and background are preserved literally."""
    prompt = comfy._v2v_keyframe_prompt(landscape=False, portraits=0)
    assert (
        "Transform the 2D anime frame in picture 1 into a photorealistic "
        "35mm live-action movie still in vertical 9:16 framing. Strictly "
        "preserve picture 1's exact composition, camera angle, zoom level, "
        "pose, facial expression, apparent age and gender, hairstyle, "
        "clothing, lighting, shadows, and background without zooming out, "
        "reframing, or adding any objects." in prompt
    )
    assert (
        "Cleanly erase any subtitle text at the bottom. Replace 100% of the "
        "2D anime cel-shaded drawing style with realistic human skin pores, "
        "real individual hair strands, natural-sized human eyes, real fabric "
        "textures, and 35mm cinema film grain." in prompt
    )
    # portraits=0: NO picture-2 clause — referencing a portrait that was
    # never uploaded made Qwen Edit hallucinate a second person.
    assert "picture 2" not in prompt.lower()
    # The old T2I scaffolding is gone for good.
    assert "Scene and character context" not in prompt
    assert "Character appearance anchor" not in prompt
    assert "FACING LOCK" not in prompt
    assert "Translate the 2D anime frame" not in prompt
    assert "Single unified 35mm cinema film frame" not in prompt


def test_v2v_keyframe_prompt_picture_clause_matches_uploaded_portraits() -> None:
    # portraits=1: ONLY the facial identity comes from picture 2 — framing,
    # pose, expression, clothing and lighting stay pinned to picture 1 (the
    # scene_06 split-screen failure: matching "attire" too let Qwen Edit
    # restyle the whole frame around the portrait).
    one = comfy._v2v_keyframe_prompt(landscape=False, portraits=1)
    assert (
        "Use ONLY the facial identity of the real actor in picture 2 while "
        "keeping picture 1's exact framing, pose, expression, clothing, and "
        "lighting." in one
    )
    assert "picture 3" not in one
    # portraits=2: both performers are referenced (picture 2 AND picture 3).
    two = comfy._v2v_keyframe_prompt(landscape=False, portraits=2)
    assert (
        "Use ONLY the facial identities of the real actors in picture 2 and "
        "picture 3 while keeping picture 1's exact framing, pose, expression, "
        "clothing, and lighting." in two
    )
    # The old attire/age/gender-matching clause is gone.
    assert "Match ONLY the facial identity" not in one
    assert "Match ONLY the facial identity" not in two


def test_v2v_safe_negative_blocks_2d_artifacts_and_text() -> None:
    """The v2v route names its known failure modes explicitly (it is the ONLY
    negative the v2v route uses — the classic routes stay empty): the 2D->real
    translation itself (2d/anime/lineart/cel shading/flat color), the
    split-screen diptych, the doll-face/oversized-eyes artifact, burned-in
    text, the physical-camera artifacts (Cinema v7: the stamped previs
    clause leaked 'camera' wording and the models rendered film crews into
    the keyframes) and the adult_gon_vs_meruem v3 collage family (boxing
    gloves on a bare-knuckle cast, split collages, inset faces, floating
    disembodied heads, duplicate characters). scene_06 came out a
    split-screen diptych with Pixar eyes; the gon_vs_pitou_v5 keyframes kept
    2D faces pasted onto the translation. The asta_yuno_vs_licht plates grew
    clapperboards and movie slates from the prompts' "cinema"/"location
    plate" jargon, so the physical film-production objects are named too."""
    assert comfy.V2V_SAFE_NEGATIVE == (
        "2d, anime, anime face, lineart, cel shading, flat color, cartoon, "
        "illustration, drawing, 3d cgi, split screen, diptych, collage, two "
        "panels, oversized eyes, doll face, subtitles, watermark, text, "
        "boxing gloves, split collage, inset face, floating disembodied head, "
        "duplicate character, clapperboard, movie slate, clapboard, film "
        "slate, director board, camera, cinema camera, tripod, film crew, "
        "production equipment"
    )


def test_v2v_keyframe_prompt_every_branch_pins_framing_and_forbids_new_objects() -> None:
    # Qwen Edit kept zooming out and inventing background objects that were
    # not in the source frame: every branch pins composition/zoom and the
    # no-new-objects rule in its own wording.
    for portraits in (0, 1, 2):
        prompt = comfy._v2v_keyframe_prompt(landscape=False, portraits=portraits)
        assert "zoom level" in prompt
        assert "without zooming out, reframing, or adding any objects" in prompt
    env = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, has_characters=False
    )
    assert "zoom level" in env
    assert "without adding or changing any objects" in env
    faceless = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, scene_prompt="faceless specter, no head"
    )
    assert "zoom level" in faceless
    assert "without adding any objects, changing the location" in faceless


def test_v2v_keyframe_prompt_landscape_framing() -> None:
    prompt = comfy._v2v_keyframe_prompt(landscape=True, portraits=1)
    assert "widescreen 16:9 anamorphic framing" in prompt
    # portraits > 0: the formula pins picture 2 — the old addendum must not
    # duplicate it.
    assert (
        "Use ONLY the facial identity of the real actor in picture 2 while "
        "keeping picture 1's exact framing, pose, expression, clothing, and "
        "lighting." in prompt
    )
    assert "Picture 2 shows the live-action performer" not in prompt


def test_v2v_keyframe_prompt_faceless_branch_ignores_portraits() -> None:
    # The faceless branch is the exact silhouette string even when a portrait
    # was uploaded: demanding performer matching on a faceless shot is what
    # invented the extra face (the scene_08 sabotage). Faceless scenes never
    # take portraits on the render path (Fix 5a) — this pins the prompt too.
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=1, scene_prompt="faceless shadow specter, no head"
    )
    assert "Preserve picture 1's exact silhouette" in prompt
    assert "picture 2" not in prompt.lower()
    assert "Picture 2 shows the live-action performer" not in prompt


def test_v2v_keyframe_prompt_scene_prompt_is_never_injected() -> None:
    """Root cause (gon_vs_pitou_v5): scene.image_prompt joined the prompt as
    a "Scene and character context" T2I block and Qwen Edit used it to invent
    an alternate cast/scene. The scene prompt now ONLY drives faceless-marker
    detection; it is never injected as text."""
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        scene_prompt="  Gon vs Pitou, dark forest, Pain Madara hovering over "
        "ruined Konoha at night  ",
    )
    assert "Gon vs Pitou" not in prompt
    assert "dark forest" not in prompt
    assert "Pain Madara" not in prompt
    assert "Scene and character context" not in prompt
    # The scene prompt is still read for markers: a faceless marker in it
    # routes to the silhouette branch without injecting the text.
    faceless = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        scene_prompt=(
            "a faceless pitch-black shadow specter with no human facial "
            "features, white light whipping outward from the body"
        ),
    )
    assert "Preserve picture 1's exact silhouette" in faceless
    assert "pitch-black shadow specter" not in faceless
    assert "white light whipping outward" not in faceless


def test_v2v_keyframe_prompt_faceless_shot_skips_facial_formula() -> None:
    # A faceless specter image_prompt must NOT trigger any facial vocabulary:
    # that made Qwen Edit invent a human head with cartoon eyes on top of a
    # dark torso. The faceless branch is the exact dark-fantasy string.
    scene_prompt = (
        "a faceless pitch-black shadow specter with no human facial features, "
        "white light whipping outward from the body"
    )
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, scene_prompt=scene_prompt
    )
    assert (
        "Transform the 2D anime frame in picture 1 into a photorealistic "
        "35mm live-action dark-fantasy film still in vertical 9:16 framing. "
        "Preserve picture 1's exact silhouette, hair shape, pose, camera "
        "distance, zoom level, darkness, shadows, glowing aura highlights, "
        "and background without adding any objects, changing the location, "
        "or inventing extra faces. Cleanly erase any subtitle text at the "
        "bottom. Replace only the 2D cel-shaded style with realistic 35mm "
        "film grain, smoke, and light." in prompt
    )
    # Zero facial-preservation vocabulary in the faceless branch.
    assert "facial expression" not in prompt
    assert "eye color" not in prompt
    assert "NO adult beard or stubble" not in prompt
    # The scene text itself is never injected.
    assert "pitch-black shadow specter" not in prompt


@pytest.mark.parametrize(
    "marker",
    [
        "no visible human face",
        "no human facial features",
        "faceless",
        "no face",
        "torso-only",
        "no head",
    ],
)
def test_v2v_keyframe_prompt_detects_every_faceless_marker(marker: str) -> None:
    scene_prompt = f"extreme close-up: {marker}, dark aura only"
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, scene_prompt=scene_prompt
    )
    assert "Preserve picture 1's exact silhouette" in prompt
    assert "facial expression" not in prompt
    assert "eye color" not in prompt
    # The marker text itself is never injected.
    assert "dark aura only" not in prompt


def test_v2v_keyframe_prompt_pure_environment_shot_has_no_human_vocabulary() -> None:
    # Regression (gon_vs_pitou_v2 S02-S05/S07/S08): scenes with
    # character_refs == [] (pure environment / aura / energy shots) fell into
    # the human branch, whose performer wording made Qwen Edit hallucinate
    # people (a child in a tube, a chibi doll, a neon back) inside abstract
    # frames. The noun-negations that followed ("NO people, NO characters, NO
    # human bodies, NO silhouettes of strangers") backfired the same way —
    # the negated nouns became tokens the model drew anyway — so the branch
    # stays 100% POSITIVE: it describes the empty scene that must be there
    # and gives the model nothing to populate.
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, has_characters=False
    )
    lowered = prompt.lower()
    assert "human anatomy" not in lowered
    assert "build the performer" not in lowered
    assert "picture 2" not in lowered
    assert "performer" not in lowered
    # No noun-negation vocabulary at all: negated nouns draw the noun.
    assert "NO people" not in prompt
    assert "NO characters" not in prompt
    assert "NO human bodies" not in prompt
    assert "NO silhouettes" not in prompt
    assert "NO faces" not in prompt
    # The dedicated positive pure-shot wording is present, verbatim.
    assert (
        "Transform the 2D anime frame in picture 1 into a photorealistic "
        "35mm live-action film still in vertical 9:16 framing. Pure "
        "uninhabited empty environment and atmosphere only. Preserve "
        "picture 1's exact composition, camera distance, zoom level, "
        "lighting, shadows, and energy effects without adding or changing "
        "any objects. Cleanly erase any subtitle text at the bottom. "
        "Replace only the 2D cel-shaded art style with realistic textures, "
        "volumetric smoke, and 35mm film grain." in prompt
    )
    # No character-orientation vocabulary in a people-free shot.
    assert "FACING LOCK" not in prompt
    assert "facial expression" not in lowered


def test_v2v_keyframe_prompt_pure_environment_landscape_framing() -> None:
    prompt = comfy._v2v_keyframe_prompt(
        landscape=True,
        portraits=0,
        scene_prompt="vast dark cavernous concrete hall",
        has_characters=False,
    )
    assert "widescreen 16:9 anamorphic framing" in prompt
    # The scene text is never injected, even on the environment branch.
    assert "vast dark cavernous concrete hall" not in prompt


def test_v2v_keyframe_prompt_pure_environment_wins_over_faceless_marker() -> None:
    # character_refs == [] is authoritative: even a faceless-marker
    # image_prompt gets the people-free environment branch (no
    # silhouette-casting wording that implies a body to preserve).
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        scene_prompt="faceless dark aura, no head visible",
        has_characters=False,
    )
    assert "Pure uninhabited empty environment" in prompt
    assert "Preserve picture 1's exact silhouette" not in prompt


def test_v2v_keyframe_prompt_is_faceless_metadata_triggers_faceless_branch() -> None:
    """Fix 5b: ``is_faceless=True`` (metadata-driven: has_clear_face=False /
    faceless shot_type via scene_is_faceless) enters the silhouette-preserving
    branch even when the scene_prompt carries NO marker text."""
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        scene_prompt="Pain Madara hovering over ruined Konoha at night",
        has_characters=True,
        is_faceless=True,
    )
    assert "Preserve picture 1's exact silhouette" in prompt
    assert "facial expression" not in prompt
    # The scene text is never injected.
    assert "Pain Madara" not in prompt


def test_v2v_keyframe_prompt_profile_anchor_is_never_injected() -> None:
    """Fix 5b's text identity anchor is GONE: character_profiles text carried
    clothing/androgynous traits that Qwen Edit turned into an invented cast
    (Pitou as a man in shorts, an androgynous body). The actor's face in
    picture 2/3 is the only identity source; the parameter stays for
    retrocompat and is ignored on every branch."""
    for portraits in (0, 1, 2):
        prompt = comfy._v2v_keyframe_prompt(
            landscape=False,
            portraits=portraits,
            has_characters=True,
            profile_anchor="Six red rings of rinnegan, gray spiky hair",
        )
        assert "rinnegan" not in prompt
        assert "Character appearance anchor" not in prompt
    # Also ignored on the people-free branch.
    env = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        has_characters=False,
        profile_anchor="Six red rings of rinnegan",
    )
    assert "rinnegan" not in env


def test_v2v_keyframe_prompt_qa_note_appends_reinforcement() -> None:
    # QA retry reinforcement reaches Qwen Edit through qa_note (image_prompt
    # is no longer injected as T2I text), appended after the branch wording.
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=0,
        qa_note=(
            ", single solo subject only, completely empty floor and "
            "background around them"
        ),
    )
    assert prompt.endswith(
        "single solo subject only, completely empty floor and background "
        "around them"
    )
    assert "Transform the 2D anime frame" in prompt
    # The reinforcement's leading comma never dangles after the final period.
    assert ", single" not in prompt
    # A blank qa_note is a no-op.
    plain = comfy._v2v_keyframe_prompt(landscape=False, portraits=0)
    assert prompt != plain
    assert comfy._v2v_keyframe_prompt(landscape=False, portraits=0, qa_note="   ") == plain


def test_v2v_keyframe_prompt_backward_compatible_defaults() -> None:
    # Old call shapes (no is_faceless / profile_anchor / qa_note) still work:
    # scene_prompt only feeds marker detection, nothing else.
    prompt = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, scene_prompt="medium shot of the face"
    )
    assert "Character appearance anchor" not in prompt
    assert "Transform the 2D anime frame" in prompt
    assert "movie still" in prompt  # normal branch, not faceless


# ---------------------------------------------------------------------------
# Bloque 7: v2v auto-cast fallback (offline casting from source frames)
# ---------------------------------------------------------------------------


def _v2v_cast_project(tmp_path: Path, *, v2v_mode: bool = True) -> Path:
    """v2v project whose character only exists via source frames on disk."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_02.png").write_bytes(png_bytes())
    data = make_manifest(
        characters=["Gon Freecss"],
        v2v_mode=v2v_mode,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon_freecss"],
                source_frame_path="00_source/frame_01.png",  # NOT on disk
            ),
            make_scene(
                scene_id=2,
                duration_sec=4.0,
                character_refs=["gon_freecss"],
                source_frame_path="00_source/frame_02.png",
                # Positively scored hint (face/close-up/eyes markers): the
                # hybrid auto-cast takes the offline source-frame route and
                # never reaches the web reference search.
                visual_hint=(
                    "1 person visible: close-up of a young man's face with "
                    "spiky black hair and amber eyes"
                ),
            ),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_cast_characters_v2v_fallback_copies_first_available_scene_frame(
    tmp_path: Path,
) -> None:
    project = _v2v_cast_project(tmp_path)
    # 00_refs/ does not exist at all: no anime references, no internet.
    # vision disabled: this test pins the frame-copy route, not the VLM gate
    # (the gate has its own tests below).

    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Gon Freecss"],
        settings=make_settings(vision_enabled=False),
        client=client,
    )

    assert [result.status for result in results] == ["cast"]
    refs_dir = project / "00_refs"
    # Scene 1's frame is missing on disk, so scene 2's frame is the first
    # available one and lands as the plain casting reference.
    assert (refs_dir / "gon_freecss.png").read_bytes() == png_bytes()
    # The normal casting route produced the live-action portrait.
    assert (refs_dir / "gon_freecss_real.png").is_file()
    # One upload: a single plain reference uses the universal CASTING_PROMPT
    # (no settei/multi-angle prefixes, no LoadImage cloning) plus the v2v
    # overlay-erase clause — the reference is a source-video frame carrying
    # burned-in subtitles (gon_vs_pitou_v4: "Tenía razón..." landed on
    # Neferpitou's chest portrait).
    assert state["uploads"] == 1
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(workflow)
    assert (
        workflow[positive]["inputs"]["prompt"]
        == comfy.CASTING_PROMPT + comfy._OVERLAY_ERASE_CLAUSE
    )
    # v2v casting uses the same safe negative as the v2v keyframe route: the
    # reference is a 2D source-video frame and the portrait must come out
    # photorealistic, never 2D/anime/lineart.
    assert workflow[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE


def test_cast_characters_v2v_fallback_never_injects_profile(tmp_path: Path) -> None:
    """Root-cause fix (gon_vs_pitou_v5): the Director's character_profiles
    text carried clothing/androgynous traits that steered Qwen Edit toward an
    INVENTED identity (Pitou cast as a man in shorts). v2v casting is now
    faithful: the portrait must reproduce the person in the source frame
    literally, so NO profile fidelity anchor is injected — only the overlay
    erase clause joins the base casting prompt."""
    project = _v2v_cast_project(tmp_path)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Gon Freecss"],
        settings=make_settings(vision_enabled=False),
        client=client,
        character_profiles={"gon_freecss": "Spiky black hair, amber eyes"},
    )
    assert [result.status for result in results] == ["cast"]
    workflow = state["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(workflow)
    # v2v casting appends the overlay-erase clause right after the base
    # prompt — and NOTHING else: no fidelity anchor, no profile text.
    assert workflow[positive]["inputs"]["prompt"] == (
        comfy.CASTING_PROMPT + comfy._OVERLAY_ERASE_CLAUSE
    )
    assert "Spiky black hair" not in workflow[positive]["inputs"]["prompt"]
    assert "Character fidelity anchor" not in workflow[positive]["inputs"]["prompt"]
    assert workflow[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE


def test_cast_characters_outside_v2v_mode_still_fails_without_refs(
    tmp_path: Path,
) -> None:
    project = _v2v_cast_project(tmp_path, v2v_mode=False)
    (project / "00_refs").mkdir()
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Gon Freecss"], settings=make_settings(), client=client
    )
    assert [result.status for result in results] == ["failed"]
    assert "run studio refs first" in results[0].detail
    assert state["uploads"] == 0
    assert not (project / "00_refs" / "gon_freecss.png").exists()


def test_cast_characters_actor_first_generates_z_image_portrait_from_profile(
    tmp_path: Path,
) -> None:
    """Live-Action Actor-First default: a NON-v2v project whose Director wrote
    a character_profiles sheet casts the actor from TEXT ONLY — Z-Image-Turbo
    generates a clean studio headshot (no anime reference, no source frame).
    The portrait becomes picture 1/2 of every keyframe that references the
    character (v2v_mode=False routes keyframes through the classic Qwen Edit
    character path)."""
    project = _v2v_cast_project(tmp_path, v2v_mode=False)
    (project / "00_refs").mkdir()
    # Z-Image-Turbo saves through node "9" (the Qwen Edit cast uses "195").
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    results = comfy.cast_characters(
        project,
        ["Nefer Pitou"],
        settings=make_settings(),
        client=client,
        character_profiles={
            "nefer_pitou": (
                "12-year-old girl. Pale skin, white hair in a high ponytail, "
                "red eyes"
            )
        },
    )
    assert [result.status for result in results] == ["cast"]
    real = project / "00_refs" / "nefer_pitou_real.png"
    assert real.read_bytes() == png_bytes()
    # TEXT-ONLY cast: no reference upload, exactly one Z-Image prompt.
    assert state["uploads"] == 0
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "EmptySD3LatentImage")
    positive, negative = comfy.z_image_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["text"]
    assert text.startswith(
        "Ultra-photorealistic 35mm cinema casting headshot portrait, "
        "head and shoulders only, facing forward"
    )
    assert "12-year-old girl" in text
    assert "white hair in a high ponytail" in text
    # The safe negative guards the photorealistic actor sheet.
    assert workflow[negative]["inputs"]["text"] == comfy.V2V_SAFE_NEGATIVE
    # Identity references only: fixed 720x1280 studio framing, never the
    # reel aspect ratio.
    latent = comfy.find_nodes_by_class(workflow, "EmptySD3LatentImage")[0]
    assert workflow[latent]["inputs"]["width"] == comfy.Z_IMAGE_WIDTH
    assert workflow[latent]["inputs"]["height"] == comfy.Z_IMAGE_HEIGHT


def test_cast_characters_ignore_refs_takes_z_image_route_despite_refs(
    tmp_path: Path,
) -> None:
    """``ignore_refs=True`` (``studio cast --from-profile``) takes the
    Z-Image-Turbo text-only profile route EVEN WHEN 00_refs/ holds
    references: the web reference is bad and the Director's
    ``character_profiles`` sheet is the only trustworthy source. The refs
    are never uploaded (the Qwen Edit cast never runs) and survive on
    disk untouched — only the portrait is replaced."""
    project = _v2v_cast_project(tmp_path, v2v_mode=False)
    (project / "00_refs").mkdir()
    # A settei sheet + a numbered photo on disk: the reference route WOULD
    # normally win, but ignore_refs forces the profile route.
    (project / "00_refs" / "nefer_pitou_settei.jpg").write_bytes(png_bytes())
    (project / "00_refs" / "nefer_pitou_1.jpg").write_bytes(png_bytes())
    # Z-Image-Turbo saves through node "9" (the Qwen Edit cast uses "195").
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    results = comfy.cast_characters(
        project,
        ["Nefer Pitou"],
        settings=make_settings(),
        client=client,
        character_profiles={
            "nefer_pitou": "12-year-old girl. Pale skin, white hair, red eyes"
        },
        ignore_refs=True,
    )
    assert [result.status for result in results] == ["cast"]
    real = project / "00_refs" / "nefer_pitou_real.png"
    assert real.read_bytes() == png_bytes()
    # TEXT-ONLY cast despite the refs: no upload, exactly one Z-Image prompt.
    assert state["uploads"] == 0
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "EmptySD3LatentImage")
    positive, _negative = comfy.z_image_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["text"]
    assert "12-year-old girl" in text
    # The sheet-fidelity clause rides in the prompt (asta_yuno_vs_licht:
    # youthful faces aged into wrinkles on the text-only route).
    assert "Follow the character sheet EXACTLY" in text
    assert "never add wrinkles" in text
    # The refs survive untouched on disk.
    assert (project / "00_refs" / "nefer_pitou_settei.jpg").is_file()
    assert (project / "00_refs" / "nefer_pitou_1.jpg").is_file()


def test_cast_characters_strict_v2v_profile_does_not_trigger_z_image_cast(
    tmp_path: Path,
) -> None:
    """--strict-v2v (v2v_mode=True) keeps the Bloque 7 frame-first chain even
    when the plan carries character_profiles: the source frames cast the
    actor and Z-Image-Turbo never fires (the fidelity rule wins)."""
    project = _v2v_cast_project(tmp_path)  # v2v_mode=True, frames on disk
    (project / "00_refs").mkdir()
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Gon Freecss"],
        settings=make_settings(vision_enabled=False),
        client=client,
        character_profiles={"gon_freecss": "Young man, spiky black hair, amber eyes"},
    )
    assert [result.status for result in results] == ["cast"]
    # The frame copy landed and the Qwen Edit cast ran (save node "195").
    assert (project / "00_refs" / "gon_freecss.png").is_file()
    assert (project / "00_refs" / "gon_freecss_real.png").is_file()
    assert state["uploads"] == 1
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "EmptySD3LatentImage") == []
    positive, _negative = comfy.qwen_text_encode_nodes(workflow)
    # Fidelity rule: the text profile NEVER joins a v2v frame-cast prompt.
    assert workflow[positive]["inputs"]["prompt"] == (
        comfy.CASTING_PROMPT + comfy._OVERLAY_ERASE_CLAUSE
    )


def test_cast_characters_v2v_fallback_requires_character_in_scene_refs(
    tmp_path: Path,
) -> None:
    project = _v2v_cast_project(tmp_path)
    (project / "00_refs").mkdir()
    client, state = make_comfy_mock(view_content=png_bytes())
    # Frames exist, but no scene references this character.
    results = comfy.cast_characters(
        project, ["Unknown Stranger"], settings=make_settings(), client=client
    )
    assert [result.status for result in results] == ["failed"]
    assert state["uploads"] == 0
    assert not (project / "00_refs" / "unknown_stranger.png").exists()


# ---------------------------------------------------------------------------
# Bloque 7 hybrid auto-cast: scored frames vs web reference (Point 3)
# ---------------------------------------------------------------------------


def _v2v_hint_project(
    tmp_path: Path,
    hints: list[str | None],
    *,
    v2v_mode: bool = True,
    scene_meta: list[dict[str, Any]] | None = None,
) -> Path:
    """v2v project with one ``visual_hint`` per scene (4 scenes x 4.0s).

    ``scene_meta`` optionally carries per-scene field overrides (shot_type /
    has_clear_face) applied on top of the hint.
    """
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    scenes = []
    for index, hint in enumerate(hints, start=1):
        (project / "00_source" / f"frame_{index:02d}.png").write_bytes(png_bytes())
        meta = (scene_meta[index - 1] if scene_meta else {})
        scenes.append(
            make_scene(
                scene_id=index,
                duration_sec=4.0,
                character_refs=["kite"],
                source_frame_path=f"00_source/frame_{index:02d}.png",
                visual_hint=hint,
                **meta,
            )
        )
    data = make_manifest(
        title="Hunter x Hunter",
        characters=["Kite"],
        v2v_mode=v2v_mode,
        scenes=scenes,
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_v2v_fallback_ref_scored_picks_best_positive_frame(tmp_path: Path) -> None:
    project = _v2v_hint_project(
        tmp_path,
        [
            "1 person visible: back of a head, faceless, from behind",
            "1 person visible: close-up of a face with long white hair",
            None,
            None,
        ],
    )
    frame, score = comfy._v2v_fallback_ref_scored(project, "kite")
    # The only positively scored frame wins over the earlier negatives.
    assert frame == project / "00_source" / "frame_02.png"
    assert score == 2.0  # "face" + "close-up" bonus markers


def test_v2v_fallback_ref_scored_all_negative_returns_first_frame(
    tmp_path: Path,
) -> None:
    project = _v2v_hint_project(
        tmp_path,
        [
            "1 person visible: faceless, from behind",
            "1 person visible: faceless shadow",
            None,
            None,
        ],
    )
    frame, score = comfy._v2v_fallback_ref_scored(project, "kite")
    # No frame scores positively: the FIRST on-disk frame is returned with its
    # (non-positive) best score so the caller may try a web reference instead.
    assert frame == project / "00_source" / "frame_01.png"
    assert score <= 0


def test_v2v_fallback_ref_scored_none_without_frames_or_v2v(tmp_path: Path) -> None:
    # Outside v2v_mode: the classic "run studio refs first" failure stays.
    project = _v2v_hint_project(tmp_path, [None, None, None, None], v2v_mode=False)
    assert comfy._v2v_fallback_ref_scored(project, "kite") == (None, 0.0)
    # v2v_mode but no scene frame on disk.
    empty = tmp_path / "empty"
    (empty / "00_source").mkdir(parents=True)
    data = make_manifest(
        v2v_mode=True,
        characters=["Kite"],
        scenes=[
            make_scene(
                scene_id=index,
                duration_sec=4.0,
                character_refs=["kite"],
                source_frame_path="00_source/missing.png",
            )
            for index in range(1, 5)
        ],
    )
    (empty / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    assert comfy._v2v_fallback_ref_scored(empty, "kite") == (None, 0.0)


@pytest.mark.parametrize(
    "meta",
    [
        {"has_clear_face": False},
        {"shot_type": "back_view"},
        {"shot_type": "silhouette"},
        {"shot_type": "macro_detail"},
        {"shot_type": "environment"},
    ],
)
def test_v2v_fallback_ref_scored_uncastable_metadata_forces_negative(
    tmp_path: Path, meta: dict[str, Any]
) -> None:
    """Fix 1b: Director-declared metadata overrides the hint wording — a shot
    the plan KNOWS has no clear face (back view / silhouette / macro / pure
    environment, or has_clear_face=False) can never win the frame-copy branch,
    whatever its visual_hint says."""
    # The hint alone would score +2.0 (face + close-up bonuses).
    project = _v2v_hint_project(
        tmp_path,
        ["close-up of a face with long white hair"] * 4,
        scene_meta=[meta] * 4,
    )
    frame, score = comfy._v2v_fallback_ref_scored(project, "kite")
    assert score == -5.0
    # Non-positive: the caller falls through to the web-reference branch and
    # the FIRST frame is kept for that route.
    assert frame == project / "00_source" / "frame_01.png"


def test_v2v_fallback_ref_scored_clear_face_metadata_boosts_hint(tmp_path: Path) -> None:
    # Fix 1b: a confirmed clear face adds +2.0 on top of the hint bonuses
    # (face + close-up = +2.0 -> +4.0) when the hint carried no penalty.
    project = _v2v_hint_project(
        tmp_path,
        ["close-up of a face with long white hair"] * 4,
        scene_meta=[{"has_clear_face": True}] * 4,
    )
    frame, score = comfy._v2v_fallback_ref_scored(project, "kite")
    assert score == 4.0
    assert frame == project / "00_source" / "frame_01.png"


def test_v2v_fallback_ref_scored_clear_face_does_not_boost_penalized_hint(
    tmp_path: Path,
) -> None:
    # The +2.0 boost requires a penalty-free hint: "back of the head" keeps
    # its -5.0 penalty even though the metadata claims a clear face.
    project = _v2v_hint_project(
        tmp_path,
        ["back of the head"] * 4,
        scene_meta=[{"has_clear_face": True}] * 4,
    )
    _frame, score = comfy._v2v_fallback_ref_scored(project, "kite")
    assert score == -5.0


def test_cast_characters_v2v_hybrid_uses_web_ref_when_all_frames_score_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every frame scores <= 0 -> the web image search runs FIRST (with the
    series-title context); a clean reference that lands replaces the frame."""
    project = _v2v_hint_project(
        tmp_path,
        [
            "1 person visible: faceless shadow from behind, no visible face",
            "1 person visible: dark silhouette from behind",
            None,
            None,
        ],
    )
    contexts: list[tuple[tuple[str, ...], str]] = []

    def fake_ensure(names: list[str], project_dir: Path, *, context: str = "") -> list[Any]:
        contexts.append((tuple(names), context))
        refs_dir = project_dir / "00_refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / "kite.jpg").write_bytes(png_bytes())  # clean full-body ref
        return []

    monkeypatch.setattr(comfy, "ensure_character_refs", fake_ensure)
    client, state = make_comfy_mock(view_content=png_bytes())
    # vision disabled: this test pins the web-search wiring, not the VLM gate
    # (the gate has its own tests below).
    results = comfy.cast_characters(
        project, ["Kite"], settings=make_settings(vision_enabled=False), client=client
    )
    assert [result.status for result in results] == ["cast"]
    # The series context comes from the manifest title.
    assert contexts == [(("Kite",), "Hunter x Hunter")]
    # The web reference was used: the source-frame copy never happened.
    assert (project / "00_refs" / "kite.jpg").is_file()
    assert not (project / "00_refs" / "kite.png").exists()
    assert state["uploads"] == 1


def test_cast_characters_v2v_hybrid_skips_when_web_finds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every frame scores <= 0 and the web step lands nothing: casting from a
    faceless/headless torso frame invents a human face (the gon_vs_pitou
    women). The character is SKIPPED — scenes rely on source frame + text
    profile instead of a hallucinated portrait."""
    project = _v2v_hint_project(
        tmp_path,
        ["1 person visible: faceless, from behind"] * 4,
    )
    monkeypatch.setattr(
        comfy, "ensure_character_refs", lambda *a, **kw: []
    )
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Kite"], settings=make_settings(), client=client
    )
    assert [result.status for result in results] == ["skipped"]
    assert results[0].detail == (
        "no clear facial reference available; "
        "scenes will rely on source frame + text profile"
    )
    # No frame copy, no live-action portrait, no uploads.
    assert not (project / "00_refs" / "kite.png").exists()
    assert not (project / "00_refs" / "kite_real.png").exists()
    assert state["uploads"] == 0


def test_cast_characters_v2v_hybrid_skips_when_web_step_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crashing web step warns (the warning survives) and the character is
    still SKIPPED — no faceless-frame cast either way."""
    project = _v2v_hint_project(
        tmp_path,
        ["1 person visible: faceless, from behind"] * 4,
    )

    def boom(*args: Any, **kwargs: Any) -> list[Any]:
        raise RuntimeError("network down")

    monkeypatch.setattr(comfy, "ensure_character_refs", boom)
    client, state = make_comfy_mock(view_content=png_bytes())
    with pytest.warns(UserWarning, match="web reference search failed"):
        results = comfy.cast_characters(
            project, ["Kite"], settings=make_settings(), client=client
        )
    assert [result.status for result in results] == ["skipped"]
    assert results[0].detail == (
        "no clear facial reference available; "
        "scenes will rely on source frame + text profile"
    )
    assert not (project / "00_refs" / "kite.png").exists()
    assert state["uploads"] == 0


def test_cast_characters_v2v_frame_rejected_by_vlm_falls_back_to_web_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4b: the auto-obtained source-frame copy gets a VLM gate. When the
    VLM reads NO clear face in it, the copy is deleted and the web image
    search gets a chance; a clean web reference casts instead."""
    project = _v2v_cast_project(tmp_path)
    validate_calls: list[tuple[Path, str, str]] = []

    def fake_validate(
        image_path: Path,
        character_name: str,
        profile: str,
        *,
        settings: Any = None,
        **kwargs: Any,
    ) -> tuple[bool, str]:
        validate_calls.append((image_path, character_name, profile))
        # First candidate: the copied source frame (rejected — face down).
        # Second candidate: the web image (accepted).
        if len(validate_calls) == 1:
            return False, "man lying face down, no clear face"
        return True, "clear frontal face"

    monkeypatch.setattr("studio.vision.validate_character_ref", fake_validate)

    def fake_ensure(
        names: list[str], project_dir: Path, *, context: str = ""
    ) -> list[Any]:
        (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
        (project_dir / "00_refs" / "gon_freecss.jpg").write_bytes(png_bytes())
        return []

    monkeypatch.setattr(comfy, "ensure_character_refs", fake_ensure)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Gon Freecss"],
        settings=make_settings(),
        client=client,
        character_profiles={"gon_freecss": "Spiky black hair, amber eyes"},
    )
    assert [result.status for result in results] == ["cast"]
    # The rejected frame copy is gone; the web reference cast the portrait.
    assert not (project / "00_refs" / "gon_freecss.png").exists()
    assert (project / "00_refs" / "gon_freecss_real.png").is_file()
    assert state["uploads"] == 1
    # The VLM gate saw the frame candidate first — with the text profile —
    # then the web image.
    assert validate_calls[0] == (
        project / "00_refs" / "gon_freecss.png",
        "Gon Freecss",
        "Spiky black hair, amber eyes",
    )
    assert validate_calls[1][0].name == "gon_freecss.jpg"


def test_cast_characters_v2v_frame_and_web_both_rejected_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4b: frame rejected AND web image rejected -> SKIPPED with the exact
    no-clear-face detail; no cast, no uploads, both candidates deleted."""
    project = _v2v_cast_project(tmp_path)
    monkeypatch.setattr(
        "studio.vision.validate_character_ref",
        lambda *a, **kw: (False, "no clear face"),
    )

    def fake_ensure(
        names: list[str], project_dir: Path, *, context: str = ""
    ) -> list[Any]:
        (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
        (project_dir / "00_refs" / "gon_freecss.jpg").write_bytes(png_bytes())
        return []

    monkeypatch.setattr(comfy, "ensure_character_refs", fake_ensure)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Gon Freecss"], settings=make_settings(), client=client
    )
    assert [result.status for result in results] == ["skipped"]
    assert results[0].detail == (
        "no clear facial reference available; "
        "scenes will rely on source frame + text profile"
    )
    assert not (project / "00_refs" / "gon_freecss.png").exists()
    assert not (project / "00_refs" / "gon_freecss.jpg").exists()
    assert not (project / "00_refs" / "gon_freecss_real.png").exists()
    assert state["uploads"] == 0


def test_cast_characters_v2v_frame_rejected_web_finds_nothing_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4b: frame rejected and the web search lands nothing -> SKIPPED."""
    project = _v2v_cast_project(tmp_path)
    monkeypatch.setattr(
        "studio.vision.validate_character_ref",
        lambda *a, **kw: (False, "no clear face"),
    )
    monkeypatch.setattr(comfy, "ensure_character_refs", lambda *a, **kw: [])
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Gon Freecss"], settings=make_settings(), client=client
    )
    assert [result.status for result in results] == ["skipped"]
    assert results[0].detail == (
        "no clear facial reference available; "
        "scenes will rely on source frame + text profile"
    )
    assert not (project / "00_refs" / "gon_freecss_real.png").exists()
    assert state["uploads"] == 0


def test_cast_characters_v2v_vision_disabled_skips_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4b: ``VISION_ENABLED=false`` never touches the VLM — the frame
    copy casts exactly as before (the gate helper would explode if called)."""
    project = _v2v_cast_project(tmp_path)

    def boom(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        raise AssertionError("validate_character_ref must not run with vision off")

    monkeypatch.setattr("studio.vision.validate_character_ref", boom)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Gon Freecss"],
        settings=make_settings(vision_enabled=False),
        client=client,
    )
    assert [result.status for result in results] == ["cast"]
    assert (project / "00_refs" / "gon_freecss.png").is_file()
    assert state["uploads"] == 1


def test_render_images_v2v_no_refs_uploads_only_source_frame(
    tmp_path: Path,
) -> None:
    """``use_refs=False`` (``studio render --no-refs``): the v2v keyframe
    renders from picture 1 alone; the cast portrait is never uploaded."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "pain_real.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["pain"],
                source_frame_path="00_source/frame_01.png",
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        use_refs=False,
    )
    assert [result.status for result in results] == ["rendered"]
    # One upload only: the source frame. pain_real.png was NOT uploaded.
    assert state["uploads"] == 1
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    # Pure-translation normal branch, and NO picture-2 clause (the portrait
    # was never uploaded — referencing it hallucinates a second person).
    assert "Transform the 2D anime frame" in text
    assert "Strictly preserve picture 1's exact composition" in text
    assert "picture 2" not in text.lower()


def test_render_images_v2v_uses_source_frame_and_portrait(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "pain_real.png").write_bytes(png_bytes())

    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["pain"],
                source_frame_path="00_source/frame_01.png",
                image_prompt="Pain Madara hovering over ruined Konoha at night",
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project, manifest, settings=settings, client=client, scene=1
    )
    assert [result.status for result in results] == ["rendered"]
    # Source frame first (picture 1), cast portrait second (picture 2).
    assert state["uploads"] == 2
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    load_images = comfy.find_nodes_by_class(workflow, "LoadImage")
    images = sorted(workflow[node]["inputs"]["image"] for node in load_images)
    assert images == ["upload_1.png", "upload_2.png"]
    positive, negative = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert (
        "Transform the 2D anime frame in picture 1 into a photorealistic "
        "35mm live-action movie still in vertical 9:16 framing. Strictly "
        "preserve picture 1's exact composition, camera angle, zoom level, "
        "pose, facial expression, apparent age and gender, hairstyle, "
        "clothing, lighting, shadows, and background without zooming out, "
        "reframing, or adding any objects." in text
    )
    assert (
        "Use ONLY the facial identity of the real actor in picture 2 while "
        "keeping picture 1's exact framing, pose, expression, clothing, and "
        "lighting." in text
    )
    # Root-cause fix: the scene's own image_prompt is NEVER injected as T2I
    # text anymore (it only drives faceless-marker detection).
    assert "Pain Madara hovering over ruined Konoha at night" not in text
    assert "Scene and character context" not in text
    # Picture 2 is the cast portrait (the second upload), so picture 1 — the
    # primary LoadImage feeding FluxKontextImageScale — is the source frame.
    picture2 = workflow[positive]["inputs"]["image2"]
    assert workflow[picture2[0]]["inputs"]["image"] == "upload_2.png"
    # The v2v route pins 2D-artifact/split-screen/doll-eye failures through
    # its safe negative (the classic routes keep the empty negative).
    assert workflow[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE
    assert (project / "01_images" / "scene_01.png").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["image_status"] == "rendered"
    assert persisted["scenes"][0]["seed"] is not None


def test_render_images_ignores_source_frame_outside_v2v_mode(tmp_path: Path) -> None:
    """The v2v branch is gated by ``manifest.v2v_mode``: with the flag off, a
    source frame on disk must NOT hijack the character-reference route."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()  # no pain reference on disk
    data = make_manifest(
        v2v_mode=False,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["pain"],
                source_frame_path="00_source/frame_01.png",
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["failed"]
    assert state["uploads"] == 0
    assert "no reference image" in results[0].detail


def _portrait_gate_scene(**overrides: Any) -> Scene:
    """One validated Scene for unit-testing ``_scene_uses_portrait_refs``."""
    data = make_manifest(
        scenes=[
            make_scene(scene_id=1, duration_sec=4.0, **overrides),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ]
    )
    return ProjectManifest.model_validate(data).scenes[0]


@pytest.mark.parametrize(
    "shot_type", ["macro_detail", "silhouette", "back_view", "environment"]
)
def test_scene_uses_portrait_refs_blocks_shot_types(shot_type: str) -> None:
    # Fix 5a: these framings show no castable face — a portrait as picture
    # 2/3 would inject a second face/body into the shot.
    assert comfy._scene_uses_portrait_refs(_portrait_gate_scene(shot_type=shot_type)) is False


def test_scene_uses_portrait_refs_blocks_no_clear_face() -> None:
    assert comfy._scene_uses_portrait_refs(_portrait_gate_scene(has_clear_face=False)) is False


@pytest.mark.parametrize(
    "prompt",
    [
        "extreme close-up of a massive muscular hand",
        "torso-only shot in the dark",
        "a faceless shadow specter",
        "the man lying face down on cold stone",
        "seen from behind, walking away",
        "macro lens detail of the rune",
        "back view of the corridor",
    ],
)
def test_scene_uses_portrait_refs_blocks_prompt_wording(prompt: str) -> None:
    assert comfy._scene_uses_portrait_refs(_portrait_gate_scene(image_prompt=prompt)) is False


def test_scene_uses_portrait_refs_blocks_visual_hint_wording() -> None:
    scene = _portrait_gate_scene(
        visual_hint="1 person visible: faceless silhouette from behind"
    )
    assert comfy._scene_uses_portrait_refs(scene) is False


def test_scene_uses_portrait_refs_allows_clear_face_shot() -> None:
    scene = _portrait_gate_scene(
        image_prompt="Pain Madara hovering over ruined Konoha at night",
        shot_type="medium",
        has_clear_face=True,
    )
    assert comfy._scene_uses_portrait_refs(scene) is True


def test_scene_uses_portrait_refs_word_boundaries_no_false_positives() -> None:
    # "hands" (plural) and ordinary framing words must not trip the gate.
    scene = _portrait_gate_scene(
        image_prompt="the band's hands clasped together, medium shot of the face"
    )
    assert comfy._scene_uses_portrait_refs(scene) is True


def test_render_images_v2v_faceless_scene_skips_portrait_upload(tmp_path: Path) -> None:
    """Fix 5a integration: has_clear_face=False -> the cast portrait is NOT
    uploaded as picture 2/3; the keyframe renders from the source frame alone
    (the portrait injection was dragging a second body into faceless shots)."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path="00_source/frame_01.png",
                has_clear_face=False,
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["rendered"]
    # One upload only: the source frame. gon_real.png was NOT uploaded.
    assert state["uploads"] == 1
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    # The metadata-driven faceless branch is preserved and the picture-2
    # performer clause (the portrait injection) never joins the shot.
    assert "Preserve picture 1's exact silhouette" in text
    assert "picture 2" not in text


def test_render_images_v2v_macro_scene_skips_portrait_upload(tmp_path: Path) -> None:
    # Fix 5a: a macro/hand body-part shot never takes portraits either.
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path="00_source/frame_01.png",
                image_prompt="extreme close-up of a massive muscular hand",
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["rendered"]
    assert state["uploads"] == 1


def test_render_images_v2v_never_injects_profile_text(
    tmp_path: Path,
) -> None:
    """Root-cause fix (gon_vs_pitou_v5): render_images still threads
    manifest.character_profiles to _render_one_image (retrocompat), but the
    pure-translation prompt NEVER injects the profile text — the metadata
    faceless flag (has_clear_face=False) selects the silhouette branch and
    the profile stays out of the Qwen Edit prompt entirely."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    data = make_manifest(
        v2v_mode=True,
        character_profiles={"gon": "Spiky black hair, amber eyes"},
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path="00_source/frame_01.png",
                has_clear_face=False,
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["rendered"]
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert state["uploads"] == 1  # has_clear_face=False blocks the portrait
    # Metadata-driven faceless branch (no marker text in the prompt).
    assert "Preserve picture 1's exact silhouette" in text
    # The text profile is NEVER injected (it used to join as the identity
    # anchor and steer Qwen Edit toward an invented cast).
    assert "Spiky black hair" not in text
    assert "Character appearance anchor" not in text


def test_render_images_v2v_no_portrait_on_disk_takes_normal_branch(
    tmp_path: Path,
) -> None:
    # character_refs set but the portrait was never cast -> the normal branch
    # translates picture 1 with NO picture-2 clause and NO profile text.
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()  # NO gon_real.png on disk
    data = make_manifest(
        v2v_mode=True,
        character_profiles={"gon": "Spiky black hair, amber eyes"},
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path="00_source/frame_01.png",
                image_prompt="Pain Madara hovering over ruined Konoha at night",
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["rendered"]
    assert state["uploads"] == 1  # source frame only: no portrait on disk
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert "Transform the 2D anime frame" in text  # normal branch
    assert "picture 2" not in text.lower()
    # Neither the profile nor the scene prompt joins the prompt anymore.
    assert "Spiky black hair" not in text
    assert "Pain Madara hovering over ruined Konoha at night" not in text


# ---------------------------------------------------------------------------
# Bloque 7: QA smart retry — reinforcements route through qa_note, not
# image_prompt (the v2v prompt is a pure translation that never injects it)
# ---------------------------------------------------------------------------


def _qa_retry_project(tmp_path: Path, **scene_meta: Any) -> Path:
    """v2v project whose scene 1 is castable (source frame + portrait on disk)."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        character_profiles={"gon": "Spiky black hair, amber eyes"},
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path="00_source/frame_01.png",
                image_prompt="Gon Freecss throws a rock punch across the arena",
                **scene_meta,
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_qa_retry_extra_person_routes_reinforcement_through_qa_note(
    tmp_path: Path,
) -> None:
    """Root-cause fix: the QA reinforcement used to be concatenated into
    scene.image_prompt — text the pure-translation prompt NEVER injects, so
    the retry reinforcement was silently lost. It now reaches Qwen Edit via
    qa_note, and image_prompt stays untouched."""
    project = _qa_retry_project(tmp_path)
    manifest = ProjectManifest.model_validate(
        json.loads((project / "manifest.json").read_text())
    )
    scene = manifest.scenes[0]
    original_prompt = scene.image_prompt
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[{"scene_id": 1, "pass": False, "defect": "extra_person"}],
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert [result.status for result in results] == ["rendered"]
    # image_prompt is no longer the reinforcement carrier.
    assert scene.image_prompt == original_prompt
    assert "single solo subject" not in scene.image_prompt
    # The reinforcement reaches the Qwen Edit prompt through qa_note.
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert (
        "single solo subject only, completely empty floor and background "
        "around them" in text
    )
    # Fix 6b preserved: extra_person re-renders WITHOUT portrait injection
    # (the portrait upload is what dragged the second body into the shot).
    assert state["uploads"] == 1
    # The retry re-rendered and persisted.
    assert scene.image_status == "rendered"
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["image_status"] == "rendered"
    assert persisted["scenes"][0]["seed"] is not None


def test_qa_retry_burned_text_routes_reinforcement_through_qa_note(
    tmp_path: Path,
) -> None:
    project = _qa_retry_project(tmp_path)
    manifest = ProjectManifest.model_validate(
        json.loads((project / "manifest.json").read_text())
    )
    scene = manifest.scenes[0]
    original_prompt = scene.image_prompt
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[{"scene_id": 1, "pass": False, "defect": "burned_text"}],
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert [result.status for result in results] == ["rendered"]
    assert scene.image_prompt == original_prompt
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert (
        "completely clean bottom frame edge with uninterrupted floor surface"
        in text
    )
    # burned_text is NOT extra_person: the portrait still joins (2 uploads).
    assert state["uploads"] == 2


def test_qa_retry_doll_eyes_reinforcement_skipped_on_faceless_scene(
    tmp_path: Path,
) -> None:
    # _qa_reinforcement_is_destructive: demanding human eyes on a faceless
    # silhouette destroys the shot (the scene_08 sabotage), so the doll-eyes
    # reinforcement is dropped even through qa_note.
    project = _qa_retry_project(tmp_path, has_clear_face=False)
    manifest = ProjectManifest.model_validate(
        json.loads((project / "manifest.json").read_text())
    )
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[
            {"scene_id": 1, "pass": False, "defect": "doll_or_laser_eyes"}
        ],
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert [result.status for result in results] == ["rendered"]
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    # Faceless branch, and NO eye reinforcement.
    assert "Preserve picture 1's exact silhouette" in text
    assert "natural normal-sized human eyes" not in text
    # has_clear_face=False blocks the portrait upload (Fix 5a).
    assert state["uploads"] == 1


def test_qa_retry_stray_person_clears_refs_and_routes_empty_branch(
    tmp_path: Path,
) -> None:
    # Mechanical fix, unchanged: stray_person clears character_refs so the
    # scene routes through the people-free environment branch.
    project = _qa_retry_project(tmp_path, visual_hint=None)
    manifest = ProjectManifest.model_validate(
        json.loads((project / "manifest.json").read_text())
    )
    scene = manifest.scenes[0]
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[{"scene_id": 1, "pass": False, "defect": "stray_person"}],
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
    )
    assert [result.status for result in results] == ["rendered"]
    assert scene.character_refs == []
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert "Pure uninhabited empty environment and atmosphere only" in text
    assert state["uploads"] == 1


# ---------------------------------------------------------------------------
# Bloque 7: v2v clip rendering (Wan VACE over the source segment)
# ---------------------------------------------------------------------------


def test_render_clips_v2v_routes_through_wan_vace(tmp_path: Path) -> None:
    """``use_vace=True`` (explicit opt-in) keeps the Wan VACE route for v2v
    scenes whose source segment is on disk."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "seg_01.mp4").write_bytes(b"seg")
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.5,
                image_path="01_images/scene_01.png",
                source_clip_path="00_source/seg_01.mp4",
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=3.5),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(
        view_content=b"mp4-bytes", save_key="videos", save_node="114"
    )
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        use_vace=True,
        video_backend="wan",
    )
    assert [result.status for result in results] == ["rendered"]
    assert "(vace)" in results[0].detail
    # Segment first (LoadVideo), keyframe second (reference_image).
    assert state["uploads"] == 2
    workflow = state["workflows"][0]
    vace = _single(workflow, "WanVaceToVideo")
    assert workflow[vace]["inputs"]["width"] == 544
    assert workflow[vace]["inputs"]["height"] == 960
    assert workflow[vace]["inputs"]["length"] == 41
    load_video = _single(workflow, "LoadVideo")
    assert workflow[load_video]["inputs"]["file"] == "upload_1.png"
    assert (project / "02_clips" / "scene_01.mp4").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["clip_status"] == "rendered"
    assert persisted["scenes"][0]["clip_path"] == "02_clips/scene_01.mp4"


def test_render_clips_falls_back_to_i2v_without_segment(tmp_path: Path) -> None:
    """v2v_mode with ``use_vace=True`` but no source segment on disk keeps the
    Wan 2.2 I2V route."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.5,
                image_path="01_images/scene_01.png",
                source_clip_path="00_source/seg_missing.mp4",
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=3.5),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        use_vace=True,
        video_backend="wan",
    )
    assert [result.status for result in results] == ["rendered"]
    assert "(vace)" not in results[0].detail
    assert state["uploads"] == 1  # keyframe only
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "WanVaceToVideo") == []


def test_render_clips_i2v_is_the_default_route_in_v2v_project(tmp_path: Path) -> None:
    """Wan 2.2 I2V is the DEFAULT v2v clip route: no ``use_vace`` argument at
    all animates the transformed keyframe with ``wan22_i2v_api.json`` even in
    a ``v2v_mode`` project whose source segment is on disk. The VACE route
    (``--vace``) stays opt-in because its DepthAnythingV2Preprocessor misread
    burned-in subtitles and 2D cel art as 3D bumps, deforming faces into
    plastic snouts and baking garbage text into the clip. The segment must
    never be uploaded or loaded by default."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "seg_01.mp4").write_bytes(b"seg")
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.5,
                image_path="01_images/scene_01.png",
                source_clip_path="00_source/seg_01.mp4",
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=3.5),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="wan",
    )
    assert [result.status for result in results] == ["rendered"]
    assert "(vace)" not in results[0].detail
    assert state["uploads"] == 1  # keyframe only — the segment is never uploaded
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "WanVaceToVideo") == []
    assert comfy.find_nodes_by_class(workflow, "LoadVideo") == []
    i2v_nodes = comfy.find_nodes_by_class(workflow, "WanImageToVideo")
    assert len(i2v_nodes) == 1
    assert workflow[i2v_nodes[0]]["inputs"]["width"] == 576
    assert workflow[i2v_nodes[0]]["inputs"]["height"] == 1024
    assert (project / "02_clips" / "scene_01.mp4").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["clip_status"] == "rendered"


# ---------------------------------------------------------------------------
# Bloque 7: the v2v Director (segments -> v2v_mode manifest)
# ---------------------------------------------------------------------------


def _segments(count: int = 6, duration: float = 2.5) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "duration_sec": duration,
            "source_clip_path": f"00_source/seg_{index:02d}.mp4",
            "source_frame_path": f"00_source/frame_{index:02d}.png",
            "transcript_hint": f"hint {index}",
        }
        for index in range(1, count + 1)
    ]


def _v2v_scene_payload(index: int) -> dict[str, Any]:
    return {
        "narration_text": "pain ga kaeru.",
        "subtitle_text": "El dolor regresa.",
        "image_prompt": (
            "Photorealistic 35mm live-action frame of Pain hovering over Konoha, "
            "gritty chiaroscuro lighting, detailed skin texture"
        ),
        "motion_prompt": "slow push-in over the source composition",
        "camera_movement": "push_in",
        "sfx_cue": "wind, distant debris",
        "voice_instruct": "raspy old villain voice" if index == 1 else None,
    }


def _v2v_llm_payload(scene_count: int) -> dict[str, Any]:
    data = make_manifest(
        language="ja",
        subtitle_language="es",
        scenes=[_v2v_scene_payload(index) for index in range(1, scene_count + 1)],
    )
    return data


def test_generate_v2v_manifest_stamps_mechanical_fields() -> None:
    segments = _segments(6)
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    manifest = director.generate_v2v_manifest(
        "Pain returns to Konoha",
        segments,
        language="ja",
        slug="pain_v2v",
        source_video_path="00_source/source.mp4",
        settings=make_settings(),
        client=client,
        subtitle_language="es",
    )
    assert manifest.v2v_mode is True
    assert manifest.language == "ja"
    assert manifest.subtitle_language == "es"
    assert manifest.source_video_path == "00_source/source.mp4"
    assert len(manifest.scenes) == 6
    for index, (scene, segment) in enumerate(zip(manifest.scenes, segments), start=1):
        assert scene.scene_id == index
        assert scene.duration_sec == segment["duration_sec"]
        assert scene.source_clip_path == segment["source_clip_path"]
        assert scene.source_frame_path == segment["source_frame_path"]
    # Creative fields pass through, including the per-scene voice.
    assert manifest.scenes[0].voice_instruct == "raspy old villain voice"
    assert manifest.scenes[1].voice_instruct is None
    assert manifest.scenes[0].subtitle_text == "El dolor regresa."
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "You MUST write exactly 6 scenes" in user_prompt
    assert 'hint 1' in user_prompt
    assert "Subtitle language: es" in user_prompt


def test_generate_v2v_manifest_supports_95s_38_scene_long_source() -> None:
    # A full 95 s source (within the default cap of 40 segments) must flow
    # through the Director with 38 short scenes: the pre-check accepts the
    # boundary total and the stamped target_duration_sec reflects the real
    # cut total instead of whatever the LLM payload advertised.
    segments = _segments(38, duration=2.5)  # 95.0 s total, binary-exact
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(38))])
    manifest = director.generate_v2v_manifest(
        "Gon vs Pitou",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
    )
    assert len(manifest.scenes) == 38
    assert all(scene.duration_sec == 2.5 for scene in manifest.scenes)
    assert manifest.target_duration_sec == 95.0


def test_generate_v2v_manifest_rejects_empty_segments() -> None:
    with pytest.raises(director.DirectorError, match="at least one source segment"):
        director.generate_v2v_manifest("idea", [])


def test_generate_v2v_manifest_rejects_out_of_range_total() -> None:
    segments = _segments(4, duration=3.0)  # 12s total: below the 15s floor
    with pytest.raises(director.DirectorError, match="15-95s"):
        director.generate_v2v_manifest("idea", segments, settings=make_settings())


def test_generate_v2v_manifest_rejects_scene_count_mismatch() -> None:
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(4))])
    with pytest.raises(director.DirectorError):
        director.generate_v2v_manifest(
            "idea", _segments(6), settings=make_settings(), client=client
        )


# ---------------------------------------------------------------------------
# Bloque 7: CLI (from-video + --subtitle-lang)
# ---------------------------------------------------------------------------


def _v2v_manifest_stub() -> ProjectManifest:
    data = make_manifest(
        project_id="llm_suggested_slug",
        language="ja",
        subtitle_language="es",
        v2v_mode=True,
        source_video_path="00_source/source.mp4",
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                subtitle_text="El dolor regresa.",
                source_clip_path="00_source/seg_01.mp4",
                source_frame_path="00_source/frame_01.png",
            ),
            make_scene(
                scene_id=2,
                duration_sec=4.0,
                subtitle_text="Otra vez.",
                source_clip_path="00_source/seg_02.mp4",
                source_frame_path="00_source/frame_02.png",
            ),
            make_scene(
                scene_id=3,
                duration_sec=4.0,
                subtitle_text="Nada termina.",
                source_clip_path="00_source/seg_03.mp4",
                source_frame_path="00_source/frame_03.png",
            ),
            make_scene(
                scene_id=4,
                duration_sec=4.0,
                subtitle_text="El ciclo sigue.",
                source_clip_path="00_source/seg_04.mp4",
                source_frame_path="00_source/frame_04.png",
            ),
        ],
    )
    return ProjectManifest.model_validate(data)


def _two_segments() -> list[dict[str, Any]]:
    return _segments(2)


def test_cli_help_lists_from_video_and_subtitle_lang() -> None:
    from typer.testing import CliRunner

    runner = CliRunner()
    top = runner.invoke(cli.app, ["--help"])
    assert top.exit_code == 0
    assert "from-video" in top.output
    new_help = runner.invoke(cli.app, ["new", "--help"])
    assert "--subtitle-lang" in new_help.output
    from_help = runner.invoke(cli.app, ["from-video", "--help"])
    assert from_help.exit_code == 0
    for flag in (
        "--idea",
        "--slug",
        "--start",
        "--end",
        "--lang",
        "--subtitle-lang",
        "--aspect",
        "--style",
        "--max-scenes",
        "--script",
        "--no-vision",
    ):
        assert flag in from_help.output
    # Wan 2.2 I2V is the default v2v clip route: --vace is the explicit
    # opt-in on render AND build, and --i2v is gone.
    render_help = runner.invoke(cli.app, ["render", "--help"])
    assert render_help.exit_code == 0
    assert "--vace" in render_help.output
    assert "--i2v" not in render_help.output
    build_help = runner.invoke(cli.app, ["build", "--help"])
    assert build_help.exit_code == 0
    assert "--vace" in build_help.output
    assert "--stop-after-images" in build_help.output
    assert "--i2v" not in build_help.output


def test_cli_from_video_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    fetched: list[tuple[Path, str]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(
        cli,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: (
            fetched.append((project_dir, source))
            or (project_dir / "00_source" / "source.mp4")
        ),
    )
    segment_aspects: list[str | None] = []

    def fake_segment(project_dir: Path, **kwargs: Any) -> list[dict[str, Any]]:
        segment_aspects.append(kwargs.get("aspect_ratio"))
        return _two_segments()

    monkeypatch.setattr(cli, "segment_source_video", fake_segment)
    monkeypatch.setattr(
        cli, "generate_v2v_manifest", lambda *args, **kwargs: _v2v_manifest_stub()
    )
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "/videos/source.mp4", "--idea", "Pain returns to Konoha", "--subtitle-lang", "es"],
    )
    assert result.exit_code == 0, result.output
    project_dir = projects / "pain_returns_to_konoha"
    # The source dir is pre-created and fetch receives it.
    assert fetched == [(project_dir, "/videos/source.mp4")]
    # The project aspect reaches segmentation (CLI default: 9:16).
    assert segment_aspects == ["9:16"]
    assert (project_dir / "00_source").is_dir()
    manifest = json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["project_id"] == "pain_returns_to_konoha"
    assert manifest["v2v_mode"] is True
    assert manifest["subtitle_language"] == "es"
    assert len(manifest["scenes"]) == 4


def test_cli_from_video_refuses_existing_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    existing = projects / "pain_returns_to_konoha"
    existing.mkdir(parents=True)
    (existing / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    result = CliRunner().invoke(
        cli.app, ["from-video", "/videos/source.mp4", "--idea", "Pain returns to Konoha"]
    )
    assert result.exit_code == 1
    assert "already exists" in result.output


def _render_cli_mocks(
    monkeypatch: pytest.MonkeyPatch, projects: Path, calls: dict[str, int]
) -> None:
    """Wire a render CLI invocation so no real ComfyUI/VRAM call happens."""
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.comfy, "default_client", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kwargs: None)

    def _count(key: str):
        def _record(*args: Any, **kwargs: Any) -> list[Any]:
            calls[key] += 1
            return []

        return _record

    monkeypatch.setattr(cli, "ensure_character_refs", _count("refs"))
    monkeypatch.setattr(cli.comfy, "cast_characters", _count("cast"))
    monkeypatch.setattr(cli.comfy, "render_images", _count("images"))


def test_cli_render_v2v_with_frames_and_refs_skips_refs_and_cast_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = projects / "gon_vs_pitou"
    (project / "00_source").mkdir(parents=True)
    for index in range(1, 5):
        (project / "00_source" / f"frame_{index:02d}.png").write_bytes(png_bytes())
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        characters=["gon"],
        scenes=[
            make_scene(
                scene_id=index,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path=f"00_source/frame_{index:02d}.png",
            )
            for index in range(1, 5)
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    # A healthy v2v project (source frames + cast portraits on disk) must NOT
    # trigger the anime-refs download or the cast preflight: the source video
    # is the only input the user authorized for the episode.
    assert calls == {"refs": 0, "cast": 0, "images": 1}


def test_cli_render_v2v_empty_refs_auto_casts_from_source_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-cast v2v (00_refs/ missing or empty): render auto-casts each
    character from its source frames instead of skipping the preflight — the
    keyframes get picture 2/3 portraits instead of hallucinated faces."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = _v2v_cli_project(projects)  # frames on disk, NO 00_refs/ at all
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    # Auto-cast WITHOUT the anime-refs download: cast runs, refs never does.
    assert calls == {"refs": 0, "cast": 1, "images": 1}
    assert "auto-casting" in result.output


def test_cli_render_v2v_no_refs_flag_skips_auto_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-refs opts out of cast portraits entirely: the empty-refs auto-cast
    must respect the flag like every other refs path."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = _v2v_cli_project(projects)
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-refs"],
    )
    assert result.exit_code == 0, result.output
    assert calls == {"refs": 0, "cast": 0, "images": 1}


def test_cli_render_non_v2v_keeps_refs_and_cast_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = projects / "story_reel"
    project.mkdir(parents=True)
    data = make_manifest(characters=["Ryomen Sukuna"])
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    # Non-v2v projects keep the classic refs -> cast -> images preflight.
    assert calls == {"refs": 1, "cast": 1, "images": 1}


def test_cli_render_fetches_refs_for_profiled_cast_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Character fidelity: web refs are ON by default — a non-v2v project
    whose ENTIRE cast carries a Director profile STILL gets its official
    references fetched first (casting from the text sheet alone once shipped
    a gorilla), the casting sheets are reconciled, then the actors are cast.
    --no-web-refs opts out of the fetch only."""
    from typer.testing import CliRunner

    from studio import vision

    projects = tmp_path / "projects"
    project = projects / "actor_first"
    project.mkdir(parents=True)
    data = make_manifest(
        characters=["Nefer Pitou"],
        character_profiles={
            "nefer_pitou": "12-year-old girl. Pale skin, white hair in a "
            "high ponytail, red eyes"
        },
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    seen: list[list[str]] = []
    reconciled = {"count": 0}

    def fake_refs(characters: list[str], *args: Any, **kwargs: Any) -> list[Any]:
        seen.append(list(characters))
        calls["refs"] += 1
        return []

    def fake_reconcile(*args: Any, **kwargs: Any) -> dict:
        reconciled["count"] += 1
        return {}

    monkeypatch.setattr(cli, "ensure_character_refs", fake_refs)
    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    # Default: EVERY character (profiled included) is fetched first, then
    # reconciled, then cast.
    assert seen == [["Nefer Pitou"]]
    assert reconciled["count"] == 1
    assert calls == {"refs": 1, "cast": 1, "images": 1}

    # --no-web-refs: no fetch at all, but reconcile + cast + images still do.
    seen.clear()
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert seen == []
    assert reconciled["count"] == 2
    assert calls == {"refs": 1, "cast": 2, "images": 2}


def test_cli_render_mixed_cast_fetches_refs_for_all_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed cast: web refs are ON by default — ONE fetch covers EVERY
    character (profiled or not). The profileless-subset fetch is gone, so
    the official references reach both the reconciliation and the cast."""
    from typer.testing import CliRunner

    from studio import vision

    projects = tmp_path / "projects"
    project = projects / "mixed_cast"
    project.mkdir(parents=True)
    data = make_manifest(
        characters=["Ryomen Sukuna", "Nefer Pitou"],
        character_profiles={
            "nefer_pitou": "12-year-old girl. Pale skin, white hair, red eyes"
        },
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    seen: list[list[str]] = []
    reconciled = {"count": 0}

    def fake_refs(characters: list[str], *args: Any, **kwargs: Any) -> list[Any]:
        seen.append(list(characters))
        calls["refs"] += 1
        return []

    def fake_reconcile(*args: Any, **kwargs: Any) -> dict:
        reconciled["count"] += 1
        return {}

    monkeypatch.setattr(cli, "ensure_character_refs", fake_refs)
    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    # ONE fetch for the WHOLE cast — the profileless-subset fetch is gone.
    assert seen == [["Ryomen Sukuna", "Nefer Pitou"]]
    assert reconciled["count"] == 1
    assert calls == {"refs": 1, "cast": 1, "images": 1}


def _v2v_cli_project(projects: Path) -> Path:
    """Minimal healthy v2v project (frames on disk) for CLI render tests."""
    project = projects / "gon_vs_pitou"
    (project / "00_source").mkdir(parents=True)
    for index in range(1, 5):
        (project / "00_source" / f"frame_{index:02d}.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        characters=["gon"],
        scenes=[
            make_scene(
                scene_id=index,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path=f"00_source/frame_{index:02d}.png",
            )
            for index in range(1, 5)
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_cli_render_no_refs_flag_reaches_render_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``studio render --no-refs`` threads ``use_refs=False`` into render_images
    so v2v keyframes render from picture 1 only."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = _v2v_cli_project(projects)
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    seen: list[dict[str, Any]] = []

    def _capture_images(*args: Any, **kwargs: Any) -> list[Any]:
        seen.append(kwargs)
        return []

    monkeypatch.setattr(cli.comfy, "render_images", _capture_images)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-refs"],
    )
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert seen[0]["use_refs"] is False


def test_cli_render_defaults_to_uploading_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the flag the historical behavior holds: cast portraits upload."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    project = _v2v_cli_project(projects)
    calls = {"refs": 0, "cast": 0, "images": 0}
    _render_cli_mocks(monkeypatch, projects, calls)
    seen: list[dict[str, Any]] = []

    def _capture_images(*args: Any, **kwargs: Any) -> list[Any]:
        seen.append(kwargs)
        return []

    monkeypatch.setattr(cli.comfy, "render_images", _capture_images)
    result = CliRunner().invoke(
        cli.app, ["render", str(project), "--stage", "images", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert seen[0]["use_refs"] is True


# ---------------------------------------------------------------------------
# Bloque 7: MCP (create_from_video + create_episode subtitle_lang)
# ---------------------------------------------------------------------------


def test_mcp_registers_create_from_video() -> None:
    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "create_from_video" in names
    assert "create_episode" in names


def test_mcp_create_episode_validates_subtitle_lang() -> None:
    from studio import mcp_server

    with pytest.raises(ValueError, match="subtitle_lang"):
        mcp_server.create_episode("idea", subtitle_lang="fr")


def test_mcp_create_from_video_validates_inputs() -> None:
    from studio import mcp_server

    with pytest.raises(ValueError, match="lang"):
        mcp_server.create_from_video("src.mp4", "idea", lang="fr")
    with pytest.raises(ValueError, match="subtitle_lang"):
        mcp_server.create_from_video("src.mp4", "idea", subtitle_lang="de")
    with pytest.raises(ValueError, match="aspect"):
        mcp_server.create_from_video("src.mp4", "idea", aspect="4:3")
    with pytest.raises(ValueError, match="style"):
        mcp_server.create_from_video("src.mp4", "idea", style="docu")


def test_mcp_create_from_video_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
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
    mcp_aspects: list[str | None] = []

    def fake_segment_mcp(project_dir: Path, **kwargs: Any) -> list[dict[str, Any]]:
        mcp_aspects.append(kwargs.get("aspect_ratio"))
        return _two_segments()

    monkeypatch.setattr(mcp_server, "segment_source_video", fake_segment_mcp)
    monkeypatch.setattr(
        mcp_server, "generate_v2v_manifest", lambda *args, **kwargs: _v2v_manifest_stub()
    )
    result = mcp_server.create_from_video(
        "/videos/source.mp4", "Pain returns to Konoha", subtitle_lang="es", aspect="16:9"
    )
    assert result["project_id"] == "pain_returns_to_konoha"
    assert result["v2v_mode"] is True
    assert result["segment_count"] == 2
    assert result["scene_count"] == 4
    # The project aspect reaches segmentation.
    assert mcp_aspects == ["16:9"]
    manifest_path = projects / "pain_returns_to_konoha" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["v2v_mode"] is True
    assert manifest["subtitle_language"] == "es"


# ---------------------------------------------------------------------------
# Frame candidate export: sharpness + visibility scoring
# ---------------------------------------------------------------------------


def test_score_frame_sharp_beats_flat_and_rejects_unreadable(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    sharp = tmp_path / "sharp.png"
    PILImage.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(sharp)
    flat = tmp_path / "flat.png"
    PILImage.new("RGB", (64, 64), (120, 120, 120)).save(flat)

    sharp_score = v2v._score_frame(sharp)
    flat_score = v2v._score_frame(flat)
    assert sharp_score is not None and flat_score is not None
    # Noise has strong gradient variance; a flat frame collapses to zero.
    assert sharp_score[0] > flat_score[0]
    assert flat_score[0] == 0.0
    assert abs(flat_score[1] - 120.0) < 0.5  # mean luma of the flat frame

    # Undecodable input never raises: it scores None and loses the pick.
    assert v2v._score_frame(tmp_path / "missing.png") is None
    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not-an-image")
    assert v2v._score_frame(garbage) is None


def test_pick_best_frame_prefers_visible_sharpest(tmp_path: Path) -> None:
    sharp_visible = tmp_path / "sharp_visible.png"
    blurry_visible = tmp_path / "blurry_visible.png"
    too_dark = tmp_path / "too_dark.png"
    scored = [
        (sharp_visible, (50.0, 128.0)),
        (blurry_visible, (10.0, 130.0)),
        (too_dark, (5.0, 3.0)),  # below the visibility gate
    ]
    assert v2v._pick_best_frame(scored) == sharp_visible


def test_pick_best_frame_all_gated_picks_closest_to_band(tmp_path: Path) -> None:
    dark = tmp_path / "dark.png"  # luma 5 -> 7.0 below the gate
    blown = tmp_path / "blown.png"  # luma 245 -> 2.0 above the gate
    scored = [(dark, (9.0, 5.0)), (blown, (1.0, 245.0))]
    assert v2v._pick_best_frame(scored) == blown


def test_pick_best_frame_gated_tie_prefers_sharper(tmp_path: Path) -> None:
    dimmer = tmp_path / "dimmer.png"
    brighter = tmp_path / "brighter.png"
    scored = [(dimmer, (2.0, 5.0)), (brighter, (8.0, 5.0))]
    assert v2v._pick_best_frame(scored) == brighter


def test_pick_best_frame_all_unreadable_keeps_first_candidate(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    scored = [(first, None), (second, None)]
    assert v2v._pick_best_frame(scored) == first


# ---------------------------------------------------------------------------
# Wan motion-drift negative guards (anti-smile / anti-motion)
# ---------------------------------------------------------------------------


def test_wan_motion_negative_guards() -> None:
    # Neutral motion request -> anti-smile guard only.
    guards = comfy._wan_motion_negative_guards("slow push-in over the face")
    assert "smiling, grinning, laughing" in guards
    assert "sitting up, standing up, lifting head" not in guards
    # The request already asks for a smile -> no anti-smile guard.
    assert comfy._wan_motion_negative_guards("the character smiles warmly") == ""
    # Motionless/dead/lying body -> anti-motion guard joins the anti-smile one.
    guards = comfy._wan_motion_negative_guards("the corpse lies motionless in the rain")
    assert "smiling, grinning, laughing" in guards
    assert "sitting up, standing up, lifting head" in guards
    # An unconscious body trips the anti-motion guard too.
    guards = comfy._wan_motion_negative_guards("the hero lies unconscious in the rain")
    assert "sitting up, standing up, lifting head" in guards
    # Regression: "still" (film still / still running) is NOT a motionless cue.
    guards = comfy._wan_motion_negative_guards("hold on the film still, still running")
    assert "sitting up, standing up, lifting head" not in guards


def test_patch_wan_i2v_workflow_appends_negative_guards() -> None:
    workflow = comfy.load_workflow(comfy.WAN_WORKFLOW)
    positive, negative = comfy.wan_prompt_nodes(workflow)
    assert "smiling" not in str(workflow[negative]["inputs"]["text"])

    patched = comfy.patch_wan_i2v_workflow(
        workflow,
        image="keyframe.png",
        motion_prompt="slow push-in over the motionless body",
        width=576,
        height=1024,
        duration_sec=2.5,
        seed=1234,
    )
    assert patched[positive]["inputs"]["text"] == "slow push-in over the motionless body"
    neg_text = str(patched[negative]["inputs"]["text"])
    assert "smiling, grinning, laughing" in neg_text
    assert "sitting up, standing up, lifting head" in neg_text
    # The source workflow is never mutated.
    assert "smiling" not in str(workflow[negative]["inputs"]["text"])


# ---------------------------------------------------------------------------
# Wan 2.2 First-Last-Frame-to-Video route
# ---------------------------------------------------------------------------


def test_patch_wan_flf2v_workflow_wires_start_and_end_images() -> None:
    workflow = comfy.load_workflow(comfy.WAN_FLF2V_WORKFLOW)
    flf2v = _single(workflow, "WanFirstLastFrameToVideo")
    start_id = comfy._link_target(workflow[flf2v]["inputs"]["start_image"])
    end_id = comfy._link_target(workflow[flf2v]["inputs"]["end_image"])
    assert start_id is not None and end_id is not None and start_id != end_id
    positive, negative = comfy.wan_flf2v_nodes(workflow)
    orig_start = workflow[start_id]["inputs"]["image"]
    orig_end = workflow[end_id]["inputs"]["image"]

    patched = comfy.patch_wan_flf2v_workflow(
        workflow,
        image="start.png",
        end_image="end.png",
        motion_prompt="slow push-in between the two poses",
        width=576,
        height=1024,
        duration_sec=2.5,
        seed=99,
    )
    assert patched[start_id]["inputs"]["image"] == "start.png"
    assert patched[end_id]["inputs"]["image"] == "end.png"
    assert patched[positive]["inputs"]["text"] == "slow push-in between the two poses"
    assert "smiling, grinning, laughing" in str(patched[negative]["inputs"]["text"])
    assert patched[flf2v]["inputs"]["width"] == 576
    assert patched[flf2v]["inputs"]["height"] == 1024
    duration_ids = comfy.find_nodes_by_title(patched, "Float (Duration)")
    assert len(duration_ids) == 1
    assert patched[duration_ids[0]]["inputs"]["value"] == 2.5
    active = [
        node_id
        for node_id in comfy.find_nodes_by_class(patched, "KSamplerAdvanced")
        if (patched[node_id].get("inputs") or {}).get("add_noise") == "enable"
    ]
    assert len(active) == 1
    assert patched[active[0]]["inputs"]["noise_seed"] == 99
    # The source workflow is never mutated.
    assert workflow[start_id]["inputs"]["image"] == orig_start
    assert workflow[end_id]["inputs"]["image"] == orig_end


def test_patch_wan_flf2v_workflow_requires_loadimage_links() -> None:
    bare: dict[str, Any] = {
        "1": {"class_type": "WanFirstLastFrameToVideo", "inputs": {}},
    }
    with pytest.raises(ValueError, match="start_image/end_image links"):
        comfy.patch_wan_flf2v_workflow(
            bare,
            image="a.png",
            end_image="b.png",
            motion_prompt="m",
            width=576,
            height=1024,
            duration_sec=2.5,
            seed=1,
        )


def test_resolve_end_image(tmp_path: Path) -> None:
    scene = Scene.model_validate(make_scene(scene_id=1))
    # Not set (the normal case): the FLF2V route never activates.
    assert comfy._resolve_end_image(tmp_path, scene) is None

    (tmp_path / "01_images").mkdir()
    end = tmp_path / "01_images" / "scene_01_end.png"
    end.write_bytes(png_bytes())
    scene.end_image_path = "01_images/scene_01_end.png"
    assert comfy._resolve_end_image(tmp_path, scene) == end

    # Set but missing on disk: degrade to plain I2V instead of failing.
    scene.end_image_path = "01_images/missing_end.png"
    assert comfy._resolve_end_image(tmp_path, scene) is None

    # Absolute paths are honoured as-is.
    scene.end_image_path = str(end)
    assert comfy._resolve_end_image(tmp_path, scene) == end


def test_render_clips_uses_flf2v_route_when_end_image_on_disk(
    tmp_path: Path,
) -> None:
    """A scene whose ``end_image_path`` is set AND on disk animates through
    ``WanFirstLastFrameToVideo`` (start -> end) instead of free I2V drift."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    (project / "01_images" / "scene_01_end.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.5,
                image_path="01_images/scene_01.png",
                end_image_path="01_images/scene_01_end.png",
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=3.5),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="wan",
    )
    assert [result.status for result in results] == ["rendered"]
    assert "(flf2v)" in results[0].detail
    # Both keyframes upload: start first, end second.
    assert state["uploads"] == 2
    workflow = state["workflows"][0]
    flf2v = _single(workflow, "WanFirstLastFrameToVideo")
    start_id = comfy._link_target(workflow[flf2v]["inputs"]["start_image"])
    end_id = comfy._link_target(workflow[flf2v]["inputs"]["end_image"])
    assert workflow[start_id]["inputs"]["image"] == "upload_1.png"
    assert workflow[end_id]["inputs"]["image"] == "upload_2.png"
    assert comfy.find_nodes_by_class(workflow, "WanImageToVideo") == []
    assert comfy.find_nodes_by_class(workflow, "LoadVideo") == []
    assert (project / "02_clips" / "scene_01.mp4").is_file()
    persisted = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert persisted["scenes"][0]["clip_status"] == "rendered"


def test_render_clips_falls_back_to_i2v_when_end_image_missing(
    tmp_path: Path,
) -> None:
    """``end_image_path`` set but the file is NOT on disk: the clip degrades
    to plain Wan 2.2 I2V (one upload) instead of failing."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=2.5,
                image_path="01_images/scene_01.png",
                end_image_path="01_images/missing_end.png",
            ),
            make_scene(scene_id=2, duration_sec=4.5),
            make_scene(scene_id=3, duration_sec=4.5),
            make_scene(scene_id=4, duration_sec=3.5),
        ],
    )
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=b"mp4-bytes")
    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
        video_backend="wan",
    )
    assert [result.status for result in results] == ["rendered"]
    assert "(flf2v)" not in results[0].detail
    assert state["uploads"] == 1  # keyframe only
    workflow = state["workflows"][0]
    assert comfy.find_nodes_by_class(workflow, "WanFirstLastFrameToVideo") == []
    assert len(comfy.find_nodes_by_class(workflow, "WanImageToVideo")) == 1


# ---------------------------------------------------------------------------
# Smart auto-cast: best-scored source frame wins
# ---------------------------------------------------------------------------


def _scored_cast_project(tmp_path: Path, hints: list[str]) -> Path:
    """v2v project with one scene per ``visual_hint``, every frame on disk."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    scenes = []
    for index, hint in enumerate(hints, start=1):
        frame = f"00_source/frame_{index:02d}.png"
        (project / frame).write_bytes(png_bytes())
        scenes.append(
            make_scene(
                scene_id=index,
                duration_sec=3.0,
                character_refs=["gon_freecss"],
                source_frame_path=frame,
                visual_hint=hint,
            )
        )
    # Pad with neutral scenes (no character_refs) so the manifest passes the
    # 15-95 s total-duration validator; the scorer skips them.
    next_id = len(hints) + 1
    for _ in range(round((15.0 - 3.0 * len(hints)) / 3.0)):
        scenes.append(make_scene(scene_id=next_id, duration_sec=3.0))
        next_id += 1
    data = make_manifest(characters=["Gon Freecss"], v2v_mode=True, scenes=scenes)
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_v2v_cast_score_markers() -> None:
    # Frontal face shot: +1 per bonus (face, close-up, eyes — all conditional
    # bonuses fire because no penalty matched).
    assert comfy._v2v_cast_score("clear close-up of the face, eyes visible") == 3.0
    # Penalty markers dominate the bonus: -5.0 each (Fix 4a).
    assert comfy._v2v_cast_score("seen from behind, blurry motion smear") == -10.0
    # "faceless" no longer trips the "face" bonus: four penalties (-20).
    assert comfy._v2v_cast_score("faceless shadow silhouette, no face, from behind") == -20.0
    # A face shot outscores a from-behind shot.
    assert comfy._v2v_cast_score("frontal portrait, face and eyes clear") > (
        comfy._v2v_cast_score("back of the head, from behind")
    )


def test_v2v_cast_score_word_boundary_penalties_block_body_part_frames() -> None:
    """Fix 4a: word-boundary regexes, not substrings. The two real gon_vs_pitou
    failures — a prone body and a hand macro — must never score positively."""
    # "lying face down on cold stone floor": the old substring scan gave the
    # "face" bonus (+1) and cast the frame as picture 2.
    assert (
        comfy._v2v_cast_score(
            "1 person visible; pale lifeless long-haired man lying face down "
            "on cold stone floor."
        )
        <= 0
    )
    # "extreme close-up of a massive muscular hand": the old scan gave the
    # "close-up" bonus (+1) despite the body-part content.
    assert (
        comfy._v2v_cast_score(
            "1 person visible; extreme close-up of a massive muscular hand "
            "engulfed in blazing white light"
        )
        <= 0
    )
    # Word boundaries: "hands" (plural) is NOT penalized, "hand" is.
    assert comfy._v2v_cast_score("two hands clasped together") == 0.0
    assert comfy._v2v_cast_score("a single hand reaches out") == -5.0
    # "eyes" never trips the singular "eye" penalty (word boundary).
    assert comfy._v2v_cast_score("wide expressive eyes") == 1.0


def test_v2v_cast_score_conditional_bonuses() -> None:
    """Fix 4a: "eyes" only without a macro/extreme-close-up/eye penalty,
    "face" only without a face-down/no-face/faceless penalty, "close-up"
    only when NO penalty fired at all; portrait/facial/medium are unconditional."""
    # Unconditional bonuses.
    assert comfy._v2v_cast_score("medium portrait, facial features clear") == 3.0
    # "eyes" bonus suppressed by a body-part penalty (macro).
    assert comfy._v2v_cast_score("macro shot, eyes barely visible") == -5.0
    # "face" bonus suppressed by the face-down penalty.
    assert comfy._v2v_cast_score("lying face down, face on the floor") == -5.0
    # "close-up" bonus suppressed when any penalty fired (blurry).
    assert comfy._v2v_cast_score("blurry close-up of a face") == -4.0
    # Clean close-up: all three conditional bonuses fire.
    assert comfy._v2v_cast_score("close-up of a face with long white hair") == 2.0


def test_v2v_cast_score_no_visible_marker_narrowed() -> None:
    # Regression (gon_vs_pitou_v2 S9/S10): the broad "no visible" penalty
    # fired on "no visible non-human traits" — the VLM reporting that the
    # frame shows NO feline ears/tail, not an occluded face — zeroing an
    # otherwise perfectly castable close-up (face + close-up + eyes bonuses).
    hint = (
        "A close-up shows a young woman with wavy white-silver hair and "
        "golden-amber eyes, appearing feminine, with no visible non-human "
        "traits. Her face is partially in shadow, with visible skin texture "
        "and sweat droplets, and her eyes are wide and expressive."
    )
    assert comfy._v2v_cast_score(hint) == 3.0
    # The bare "no visible" marker is gone; the narrowed occlusion regexes
    # remain (Fix 4a: word-boundary patterns, not substrings).
    assert not any(
        re.search(pattern, "no visible")
        for pattern in comfy._V2V_CAST_PENALTY_PATTERNS
    )
    for variant in ("no visible face", "no visible person", "no visible human"):
        assert any(
            re.search(pattern, variant)
            for pattern in comfy._V2V_CAST_PENALTY_PATTERNS
        )


@pytest.mark.parametrize(
    "hint",
    [
        "no visible face, only shadow",
        "no visible person in frame",
        "no visible human form",
    ],
)
def test_v2v_cast_score_narrowed_no_visible_markers_still_penalize(
    hint: str,
) -> None:
    # Genuine occlusion wording still carries the penalty.
    assert comfy._v2v_cast_score(hint) < 0


def test_v2v_fallback_ref_picks_best_scored_frame(tmp_path: Path) -> None:
    project = _scored_cast_project(
        tmp_path,
        [
            "seen from behind, blurry",
            "close-up of the face, eyes visible",
            "wide empty street",
        ],
    )
    best = comfy._v2v_fallback_ref(project, "gon_freecss")
    assert best is not None
    assert best.name == "frame_02.png"  # the face shot wins


def test_v2v_fallback_ref_all_faceless_keeps_first_frame(tmp_path: Path) -> None:
    project = _scored_cast_project(
        tmp_path,
        ["faceless silhouette from behind", "no face visible, back of the head"],
    )
    best = comfy._v2v_fallback_ref(project, "gon_freecss")
    assert best is not None
    # Nothing scores positively: the character is faceless everywhere, so the
    # first on-disk frame wins.
    assert best.name == "frame_01.png"


def test_v2v_fallback_ref_tie_goes_to_earliest_scene(tmp_path: Path) -> None:
    project = _scored_cast_project(
        tmp_path, ["close-up of the face", "close-up of the face"]
    )
    best = comfy._v2v_fallback_ref(project, "gon_freecss")
    assert best is not None
    assert best.name == "frame_01.png"


# ---------------------------------------------------------------------------
# MMAudio workflow cleanup + build approval gate
# ---------------------------------------------------------------------------


def test_mmaudio_workflow_dead_nodes_removed() -> None:
    """The unused MMAudio nodes 97/98 are gone; the download path stays on 107."""
    workflow = comfy.load_workflow(comfy.MMAUDIO_WORKFLOW)
    assert "97" not in workflow
    assert "98" not in workflow
    assert workflow["107"]["class_type"] == "SaveAudioAdvanced"
    # No input link dangles at a deleted node.
    for node_id, node in workflow.items():
        for key, value in (node.get("inputs") or {}).items():
            target = comfy._link_target(value)
            assert target is None or target in workflow, f"{node_id}.{key} -> {value}"


def test_build_stop_after_images_only_renders_keyframes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--stop-after-images`` renders ONLY the keyframes and returns before
    foley/music/tts/subtitles/assemble (the human review gate)."""
    project = tmp_path / "proj"
    project.mkdir()
    (project / "manifest.json").write_text(json.dumps(make_manifest()), encoding="utf-8")
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        cli, "render", lambda project_dir, **kw: calls.append(("render", kw))
    )
    monkeypatch.setattr(cli, "foley", lambda *a, **kw: calls.append(("foley", {})))
    monkeypatch.setattr(cli, "music", lambda *a, **kw: calls.append(("music", {})))
    monkeypatch.setattr(cli, "tts", lambda *a, **kw: calls.append(("tts", {})))
    monkeypatch.setattr(
        cli, "subtitles", lambda *a, **kw: calls.append(("subtitles", {}))
    )
    monkeypatch.setattr(cli, "assemble", lambda *a, **kw: calls.append(("assemble", {})))

    cli.build(project, stage_all=False, no_unload=False, stop_after_images=True)
    assert [name for name, _ in calls] == ["render"]
    assert calls[0][1]["stage"] == "images"

    # The default build still chains the whole pipeline.
    calls.clear()
    monkeypatch.setattr(comfy, "mmaudio_workflow_path", lambda: None)
    monkeypatch.setattr(cli, "_music_pending", lambda project_dir, *, stage_all: False)
    cli.build(project, stage_all=False, no_unload=False)
    # Cinema v5: images -> tts -> clips (the narration wav exists on disk
    # before the clips stage renders and sizes itself to it).
    assert [name for name, _ in calls] == [
        "render",
        "tts",
        "render",
        "subtitles",
        "assemble",
    ]
    assert [kw["stage"] for name, kw in calls if name == "render"] == ["images", "clips"]


# ---------------------------------------------------------------------------
# Director hard rules: SCRIPT LOCK, FACING LOCK, v2v hard-rules block
# ---------------------------------------------------------------------------


def test_generate_v2v_manifest_script_lock_in_prompt() -> None:
    """A user-supplied ``script`` becomes a SCRIPT LOCK block: the exact lines
    distributed chronologically where they land dramatically best; ja reels
    keep the user lines verbatim in subtitle_text and write the dramatic
    equivalent in NATURAL Japanese (the pipeline phoneticizes narration_text
    for the TTS)."""
    segments = _segments(6)
    script = (
        "el dolor nunca muere\n"
        "el poder del viento despierta\n"
        "la aldea cae en silencio\n"
        "los ojos blancos arden\n"
        "el viento corta la noche\n"
        "ningún dios detendrá esto"
    )
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Pain returns",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
        subtitle_language="es",
        script=script,
    )
    up = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "SCRIPT LOCK — the user supplied the EXACT narration script" in up
    assert '[1] "el dolor nunca muere"' in up
    assert '[2] "el poder del viento despierta"' in up
    assert '[3] "la aldea cae en silencio"' in up
    assert '[6] "ningún dios detendrá esto"' in up
    # Chronological dramatic distribution, not scene-index forcing.
    assert "IN CHRONOLOGICAL ORDER" in up
    assert 'narration_text: ""' in up
    assert "NEVER take dialogue from the whisper" in up
    # ja + subtitle_language: user lines verbatim in subtitle_text, dramatic
    # equivalent in NATURAL Japanese (the pipeline phoneticizes narration).
    assert "VERBATIM" in up
    assert "NATURAL Japanese (kanji + kana)" in up

    # ja WITHOUT subtitle_language keeps the natural-narration rule.
    no_sub_client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Pain returns",
        segments,
        language="ja",
        settings=make_settings(),
        client=no_sub_client,
        script=script,
    )
    up3 = no_sub_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "keeping the exact wording, order and intent" in up3
    assert "VERBATIM" not in up3

    # A blank/whitespace-only script adds no lock block.
    blank_client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Pain returns",
        segments,
        language="ja",
        settings=make_settings(),
        client=blank_client,
        subtitle_language="es",
        script="   \n\t\n",
    )
    up2 = blank_client.chat.completions.calls[0]["messages"][1]["content"]
    assert "SCRIPT LOCK" not in up2


def test_v2v_keyframe_prompt_orientation_pinned_in_both_branches() -> None:
    """Root-cause fix: the old shared preservation clause (FACING LOCK,
    "never turn a back-facing or prone character toward the camera") is gone
    with the T2I scaffolding — orientation is now pinned by each branch's
    pure-translation wording: the normal branch preserves picture 1's exact
    composition, camera angle and pose; the faceless branch preserves the
    exact silhouette, hair shape and pose."""
    normal = comfy._v2v_keyframe_prompt(
        landscape=False, portraits=0, scene_prompt="hero standing in the rain"
    )
    assert (
        "Strictly preserve picture 1's exact composition, camera angle, "
        "zoom level, pose" in normal
    )
    assert "FACING LOCK" not in normal
    faceless = comfy._v2v_keyframe_prompt(
        landscape=False,
        portraits=1,
        scene_prompt="faceless shadow silhouette in the dark",
    )
    assert "Preserve picture 1's exact silhouette, hair shape, pose" in faceless
    assert "FACING LOCK" not in faceless
    # The faceless branch never carries a portrait addendum: demanding
    # performer matching on a faceless shot invented the extra face (the
    # scene_08 sabotage).
    assert "picture 2" not in faceless.lower()


def test_v2v_hard_rules_reach_director_prompt() -> None:
    """ANTI-WORD-TRAP / MOTION LOCK / V2V SETTING PRESERVATION live in
    V2V_AURA_EYE_RULES and ride the v2v Director prompt whenever visual
    hints exist."""
    from studio import prompts

    rules = prompts.V2V_AURA_EYE_RULES
    assert "ANTI-WORD-TRAP" in rules
    assert "MOTION LOCK" in rules
    assert "V2V SETTING PRESERVATION" in rules
    assert "completely motionless dead body, zero body movement" in rules

    segments = _segments(6)
    for segment in segments:
        segment["visual_hint"] = "young man with orange hair, face visible in the rain"
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Gon vs Pitou",
        segments,
        language="ja",
        settings=make_settings(),
        client=client,
        subtitle_language="es",
    )
    up = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "ANTI-WORD-TRAP" in up
    assert "MOTION LOCK" in up
    assert "V2V SETTING PRESERVATION" in up


# ---------------------------------------------------------------------------
# MCP parity with the CLI
# ---------------------------------------------------------------------------


def test_mcp_render_episode_parity_with_cli() -> None:
    """MCP render_episode exposes the CLI knobs (scene/hq/use_vace/no_refs)
    with the CLI defaults, and create_from_video the new max_scenes/script
    params."""
    from studio import mcp_server

    sig = inspect.signature(mcp_server.render_episode)
    assert sig.parameters["scene"].default is None
    assert sig.parameters["hq"].default is True
    assert sig.parameters["use_vace"].default is False
    assert sig.parameters["no_refs"].default is False
    with pytest.raises(ValueError, match="scene must be >= 1"):
        mcp_server.render_episode("some_project", scene=0)

    create_sig = inspect.signature(mcp_server.create_from_video)
    assert create_sig.parameters["max_scenes"].default == 18
    assert create_sig.parameters["script"].default is None


# ---------------------------------------------------------------------------
# Zero-cast v2v auto-cast (MCP) + cast_episode tool
# ---------------------------------------------------------------------------


def _mcp_v2v_render_project(projects: Path) -> Path:
    """Minimal healthy v2v project (frames on disk) for MCP render tests."""
    project = projects / "gon_vs_pitou"
    (project / "00_source").mkdir(parents=True)
    for index in range(1, 5):
        (project / "00_source" / f"frame_{index:02d}.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        characters=["gon"],
        scenes=[
            make_scene(
                scene_id=index,
                duration_sec=4.0,
                character_refs=["gon"],
                source_frame_path=f"00_source/frame_{index:02d}.png",
            )
            for index in range(1, 5)
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def _wire_mcp_render(monkeypatch: pytest.MonkeyPatch, projects: Path) -> dict[str, Any]:
    """Wire mcp_server.render_episode/cast_episode so no ComfyUI/VRAM call
    happens; returns the call counters."""
    from studio import comfy, mcp_server

    calls: dict[str, Any] = {"cast": [], "unload": 0, "free": 0}
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(mcp_server.vram, "check_comfyui_health", lambda **kwargs: None)
    monkeypatch.setattr(
        mcp_server.vram,
        "unload_strata",
        lambda **kwargs: calls.__setitem__("unload", calls["unload"] + 1),
    )
    monkeypatch.setattr(
        mcp_server.vram,
        "free_comfyui",
        lambda **kwargs: calls.__setitem__("free", calls["free"] + 1),
    )
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    # cast_episode fetches missing web refs before casting (character-fidelity
    # pipeline); the v2v render projects never reach it, but wire it anyway so
    # no test can ever hit the network.
    monkeypatch.setattr(
        mcp_server, "ensure_character_refs", lambda characters, *a, **kw: []
    )

    def fake_cast(project_dir: Path, characters: list[str], **kwargs: Any) -> list[Any]:
        calls["cast"].append((characters, kwargs))
        return [SimpleNamespace(name=characters[0], status="rendered", detail="ok")]

    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    monkeypatch.setattr(comfy, "render_images", lambda *args, **kwargs: [])
    monkeypatch.setattr(comfy, "render_clips", lambda *args, **kwargs: [])
    return calls


def test_mcp_render_episode_v2v_empty_refs_auto_casts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity with the CLI: a zero-cast v2v project auto-casts from the
    source frames (no anime-refs download) and reports it in summary."""
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    _mcp_v2v_render_project(projects)
    calls = _wire_mcp_render(monkeypatch, projects)
    summary = mcp_server.render_episode("gon_vs_pitou", stage="images", no_unload=True)
    assert [characters for characters, _ in calls["cast"]] == [["gon"]]
    assert summary["casting"] == [
        {"label": "gon", "status": "rendered", "detail": "ok"}
    ]
    assert calls["free"] == 1


def test_mcp_render_episode_v2v_existing_refs_skip_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    project = _mcp_v2v_render_project(projects)
    (project / "00_refs").mkdir()
    (project / "00_refs" / "gon_real.png").write_bytes(png_bytes())
    calls = _wire_mcp_render(monkeypatch, projects)
    summary = mcp_server.render_episode("gon_vs_pitou", stage="images", no_unload=True)
    assert calls["cast"] == []
    assert summary["casting"] == [
        {
            "label": "v2v",
            "status": "skipped",
            "detail": "source frames on disk - refs/cast preflight skipped",
        }
    ]


def test_mcp_render_episode_v2v_no_refs_flag_skips_auto_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    _mcp_v2v_render_project(projects)
    calls = _wire_mcp_render(monkeypatch, projects)
    summary = mcp_server.render_episode(
        "gon_vs_pitou", stage="images", no_unload=True, no_refs=True
    )
    assert calls["cast"] == []
    assert summary["casting"][0]["status"] == "skipped"


def test_mcp_cast_episode_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """cast_episode: resolves the project, runs the VRAM handshake, casts the
    manifest cast (or one character) and frees ComfyUI in finally."""
    from studio import mcp_server

    projects = tmp_path / "projects"
    projects.mkdir()
    project = projects / "gon_ep"
    project.mkdir()
    data = make_manifest(
        v2v_mode=True,
        characters=["gon", "pitou"],
        scenes=[make_scene(scene_id=index, duration_sec=4.0) for index in range(1, 5)],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls = _wire_mcp_render(monkeypatch, projects)

    result = mcp_server.cast_episode("gon_ep")
    assert result["project_id"] == "test_reel"
    assert result["casting"] == [{"label": "gon", "status": "rendered", "detail": "ok"}]
    assert calls["cast"][0][0] == ["gon", "pitou"]  # manifest cast by default
    assert calls["unload"] == 1  # Strata freed before casting
    assert calls["free"] == 1  # ComfyUI freed afterwards

    # Single-character re-cast with force, skipping the Strata unload.
    mcp_server.cast_episode("gon_ep", character="pitou", force=True, no_unload=True)
    assert calls["cast"][1][0] == ["pitou"]
    assert calls["cast"][1][1]["force"] is True
    assert calls["unload"] == 1


def test_mcp_registers_cast_episode() -> None:
    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "cast_episode" in names

# ---------------------------------------------------------------------------
# Points 4+5: key-character detection + anonymous-extras handling
# ---------------------------------------------------------------------------


def test_generate_v2v_manifest_key_character_detection_prompt_lock() -> None:
    """Point 4: the v2v Director prompt MUST order the LLM to auto-include
    every named/key character visible in a visual_hint, using the series
    context from the idea (the Kite example)."""
    segments = _segments(6)
    segments[0]["visual_hint"] = (
        "1 person visible: pale scarred man with long white hair lying on the ground"
    )
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Hunter x Hunter Gon vs Pitou",
        segments,
        settings=make_settings(),
        client=client,
    )
    up = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "KEY-CHARACTER DETECTION (mandatory)" in up
    assert "'characters' AND 'character_profiles' EVERY named/key character" in up
    # The canonical example: the idea mentions only Gon vs Pitou, yet the
    # hint of the pale scarred white-haired man must force Kite into the cast.
    assert "Hunter x Hunter Gon vs Pitou" in up
    assert "that figure is KITE" in up
    assert "include 'Kite' in 'characters'" in up
    assert "'kite' in that scene's 'character_refs'" in up


def test_generate_v2v_manifest_anonymous_extras_rule_prompt_lock() -> None:
    """Point 5: 'characters'/'character_profiles' are ONLY for named/key
    characters; anonymous extras stay uncasted ('character_refs': [])."""
    client = _FakeOpenAIClient([json.dumps(_v2v_llm_payload(6))])
    director.generate_v2v_manifest(
        "Hunter x Hunter",
        _segments(6),
        settings=make_settings(),
        client=client,
    )
    up = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "ONLY for named/key" in up
    assert "NEVER add anonymous extras" in up
    assert "nameless guards" in up
    assert "'character_refs': []" in up


def _v2v_extras_project(tmp_path: Path, hint: str | None) -> Path:
    """v2v project whose scene 1 has NO cast refs; the hint decides the shot."""
    project = tmp_path / "proj"
    (project / "00_source").mkdir(parents=True)
    (project / "00_source" / "frame_01.png").write_bytes(png_bytes())
    data = make_manifest(
        v2v_mode=True,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=[],
                source_frame_path="00_source/frame_01.png",
                visual_hint=hint,
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project


def test_render_images_v2v_extras_scene_keeps_human_branch_without_portraits(
    tmp_path: Path,
) -> None:
    """character_refs=[] + a hint showing people -> ANONYMOUS EXTRAS shot:
    human-anatomy branch, ZERO portraits, Qwen Edit translates picture 1."""
    project = _v2v_extras_project(
        tmp_path, "3 people visible: nameless soldiers looking up"
    )
    manifest = ProjectManifest.model_validate(
        json.loads((project / "manifest.json").read_text())
    )
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project,
        manifest,
        settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
        client=client,
        scene=1,
    )
    assert [result.status for result in results] == ["rendered"]
    # One upload only: the source frame (no cast portrait exists to upload).
    assert state["uploads"] == 1
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    # Human (normal) branch, NOT the environment branch, and no picture-2
    # clause: Qwen Edit translates picture 1 shot for shot.
    assert "Transform the 2D anime frame" in text
    assert "Strictly preserve picture 1's exact composition" in text
    assert "Pure uninhabited empty environment" not in text
    assert "picture 2" not in text.lower()


def test_render_images_v2v_empty_shot_takes_environment_branch(
    tmp_path: Path,
) -> None:
    """character_refs=[] with NO hint (or a zero-person hint) -> truly empty
    shot: the people-free environment branch."""
    for hint in (None, "0 people visible: empty ruined street"):
        project = _v2v_extras_project(tmp_path, hint)
        sub = tmp_path / f"case-{hint is None}"
        project.rename(sub)
        tmp_path.mkdir(exist_ok=True)
        project = sub
        manifest = ProjectManifest.model_validate(
            json.loads((project / "manifest.json").read_text())
        )
        client, state = make_comfy_mock(view_content=png_bytes())
        results = comfy.render_images(
            project,
            manifest,
            settings=make_settings(comfyui_url=DEAD_COMFYUI_URL),
            client=client,
            scene=1,
        )
        assert [result.status for result in results] == ["rendered"]
        workflow = state["workflows"][0]
        positive, _ = comfy.qwen_text_encode_nodes(workflow)
        text = workflow[positive]["inputs"]["prompt"]
        assert "Pure uninhabited empty environment and atmosphere only" in text
        # NOT the normal-character branch: no camera-angle preservation
        # wording, no facial vocabulary.
        assert "Strictly preserve picture 1's exact composition" not in text
        assert "facial expression" not in text


def test_export_frame_at_offsets_clamps_past_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Offsets are clamped against the ACTUAL segment duration (leaving ~0.1 s
    # before EOF): the planned window can exceed the real file when the
    # encoder quantises to whole 16 fps frames, and seeking past EOF makes
    # ffmpeg exit 0 without writing a frame (gon_vs_pitou_v6: seg_13 was
    # 1.6875 s but planned-window offsets reached past it).
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: 1.7)
    commands: list[list[str]] = []

    def fake_run_tool(command: list[str], what: str) -> str:
        commands.append(command)
        # Simulate ffmpeg: only write a frame when the seek lands in the file.
        seek = float(command[command.index("-ss") + 1])
        if seek <= 1.7:
            Path(command[-1]).write_bytes(b"frame")
        return ""

    monkeypatch.setattr(v2v, "_run_tool", fake_run_tool)
    monkeypatch.setattr(v2v, "_score_frame", lambda p: (50.0, 128.0))

    dest = tmp_path / "frame_13.png"
    # Offsets computed from a planned 2.5 s window that overflows the real file.
    v2v._export_frame_at_offsets(tmp_path / "seg_13.mp4", dest, [1.5, 1.8, 2.1])

    assert dest.exists()
    # All seeks must be clamped to duration - 0.1 = 1.6.
    assert commands, "ffmpeg was never invoked"
    for cmd in commands:
        seek = float(cmd[cmd.index("-ss") + 1])
        assert seek <= 1.6 + 1e-9


def test_export_frame_at_offsets_falls_back_to_first_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # When every candidate misses (e.g. unreadable segment), the function
    # retries at -ss 0.0 — the first frame is always seekable in a valid file.
    monkeypatch.setattr(v2v, "_probe_duration", lambda p: 2.0)

    def fake_run_tool(command: list[str], what: str) -> str:
        out = Path(command[-1])
        # Only the fallback candidate produces a file.
        if out.name == "fallback_000.png":
            out.write_bytes(b"fallback")
        return ""

    monkeypatch.setattr(v2v, "_run_tool", fake_run_tool)
    monkeypatch.setattr(v2v, "_score_frame", lambda p: (50.0, 128.0))

    dest = tmp_path / "frame_01.png"
    v2v._export_frame_at_offsets(tmp_path / "seg_01.mp4", dest, [0.5, 0.75, 1.0])

    assert dest.exists()
    assert dest.read_bytes() == b"fallback"
