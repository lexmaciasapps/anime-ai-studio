"""Bloque 7: source-video ingestion for the Wan VACE video-to-video route.

:func:`fetch_source_video` brings a source clip into the project (local file
copy, or ``yt-dlp`` download with an optional time section), and
:func:`segment_source_video` cuts it into clean per-scene segments with ffmpeg:
scene-change detection (``gt(scene,T)``), in-bounds cleaning
(``min_seg_sec``-``max_seg_sec``), silent 16 fps exports
(``00_source/seg_XX.mp4``), the best representative frame of each segment
(``00_source/frame_XX.png``: four candidates at 20/40/60/80%, scored by
sharpness and visibility) and a faster-whisper transcript hint per segment
from a temporary mono 16 kHz wav that is deleted immediately after
transcription. The original audio is used for transcript hints ONLY: segments
are exported with ``-an`` and the source audio never reaches the final video.

Bloque 8 adds the "Ojos del Director" pass: after segmentation,
:func:`studio.vision.describe_frames` describes every representative frame
with a local VLM and the description is stored as the segment's
``visual_hint`` (ground truth for the v2v Director).
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import soundfile as sf

if TYPE_CHECKING:  # pragma: no cover - typing only
    from studio.config import Settings

#: Project subdirectory that holds the source video, segments and frames.
SOURCE_SUBDIR = "00_source"
#: Segments are exported at 16 fps (Wan VACE's native rate); the default
#: max_seg_sec 5.0 keeps every segment within Wan's 25-81 frame latent clamp
#: (~81 frames at 16 fps).
SEGMENT_FPS = 16
#: Wan VACE clamps the clip length to 25-81 frames at 16 fps (~5.06 s): a
#: segment longer than this would be truncated by the sampler, so it is a hard
#: cap on top of ``max_seg_sec`` no matter what the caller passes.
VACE_HARD_MAX_SEGMENT_SEC = 5.0
#: Representative-frame candidate ratios inside each segment (20/40/60/80%):
#: the winner is the sharpest, well-exposed candidate of the four.
_FRAME_CANDIDATE_RATIOS = (0.2, 0.4, 0.6, 0.8)
#: Visibility gates on a candidate's mean luma (0-255): below the floor the
#: frame is near-black, above the ceiling it is blown-white — both are
#: rejected UNLESS every candidate is gated (a genuinely dark source still
#: needs a frame, so the closest-to-band candidate wins then).
_FRAME_MIN_MEAN_LUMA = 12.0
_FRAME_MAX_MEAN_LUMA = 243.0
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
#: yt-dlp format selection: <=1080p mp4 with m4a audio, plain mp4 fallback.
_YTDLP_FORMAT = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"


def fetch_source_video(
    project_dir: Path,
    source: str,
    *,
    start: str | None = None,
    end: str | None = None,
) -> Path:
    """Copy or download ``source`` into ``<project_dir>/00_source/source.mp4``.

    Local paths are copied with :func:`shutil.copy2`; ``http(s)`` URLs go
    through the ``yt-dlp`` system binary (mp4 mux, <=1080p) and, when
    ``start``/``end`` are given, only that section is fetched with keyframes
    forced at the cuts. The original audio is kept for in-memory transcript
    hints only — segments are exported silent and the source audio never
    reaches the final video.
    """
    project_dir = Path(project_dir)
    source_dir = project_dir / SOURCE_SUBDIR
    source_dir.mkdir(parents=True, exist_ok=True)
    dest = source_dir / "source.mp4"
    source = source.strip()
    if _URL_RE.match(source):
        yt_dlp = shutil.which("yt-dlp")
        if yt_dlp is None:
            raise FileNotFoundError(
                "yt-dlp is required to download http(s) sources — install it "
                "(pip install yt-dlp) or pass a local file path instead"
            )
        command = [
            yt_dlp,
            "-f",
            _YTDLP_FORMAT,
            "--merge-output-format",
            "mp4",
            "-o",
            str(dest),
        ]
        if start is not None or end is not None:
            command += [
                "--download-sections",
                f"*{start or ''}-{end or ''}",
                "--force-keyframes-at-cuts",
            ]
        command.append(source)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"yt-dlp failed: {result.stderr.strip()[-2000:]}")
    else:
        src = Path(source).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"source video not found: {src}")
        shutil.copy2(src, dest)
    if not dest.is_file():
        raise RuntimeError(f"fetch_source_video produced no file at {dest}")
    return dest


def _run_tool(command: list[str], what: str) -> str:
    """Run an ffmpeg/ffprobe command; return stderr on failure diagnostics."""
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"{what} failed: {result.stderr.strip()[-2000:]}")
    return result.stderr


def _probe_duration(source: Path) -> float:
    """Duration in seconds via ffprobe (format container duration)."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(source),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()[-2000:]}")
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned no duration for {source}") from exc


def _detect_scene_cuts(source: Path, threshold: float, duration: float) -> list[float]:
    """Scene-change timestamps via ffmpeg's ``select='gt(scene,T)',showinfo``."""
    command = [
        "ffmpeg",
        "-i",
        str(source),
        "-vf",
        f"select='gt(scene,{threshold})',showinfo",
        "-f",
        "null",
        "-",
    ]
    stderr = _run_tool(command, "ffmpeg scene detection")
    found = [float(match) for match in re.findall(r"pts_time:([0-9]+\.?[0-9]*)", stderr)]
    # Drop edge hits: a cut within 0.3s of either end produces useless slivers.
    return sorted({t for t in found if 0.3 < t < duration - 0.2})


def _clean_boundaries(
    cuts: list[float],
    duration: float,
    min_seg_sec: float,
    max_seg_sec: float,
    max_segments: int,
) -> list[tuple[float, float]]:
    """Turn raw cut points into clean ``(start, stop)`` segment bounds.

    Short segments merge forward (a trailing remainder merges backward), long
    segments split evenly, and when more than ``max_segments`` survive, an even
    stride keeps a representative spread across the whole source. The stride
    stretch-to-the-end never yields a segment longer than the effective cap
    (``min(max_seg_sec, VACE_HARD_MAX_SEGMENT_SEC)``): an oversized tail is
    split into equal parts instead.
    """
    bounds = sorted({0.0, duration, *[t for t in cuts if 0.0 < t < duration]})
    raw = [(a, b) for a, b in itertools.pairwise(bounds) if b - a > 1e-3]
    if not raw:
        return [(0.0, duration)] if duration > 0 else []
    # Merge segments shorter than min_seg_sec forward into the next one.
    merged: list[tuple[float, float]] = []
    start: float | None = None
    for a, b in raw:
        if start is None:
            start = a
        if b - start >= min_seg_sec:
            merged.append((start, b))
            start = None
    if start is not None:
        # Trailing remainder: extend the previous segment (or keep it alone).
        if merged:
            merged[-1] = (merged[-1][0], duration)
        else:
            merged.append((0.0, duration))
    # Split segments longer than the effective cap into equal parts.
    split_max = min(max_seg_sec, VACE_HARD_MAX_SEGMENT_SEC)
    cleaned: list[tuple[float, float]] = []
    for a, b in merged:
        length = b - a
        if length <= split_max:
            cleaned.append((a, b))
            continue
        parts = math.ceil(length / split_max)
        step = length / parts
        for i in range(parts):
            cleaned.append((a + i * step, a + (i + 1) * step))
    # Cap at max_segments with an even stride across the source.
    if max_segments > 0 and len(cleaned) > max_segments:
        stride = len(cleaned) / max_segments
        cleaned = sorted(
            {cleaned[min(int(i * stride), len(cleaned) - 1)] for i in range(max_segments)}
        )
        # Keep full source coverage: the last kept segment reaches the end. When
        # stretching it would exceed the effective cap, split the tail into
        # equal parts instead of leaving one oversized segment.
        tail_start = cleaned[-1][0]
        span = duration - tail_start
        if span > split_max + 1e-9:
            parts = math.ceil(span / split_max)
            step = span / parts
            cleaned[-1] = (tail_start, tail_start + step)
            cleaned += [
                (tail_start + i * step, tail_start + (i + 1) * step)
                for i in range(1, parts)
            ]
        else:
            cleaned[-1] = (tail_start, duration)
    return cleaned


def _crop_filter(aspect_ratio: str) -> str:
    """Center-crop video filter landing on the project's exact aspect ratio.

    ``force_original_aspect_ratio=increase`` scales the source up until it
    covers the target frame, ``crop`` trims the overflow symmetrically and
    ``setsar=1`` normalizes the pixel aspect: the segment is never stretched
    or letterboxed, only cropped — vertical 9:16 TikTok-ready from any source.
    """
    if aspect_ratio == "9:16":
        return "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,setsar=1"
    if aspect_ratio == "16:9":
        return "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1"
    raise ValueError(f"unsupported aspect_ratio for segment export: {aspect_ratio!r}")


def _export_segment(
    source: Path,
    dest: Path,
    start: float,
    length: float,
    *,
    aspect_ratio: str = "9:16",
) -> None:
    """Silent 16 fps re-encode of one source window (``-an``: no source audio).

    The ``-vf`` crop lands every segment (and therefore its representative
    frame) on the project's exact 9:16 / 16:9 proportions without stretching.
    """
    command = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{length:.3f}",
        "-i",
        str(source),
        "-an",
        "-vf",
        _crop_filter(aspect_ratio),
        "-r",
        str(SEGMENT_FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    _run_tool(command, "ffmpeg segment export")


def _score_frame(path: Path) -> tuple[float, float] | None:
    """``(sharpness, mean luma)`` for one candidate frame, or None if unreadable.

    Sharpness is the variance of the image gradients (numpy finite differences
    on the grayscale image): a sharp frame has strong, varied edges, while a
    blurry or motion-smeared frame collapses toward zero. Mean luma feeds the
    visibility gate (near-black / blown-white rejection).
    """
    try:
        import numpy as np
        from PIL import Image

        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    except (OSError, ValueError):
        return None
    if gray.size == 0:
        return None
    gradients = np.gradient(gray)
    sharpness = float(sum(float(np.var(axis)) for axis in gradients))
    return sharpness, float(gray.mean())


def _pick_best_frame(scored: list[tuple[Path, tuple[float, float] | None]]) -> Path:
    """Pick the frame winner from ``(path, score)`` candidates.

    Visible candidates (mean luma inside the gate) compete on sharpness. When
    every candidate is gated or undecodable (a genuinely dark or overexposed
    source), the readable candidate closest to the visible luma band wins
    (sharper wins ties), so a representative frame is always produced.
    """
    visible = [
        (score[0], path)
        for path, score in scored
        if score is not None and _FRAME_MIN_MEAN_LUMA <= score[1] <= _FRAME_MAX_MEAN_LUMA
    ]
    if visible:
        return max(visible, key=lambda item: item[0])[1]

    def distance_to_band(score: tuple[float, float]) -> float:
        luma = score[1]
        if luma < _FRAME_MIN_MEAN_LUMA:
            return _FRAME_MIN_MEAN_LUMA - luma
        if luma > _FRAME_MAX_MEAN_LUMA:
            return luma - _FRAME_MAX_MEAN_LUMA
        return 0.0

    readable = [(score, path) for path, score in scored if score is not None]
    if readable:
        return min(readable, key=lambda item: (distance_to_band(item[0]), -item[0][0]))[1]
    return scored[0][0]  # nothing decodable: keep ffmpeg's first candidate


def _export_frame(video: Path, dest: Path, length: float) -> None:
    """Best representative frame of a segment: 4 candidates, scored, winner kept.

    Extracts candidate frames at 20/40/60/80% of the segment's OWN timeline
    (the seek never runs at source time — see ``segment_source_video``),
    scores each by sharpness (gradient variance) and visibility (mean luma:
    near-black and blown-white frames are rejected), writes the winner to
    ``dest`` and deletes every temporary candidate. When ffmpeg exits 0
    without writing ANY candidate, the call fails loudly instead of silently
    shipping a project with missing source frames.
    """
    with tempfile.TemporaryDirectory(prefix="studio_frame_") as temp_dir:
        scored: list[tuple[Path, tuple[float, float] | None]] = []
        for index, ratio in enumerate(_FRAME_CANDIDATE_RATIOS):
            candidate = Path(temp_dir) / f"candidate_{index}.png"
            command = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ratio * length:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(candidate),
            ]
            _run_tool(command, "ffmpeg frame export")
            if candidate.is_file():
                scored.append((candidate, _score_frame(candidate)))
        if not scored:
            raise RuntimeError(f"ffmpeg frame export produced no file for {video}")
        shutil.copy2(_pick_best_frame(scored), dest)
    if not dest.is_file():
        # Defensive: the temp cleanup never touches dest, but the old
        # silent-no-op failure mode must stay impossible.
        raise RuntimeError(f"ffmpeg frame export produced no file at {dest}")


def _load_whisper(settings: Settings) -> Any:
    """Load faster-whisper once for the whole segmentation pass."""
    from faster_whisper import WhisperModel  # lazy: heavy import, v2v path only

    return WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type="int8",
    )


def _transcribe_segment(
    source: Path,
    start: float,
    length: float,
    *,
    model: Any,
) -> str:
    """Transcript hint for one source window (temporary wav, deleted at once)."""
    temp_dir = Path(tempfile.mkdtemp(prefix="studio_v2v_"))
    wav_path = temp_dir / "hint.wav"
    try:
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{length:.3f}",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(wav_path),
        ]
        _run_tool(command, "ffmpeg transcript wav export")
        # faster-whisper's built-in PyAV decoder raises TypeError on
        # ``av.open(..., metadata_errors=...)`` with the installed av build.
        # The exported wav is already mono 16 kHz, so decode it with
        # soundfile and hand the model a ready float32 ndarray — the same
        # workaround ``subtitles._load_audio_16k_mono`` uses for narration.
        audio, _sample_rate = sf.read(str(wav_path), dtype="float32")
        # VAD skips silence (silent segments keep an empty hint instead of
        # hallucinating speech); condition_on_previous_text=False stops the
        # hallucination loop short-window transcription feeds on itself.
        segments, _info = model.transcribe(
            audio, vad_filter=True, condition_on_previous_text=False
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
    finally:
        wav_path.unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)


def segment_source_video(
    project_dir: Path,
    *,
    min_seg_sec: float = 2.5,
    max_seg_sec: float = 5.0,
    scene_threshold: float = 0.28,
    max_segments: int = 14,
    aspect_ratio: str = "9:16",
    settings: Settings | None = None,
    describe_visuals: bool = True,
    no_unload: bool = False,
    vision_context: str = "",
) -> list[dict[str, Any]]:
    """Cut ``00_source/source.mp4`` into per-scene v2v segments.

    Detects scene changes with ffmpeg, cleans the cuts into
    ``[min_seg_sec, max_seg_sec]`` segments capped at ``max_segments`` (even
    stride; the default 14 covers a full 95 s source at ~2.5-5.0 s cuts), then
    for each segment exports a silent 16 fps ``seg_XX.mp4`` center-cropped to
    the project's ``aspect_ratio`` (never more than ~81 frames), the best
    representative ``frame_XX.png`` of four scored candidates (20/40/60/80%)
    and a faster-whisper ``transcript_hint`` from a temporary mono 16 kHz wav
    that is deleted immediately after transcription.

    Bloque 8 ("Ojos del Director"): with ``describe_visuals=True`` (the
    default) one VLM pass (:func:`studio.vision.describe_frames`) describes
    every exported frame and stores the factual description as the segment's
    ``visual_hint`` — ground truth for the v2v Director. ``vision_context``
    (the episode idea) is handed to the vision pass as character/setting
    context, and each frame's prompt also receives the previous frame's hint
    for character/room continuity. Blank hints (vision disabled or an empty
    description) are omitted so the segments stay Bloque 7-shaped.
    ``no_unload`` skips the Strata VRAM unload during the vision handshake.

    Returns one dict per segment: ``index``, ``duration_sec``,
    ``source_clip_path``, ``source_frame_path``, ``transcript_hint`` and —
    when vision ran and produced a description — ``visual_hint``; the paths
    are project-relative, ready to stamp onto manifest scenes.
    """
    from studio.config import get_settings

    project_dir = Path(project_dir)
    source = project_dir / SOURCE_SUBDIR / "source.mp4"
    if not source.is_file():
        raise FileNotFoundError(
            f"no source video at {source} — run fetch_source_video first"
        )
    settings = settings or get_settings()
    duration = _probe_duration(source)
    cuts = _detect_scene_cuts(source, scene_threshold, duration)
    bounds = _clean_boundaries(cuts, duration, min_seg_sec, max_seg_sec, max_segments)
    if not bounds:
        raise RuntimeError(f"source video at {source} has no usable duration")
    model = _load_whisper(settings)
    out_dir = project_dir / SOURCE_SUBDIR
    segments: list[dict[str, Any]] = []
    for index, (start, stop) in enumerate(bounds, start=1):
        length = stop - start
        seg_path = out_dir / f"seg_{index:02d}.mp4"
        frame_path = out_dir / f"frame_{index:02d}.png"
        _export_segment(
            source, seg_path, start, length, aspect_ratio=aspect_ratio
        )
        # The seeks run INSIDE seg_path, whose own timeline starts at 0: the
        # candidate frames must sit at 20/40/60/80% of the SEGMENT, never at
        # source time (start + ratio), which lands past the segment's end for
        # every segment after the first (ffmpeg then exits 0 writing no file).
        _export_frame(seg_path, frame_path, length)
        hint = _transcribe_segment(source, start, length, model=model)
        segments.append(
            {
                "index": index,
                "duration_sec": round(length, 3),
                "source_clip_path": f"{SOURCE_SUBDIR}/seg_{index:02d}.mp4",
                "source_frame_path": f"{SOURCE_SUBDIR}/frame_{index:02d}.png",
                "transcript_hint": hint,
            }
        )
    if describe_visuals:
        # Bloque 8 "Ojos del Director": one VLM pass over every exported
        # frame; the factual description becomes the segment's visual_hint
        # (ground truth for the v2v Director). Blank hints are omitted so
        # segments stay Bloque 7-shaped when vision is disabled or silent.
        from studio.vision import describe_frames

        frame_paths = [
            out_dir / f"frame_{segment['index']:02d}.png" for segment in segments
        ]
        hints = describe_frames(
            frame_paths,
            settings=settings,
            no_unload=no_unload,
            context=vision_context,
        )
        for segment, hint in zip(segments, hints):
            if hint:
                segment["visual_hint"] = hint
    return segments