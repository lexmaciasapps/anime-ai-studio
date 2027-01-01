"""Bloque 7: source-video ingestion for the Wan VACE video-to-video route.

:func:`fetch_source_video` brings a source clip into the project (local file
copy, or ``yt-dlp`` download with an optional time section), and
:func:`segment_source_video` cuts it into clean per-scene segments with ffmpeg:
scene-change detection (``gt(scene,T)``), in-bounds cleaning
(``min_seg_sec``-``max_seg_sec``), quality-gated Top-K selection when more
windows survive than ``max_segments`` (each candidate is scored straight from
the source — sharpness, luma-band exposure and distinction vs neighbors — so
dead, blurry or repeated windows never reach the reel), silent 16 fps exports
(``00_source/seg_XX.mp4``), the best representative frame of each segment
(``00_source/frame_XX.png``: four candidates at 20/40/60/80%, scored by
sharpness and visibility) and a faster-whisper transcript hint per segment
from a temporary mono 16 kHz wav that is deleted immediately after
transcription. The original audio is used for transcript hints ONLY: segments
are exported with ``-an`` and the source audio never reaches the final video.

Bloque 8 adds the "Ojos del Director" pass: after segmentation,
:func:`studio.vision.describe_frames` describes UNCROPPED full-aspect frames
of the winning moments (re-extracted from the source at each frame's
timestamp — the on-disk ``frame_XX.png`` are project-aspect crops that hide
heads and side bodies) with a local VLM, and the description is stored as the
segment's ``visual_hint`` (ground truth for the v2v Director).
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import soundfile as sf

if TYPE_CHECKING:  # pragma: no cover - typing only
    from studio.config import Settings
    from studio.gemini_director import GeminiPlannedScene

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
#: Top-K segment selection (quality gate replacing the old even-stride cap):
#: one representative frame per candidate window is extracted straight from
#: the source and scored as sharpness + exposure + neighbor distinction.
#: ``sharp_norm = sharpness / (sharpness + saturation)`` saturates the raw
#: gradient variance into [0, 1) so a few very sharp frames cannot dominate.
_SHARPNESS_SATURATION = 400.0
#: Mean-luma distance (in 0-255 units) beyond which the exposure penalty is
#: fully saturated: the visible band starts 12 units inside each end of the
#: 0-255 scale (floor 12, ceiling 243), so a cap of 12.0 saturates exactly at
#: the scale edges — a frame that is fully black (luma 0) or fully blown
#: (luma 255) reaches exposure 1.0 and is dead. (A larger cap, e.g. 60, made
#: ``exposure >= 1.0`` unreachable dead code: 12/60 = 0.2 was the maximum.)
_EXPOSURE_BAND_CAP = 12.0
#: Weight of the exposure penalty in the composite score. The other terms
#: sum to at most 2.0 (sharp_norm < 1, distinction <= 1), so a fully gated
#: window always loses to any window inside the visible band.
_EXPOSURE_WEIGHT = 2.0
#: Gradient variance below which a frame is flat/blurry (motion smear, dead
#: transition): dead windows are never forced into the selection. Calibrated
#: for dark anime footage: gradient variance on 9:16 anime frames is far lower
#: than on live-action (flat color fields, soft cel shading), so the old
#: 25.0 floor killed most windows of a real episode (gon_vs_pitou_v3: 13 of
#: 22 windows dead, including the Kite reveal and adult Gon's body, leaving a
#: 38-second hole). 4.0 still rejects motion smear and dead transitions while
#: keeping dark-but-real frames alive.
_DEAD_SHARPNESS = 4.0
#: Minimum midpoint separation (seconds) between two picked windows: the
#: greedy Top-K fill never clusters picks on the same visual moment. This is
#: also the FLOOR of the dynamic separation used by ``_pick_top_windows``:
#: with few candidates the dynamic value collapses to this floor and the old
#: 1.0-second behavior is preserved exactly.
_MIN_PICK_SEPARATION_SEC = 1.0
#: Fraction of the per-window span that drives the balanced Top-K separation:
#: ``dynamic_sep = _MIN_PICK_SEPARATION_SEC or (span / max_segments) * this``
#: (the larger of the two). The old fixed 1.0-second separation let the
#: greedy fill stack picks on the single best visual moment (gon_vs_pitou_v3:
#: 5 consecutive Pitou scenes); the dynamic value spreads picks across the
#: whole source while still preferring the highest-scoring windows.
_DYNAMIC_SEPARATION_FRACTION = 0.60
#: Minimum-guarantee floors for the Top-K pick. ``ProjectManifest`` rejects
#: episodes with fewer than 4 scenes, and a very dark source can kill most
#: candidate windows; when the cleaned bounds and the cap allow it, the pick
#: backfills with the best remaining windows (separation relaxed) until at
#: least this many windows covering at least this many seconds are picked.
_MIN_PICK_WINDOWS = 4
_MIN_PICK_TOTAL_SEC = 15.0
#: Luma histogram resolution used for the neighbor-distinction term.
_HISTOGRAM_BINS = 32
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
#: yt-dlp format selection: <=1080p mp4 with m4a audio, plain mp4 fallback.
_YTDLP_FORMAT = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best"


def _is_mp4_container(path: Path) -> bool:
    """True when ``path`` starts with an ISO-BMFF ``ftyp`` box (mp4/m4a).

    Used to tell a complete download from a truncated or foreign file after
    a non-zero yt-dlp exit: the ``ftyp`` box is the first box of every
    multiplexer output, so its presence in the first 64 bytes means the
    merged file was written, not left half-downloaded.
    """
    try:
        with path.open("rb") as fh:
            head = fh.read(64)
    except OSError:
        return False
    return b"ftyp" in head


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
            # yt-dlp can exit non-zero during post-download finalization even
            # when the merged file is complete: a known fragility of
            # --download-sections + merge is ENOENT while cleaning its own
            # .part file after the final rename already succeeded. When the
            # artifact is a complete mp4 container, trust it over the exit
            # code; anything else fails loudly so a truncated download never
            # poisons segmentation, keyframes or assembly.
            if dest.is_file() and dest.stat().st_size > 0 and _is_mp4_container(dest):
                warnings.warn(
                    f"yt-dlp exited {result.returncode} after writing a complete "
                    f"file ({dest}); continuing with the downloaded artifact.",
                    stacklevel=1,
                )
            else:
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
) -> list[tuple[float, float]]:
    """Turn raw cut points into clean ``(start, stop)`` segment bounds.

    Short segments merge forward (a trailing remainder merges backward), long
    segments split evenly, and the result is returned UNCAPPED: when more
    windows survive than the caller may export, :func:`_select_top_windows`
    scores them against the source and keeps the winners (quality-gated
    Top-K). The old even-stride cap lived here, but a blind stride lands on
    dead or blurry transitions whenever the source has a weak stretch — the
    score-based selection replaces it without losing coverage of the story
    bookends (the first and last cleaned windows are kept when valid).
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
    return cleaned


def _crop_filter(aspect_ratio: str, *, anchor: str = "center") -> str:
    """Anchor-cropped video filter landing on the project's exact aspect ratio.

    ``force_original_aspect_ratio=increase`` scales the source up until it
    covers the target frame, ``crop`` trims the overflow at the anchor-driven
    horizontal offset and ``setsar=1`` normalizes the pixel aspect: the
    segment is never stretched or letterboxed, only cropped — vertical 9:16
    TikTok-ready from any source.

    ``anchor`` picks WHERE the crop window sits horizontally: ``"left"`` pins
    the frame edge, ``"right"`` the opposite edge, ``"center"`` the symmetric
    midpoint (the historical behavior, kept as the default so every existing
    caller — ``segment_source_video``, ``_measure_windows``, old manifests —
    keeps cropping identically). The director declares the anchor per shot so
    an off-center subject is not blindly centered away.
    """
    if anchor == "left":
        x_expr = "0"
    elif anchor == "center":
        x_expr = "(iw-ow)/2"
    elif anchor == "right":
        x_expr = "iw-ow"
    else:
        raise ValueError(f"unsupported crop_anchor for segment export: {anchor!r}")
    if aspect_ratio == "9:16":
        return (
            "scale=720:1280:force_original_aspect_ratio=increase,"
            f"crop=720:1280:{x_expr}:0,setsar=1"
        )
    if aspect_ratio == "16:9":
        return (
            "scale=1280:720:force_original_aspect_ratio=increase,"
            f"crop=1280:720:{x_expr}:0,setsar=1"
        )
    raise ValueError(f"unsupported aspect_ratio for segment export: {aspect_ratio!r}")


def _export_segment(
    source: Path,
    dest: Path,
    start: float,
    length: float,
    *,
    aspect_ratio: str = "9:16",
    crop_anchor: str = "center",
) -> None:
    """Silent 16 fps re-encode of one source window (``-an``: no source audio).

    The ``-vf`` crop lands every segment (and therefore its representative
    frame) on the project's exact 9:16 / 16:9 proportions without stretching,
    anchored horizontally by ``crop_anchor``.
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
        _crop_filter(aspect_ratio, anchor=crop_anchor),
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


def _export_frame(video: Path, dest: Path, length: float) -> float:
    """Best representative frame of a segment: 4 candidates, scored, winner kept.

    Extracts candidate frames at 20/40/60/80% of the segment's OWN timeline
    (the seek never runs at source time — see ``segment_source_video``),
    scores each by sharpness (gradient variance) and visibility (mean luma:
    near-black and blown-white frames are rejected), writes the winner to
    ``dest`` and deletes every temporary candidate. When ffmpeg exits 0
    without writing ANY candidate, the call fails loudly instead of silently
    shipping a project with missing source frames.

    Returns the winning candidate's timeline ratio (one of
    :data:`_FRAME_CANDIDATE_RATIOS`) so callers can map the kept frame back
    to its SOURCE timestamp (``start + ratio * length``): the Bloque 8 vision
    pass re-extracts that exact moment UNCROPPED from the source (the
    on-disk frame is a project-aspect crop that hides heads and side bodies).
    """
    with tempfile.TemporaryDirectory(prefix="studio_frame_") as temp_dir:
        scored: list[tuple[Path, float, tuple[float, float] | None]] = []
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
                scored.append((candidate, ratio, _score_frame(candidate)))
        if not scored:
            raise RuntimeError(f"ffmpeg frame export produced no file for {video}")
        winner = _pick_best_frame([(path, score) for path, _ratio, score in scored])
        winner_ratio = next(ratio for path, ratio, _score in scored if path == winner)
        shutil.copy2(winner, dest)
    if not dest.is_file():
        # Defensive: the temp cleanup never touches dest, but the old
        # silent-no-op failure mode must stay impossible.
        raise RuntimeError(f"ffmpeg frame export produced no file at {dest}")
    return winner_ratio


def _export_full_frames_for_vlm(
    source: Path,
    timestamps: list[float],
    dest_dir: Path,
    *,
    fallback_paths: list[Path] | None = None,
) -> list[Path]:
    """UNCROPPED full-aspect frames of ``source`` at ``timestamps`` (VLM pass).

    The on-disk ``00_source/frame_XX.png`` frames are center-cropped to the
    project aspect ratio: a 16:9 source cropped to 9:16 cuts away everything
    outside the central band — heads, long hair and side companions vanish
    (gon_vs_pitou_v4: Kite's head and Adult Gon's silhouette were cropped
    away, so the VLM saw only a torso and reported "0 people visible"). The
    vision pass therefore re-extracts the SAME source moments WITHOUT any
    ``-vf`` crop into ``dest_dir`` — a temporary directory the caller deletes
    right after ``describe_frames`` returns. Extraction is best-effort per
    frame: a failed ffmpeg run falls back to ``fallback_paths[index]`` (the
    cropped on-disk frame) so one unreadable timestamp never aborts
    segmentation; with no fallback available the failure is loud.
    """
    paths: list[Path] = []
    for index, timestamp in enumerate(timestamps):
        dest = dest_dir / f"full_{index:02d}.png"
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(source),
            "-frames:v",
            "1",
            str(dest),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0 and dest.is_file():
            paths.append(dest)
            continue
        fallback = None
        if fallback_paths is not None and index < len(fallback_paths):
            fallback = fallback_paths[index]
        if fallback is not None and fallback.is_file():
            paths.append(fallback)
        else:
            raise RuntimeError(
                f"ffmpeg full-frame VLM export failed at t={timestamp:.3f}s "
                f"for {source}"
            )
    return paths


# ---------------------------------------------------------------------------
# Quality-gated Top-K segment selection (replaces the old even-stride cap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WindowMetrics:
    """Raw measurements of one candidate window's representative frame."""

    sharpness: float
    luma: float
    histogram: tuple[float, ...] | None
    readable: bool


@dataclass(frozen=True)
class _WindowScore:
    """Composite quality score of one candidate window.

    ``score = sharp_norm + distinction - exposure_weight * exposure_penalty``:
    sharpness (saturated gradient variance), visual distinction against the
    temporally adjacent windows (L1 histogram distance) and a penalty for
    sitting outside the visible luma band. ``dead`` marks windows that must
    never be forced into the selection (undecodable, flat/blurry, or fully
    outside the luma band).
    """

    score: float
    dead: bool


def _luma_histogram(path: Path) -> tuple[float, ...] | None:
    """Normalized ``_HISTOGRAM_BINS``-bin luma histogram, or None if unreadable.

    Two windows whose histograms are nearly identical show the same visual
    content (a repeated flash, a blurry transition, a static shot): the
    distinction term uses the L1 distance between neighboring windows to
    collapse those duplicates.
    """
    try:
        import numpy as np
        from PIL import Image

        gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if gray.size == 0:
        return None
    hist, _edges = np.histogram(gray, bins=_HISTOGRAM_BINS, range=(0, 256))
    total = float(hist.sum())
    if total <= 0.0:
        return None
    return tuple(float(value) / total for value in hist)


def _histogram_distance(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    """L1 distance between two normalized histograms, in [0, 1]."""
    return 0.5 * sum(abs(a - b) for a, b in zip(left, right))


def _measure_windows(
    source: Path,
    bounds: list[tuple[float, float]],
    temp_dir: Path,
    *,
    aspect_ratio: str = "9:16",
) -> list[_WindowMetrics]:
    """One representative frame per candidate window, straight from the source.

    Each window's midpoint is extracted with ``-vf <crop_filter>`` into
    ``temp_dir`` — NO extra .mp4 encodes: the scoring pass never re-encodes
    video, it only reads single frames. Extraction is best-effort: a failed
    ffmpeg run marks the window unreadable (dead) instead of aborting
    segmentation.
    """
    crop = _crop_filter(aspect_ratio)
    metrics: list[_WindowMetrics] = []
    for index, (start, stop) in enumerate(bounds):
        midpoint = (start + stop) / 2.0
        candidate = Path(temp_dir) / f"candidate_{index:03d}.png"
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{midpoint:.3f}",
            "-i",
            str(source),
            "-vf",
            crop,
            "-frames:v",
            "1",
            str(candidate),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not candidate.is_file():
            metrics.append(_WindowMetrics(0.0, 0.0, None, False))
            continue
        score = _score_frame(candidate)
        histogram = _luma_histogram(candidate)
        if score is None:
            metrics.append(_WindowMetrics(0.0, 0.0, histogram, False))
        else:
            metrics.append(_WindowMetrics(score[0], score[1], histogram, True))
    return metrics


def _window_scores(metrics: list[_WindowMetrics]) -> list[_WindowScore]:
    """Composite (score, dead) per candidate window, in window order."""
    scores: list[_WindowScore] = []
    for index, metric in enumerate(metrics):
        if not metric.readable:
            scores.append(_WindowScore(score=-1.0, dead=True))
            continue
        sharp_norm = metric.sharpness / (metric.sharpness + _SHARPNESS_SATURATION)
        if metric.luma < _FRAME_MIN_MEAN_LUMA:
            exposure = (_FRAME_MIN_MEAN_LUMA - metric.luma) / _EXPOSURE_BAND_CAP
        elif metric.luma > _FRAME_MAX_MEAN_LUMA:
            exposure = (metric.luma - _FRAME_MAX_MEAN_LUMA) / _EXPOSURE_BAND_CAP
        else:
            exposure = 0.0
        exposure = min(exposure, 1.0)
        # Distinction vs the temporally adjacent windows: repeated flashes and
        # near-identical transitions collapse toward zero. A lone window (or a
        # neighbor without a readable histogram) keeps the full distinction.
        distinction = 1.0
        for neighbor_index in (index - 1, index + 1):
            if not 0 <= neighbor_index < len(metrics):
                continue
            neighbor = metrics[neighbor_index]
            if metric.histogram is None or neighbor.histogram is None:
                continue
            distance = _histogram_distance(metric.histogram, neighbor.histogram)
            distinction = min(distinction, distance)
        dead = exposure >= 1.0 or metric.sharpness < _DEAD_SHARPNESS
        scores.append(
            _WindowScore(
                score=sharp_norm + distinction - _EXPOSURE_WEIGHT * exposure,
                dead=dead,
            )
        )
    return scores


def _pick_top_windows(
    bounds: list[tuple[float, float]],
    scores: list[_WindowScore],
    max_segments: int,
) -> list[tuple[float, float]]:
    """Quality-gated Top-K pick, strict chronological order, dead-free.

    The first and last cleaned windows (the story bookends) are kept when
    valid; the remaining slots go to the highest-scoring windows under a
    dynamic minimum temporal separation, so picks spread across the source
    instead of clustering on the single best visual moment. Two passes:

    1. **Balanced pass** — candidates are ranked by score and accepted under
       ``dynamic_sep = max(_MIN_PICK_SEPARATION_SEC, span/max_segments *
       _DYNAMIC_SEPARATION_FRACTION)``: with few windows the dynamic value
       collapses to the 1.0-second floor (the old behavior); with a long
       source and a small cap it forces coverage across the whole episode.
    2. **Fill pass** — if slots remain, the best still-unpicked alive
       candidates fill them under the relaxed ``_MIN_PICK_SEPARATION_SEC``
       floor, so quality still wins when balance has nothing left to spread.

    Dead windows are never forced in by either pass: a source with fewer
    good windows simply yields fewer segments, and the cap ``max_segments``
    is always strict (the minimum-guarantee backfill below is the only place
    dead windows may appear, and only when the floors are not met).
    """
    total = len(bounds)
    alive = [index for index in range(total) if not scores[index].dead]
    if not alive:
        # Every window dead (a genuinely dark or blurry source): keep them all
        # rather than export nothing — the closest-to-band frame still wins.
        alive = list(range(total))
    picked: list[int] = []
    for bookend in (0, total - 1):
        if bookend in alive and len(picked) < max_segments:
            picked.append(bookend)

    def midpoint(index: int) -> float:
        start, stop = bounds[index]
        return (start + stop) / 2.0

    ranked = sorted(alive, key=lambda index: (-scores[index].score, index))

    def satisfies(index: int, separation: float) -> bool:
        return all(
            abs(midpoint(index) - midpoint(chosen)) >= separation
            for chosen in picked
        )

    span = bounds[-1][1] - bounds[0][0] if total else 0.0
    if max_segments > 0 and span > 0:
        dynamic_sep = max(
            _MIN_PICK_SEPARATION_SEC,
            (span / max_segments) * _DYNAMIC_SEPARATION_FRACTION,
        )
    else:
        dynamic_sep = _MIN_PICK_SEPARATION_SEC

    # Pass 1: balanced coverage under the dynamic separation.
    for index in ranked:
        if len(picked) >= max_segments:
            break
        if index in picked:
            continue
        if satisfies(index, dynamic_sep):
            picked.append(index)

    # Pass 2: fill leftover slots with the best remaining alive candidates,
    # relaxing to the 1.0-second floor (quality beats spread once balance is
    # exhausted; dead windows still never enter here).
    if len(picked) < max_segments:
        for index in ranked:
            if len(picked) >= max_segments:
                break
            if index in picked:
                continue
            if satisfies(index, _MIN_PICK_SEPARATION_SEC):
                picked.append(index)

    # Minimum guarantee: ProjectManifest rejects fewer than 4 scenes, and a
    # very dark source can leave the alive set tiny (a 2-window pick would
    # crash the Director downstream). When the cleaned bounds span at least
    # _MIN_PICK_TOTAL_SEC seconds and the cap allows it, backfill with the
    # best remaining windows — separation relaxed, dead windows last (they
    # score -1.0) — until both floors are met or nothing is left.
    if (
        total >= _MIN_PICK_WINDOWS
        and max_segments >= _MIN_PICK_WINDOWS
        and span >= _MIN_PICK_TOTAL_SEC
    ):
        def picked_seconds() -> float:
            return sum(bounds[index][1] - bounds[index][0] for index in picked)

        if len(picked) < _MIN_PICK_WINDOWS or picked_seconds() < _MIN_PICK_TOTAL_SEC:
            remaining = sorted(
                (index for index in range(total) if index not in picked),
                key=lambda index: (-scores[index].score, index),
            )
            for index in remaining:
                if len(picked) >= max_segments:
                    break
                if (
                    len(picked) >= _MIN_PICK_WINDOWS
                    and picked_seconds() >= _MIN_PICK_TOTAL_SEC
                ):
                    break
                picked.append(index)

    return sorted((bounds[index] for index in picked), key=lambda window: window[0])


def _select_top_windows(
    source: Path,
    bounds: list[tuple[float, float]],
    max_segments: int,
    *,
    aspect_ratio: str = "9:16",
) -> list[tuple[float, float]]:
    """Keep the ``max_segments`` best cleaned windows (quality-gated Top-K).

    Fast path: when ``max_segments <= 0`` (no cap) or every window already
    fits, the bounds return untouched — no frame extraction, no scoring.
    Otherwise one representative frame per window is measured straight from
    ``source`` (:func:`_measure_windows`), scored (:func:`_window_scores`)
    and the winners picked (:func:`_pick_top_windows`). Only the winners are
    ever exported by :func:`segment_source_video`.
    """
    if max_segments <= 0 or len(bounds) <= max_segments:
        return bounds
    with tempfile.TemporaryDirectory(prefix="studio_v2v_topk_") as temp_dir:
        metrics = _measure_windows(
            source, bounds, Path(temp_dir), aspect_ratio=aspect_ratio
        )
    return _pick_top_windows(bounds, _window_scores(metrics), max_segments)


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


def _forensic_hint_summary(hint: dict[str, Any]) -> str:
    """One compact factual line from a forensic world-state dict (Bloque B).

    The ``visual_hint`` enrichment for ``forensic_vision`` segments: the
    environment zone plus one parenthesised fact bundle per character
    (location/altitude/form/weapon/facing, ``off-screen`` when the VLM did
    not see them). Deterministic and order-stable: same dict -> same line.
    """
    parts: list[str] = []
    zone = str(hint.get("environment_zone", "")).strip()
    if zone:
        parts.append(zone)
    characters = hint.get("characters")
    if isinstance(characters, list):
        for character in characters:
            if not isinstance(character, dict):
                continue
            name = str(character.get("name", "")).strip()
            if not name:
                continue
            facts: list[str] = []
            for key in ("location", "altitude", "form", "weapon", "facing"):
                value = str(character.get(key, "")).strip()
                if value and value not in ("unknown", ""):
                    facts.append(f"{key}={value}")
            if character.get("on_screen") is False:
                facts.append("off-screen")
            if facts:
                parts.append(f"{name} ({', '.join(facts)})")
    return "; ".join(parts)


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
    forensic_vision: bool = False,
) -> list[dict[str, Any]]:
    """Cut ``00_source/source.mp4`` into per-scene v2v segments.

    Detects scene changes with ffmpeg, cleans the cuts into
    ``[min_seg_sec, max_seg_sec]`` windows, then keeps the best
    ``max_segments`` of them with a quality-gated Top-K selection
    (:func:`_select_top_windows`: each candidate window is scored straight
    from the source — sharpness, luma-band exposure and distinction vs
    neighbors — so dead, blurry or repeated windows never reach the reel;
    the default 14 covers a full 95 s source at ~2.5-5.0 s cuts). For each
    winner the function exports a silent 16 fps ``seg_XX.mp4``
    center-cropped to the project's ``aspect_ratio`` (never more than ~81
    frames), the best representative ``frame_XX.png`` of four scored
    candidates (20/40/60/80%) and a faster-whisper ``transcript_hint`` from
    a temporary mono 16 kHz wav that is deleted immediately after
    transcription. Whisper only ever runs over the winners.

    Bloque 8 ("Ojos del Director"): with ``describe_visuals=True`` (the
    default) one VLM pass (:func:`studio.vision.describe_frames`) describes
    UNCROPPED full-aspect frames of every winning moment — re-extracted from
    the source at the winning frame's timestamp into a temporary directory
    that is deleted right after the pass (the on-disk ``frame_XX.png`` are
    project-aspect crops that cut heads and side bodies out of the VLM's
    view) — and stores the factual description as the segment's
    ``visual_hint`` — ground truth for the v2v Director. ``vision_context``
    (the episode idea) is handed to the vision pass but deliberately NOT
    injected per frame (idea text contaminated the descriptions); each
    frame's prompt only receives the previous frame's hint, under hard guard
    wording for character identity continuity. Blank hints (vision disabled
    or an empty description) are omitted so the segments stay Bloque 7-shaped.
    ``no_unload`` skips the Strata VRAM unload during the vision handshake.

    Bloque B forensic extraction (``forensic_vision=True``): each winning
    segment gets THREE extra UNCROPPED frames at 15% / 50% / 85% of its own
    duration; :func:`studio.vision.describe_segment_forensics` answers ALL
    groups in ONE VLM load with a strict-JSON world contract, attached to
    the segment as ``forensic_hint`` and folded into ``visual_hint`` (the
    existing description is kept and the forensic facts appended). The pass
    FAILS OPEN: disabled vision, a failed frame export or an unparseable
    verdict leave the segment Bloque-7-shaped.

    Returns one dict per segment: ``index``, ``duration_sec``,
    ``source_clip_path``, ``source_frame_path``, ``transcript_hint`` and —
    when vision ran and produced a description — ``visual_hint``; with
    ``forensic_vision`` also ``forensic_hint``; the paths are
    project-relative, ready to stamp onto manifest scenes.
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
    bounds = _clean_boundaries(cuts, duration, min_seg_sec, max_seg_sec)
    if not bounds:
        raise RuntimeError(f"source video at {source} has no usable duration")
    # Quality-gated Top-K: score the candidates straight from the source and
    # export only the winners (dead/blurry/repeated windows never reach the
    # reel; the cap stays strict).
    bounds = _select_top_windows(
        source, bounds, max_segments, aspect_ratio=aspect_ratio
    )
    model = _load_whisper(settings)
    out_dir = project_dir / SOURCE_SUBDIR
    segments: list[dict[str, Any]] = []
    frame_timestamps: list[float] = []
    segment_spans: list[tuple[float, float]] = []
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
        winner_ratio = _export_frame(seg_path, frame_path, length)
        # Source timestamp of the winning frame: the Bloque 8 VLM pass
        # re-extracts this exact moment UNCROPPED (see
        # _export_full_frames_for_vlm). Mocked frame exporters may return
        # None/ints, so the segment midpoint is the safe fallback.
        frame_timestamps.append(start + (winner_ratio or 0.5) * length)
        segment_spans.append((start, length))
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
        # Bloque 8 "Ojos del Director": one VLM pass over UNCROPPED
        # full-aspect frames of every winning moment — the on-disk frame_XX.png
        # are project-aspect crops (9:16 cuts heads, long hair and side
        # companions out of the VLM's view), so the vision pass gets the full
        # source frame at the same timestamp from a temporary directory that
        # is deleted as soon as describe_frames returns. The factual
        # description becomes the segment's visual_hint (ground truth for the
        # v2v Director). Blank hints are omitted so segments stay Bloque 7-
        # shaped when vision is disabled or silent.
        from studio.vision import describe_frames

        cropped_paths = [
            out_dir / f"frame_{segment['index']:02d}.png" for segment in segments
        ]
        with tempfile.TemporaryDirectory(prefix="studio_vlm_full_") as temp_dir:
            vlm_paths = _export_full_frames_for_vlm(
                source,
                frame_timestamps,
                Path(temp_dir),
                fallback_paths=cropped_paths,
            )
            hints = describe_frames(
                vlm_paths,
                settings=settings,
                no_unload=no_unload,
                context=vision_context,
            )
        for segment, hint in zip(segments, hints):
            if hint:
                segment["visual_hint"] = hint
    if forensic_vision and segments:
        # Bloque B forensic world-state pass: three UNCROPPED frames per
        # segment (15% / 50% / 85% of the segment's OWN duration, at source
        # time), answered by ONE describe_segment_forensics VLM load. The
        # strict-JSON verdict attaches as forensic_hint and enriches
        # visual_hint; the whole pass FAILS OPEN (a failed export or an
        # unparseable verdict leaves the segment Bloque-7-shaped).
        from studio.vision import describe_segment_forensics

        forensic_timestamps: list[float] = []
        forensic_fallbacks: list[Path] = []
        for segment, (start, length) in zip(segments, segment_spans):
            cropped = out_dir / f"frame_{segment['index']:02d}.png"
            for ratio in (0.15, 0.50, 0.85):
                forensic_timestamps.append(start + ratio * length)
                forensic_fallbacks.append(cropped)
        try:
            with tempfile.TemporaryDirectory(prefix="studio_forensic_") as temp_dir:
                forensic_frames = _export_full_frames_for_vlm(
                    source,
                    forensic_timestamps,
                    Path(temp_dir),
                    fallback_paths=forensic_fallbacks,
                )
                groups = [
                    forensic_frames[index * 3 : (index + 1) * 3]
                    for index in range(len(segments))
                ]
                forensic_hints = describe_segment_forensics(
                    groups,
                    settings=settings,
                    no_unload=no_unload,
                )
        except (RuntimeError, OSError):
            forensic_hints = [{}] * len(segments)
        for segment, hint in zip(segments, forensic_hints):
            if not hint:
                continue
            segment["forensic_hint"] = hint
            summary = _forensic_hint_summary(hint)
            if summary:
                base = str(segment.get("visual_hint", "")).strip()
                segment["visual_hint"] = (
                    f"{base} Forensic world state: {summary}"
                    if base
                    else f"Forensic world state: {summary}"
                )
    return segments


#: Valid duration range (seconds) for Gemini-planned segments: the floor
#: matches the Scene schema, the cap matches Wan VACE's 81-frame clamp.
_PLANNED_MIN_SEG_SEC = 1.2
_PLANNED_MAX_SEG_SEC = 5.0
#: Hard cap on the planned reel's total duration (ProjectManifest constraint).
_PLANNED_MAX_TOTAL_SEC = 95.0
#: Representative-frame candidates around ``best_frame_sec`` (seconds).
_PLANNED_FRAME_OFFSETS_SEC = (-0.25, 0.0, 0.25)


def _clamp_planned_window(
    start: float,
    end: float,
    clip_duration: float,
    max_seg_sec: float = _PLANNED_MAX_SEG_SEC,
) -> tuple[float, float]:
    """Clamp one planned window into ``[0, clip_duration]`` with a valid length.

    Guarantees ``0 <= start < end <= clip_duration`` and
    ``end - start <= max_seg_sec``; when the window is shorter than
    :data:`_PLANNED_MIN_SEG_SEC` it grows toward whichever side has more
    room. Degenerate windows (a timestamp past the end of the downloaded
    section, e.g. yt-dlp section rounding) pin to the clip tail so every
    planned scene still yields a cut. ``max_seg_sec`` defaults to the Wan
    VACE 81-frame limit; the h3_native route passes ``H3_MAX_CLIP_SEC``
    (15.0 s) so MiniMax H3 multi-shot blocks keep their full length.
    """
    start = min(max(start, 0.0), clip_duration)
    end = min(max(end, start), clip_duration)
    if end <= start:
        start = max(0.0, clip_duration - _PLANNED_MIN_SEG_SEC)
        end = clip_duration
    length = end - start
    if length < _PLANNED_MIN_SEG_SEC:
        if clip_duration - end >= _PLANNED_MIN_SEG_SEC - length:
            end += _PLANNED_MIN_SEG_SEC - length
        else:
            start = max(0.0, end - _PLANNED_MIN_SEG_SEC)
    if end - start > max_seg_sec:
        end = start + max_seg_sec
    return start, end


def _export_frame_at_offsets(video: Path, dest: Path, offsets: list[float]) -> None:
    """Best representative frame at explicit seek offsets (seconds) into ``video``.

    Same sharpness/visibility scoring as :func:`_export_frame`, but the
    candidates sit at caller-chosen timestamps instead of fixed ratios: the
    Gemini director knows each shot's sharpest instant (``best_frame_sec``),
    so the caller samples ``±0.25 s`` around it and the winner is kept.
    """
    # Clamp offsets against the ACTUAL segment duration (leaving ~0.1 s
    # before EOF): the planned window length can exceed the real file when
    # the encoder quantises to whole 16 fps frames or the source ends early,
    # and seeking past EOF makes ffmpeg exit 0 without writing a frame.
    actual_duration = _probe_duration(video)
    max_offset = max(0.0, actual_duration - 0.1)
    clamped: list[float] = []
    for o in offsets:
        value = min(max(0.0, o), max_offset)
        if not clamped or abs(value - clamped[-1]) > 1e-3:
            clamped.append(value)
    if not clamped:
        clamped = [0.0]

    with tempfile.TemporaryDirectory(prefix="studio_frame_") as temp_dir:
        scored: list[tuple[Path, tuple[float, float] | None]] = []
        for index, offset in enumerate(clamped):
            candidate = Path(temp_dir) / f"candidate_{index}.png"
            command = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{offset:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(candidate),
            ]
            _run_tool(command, "ffmpeg frame export")
            if candidate.is_file():
                scored.append((candidate, _score_frame(candidate)))
        # Fallback: if every candidate missed (e.g. unreadable segment),
        # retry at the very first frame — always seekable in a valid file.
        if not scored:
            candidate = Path(temp_dir) / "fallback_000.png"
            command = [
                "ffmpeg",
                "-y",
                "-ss",
                "0.000",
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
        winner = _pick_best_frame(scored)
        shutil.copy2(winner, dest)
    if not dest.is_file():
        raise RuntimeError(f"ffmpeg frame export produced no file at {dest}")


def _planned_offset_sec(
    planned_scenes: list[GeminiPlannedScene],
    *,
    section_start_sec: float,
    clip_duration: float,
) -> float:
    """Value to subtract from Gemini timestamps to make them clip-relative.

    For YouTube sources Gemini streams the FULL video, so its
    ``section_start``/``start_sec``/``best_frame_sec`` values are ABSOLUTE
    video time while the ``yt-dlp --download-sections`` file on disk starts
    at 0. The plan is absolute when its timestamps clearly start at/after
    ``section_start_sec`` (small tolerance) and extend past it; otherwise
    (local-file source, or a plan already clip-relative) the offset is 0.
    ``clip_duration`` is accepted for symmetry/future use.
    """
    if section_start_sec <= 0 or not planned_scenes:
        return 0.0
    starts = [float(scene.start_sec) for scene in planned_scenes]
    ends = [float(scene.end_sec) for scene in planned_scenes]
    if min(starts) >= section_start_sec - 1.0 and max(ends) > section_start_sec + 1.0:
        return section_start_sec
    return 0.0


def extract_planned_segments(
    project_dir: Path,
    planned_scenes: list[GeminiPlannedScene],
    *,
    section_start_sec: float = 0.0,
    aspect_ratio: str = "9:16",
    max_seg_sec: float = _PLANNED_MAX_SEG_SEC,
) -> list[dict[str, Any]]:
    """Cut ``00_source/source.mp4`` into the segments the Gemini director planned.

    The Gemini plan (:class:`studio.gemini_director.GeminiVideoPlan`) knows
    the video in full, but the file on disk may be only the section
    ``yt-dlp`` downloaded (starting at 0): timestamps are detected as
    absolute (``>= section_start_sec``) or clip-relative, converted, clamped
    into ``[0, real_duration]`` and validated into
    ``[_PLANNED_MIN_SEG_SEC, max_seg_sec]`` windows that never overflow
    ``_PLANNED_MAX_TOTAL_SEC`` in total (the longest windows are trimmed
    first). ``max_seg_sec`` defaults to the Wan VACE 5.0 s limit; the
    h3_native route passes ``comfy.H3_MAX_CLIP_SEC`` (15.0 s) so every
    MiniMax H3 multi-shot block keeps its full native length. For each
    winner this exports the silent 16 fps ``seg_XX.mp4`` center-cropped to
    ``aspect_ratio`` and the representative ``frame_XX.png``: three
    candidates sampled ``±0.25 s`` around the plan's ``best_frame_sec``
    (the sharpest instant Gemini watched), scored by sharpness and
    visibility, winner kept.

    No whisper pass runs here: Gemini already heard the real audio track and
    wrote the narration, so ``transcript_hint`` stays empty. The segment
    dicts have the exact :func:`segment_source_video` shape (plus the
    plan's observed ``visual_hint``), ready to stamp onto manifest scenes
    via :func:`studio.gemini_director.plan_to_manifest`.
    """
    project_dir = Path(project_dir)
    source = project_dir / SOURCE_SUBDIR / "source.mp4"
    if not source.is_file():
        raise FileNotFoundError(
            f"no source video at {source} — run fetch_source_video first"
        )
    clip_duration = _probe_duration(source)
    if clip_duration <= 0:
        raise RuntimeError(f"source video at {source} has no usable duration")
    offset = _planned_offset_sec(
        planned_scenes,
        section_start_sec=section_start_sec,
        clip_duration=clip_duration,
    )
    out_dir = project_dir / SOURCE_SUBDIR

    windows: list[tuple[float, float]] = [
        _clamp_planned_window(
            float(scene.start_sec) - offset,
            float(scene.end_sec) - offset,
            clip_duration,
            max_seg_sec=max_seg_sec,
        )
        for scene in planned_scenes
    ]
    # The schema enforces a 15-95 s total: when the planned windows overflow
    # the cap, trim the longest ones first (they carry the most slack) down
    # to the floor, deterministically.
    total = sum(end - start for start, end in windows)
    excess = total - _PLANNED_MAX_TOTAL_SEC
    if excess > 0:
        for index in sorted(
            range(len(windows)),
            key=lambda i: windows[i][1] - windows[i][0],
            reverse=True,
        ):
            if excess <= 1e-6:
                break
            start, end = windows[index]
            removable = min(excess, (end - start) - _PLANNED_MIN_SEG_SEC)
            if removable > 0:
                windows[index] = (start, end - removable)
                excess -= removable

    segments: list[dict[str, Any]] = []
    for index, ((start, end), scene) in enumerate(
        zip(windows, planned_scenes), start=1
    ):
        length = end - start
        seg_path = out_dir / f"seg_{index:02d}.mp4"
        frame_path = out_dir / f"frame_{index:02d}.png"
        _export_segment(
            source,
            seg_path,
            start,
            length,
            aspect_ratio=aspect_ratio,
            crop_anchor=scene.crop_anchor,
        )
        # best_frame_sec is video time; the segment export starts at 0, so
        # the frame candidates sit at the best instant relative to the
        # segment, ±0.25 s, clamped inside the segment and deduplicated.
        best_rel = min(max(float(scene.best_frame_sec) - offset, start), end) - start
        offsets: list[float] = []
        for delta in _PLANNED_FRAME_OFFSETS_SEC:
            value = min(max(best_rel + delta, 0.0), length)
            if not offsets or abs(value - offsets[-1]) > 1e-3:
                offsets.append(value)
        _export_frame_at_offsets(seg_path, frame_path, offsets)
        segment: dict[str, Any] = {
            "index": index,
            "duration_sec": round(length, 3),
            "source_clip_path": f"{SOURCE_SUBDIR}/seg_{index:02d}.mp4",
            "source_frame_path": f"{SOURCE_SUBDIR}/frame_{index:02d}.png",
            # Gemini already heard the real audio track: no whisper pass
            # runs here, so the transcript hint stays empty.
            "transcript_hint": "",
        }
        hint = (scene.visual_hint or "").strip()
        if hint:
            segment["visual_hint"] = hint
        segments.append(segment)
    return segments