"""Studio-style FFmpeg final assembly (Bloque 3).

Builds ``05_output/draft.mp4`` from the rendered keyframe clips and the TTS
narration: every scene is normalized to 1080x1920@24, timed with the shared
effective-duration rule (``max(clip_dur, audio_dur + 0.35)`` — narration always
gets its full length plus a small tail, and slower clips are speed-adjusted),
concatenated in scene order, mixed with a music bed (ducked under the narration
via ``sidechaincompress``), loudness-normalized for social platforms, and the
karaoke subtitles are burned in. NVENC is preferred with a libx264 fallback.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings, get_settings
from studio.schemas import ProjectManifest

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48000
#: Extra silence appended after each narration so the last word never clips (S7).
TAIL_PAD = 0.35
OUTPUT_SUBDIR = "05_output"
DRAFT_FILENAME = "draft.mp4"
CAPTIONS_SUBDIR = "04_subtitles"
CAPTIONS_FILENAME = "captions.ass"
MUSIC_SUBDIR = "music"
MUSIC_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}


@dataclass(frozen=True)
class _ScenePlan:
    """One scene resolved to concrete files and the effective duration (S7)."""

    clip: Path
    audio: Path | None
    clip_dur: float
    eff_dur: float


def render_final(
    project_dir: Path,
    *,
    settings: Settings | None = None,
    music: Path | None = None,
) -> ProjectManifest:
    """Assemble the draft reel and record ``final_video_path`` in the manifest.

    ``music`` overrides asset selection; without it, the first track (sorted) in
    ``assets/music/`` is used deterministically. When no music is available, an
    FFmpeg-synthesized bed (55 Hz sub-bass drone + filtered rain) is generated
    instead so the reel is never silent.
    """
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    plan = plan_scenes(manifest, project_dir)
    total = sum(item.eff_dur for item in plan)
    inputs, graph, video_out = _build_graph(plan, total, project_dir, _resolve_music(settings, music))
    output = project_dir / OUTPUT_SUBDIR / DRAFT_FILENAME
    output.parent.mkdir(parents=True, exist_ok=True)
    _encode(graph, inputs, video_out, output)
    manifest.final_video_path = f"{OUTPUT_SUBDIR}/{DRAFT_FILENAME}"
    persist_manifest(project_dir, manifest)
    return manifest


def plan_scenes(manifest: ProjectManifest, project_dir: Path) -> list[_ScenePlan]:
    """Resolve every scene to files and effective durations, failing fast on gaps.

    Shared by assembly and subtitle alignment so both stages agree on exactly
    how long each scene lasts (S6/S7: ``max(clip_dur, audio_dur + TAIL_PAD)``).
    """
    plan: list[_ScenePlan] = []
    for scene in manifest.scenes:
        clip = project_dir / scene.clip_path
        if not clip.is_file():
            msg = f"missing clip for scene {scene.scene_id}: {clip} (run studio render --stage clips)"
            raise RuntimeError(msg)
        clip_dur = _probe_duration(clip)
        if scene.audio_path is not None:
            audio = project_dir / scene.audio_path
            if not audio.is_file():
                msg = f"missing audio for scene {scene.scene_id}: {audio} (run studio tts)"
                raise RuntimeError(msg)
            audio_dur = _audio_duration(audio)
            eff_dur = max(clip_dur, audio_dur + TAIL_PAD)
            plan.append(_ScenePlan(clip=clip, audio=audio, clip_dur=clip_dur, eff_dur=eff_dur))
        elif scene.narration_text.strip():
            msg = (
                f"scene {scene.scene_id} has narration text but no audio file "
                "(run studio tts first)"
            )
            raise RuntimeError(msg)
        else:
            plan.append(
                _ScenePlan(clip=clip, audio=None, clip_dur=clip_dur, eff_dur=max(clip_dur, TAIL_PAD))
            )
    return plan


def _probe_duration(path: Path) -> float:
    """Read a media file's duration in seconds with ffprobe."""
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        msg = f"ffprobe failed for {path}: {exc}"
        raise RuntimeError(msg) from exc
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"ffprobe returned no duration for {path}"
        raise RuntimeError(msg) from exc


def _audio_duration(path: Path) -> float:
    return float(sf.info(str(path)).duration)


def _resolve_music(settings: Settings, explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            msg = f"music file not found: {explicit}"
            raise RuntimeError(msg)
        return explicit
    music_dir = settings.assets_dir / MUSIC_SUBDIR
    if not music_dir.is_dir():
        return None
    tracks = sorted(
        path
        for path in music_dir.iterdir()
        if path.is_file() and path.suffix.lower() in MUSIC_EXTENSIONS
    )
    return tracks[0] if tracks else None


def _build_graph(
    plan: list[_ScenePlan],
    total: float,
    project_dir: Path,
    music: Path | None,
) -> tuple[list[str], str, str]:
    """Build the ffmpeg input list, the filter_complex graph and the video output label (S7)."""
    inputs: list[str] = []
    filters: list[str] = []
    idx = 0
    video_labels: list[str] = []
    audio_labels: list[str] = []
    for index, item in enumerate(plan):
        inputs += ["-i", str(item.clip)]
        v_idx = idx
        idx += 1
        vchain: list[str] = []
        if item.audio is not None:
            ratio = item.eff_dur / item.clip_dur
            if ratio > 1.0:
                vchain.append(f"setpts={ratio:.4f}*PTS")
        vchain += [
            f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase",
            f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT}",
            "setsar=1",
            f"fps={VIDEO_FPS}",
        ]
        filters.append(f"[{v_idx}:v]{','.join(vchain)}[v{index}]")
        if item.audio is not None:
            inputs += ["-i", str(item.audio)]
            a_idx = idx
            idx += 1
            filters.append(
                f"[{a_idx}:a]aresample={AUDIO_SAMPLE_RATE},"
                f"apad=whole_dur={item.eff_dur:.3f},"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[a{index}]"
            )
        else:
            # anullsrc is an infinite source and apad only pads after the
            # input EOFs (which never happens), so cut the silence with
            # atrim or this branch stalls the whole filtergraph forever.
            filters.append(
                f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=mono,"
                f"atrim=duration={item.eff_dur:.3f},"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[a{index}]"
            )
        video_labels.append(f"[v{index}]")
        audio_labels.append(f"[a{index}]")
    count = len(plan)
    segments = "".join(
        f"{video}{audio}" for video, audio in zip(video_labels, audio_labels, strict=True)
    )
    filters.append(f"{segments}concat=n={count}:v=1:a=1[cv][ca]")
    idx = _append_music_branch(inputs, filters, idx, total, music)
    # The concatenated audio feeds both the sidechain detector and the final
    # mix, so it must be split once: ffmpeg aborts on a label consumed twice.
    filters.append("[ca]asplit=2[ca_sc][ca_mix]")
    filters.append(
        "[ca_sc][msc]sidechaincompress=threshold=0.05:ratio=8:attack=20:release=400[ducked]"
    )
    filters.append("[ca_mix][ducked]amix=inputs=2:duration=first:normalize=0[mixed]")
    filters.append("[mixed]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]")
    captions = project_dir / CAPTIONS_SUBDIR / CAPTIONS_FILENAME
    video_out = "[cv]"
    if captions.is_file():
        filters.append(f"[cv]ass={_escape_filter_path(captions)}[vout]")
        video_out = "[vout]"
    return inputs, ";".join(filters), video_out


def _append_music_branch(
    inputs: list[str], filters: list[str], idx: int, total: float, music: Path | None
) -> int:
    """Add the music input(s) and the ``[msc]`` label; returns the next input index."""
    if music is not None:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        filters.append(
            f"[{idx}:a]atrim=duration={total:.3f},asetpts=PTS-STARTPTS[msc]"
        )
        return idx + 1
    # FFmpeg fallback bed: 55 Hz sub-bass drone + filtered rain noise (S7).
    inputs += [
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=55:sample_rate={AUDIO_SAMPLE_RATE}:duration={total:.3f}",
    ]
    drone = idx
    idx += 1
    inputs += [
        "-f",
        "lavfi",
        "-i",
        f"anoisesrc=color=pink:sample_rate={AUDIO_SAMPLE_RATE}:duration={total:.3f}",
    ]
    rain = idx
    idx += 1
    filters.append(f"[{rain}]highpass=f=400,lowpass=f=4000[noiser]")
    filters.append(
        f"[{drone}][noiser]amix=inputs=2:duration=longest:normalize=0,volume=0.5[msc]"
    )
    return idx


def _escape_filter_path(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    text = str(path)
    # Backslash first so the escapes added below are not re-escaped.
    for char in ("\\", ":", "'", "[", "]", ",", ";"):
        text = text.replace(char, "\\" + char)
    return text


def _encode(graph: str, inputs: list[str], video_out: str, output: Path) -> None:
    """Run ffmpeg with NVENC, falling back to libx264 on failure."""
    attempts = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-b:v", "8M"],
        ["-c:v", "libx264", "-preset", "medium", "-crf", "20"],
    )
    result: subprocess.CompletedProcess[str] | None = None
    for codec in attempts:
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            video_out,
            "-map",
            "[mixout]",
            "-r",
            str(VIDEO_FPS),
            *codec,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode == 0:
            return
    stderr = (result.stderr if result else "").strip()
    msg = f"ffmpeg assembly failed: {stderr[-500:] or 'no stderr'}"
    raise RuntimeError(msg)