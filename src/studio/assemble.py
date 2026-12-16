"""Studio-style FFmpeg final assembly (Bloque 3 + Bloque 4 + Bloque 6).

Builds ``05_output/draft.mp4`` from the rendered keyframe clips and the TTS
narration: every scene is normalized to the reel's aspect resolution
(1080x1920 vertical, 1920x1080 widescreen) at 24 fps, timed with the shared
effective-duration rule (``max(clip_dur, audio_dur + 0.35)`` — narration always
gets its full length plus a small tail, and slower clips are speed-adjusted),
concatenated in scene order, mixed with a music bed (a present, cinematic 0.70
gain, ducked gently under the narration via ``sidechaincompress``),
loudness-normalized for social platforms, and the karaoke subtitles are burned
in. Bloque 4 adds clean Buzzy-AI cuts with a subtle whoosh on spaced scene
boundaries and a sub-bass impact on impact/climax or voice-less scenes (total
duration is untouched, so ``captions.ass`` stays frame-accurate).

Bloque 6 ("Calidad Cine Pro"): optional 35mm cinema grade
(``cinema_grade=True``: contrast/saturation shaping, vignette and film grain
before the subtitle burn), a clarity EQ on the voice layer, and per-clip MMAudio
foley that replaces the synthetic cut SFX whenever foley tracks exist on disk.
Bloque 7 ("Audio Limpio"): when ANY scene has a foley track, the synthetic SFX
bed is dropped ENTIRELY (both the spaced cut whooshes and the 55 Hz impacts) —
the MMAudio foley bed owns the full sound design; the synthetic events only
survive on projects with no foley at all.
libx264 HQ (slow/CRF 16) is the default encode for the Ryzen 9950X3D;
``fast_nvenc`` opts into h264_nvenc with a libx264 fallback.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings, get_settings
from studio.schemas import ProjectManifest, Scene

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
#: Bloque 6: 16:9 reels assemble at the transposed widescreen resolution.
VIDEO_WIDTH_LANDSCAPE = 1920
VIDEO_HEIGHT_LANDSCAPE = 1080
VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48000
#: Extra silence appended after each narration so the last word never clips (S7).
TAIL_PAD = 0.35
#: Clips at or below this duration are corrupt/zero-length and rejected (Bloque 4,
#: follow-up R3-unguarded-ratio-division).
MIN_CLIP_DURATION = 0.05
OUTPUT_SUBDIR = "05_output"
DRAFT_FILENAME = "draft.mp4"
CAPTIONS_SUBDIR = "04_subtitles"
CAPTIONS_FILENAME = "captions.ass"
MUSIC_SUBDIR = "music"
MUSIC_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
SFX_SUBDIR = "sfx"
SFX_EXTENSIONS = {".wav", ".mp3"}
#: The cut whoosh starts this many seconds BEFORE each scene boundary so the
#: sweep lands on the cut itself without shifting any timeline (Bloque 4).
CUT_WHOOSH_LEAD = 0.18
#: Per-event trims; the final loudnorm pass still targets -14 LUFS.
#: Bloque 5: the cut whoosh is a subtle touch (was 0.5) — never louder than
#: the voice and never repetitive; spaced boundaries in ``_sfx_events``.
WHOOSH_VOLUME = 0.18
IMPACT_VOLUME = 0.9
#: Bloque 6: MMAudio foley sits between the voice and the music bed.
FOLEY_VOLUME = 0.65
#: Bloque 6: subtle voice clarity chain (presence lift, rumble cut).
VOICE_CLARITY_FILTERS = "highpass=f=85,equalizer=f=3000:t=q:w=1.5:g=2.0"
#: Bloque 6: 35mm Seedance-style grade applied before the subtitle burn.
CINEMA_GRADE_FILTERS = (
    "eq=contrast=1.05:saturation=0.92,vignette=PI/5,noise=alls=2:allf=t+u"
)
#: Music bed gain: with the sidechaincompress input order fixed (the bed is
#: the first input and now actually survives the mix), 0.70 balances against
#: the gentle 3.5:1 ducking without masking the narration; the final loudnorm
#: still targets -14 LUFS on the whole mix.
MUSIC_VOLUME = 0.70
#: sfx_cue/motion_prompt keywords that mark a scene as an impact/climax beat.
_IMPACT_KEYWORDS = (
    "impact",
    "climax",
    "clímax",
    "hit",
    "slam",
    "boom",
    "explos",
    "punch",
    "crash",
    "smash",
)
#: FFmpeg-generated SFX (used when assets/sfx/ has no whoosh.*/impact.* file).
GENERATED_WHOOSH = (
    f"anoisesrc=color=pink:sample_rate={AUDIO_SAMPLE_RATE}:duration=0.42,"
    "highpass=f=250,lowpass=f=6500,afade=t=in:st=0:d=0.16,afade=t=out:st=0.2:d=0.22"
)
GENERATED_IMPACT = (
    f"sine=frequency=55:sample_rate={AUDIO_SAMPLE_RATE}:duration=0.6,"
    "volume='exp(-6*t)':eval=frame"
)


@dataclass(frozen=True)
class _ScenePlan:
    """One scene resolved to concrete files and the effective duration (S7)."""

    clip: Path
    audio: Path | None
    clip_dur: float
    eff_dur: float
    #: Bloque 4: impact/climax keyword in sfx_cue/motion_prompt, or no narration.
    impact: bool = False
    #: Bloque 6: per-clip MMAudio foley on disk, or None.
    foley: Path | None = None


def _video_size(manifest: ProjectManifest) -> tuple[int, int]:
    """Assembly resolution for the manifest's aspect ratio (Bloque 6)."""
    if manifest.aspect_ratio == "16:9":
        return VIDEO_WIDTH_LANDSCAPE, VIDEO_HEIGHT_LANDSCAPE
    return VIDEO_WIDTH, VIDEO_HEIGHT


def render_final(
    project_dir: Path,
    *,
    settings: Settings | None = None,
    music: Path | None = None,
    fast_nvenc: bool = False,
    cinema_grade: bool = True,
) -> ProjectManifest:
    """Assemble the draft reel and record ``final_video_path`` in the manifest.

    Music priority: ``music`` overrides everything; without it the project's own
    ACE-Step bed (``manifest.music_path``, when on disk) is used, then the first
    track (sorted) in ``assets/music/``. When no music is available, an
    FFmpeg-synthesized bed (55 Hz sub-bass drone + filtered rain) is generated
    instead so the reel is never silent. ``fast_nvenc`` trades the default
    libx264 HQ encode for h264_nvenc (libx264 fallback on failure).

    Bloque 6: the output resolution follows ``manifest.aspect_ratio``;
    ``cinema_grade=False`` skips the 35mm grade; scenes with a foley track on
    disk add the MMAudio foley layer and replace the synthetic cut SFX.
    """
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    plan = plan_scenes(manifest, project_dir)
    total = sum(item.eff_dur for item in plan)
    width, height = _video_size(manifest)
    inputs, graph, video_out = _build_graph(
        plan,
        total,
        project_dir,
        _resolve_music(settings, music, project_dir, manifest),
        settings,
        width=width,
        height=height,
        cinema_grade=cinema_grade,
    )
    output = project_dir / OUTPUT_SUBDIR / DRAFT_FILENAME
    output.parent.mkdir(parents=True, exist_ok=True)
    _encode(graph, inputs, video_out, output, fast_nvenc=fast_nvenc)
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
        # Bloque 4 (R3-unguarded-ratio-division): a corrupt or zero-length clip
        # would poison the setpts ratio division and the whole filtergraph.
        if clip_dur <= MIN_CLIP_DURATION:
            msg = (
                f"clip for scene {scene.scene_id} is corrupt or has zero duration "
                f"({clip_dur:.3f}s): {clip} "
                f"(re-render it: studio render projects/<slug> --stage clips --scene {scene.scene_id} --force)"
            )
            raise RuntimeError(msg)
        if scene.audio_path is not None:
            audio = project_dir / scene.audio_path
            if not audio.is_file():
                msg = f"missing audio for scene {scene.scene_id}: {audio} (run studio tts)"
                raise RuntimeError(msg)
            audio_dur = _audio_duration(audio)
            eff_dur = max(clip_dur, audio_dur + TAIL_PAD)
            plan.append(
                _ScenePlan(
                    clip=clip,
                    audio=audio,
                    clip_dur=clip_dur,
                    eff_dur=eff_dur,
                    impact=_scene_is_impact(scene),
                    foley=_resolve_foley(project_dir, scene),
                )
            )
        elif scene.narration_text.strip():
            msg = (
                f"scene {scene.scene_id} has narration text but no audio file "
                "(run studio tts first)"
            )
            raise RuntimeError(msg)
        else:
            plan.append(
                _ScenePlan(
                    clip=clip,
                    audio=None,
                    clip_dur=clip_dur,
                    eff_dur=max(clip_dur, TAIL_PAD),
                    # Voice-less scenes are pure visual/SFX beats: always hit.
                    impact=True,
                    foley=_resolve_foley(project_dir, scene),
                )
            )
    return plan


def _resolve_foley(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's MMAudio foley when recorded in the manifest AND on disk."""
    if scene.foley_path is None:
        return None
    candidate = project_dir / scene.foley_path
    return candidate if candidate.is_file() else None


def _scene_is_impact(scene: Scene) -> bool:
    """True when sfx_cue/motion_prompt mark the scene as an impact/climax beat."""
    text = f"{scene.sfx_cue} {scene.motion_prompt}".lower()
    return any(keyword in text for keyword in _IMPACT_KEYWORDS)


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


def _resolve_music(
    settings: Settings,
    explicit: Path | None,
    project_dir: Path | None = None,
    manifest: ProjectManifest | None = None,
) -> Path | None:
    """Pick the music bed with the priority: explicit > project bed > assets > None.

    1. ``explicit`` (``--music``): must exist on disk.
    2. The project's own ACE-Step bed (``manifest.music_path``) when on disk.
    3. The first sorted track in ``assets/music/`` (deterministic pick).
    4. ``None``: assembly synthesizes the FFmpeg drone/rain fallback bed.
    """
    if explicit is not None:
        if not explicit.is_file():
            msg = f"music file not found: {explicit}"
            raise RuntimeError(msg)
        return explicit
    if manifest is not None and manifest.music_path and project_dir is not None:
        project_bed = project_dir / manifest.music_path
        if project_bed.is_file():
            return project_bed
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
    settings: Settings,
    *,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
    cinema_grade: bool = True,
) -> tuple[list[str], str, str]:
    """Build the ffmpeg input list, the filter_complex graph and the video output label (S7).

    Bloque 6: ``width``/``height`` carry the manifest's aspect resolution;
    ``cinema_grade`` inserts the 35mm grade before the subtitle burn; scenes
    with a foley track on disk add the ``[foleybed]`` layer and suppress the
    repetitive synthetic cut whooshes.
    """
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
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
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
    # Bloque 6/7: per-clip MMAudio foley owns the sound design whenever at
    # least one foley track exists on disk; _sfx_events then returns no
    # synthetic hits at all (no whooshes, no impacts).
    idx, foley_label = _append_foley_branch(inputs, filters, idx, plan, total)
    idx, sfx_label = _append_sfx_branch(inputs, filters, idx, plan, settings, total)
    # Bloque 6: subtle voice clarity (rumble cut + presence lift) applied once
    # to the concatenated voice track, before it feeds ducking detection.
    filters.append(f"[ca]{VOICE_CLARITY_FILTERS}[ca_eq]")
    # The cleaned voice feeds both the sidechain detector and the final mix,
    # so it must be split once: ffmpeg aborts on a label consumed twice.
    filters.append("[ca_eq]asplit=2[ca_sc][ca_mix]")
    # Gentle ducking (was threshold=0.05:ratio=8) so the music bed stays
    # emotionally present behind the voice. Input order is load-bearing:
    # sidechaincompress keeps and outputs the FIRST stream and discards the
    # SECOND (the trigger), so the music bed must come first — reversed, the
    # bed is dropped entirely and the reel ships without music.
    filters.append(
        "[msc][ca_sc]sidechaincompress="
        "threshold=0.08:ratio=3.5:attack=20:release=350[ducked]"
    )
    # Three-layer clean mix (Bloque 6): voice [ca_mix] over the ducked bed
    # [ducked], plus the optional foley bed and synthetic SFX bed on top.
    mix_labels = ["[ca_mix]", "[ducked]"]
    if foley_label is not None:
        mix_labels.append(f"[{foley_label}]")
    if sfx_label is not None:
        # SFX ride on top of the ducked bed (Bloque 4); loudnorm still targets
        # -14 LUFS on the final mix, so nothing clips or exceeds the budget.
        mix_labels.append(f"[{sfx_label}]")
    mixed = "".join(mix_labels)
    filters.append(
        f"{mixed}amix=inputs={len(mix_labels)}:duration=first:normalize=0[mixed]"
    )
    filters.append("[mixed]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]")
    video_out = "[cv]"
    if cinema_grade:
        # Bloque 6: 35mm cinema grade before the subtitle burn, so the grain
        # and vignette never touch the text.
        filters.append(f"[cv]{CINEMA_GRADE_FILTERS}[cgrade]")
        video_out = "[cgrade]"
    captions = project_dir / CAPTIONS_SUBDIR / CAPTIONS_FILENAME
    if captions.is_file():
        filters.append(f"{video_out}ass={_escape_filter_path(captions)}[vout]")
        video_out = "[vout]"
    return inputs, ";".join(filters), video_out


def _append_foley_branch(
    inputs: list[str], filters: list[str], idx: int, plan: list[_ScenePlan], total: float
) -> tuple[int, str | None]:
    """Add the MMAudio foley inputs/branch; returns ``(next_idx, foleybed|None)``.

    Each scene's foley is volume-trimmed to ``FOLEY_VOLUME``, limited to the
    scene's effective duration and delayed to the scene's start, then summed
    into one ``[foleybed]`` stream. Scenes without foley contribute silence,
    so the bed length always matches the reel. Returns ``None`` when no scene
    has a foley track on disk.
    """
    labels: list[str] = []
    offset = 0.0
    for index, item in enumerate(plan):
        if item.foley is not None:
            inputs += ["-i", str(item.foley)]
            delay_ms = max(0, round(offset * 1000))
            label = f"foley{len(labels)}"
            filters.append(
                f"[{idx}:a]aresample={AUDIO_SAMPLE_RATE},"
                f"atrim=duration={item.eff_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={FOLEY_VOLUME},adelay={delay_ms}:all=1,"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[{label}]"
            )
            labels.append(label)
        offset += item.eff_dur
    if not labels:
        return idx, None
    mixed = "".join(f"[{label}]" for label in labels)
    filters.append(
        f"{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0,"
        f"atrim=duration={total:.3f},"
        f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[foleybed]"
    )
    return idx + len(labels), "foleybed"


def _append_music_branch(
    inputs: list[str], filters: list[str], idx: int, total: float, music: Path | None
) -> int:
    """Add the music input(s) and the ``[msc]`` label; returns the next input index."""
    if music is not None:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        filters.append(
            f"[{idx}:a]atrim=duration={total:.3f},asetpts=PTS-STARTPTS,"
            f"volume={MUSIC_VOLUME}[msc]"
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
        f"[{drone}][noiser]amix=inputs=2:duration=longest:normalize=0,"
        f"volume={MUSIC_VOLUME}[msc]"
    )
    return idx


def _sfx_events(plan: list[_ScenePlan]) -> list[tuple[str, float]]:
    """(kind, start-seconds) for every sound-design hit (Bloque 4/5/6/7).

    A whoosh is placed on every OTHER scene boundary (Bloque 5: a whoosh on
    every single cut turned repetitive; spaced odd boundaries keep the
    punctuation subtle and rare, starting ``CUT_WHOOSH_LEAD`` before the cut
    so the sweep lands on it) and a sub-bass impact on every impact/climax or
    voice-less scene. The cuts stay clean: no overlap is introduced, so the
    total duration — and therefore every ``captions.ass`` offset — is
    untouched.

    Bloque 7 ("Audio Limpio"): when ANY scene carries a real MMAudio foley
    track, the synthetic bed is dropped ENTIRELY — no whooshes AND no 55 Hz
    impacts. The foley bed owns the full sound design; layering synthetic hits
    on top double-punctuated every cut. The synthetic events only survive on
    projects with no foley at all (the Bloque 4 fallback).
    """
    if any(item.foley is not None for item in plan):
        return []
    events: list[tuple[str, float]] = []
    offset = 0.0
    for index, item in enumerate(plan):
        if index > 0 and index % 2 == 1:
            events.append(("whoosh", max(0.0, offset - CUT_WHOOSH_LEAD)))
        if item.impact:
            events.append(("impact", offset))
        offset += item.eff_dur
    return events


def _resolve_sfx_file(settings: Settings, kind: str) -> Path | None:
    """First sorted ``assets/sfx/<kind>*.{wav,mp3}`` file, or None to generate."""
    sfx_dir = settings.assets_dir / SFX_SUBDIR
    if not sfx_dir.is_dir():
        return None
    tracks = sorted(
        path
        for path in sfx_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SFX_EXTENSIONS
        and path.stem.lower().startswith(kind)
    )
    return tracks[0] if tracks else None


def _append_sfx_branch(
    inputs: list[str],
    filters: list[str],
    idx: int,
    plan: list[_ScenePlan],
    settings: Settings,
    total: float,
) -> tuple[int, str | None]:
    """Add the SFX inputs/branch and return ``(next_idx, sfxbed-label-or-None)``."""
    events = _sfx_events(plan)
    if not events:
        return idx, None
    custom = {
        "whoosh": _resolve_sfx_file(settings, "whoosh"),
        "impact": _resolve_sfx_file(settings, "impact"),
    }
    labels: list[str] = []
    for kind, start in events:
        source_path = custom[kind]
        if source_path is not None:
            inputs += ["-i", str(source_path)]
        elif kind == "whoosh":
            inputs += ["-f", "lavfi", "-i", GENERATED_WHOOSH]
        else:
            inputs += ["-f", "lavfi", "-i", GENERATED_IMPACT]
        source_idx = idx
        idx += 1
        volume = WHOOSH_VOLUME if kind == "whoosh" else IMPACT_VOLUME
        delay_ms = max(0, round(start * 1000))
        label = f"sfx{len(labels)}"
        filters.append(
            f"[{source_idx}:a]aresample={AUDIO_SAMPLE_RATE},"
            f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono,"
            f"volume={volume},adelay={delay_ms}:all=1[{label}]"
        )
        labels.append(label)
    mixed = "".join(f"[{label}]" for label in labels)
    filters.append(
        f"{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0,"
        f"atrim=duration={total:.3f},"
        f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[sfxbed]"
    )
    return idx, "sfxbed"


def _escape_filter_path(path: Path) -> str:
    """Escape a path for use inside an ffmpeg filter argument."""
    text = str(path)
    # Backslash first so the escapes added below are not re-escaped.
    for char in ("\\", ":", "'", "[", "]", ",", ";"):
        text = text.replace(char, "\\" + char)
    return text


def _encode(
    graph: str, inputs: list[str], video_out: str, output: Path, *, fast_nvenc: bool = False
) -> None:
    """Run ffmpeg: libx264 HQ default (Ryzen 9950X3D), h264_nvenc on --fast-nvenc."""
    # Bloque 4: maximum sharpness against TikTok's compression on the 16-core
    # 9950X3D; h264_nvenc stays available for speed via --fast-nvenc.
    hq = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"]
    attempts: tuple[list[str], ...] = (
        (["-c:v", "h264_nvenc", "-preset", "p5", "-b:v", "8M", "-pix_fmt", "yuv420p"], hq)
        if fast_nvenc
        else (hq,)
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