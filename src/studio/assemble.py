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
import warnings
from dataclasses import dataclass, field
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
#: Operator-provided music bed inside the project (``00_music/``): dropped-in
#: tracks win over the ACE-Step bed and the shared ``assets/music/`` pick.
PROJECT_MUSIC_SUBDIR = "00_music"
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
#: Bloque 6: MMAudio foley sits between the voice and the music bed. The
#: 0.22 gain of the v5 mix (with its 120-4500 Hz narrow band) drowned the
#: sword cuts and roars of the levi_vs_beast_v5 follow-up audit; Cinema v6
#: rides a present 0.55 gain over a WIDEBAND cinema chain instead — the
#: hard voice-side duck (ratio 8) is what keeps foley from competing with
#: the narration, not a muzzle on the bed itself.
FOLEY_VOLUME = 0.55
#: Bloque 6: subtle voice clarity chain (presence lift, rumble cut).
VOICE_CLARITY_FILTERS = "highpass=f=85,equalizer=f=3000:t=q:w=1.5:g=2.0"
#: Bloque 6: 35mm Seedance-style grade applied before the subtitle burn.
CINEMA_GRADE_FILTERS = (
    "eq=contrast=1.05:saturation=0.92,vignette=PI/5,noise=alls=2:allf=t+u"
)
#: Bloque A native de-harsh: MiniMax H3's native audio track can carry harsh
#: sibilance and brittle high frequencies. A gentle -2 dB presence cut at
#: 3.2 kHz plus a -4 dB high-shelf at 7.5 kHz soften them WITHOUT touching
#: the intelligibility band; the chain rides BEFORE loudnorm so the final
#: mix still lands exactly on the -14 LUFS platform target.
NATIVE_AUDIO_DEHARSH_FILTERS = (
    "equalizer=f=3200:t=q:w=2.0:g=-2.0,highshelf=f=7500:g=-4.0"
)
#: Cinematic color-grade presets (35mm-style equivalents), applied INSTEAD OF
#: the Bloque 6 grade and BEFORE the subtitle burn (stacking both would
#: double-contrast the image and crush the shadows — levi_vs_beast_v4 audit).
#: Keys are validated at assembly time (not by the schema) so old manifests
#: with arbitrary values keep loading unchanged; "none" is the historical
#: plain look.
GRADE_PRESETS: dict[str, str] = {
    "none": "",
    # Warm golden epic: lifted amber shadows, hot midtones, protected highs.
    "amber_epic": (
        "eq=contrast=1.06:saturation=1.12,"
        "colorbalance=rs=0.05:gs=0.01:bs=-0.05:rm=0.09:gm=0.03:bm=-0.07:"
        "rh=0.04:gh=0.01:bh=-0.03"
    ),
    # Cool noir: the softened eq (gamma lift) keeps shadow detail — the old
    # hard eq crushed them to black — while the cold colorbalance stays.
    "cold_noir": (
        "eq=contrast=1.04:saturation=0.72:brightness=0.02:gamma=1.08,"
        "colorbalance=rs=-0.04:gs=-0.01:bs=0.08:rm=-0.05:gm=-0.02:bm=0.07:"
        "rh=-0.03:gh=-0.01:bh=0.04"
    ),
    # Blockbuster VFX: SOFT contrast/saturation with a whisper of gamma and
    # light sharpening — ZERO grain and ZERO vignette, so AI-generated VFX
    # frames stay crisp instead of film-grainy (the Bloque 6 grade's
    # noise/vignette painted over generated detail). The old punchy curve
    # (1.07/1.12/0.45) pushed AI frames toward neon/2D-looking VFX; the
    # softened curve keeps photoreal skin/material response on VFX shots.
    "blockbuster_vfx": (
        "eq=contrast=1.05:saturation=1.06:gamma=1.01,"
        "unsharp=5:5:0.22:5:5:0.0"
    ),
}
#: Music bed gain: 0.70 (with the 3.5:1 duck) crushed both the SFX and the
#: voice in the v5 audit; Cinema v6 drops the bed to 0.42, carves its vocal
#: band (equalizer at 2.8 kHz) and ducks it in two stages (voice first,
#: strong SFX peaks second) so every layer stays isolated. The final
#: loudnorm still targets -14 LUFS on the whole mix.
MUSIC_VOLUME = 0.42
# H3 native A/V mode: when the manifest runs ``dialogue_engine="h3_native"``
# the H3 clips already carry the REAL dialogue/foley track, so those foley
# tracks are NOT mixed — they are the main audio (plan_scenes routes the
# clip's own audio as ``item.audio``). The remaining 1.0 gain below pins that
# role (no ducking applies: a silent scene has no voice to duck under).
NATIVE_AV_FOLEY_VOLUME = 1.0
# Trailer-style reels: the score sits UNDER the voice and the mixed H3
# dialogue, never over them.
TRAILER_MUSIC_VOLUME = 0.22
# A tts stretch over this ratio means the reel was built from short takes and
# is now padded heavily — flag it so the operator re-records instead of
# shipping time-stretched narration.
TTS_STRETCH_WARN_RATIO = 1.20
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
    #: Scene number in the manifest (1-based): the assembly warnings below
    #: report THIS number instead of the 0-based plan index, so the operator
    #: gets the scene id they see in ``manifest.json``.
    scene_id: int = 0
    #: Bloque 4: impact/climax keyword in sfx_cue/motion_prompt, or no narration.
    impact: bool = False
    #: Bloque 6: per-clip MMAudio foley on disk, or None.
    foley: Path | None = None
    #: Cinematic look: seconds of black screen prepended before the content.
    black_lead_sec: float = 0.0
    #: Cinematic look: seconds of video-only fade-in from black.
    fade_in_sec: float = 0.0
    #: H3 native A/V mode: the clip's OWN audio track is the scene's sound
    #: (dialogue + foley + ambience). It rides the mix at full gain, in
    #: stereo, with no duck stage and no separate foley/SFX layer.
    native_av: bool = False
    #: Assembly trim: seconds skipped from the clip head (video + audio).
    trim_start_sec: float = 0.0
    #: Full probed clip duration BEFORE trims (0.0 when unknown — the L-cut
    #: bleed then falls back to ``clip_dur``).
    raw_clip_dur: float = 0.0
    #: Native A/V L-cut: seconds of native audio bleeding past the video cut.
    audio_bleed_sec: float = 0.0
    #: Impact FX: content-relative seconds where flash + micro-shake fire.
    impact_timestamps_sec: list[float] = field(default_factory=list)
    #: Reactive score: per-scene music-bed gain override (None = reel gain).
    music_volume: float | None = None


def _letterbox_inner_size(width: int, height: int) -> tuple[int, int]:
    """Inner visible frame for the cinematic letterbox look.

    Portrait reels fit a 9:16 inner frame (1080x608 for a 1080x1920 output);
    landscape reels fit 2.39:1 anamorphic scope (1920x804 for a 1920x1080
    output). Both dimensions stay even (libx264 requirement) and never exceed
    the output frame.
    """
    if height > width:
        inner_w, inner_h = width, round(width * 9 / 16)
    else:
        inner_w, inner_h = width, round(width / 2.39)
    inner_w += inner_w % 2
    inner_h += inner_h % 2
    return min(inner_w, width), min(inner_h, height)


def _letterbox_warning(width: int, height: int) -> str | None:
    """Cinema v5: warn when a PORTRAIT reel carries the letterbox look.

    A 9:16 canvas with cinematic bars shows only a 1080x608 slice of the
    1080x1920 frame — the levi_vs_beast_v5 audit found the letterbox wastes
    more than half the vertical canvas and crops the action on vertical
    reels. Landscape output keeps the intended 2.39:1 scope look, so the
    warning is portrait-only; returns the message text or None.
    """
    if height <= width:
        return None
    inner_w, inner_h = _letterbox_inner_size(width, height)
    lost_pct = round((1 - inner_h / height) * 100)
    return (
        f"letterbox on a {width}x{height} portrait reel: the cinematic bars "
        f"crop the frame to a {inner_w}x{inner_h} inner window — roughly "
        f"{lost_pct}% of the vertical frame is lost to the bars. 9:16 reels "
        "are designed for the full vertical frame. Consider letterbox=false "
        "(a 16:9 output keeps the 2.39:1 scope look instead)."
    )


def _video_size(
    manifest: ProjectManifest, *, tiktok_frame: bool | None = None
) -> tuple[int, int]:
    """Assembly resolution for the manifest's aspect ratio (Bloque 6).

    ``tiktok_frame`` overrides the manifest flag for THIS assembly (the CLI
    ``--tiktok-frame`` route); ``None`` keeps ``manifest.tiktok_frame``.
    """
    tiktok = manifest.tiktok_frame if tiktok_frame is None else tiktok_frame
    if tiktok:
        # Cinema v7: the widescreen-in-vertical format ALWAYS outputs on the
        # 1080x1920 portrait canvas — the native 16:9 content is scaled to
        # the 1080x608 box and padded into it (zero crop, zero distortion).
        return VIDEO_WIDTH, VIDEO_HEIGHT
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
    grade_preset: str | None = None,
    letterbox: bool | None = None,
    tiktok_frame: bool | None = None,
    burn_subtitles: bool = True,
    music_volume: float | None = None,
    no_music: bool = False,
    native_audio_deharsh: bool = False,
) -> ProjectManifest:
    """Assemble the draft reel and record ``final_video_path`` in the manifest.

    Music priority: ``music`` overrides everything; without it the operator's
    ``00_music/`` bed wins (``find_project_music``), then the project's own
    ACE-Step bed (``manifest.music_path``, when on disk), then the first
    track (sorted) in ``assets/music/``. When no music is available, an
    FFmpeg-synthesized bed (55 Hz sub-bass drone + filtered rain) is generated
    instead so the reel is never silent. ``fast_nvenc`` trades the default
    libx264 HQ encode for h264_nvenc (libx264 fallback on failure).

    ``no_music=True`` (CLI ``assemble --no-music``) skips the music branch
    entirely — no bed, no drone fallback: the reel assembles with its audio
    tracks only (clean-audio S4). h3_native reels with no bed resolved take
    the same clean path automatically: the native H3 audio IS the mix.

    Bloque 6: the output resolution follows ``manifest.aspect_ratio``;
    ``cinema_grade=False`` skips the 35mm grade; scenes with a foley track on
    disk add the MMAudio foley layer and replace the synthetic cut SFX.

    Cinematic look: ``grade_preset``/``letterbox``/``tiktok_frame`` default to
    the manifest values (``manifest.grade_preset`` / ``manifest.letterbox`` /
    ``manifest.tiktok_frame``) and override them for this assembly when given;
    an unknown preset raises ``ValueError`` listing the available keys.
    Per-scene
    ``black_lead_sec`` extends the total duration (black screen + delayed
    audio) and ``fade_in_sec`` dips the video in from black; ``burn_subtitles``
    False skips the captions.ass overlay entirely — and a manifest declaring
    ``subtitle_style == "none"`` never burns subtitles, even when a stale
    captions.ass is still on disk.

    Reactive score: ``manifest.music_start_sec`` delays the bed from the reel
    head (faded in, padded back to full duration) and per-scene
    ``music_volume`` overrides swell/attenuate it inside each scene's content
    window. Per-scene ``trim_start_sec``/``trim_end_sec`` cut dead clip
    frames; h3_native reels assemble with the native L-cut audio path.

    Bloque A: ``native_audio_deharsh=True`` (CLI ``assemble
    --native-audio-deharsh``) softens H3's harsh native highs (a -2 dB 3.2 kHz
    presence cut + a -4 dB 7.5 kHz high-shelf, see
    :data:`NATIVE_AUDIO_DEHARSH_FILTERS`) before the final loudnorm.
    """
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    preset = manifest.grade_preset if grade_preset is None else grade_preset
    if preset not in GRADE_PRESETS:
        msg = (
            f"unknown grade_preset '{preset}' "
            f"(available: {', '.join(sorted(GRADE_PRESETS))})"
        )
        raise ValueError(msg)
    bars = manifest.letterbox if letterbox is None else letterbox
    tiktok = manifest.tiktok_frame if tiktok_frame is None else tiktok_frame
    plan = plan_scenes(manifest, project_dir)
    total = sum(item.eff_dur + item.black_lead_sec for item in plan)
    width, height = _video_size(manifest, tiktok_frame=tiktok)
    if no_music:
        music_bed = None
    else:
        music_bed = _resolve_music(settings, music, project_dir, manifest)
        if music_bed is None:
            native_mode = any(item.native_av for item in plan)
            if native_mode:
                # Clean-audio S4: an h3_native reel with no bed resolved never
                # synthesizes the drone fallback — the native audio IS the mix.
                warnings.warn(
                    "no music bed available (no --music, manifest.music_path "
                    "unset or missing, no assets/music track) — the h3_native "
                    "reel assembles with its native audio track only (no "
                    "drone/rain fallback bed).",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    "no music bed available (no --music, manifest.music_path unset or "
                    "missing, no assets/music track) — synthesizing the FFmpeg "
                    "drone/rain fallback bed instead.",
                    UserWarning,
                    stacklevel=2,
                )
    if music_volume is None and manifest.style_mode == "trailer":
        # Trailer style: the score sits UNDER the voice and the mixed H3
        # dialogue, never over them.
        music_volume = TRAILER_MUSIC_VOLUME
    if bars and not tiktok:
        # Cinema v7: tiktok_frame owns the geometry — its black bars ARE the
        # format, so the portrait letterbox warning must never fire on it.
        letterbox_warning = _letterbox_warning(width, height)
        if letterbox_warning:
            warnings.warn(letterbox_warning, UserWarning, stacklevel=2)
    # Reactive score: per-scene music_volume overrides become enable-windows
    # over the bed, each spanning the scene's CONTENT window (black lead
    # excluded — the bed never swells over pure black screen).
    scene_music_windows: list[tuple[float, float, float]] = []
    offset = 0.0
    for item in plan:
        start = offset + item.black_lead_sec
        end = start + item.eff_dur
        if item.music_volume is not None:
            scene_music_windows.append((start, end, item.music_volume))
        # Advance to the END OF CONTENT: each scene's black lead is added by
        # its own `start` line above — advancing past it here too would
        # double-shift every later music window.
        offset = end
    inputs, graph, video_out = _build_graph(
        plan,
        total,
        project_dir,
        music_bed,
        settings,
        width=width,
        height=height,
        cinema_grade=cinema_grade,
        grade_preset=preset,
        letterbox=bars,
        tiktok_frame=tiktok,
        # subtitle_style "none" is a hard contract: a stale captions.ass on
        # disk is NEVER burned, whatever the caller's burn_subtitles flag.
        burn_subtitles=burn_subtitles and manifest.subtitle_style != "none",
        music_volume=music_volume,
        no_music=no_music,
        music_start_sec=float(manifest.music_start_sec),
        scene_music_windows=scene_music_windows or None,
        native_audio_deharsh=native_audio_deharsh,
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

    Assembly trims: ``clip_dur`` is the PLAYABLE duration after
    ``trim_start_sec``/``trim_end_sec`` are removed from the probed clip
    (``raw_clip_dur``); trims that would leave no playable clip are rejected
    with a clear error. Old manifests (no trims) keep ``clip_dur ==
    raw_clip_dur`` unchanged.
    """
    plan: list[_ScenePlan] = []
    for scene in manifest.scenes:
        # Neural upscale preference: the upscale stage (``studio upscale`` /
        # ``build --upscale-clips``) writes ``02_clips/scene_XX_hq.mp4`` and
        # stamps ``upscaled_clip_path``; when that file exists on disk it WINS
        # over the native-resolution clip. The upscale workflow carries the
        # source audio track through (GetVideoComponents -> CreateVideo audio),
        # so h3_native projects keep their native A/V on the upscaled clip too.
        clip = None
        if scene.upscaled_clip_path:
            upscaled = project_dir / scene.upscaled_clip_path
            if upscaled.is_file():
                clip = upscaled
        if clip is None:
            # A scene with NO clip_path at all (never rendered, or a manifest
            # edited by hand) used to crash on ``project_dir / None`` with a
            # bare TypeError; fail with the actionable render hint instead.
            if not scene.clip_path:
                msg = (
                    f"scene {scene.scene_id} has no clip_path set — render it "
                    "first (studio render projects/<slug> --stage clips)"
                )
                raise RuntimeError(msg)
            clip = project_dir / scene.clip_path
        if not clip.is_file():
            msg = f"missing clip for scene {scene.scene_id}: {clip} (run studio render --stage clips)"
            raise RuntimeError(msg)
        raw_clip_dur = _probe_duration(clip)
        # Bloque 4 (R3-unguarded-ratio-division): a corrupt or zero-length clip
        # would poison the setpts ratio division and the whole filtergraph.
        if raw_clip_dur <= MIN_CLIP_DURATION:
            msg = (
                f"clip for scene {scene.scene_id} is corrupt or has zero duration "
                f"({raw_clip_dur:.3f}s): {clip} "
                f"(re-render it: studio render projects/<slug> --stage clips --scene {scene.scene_id} --force)"
            )
            raise RuntimeError(msg)
        # Assembly trims: the playable window is what remains after skipping
        # trim_start_sec from the head and trim_end_sec from the tail.
        trim_start_sec = float(scene.trim_start_sec)
        trim_end_sec = float(scene.trim_end_sec)
        clip_dur = raw_clip_dur - trim_start_sec - trim_end_sec
        if clip_dur <= MIN_CLIP_DURATION:
            msg = (
                f"scene {scene.scene_id}: trims leave no playable clip "
                f"(clip {raw_clip_dur:.3f}s - trim_start {trim_start_sec:.3f}s "
                f"- trim_end {trim_end_sec:.3f}s = {clip_dur:.3f}s, must be > "
                f"{MIN_CLIP_DURATION:.3f}s): reduce trim_start_sec/trim_end_sec"
            )
            raise RuntimeError(msg)
        if manifest.dialogue_engine == "h3_native":
            # H3 native A/V: the clip's own audio track IS the sound design
            # (dialogue, foley and ambience the model rendered together with
            # the shot), so there is no TTS wav to resolve and no synthetic
            # foley layer. The effective duration is the clip itself — native
            # audio is frame-locked to it, so stretching video would desync
            # the lip-sync H3 just baked in.
            plan.append(
                _ScenePlan(
                    clip=clip,
                    audio=None,
                    clip_dur=clip_dur,
                    raw_clip_dur=raw_clip_dur,
                    eff_dur=max(clip_dur, TAIL_PAD),
                    scene_id=scene.scene_id,
                    trim_start_sec=trim_start_sec,
                    audio_bleed_sec=float(scene.audio_bleed_sec),
                    impact_timestamps_sec=list(scene.impact_timestamps_sec),
                    music_volume=(
                        float(scene.music_volume)
                        if scene.music_volume is not None
                        else None
                    ),
                    impact=_scene_is_impact(scene),
                    foley=None,
                    black_lead_sec=float(scene.black_lead_sec),
                    fade_in_sec=float(scene.fade_in_sec),
                    native_av=True,
                )
            )
            continue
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
                    raw_clip_dur=raw_clip_dur,
                    eff_dur=eff_dur,
                    scene_id=scene.scene_id,
                    trim_start_sec=trim_start_sec,
                    audio_bleed_sec=float(scene.audio_bleed_sec),
                    impact_timestamps_sec=list(scene.impact_timestamps_sec),
                    music_volume=(
                        float(scene.music_volume)
                        if scene.music_volume is not None
                        else None
                    ),
                    impact=_scene_is_impact(scene),
                    foley=_resolve_foley(project_dir, scene),
                    black_lead_sec=float(scene.black_lead_sec),
                    fade_in_sec=float(scene.fade_in_sec),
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
                    raw_clip_dur=raw_clip_dur,
                    eff_dur=max(clip_dur, TAIL_PAD),
                    scene_id=scene.scene_id,
                    trim_start_sec=trim_start_sec,
                    audio_bleed_sec=float(scene.audio_bleed_sec),
                    impact_timestamps_sec=list(scene.impact_timestamps_sec),
                    music_volume=(
                        float(scene.music_volume)
                        if scene.music_volume is not None
                        else None
                    ),
                    # Voice-less scenes are pure visual/SFX beats: always hit.
                    impact=True,
                    foley=_resolve_foley(project_dir, scene),
                    black_lead_sec=float(scene.black_lead_sec),
                    fade_in_sec=float(scene.fade_in_sec),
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


def _has_audio_stream(path: Path) -> bool:
    """True when ``path`` carries at least one decodable audio stream.

    h3_native clips are SUPPOSED to carry the native stereo track H3 renders
    with the video, but a corrupt/failed demux can leave a silent mp4: the
    assembly probes first and substitutes silence (with a warning) instead of
    letting ffmpeg abort on a missing ``[idx:a]`` stream mid-filtergraph.
    """
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return False
    try:
        streams = json.loads(result.stdout).get("streams", [])
    except (json.JSONDecodeError, AttributeError):
        return False
    return bool(streams)


def _audio_duration(path: Path) -> float:
    return float(sf.info(str(path)).duration)


def find_project_music(project_dir: Path) -> Path | None:
    """The operator-provided bed in ``00_music/``, or None.

    Returns the FIRST (sorted) audio file with a music extension inside
    ``<project_dir>/00_music/``; a missing directory or one without tracks
    returns None. The folder is the operator's override for the ACE-Step
    bed: assembly prefers it (:func:`_resolve_music`) and ``studio build``
    never re-renders a soundtrack while one exists.
    """
    music_dir = project_dir / PROJECT_MUSIC_SUBDIR
    if not music_dir.is_dir():
        return None
    tracks = sorted(
        path
        for path in music_dir.iterdir()
        if path.is_file() and path.suffix.lower() in MUSIC_EXTENSIONS
    )
    return tracks[0] if tracks else None


def _resolve_music(
    settings: Settings,
    explicit: Path | None,
    project_dir: Path | None = None,
    manifest: ProjectManifest | None = None,
) -> Path | None:
    """Pick the music bed with the priority: explicit > 00_music > project bed > assets > None.

    1. ``explicit`` (``--music``): must exist on disk.
    2. The operator-provided bed in ``00_music/`` (:func:`find_project_music`).
    3. The project's own ACE-Step bed (``manifest.music_path``) when on disk.
    4. The first sorted track in ``assets/music/`` (deterministic pick).
    5. ``None``: assembly synthesizes the FFmpeg drone/rain fallback bed.
    """
    if explicit is not None:
        if not explicit.is_file():
            msg = f"music file not found: {explicit}"
            raise RuntimeError(msg)
        return explicit
    if project_dir is not None:
        project_music = find_project_music(project_dir)
        if project_music is not None:
            return project_music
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


#: Impact FX (Kling-style micro hits): an 85 ms brightness flash plus a 220 ms
#: overscan micro-shake — the frame is scaled up 4% (Lanczos) and cropped back
#: with a sine offset (±10 px at ~12 Hz) that is zero outside the impact
#: windows, so the shake never exposes the frame edges.
_IMPACT_FLASH_SEC = 0.085
_IMPACT_FLASH_EQ = "eq=brightness=0.28:contrast=1.18"
_IMPACT_SHAKE_SEC = 0.22
_IMPACT_SHAKE_AMPLITUDE = 10
_IMPACT_SHAKE_FREQ = 75
_IMPACT_OVERSCAN = 1.04


def _impact_video_fx(item: _ScenePlan, *, target_w: int, target_h: int) -> list[str]:
    """Flash + micro-shake vchain elements for one scene's impact timestamps.

    ``impact_timestamps_sec`` are CONTENT-relative seconds (the FX ride before
    ``tpad``, so the black lead is excluded); timestamps outside
    ``[0, eff_dur)`` — dead head/tail frames the assembly trims already drop —
    never fire FX. Every surviving timestamp fires an 85 ms brightness flash
    and a 220 ms micro-shake cropped back to the scene's target geometry. An
    EMPTY timestamp list returns no filters at all — zero overhead, the
    historical path.
    """
    stamps = [
        float(t)
        for t in item.impact_timestamps_sec
        if 0.0 <= float(t) < item.eff_dur
    ]
    if not stamps:
        return []
    if len(stamps) == 1:
        flash_enable = (
            f"enable='between(t,{stamps[0]:.3f},"
            f"{stamps[0] + _IMPACT_FLASH_SEC:.3f})'"
        )
    else:
        terms = "+".join(
            f"between(t,{t:.3f},{t + _IMPACT_FLASH_SEC:.3f})" for t in stamps
        )
        # gt(), never a bare ">0" suffix: ffmpeg's enable-expression parser
        # rejects a trailing comparison after a parenthesized sum ("Invalid
        # chars '>0'"), and gt() is the exact gate the shake already uses.
        flash_enable = f"enable='gt({terms},0)'"
    shake_terms = "+".join(
        f"between(t,{t:.3f},{t + _IMPACT_SHAKE_SEC:.3f})" for t in stamps
    )
    # X shakes at 75 Hz, Y at a detuned 97 Hz (no diagonal Lissajous slide),
    # both gated by the active windows so the crop stays pixel-exact outside
    # them. The offsets ride QUOTED — between() commas would otherwise split
    # the filtergraph chain.
    active = f"gt({shake_terms},0)"
    offset_x = f"sin(t*{_IMPACT_SHAKE_FREQ})*{_IMPACT_SHAKE_AMPLITUDE}*{active}"
    offset_y = f"cos(t*97)*{_IMPACT_SHAKE_AMPLITUDE}*{active}"
    return [
        f"{_IMPACT_FLASH_EQ}:{flash_enable}",
        # 4% overscan ROUNDED DOWN to even dimensions (yuv420p chroma): the
        # shaken crop always finds integer-even pixels to sample. setsar=1
        # rides right after: scale compensates the overscan's off-ratio
        # dimensions with a SAR tweak (1497:1496 at 1080x1920) that would
        # desync the concat inputs — the real ffmpeg encode caught exactly
        # that.
        (
            f"scale=trunc(iw*{_IMPACT_OVERSCAN}/2)*2:"
            f"trunc(ih*{_IMPACT_OVERSCAN}/2)*2:flags=lanczos"
        ),
        "setsar=1",
        (
            f"crop={target_w}:{target_h}:'(iw-ow)/2+{offset_x}':"
            f"'(ih-oh)/2+{offset_y}'"
        ),
    ]


def _final_mix_loudnorm(source: str, *, native_audio_deharsh: bool) -> str:
    """The final loudnorm stage -> ``[mixout]`` (Bloque A: optional de-harsh).

    ``source`` is the already-bracketed filter label (``"[ca]``/``"[mixed]"``).
    ``native_audio_deharsh`` inserts :data:`NATIVE_AUDIO_DEHARSH_FILTERS`
    BEFORE loudnorm so the de-harshed mix is normalized to the same
    ``-14 LUFS`` platform target as the untouched one — the filter never
    changes the delivery loudness, only its high-frequency harshness.
    """
    if native_audio_deharsh:
        return (
            f"{source}{NATIVE_AUDIO_DEHARSH_FILTERS},"
            "loudnorm=I=-14:TP=-1.5:LRA=11[mixout]"
        )
    return f"{source}loudnorm=I=-14:TP=-1.5:LRA=11[mixout]"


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
    grade_preset: str = "none",
    letterbox: bool = False,
    tiktok_frame: bool = False,
    burn_subtitles: bool = True,
    music_volume: float | None = None,
    no_music: bool = False,
    music_start_sec: float = 0.0,
    scene_music_windows: list[tuple[float, float, float]] | None = None,
    native_audio_deharsh: bool = False,
) -> tuple[list[str], str, str]:
    """Build the ffmpeg input list, the filter_complex graph and the video output label (S7).

    Bloque 6: ``width``/``height`` carry the manifest's aspect resolution;
    ``cinema_grade`` inserts the 35mm grade before the subtitle burn; scenes
    with a foley track on disk add the ``[foleybed]`` layer and suppress the
    repetitive synthetic cut whooshes.

    Cinematic look: ``grade_preset`` appends the preset filters after the
    Bloque 6 grade; ``letterbox`` fits every scene to the inner frame and
    pads black bars; per-scene ``black_lead_sec`` prepends black (video
    ``tpad`` + audio ``adelay``/``apad``) and mutes the music bed during the
    cumulative black windows; ``fade_in_sec`` dips the video in from black
    (video-only); ``burn_subtitles=False`` skips the captions.ass overlay.

    Cinema v7: ``tiktok_frame`` scales every scene EXACTLY to the
    ``width``xround(width*9/16) content box (1080x608 at the portrait
    canvas — zero crop, zero distortion) and pads it onto the full
    ``width``x``height`` canvas AFTER the grade, so the bars stay pure
    black; it takes precedence over ``letterbox``.

    Clean-audio assembly (S4): ``no_music=True`` — or an h3_native reel with
    no bed resolved — skips the music branch entirely (no real bed, no
    drone/rain fallback): the concatenated audio goes straight to
    ``loudnorm``. Native reels WITH a real bed duck the score under the
    native track with one gentle sidechain stage instead of the hard tts
    duck chain.

    Assembly trims: per-scene ``trim_start_sec`` prepends a
    ``trim``/``setpts`` stage so dead clip frames never reach the reel.

    L-cut native assembly: in native A/V mode the concat joins VIDEO ONLY
    (``v=1:a=0``) and every scene's native audio is delayed to its content
    start, trimmed to its window plus the ``audio_bleed_sec`` L-cut bleed
    (micro fades so cuts never click) and summed with ``amix`` — the audio
    of scene N+1 can bleed under the last frames of scene N without any
    desync, because every stream is placed on the SHARED timeline instead
    of being serialized by the concat.

    Impact FX: ``impact_timestamps_sec`` (content-relative) fire a brightness
    flash plus a 0.22 s overscan micro-shake inside the scene's vchain; an
    empty list adds zero filters.

    Reactive score: ``music_start_sec`` delays the bed from the reel head and
    ``scene_music_windows`` ``(start, end, gain)`` spans boost/attenuate it
    per act with enable-windows before the final bed gain.
    """
    inputs: list[str] = []
    filters: list[str] = []
    idx = 0
    video_labels: list[str] = []
    audio_labels: list[str] = []
    inner: tuple[int, int] | None = None
    if letterbox and not tiktok_frame:
        inner = _letterbox_inner_size(width, height)
    native_av_mode = any(item.native_av for item in plan)
    count = len(plan)
    offset = 0.0
    for index, item in enumerate(plan):
        inputs += ["-i", str(item.clip)]
        v_idx = idx
        idx += 1
        vchain: list[str] = []
        if item.trim_start_sec > 0 or item.clip_dur < item.raw_clip_dur:
            # Assembly trim: skip the dead clip head (and any trimmed tail —
            # the duration caps the window at the playable clip_dur) BEFORE
            # any setpts ratio / scale / fps / tpad / fade stage, so every
            # downstream timing sees the trimmed content starting at 0.
            vchain.append(
                f"trim=start={item.trim_start_sec:.3f}:"
                f"duration={item.clip_dur:.3f},setpts=PTS-STARTPTS"
            )
        if item.audio is not None:
            ratio = item.eff_dur / item.clip_dur
            if ratio > 1.0:
                vchain.append(f"setpts={ratio:.4f}*PTS")
            if ratio > TTS_STRETCH_WARN_RATIO:
                # A tts take much longer than its clip forces the video into
                # slow motion to keep the narration intact — flag it so the
                # operator re-records instead of shipping stretched footage.
                # Report the MANIFEST scene id (1-based), not the 0-based
                # plan index: ``scene_id`` falls back to index+1 for plans
                # built without it.
                sid = item.scene_id or (index + 1)
                warnings.warn(
                    f"scene {sid} narration stretches its clip to "
                    f"{ratio:.2f}x (>{TTS_STRETCH_WARN_RATIO:.2f}x); the video "
                    "will play in slow motion — re-record a shorter take "
                    "(studio tts --force) or trim narration_text.",
                    UserWarning,
                    stacklevel=2,
                )
        if tiktok_frame:
            # Cinema v7: the native 16:9 content scales EXACTLY to the
            # content box (zero crop, zero distortion — no aspect-ratio
            # guessing); the portrait pad rides AFTER the grade below.
            # adult_gon_vs_meruem v2 fix 5: a NON-16:9 clip used to be
            # STRETCHED to fill the box — fit-within + inner pad keeps the
            # source aspect ratio, letterboxing inside the content box
            # (black bars blend into the portrait canvas bars).
            content_h = _letterbox_inner_size(width, height)[1]
            vchain += [
                (
                    f"scale={width}:{content_h}:force_original_aspect_ratio=decrease:"
                    f"flags=lanczos,"
                    f"pad={width}:{content_h}:(ow-iw)/2:(oh-ih)/2:black"
                ),
                "setsar=1",
                f"fps={VIDEO_FPS}",
            ]
            # Impact FX ride on the content box itself; the portrait pad to
            # the full canvas happens AFTER the grade, so the bars stay still.
            vchain += _impact_video_fx(item, target_w=width, target_h=content_h)
        elif inner is not None:
            inner_w, inner_h = inner
            vchain += [
                (
                    f"scale={inner_w}:{inner_h}:force_original_aspect_ratio="
                    f"increase:flags=lanczos"
                ),
                f"crop={inner_w}:{inner_h}",
                "setsar=1",
                f"fps={VIDEO_FPS}",
            ]
            # Impact FX ride INSIDE the inner frame (before the bar pad), so
            # the micro-shake never moves the letterbox bars. setsar + fps run
            # FIRST (like the tiktok_frame and full-frame branches): the FX
            # crop always sees a fixed, evenly sampled inner frame.
            vchain += _impact_video_fx(item, target_w=inner_w, target_h=inner_h)
            vchain += [
                f"pad={width}:{height}:0:(oh-ih)/2:black",
            ]
        else:
            vchain += [
                (
                    f"scale={width}:{height}:force_original_aspect_ratio="
                    f"increase:flags=lanczos"
                ),
                f"crop={width}:{height}",
                "setsar=1",
                f"fps={VIDEO_FPS}",
            ]
            vchain += _impact_video_fx(item, target_w=width, target_h=height)
        if item.black_lead_sec > 0:
            # Black screen before the content: tpad AFTER fps so the padded
            # frames land on the output cadence exactly.
            vchain.append(
                f"tpad=start_duration={item.black_lead_sec:.3f}:color=black"
            )
        if item.fade_in_sec > 0:
            # Video-only dip from black: starts after the black lead (hard
            # cut from black when there is one), never touches eff_dur.
            vchain.append(
                f"fade=t=in:st={item.black_lead_sec:.3f}:d={item.fade_in_sec:.3f}"
            )
        filters.append(f"[{v_idx}:v]{','.join(vchain)}[v{index}]")
        content_start = offset + item.black_lead_sec
        if item.native_av and not _has_audio_stream(item.clip):
            # A native clip WITHOUT an audio stream (corrupt render / failed
            # demux) would abort the whole filtergraph on the missing
            # [idx:a] pad: warn and substitute stereo silence for the full
            # scene window instead (the rest of the reel still assembles).
            # The silence rides the L-cut shared timeline like every native
            # track: delayed to the scene's content start. Report the
            # MANIFEST scene id (1-based), not the 0-based plan index.
            sid = item.scene_id or (index + 1)
            warnings.warn(
                f"scene {sid}: the h3_native clip has no audio stream "
                f"({item.clip.name}); substituting silence for this scene "
                "(re-render the clip: studio render --stage clips --scene "
                f"{sid} --force)",
                UserWarning,
                stacklevel=2,
            )
            filters.append(
                f"anullsrc=r={AUDIO_SAMPLE_RATE}:cl=stereo,"
                f"atrim=duration={item.eff_dur:.3f},"
                f"adelay={max(0, round(content_start * 1000))}:all=1,"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo[n{index}]"
            )
        elif item.native_av:
            # L-cut native A/V: the clip's OWN audio stream is the scene sound
            # (dialogue + foley + ambience), kept in stereo end to end. No
            # separate input is added — the clip input [v_idx] carries it.
            # The track rides at NATIVE_AV_FOLEY_VOLUME (unity: never ducked
            # or muted — it IS the mix's lead). Instead of being serialized by
            # the concat, it is delayed to its content start on the SHARED
            # timeline and may BLEED past the video cut (audio_bleed_sec,
            # capped by the audio actually left on the clip) into the next
            # scene's window — an L-cut. Micro fades (30 ms in, >=40 ms out)
            # keep every scene boundary click-free; the last scene never
            # bleeds (there is no next scene to bleed into).
            raw_clip_dur = (
                item.raw_clip_dur if item.raw_clip_dur > 0 else item.clip_dur
            )
            bleed = (
                0.0
                if index == count - 1
                else min(
                    item.audio_bleed_sec,
                    max(0.0, raw_clip_dur - (item.trim_start_sec + item.eff_dur)),
                )
            )
            audio_chain = [
                f"aresample={AUDIO_SAMPLE_RATE}",
                (
                    f"atrim=start={item.trim_start_sec:.3f}:"
                    f"duration={item.eff_dur + bleed:.3f}"
                ),
                "asetpts=PTS-STARTPTS",
                f"volume={NATIVE_AV_FOLEY_VOLUME}",
            ]
            if index > 0:
                audio_chain.append("afade=t=in:st=0:d=0.03")
            if bleed > 0 or index < count - 1:
                fade_dur = max(0.04, bleed)
                fade_st = max(0.0, item.eff_dur + bleed - fade_dur)
                audio_chain.append(f"afade=t=out:st={fade_st:.3f}:d={fade_dur:.3f}")
            audio_chain.append(f"adelay={max(0, round(content_start * 1000))}:all=1")
            audio_chain.append(
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo[n{index}]"
            )
            filters.append(f"[{v_idx}:a]{','.join(audio_chain)}")
        elif item.audio is not None:
            inputs += ["-i", str(item.audio)]
            a_idx = idx
            idx += 1
            if item.black_lead_sec > 0:
                # Delay the voice to the content start, then pad the whole
                # black-lead + content window so concat sees a matching length.
                bl_ms = max(0, round(item.black_lead_sec * 1000))
                filters.append(
                    f"[{a_idx}:a]aresample={AUDIO_SAMPLE_RATE},"
                    f"adelay={bl_ms}:all=1,"
                    f"apad=whole_dur={item.eff_dur + item.black_lead_sec:.3f},"
                    f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[a{index}]"
                )
            else:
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
                f"atrim=duration={item.eff_dur + item.black_lead_sec:.3f},"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[a{index}]"
            )
        video_labels.append(f"[v{index}]")
        audio_labels.append(f"[a{index}]")
        offset += item.eff_dur + item.black_lead_sec
    if native_av_mode:
        # L-cut native assembly: the concat joins VIDEO ONLY — every scene's
        # audio label ([n{i}] native track / silent substitute, [a{i}] for any
        # fallback scene) is summed on the SHARED timeline with amix, so a
        # scene's audio can bleed across its own video cut (L-cut) without
        # desyncing anything downstream. duration=longest + the final
        # atrim/apad pin the mix to exactly the reel duration.
        video_segments = "".join(video_labels)
        filters.append(f"{video_segments}concat=n={count}:v=1:a=0[cv]")
        mixed = "".join(
            f"[n{i}]" if item.native_av else f"[a{i}]"
            for i, item in enumerate(plan)
        )
        filters.append(
            f"{mixed}amix=inputs={count}:duration=longest:normalize=0,"
            f"atrim=duration={total:.3f},apad=whole_dur={total:.3f},"
            f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=stereo[ca]"
        )
    else:
        segments = "".join(
            f"{video}{audio}" for video, audio in zip(video_labels, audio_labels, strict=True)
        )
        filters.append(f"{segments}concat=n={count}:v=1:a=1[cv][ca]")
    # Cumulative black windows: the music bed is muted over every black lead
    # so the score never breathes over pure black screen.
    black_windows: list[tuple[float, float]] = []
    cum = 0.0
    for item in plan:
        if item.black_lead_sec > 0:
            black_windows.append((cum, cum + item.black_lead_sec))
        cum += item.eff_dur + item.black_lead_sec
    # Clean-audio assembly (S4): no bed requested (--no-music), or an h3_native
    # reel with no bed resolved — the native audio IS the mix, so the drone/rain
    # fallback would only mask it. [ca] goes straight to loudnorm instead.
    clean_audio = no_music or (native_av_mode and music is None)
    if not clean_audio:
        idx = _append_music_branch(
            inputs, filters, idx, total, music,
            black_windows=black_windows, music_volume=music_volume,
            music_start_sec=music_start_sec,
            scene_music_windows=scene_music_windows,
        )
    if clean_audio:
        filters.append(
            _final_mix_loudnorm("[ca]", native_audio_deharsh=native_audio_deharsh)
        )
    elif native_av_mode:
        # H3 native A/V mode WITH a real music bed: the native track is the
        # mix's lead (unity gain, never ducked or muted — it IS the dialogue
        # H3 rendered), and the score gets ONE gentle sidechain stage under
        # it (threshold 0.06, ratio 3.5): soft ducking that keeps the bed
        # breathing without crushing the dialogue it is meant to protect.
        filters.append("[ca]asplit=2[ca_sc][ca_mix]")
        filters.append(
            "[msc][ca_sc]sidechaincompress="
            "threshold=0.06:ratio=3.5:attack=15:release=280[msc_ducked]"
        )
        filters.append(
            "[ca_mix][msc_ducked]amix=inputs=2:duration=first:normalize=0[mixed]"
        )
        filters.append(_final_mix_loudnorm("[mixed]", native_audio_deharsh=native_audio_deharsh))
    else:
        # Cinema v6: soft vocal-band carve on the music bed — the score keeps
        # its body while the narration sits in a clean pocket at 2.8 kHz.
        filters.append("[msc]equalizer=f=2800:t=q:w=1.5:g=-3.0[msc_eq]")
        # Bloque 6/7: per-clip MMAudio foley owns the sound design whenever at
        # least one foley track exists on disk; _sfx_events then returns no
        # synthetic hits at all (no whooshes, no impacts).
        idx, foley_label = _append_foley_branch(inputs, filters, idx, plan, total)
        idx, sfx_label = _append_sfx_branch(inputs, filters, idx, plan, settings, total)
        # Bloque 6: subtle voice clarity (rumble cut + presence lift) applied once
        # to the concatenated voice track, before it feeds ducking detection.
        filters.append(f"[ca]{VOICE_CLARITY_FILTERS}[ca_eq]")
        # The cleaned voice feeds the sidechain detectors and the final mix, so it
        # must be split: ffmpeg aborts on a label consumed twice. With a foley
        # bed there are THREE consumers (music trigger, a DEDICATED foley
        # trigger, the final mix); without one the split stays two-way.
        if foley_label is not None:
            filters.append("[ca_eq]asplit=3[ca_sc][ca_foley_sc][ca_mix]")
        else:
            filters.append("[ca_eq]asplit=2[ca_sc][ca_mix]")
        # Cinema v6 — three isolated layers. sidechaincompress input order is
        # load-bearing: it keeps and outputs the FIRST stream and discards the
        # SECOND (the trigger), so the bed must always come first — reversed,
        # the bed is dropped entirely.
        if foley_label is not None:
            # (1) Hard anti-whisper duck on the foley bed: under the voice the
            # foley stays a texture, never a second vocal track (ratio 8).
            filters.append(
                f"[{foley_label}][ca_foley_sc]sidechaincompress="
                "threshold=0.05:ratio=8:attack=12:release=220[foley_ducked]"
            )
            # (2) The ducked foley feeds BOTH the final mix and the music's
            # second trigger — a label consumed twice aborts ffmpeg.
            filters.append("[foley_ducked]asplit=2[foley_sc][foley_mix]")
            # (3) Music stage 1: the score ducks under the voice ...
            filters.append(
                "[msc_eq][ca_sc]sidechaincompress="
                "threshold=0.05:ratio=5.5:attack=20:release=320[msc_vduck]"
            )
            # ... stage 2: and gently under the strong SFX peaks (ratio 2.8),
            # so every slash/roar sounds isolated and crisp instead of fighting
            # the bed.
            filters.append(
                "[msc_vduck][foley_sc]sidechaincompress="
                "threshold=0.14:ratio=2.8:attack=15:release=260[ducked]"
            )
        else:
            # No foley: the single voice duck is unchanged (bed first, voice as
            # the discarded trigger).
            filters.append(
                "[msc_eq][ca_sc]sidechaincompress="
                "threshold=0.05:ratio=5.5:attack=20:release=320[ducked]"
            )
        # Three-layer clean mix (Bloque 6): voice [ca_mix] over the twice-ducked
        # bed [ducked], plus the DUCKED foley copy [foley_mix] — or the
        # synthetic SFX bed when there is no foley (the two are mutually
        # exclusive: _sfx_events returns no synthetic hits whenever a foley
        # track exists, Bloque 7).
        mix_labels = ["[ca_mix]", "[ducked]"]
        if foley_label is not None:
            mix_labels.append("[foley_mix]")
        if sfx_label is not None:
            # SFX ride on top of the ducked bed (Bloque 4); loudnorm still targets
            # -14 LUFS on the final mix, so nothing clips or exceeds the budget.
            mix_labels.append(f"[{sfx_label}]")
        mixed = "".join(mix_labels)
        filters.append(
            f"{mixed}amix=inputs={len(mix_labels)}:duration=first:normalize=0[mixed]"
        )
        filters.append(_final_mix_loudnorm("[mixed]", native_audio_deharsh=native_audio_deharsh))
    video_out = "[cv]"
    # Cinematic look, before the subtitle burn so grain and vignette never
    # touch the text. A preset REPLACES the Bloque 6 grade (never stacks: two
    # contrast curves in series crushed the shadows to black in the
    # levi_vs_beast_v4 audit); "none" + cinema_grade=True keeps the Bloque 6
    # grade alone, and cinema_grade=False + "none" is the plain path.
    preset_filters = GRADE_PRESETS.get(grade_preset, "")
    if preset_filters:
        grade_filters = preset_filters
    else:
        grade_filters = CINEMA_GRADE_FILTERS if cinema_grade else ""
    if grade_filters:
        filters.append(f"[cv]{grade_filters}[cgrade]")
        video_out = "[cgrade]"
    # Black-lead guard (Cinema v7 root cause): the cinema grade's
    # noise=alls=2 grain paints over every tpad black-lead frame, so the
    # "pure black" lead-in came out as a dark noisy static field instead of
    # black. Repaint pure black over every black window AFTER the grade and
    # BEFORE the tiktok pad / subtitle burn — the grain re-appears right
    # where the graded picture starts. The drawbox rides ON the graded
    # stream (labeled, never a standalone chain: filter_complex rejects an
    # unlabeled input pad when every input stream is already consumed).
    for i, (black_start, black_end) in enumerate(black_windows):
        out_label = "[cblack]" if i == len(black_windows) - 1 else f"[cblack{i}]"
        filters.append(
            f"{video_out}drawbox=x=0:y=0:w=iw:h=ih:color=black@1:t=fill:"
            f"enable='between(t,{black_start:.3f},{black_end:.3f})'{out_label}"
        )
        video_out = out_label
    if tiktok_frame:
        # Cinema v7: the portrait pad rides AFTER the grade so the bars stay
        # pure black (the grade's grain and vignette never touch them).
        filters.append(
            f"{video_out}pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black[vtik]"
        )
        video_out = "[vtik]"
    captions = project_dir / CAPTIONS_SUBDIR / CAPTIONS_FILENAME
    if burn_subtitles and captions.is_file():
        filters.append(f"{video_out}ass={_escape_filter_path(captions)}[vout]")
        video_out = "[vout]"
    return inputs, ";".join(filters), video_out


def _append_foley_branch(
    inputs: list[str], filters: list[str], idx: int, plan: list[_ScenePlan], total: float
) -> tuple[int, str | None]:
    """Add the MMAudio foley inputs/branch; returns ``(next_idx, foleybed|None)``.

    Each scene's foley is volume-trimmed to ``FOLEY_VOLUME``, limited to the
    scene's effective duration and delayed to the scene's CONTENT start (after
    any black lead), then summed into one ``[foleybed]`` stream that is
    spectrally shaped before the mix (wideband cinema chain:
    ``highpass=f=50,lowpass=f=10000`` keeps the sub-graves of impacts/roars
    and the metallic edge of blades/ODM gas, a soft ``equalizer`` notch at
    2.5 kHz opens the vocal band for the narration, and ``alimiter`` at
    0.88 stops it saturating the mix — the old 120-4500 Hz muzzle drowned
    the sword cuts, Cinema v6).
    Scenes without foley contribute silence, so the bed length always matches
    the reel. Returns ``None`` when no scene has a foley track on disk.
    """
    labels: list[str] = []
    offset = 0.0
    for index, item in enumerate(plan):
        if item.foley is not None:
            inputs += ["-i", str(item.foley)]
            # Each foley input consumes the NEXT ffmpeg input slot: without
            # this increment every scene's filter referenced the SAME
            # [idx:a] (scene 1's foley replayed for the whole reel, foleys
            # 2..N silently dropped from the mix).
            foley_idx = idx
            idx += 1
            content_start = offset + item.black_lead_sec
            delay_ms = max(0, round(content_start * 1000))
            label = f"foley{len(labels)}"
            filters.append(
                f"[{foley_idx}:a]aresample={AUDIO_SAMPLE_RATE},"
                f"atrim=duration={item.eff_dur:.3f},asetpts=PTS-STARTPTS,"
                f"volume={FOLEY_VOLUME},adelay={delay_ms}:all=1,"
                f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[{label}]"
            )
            labels.append(label)
        offset += item.eff_dur + item.black_lead_sec
    if not labels:
        return idx, None
    mixed = "".join(f"[{label}]" for label in labels)
    filters.append(
        f"{mixed}amix=inputs={len(labels)}:duration=longest:normalize=0,"
        f"atrim=duration={total:.3f},"
        f"highpass=f=50,lowpass=f=10000,"
        f"equalizer=f=2500:t=q:w=1.2:g=-2.0,alimiter=limit=0.88,"
        f"aformat=sample_rates={AUDIO_SAMPLE_RATE}:channel_layouts=mono[foleybed]"
    )
    return idx, "foleybed"


def _music_bed_fades(
    total: float,
    black_windows: list[tuple[float, float]],
    *,
    include_fade_in: bool = True,
) -> str:
    """Unconditional bed fades + per-black-lead mute windows, comma-terminated.

    The 0.35 s fade-in and 1.2 s fade-out bookend the reel; ``volume=0``
    windows silence the bed over every cumulative black lead so the score
    never breathes over pure black screen. ``include_fade_in=False`` drops
    the head fade — a DELAYED bed already faded itself in before ``adelay``,
    and a second ``afade=t=in`` would re-darken it mid-reel. The caller
    appends ``volume={MUSIC_VOLUME}[msc]`` right after this string, keeping
    the gain adjacent to the label (existing substring assertions depend on
    it).
    """
    parts: list[str] = []
    if include_fade_in:
        parts.append("afade=t=in:st=0:d=0.35")
    parts.append(f"afade=t=out:st={max(0.0, total - 1.2):.3f}:d=1.2")
    parts += [
        f"volume=0:enable='between(t,{start:.3f},{end:.3f})'"
        for start, end in black_windows
    ]
    return ",".join(parts) + ","


def _append_music_branch(
    inputs: list[str],
    filters: list[str],
    idx: int,
    total: float,
    music: Path | None,
    *,
    black_windows: list[tuple[float, float]] | None = None,
    music_volume: float | None = None,
    music_start_sec: float = 0.0,
    scene_music_windows: list[tuple[float, float, float]] | None = None,
) -> int:
    """Add the music input(s) and the ``[msc]`` label; returns the next input index.

    ``black_windows`` (cumulative ``(start, end)`` spans of black lead) mute
    the bed with ``volume=0`` enable-windows so the score stays silent during
    dip-to-black transitions. The fades and windows sit BETWEEN the trim and
    the ``volume={gain}[msc]`` gain, which always stays last. ``music_volume``
    overrides the default :data:`MUSIC_VOLUME` bed gain (e.g. the quieter
    trailer score); ``None`` keeps the cinematic default.

    Reactive score: ``music_start_sec`` delays the bed from the reel head
    (only the ``total - music_start_sec`` tail of the bed is used, faded in
    over 0.35 s and padded back to the full duration). ``scene_music_windows``
    ``(start, end, gain)`` spans apply a RELATIVE gain window
    (``scene_gain / base_gain``) over the bed inside each act, before the
    final ``volume={gain}[msc]`` — scenes without a window keep the base gain.
    """
    windows = black_windows or []
    scenes = scene_music_windows or []
    gain = MUSIC_VOLUME if music_volume is None else music_volume
    # Relative per-act windows: the final bed gain stays LAST (existing
    # substring assertions pin ``volume={gain}[msc]`` adjacent to the label),
    # so each window only scales it inside its span. A muted bed (gain 0)
    # skips the windows entirely — there is nothing left to scale.
    scene_windows = (
        ""
        if gain <= 0
        else "".join(
            f"volume={scene_gain / gain:.4f}:"
            f"enable='between(t,{start:.3f},{end:.3f})',"
            for start, end, scene_gain in scenes
        )
    )
    if music is not None:
        inputs += ["-stream_loop", "-1", "-i", str(music)]
        if music_start_sec > 0:
            # Delayed start: keep only the tail of the bed, fade it in at its
            # own start, then delay + pad it back to the full reel duration.
            # The trailing atrim HARD-CAPS the stream: when music_start_sec
            # reaches past the reel, the delayed stub would otherwise push
            # [mixout] beyond the video.
            bed_dur = max(0.1, total - music_start_sec)
            delay_ms = max(0, round(music_start_sec * 1000))
            head = (
                f"[{idx}:a]atrim=duration={bed_dur:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d=0.35,adelay={delay_ms}:all=1,"
                f"apad=whole_dur={total:.3f},"
                f"atrim=duration={total:.3f}"
            )
        else:
            head = f"[{idx}:a]atrim=duration={total:.3f},asetpts=PTS-STARTPTS"
        bed_fades = _music_bed_fades(
            total, windows, include_fade_in=(music_start_sec <= 0)
        )
        filters.append(f"{head},{bed_fades}{scene_windows}volume={gain}[msc]")
        return idx + 1
    # FFmpeg fallback bed: 55 Hz sub-bass drone + filtered rain noise (S7).
    bed_dur = max(0.1, total - music_start_sec) if music_start_sec > 0 else total
    delay_ms = max(0, round(music_start_sec * 1000)) if music_start_sec > 0 else 0
    inputs += [
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=55:sample_rate={AUDIO_SAMPLE_RATE}:duration={bed_dur:.3f}",
    ]
    drone = idx
    idx += 1
    inputs += [
        "-f",
        "lavfi",
        "-i",
        f"anoisesrc=color=pink:sample_rate={AUDIO_SAMPLE_RATE}:duration={bed_dur:.3f}",
    ]
    rain = idx
    idx += 1
    filters.append(f"[{rain}]highpass=f=400,lowpass=f=4000[noiser]")
    if music_start_sec > 0:
        # Same hard cap as the real-bed path above; the head afade already
        # faded the mix in, so the shared fades skip their own fade-in.
        filters.append(
            f"[{drone}][noiser]amix=inputs=2:duration=longest:normalize=0,"
            f"afade=t=in:st=0:d=0.35,adelay={delay_ms}:all=1,"
            f"apad=whole_dur={total:.3f},"
            f"atrim=duration={total:.3f},"
            f"{_music_bed_fades(total, windows, include_fade_in=False)}"
            f"{scene_windows}"
            f"volume={gain}[msc]"
        )
    else:
        filters.append(
            f"[{drone}][noiser]amix=inputs=2:duration=longest:normalize=0,"
            f"{_music_bed_fades(total, windows)}"
            f"{scene_windows}"
            f"volume={gain}[msc]"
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
        # Hits reference the CONTENT start: with a black lead the cut lands
        # after the black, so the whoosh sweeps into the visible scene.
        content_start = offset + item.black_lead_sec
        if index > 0 and index % 2 == 1:
            events.append(("whoosh", max(0.0, content_start - CUT_WHOOSH_LEAD)))
        if item.impact:
            events.append(("impact", content_start))
        offset += item.eff_dur + item.black_lead_sec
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