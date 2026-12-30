"""Word-level karaoke subtitles with faster-whisper (Bloque 3).

Transcribes every narrated scene with word timestamps and writes
``04_subtitles/captions.ass``: a hook overlay for the first 2.8 seconds plus
2-4 word caption blocks with per-word karaoke highlight. Scenes with an
explicit ``subtitle_text`` (Japanese narration subtitled in English) keep the
whisper pass only to detect the real speech window and spread the subtitle
text inside it. Scene offsets reuse the shared effective-duration rule from
:mod:`studio.assemble`, so the subtitles stay frame-accurate against the
assembled video.

``dialogue_engine="h3_native"`` projects have no TTS narration wav: the H3
clip's OWN audio track is the sound design (dialogue + foley + ambience).
Whisper therefore runs on the native track instead — the foley extraction
already on disk when present, otherwise the clip's audio demuxed to a temp
mono 16 kHz wav — so the karaoke/cinema windows follow what the model
actually spoke. Fully-silent native blocks get no subtitles at all.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from torchaudio.functional import resample

from studio.assemble import plan_scenes
from studio.comfy import load_manifest
from studio.config import Settings, get_settings
from studio.schemas import ProjectManifest, Scene

SUBTITLES_SUBDIR = "04_subtitles"

#: Valid ``manifest.subtitle_style`` / ``render_subtitles(style=...)`` values.
#: Validated here (not by the schema) so old manifests keep loading.
SUBTITLE_STYLES = ("karaoke", "cinema", "none")
CAPTIONS_FILENAME = "captions.ass"
#: The hook overlay owns the first seconds of the reel (S6).
HOOK_DURATION = 2.8
#: Caption blocks hold between 2 and 4 words (S6).
MIN_BLOCK_WORDS = 3
MAX_BLOCK_WORDS = 4
#: A gap longer than this between words closes the current block early.
PAUSE_GAP = 0.35
#: Minimum readable span (seconds) for a subtitle_text window: short shouts
#: like "¡Pitou!" must not flash by in a fraction of a second (v6 lesson).
MIN_SUBTITLE_SPAN = 1.4
#: Minimum on-screen duration (seconds) for any caption block (v6 lesson).
MIN_BLOCK_DURATION = 1.2
#: faster-whisper consumes 16 kHz mono float32 waveforms directly.
WHISPER_SAMPLE_RATE = 16000
SCRIPT_INFO = """[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: {play_res_x}
PlayResY: {play_res_y}
WrapStyle: 0
"""
STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
    "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
    "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
)
EVENT_FORMAT = (
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
)


@dataclass(frozen=True)
class _AssLayout:
    """ASS canvas and safe-zone geometry for one aspect ratio (Bloque 6)."""

    play_res_x: int
    play_res_y: int
    hook_fontsize: int
    hook_margin_v: int
    captions_fontsize: int
    captions_margin_v: int


#: Vertical 9:16 reels: hook under the top safe zone, karaoke captions low.
_PORTRAIT_LAYOUT = _AssLayout(
    play_res_x=1080,
    play_res_y=1920,
    hook_fontsize=64,
    hook_margin_v=210,
    captions_fontsize=76,
    captions_margin_v=480,
)
#: Widescreen 16:9 reels (Bloque 6): smaller captions, tighter margins.
_LANDSCAPE_LAYOUT = _AssLayout(
    play_res_x=1920,
    play_res_y=1080,
    hook_fontsize=64,
    hook_margin_v=90,
    captions_fontsize=58,
    captions_margin_v=80,
)


def _ass_layout(manifest: ProjectManifest) -> _AssLayout:
    if manifest.tiktok_frame:
        # Cinema v7: the ASS canvas is ALWAYS the padded portrait output
        # (1080x1920) — the 16:9 content box is centered inside it, so the
        # subtitle geometry keys on the portrait layout regardless of the
        # manifest's native aspect ratio.
        return _PORTRAIT_LAYOUT
    return _LANDSCAPE_LAYOUT if manifest.aspect_ratio == "16:9" else _PORTRAIT_LAYOUT


def render_subtitles(
    project_dir: Path,
    *,
    settings: Settings | None = None,
    style: str | None = None,
) -> Path:
    """Write ``04_subtitles/captions.ass`` and return its path.

    ``style`` overrides ``manifest.subtitle_style``: ``"karaoke"`` (the
    default — word-level whisper highlight), ``"cinema"`` (one static line
    per scene, NO karaoke, no hook) or ``"none"`` (delete a stale captions.ass
    and write nothing). Whisper runs on the configured device with int8
    quantization; scenes without narration contribute no dialogue but still
    advance the timeline offset by their effective duration PLUS any black
    lead, so the offsets stay frame-accurate against the assembled video.

    ``dialogue_engine="h3_native"`` projects whisper the clip's NATIVE audio
    track (the foley extraction on disk, or the clip's audio demuxed to a temp
    mono 16 kHz wav) instead of a TTS narration: the karaoke/cinema windows
    follow the real speech H3 generated, and fully-silent native blocks get
    no subtitles. The cinema style only loads the whisper model when a native
    block exists — tts-only manifests keep the never-load-whisper contract.
    """
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    chosen = manifest.subtitle_style if style is None else style
    if chosen not in SUBTITLE_STYLES:
        msg = (
            f"unknown subtitle_style '{chosen}' "
            f"(available: {', '.join(SUBTITLE_STYLES)})"
        )
        raise ValueError(msg)
    captions = project_dir / SUBTITLES_SUBDIR / CAPTIONS_FILENAME
    if chosen == "none":
        captions.unlink(missing_ok=True)
        return captions
    plan = plan_scenes(manifest, project_dir)
    events: list[str] = []
    if chosen == "cinema":
        # Static cinema subtitles: one line per scene spanning its content
        # window (black lead excluded). h3_native blocks whisper their native
        # audio track first, so the line follows the real speech window and
        # fully-silent blocks get none; the whisper model is loaded lazily and
        # ONLY when a native block exists (tts-only manifests never load it).
        native_model: WhisperModel | None = None
        offset = 0.0
        for scene, item in zip(manifest.scenes, plan, strict=True):
            text = (scene.subtitle_text or scene.narration_text).strip()
            content_start = offset + item.black_lead_sec
            content_end = content_start + item.eff_dur
            start, end = content_start, content_end
            silent = False
            if item.native_av:
                resolved = _resolve_native_audio(
                    project_dir, scene, item.clip,
                    item.trim_start_sec, item.eff_dur,
                )
                if resolved is not None:
                    wav, temporary = resolved
                    try:
                        if native_model is None:
                            native_model = WhisperModel(
                                settings.whisper_model,
                                device=settings.whisper_device,
                                compute_type="int8",
                            )
                        words = _transcribe_words(native_model, wav, manifest.language)
                    finally:
                        if temporary:
                            wav.unlink(missing_ok=True)
                    if words:
                        start = max(content_start, content_start + words[0][0])
                        end = min(content_end, content_start + words[-1][1])
                        if end - start < MIN_SUBTITLE_SPAN:
                            end = min(content_end, start + MIN_SUBTITLE_SPAN)
                    else:
                        # Fully-silent native block: no subtitles (S3).
                        silent = True
                # resolved is None: the clip carries no audio track — fail
                # soft to the whole-content-window line (pre-native behavior).
            if text and not silent:
                events.append(
                    f"Dialogue: 0,{_fmt_time(start)},"
                    f"{_fmt_time(end)},Captions,,0,0,0,,"
                    f"{text}"
                )
            offset += item.eff_dur + item.black_lead_sec
        captions.parent.mkdir(parents=True, exist_ok=True)
        captions.write_text(
            _render_ass(
                manifest,
                settings.subtitle_font,
                events,
                show_hook=False,
                cinema_style=True,
            ),
            encoding="utf-8",
        )
        return captions
    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type="int8",
    )
    offset = 0.0
    for scene, item in zip(manifest.scenes, plan, strict=True):
        content_start = offset + item.black_lead_sec
        if item.audio is not None:
            words = _scene_words(
                model, scene, item.audio, manifest.language, eff_dur=item.eff_dur
            )
            events.extend(
                _scene_events(
                    words, content_start, scene_end=content_start + item.eff_dur
                )
            )
        elif item.native_av:
            # h3_native: whisper the clip's NATIVE audio (S3) — the foley
            # extraction on disk when present, otherwise the clip's audio
            # demuxed to a temp mono 16 kHz wav. Fully-silent blocks (or a
            # clip with no audio track at all) get no subtitles.
            resolved = _resolve_native_audio(
                project_dir, scene, item.clip,
                item.trim_start_sec, item.eff_dur,
            )
            if resolved is not None:
                wav, temporary = resolved
                try:
                    words = _native_scene_words(
                        model, scene, wav, manifest.language, eff_dur=item.eff_dur
                    )
                finally:
                    if temporary:
                        wav.unlink(missing_ok=True)
                events.extend(
                    _scene_events(
                        words, content_start, scene_end=content_start + item.eff_dur
                    )
                )
        offset += item.eff_dur + item.black_lead_sec
    captions.parent.mkdir(parents=True, exist_ok=True)
    captions.write_text(
        _render_ass(
            manifest, settings.subtitle_font, events, show_hook=manifest.show_hook
        ),
        encoding="utf-8",
    )
    return captions


def _load_audio_16k_mono(wav: Path) -> np.ndarray:
    """Decode a narration wav into mono 16 kHz float32 samples.

    faster-whisper's built-in decoder runs through PyAV, which raises
    ``TypeError`` on ``av.open(..., metadata_errors=...)`` with the installed
    PyAV build. Decoding with soundfile and resampling with torchaudio avoids
    that path entirely: the model receives a ready ``np.ndarray``.
    """
    audio, sample_rate = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != WHISPER_SAMPLE_RATE:
        mono = np.asarray(resample(torch.from_numpy(mono), sample_rate, WHISPER_SAMPLE_RATE))
    return mono


def _transcribe_words(model: WhisperModel, wav: Path, language: str) -> list[tuple[float, float, str]]:
    """Word timestamps (start, end, text) for one scene's narration wav."""
    segments, _info = model.transcribe(
        _load_audio_16k_mono(wav), word_timestamps=True, language=language
    )
    words: list[tuple[float, float, str]] = []
    for segment in segments:
        for word in segment.words or []:
            text = word.word.strip()
            if text:
                words.append((float(word.start), float(word.end), text))
    return words


def _resolve_native_audio(
    project_dir: Path,
    scene: Scene,
    clip: Path,
    trim_start_sec: float = 0.0,
    eff_dur: float | None = None,
) -> tuple[Path, bool] | None:
    """Resolve the audio source for an h3_native scene block (S3).

    Priority: the foley track already on disk (the native audio H3 rendered
    with the clip, demuxed at render time — ``scene.foley_path``) -> the
    clip's own audio track demuxed to a TEMP mono 16 kHz wav for whisper.
    Returns ``(path, is_temporary)`` or ``None`` when the clip carries no
    decodable audio track at all (fail-soft: the caller skips the block's
    subtitles instead of crashing). The temporary wav MUST be unlinked by
    the caller once transcribed.

    Assembly trims: when the scene trims its clip (``trim_start_sec`` head
    and/or ``trim_end_sec`` tail), whisper must hear EXACTLY what the reel
    plays — the source (foley track included, never skipped) is cut to the
    audible window with OUTPUT-side ``-ss``/``-t`` (placed AFTER ``-i``:
    output seeking decodes from the head, so the cut is sample-exact instead
    of keyframe-snapped) into a temporary wav, keeping the karaoke window
    aligned with the trimmed audio instead of the dead head/tail frames.
    """
    source: Path = clip
    if scene.foley_path is not None:
        foley = project_dir / scene.foley_path
        if foley.is_file():
            if trim_start_sec <= 0 and scene.trim_end_sec <= 0:
                return foley, False
            # A trimmed scene cuts the foley track too: whisper aligns with
            # the audible window, not the dead head or tail.
            source = foley
    fd, name = tempfile.mkstemp(prefix="studio_native_audio_", suffix=".wav")
    os.close(fd)
    tmp = Path(name)
    # -ss/-t ride AFTER -i (output side): ffmpeg decodes the whole source and
    # discards everything outside the audible window — sample-exact for any
    # codec, never snapped to keyframes the way an input-side -ss can be.
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(source)]
    if trim_start_sec > 0:
        cmd += ["-ss", f"{trim_start_sec:.3f}"]
    if eff_dur is not None:
        cmd += ["-t", f"{eff_dur:.3f}"]
    cmd += [
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(WHISPER_SAMPLE_RATE),
        str(tmp),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        return None
    return tmp, True


def _native_scene_words(
    model: WhisperModel,
    scene: Scene,
    wav: Path,
    language: str,
    eff_dur: float | None = None,
) -> list[tuple[float, float, str]]:
    """Karaoke words for an h3_native scene over its REAL audio track (S3).

    Whisper transcribes the native H3 audio — the ground truth of what the
    clip actually speaks. Scenes carrying an explicit ``subtitle_text`` keep
    whisper ONLY to detect the real speech window and spread the subtitle
    text inside it (same contract as the tts path, minus the silent-window
    fallback). A block with no detected speech is fully silent: it gets no
    subtitles at all.
    """
    words = _transcribe_words(model, wav, language)
    if scene.subtitle_text and scene.subtitle_text.strip():
        if not words:
            return []
        start, end = words[0][0], words[-1][1]
        if end - start < MIN_SUBTITLE_SPAN:
            tokens = scene.subtitle_text.split()
            start, end = _expand_subtitle_window(start, end, len(tokens), eff_dur)
        return _distributed_words(scene.subtitle_text, start, end)
    return words


def _scene_words(
    model: WhisperModel,
    scene: Scene,
    wav: Path,
    language: str,
    eff_dur: float | None = None,
) -> list[tuple[float, float, str]]:
    """Words to karaoke for one scene's subtitle events.

    Scenes carrying an explicit ``subtitle_text`` (e.g. English subtitles over
    Japanese narration) use whisper ONLY to detect the real speech window; the
    subtitle text is then spread uniformly inside that window. A window shorter
    than ``MIN_SUBTITLE_SPAN`` (a shout like "¡Pitou!") expands to a readable
    span, clamped by ``eff_dur`` when given (v6 lesson). Every other scene
    keeps the whisper word-by-word transcript exactly as before.
    """
    if scene.subtitle_text and scene.subtitle_text.strip():
        start, end = _speech_window(model, wav, language)
        if end - start < MIN_SUBTITLE_SPAN:
            tokens = scene.subtitle_text.split()
            start, end = _expand_subtitle_window(start, end, len(tokens), eff_dur)
        return _distributed_words(scene.subtitle_text, start, end)
    return _transcribe_words(model, wav, language)


def _expand_subtitle_window(
    start: float,
    end: float,
    n_tokens: int,
    eff_dur: float | None,
) -> tuple[float, float]:
    """Grow a short ``subtitle_text`` window to a readable span (v6 lesson).

    The expanded end is ``start + max(MIN_SUBTITLE_SPAN, 0.32 * n_tokens)``.
    When ``eff_dur`` is given the window is clamped to the scene bound
    (``eff_dur - 0.1``); when the expanded end does not fit, the start slides
    back to ``0.0`` so the subtitle gets the whole scene instead of a
    sub-second flash. ``eff_dur=None`` keeps the old unclamped behaviour.
    """
    span = max(MIN_SUBTITLE_SPAN, 0.32 * n_tokens)
    target_end = start + span
    if eff_dur is None:
        return start, max(end, target_end)
    upper = eff_dur - 0.1
    if target_end > upper:
        # Not enough scene time left after the detected start: slide the
        # subtitle back to the scene start.
        start = 0.0
        upper = max(0.1, eff_dur - 0.1)
        target_end = span
    return start, min(max(end, target_end), upper)


def _speech_window(model: WhisperModel, wav: Path, language: str) -> tuple[float, float]:
    """(start, end) of the real speech inside a narration wav.

    Whisper timestamps locate the window; when the model returns no tokens the
    whole clip minus small margins is used instead, so short or silent takes
    still get correctly timed subtitles.
    """
    words = _transcribe_words(model, wav, language)
    if not words:
        audio_dur = float(sf.info(str(wav)).duration)
        return 0.1, max(0.2, audio_dur - 0.1)
    return words[0][0], words[-1][1]


def _distributed_words(
    text: str, start: float, end: float
) -> list[tuple[float, float, str]]:
    """Spread ``text`` tokens uniformly across ``[start, end]``.

    The synthetic timings flow through the existing karaoke grouper, so blocks
    stay 2-4 words with orphan tails absorbed exactly like whisper words.
    """
    tokens = text.split()
    if not tokens:
        return []
    span = max(0.1, end - start)
    step = span / len(tokens)
    return [
        (start + index * step, start + (index + 1) * step, token)
        for index, token in enumerate(tokens)
    ]


def _block_words(
    words: list[tuple[float, float, str]],
) -> list[list[tuple[float, float, str]]]:
    """Group words into 2-4 word blocks, closing early on pauses (S6).

    A trailing lone word is absorbed into the previous block (R3 follow-up:
    no single-word karaoke blocks when the words can be grouped).
    """
    blocks: list[list[tuple[float, float, str]]] = []
    current: list[tuple[float, float, str]] = []
    for index, word in enumerate(words):
        current.append(word)
        if len(current) >= MIN_BLOCK_WORDS:
            at_max = len(current) >= MAX_BLOCK_WORDS
            pause = index + 1 < len(words) and words[index + 1][0] - word[1] > PAUSE_GAP
            if at_max or pause or index + 1 == len(words):
                blocks.append(current)
                current = []
    if current:
        blocks.append(current)
    return _absorb_orphan_tail(blocks)


def _absorb_orphan_tail(
    blocks: list[list[tuple[float, float, str]]],
) -> list[list[tuple[float, float, str]]]:
    """Fix ``R3-block-words-can-emit-single-word-blocks``.

    When the last block holds a single word, merge it into the previous block
    if that still fits ``MAX_BLOCK_WORDS``; otherwise rebalance the tail
    (4+1 -> 3+2) so no lonely 1-word karaoke block is ever emitted when the
    words can be grouped.
    """
    if len(blocks) >= 2 and len(blocks[-1]) == 1:
        prev = blocks[-2]
        if len(prev) < MAX_BLOCK_WORDS:
            blocks[-2] = [*prev, *blocks[-1]]
            blocks.pop()
        else:
            blocks[-2] = prev[:-1]
            blocks[-1] = [*prev[-1:], *blocks[-1]]
    return blocks


def _scene_events(
    words: list[tuple[float, float, str]],
    offset: float,
    scene_end: float | None = None,
) -> list[str]:
    """Karaoke Dialogue lines for one scene, shifted by the scene offset.

    When ``scene_end`` is given, blocks shorter than ``MIN_BLOCK_DURATION``
    extend toward the next block's start (or the scene end for the last one),
    never overlapping the next block: short shout captions stay readable
    instead of blinking out (v6 lesson). ``scene_end=None`` keeps the old
    exact word timings.
    """
    blocks = _block_words(words)
    events: list[str] = []
    for index, block in enumerate(blocks):
        start = offset + block[0][0]
        end = offset + block[-1][1]
        if scene_end is not None and end - start < MIN_BLOCK_DURATION:
            if index + 1 < len(blocks):
                next_start = offset + blocks[index + 1][0][0]
            else:
                next_start = scene_end
            end = max(end, min(next_start, scene_end))
        parts: list[str] = []
        for word_start, word_end, text in block:
            centis = max(1, round((word_end - word_start) * 100))
            parts.append(f"{{\\kf{centis}}}{text} ")
        events.append(
            f"Dialogue: 0,{_fmt_time(start)},{_fmt_time(end)},Captions,,0,0,0,,"
            f"{''.join(parts).rstrip()}"
        )
    return events


def _render_ass(
    manifest: ProjectManifest,
    font: str,
    events: list[str],
    *,
    show_hook: bool = True,
    cinema_style: bool = False,
) -> str:
    """Full ``captions.ass`` document: header, styles, hook and caption events.

    Canvas and safe-zone geometry follow the manifest's ``aspect_ratio``
    (Bloque 6): 1080x1920 for vertical reels, 1920x1080 for 16:9 widescreen.
    ``show_hook=False`` drops the hook overlay even when the text exists
    (``manifest.show_hook`` / cinema style). ``cinema_style=True`` swaps the
    karaoke Captions style for the elegant cinema look: static white text,
    smaller font, thin border and soft shadow; with the cinematic letterbox
    the lines sit inside the lower black bar, and on the Cinema v7
    ``tiktok_frame`` canvas they sit inside the lower bar of the padded
    1080x1920 portrait output.
    """
    layout = _ass_layout(manifest)
    if cinema_style:
        # Cinema: static white lower-thirds — no karaoke highlight, thin
        # border, soft shadow. On 9:16 the letterbox bars host the lines
        # (MarginV 480 sits inside the ~656 px lower black bar); without
        # letterbox they stay low over the frame; 16:9 keeps them tight;
        # tiktok_frame parks them in the lower bar of the padded canvas.
        if manifest.tiktok_frame:
            cap_size, cap_margin_v = 40, 520
        elif manifest.aspect_ratio == "16:9":
            cap_size, cap_margin_v = 38, 60
        elif manifest.letterbox:
            cap_size, cap_margin_v = 44, 480
        else:
            cap_size, cap_margin_v = 44, 160
        captions_style = (
            f"Style: Captions,{font},{cap_size},"
            "&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
            f"0,0,0,0,100,100,0,0,1,2,1,2,60,60,{cap_margin_v},1\n"
        )
    else:
        # Captions: yellow base with cyan active-word karaoke highlight, bold
        # with a thick border for Buzzy-AI impact (Bloque 4 + 6).
        captions_style = (
            f"Style: Captions,{font},{layout.captions_fontsize},"
            "&H0000FFFF,&H00FFFF00,&H00000000,&H80000000,"
            f"-1,0,0,0,100,100,0,0,1,4,0,2,60,60,{layout.captions_margin_v},1\n"
        )
    hook = ""
    if show_hook and manifest.hook_text_overlay.strip():
        hook = (
            f"Dialogue: 0,0:00:00.00,{_fmt_time(HOOK_DURATION)},Hook,,0,0,0,,"
            f"{{\\fad(200,200)}}{manifest.hook_text_overlay.strip()}\n"
        )
    return (
        SCRIPT_INFO.format(
            title=manifest.title,
            play_res_x=layout.play_res_x,
            play_res_y=layout.play_res_y,
        )
        + "\n[V4+ Styles]\n"
        + STYLE_FORMAT
        + "\n"
        # Hook: bold, thick black border, no shadow; MarginV keeps it above the
        # character's face/hair without covering the head (Bloque 4 + 6).
        + f"Style: Hook,{font},{layout.hook_fontsize},"
        "&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,4,0,8,60,60,{layout.hook_margin_v},1\n"
        + captions_style
        + "\n[Events]\n"
        + EVENT_FORMAT
        + "\n"
        + hook
        + "".join(f"{event}\n" for event in events)
    )


def _fmt_time(seconds: float) -> str:
    """ASS timestamp ``H:MM:SS.cc``."""
    hours = int(seconds // 3600)
    minutes = int(seconds % 3600 // 60)
    rest = seconds % 60
    return f"{hours}:{minutes:02d}:{rest:05.2f}"