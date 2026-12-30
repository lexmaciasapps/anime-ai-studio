"""Local narration synthesis with Qwen3-TTS (Bloque 3).

Renders ``03_audio/scene_0X.wav`` for every scene that has narration text, using
the manifest's ``voice_instruct`` voice-design prompt — or the scene's own
``voice_instruct`` when set (Bloque 7: distinct voices per character). Runs
fully local on the RTX 5090: Strata is unloaded from VRAM first
(``no_unload=True`` skips that step), the model always loads with SDPA
attention (flash_attention_2 is not installed in this environment), and the
manifest is saved after every scene so an interrupted run never loses completed
audio. Japanese narration (``manifest.language == "ja"``) is converted to its
phonetic hiragana reading right before synthesis (:func:`_to_japanese_phonetics`),
so the Director may write natural Japanese without risking kanji
mispronunciation. Every take is trimmed of excessive leading/trailing silence
(numpy amplitude detection, Bloque 5) and guarded against TTS runaway loops:
takes longer than ``max(7.0, scene.duration_sec * 3.0)`` seconds are retried up to
twice and, if still too long, accepted with a warning.
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from studio.comfy import load_manifest, persist_manifest, scene_asset_filename, select_scenes
from studio.config import Settings, get_settings
from studio.schemas import ProjectManifest, Scene
from studio.vram import free_comfyui, unload_strata

#: ``manifest.language`` -> Qwen3-TTS language name (S5).
LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "ja": "Japanese"}

AUDIO_SUBDIR = "03_audio"

#: Maximum silence kept at each end of a narration wav (Bloque 5 trim).
SILENCE_MARGIN_SEC = 0.15
#: Samples below ``peak * this fraction`` count as silence.
SILENCE_PEAK_FRACTION = 0.02
#: Anti-loop guard: a narration longer than ``max(min, duration_sec * factor)``
#: seconds is a Qwen3-TTS runaway (looping syllables, endless tails) — retry,
#: then accept with a warning if it persists.
LOOP_GUARD_MIN_SEC = 7.0
LOOP_GUARD_FACTOR = 3.0
LOOP_MAX_RETRIES = 2


def render_audio(
    project_dir: Path,
    *,
    settings: Settings | None = None,
    scene: int | None = None,
    force: bool = False,
    no_unload: bool = False,
) -> ProjectManifest:
    """Synthesize narration for the scenes that need it and save the manifest.

    Batch mode selects scenes whose ``audio_status`` is ``"pending"`` or
    ``"needs_redo"``; ``force=True`` re-renders every scene; ``scene=N`` renders
    exactly scene N regardless of status. Scenes with empty ``narration_text``
    are always skipped (pure SFX/visual scenes get silent audio at assembly).

    On CUDA devices the VRAM handshake runs before the model loads: Strata is
    unloaded (unless ``no_unload``) and ComfyUI memory is freed. After the last
    scene the model is released and ``torch.cuda.empty_cache()`` is called.
    """
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    candidates = select_scenes(
        manifest, status_field="audio_status", scene=scene, force=force
    )
    selected = [item for item in candidates if item.narration_text.strip()]
    if not selected:
        return manifest

    uses_cuda = settings.tts_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    language = LANGUAGE_NAMES[manifest.language]
    model = Qwen3TTSModel.from_pretrained(
        settings.tts_model,
        device_map=settings.tts_device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    try:
        for item in selected:
            _render_one(project_dir, manifest, item, language, model)
    finally:
        # gc.collect() FIRST: empty_cache() only frees blocks the allocator
        # already owns, so a live Python reference keeps the model's tensors
        # pinned and the VRAM never comes back; ipc_collect() releases stale
        # CUDA IPC handles when the installed torch exposes it.
        del model
        if uses_cuda:
            gc.collect()
            torch.cuda.empty_cache()
            ipc_collect = getattr(torch.cuda, "ipc_collect", None)
            if ipc_collect is not None:
                ipc_collect()
    return manifest


def _trim_silence(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Cut leading/trailing silence, keeping a small pad on both ends.

    Amplitude detection against the peak: everything below ``peak *
    SILENCE_PEAK_FRACTION`` counts as silence. At most ``SILENCE_MARGIN_SEC``
    of silence survives on each end; pauses inside the narration are never
    touched. All-silence and empty input are returned untouched.
    """
    if waveform.size == 0:
        return waveform
    peak = float(np.max(np.abs(waveform)))
    if peak <= 0.0:
        return waveform
    loud = np.flatnonzero(np.abs(waveform) >= peak * SILENCE_PEAK_FRACTION)
    pad = int(SILENCE_MARGIN_SEC * sample_rate)
    start = max(0, int(loud[0]) - pad)
    end = min(waveform.size, int(loud[-1]) + pad + 1)
    return waveform[start:end]


def _loop_limit(scene: Scene) -> float:
    """Anti-loop duration ceiling: ``max(7.0s, scene.duration_sec * 3.0)``."""
    return max(LOOP_GUARD_MIN_SEC, scene.duration_sec * LOOP_GUARD_FACTOR)


#: Japanese punctuation preserved verbatim through the phonetic conversion.
JA_PHONETIC_PUNCTUATION = "！？。、…"


def _to_japanese_phonetics(text: str) -> str:
    """Convert Japanese narration text to a clean phonetic hiragana reading.

    Qwen3-TTS can mispronounce ambiguous kanji (it may read 神羅天征 with
    Chinese tones), so every ``ja`` line is converted to its hiragana reading
    right before synthesis — the Director may now write natural Japanese
    (kanji + kana) and the code guarantees the phonetic input. pykakasi's
    ``hira`` field does the conversion and already passes kana, spaces and
    the Japanese punctuation set (``！？。、…``) through untouched; any
    character whose reading comes back empty falls back to its original
    glyph, so punctuation can never be lost.

    FAILS OPEN: when pykakasi is not installed the text is returned
    UNCHANGED — a mispronounced kanji take beats a crashed pipeline.
    """
    try:
        import pykakasi
    except ImportError:
        return text
    converter = pykakasi.kakasi()
    parts: list[str] = []
    for item in converter.convert(text):
        reading = str(item.get("hira", ""))
        parts.append(reading if reading else str(item.get("orig", "")))
    return "".join(parts)


def _render_one(
    project_dir: Path,
    manifest: ProjectManifest,
    scene: Scene,
    language: str,
    model: Qwen3TTSModel,
) -> None:
    """Generate one scene's narration wav (trimmed, loop-guarded), persist it."""
    audio_file = project_dir / AUDIO_SUBDIR / scene_asset_filename(scene.scene_id, "wav")
    audio_file.parent.mkdir(parents=True, exist_ok=True)
    limit = _loop_limit(scene)
    audio = np.zeros(0, dtype=np.float32)
    sample_rate = 24000
    for attempt in range(1 + LOOP_MAX_RETRIES):
        # Bloque 7: a scene-level voice_instruct overrides the manifest voice
        # (distinct voices per character); None falls back to the reel voice.
        instruct = scene.voice_instruct or manifest.voice_instruct
        # Japanese narration: the Director writes natural Japanese (kanji +
        # kana); convert to the phonetic hiragana reading right before
        # synthesis so Qwen3-TTS never mispronounces ambiguous kanji.
        text = scene.narration_text
        if manifest.language == "ja":
            text = _to_japanese_phonetics(text)
        wavs, sample_rate = model.generate_voice_design(
            text=text,
            language=language,
            instruct=instruct,
        )
        waveform = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
        audio = _trim_silence(waveform, sample_rate)
        duration = audio.size / float(sample_rate)
        if duration <= limit:
            break
        if attempt < LOOP_MAX_RETRIES:
            warnings.warn(
                f"scene {scene.scene_id}: narration ran {duration:.1f}s "
                f"(limit {limit:.1f}s); retrying {attempt + 1}/{LOOP_MAX_RETRIES}",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"scene {scene.scene_id}: narration still {duration:.1f}s "
                f"(limit {limit:.1f}s) after {LOOP_MAX_RETRIES} retries; "
                "Qwen3-TTS may be looping — accepting the take anyway",
                RuntimeWarning,
                stacklevel=2,
            )
    sf.write(audio_file, audio, sample_rate)
    scene.audio_path = f"{AUDIO_SUBDIR}/{audio_file.name}"
    scene.audio_status = "rendered"
    persist_manifest(project_dir, manifest)
