"""Local narration synthesis with Qwen3-TTS (Bloque 3).

Renders ``03_audio/scene_0X.wav`` for every scene that has narration text, using
the manifest's ``voice_instruct`` voice-design prompt. Runs fully local on the
RTX 5090: Strata is unloaded from VRAM first (``no_unload=True`` skips that
step), the model always loads with SDPA attention (flash_attention_2 is not
installed in this environment), and the manifest is saved after every scene so
an interrupted run never loses completed audio.
"""

from __future__ import annotations

from pathlib import Path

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
        del model
        if uses_cuda:
            torch.cuda.empty_cache()
    return manifest


def _render_one(
    project_dir: Path,
    manifest: ProjectManifest,
    scene: Scene,
    language: str,
    model: Qwen3TTSModel,
) -> None:
    """Generate one scene's narration wav, update the scene and persist it."""
    wavs, sample_rate = model.generate_voice_design(
        text=scene.narration_text,
        language=language,
        instruct=manifest.voice_instruct,
    )
    audio_file = project_dir / AUDIO_SUBDIR / scene_asset_filename(scene.scene_id, "wav")
    audio_file.parent.mkdir(parents=True, exist_ok=True)
    sf.write(audio_file, wavs[0], sample_rate)
    scene.audio_path = f"{AUDIO_SUBDIR}/{audio_file.name}"
    scene.audio_status = "rendered"
    persist_manifest(project_dir, manifest)
