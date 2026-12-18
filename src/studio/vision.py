"""Bloque 8: "Ojos del Director" — local VLM analysis of source frames.

Before the v2v Director writes the manifest, every representative source
frame (``00_source/frame_XX.png``) is described by a local vision-language
model so the Director never casts from anime-wiki memory: apparent age,
gender appearance, faceless shadow-specter silhouettes and non-human traits
are observed directly from the actual pixels. Each description becomes the
scene's ``visual_hint`` — ground truth the Director must never contradict.

Runs fully local on the RTX 5090 with the same VRAM discipline as the other
GPU stages (:mod:`studio.tts`): on CUDA, Strata is unloaded from VRAM first
(``no_unload=True`` skips that step) and ComfyUI memory is freed; the VLM
loads in ``torch.bfloat16`` with SDPA attention (flash_attention_2 is not
installed in this environment); and the model, the processor and the CUDA
cache are released in a ``finally`` block so the next GPU stage never
inherits VRAM.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from studio.vram import free_comfyui, unload_strata

if TYPE_CHECKING:  # pragma: no cover - typing only
    from studio.config import Settings

#: Strict analytical prompt for the VLM: literal visibility only, subtitle
#: text ignored, 2-3 short factual sentences (~100-120 generated tokens
#: maximum). Glowing eyes are reported ONLY when bright white orbs are
#: literally drawn in place of normal eyes: the old prompt's worked example
#: ("faceless pitch-black shadow silhouette with glowing white eyes") made
#: the 4B VLM echo it into every dark frame, and torso-only/headless shots
#: must never grow invented eyes. Object hallucination in dark frames is
#: blocked by the closing rule: anything not clearly visible must be
#: reported as such, never guessed (weapons, objects, wounds).
VISION_PROMPT = (
    "Describe ONLY what is literally visible in this anime frame for a "
    "live-action film director. Ignore any subtitle text at the bottom. "
    "State factually in 2-3 short sentences: (1) who or what is visible — "
    "apparent age (child/teen/adult), clearly feminine or masculine "
    "appearance, hair color/style, eye color, non-human traits (cat ears, "
    "tail), or state if NO face or person is visible; (2) if a face or body "
    "is in shadow, describe the visible skin, hair, or lighting honestly — "
    "only mention white glowing eyes if bright white glowing orbs are "
    "literally drawn in place of normal eyes, and never invent eyes in "
    "torso-only or headless shots; (3) framing (extreme close-up, close-up, "
    "torso, medium, wide), pose, clothing colors, lighting/aura, and "
    "background. Never guess objects, weapons, or details that are not "
    "clearly visible: in dark, blurred or ambiguous regions write 'not "
    "clearly visible' instead of inventing content."
)

#: Hard cap on the generated description: 2-3 sentences fit comfortably in
#: ~100-120 tokens, and the cap bounds the slowest frame's latency.
MAX_NEW_TOKENS = 120


def _load_vlm(model_id: str, device: str) -> tuple[Any, Any]:
    """Load processor + VLM in bfloat16 with SDPA attention (lazy imports).

    ``AutoModelForImageTextToText`` resolves both ``Qwen/Qwen3-VL-*``
    (``Qwen3VLForConditionalGeneration``) and ``Qwen/Qwen2.5-VL-*``
    (``Qwen2_5_VLForConditionalGeneration``) from ``VISION_MODEL``, so one
    loader serves either family. SDPA is mandatory: flash_attention_2 is
    not installed in this environment.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.eval()
    return model, processor


def _describe_frame(
    model: Any, processor: Any, frame_path: Path, *, extra_context: str = ""
) -> str:
    """One frame -> one factual description through the VLM chat template.

    ``extra_context`` (episode idea and/or the previous frame's hint) is
    prepended to :data:`VISION_PROMPT` as continuity context; the base prompt
    still rules that ONLY what is literally visible in THIS frame may be
    described.
    """
    import torch
    from PIL import Image

    image = Image.open(frame_path).convert("RGB")
    prompt_text_block = f"{extra_context}\n\n{VISION_PROMPT}" if extra_context else VISION_PROMPT
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text_block},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    new_tokens = generated[0][inputs.input_ids.shape[1] :]
    return processor.batch_decode([new_tokens], skip_special_tokens=True)[0].strip()


def _frame_context(context: str, previous_hint: str) -> str:
    """Continuity blocks prepended to one frame's VLM prompt.

    ``context`` is the episode idea / character brief; ``previous_hint`` is
    the previous frame's description from the SAME pass (empty for the first
    frame). Both are continuity-only: the wording pins the VLM to describe
    ONLY what is literally visible in the current frame.
    """
    blocks: list[str] = []
    if context:
        blocks.append(
            "Episode context (for character/room continuity only — describe "
            f"ONLY what is literally visible in THIS frame): {context}"
        )
    if previous_hint:
        blocks.append(
            "Previous shot context (for character/room continuity only — "
            "describe ONLY what is literally visible in THIS frame): "
            f"{previous_hint}"
        )
    return "\n\n".join(blocks)


def describe_frames(
    frame_paths: Sequence[Path | str],
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    no_unload: bool = False,
    context: str = "",
) -> list[str]:
    """Describe each frame with the local VLM; one string per frame, in order.

    Returns ``[""] * len(frame_paths)`` when the list is empty or vision is
    disabled (``VISION_ENABLED=false``), so callers can always zip the hints
    with their frames. Otherwise each frame gets the strict 2-3 sentence
    factual description (:data:`VISION_PROMPT`).

    Continuity: ``context`` (the episode idea / character brief) is injected
    into every frame's prompt, and each frame after the first also receives
    the previous frame's description from this same pass under the wording
    "Previous shot context (for character/room continuity only — describe
    ONLY what is literally visible in THIS frame): ...". The VLM may use it
    to keep hair, clothing and the room consistent, never to invent content.

    On CUDA devices the VRAM handshake runs before the model loads: Strata is
    unloaded (unless ``no_unload``) and ComfyUI memory is freed — the same
    order ``studio tts`` uses. ``model`` and ``processor`` may be injected as
    a pair (tests); when either is missing both load from
    ``settings.vision_model``. The model, the processor and the CUDA cache
    are always released — even when a frame raises — so the next GPU stage
    never inherits VRAM.
    """
    from studio.config import get_settings

    settings = settings or get_settings()
    paths = [Path(path) for path in frame_paths]
    if not paths or not settings.vision_enabled:
        return [""] * len(paths)

    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    try:
        descriptions: list[str] = []
        for path in paths:
            previous_hint = descriptions[-1] if descriptions else ""
            extra_context = _frame_context(context, previous_hint)
            descriptions.append(_describe_frame(model, processor, path, extra_context=extra_context))
        return descriptions
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates.
        del model, processor
        if uses_cuda:
            import torch

            torch.cuda.empty_cache()
