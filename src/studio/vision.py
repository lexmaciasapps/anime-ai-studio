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

The module also owns the auto-QA pass (:func:`audit_keyframes`): one VLM
load audits every generated keyframe for four objective defects (stray
person, extra person, doll/laser eyes, burned-in text) and marks failures
``needs_redo`` so ``studio build`` / ``render_episode`` smart-retry them.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from studio.vram import free_comfyui, unload_strata

if TYPE_CHECKING:  # pragma: no cover - typing only
    from studio.config import Settings
    from studio.schemas import ProjectManifest, Scene

#: Strict analytical prompt for the VLM: literal visibility only, subtitle
#: text ignored, 2-3 short factual sentences (~100-120 generated tokens
#: maximum). Glowing eyes are reported ONLY when bright white orbs are
#: literally drawn in place of normal eyes: the old prompt's worked example
#: ("faceless pitch-black shadow silhouette with glowing white eyes") made
#: the 4B VLM echo it into every dark frame, and torso-only/headless shots
#: must never grow invented eyes. Object hallucination in dark frames is
#: blocked by the closing rule: anything not clearly visible must be
#: reported as such, never guessed (weapons, objects, wounds). The
#: anime-cinematography rules (exact person count, eye-zoom framing, no
#: "glowing" for colored eyes, back-view hair/clothing detail) were added
#: after real 4B/8B runs mislabeled eye zooms as craters and painted laser
#: eyes on normal colored irises.
VISION_PROMPT = (
    "Describe ONLY what is literally visible in this anime frame for a "
    "live-action film director. Ignore any subtitle text at the bottom. "
    "State factually in 2-3 short sentences: (1) the EXACT visible person "
    "count first ('0 people visible', '1 person visible', '2 people "
    "visible'), then who or what is visible — apparent age "
    "(child/teen/adult), clearly feminine or masculine appearance, hair "
    "color/style, eye color, non-human traits (cat ears, tail), or state "
    "if NO face or person is visible; for back-facing characters, describe "
    "hair texture and length (e.g. short wavy vs long straight) and the "
    "neck/clothing colors you can see; (2) if a face or body is in shadow, "
    "describe the visible skin, hair, or lighting honestly — reserve 'white "
    "glowing orbs' exclusively for flat white no-iris eyes inside a black "
    "silhouette, and NEVER use the word 'glowing' for normal colored eyes "
    "(amber, blue, red, brown, green); never invent eyes in torso-only or "
    "headless shots; (3) framing (extreme close-up, close-up, torso, "
    "medium, wide), pose, clothing colors, lighting/aura, and background. "
    "Anime-cinematography rules: an extreme single-eye or pupil zoom shot "
    "is a real anime shot — report it as 'extreme close-up of an eye', "
    "never as a tunnel, crater, or portal. Never guess objects, weapons, "
    "or details that are not clearly visible: in dark, blurred or "
    "ambiguous regions write 'not clearly visible' instead of inventing "
    "content."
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


def _generate_for_image(
    model: Any, processor: Any, frame_path: Path, prompt_text_block: str
) -> str:
    """One frame + one prompt block -> one decoded generation.

    Shared chat-template/generation mechanics for every VLM pass (the
    factual :data:`VISION_PROMPT` descriptions and the auto-QA keyframe
    audit): bfloat16 SDPA model, greedy decode, ``MAX_NEW_TOKENS`` cap.
    """
    import torch
    from PIL import Image

    image = Image.open(frame_path).convert("RGB")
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


def _describe_frame(
    model: Any, processor: Any, frame_path: Path, *, extra_context: str = ""
) -> str:
    """One frame -> one factual description through the VLM chat template.

    ``extra_context`` (the previous frame's hint) is prepended to
    :data:`VISION_PROMPT` as identity-continuity context; the base prompt
    still rules that ONLY what is literally visible in THIS frame may be
    described.
    """
    prompt_text_block = (
        f"{extra_context}\n\n{VISION_PROMPT}" if extra_context else VISION_PROMPT
    )
    return _generate_for_image(model, processor, frame_path, prompt_text_block)


def _frame_context(context: str, previous_hint: str) -> str:
    """Continuity block prepended to one frame's VLM prompt.

    ``context`` (the episode idea / character brief) is deliberately NOT
    injected: free-form idea text about poses and actions contaminated the
    description (the VLM echoed invented bodies and objects instead of the
    actual pixels). The parameter is kept for back-compat and ignored.

    ``previous_hint`` is the previous frame's description from the SAME
    pass (empty for the first frame). It is included ONLY as character
    identity continuity, under hard guard wording that forbids copying
    bodies, poses or objects across shots.
    """
    del context  # Kept for back-compat; intentionally never injected.
    if not previous_hint:
        return ""
    return (
        "Previous shot context (for character identity continuity ONLY — "
        "describe ONLY what is literally visible in THIS frame; NEVER copy "
        "bodies, poses, or objects from the previous shot): "
        f"{previous_hint}"
    )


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

    Continuity: the episode ``context`` is deliberately NOT injected into
    the VLM prompt (idea text about poses/actions contaminated the
    descriptions). Each frame after the first receives only the previous
    frame's description from this same pass, under the hard guard wording
    "Previous shot context (for character identity continuity ONLY —
    describe ONLY what is literally visible in THIS frame; NEVER copy
    bodies, poses, or objects from the previous shot): ...". The VLM may
    use it to keep character identity consistent, never to invent content.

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


# ---------------------------------------------------------------------------
# Auto-QA: keyframe audit (four objective defects, one VLM load for all frames)
# ---------------------------------------------------------------------------

#: The defect vocabulary the QC inspector must answer with — and nothing else.
AUDIT_DEFECTS = (
    "none",
    "stray_person",
    "extra_person",
    "doll_or_laser_eyes",
    "burned_text",
)

#: Strict QC prompt for the keyframe audit: four OBJECTIVE defects only, one
#: short JSON verdict per frame. The scene brief (allowed headcount, faceless
#: expectation, Bloque 8 ground truth) is prepended per scene by
#: :func:`_audit_scene_context` so the inspector never has to guess how many
#: people the frame may contain.
AUDIT_PROMPT = (
    "You are a strict quality-control inspector for live-action film "
    "keyframes. Inspect this single generated frame and reply with ONE single "
    "JSON object and nothing else, matching exactly this structure: "
    '{"pass": true, "defect": "none", "reason": "short sentence"} or '
    '{"pass": false, "defect": "<defect name>", "reason": "short sentence"}. '
    "The defect field must be exactly one of: none, stray_person, "
    "extra_person, doll_or_laser_eyes, burned_text. "
    "Check these four objective defects: "
    "stray_person — the scene brief allows ZERO people, yet a person, a doll "
    "or a human silhouette appears; "
    "extra_person — the scene brief allows exactly one person, yet 2 or more "
    "distinct people or bodies appear (for example an extra body lying on the "
    "floor); "
    "doll_or_laser_eyes — a normal human face shows oversized Pixar/anime "
    "doll eyes, or light rays/lasers shoot from the eyes; "
    "burned_text — corrupted or burned-in subtitle text at the bottom edge of "
    "the frame. "
    "Judge ONLY what is literally visible; never invent defects. If none of "
    "the defects is visible, answer pass=true with defect 'none'."
)


def _audit_scene_context(scene: Scene, faceless_markers: tuple[str, ...]) -> str:
    """Mechanical, manifest-derived facts the QC inspector needs per frame.

    The allowed headcount comes from ``character_refs`` (never from the VLM's
    own guess), the faceless expectation from the scene prompt's markers, and
    the Bloque 8 ground truth from ``visual_hint`` when present.
    """
    lines = ["Scene brief (ground truth from the manifest):"]
    ref_count = len(scene.character_refs)
    if ref_count == 0:
        lines.append(
            "- ZERO people are allowed in this frame: it is a pure empty "
            "environment / energy shot."
        )
    elif ref_count == 1:
        lines.append("- EXACTLY ONE person is allowed in this frame.")
    else:
        lines.append(f"- {ref_count} people are allowed in this frame.")
    image_prompt = (scene.image_prompt or "").lower()
    if any(marker in image_prompt for marker in faceless_markers):
        lines.append(
            "- This is a faceless/dark-silhouette shot: NO normal human face "
            "is expected, so doll_or_laser_eyes does not apply."
        )
    if scene.visual_hint:
        lines.append(f"- Source-frame ground truth: {scene.visual_hint}")
    return "\n".join(lines)


def _parse_audit_response(text: str) -> dict[str, Any]:
    """Lenient extraction of the inspector's JSON verdict.

    The VLM occasionally wraps the JSON in prose, so the first ``{...}``
    block is extracted and parsed. Anything unparseable FAILS OPEN
    (``pass=True``): auto-QA must never trigger re-render loops over parser
    hiccups, and a false negative costs at most one keyframe.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is not None:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            passed = bool(data.get("pass", True))
            defect = str(data.get("defect", "none"))
            if defect not in AUDIT_DEFECTS:
                defect = "none"
            if passed:
                defect = "none"
            reason = str(data.get("reason", "")).strip()
            return {
                "pass": passed,
                "defect": defect,
                "reason": reason or "no reason given",
            }
    return {
        "pass": True,
        "defect": "none",
        "reason": "unparseable audit response; treated as pass (fail-open)",
    }


def _audit_one_frame(
    model: Any,
    processor: Any,
    frame_path: Path,
    scene: Scene,
    faceless_markers: tuple[str, ...],
) -> dict[str, Any]:
    """One keyframe -> one QC verdict dict (``scene_id``/``pass``/``defect``/``reason``)."""
    context = _audit_scene_context(scene, faceless_markers)
    text = _generate_for_image(model, processor, frame_path, f"{context}\n\n{AUDIT_PROMPT}")
    return {"scene_id": scene.scene_id, **_parse_audit_response(text)}


def audit_keyframes(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    no_unload: bool = False,
) -> list[dict[str, Any]]:
    """Audit every existing keyframe with the local VLM (auto-QA).

    One VLM load (single VRAM handshake, same discipline as
    :func:`describe_frames`) reviews every ``01_images/scene_XX.png`` on
    disk against four objective defects (:data:`AUDIT_DEFECTS`): a stray
    person in an empty scene, an extra person/body, doll/laser eyes on a
    normal face, or burned-in bottom text. Each scene gets a short JSON
    verdict; failed scenes are marked ``image_status = "needs_redo"`` and
    the manifest is persisted so the next render stage re-draws exactly
    those scenes. Returns one dict per audited scene, in scene order:
    ``{"scene_id", "pass", "defect", "reason"}``.

    Scenes without a keyframe on disk are skipped; when vision is disabled
    (``VISION_ENABLED=false``) or no keyframe exists, the audit is a no-op
    returning ``[]``. ``model``/``processor`` may be injected as a pair
    (tests); when either is missing both load from ``settings.vision_model``.
    The model, the processor and the CUDA cache are always released — even
    when a frame raises — so the next GPU stage never inherits VRAM.
    """
    from studio.comfy import (  # lazy: heavy module, audit-only dependency
        _FACELESS_SHOT_MARKERS,
        persist_manifest,
        scene_asset_filename,
    )
    from studio.config import get_settings

    settings = settings or get_settings()
    if not settings.vision_enabled:
        return []
    targets: list[tuple[Scene, Path]] = []
    for scene in manifest.scenes:
        path = project_dir / "01_images" / scene_asset_filename(scene.scene_id, "png")
        if scene.image_path:
            declared = Path(scene.image_path)
            candidate = declared if declared.is_absolute() else project_dir / declared
            if candidate.is_file():
                path = candidate
        if path.is_file():
            targets.append((scene, path))
    if not targets:
        return []

    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    results: list[dict[str, Any]] = []
    try:
        for scene, path in targets:
            verdict = _audit_one_frame(
                model, processor, path, scene, _FACELESS_SHOT_MARKERS
            )
            results.append(verdict)
            if not verdict["pass"]:
                scene.image_status = "needs_redo"
        if any(not verdict["pass"] for verdict in results):
            persist_manifest(project_dir, manifest)
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates.
        del model, processor
        if uses_cuda:
            import torch

            torch.cuda.empty_cache()
    return results
