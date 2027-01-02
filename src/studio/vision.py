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

The module also owns the auto-QA passes: :func:`audit_keyframes` (one VLM
load audits every generated keyframe for objective still-frame defects) and
:func:`audit_clips` (one VLM load audits every rendered clip through three
extracted frames for mid-clip motion defects: identity drift, eye
artifacts, wardrobe morphs, ghost cuts, physics/mouth glitches). Failures
are marked ``needs_redo`` so ``studio build`` / ``render_episode``
smart-retry them.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from studio.vram import free_comfyui, unload_strata

if TYPE_CHECKING:  # pragma: no cover - typing only
    from studio.config import Settings
    from studio.schemas import ProjectManifest, Scene


def _release_vram(uses_cuda: bool) -> None:
    """Hand the VRAM back to the driver before the next GPU stage allocates.

    ``gc.collect()`` runs FIRST: ``torch.cuda.empty_cache()`` only frees
    blocks the allocator already owns, so model/processor Python references
    that are still alive keep their tensors pinned and the cache "refuses"
    to shrink (the real-RTX-5090 OOM race). ``torch.cuda.ipc_collect()``
    then releases any stale CUDA IPC handles when the installed torch
    exposes it. No-op on non-CUDA devices.
    """
    if not uses_cuda:
        return
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    ipc_collect = getattr(torch.cuda, "ipc_collect", None)
    if ipc_collect is not None:
        ipc_collect()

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
#: eyes on normal colored irises. The IMPORTANT COUNTING RULE was added
#: after gon_vs_pitou_v4: the VLM saw Kite's back and Adult Gon's shadowed
#: torso, found no normal face, and answered "0 people visible" — sending
#: both characters to the concrete-texture branch. ANY humanoid body part
#: must count as one person, with the face visibility noted separately.
VISION_PROMPT = (
    "Describe ONLY what is literally visible in this anime frame for a "
    "live-action film director. Ignore any subtitle text at the bottom. "
    "IMPORTANT COUNTING RULE: ANY visible human or humanoid body part — a "
    "bare back, scarred torso, arm, hand, legs, back of a head, dark "
    "humanoid shadow silhouette, or glowing white eye orbs in darkness — "
    "ALWAYS counts as '1 person visible' (note 'face not visible', 'back "
    "view', 'torso-only', or 'faceless silhouette'). ONLY write '0 people "
    "visible' when there is literally NO body, NO limb, NO humanoid "
    "silhouette, and NO eyes anywhere in the frame. "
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

#: Separate cap for the character-profile reconciliation pass
#: (:func:`reconcile_character_profiles`): its verdict is a strict-JSON
#: payload that can carry a FULLY REWRITTEN profile sheet
#: (``corrected_profile``), and the 120-token description cap truncated the
#: JSON mid-object whenever ``discrepancy=true`` — the ``parse_error`` the
#: asta_yuno_vs_licht run hit. 512 tokens fit the whole verdict with margin;
#: ``describe_frames`` / ``audit_keyframes`` keep ``MAX_NEW_TOKENS``.
RECONCILE_MAX_NEW_TOKENS = 512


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


def _generate_for_images(
    model: Any,
    processor: Any,
    image_paths: list[Path] | tuple[Path, ...],
    prompt_text_block: str,
    *,
    max_new_tokens: int = 256,
) -> str:
    """Several images + one prompt block -> one decoded generation.

    Shared chat-template/generation mechanics for every VLM pass: the
    factual :data:`VISION_PROMPT` descriptions and the auto-QA keyframe
    audit send a single frame, while the hybrid supervisor
    (:mod:`studio.supervisor`) sends a ``[portrait_real, source_frame,
    keyframe]`` triple per scene through ONE inference. One ``image``
    placeholder per file, then the text block; bfloat16 SDPA model, greedy
    decode. ``max_new_tokens`` defaults above :data:`MAX_NEW_TOKENS`
    because supervisor verdicts are longer strict-JSON payloads.
    """
    import torch
    from PIL import Image

    images = [Image.open(path).convert("RGB") for path in image_paths]
    content: list[dict[str, Any]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt_text_block})
    messages = [{"role": "user", "content": content}]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt_text], images=images, return_tensors="pt")
    inputs = inputs.to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    new_tokens = generated[0][inputs.input_ids.shape[1] :]
    return processor.batch_decode([new_tokens], skip_special_tokens=True)[0].strip()


def _generate_for_image(
    model: Any, processor: Any, frame_path: Path, prompt_text_block: str
) -> str:
    """One frame + one prompt block -> one decoded generation.

    Thin single-image wrapper around :func:`_generate_for_images`, keeping
    the original ``MAX_NEW_TOKENS`` cap for every single-frame VLM pass.
    """
    return _generate_for_images(
        model,
        processor,
        [frame_path],
        prompt_text_block,
        max_new_tokens=MAX_NEW_TOKENS,
    )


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


# ---------------------------------------------------------------------------
# Bloque 8 ground truth: does this source frame show people?
# ---------------------------------------------------------------------------

#: ``visual_hint`` counts the visible people first ("3 people visible: ...",
#: "1 person visible: ..."), so the explicit count is the primary people
#: signal for a v2v scene. The regex accepts the SINGULAR "person" too: the
#: old ``people?``-only pattern missed "1 person visible" (gon_vs_pitou_v4's
#: back-view and torso-only hints), leaving the count to the zero-marker
#: fallback.
_VLM_PEOPLE_COUNT_RE = re.compile(r"(\d+)\s+(?:person|people)\s+visible", re.IGNORECASE)
#: Fallback when the hint carries no explicit count: literal zero-person
#: declarations still mark a truly empty environment shot. ``"no face or
#: person"`` is deliberately stricter than ``"no face"``: a faceless
#: silhouette still HAS a body (it must reach the faceless branch, not the
#: environment branch), so only the explicit "no face OR PERSON" absence
#: declaration counts as an empty shot.
_VLM_ZERO_PEOPLE_MARKERS = (
    "0 people",
    "no people",
    "no person",
    "no face or person",
    "no one is visible",
    "nobody",
)


def v2v_scene_has_people(scene: Scene) -> bool:
    """True when a v2v scene's source frame shows people (named or anonymous).

    ``character_refs == []`` alone does NOT mean "empty shot": the source
    frame may show anonymous extras (nameless soldiers, guards, civilians,
    crowds) that the Director must NOT cast. The Bloque 8 ``visual_hint`` is
    ground truth observed from the actual pixels and states the visible
    person count first, so:

    * an explicit "N people visible" count decides directly (N > 0);
    * without a count, a literal zero-person declaration ("0 people visible",
      "no face or person is visible", "nobody") means a truly empty shot;
    * an empty hint (vision disabled / ``--no-vision``) means no data: the
      shot is treated as a pure environment shot.

    Callers use this to keep the human-anatomy keyframe branch (with ZERO
    cast portraits — Qwen Edit translates picture 1 directly) and to keep the
    QC inspector from flagging legitimate extras as ``stray_person``.
    """
    hint = (scene.visual_hint or "").strip()
    if not hint:
        return False
    match = _VLM_PEOPLE_COUNT_RE.search(hint)
    if match is not None:
        return int(match.group(1)) > 0
    lowered = hint.lower()
    return not any(marker in lowered for marker in _VLM_ZERO_PEOPLE_MARKERS)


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
        # hand the VRAM back before the next GPU stage allocates: gc.collect()
        # first so the deleted references actually free their tensors.
        del model, processor
        _release_vram(uses_cuda)


# ---------------------------------------------------------------------------
# Bloque B: forensic multi-frame world-state extraction for v2v segments
# ---------------------------------------------------------------------------

#: Strict-JSON forensic prompt for :func:`describe_segment_forensics`: THREE
#: uncropped frames of ONE source segment (15% / 50% / 85%) -> ONE world
#: contract dict. The verdict shape mirrors the manifest's ``WorldState``
#: contract (environment zone, per-character location/altitude/form/weapon/
#: on_screen/facing, allied and opposing groups, transition delta) so the
#: v2v Director can read it as ground truth — lists of objects, never open
#: dicts. ``RECONCILE_MAX_NEW_TOKENS`` caps the generation (JSON payload,
#: not a 2-3 sentence description).
FORENSIC_PROMPT = (
    "You are a forensic continuity analyst for THREE frames of the SAME "
    "video segment, in playback order (early, middle, late). Reply with "
    "ONE single JSON object and nothing else, matching exactly this "
    "structure: "
    '{"environment_zone": "one short phrase", '
    '"characters": [{"name": "character name", "location": "where they '
    'physically are", "altitude": "grounded", "form": "body form", '
    '"weapon": "weapon literally held", "on_screen": true, "facing": '
    '"direction they face"}], '
    '"allies": [["names fighting on the same side"]], '
    '"opponents": [["names fighting against each other"]], '
    '"transition_delta": "what visibly changed between the first and the '
    'last frame"} '
    "Rules: describe ONLY what is literally visible across these three "
    "frames — never invent characters, weapons, positions or factions. "
    "altitude must be one of: 'grounded' (feet on a surface), 'airborne' "
    "(off every surface), 'submerged' (below water), 'unknown'. weapon is "
    "the empty string unless a weapon is literally held in a hand. "
    "on_screen is true only when the character is visibly present in the "
    "frames. Use 'unknown' or the empty string for anything not clearly "
    "visible. allies and opponents list ONLY groups you actually see "
    "interacting as one side versus another; empty lists when the frames "
    "show no conflict."
)

#: Lenient ``{...}`` extraction for the forensic verdict (same shape as
#: :func:`_parse_audit_response`: first JSON block wins, anything else
#: fails open).
_FORENSIC_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_forensic_json(text: str) -> dict[str, Any]:
    """Lenient extraction of the forensic verdict; ``{}`` when unparseable."""
    match = _FORENSIC_JSON_RE.search(text)
    if match is None:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def describe_segment_forensics(
    frame_groups: Sequence[Sequence[Path | str]],
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    no_unload: bool = False,
) -> list[dict[str, Any]]:
    """Forensic world-state extraction for v2v segments (Bloque B).

    One group per source segment (three uncropped frames each, in playback
    order): ONE VLM load answers EVERY group with the strict-JSON
    :data:`FORENSIC_PROMPT` and returns one dict per group, in order.

    FAILS OPEN: vision disabled or an empty group yields ``{}``; an
    unparseable verdict or a per-group generation error (corrupt frame,
    CUDA hiccup) yields ``{}`` for THAT group only — the forensic pass
    must never abort segmentation. Same VRAM discipline as
    :func:`describe_frames` (on CUDA: Strata unloaded unless ``no_unload``
    and ComfyUI freed before the load; ``model``/``processor`` may be
    injected as a pair for tests; model, processor and the CUDA cache are
    always released in ``finally``).
    """
    from studio.config import get_settings

    settings = settings or get_settings()
    groups = [[Path(path) for path in group] for group in frame_groups]
    if not groups or not settings.vision_enabled:
        return [{} for _ in groups]

    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    try:
        hints: list[dict[str, Any]] = []
        for group in groups:
            if not group:
                hints.append({})
                continue
            try:
                text = _generate_for_images(
                    model,
                    processor,
                    group,
                    FORENSIC_PROMPT,
                    max_new_tokens=RECONCILE_MAX_NEW_TOKENS,
                )
            except (RuntimeError, OSError, ValueError):
                hints.append({})
                continue
            hints.append(_parse_forensic_json(text))
        return hints
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates.
        del model, processor
        _release_vram(uses_cuda)


# ---------------------------------------------------------------------------
# Casting-reference ground truth: describe a refs directory before scripting
# ---------------------------------------------------------------------------

#: Image extensions the casting-reference ground-truth pass accepts (the same
#: set ``refs._REF_EXTENSIONS`` probes).
_REFERENCE_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def describe_reference_images(
    refs_dir: Path | str,
    *,
    settings: Settings | None = None,
    no_unload: bool = False,
) -> dict[str, str]:
    """Ground-truth descriptions of every image in a casting-refs directory.

    Returns ``{image stem: description}`` for each image file directly inside
    ``refs_dir`` (not recursive), sorted by filename. The studio naming
    convention (``<slug>``, ``<slug>_1..3``, ``<slug>_settei`` share the slug
    prefix) keeps one character's images adjacent under that sort, so the
    per-frame identity-continuity context of :func:`describe_frames` never
    crosses characters. Cast portraits (``<slug>_real.*``) are OUTPUTS of
    casting, never source ground truth, and are skipped; ``env_<slug>``
    plates are described too (environment ground truth for ``locations``).

    ONE VLM load covers the whole directory: the same :func:`describe_frames`
    pass (VRAM handshake, bfloat16 + SDPA, cache release in ``finally``).
    Returns ``{}`` for a missing/empty directory or when
    ``VISION_ENABLED=false``. VLM failures PROPAGATE — callers own the
    fail-open policy (``studio new --refs-dir`` warns and continues without
    hints).
    """
    from studio.config import get_settings

    settings = settings or get_settings()
    directory = Path(refs_dir)
    if not directory.is_dir() or not settings.vision_enabled:
        return {}
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in _REFERENCE_IMAGE_EXTENSIONS
        and not path.stem.endswith("_real")
    )
    if not paths:
        return {}
    descriptions = describe_frames(paths, settings=settings, no_unload=no_unload)
    return {path.stem: text.strip() for path, text in zip(paths, descriptions) if text.strip()}


# ---------------------------------------------------------------------------
# Casting-reference validation (VLM gate for downloaded references)
# ---------------------------------------------------------------------------

#: Strict validation prompt for one downloaded casting reference: the VLM
#: answers ONE JSON verdict so a degraded web image never becomes a casting
#: reference. Root-cause fix (gon_vs_pitou_v5): the old template rejected "a
#: different character" and judged the image against the brief, so it FALSELY
#: rejected frame_01.png — Gon's real face in deep dramatic shadow. The gate
#: now accepts ANY clearly visible single face (dark or dramatic shadow,
#: clothing/expression/lighting differing from the brief) and rejects ONLY
#: frames with no usable face at all. Mirrors :func:`_parse_audit_response`'s
#: fail-open philosophy: an unparseable answer accepts the reference (a false
#: reject costs the character its offline fallback; a false accept costs one
#: bad portrait the human reviewer can redo).
_VALIDATE_REF_PROMPT_TEMPLATE = (
    "You are validating a candidate reference image for casting the anime "
    "character '{name}' as a live-action performer. Intended appearance "
    "(character brief): {profile}. The brief is context only: judge the face, "
    "never the outfit — clothing, expression or lighting may differ from the "
    "brief and the reference is STILL usable. Reply with ONE single JSON "
    "object and nothing else, matching exactly this structure: "
    '{{"usable": true, "reason": "short sentence"}} or '
    '{{"usable": false, "reason": "short sentence"}}. '
    "Answer usable=true whenever ONE person's face or head is clearly "
    "visible, even in dark or dramatic shadow, even with different clothing "
    "or expression. Answer usable=false ONLY for unusable-face frames: a "
    "hand, a headless torso, the back of a body, a fully black silhouette "
    "without facial features, a crowd where this character cannot be "
    "identified, pure text, a logo, or a fully blurry/white frame. Judge "
    "ONLY what is literally visible; never guess."
)


def _parse_validation_response(text: str) -> tuple[bool, str]:
    """Lenient extraction of the reference-validation JSON verdict.

    The first ``{...}`` block is extracted and parsed; anything unparseable
    FAILS OPEN (``True``) so a parser hiccup never deletes a usable reference.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is not None:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "usable" in data:
            usable = bool(data.get("usable"))
            reason = str(data.get("reason", "")).strip()
            return usable, reason or ("usable reference" if usable else "unusable reference")
    return True, "unparseable validation response; reference accepted (fail-open)"


def validate_character_ref(
    image_path: Path,
    character_name: str,
    profile: str,
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    no_unload: bool = False,
) -> tuple[bool, str]:
    """VLM gate for one downloaded casting reference: ``(usable, reason)``.

    Asks the local VLM whether ``image_path`` clearly shows ONE person's face
    or head for ``character_name`` — ANY clearly visible face is usable, even
    in dark or dramatic shadow and even when clothing, expression or lighting
    differ from ``profile`` (the Director's character brief, context only;
    the old "different character" rejection falsely rejected real faces in
    shadow, gon_vs_pitou_v5). ``usable=false`` is reserved for frames with no
    usable face at all: hands, headless torsos, back-of-body shots, fully
    black silhouettes, unidentifiable crowds, pure text, logos, fully
    blurry/white frames. Missing file -> ``(False, ...)`` without loading the
    model; ``VISION_ENABLED=false`` -> ``(True, ...)`` (validation skipped,
    the reference is accepted unvalidated). Otherwise the same VRAM handshake
    and release discipline as :func:`describe_frames` apply: on CUDA Strata
    is unloaded (``no_unload=True`` skips that step) and ComfyUI freed before
    the load, and the model, the processor and the CUDA cache are always
    released — even when generation raises. ``model`` and ``processor`` may
    be injected as a pair (tests).
    """
    from studio.config import get_settings

    settings = settings or get_settings()
    image_path = Path(image_path)
    if not image_path.is_file():
        return False, f"reference image not found: {image_path.name}"
    if not settings.vision_enabled:
        return True, "vision validation disabled; reference accepted unvalidated"

    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    try:
        prompt = _VALIDATE_REF_PROMPT_TEMPLATE.format(
            name=character_name, profile=profile or "(no brief provided)"
        )
        text = _generate_for_image(model, processor, image_path, prompt)
        return _parse_validation_response(text)
    finally:
        del model, processor
        _release_vram(uses_cuda)


# ---------------------------------------------------------------------------
# Auto-QA: keyframe audit (five objective defects, one VLM load for all frames)
# ---------------------------------------------------------------------------

#: The defect vocabulary the QC inspector must answer with — and nothing else.
AUDIT_DEFECTS = (
    "none",
    "stray_person",
    "extra_person",
    "doll_or_laser_eyes",
    "burned_text",
    "broken_scale",
    "absurd_artifact",
)

#: Strict QC prompt for the keyframe audit: six OBJECTIVE defects only, one
#: short JSON verdict per frame. The scene brief (allowed headcount, faceless
#: expectation, colossal-scale expectation, Bloque 8 ground truth) is
#: prepended per scene by :func:`_audit_scene_context` so the inspector never
#: has to guess how many people the frame may contain.
AUDIT_PROMPT = (
    "You are a strict quality-control inspector for live-action film "
    "keyframes. Inspect this single generated frame and reply with ONE single "
    "JSON object and nothing else, matching exactly this structure: "
    '{"pass": true, "defect": "none", "reason": "short sentence"} or '
    '{"pass": false, "defect": "<defect name>", "reason": "short sentence"}. '
    "The defect field must be exactly one of: none, stray_person, "
    "extra_person, doll_or_laser_eyes, burned_text, broken_scale, "
    "absurd_artifact. "
    "Check these six objective defects: "
    "stray_person — the scene brief allows ZERO people, yet a person, a doll "
    "or a human silhouette appears; "
    "extra_person — the scene brief allows exactly one person, yet 2 or more "
    "distinct people or bodies appear (for example an extra body lying on the "
    "floor); "
    "doll_or_laser_eyes — a normal human face shows oversized Pixar/anime "
    "doll eyes, or light rays/lasers shoot from the eyes; "
    "burned_text — corrupted or burned-in subtitle text at the bottom edge of "
    "the frame; "
    "broken_scale — the scene brief declares a colossal subject (titan, "
    "giant or kaiju taller than ~15 meters) and the frame renders it at "
    "HUMAN scale (~1.70 m), in human clothing, or standing in normal-height "
    "grass/ground-level vegetation instead of towering with worm's-eye "
    "perspective and tiny scale anchors. "
    "absurd_artifact — grotesque, obviously broken anatomy or objects: "
    "black holes or perforations in the cheeks/face, a sword stabbed into "
    "the subject's own chin or face, rockets or flamethrowers instead of "
    "swords, knives sprouting from the hips, unrequested reptilian or scaly "
    "anatomy, blurry black stains covering the face, a split collage showing "
    "the same character twice, a floating disembodied head, or a fighter "
    "frozen mid-air in an impossible pose. "
    "Judge ONLY what is literally visible; never invent defects. If none of "
    "the defects is visible, answer pass=true with defect 'none'."
)

#: The defect vocabulary for the CLIP-level video audit — and nothing else.
#: Unlike the still-frame :data:`AUDIT_DEFECTS`, these are MID-CLIP defects:
#: they only exist when comparing the three extracted frames against each
#: other and against the cast reference portraits.
CLIP_AUDIT_DEFECTS = (
    "none",
    "identity_drift",
    "eye_artifact",
    "wardrobe_morph",
    "ghost_cut",
    "physics_or_mouth_glitch",
    "world_state_mismatch",
)

#: Moments of the clip's OWN timeline the three audit frames are extracted
#: at (20% / 55% / 85% of the real duration): early, middle and late enough
#: to catch a face/wardrobe mutation or a ghost cut without clustering on
#: the (usually clean) opening frame.
CLIP_AUDIT_FRAME_RATIOS = (0.20, 0.55, 0.85)

#: Moments of the clip's OWN timeline the SIX detailed-audit frames are
#: extracted at (Bloque B): denser coverage of the whole clip so a
#: world_state_mismatch (a grounded contract rendered flying, an unarmed
#: contract holding a weapon, allies attacking each other) cannot hide
#: between three samples.
CLIP_AUDIT_FRAME_RATIOS_DETAILED = (0.05, 0.24, 0.42, 0.62, 0.80, 0.95)

#: Strict QC prompt for the clip audit: five OBJECTIVE mid-clip defects only,
#: one short JSON verdict per clip. The images ride in a fixed order — the
#: cast reference portraits first (ground-truth identity), then the three
#: frames in playback order — and the prompt spells that order out so the
#: inspector maps every image to its role.
CLIP_AUDIT_PROMPT = (
    "You are a strict quality-control inspector for ONE generated video "
    "clip. The images are, in order: the character reference portraits "
    "(the cast's real live-action faces — ground-truth identity), then "
    "THREE frames extracted from the SAME clip in playback order: FRAME "
    "20%, FRAME 55%, FRAME 85%. Reply with ONE single JSON object and "
    "nothing else, matching exactly this structure: "
    '{"pass": true, "defect": "none", "reason": "short sentence"} or '
    '{"pass": false, "defect": "<defect name>", "reason": "short sentence"}. '
    "The defect field must be exactly one of: none, identity_drift, "
    "eye_artifact, wardrobe_morph, ghost_cut, physics_or_mouth_glitch. "
    "Check these five objective defects ACROSS the three frames: "
    "identity_drift — the face or species mutates mid-clip (a bald "
    "character grows hair or a mane, the face becomes unrecognizable or "
    "switches to another person when compared to the reference portraits); "
    "eye_artifact — eyes roll back into the head, severe strabismus, or "
    "rays/lasers shoot from or cross the eyes; "
    "wardrobe_morph — clothing changes mid-clip or contradicts the "
    "reference portraits; "
    "ghost_cut — an unrequested hard cut inserts another shot or someone "
    "else's face between the frames; "
    "physics_or_mouth_glitch — the mouth spits fire or objects, broken "
    "anatomy, or extra limbs. "
    "Judge ONLY what is literally visible; never invent defects. If none "
    "of the defects is visible, answer pass=true with defect 'none'."
)

#: Bloque B detailed-audit prompt: the SAME five objective mid-clip defects
#: plus ``world_state_mismatch``, judged over SIX frames (the denser
#: :data:`CLIP_AUDIT_FRAME_RATIOS_DETAILED` moments). The world continuity
#: contract rides the context brief (:func:`_clip_audit_context`), so the
#: inspector compares the rendered clip against the manifest's ground truth.
CLIP_AUDIT_PROMPT_DETAILED = (
    "You are a strict quality-control inspector for ONE generated video "
    "clip. The images are, in order: the character reference portraits "
    "(the cast's real live-action faces — ground-truth identity), then "
    "SIX frames extracted from the SAME clip in playback order: FRAME "
    "5%, FRAME 24%, FRAME 42%, FRAME 62%, FRAME 80%, FRAME 95%. Reply "
    "with ONE single JSON object and nothing else, matching exactly this "
    "structure: "
    '{"pass": true, "defect": "none", "reason": "short sentence"} or '
    '{"pass": false, "defect": "<defect name>", "reason": "short '
    'sentence"}. The defect field must be exactly one of: none, '
    "identity_drift, eye_artifact, wardrobe_morph, ghost_cut, "
    "physics_or_mouth_glitch, world_state_mismatch. Check these six "
    "objective defects ACROSS the six frames: "
    "identity_drift — the face or species mutates mid-clip (a bald "
    "character grows hair or a mane, the face becomes unrecognizable or "
    "switches to another person when compared to the reference portraits); "
    "eye_artifact — eyes roll back into the head, severe strabismus, or "
    "rays/lasers shoot from or cross the eyes; "
    "wardrobe_morph — clothing changes mid-clip or contradicts the "
    "reference portraits; "
    "ghost_cut — an unrequested hard cut inserts another shot or someone "
    "else's face between the frames; "
    "physics_or_mouth_glitch — the mouth spits fire or objects, broken "
    "anatomy, or extra limbs; "
    "world_state_mismatch — the clip contradicts the world continuity "
    "contract given in the brief above: a character the contract grounds "
    "is rendered flying or airborne, a character the contract leaves "
    "unarmed holds a weapon, declared allies attack each other, or a "
    "character the contract marks off-screen is visibly rendered. "
    "Judge ONLY what is literally visible; never invent defects. If none "
    "of the defects is visible, answer pass=true with defect 'none'."
)

#: Shot framings that by definition show NO clear human face: auto-QA must
#: never demand realistic eyes on them (a silhouette or a back-of-head has no
#: face to judge).
_FACELESS_SHOT_TYPES = ("silhouette", "back_view")


def scene_is_faceless(scene: Scene, faceless_markers: tuple[str, ...]) -> bool:
    """True when the shot shows NO clear human face (any one signal suffices).

    A faceless/dark-silhouette shot is declared by text markers in
    ``image_prompt`` OR in the Bloque 8 ``visual_hint``, by explicit
    ``has_clear_face=False`` metadata, or by a faceless ``shot_type``. Such a
    shot has no normal human face to judge, so auto-QA must not flag
    doll/laser eyes on it. The gon_vs_pitou scene_08 sabotage: its
    ``visual_hint`` said "faceless" while its ``image_prompt`` carried no
    marker, so the old image_prompt-only check missed it and the QA retry
    rewrote the intended white light flares into doll eyes.
    """
    image_prompt = (scene.image_prompt or "").lower()
    hint = (scene.visual_hint or "").lower()
    if any(marker in image_prompt for marker in faceless_markers):
        return True
    if any(marker in hint for marker in faceless_markers):
        return True
    if scene.has_clear_face is False:
        return True
    return (scene.shot_type or "") in _FACELESS_SHOT_TYPES


#: Word-boundary regex (case-insensitive) deciding mechanically whether a
#: scene casts a colossal subject: the levi_vs_beast_v4 wide shots of the
#: Beast Titan rendered at HUMAN scale (~1.70 m, loincloth, knee-high grass)
#: and auto-QA approved them because it never audited scale. Any of these
#: markers in ``image_prompt`` OR in a referenced ``character_profiles``
#: entry means the frame must read as a >15 m giant.
_COLOSSAL_MARKER_RE = re.compile(
    r"\b(titan|giant|colossal|kaiju|17-meter|monstrous\s+giant)\b",
    re.IGNORECASE,
)

#: Explicit metric height declared in the text ("17-meter", "3.2 m",
#: "4 metres"). ``broken_scale`` briefs the inspector to expect a >15 m
#: giant, so an EXPLICIT height below :data:`_COLOSSAL_MIN_HEIGHT_M`
#: cancels the colossal marker: "colossal" is relative, and a 3.2-meter
#: shikigami towering over Shibuya must never be audited as a 17-meter
#: titan (the Mahoraga keyframe leak — the colossal recipe's trees and
#: 17 m silhouette landed on an urban shot of a small subject).
_COLOSSAL_HEIGHT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*[- ]?(?:meter|metre|m)\b",
    re.IGNORECASE,
)

#: A declared height below this (meters) never triggers the colossal
#: audit, even when the text carries a colossal marker word.
_COLOSSAL_MIN_HEIGHT_M = 10.0


def _declared_height_m(text: str) -> float | None:
    """First explicit metric height declared in ``text``, or ``None``."""
    match = _COLOSSAL_HEIGHT_RE.search(text)
    if not match:
        return None
    return float(match.group(1))


def _text_declares_colossal(text: str) -> bool:
    """True when ``text`` reads as a >15 m colossal subject.

    A colossal marker (:data:`_COLOSSAL_MARKER_RE`) with no explicit
    height, or with one of :data:`_COLOSSAL_MIN_HEIGHT_M` meters or
    more. An explicit height below the threshold cancels the marker —
    the marker word alone does not prove a 15 m subject.
    """
    if not _COLOSSAL_MARKER_RE.search(text):
        return False
    height_m = _declared_height_m(text)
    return height_m is None or height_m >= _COLOSSAL_MIN_HEIGHT_M


#: Shot framings with no full-body scale to judge: even on a colossal
#: subject, a pure face close-up or macro detail can never carry
#: ``broken_scale`` (there is no ground line, no vegetation, no full
#: silhouette to compare against the giant's true height).
_NON_SCALE_SHOT_TYPES = ("face_portrait", "macro_detail")


def scene_is_colossal(
    scene: Scene, character_profiles: dict[str, str] | None = None
) -> bool:
    """True when the manifest casts a colossal subject for this scene.

    Mechanical signal only — never a VLM guess, and PROFILE-FIRST: when the
    scene's ``character_refs`` are catalogued in ``character_profiles``,
    the referenced profiles decide (a colossal marker —
    :data:`_COLOSSAL_MARKER_RE`: titan/giant/colossal/kaiju/17-meter/
    monstrous giant, case-insensitive — inside ANY referenced profile) and
    ``image_prompt`` is deliberately ignored. An explicit height below
    :data:`_COLOSSAL_MIN_HEIGHT_M` meters declared in the deciding text
    ("3.2-meter shikigami", "4 m") cancels the marker: the word
    "colossal" is relative and must not drag a small subject into the
    >15 m audit. A human scene
    whose prompt mentions a colossal prop (``giant ankle``) must never be
    classified colossal: the levi_vs_beast_v4 scene-08 retry used that
    prompt-only signal and turned Levi into a 17-meter giant. The bare
    ``image_prompt`` regex survives ONLY as the uncatalogued fallback
    (``character_refs`` non-empty but no slug carries a profile) — and an
    EMPTY ``character_refs`` list is never colossal: the signal is about the
    CAST, never the scenery (adult_gon_vs_meruem: environment plates with
    "17-meter titan statue" or "towering canyon" wording fired
    ``broken_scale`` on pure landscape shots). Colossal scenes
    also require a framing with full-body scale to judge: pure face
    close-ups and macro details (:data:`_NON_SCALE_SHOT_TYPES`) are always
    False. Used by auto-QA to brief the inspector about the >15 m scale
    expectation and to suppress ``broken_scale`` false positives on normal
    human shots.
    """
    if (scene.shot_type or "") in _NON_SCALE_SHOT_TYPES:
        return False
    if not scene.character_refs:
        # Cinema v7: environment plates (empty cast) are never colossal —
        # the signal is about the CAST, never the scenery.
        return False
    if character_profiles:
        referenced_profiles = [
            profile
            for slug in scene.character_refs
            if (profile := character_profiles.get(slug))
        ]
        if referenced_profiles:
            return any(_text_declares_colossal(profile) for profile in referenced_profiles)
    return _text_declares_colossal(scene.image_prompt or "")


def _audit_scene_context(
    scene: Scene,
    faceless_markers: tuple[str, ...],
    character_profiles: dict[str, str] | None = None,
) -> str:
    """Mechanical, manifest-derived facts the QC inspector needs per frame.

    The allowed headcount comes from ``character_refs`` (never from the VLM's
    own guess), the faceless expectation from every faceless signal (prompt /
    ``visual_hint`` markers, ``has_clear_face`` metadata, ``shot_type`` — see
    :func:`scene_is_faceless`), the colossal-scale expectation from
    :func:`scene_is_colossal` (image_prompt markers or the referenced
    ``character_profiles`` entries), and the Bloque 8 ground truth from
    ``visual_hint`` when present. With ZERO
    character refs the Bloque 8 hint decides between a truly empty shot
    (stray_person applies) and an anonymous-extras shot (the extras are
    expected; stray_person does NOT apply) — see :func:`v2v_scene_has_people`.
    """
    lines = ["Scene brief (ground truth from the manifest):"]
    ref_count = len(scene.character_refs)
    if ref_count == 0:
        if v2v_scene_has_people(scene):
            # Anonymous-extras shot: character_refs == [] because the Director
            # cast NO named character, not because the frame is empty (the
            # Bloque 8 hint shows 1+ people). stray_person must NOT fire here:
            # the extras are the expected content of the shot.
            lines.append(
                "- This frame contains ANONYMOUS EXTRAS only (no named "
                "characters were cast): the source frame shows nameless "
                "people (guards, civilians, crowds) and they are EXPECTED. "
                "stray_person does NOT apply; judge the remaining defects "
                "against these extras."
            )
        else:
            lines.append(
                "- ZERO people are allowed in this frame: it is a pure empty "
                "environment / energy shot."
            )
    elif ref_count == 1:
        lines.append("- EXACTLY ONE person is allowed in this frame.")
    else:
        lines.append(f"- {ref_count} people are allowed in this frame.")
    if scene_is_faceless(scene, faceless_markers):
        lines.append(
            "- This is a faceless/dark-silhouette shot: NO normal human face "
            "is expected, so doll_or_laser_eyes does not apply."
        )
    if scene_is_colossal(scene, character_profiles):
        lines.append(
            "- This frame casts a COLOSSAL subject (declared taller than "
            "~15 meters): the giant MUST read as colossal — extreme "
            "worm's-eye low-angle perspective looking steeply upward, the "
            "subject dwarfing every nearby architectural and environmental "
            "anchor of THIS scene (buildings, doorways, vehicles, street "
            "furniture, vegetation — whatever this environment actually "
            "contains) for clear relative size. An anchor that is NOT tiny "
            "next to the body, or a ~1.70 m human-sized figure where the "
            "colossus should stand, is broken_scale."
        )
    if scene.visual_hint:
        lines.append(f"- Source-frame ground truth: {scene.visual_hint}")
    return "\n".join(lines)


def _parse_audit_response(
    text: str, defects: tuple[str, ...] = AUDIT_DEFECTS
) -> dict[str, Any]:
    """Lenient extraction of the inspector's JSON verdict.

    The VLM occasionally wraps the JSON in prose, so the first ``{...}``
    block is extracted and parsed. Anything unparseable FAILS OPEN
    (``pass=True``): auto-QA must never trigger re-render loops over parser
    hiccups, and a false negative costs at most one keyframe. ``defects``
    is the vocabulary the verdict's ``defect`` field is validated against
    (:data:`AUDIT_DEFECTS` for keyframes, :data:`CLIP_AUDIT_DEFECTS` for
    clips); an unknown defect degrades to ``"none"``.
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
            if defect not in defects:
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


def _apply_audit_exemptions(
    verdict: dict[str, Any],
    scene: Scene,
    faceless_markers: tuple[str, ...],
    character_profiles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Manifest-derived exemptions over a FAILING VLM verdict (false-positive
    hardening).

    The inspector sometimes contradicts the mechanical scene facts the audit
    brief already carries (:func:`_audit_scene_context`): a ``stray_person``
    on a shot the manifest says has cast characters or Bloque 8 extras, an
    ``extra_person`` on a shot whose headcount is not exactly 1,
    ``doll_or_laser_eyes`` on a faceless shot where the eye lights are the
    INTENDED flares (the scene_08 sabotage), or ``broken_scale`` on a shot
    the manifest never casts as colossal (a normal human close-up has no
    full-body scale to judge — :func:`scene_is_colossal`). Those verdicts are
    false positives: suppress them (``pass=True``, ``defect="none"``, the
    suppression noted in ``reason``) so auto-QA never burns a smart retry on
    a frame that matches the brief. Real defects on matching shots are never
    touched.
    """
    if verdict["pass"]:
        return verdict
    defect = verdict["defect"]
    suppressed_by = ""
    if defect == "stray_person" and (
        len(scene.character_refs) > 0 or v2v_scene_has_people(scene)
    ):
        suppressed_by = (
            "the manifest allows people in this shot (cast characters "
            "or Bloque 8 extras)"
        )
    elif defect == "extra_person" and len(scene.character_refs) != 1:
        suppressed_by = (
            "the manifest headcount for this shot is "
            f"{len(scene.character_refs)}, not 1"
        )
    elif defect == "doll_or_laser_eyes" and scene_is_faceless(scene, faceless_markers):
        suppressed_by = "the shot is faceless: the eye lights are the intended flares"
    elif defect == "broken_scale" and not scene_is_colossal(scene, character_profiles):
        suppressed_by = (
            "the manifest casts no colossal subject for this shot "
            "(no full-body giant scale to judge)"
        )
    if not suppressed_by:
        return verdict
    return {
        **verdict,
        "pass": True,
        "defect": "none",
        "reason": f"{verdict['reason']} (suppressed: {suppressed_by})",
    }


def _audit_one_frame(
    model: Any,
    processor: Any,
    frame_path: Path,
    scene: Scene,
    faceless_markers: tuple[str, ...],
    character_profiles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """One keyframe -> one QC verdict dict (``scene_id``/``pass``/``defect``/``reason``)."""
    context = _audit_scene_context(scene, faceless_markers, character_profiles)
    text = _generate_for_image(model, processor, frame_path, f"{context}\n\n{AUDIT_PROMPT}")
    parsed = _apply_audit_exemptions(
        _parse_audit_response(text), scene, faceless_markers, character_profiles
    )
    return {"scene_id": scene.scene_id, **parsed}


def _end_frame_path(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's declared Auto-FLF2V end keyframe when it is on disk."""
    if not scene.end_image_path:
        return None
    declared = Path(scene.end_image_path)
    candidate = declared if declared.is_absolute() else project_dir / declared
    return candidate if candidate.is_file() else None


def _audit_end_frame(
    model: Any,
    processor: Any,
    project_dir: Path,
    scene: Scene,
    faceless_markers: tuple[str, ...],
    character_profiles: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Audit the scene's ``*_end.png`` in the SAME VLM load (auto-QA).

    A FAILING end frame is discarded safely — Auto-FLF2V degrades cleanly to
    the plain I2V route: the file is unlinked, ``end_image_path`` and
    ``end_image_prompt`` are cleared (the manifest persists through the
    caller), and the verdict is tagged ``is_end_frame`` so
    :func:`studio.comfy.qa_retry_keyframes` never burns a smart retry on a
    frame whose prompt no longer exists. The main keyframe's status is never
    touched here. Returns ``None`` when the scene has no end frame on disk
    or the end frame passed.
    """
    end_path = _end_frame_path(project_dir, scene)
    if end_path is None:
        return None
    verdict = _audit_one_frame(
        model, processor, end_path, scene, faceless_markers, character_profiles
    )
    if verdict["pass"]:
        return None
    end_path.unlink(missing_ok=True)
    scene.end_image_path = None
    scene.end_image_prompt = ""
    return {**verdict, "is_end_frame": True}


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
    disk against six objective defects (:data:`AUDIT_DEFECTS`): a stray
    person in an empty scene, an extra person/body, doll/laser eyes on a
    normal face, burned-in bottom text, broken scale on a colossal
    subject (a titan rendered at human height), or an absurd artifact
    (black holes in cheeks, swords stabbed into the own face). Each scene
    gets a short JSON verdict; failed scenes are marked ``image_status = "needs_redo"``
    and the manifest is persisted so the next render stage re-draws exactly
    those scenes. A scene's Auto-FLF2V ``*_end.png`` (when on disk) is
    audited in the SAME load: a failing end frame is discarded safely
    (fields cleared, file deleted — Auto-FLF2V degrades to the plain I2V
    route) and its verdict is tagged ``is_end_frame``. Returns one dict per
    audited frame, in scene order: ``{"scene_id", "pass", "defect",
    "reason"}`` (end-frame verdicts also carry ``"is_end_frame": True``).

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
                model,
                processor,
                path,
                scene,
                _FACELESS_SHOT_MARKERS,
                manifest.character_profiles,
            )
            results.append(verdict)
            if not verdict["pass"]:
                scene.image_status = "needs_redo"
            end_verdict = _audit_end_frame(
                model,
                processor,
                project_dir,
                scene,
                _FACELESS_SHOT_MARKERS,
                manifest.character_profiles,
            )
            if end_verdict is not None:
                results.append(end_verdict)
        if any(not verdict["pass"] for verdict in results):
            persist_manifest(project_dir, manifest)
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates: gc.collect()
        # first so the deleted references actually free their tensors.
        del model, processor
        _release_vram(uses_cuda)
    return results


# ---------------------------------------------------------------------------
# Clip-level auto-QA: three-frame video defect audit
# ---------------------------------------------------------------------------


def _clip_duration(path: Path) -> float:
    """Real duration in seconds via ffprobe (format container duration)."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()[-2000:]}")
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"ffprobe returned no duration for {path}") from exc


def _extract_clip_frames(
    clip_path: Path,
    temp_dir: Path,
    ratios: tuple[float, ...] = CLIP_AUDIT_FRAME_RATIOS,
) -> list[Path]:
    """One frame at each moment of ``ratios`` of the clip's OWN timeline.

    The seek runs on the clip's OWN timeline (:func:`_clip_duration`), never
    at source time, and lands in ``temp_dir`` (the caller's TemporaryDirectory
    cleans every frame up). ``ratios`` defaults to the standard three audit
    moments; the Bloque B detailed pass passes
    :data:`CLIP_AUDIT_FRAME_RATIOS_DETAILED` for denser coverage. Fails
    loudly: the caller treats an extraction failure as a fail-open pass,
    never as a defect.
    """
    duration = _clip_duration(clip_path)
    frames: list[Path] = []
    for index, ratio in enumerate(ratios):
        frame = temp_dir / f"frame_{index}.png"
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ratio * duration:.3f}",
            "-i",
            str(clip_path),
            "-frames:v",
            "1",
            str(frame),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg frame export failed: {result.stderr.strip()[-2000:]}"
            )
        if not frame.is_file():
            raise RuntimeError(
                f"ffmpeg frame export produced no file for {clip_path}"
            )
        frames.append(frame)
    return frames


def _clip_cast_portraits(project_dir: Path, scene: Scene) -> list[Path]:
    """The scene's cast portraits (``00_refs/<slug>_real.png``) that exist.

    Missing portraits are skipped silently: an uncast scene is audited on
    its three frames alone (the mid-clip defects are still judgeable), and
    a absent REF never blocks the audit.
    """
    portraits: list[Path] = []
    for slug in scene.character_refs:
        portrait = project_dir / "00_refs" / f"{slug}_real.png"
        if portrait.is_file():
            portraits.append(portrait)
    return portraits


def _clip_audit_context(
    scene: Scene,
    n_portraits: int,
    dialogue_engine: str = "tts",
    frame_ratios: tuple[float, ...] = CLIP_AUDIT_FRAME_RATIOS,
) -> str:
    """Mechanical image-order map so the inspector never guesses roles.

    Bloque B: when the scene carries a ``world_state`` contract, its facts
    ride the brief too — the detailed auditor judges the render against the
    manifest's ground truth (``world_state_mismatch``).
    """
    lines = [
        "Clip audit (ground truth from the manifest):",
        (
            f"- The clip casts {len(scene.character_refs)} character(s): "
            f"{', '.join(scene.character_refs) if scene.character_refs else '(none)'}."
        ),
    ]
    if dialogue_engine == "h3_native":
        # MiniMax H3 native-audio clips are MULTI-SHOT blocks: the model
        # authors the internal [Shot N] cuts itself, so a hard cut between
        # two audit frames is the INTENDED edit, never a
        # defect. The context tells the inspector up front; any surviving
        # ghost_cut verdict is suppressed mechanically in _audit_one_clip.
        lines.append(
            "- This clip is a MULTI-SHOT BLOCK: its internal cuts between "
            "shots are INTENTIONAL edits authored by the generation model. "
            "A hard cut between frames is NOT a ghost_cut defect — never "
            "report ghost_cut for this clip."
        )
    if n_portraits:
        lines.append(
            f"- The first {n_portraits} image(s) are the cast reference "
            "portrait(s), in character_refs order — ground-truth identity "
            "and wardrobe."
        )
    world = scene.world_state
    if world is not None:
        lines.append(
            "- WORLD CONTINUITY CONTRACT (ground truth — the clip MUST "
            "obey it; any contradiction is world_state_mismatch):"
        )
        if world.environment_zone:
            lines.append(f"  - Environment zone: {world.environment_zone}")
        for slug, state in sorted(world.characters.items()):
            facts = []
            if state.location:
                facts.append(f"location: {state.location}")
            facts.append(f"altitude: {state.altitude}")
            if state.form:
                facts.append(f"form: {state.form}")
            facts.append(
                f"weapon: {state.weapon}" if state.weapon else "weapon: unarmed"
            )
            if not state.on_screen:
                facts.append("OFF-SCREEN (must NOT be visibly rendered)")
            if state.facing:
                facts.append(f"facing: {state.facing}")
            lines.append(f"  - '{slug}': " + ", ".join(facts))
        if world.allies:
            lines.append(f"  - Allies (same side): {world.allies}")
        if world.opponents:
            lines.append(f"  - Opponents (fighting each other): {world.opponents}")
        if world.transition_delta:
            lines.append(
                f"  - Changed since the previous scene: {world.transition_delta}"
            )
    lines.append(
        f"- The remaining {len(frame_ratios)} images are frames "
        "of the SAME clip in playback order: "
        + ", ".join(f"{ratio:.0%}" for ratio in frame_ratios)
        + "."
    )
    return "\n".join(lines)


def _audit_one_clip(
    model: Any,
    processor: Any,
    project_dir: Path,
    scene: Scene,
    frames: list[Path],
    *,
    dialogue_engine: str = "tts",
    detailed: bool = False,
) -> dict[str, Any]:
    """One clip's frames -> one QC verdict dict.

    ONE inference per clip through :func:`_generate_for_images`: the cast
    portraits (when on disk) ride first, then the frames, with the strict
    audit verdict prompt (:data:`CLIP_AUDIT_PROMPT`, or
    :data:`CLIP_AUDIT_PROMPT_DETAILED` when ``detailed`` — the Bloque B
    world_state-aware six-frame critic).

    ``dialogue_engine="h3_native"`` suppresses ``ghost_cut`` verdicts:
    h3_native clips are multi-shot blocks whose internal cuts are intended
    edits (the context brief says so; a surviving verdict is flipped to a
    pass with the suppression noted, same shape as the keyframe
    exemptions). ``tts`` clips keep the full defect vocabulary.
    """
    portraits = _clip_cast_portraits(project_dir, scene)
    images = [*portraits, *frames]
    frame_ratios = (
        CLIP_AUDIT_FRAME_RATIOS_DETAILED if detailed else CLIP_AUDIT_FRAME_RATIOS
    )
    audit_prompt = CLIP_AUDIT_PROMPT_DETAILED if detailed else CLIP_AUDIT_PROMPT
    context = _clip_audit_context(
        scene,
        len(portraits),
        dialogue_engine=dialogue_engine,
        frame_ratios=frame_ratios,
    )
    text = _generate_for_images(
        model, processor, images, f"{context}\n\n{audit_prompt}"
    )
    parsed = _parse_audit_response(text, CLIP_AUDIT_DEFECTS)
    if (
        not parsed["pass"]
        and parsed["defect"] == "ghost_cut"
        and dialogue_engine == "h3_native"
    ):
        parsed = {
            **parsed,
            "pass": True,
            "defect": "none",
            "reason": (
                f"{parsed['reason']} (suppressed: h3_native clips are "
                "multi-shot blocks whose internal cuts are intentional)"
            ),
        }
    return {"scene_id": scene.scene_id, **parsed}


def audit_clips(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    no_unload: bool = False,
    detailed: bool = False,
) -> list[dict[str, Any]]:
    """Audit every existing clip with the local VLM (clip-level auto-QA).

    One VLM load (single VRAM handshake, same discipline as
    :func:`audit_keyframes`) reviews every scene whose ``clip_path`` exists
    on disk: ffmpeg extracts one frame at each audit moment of the clip's
    REAL duration into a TemporaryDirectory, and ONE inference per clip sees
    ``[cast portraits..., frames...]`` against the strict clip audit prompt
    (:data:`CLIP_AUDIT_DEFECTS` defect vocabulary). Failed clips are marked
    ``clip_status = "needs_redo"`` and the manifest is persisted so the next
    render stage re-animates exactly those clips with a fresh seed.

    Bloque B ``detailed=True`` switches to the six-frame world_state-aware
    critic: frames are extracted at
    :data:`CLIP_AUDIT_FRAME_RATIOS_DETAILED` moments, the prompt is
    :data:`CLIP_AUDIT_PROMPT_DETAILED` (adds ``world_state_mismatch``) and
    every scene's ``world_state`` contract rides the context brief. The
    default stays the historical three-frame / 20-55-85% audit.

    The audit FAILS OPEN everywhere: an unparseable JSON verdict passes, and
    a clip whose frames cannot be extracted (corrupt file, missing ffmpeg)
    passes with the failure noted in ``reason`` — auto-QA must never block
    the pipeline or trigger re-render loops over tooling hiccups. Scenes
    without a clip on disk are skipped; when vision is disabled
    (``VISION_ENABLED=false``) or no clip exists, the audit is a no-op
    returning ``[]``. ``model``/``processor`` may be injected as a pair
    (tests); when either is missing both load from ``settings.vision_model``.
    The model, the processor and the CUDA cache are always released — even
    when a clip raises — so the next GPU stage never inherits VRAM.

    Returns one dict per audited clip, in scene order: ``{"scene_id",
    "pass", "defect", "reason"}``.
    """
    from studio.comfy import persist_manifest  # lazy: heavy module, audit-only
    from studio.config import get_settings

    settings = settings or get_settings()
    if not settings.vision_enabled:
        return []
    targets: list[tuple[Scene, Path]] = []
    for scene in manifest.scenes:
        if not scene.clip_path:
            continue
        declared = Path(scene.clip_path)
        candidate = declared if declared.is_absolute() else project_dir / declared
        if candidate.is_file():
            targets.append((scene, candidate))
    if not targets:
        return []

    frame_ratios = (
        CLIP_AUDIT_FRAME_RATIOS_DETAILED if detailed else CLIP_AUDIT_FRAME_RATIOS
    )
    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    results: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="studio_clip_audit_") as temp_dir:
            for scene, clip_path in targets:
                try:
                    frames = _extract_clip_frames(
                        clip_path, Path(temp_dir), frame_ratios
                    )
                except (RuntimeError, OSError) as exc:
                    results.append(
                        {
                            "scene_id": scene.scene_id,
                            "pass": True,
                            "defect": "none",
                            "reason": (
                                "frame extraction failed; treated as pass "
                                f"(fail-open): {exc}"
                            ),
                        }
                    )
                    continue
                verdict = _audit_one_clip(
                    model,
                    processor,
                    project_dir,
                    scene,
                    frames,
                    dialogue_engine=manifest.dialogue_engine,
                    detailed=detailed,
                )
                results.append(verdict)
                if not verdict["pass"]:
                    scene.clip_status = "needs_redo"
            if any(not verdict["pass"] for verdict in results):
                persist_manifest(project_dir, manifest)
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates: gc.collect()
        # first so the deleted references actually free their tensors.
        del model, processor
        _release_vram(uses_cuda)
    return results


# ---------------------------------------------------------------------------
# Character-profile reconciliation (casting fidelity vs official references)
# ---------------------------------------------------------------------------

#: Strict audit prompt: the VLM compares ONE official reference image
#: against the manifest's casting sheet and answers with a single JSON
#: object. The current sheet rides the prompt so a wrong sheet (the
#: wiki-memory "gorilla" profile the levi_vs_beast run shipped) is shown
#: to the model that has to correct it. The prompt also carries the
#: character name and series context, and judges IDENTITY first
#: (``same_character`` — a Wiki logo/cosplay sheet is not the character)
#: plus candidate ``quality_score`` (1-5) so rejected refs can be replaced
#: by the best same-character web candidate (levi_vs_beast_v2). The v3 audit
#: showed the bare scale still let a distant action capture (tiny face) win:
#: the score now explicitly rewards close-ups/busts and penalizes full-body
#: long shots with tiny/occluded/blurry faces.
RECONCILE_PROMPT = (
    "You are auditing a live-action casting sheet for the anime character "
    "{name} (series: \"{series}\") against the OFFICIAL character reference "
    "image shown. FIRST judge identity: does the image actually show "
    "{name} and nobody else (same_character)? A Wiki logo, collage, cosplay "
    "photo, or a different character is NOT a valid reference even if it "
    "looks official. THEN describe ONLY what is literally visible in the "
    "image (build, apparent gender, face, hair, eyes, skin, distinguishing "
    "marks, non-human traits) and compare it with the current profile sheet "
    "below. If the sheet contradicts the reference (wrong species or build, "
    "wrong hair, wrong gender, invented traits), set discrepancy=true and "
    "rewrite the sheet from what the image literally shows. Also rate the "
    "image 1-5 for use as a casting reference: 5 = a clean, sharp, well-lit "
    "CLOSE-UP or bust where the facial features are clearly visible; 3-4 = a "
    "usable medium shot; 1-2 = a full-body long shot where the face is tiny, "
    "hidden by motion lines or smoke, or blurry (a distant action capture "
    "never outscores a close face portrait). Reply with ONE single JSON "
    "object and nothing "
    "else, matching exactly this structure: "
    '{{"same_character": true, "quality_score": 5, "apparent_gender": '
    '"male|female|non_human", "visual_traits": "3-8 short factual traits '
    'literally visible in the image", "discrepancy": false, '
    '"corrected_profile": ""}} — corrected_profile holds the rewritten '
    "sheet ONLY when discrepancy is true, empty string otherwise. Judge "
    "ONLY the reference image; never guess beyond what is literally "
    "visible.\n"
    "CURRENT PROFILE SHEET:\n{profile}"
)


def _parse_reconcile_response(text: str) -> dict[str, Any] | None:
    """Lenient extraction of the reconcile JSON verdict (fail-open).

    The first ``{...}`` block is extracted and parsed; anything unparseable
    returns ``None`` so a parser hiccup never rewrites a profile sheet.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is not None:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict) and "discrepancy" in data:
            return data
    return None


def _candidate_quality_score(verdict: dict[str, Any]) -> int:
    """Integer ``quality_score`` of one candidate verdict (missing/invalid -> 0).

    Booleans are rejected explicitly (``True`` is an ``int`` subclass): a
    missing or malformed score must never outrank a real 1-5 rating.
    """
    raw = verdict.get("quality_score")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0
    return int(raw)


def _portrait_is_current(refs_dir: Path, slug: str, refs: list[Path]) -> bool:
    """True when the live-action portrait exists and is at least as fresh as
    every base reference: nothing changed since the last cast, so the sheet
    audit (and the VRAM load it costs) can be skipped."""
    portrait = refs_dir / f"{slug}_real.png"
    if not portrait.is_file():
        return False
    portrait_mtime = portrait.stat().st_mtime
    return all(ref.stat().st_mtime <= portrait_mtime for ref in refs)


# Creature-profile guard (mahoraga_casting fix): the 8B VLM compares casting
# sheets against HUMAN expectations — a shikigami/titan/kaiju reference with
# no human face reads as "not the same character", and its
# ``corrected_profile`` invents a human head on non-human anatomy. When the
# Director's sheet itself declares a non-human creature, the VLM's identity
# and discrepancy verdicts are untrusted: the refs are NEVER rejected on
# ``same_character=False`` and the profile is NEVER rewritten (even with
# ``rewrite_profiles=True``). Deliberately narrower than
# :func:`studio.comfy._is_creature_profile`: this guard only protects the
# reconcile mutations, not the casting-prompt route.
_CREATURE_PROFILE_RE = re.compile(
    r"\b(non-human|non_human|monster|shikigami|titan|kaiju)\b", re.IGNORECASE
)


def _profile_declares_creature(profile: str) -> bool:
    """True when the Director's sheet declares a non-human creature."""
    return bool(_CREATURE_PROFILE_RE.search(profile or ""))


def reconcile_character_profiles(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    processor: Any | None = None,
    force: bool = False,
    no_unload: bool = False,
    characters: Sequence[str] | None = None,
    rewrite_profiles: bool = False,
) -> dict[str, dict[str, str]]:
    """Validate every profile sheet against the official references on disk.

    The Director writes ``character_profiles`` from anime-wiki memory; when
    the official references land in ``00_refs/`` afterwards, nothing ever
    checked the sheets against them (the levi_vs_beast run cast the Beast
    Titan from a "gorilla" sheet while the real settei sheet sat unused).
    One VLM load (single VRAM handshake, same discipline as
    :func:`audit_keyframes`; ``no_unload=True`` skips the Strata unload
    step) describes every reference of every character that HAS refs on
    disk and compares it with the sheet. The audit is ADVISORY by
    default: a discrepancy is REPORTED but never overwrites a non-empty
    sheet — only an EMPTY ``character_profiles`` entry is filled
    (``rewrite_profiles=True`` restores the legacy behavior: every
    discrepancy rewrites ``manifest.character_profiles[slug]`` in place;
    either way the manifest is persisted exactly once when something
    changed, and every report row carries ``profile_rewritten`` so the
    CLI can tell a real rewrite from an advisory finding).

    A sheet that declares a NON-HUMAN creature (``non-human``,
    ``non_human``, ``monster``, ``shikigami``, ``titan``, ``kaiju``) is
    never rejected and never rewritten: the 8B VLM compares references
    against human expectations and reads a faceless shikigami as "not the
    same character", then invents a human face in ``corrected_profile``
    (the mahoraga_casting defect). For creature sheets the identity
    verdict ``same_character=False`` is ignored (references are kept, no
    web re-fetch) and the ``corrected_profile`` is never applied — even
    with ``rewrite_profiles=True``.

    ``characters`` (display names or slugs, slug-normalized) narrows the
    audit to exactly those characters — ``studio cast --character X`` and
    ``cast_episode(character=X)` pass ``[character]`` so re-casting ONE
    character never re-audits the whole cast (a VLM load per reference of
    every character). ``None`` (default) audits every character with refs.

    The same VLM pass judges IDENTITY first (``same_character``): a Wiki
    logo, cosplay sheet or same-series stranger (the levi_vs_beast_v2
    defect) is rejected — every ref of the slug is deleted (never the cast
    ``*_real.*`` portrait, which :func:`find_character_refs` excludes by
    construction) and untrusted web candidates from
    :func:`studio.refs.search_web_ref_candidates` are judged with the SAME
    loaded VLM and the SAME prompt; the highest ``quality_score``
    same-character candidate is copied in as ``<slug>.jpg``. A wrong sheet
    is worse than none: when every candidate also fails identity,
    ``00_refs/`` is left empty for the slug. Unparseable VLM answers FAIL
    OPEN (the sheet is kept). Characters whose live-action ``*_real.png``
    portrait is at least as fresh as every base reference are SKIPPED unless
    ``force=True`` (nothing changed since the last cast — the clips-stage
    re-audit wasted a VLM load). Returns ``{slug: {"original_profile",
    "corrected_profile", "discrepancy", "observed_traits",
    "rejected_wrong_ref", "parse_error", "profile_rewritten"}}`` for the
    audited characters; a no-op ``{}`` when vision is disabled or no
    character has references.
    """
    from studio import refs as refs_module  # lazy: heavy module
    from studio.comfy import persist_manifest  # lazy: heavy module
    from studio.config import get_settings
    from studio.refs import find_character_refs
    from studio.schemas import slugify_name

    settings = settings or get_settings()
    if not settings.vision_enabled:
        return {}
    # Narrows the audit to the requested characters only (slug-normalized:
    # a display name and its slug both match). An explicit empty sequence
    # audits nobody — the caller asked for a specific subset.
    requested = (
        {slugify_name(item) for item in characters if item.strip()}
        if characters is not None
        else None
    )
    targets: list[tuple[str, str, str, list[Path]]] = []
    for name in manifest.characters:
        slug = slugify_name(name)
        if requested is not None and slug not in requested:
            continue
        refs = find_character_refs(project_dir / "00_refs", slug)
        if not refs:
            continue
        if not force and _portrait_is_current(project_dir / "00_refs", slug, refs):
            continue
        targets.append((slug, name, manifest.character_profiles.get(slug, ""), refs))
    if not targets:
        return {}
    global_series = manifest.anime_series or manifest.title

    uses_cuda = settings.vision_device.startswith("cuda")
    if uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)

    if model is None or processor is None:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    report: dict[str, dict[str, str]] = {}
    changed = False
    try:
        for slug, name, profile, refs in targets:
            # Creature guard (mahoraga_casting fix): a sheet declaring a
            # non-human creature is never identity-rejected and never
            # rewritten — see the docstring.
            creature = _profile_declares_creature(profile)
            # Cross-anime: a character listed in manifest.character_series is
            # judged against ITS OWN canon, not the episode-global series
            # (Gojo vs Saitama must never compare Saitama against JJK media).
            series = manifest.character_series.get(slug) or global_series
            observed: list[str] = []
            discrepancy = False
            corrected = ""
            rejected = False
            parse_failed = False
            prompt = RECONCILE_PROMPT.format(
                name=name,
                series=series,
                profile=profile.strip() or "(no profile sheet yet)",
            )
            for ref in refs:
                # RECONCILE_MAX_NEW_TOKENS (not MAX_NEW_TOKENS): the verdict
                # can carry a fully rewritten profile sheet, and the 120-token
                # description cap truncated the JSON mid-object whenever
                # discrepancy=true (the asta_yuno_vs_licht parse_error).
                verdict = _parse_reconcile_response(
                    _generate_for_images(
                        model,
                        processor,
                        [ref],
                        prompt,
                        max_new_tokens=RECONCILE_MAX_NEW_TOKENS,
                    )
                )
                if verdict is None:
                    # adult_gon_vs_meruem v2 fix 4a: fail-open still holds,
                    # but the failure is now VISIBLE — parse_error is stamped
                    # so the CLI can surface it instead of passing as OK.
                    parse_failed = True
                    continue  # fail-open: an unparseable answer never rewrites
                # Creature guard: a creature-declaring sheet is NEVER
                # identity-rejected — the VLM reads the missing human face
                # as "not the same character" (mahoraga_casting). The ref
                # stays and the verdict falls through to trait collection.
                if verdict.get("same_character", True) is False and not creature:
                    rejected = True
                    # Wrong character on disk (Wiki logo/cosplay/same-series
                    # stranger): drop every ref of the slug and re-fetch
                    # untrusted web candidates, judged with the SAME loaded
                    # VLM and the SAME prompt.
                    for stale in refs:
                        stale.unlink(missing_ok=True)
                    with tempfile.TemporaryDirectory() as cand_dir:
                        candidates = refs_module.search_web_ref_candidates(
                            name, context=series, dest_dir=Path(cand_dir)
                        )
                        best: tuple[int, Path, dict[str, Any]] | None = None
                        for cand in candidates:
                            cand_verdict = _parse_reconcile_response(
                                _generate_for_images(
                                    model,
                                    processor,
                                    [cand],
                                    prompt,
                                    max_new_tokens=RECONCILE_MAX_NEW_TOKENS,
                                )
                            )
                            if cand_verdict is None:
                                parse_failed = True  # fix 4a: visible failure
                                continue
                            if cand_verdict.get("same_character", True) is False:
                                continue  # another wrong face: never a candidate
                            score = _candidate_quality_score(cand_verdict)
                            if best is None or score > best[0]:
                                best = (score, cand, cand_verdict)
                        if best is not None:
                            _, winner_path, winner = best
                            shutil.copy2(
                                winner_path, project_dir / "00_refs" / f"{slug}.jpg"
                            )
                            traits = str(winner.get("visual_traits", "")).strip()
                            observed = [traits] if traits else []
                            candidate = str(winner.get("corrected_profile", "")).strip()
                            if winner.get("discrepancy") and candidate:
                                discrepancy = True
                                corrected = candidate
                    break  # the ref set was replaced by the candidate winner
                traits = str(verdict.get("visual_traits", "")).strip()
                if traits:
                    observed.append(traits)
                candidate = str(verdict.get("corrected_profile", "")).strip()
                if verdict.get("discrepancy") and candidate:
                    discrepancy = True
                    corrected = candidate
            # Advisory by default (mahoraga_casting fix): a discrepancy is
            # REPORTED but never overwrites a non-empty sheet — only an
            # EMPTY profile is filled. rewrite_profiles=True restores the
            # legacy overwrite. A creature-declaring sheet is NEVER
            # rewritten (the VLM's corrected_profile invents a human face
            # on non-human anatomy), even with rewrite_profiles=True.
            will_rewrite = bool(
                discrepancy
                and not creature
                and (rewrite_profiles or not profile.strip())
            )
            report[slug] = {
                "original_profile": profile,
                "corrected_profile": corrected or profile,
                "discrepancy": "true" if discrepancy else "false",
                "observed_traits": "; ".join(observed),
                "rejected_wrong_ref": "true" if rejected else "false",
                # adult_gon_vs_meruem v2 fix 4a: an unparseable VLM answer is
                # no longer silent — the CLI prints parse_error per character.
                "parse_error": "true" if parse_failed else "false",
                # Whether the sheet was ACTUALLY rewritten: the CLI prints
                # "corrected" only for a real rewrite, so an advisory
                # discrepancy never masquerades as a correction.
                "profile_rewritten": "true" if will_rewrite else "false",
            }
            if will_rewrite:
                manifest.character_profiles[slug] = corrected
                changed = True
        if changed:
            persist_manifest(project_dir, manifest)
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates: gc.collect()
        # first so the deleted references actually free their tensors.
        del model, processor
        _release_vram(uses_cuda)
    return report
