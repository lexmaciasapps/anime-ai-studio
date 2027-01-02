"""ComfyUI client: dynamic workflow patching, universal casting, and renders.

The three real workflow exports under ``workflows/`` are patched **in memory**
(``copy.deepcopy``); the on-disk JSON is never mutated. REST goes through httpx
(``/upload/image``, ``/prompt``, ``/history/{id}``, ``/view``); progress is
best-effort observed over ComfyUI's WebSocket, with ``/history`` polling as the
authoritative completion signal and fallback.

Pipeline stages:

- **A. Casting** (:func:`cast_characters`): anime reference(s) — settei
  turnaround sheet, multi-angle photos or a single portrait — -> live-action
  portrait via Qwen Edit and the universal casting prompt.
- **B. Keyframes** (:func:`render_images`): scenes with ``character_refs`` go
  through Qwen Edit (1-3 characters); scenes without references go through
  Z-Image-Turbo text-to-image.
- **C. Clips** (:func:`render_clips`): Wan 2.2 image-to-video animation, with
  an optional HQ mode (``hq=True``: 20 steps, CFG 3.5, no 4-step LoRAs).
- **C2. VACE v2v clips** (:func:`render_clips` + :func:`patch_vace_workflow`):
  in ``v2v_mode`` projects, scenes whose source segment is on disk animate
  through Wan VACE over the source segment (Bloque 7).
- **D. Soundtrack** (:func:`render_music`): original ACE-Step 1.5 music bed.
- **E. Foley** (:func:`render_foley`): per-clip MMAudio sound design (Bloque 6).
"""

from __future__ import annotations

import asyncio
import copy
import html
import json
import random
import re
import shutil
import subprocess
import time
import uuid
import warnings
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple

import httpx
import websockets.asyncio.client
from PIL import Image
from websockets.exceptions import WebSocketException

from studio.config import Settings, get_settings
from studio.refs import ensure_character_refs, find_character_refs
from studio.schemas import CharacterStateSpec, ProjectManifest, Scene, slugify_name

QWEN_WORKFLOW = "qwen_edit_api.json"
Z_IMAGE_WORKFLOW = "z_image_turbo_api.json"
WAN_WORKFLOW = "wan22_i2v_api.json"
ACE_STEP_WORKFLOW = "ace_step_music_api.json"
MMAUDIO_WORKFLOW = "mmaudio_api.json"
#: Bloque 7: Wan VACE video-to-video workflow (source segment -> live-action clip).
WAN_VACE_WORKFLOW = "wan_vace_v2v_api.json"
#: Wan 2.2 First-Last-Frame-to-Video workflow (start keyframe -> end keyframe).
WAN_FLF2V_WORKFLOW = "wan22_flf2v_api.json"
#: MiniMax H3 FL2VA workflow (keyframe -> clip with a NATIVE stereo audio track).
MINIMAX_H3_WORKFLOW = "minimax_h3_fl2va_api.json"
#: MiniMax H3 Ref2VA workflow (1-3 reference portraits -> clip with a NATIVE
#: stereo audio track: multi-character scenes animate the cast portraits
#: directly, no keyframe and no Qwen Edit face-fusion in between).
MINIMAX_H3_REF2VA_WORKFLOW = "minimax_h3_ref2va_api.json"
#: MiniMax H3 Continuum EZ workflow (ComfyUI-H3-Continuum-EZ custom node):
#: ONE long continuous reel rendered from a timeline_json (schema 1) — the
#: whole episode rides a single queued run instead of per-scene clips.
CONTINUUM_WORKFLOW = "minimax_h3_continuum_api.json"
#: FASE B pre-vis: OPTIONAL depth-control workflow that consumes the NumPy
#: Z-buffer depth maps (00_previs/scene_XX_depth.png) as a ControlNet-style
#: spatial condition. NEVER mandatory: when the JSON is not installed the
#: keyframe render proceeds on the numeric Framing directives alone.
DEPTH_CONTROL_WORKFLOW = "depth_control_api.json"
#: Neural clip upscale: OPTIONAL RealESRGAN x2 pass over rendered clips
#: (LoadVideo -> GetVideoComponents -> UpscaleModelLoader ->
#: ImageUpscaleWithModel -> CreateVideo -> SaveVideo). NEVER mandatory: when
#: the JSON is not installed ``upscale_clips`` returns [] and the assembly
#: rides the native-resolution clips unchanged.
VIDEO_UPSCALE_WORKFLOW = "video_upscale_api.json"

#: FASE B depth-ControlNet model patches (Z-Image-Turbo-Fun-Controlnet-Union
#: 2.1, 8-step route): ``depth_mode`` selects one for the workflow's
#: ``ModelPatchLoader`` node — "lite" is the distilled sheet the shipped
#: workflow installs by default, "full" the full-quality variant.
DEPTH_MODEL_PATCHES: dict[str, str] = {
    "lite": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps.safetensors",
    "full": "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors",
}

# Z-Image-Turbo native keyframe resolution (the spec pins environment shots to it).
Z_IMAGE_WIDTH = 720
Z_IMAGE_HEIGHT = 1280
# Z-Image-Turbo landscape resolution for 16:9 reels (Bloque 6).
Z_IMAGE_LANDSCAPE_WIDTH = 1280
Z_IMAGE_LANDSCAPE_HEIGHT = 720
# Wan 2.2 I2V clip defaults (vertical 9:16).
WAN_WIDTH = 576
WAN_HEIGHT = 1024
# Wan 2.2 HQ mode (Bloque 6): full-resolution 20-step route for 9:16; 16:9
# transposes the pair (1280x720).
WAN_HQ_WIDTH = 720
WAN_HQ_HEIGHT = 1280

# MiniMax H3 native clip size (~0.41 MP): exact multiples of 32 for 9:16 —
# H3 crashes on any size that is not a multiple of 32. 16:9 transposes the
# pair (864x480). The HQ route scales this base through the workflow's
# native latent upscale (factor 1.5), so the base stays hq-independent.
H3_WIDTH = 480
H3_HEIGHT = 864

#: MiniMax H3 native multi-shot block ceiling (seconds): H3 renders ONE clip
#: as a native multi-shot block of up to 15.0 s (Seedance 2.0 / Kling 3.0-
#: style joint direction), so narration-derived clip lengths may run well
#: past the Wan 2.2 single-pass cap. The Wan routes keep the 6.0 s default.
H3_MAX_CLIP_SEC = 15.0

#: MiniMax H3 Ref2VA reference budget (validated on RTX 5090): up to 9
#: uploaded references ride the ``ref_image_0..8`` slots — the cast portraits
#: first, then the optional headless body sheet and the optional environment
#: anchor plate. Both Ref2VA patchers, ``render_h3_script`` and
#: ``_ref2va_scene_refs`` honor this cap.
REF2VA_MAX_REFS = 9


class _Ref2VAPreset(NamedTuple):
    """One validated Ref2VA checkpoint preset: the checkpoint file plus the
    sampler/scheduler/steps it was validated with, so a preset render is
    independent of whatever the on-disk workflow JSON happens to carry."""

    unet_name: str
    steps_full: int
    steps_lora: int
    sampler_name: str
    scheduler: str


#: Ref2VA model presets: ``h3_model="workflow"`` (default) renders whatever
#: ``workflows/minimax_h3_ref2va_api.json`` carries; a preset pins the UNet
#: AND its validated sampler/scheduler/steps — the patcher rewrites
#: UNETLoader, KSamplerSelect, BasicScheduler and the Int (Full) /
#: Int (Lightning LoRA) step primitives BEFORE the distilled-turbo guard
#: reads ``unet_name``. prism ("prism") and singularity ("turbofusion")
#: carry distillation markers, so their turbo LoRA stays OFF on BOTH
#: routes; nvfp4 has no marker and follows the hq contract (fast route =
#: 4-step turbo LoRA, HQ = 20 full steps).
REF2VA_MODELS: dict[str, _Ref2VAPreset] = {
    "prism": _Ref2VAPreset(
        unet_name="PRISM_DMAD_PDMD_int8.safetensors",
        steps_full=8,
        steps_lora=4,
        sampler_name="euler",
        scheduler="beta",
    ),
    "nvfp4": _Ref2VAPreset(
        unet_name="minimax_h3_ref2va_pruned_nvfp4.safetensors",
        steps_full=20,
        steps_lora=4,
        sampler_name="res_multistep",
        scheduler="simple",
    ),
    "singularity": _Ref2VAPreset(
        unet_name=(
            "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_"
            "TurboFusion8s_pruned_int8_convrot.safetensors"
        ),
        steps_full=8,
        steps_lora=4,
        sampler_name="euler",
        scheduler="beta",
    ),
}

#: Continuum model presets: the ONLY difference between the two presets is
#: ``unet_name`` plus the BlockSparseAttention selection — fasth3 rides VSA
#: (keep 10%), prism rides Sol-Attn (tau 1.3, dense blocks "0,1"); every
#: other node (sigma shift, attention backend, VAEs, text encoder) is the
#: same file on both routes.
CONTINUUM_MODELS: dict[str, str] = {
    "fasth3": "fasth3_omniref_8step_pruned_int8_convrot.safetensors",
    "prism": "PRISM_DMAD_PDMD_int8.safetensors",
}

#: Continuum reference registry: the timeline node pins EXACTLY nine
#: reference slots (the node's own hard cap, independent of Ref2VA's).
CONTINUUM_MAX_REFS = 9

#: Continuum hard limits validated by the node's plan.py (mirrored here so
#: the reel fails before any upload or GPU work): 1-16 shots, 2..600 s per
#: shot, 3600 s total, 7.5 s auto-split chunks, 0.3 MP studio resolution.
CONTINUUM_MAX_SHOTS = 16
CONTINUUM_MIN_SHOT_SECONDS = 2.0
CONTINUUM_MAX_SHOT_SECONDS = 600.0
CONTINUUM_MAX_TIMELINE_SECONDS = 3600.0
CONTINUUM_CHUNK_SECONDS = 7.5
CONTINUUM_MEGAPIXELS = 0.3
CONTINUUM_FPS = 24

#: Client-side deadline for the ONE continuum run: a chunked long reel is
#: the longest job in the pipeline, so the default 900 s wait is too tight.
CONTINUUM_RENDER_TIMEOUT = 7200.0

#: Bloque 7: Wan VACE v2v clip sizes. 9:16 stays 544x960 (fast) / 720x1280
#: (HQ); 16:9 transposes the pair (960x544 / 1280x720).
VACE_WIDTH = 544
VACE_HEIGHT = 960
VACE_HQ_WIDTH = 720
VACE_HQ_HEIGHT = 1280

#: Bloque 7: Wan VACE latent length bounds at 16 fps (25-81 frames).
VACE_MIN_FRAMES = 25
VACE_MAX_FRAMES = 81

#: Bloque 7: 35mm live-action reinforcement prepended to every scene's
#: motion_prompt on the VACE positive text encoder.
VACE_MOTION_PREFIX = (
    "35mm live-action movie footage, photorealistic human performers, gritty "
    "realistic skin texture, cinematic chiaroscuro lighting, shot for shot over "
    "the source segment's exact motion: "
)

# MMAudio per-clip foley (Bloque 6): the negative guard keeps any music/voice
# out of the foley bed; the foley lands next to the narration in 03_audio/.
# adult_gon_vs_meruem v3: the second clause names the sharp artifacts the bed
# kept hallucinating (steam hiss, kettle whistle, applause, machine-gun
# bursts) — every one of them pierces the -14 LUFS mix.
MMAUDIO_NEGATIVE_PROMPT = (
    "music, voice, speech, talking, singing, bird chirps, chirping, tweeting, "
    "whistling, screeching, high-pitched tonal artifacts, steam hiss, "
    "kettle whistle, sharp screech, applause, clapping, machine gun, "
    "repetitive clicking, static noise"
)
FOLEY_SUBDIR = "03_audio"

# HQ Wan route pinned by :func:`patch_wan_i2v_workflow` (harness node titles):
# with the master "Enable 4steps LoRA?" boolean OFF every ComfySwitchNode takes
# its on_false branch, so these on_false primitives are pinned to the HQ values.
_HQ_SWITCH_TITLES = {
    "Switch (Steps)": 20,
    "Switch (CFG)": 3.5,
    "Switch (Split Step)": 10,
}
_HQ_MASTER_TITLE = "Enable 4steps LoRA?"

# ACE-Step 1.5 original soundtrack bed (Bloque 5).
BGM_SUBDIR = "03_audio"
BGM_BASENAME = "bgm"
#: The soundtrack bed is never shorter than this; assemble loops/trims it to the reel.
MUSIC_MIN_DURATION = 45.0
#: Extra seconds of bed over the reel's total duration when auto-sizing the length.
MUSIC_TAIL_SEC = 10.0

_MAX_REF_IMAGES = 3
_CLONE_ID_START = 1000
_RENDER_ERRORS = (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError)

# Universal live-action casting prompt (EXACT wording; negative prompt stays "").
# 100% neutral after real GPU tests: no trap words (hair colors, skin tones,
# tattoos, glasses) the model could paint onto characters that lack them;
# original marks and skin tone are preserved "exactly as drawn in picture 1",
# whatever the character's ethnicity. The framing clause (head-and-shoulders,
# no hands/weapons over the face) constrains composition, never appearance —
# it came from the levi_vs_beast run where blades blocked the face. The
# "pose," fidelity token was dropped in the levi_vs_beast_v3 audit: it
# contradicted that clean studio framing. Cinema v7 (adult_gon_vs_meruem):
# the texture sentence names the SURFACES of picture 1 (skin, chitin, fur,
# armor, hair, fabric) instead of generic "skin pores / hair strands / fabric
# texture" — the old wording told the model to GROW human surfaces over
# creature ones, contradicting the canonical-headgear clause — and the
# "(no hood covering the hair)" parenthetical is gone with it.
# --- Character-fidelity anchor (adult_gon_vs_meruem v2 fix 2) ---
# The Director's image_prompt may still guess traits (a mane, invented
# wardrobe). Before the scene prompt, the character keyframe route LEADS with
# this anchor so the uploaded cast pictures are named as the only identity
# truth, with the explicit never-hallucinate guards.
_FIDELITY_ANCHOR_TAIL = (
    "never alter species, invent manes/fur/hair, or replace clothing. "
)


def _cast_fidelity_anchor(n_refs: int) -> str:
    """Build the character-fidelity anchor for ``n_refs`` cast pictures.

    1 ref -> "picture 1's exact face ..."; 2-3 refs -> the plural wording.
    Hairstyles stay plural for multi-reference prompts.
    """
    if n_refs <= 1:
        faces = "picture 1's exact face"
        hairstyle = "hairstyle/headgear"
    elif n_refs == 2:
        faces = "picture 1 and picture 2's exact faces"
        hairstyle = "hairstyles/headgear"
    else:
        faces = "picture 1, picture 2 and picture 3's exact faces"
        hairstyle = "hairstyles/headgear"
    return (
        f"Use {faces}, apparent age, skin color, head structure, "
        f"{hairstyle}, and canonical wardrobe verbatim; "
        f"{_FIDELITY_ANCHOR_TAIL}"
    )


def _cast_wardrobe_anchor(scene_image_prompt: str, n_refs: int) -> str:
    """Full prompt reinforcement: the fidelity anchor, skipped when the scene
    prompt already contains it (a ``--scene N`` re-render of an already
    reinforced prompt must not duplicate it)."""
    if (
        "exact face, apparent age, skin color" in scene_image_prompt
        or "exact faces, apparent age, skin color" in scene_image_prompt
    ):
        return ""
    return _cast_fidelity_anchor(n_refs)


CASTING_PROMPT = (
    "Convert the 2D anime illustration in picture 1 into an ultra-photorealistic "
    "live-action film photograph. Strictly preserve every exact visual detail "
    "shown in picture 1 without adding, altering, or erasing anything: keep the "
    "exact hairstyle and hair color, exact eye color, exact skin tone, "
    "exact facial expression, accessories, clothing, any original facial marks, "
    "exact apparent age (keep youthful faces young without adding wrinkles or "
    "aging), and exact non-human or human skin color uniformly across face, "
    "neck, and body (never shift colored skin to peach human skin) exactly as "
    "drawn in picture 1. Only replace the 2D flat "
    "cel-shaded drawing style with realistic live-action surface textures "
    "matching picture 1 verbatim (preserve the exact head silhouette, "
    "hairstyle, skin color, eye covering, and clothing collar shown in "
    "picture 1 without adding any unshown elements), shot on 85mm cinema "
    "lens with crisp neutral lighting. "
    "Frame as a clean forward-facing head-and-shoulders casting portrait "
    "with the full head and canonical headgear or hairstyle clearly visible, "
    "no hands blocking the face, and no weapons or blades held in front of "
    "the face or neck."
)

# Settei casting prefix: when the first reference is an official studio
# turnaround model sheet, Qwen Edit must cross-reference every angle drawn on
# it (EXACT wording; negative prompt stays "").
SETTEI_CASTING_PREFIX = (
    "Picture 1 is an official anime studio turnaround model sheet (settei) "
    "showing this exact character from front, profile, and three-quarter "
    "angles. Cross-reference all facial angles, hair flow, nose bridge, "
    "jawline, markings, and costume details on the turnaround sheet to "
    "synthesize one single ultra-photorealistic live-action portrait "
    "facing forward. "
)

# Multi-angle casting prefix: 2-3 photos of the SAME character from different
# camera angles; Qwen Edit must triangulate the true 3D structure instead of
# hallucinating (EXACT wording; negative prompt stays ""). The skin-fidelity
# clause is load-bearing: anime references never carry moles/freckles, and
# without it Qwen Edit mints blemish artifacts on the cheeks.
MULTI_ANGLE_CASTING_PREFIX = (
    "Picture 1 and picture 2 show the exact same character from different "
    "camera angles. Cross-reference all reference pictures to capture "
    "their true 3D facial bone structure, eyes, nose bridge, and "
    "hairstyle without hallucinating. Keep the skin perfectly faithful to "
    "the references: an even, flawless clear complexion - never add moles, "
    "freckles, spots, blemishes, or birthmarks; only natural anatomical "
    "shading such as the deep tear-trough creases under the eyes. "
)

# v2v overlay-erase clause: v2v casting references are frames of the SOURCE
# VIDEO, which carry the episode's burned-in subtitles/captions (gon_vs_pitou_
# v4: "Tenía razón..." landed on Neferpitou's chest portrait because
# CASTING_PROMPT says "without adding, altering, or erasing anything" and
# never asked for the subtitles to be removed). Appended by
# :func:`_casting_prompt` ONLY for v2v projects, where the reference is a
# video frame; CASTING_PROMPT itself stays verbatim-neutral for every other
# reference source (web references, settei sheets, manual photos).
_OVERLAY_ERASE_CLAUSE = (
    " Remove and cleanly erase any burned-in subtitle text, captions, or "
    "watermarks at the bottom."
)

# Live-Action Actor-First casting prompt: when a NON-v2v project has NO anime
# reference on disk but the Director wrote a ``character_profiles`` sheet,
# Z-Image-Turbo casts the actor from TEXT ONLY — a clean studio headshot,
# head and shoulders only (the identity reference for every keyframe). The
# sheet describes face/apparent gender/apparent age/hair/eyes and the
# UPPER-BODY garment only, so legwear never leaks into the face portrait.
# ``{profile}`` is the Director sheet for that character.
PROFILE_CASTING_PROMPT = (
    "Ultra-photorealistic 35mm cinema casting headshot portrait, "
    "head and shoulders only, facing forward, neutral dark studio "
    "background, crisp soft studio key light, natural realistic human "
    "proportions, natural-sized human eyes, realistic skin pores and "
    "real hair strands. Follow the character sheet EXACTLY as written: "
    "keep the exact apparent age the sheet states (youthful faces stay "
    "young - never add wrinkles, lines, or aged features), the exact "
    "hair color and hairstyle, the exact eye color, the exact skin tone, "
    "and any facial mark the sheet describes - without adding, removing, "
    "or altering any feature and without beautifying or idealizing the "
    "face. Character: {profile}"
)

# Creature casting prompts (mahoraga_casting fix): when the Director's sheet
# declares a NON-HUMAN creature (shikigami/titan/kaiju/...), the human
# head-and-shoulders framing of CASTING_PROMPT makes Qwen Edit draw a human
# face UNDER the creature anatomy (Mahoraga cast with a young-man head on a
# wheel-shaped shikigami body). These prompts keep the reference's full
# silhouette and non-human anatomy verbatim. EXACT wording; the settei /
# multi-angle prefixes and the fidelity anchor compose around them as usual.
CREATURE_CASTING_PROMPT = (
    "Convert the 2D anime illustration in picture 1 into an ultra-photorealistic "
    "35mm dark-fantasy creature photograph. The subject is a NON-HUMAN "
    "creature: strictly preserve the full upper-body silhouette, the exact "
    "non-human head and facial anatomy (skull shape, eye arrangement or "
    "absence of eyes, mouth, mandibles, horns), the exact body proportions, "
    "skin color and texture, and every appendage, wing, wheel, halo, limb "
    "and weapon shown in picture 1 verbatim, without adding, altering, or "
    "erasing anything. NEVER invent a human face, human eyes, or a human "
    "head-and-shoulders anatomy: keep whatever non-human anatomy picture 1 "
    "shows exactly as drawn, and only replace the 2D flat cel-shaded "
    "drawing style with realistic live-action surface textures, shot on "
    "35mm cinema lens with crisp dramatic lighting."
)

# Text-only creature casting (the Z-Image-Turbo Actor-First route): the
# non-anatomical sibling of :data:`CREATURE_CASTING_PROMPT` — same
# non-human preservation contract, ``{profile}`` carries the sheet.
PROFILE_CREATURE_CASTING_PROMPT = (
    "Ultra-photorealistic 35mm dark-fantasy creature photograph, full upper "
    "body, facing forward, neutral dark studio background, crisp soft "
    "cinematic key light, realistic skin and surface textures. The subject "
    "is a NON-HUMAN creature: follow the character sheet EXACTLY as written "
    "- keep the exact non-human head and facial anatomy, the exact body "
    "proportions, skin color, and every appendage, wing, wheel, halo, limb "
    "and weapon the sheet describes - without adding, removing, or altering "
    "any feature, and NEVER invent a human face, human eyes, or human "
    "anatomy. Character: {profile}"
)

# Creature token set for the casting route — deliberately wider than
# vision._CREATURE_PROFILE_RE (which only guards the reconcile mutations):
# "creature" and "eyeless" also mark a sheet whose portrait must keep its
# non-human silhouette (faceless specters, eyeless shikigami).
_CREATURE_PROFILE_RE = re.compile(
    r"\b(non[-_ ]human|shikigami|monster|creature|kaiju|titan|eyeless)\b",
    re.IGNORECASE,
)


def _is_creature_profile(profile: str) -> bool:
    """True when the Director's sheet declares a non-human creature.

    The casting route reads it to swap :data:`CASTING_PROMPT` /
    :data:`PROFILE_CASTING_PROMPT` for their creature counterparts: the
    human head-and-shoulders framing would otherwise draw a human face on
    non-human anatomy (the mahoraga_casting defect)."""
    return bool(_CREATURE_PROFILE_RE.search(profile or ""))


# Multi-state casting prompt: picture 1 is the base character's cast portrait
# (00_refs/<base>_real.png) and ONLY {state_prompt} is applied — the identity,
# bone structure, apparent age and the 35mm casting style of picture 1 are
# preserved verbatim (a state that re-cast the whole face would desync every
# keyframe referencing the same character). Rendered through Qwen Edit at the
# fixed portrait framing with V2V_SAFE_NEGATIVE (the portrait must stay
# photorealistic; see :func:`cast_character_states`).
STATE_CASTING_PROMPT = (
    "Apply ONLY this state change to the character portrait in picture 1: "
    "{state_prompt}. Preserve the exact facial identity, bone structure, "
    "apparent age, skin tone and the ultra-photorealistic 35mm casting "
    "style of picture 1 — do NOT alter anything the state change does not "
    "explicitly mention. Ultra-photorealistic 35mm cinema casting headshot "
    "portrait, head and shoulders only, facing forward, neutral dark "
    "studio background, crisp soft studio key light, natural realistic "
    "human proportions."
)


@dataclass(frozen=True)
class CastResult:
    """Outcome for one character casting."""

    name: str
    status: str  # "cast" | "skipped" | "failed"
    path: Path | None = None
    detail: str = ""


@dataclass(frozen=True)
class SceneRenderResult:
    """Outcome for one scene in a render stage."""

    scene_id: int
    status: str  # "rendered" | "skipped" | "failed"
    path: Path | None = None
    detail: str = ""


# ---------------------------------------------------------------------------
# Workflow loading and node discovery
# ---------------------------------------------------------------------------


def _workflow_dir() -> Path:
    """Repo-root ``workflows/`` when importable, else the cwd-relative one."""
    candidate = Path(__file__).resolve().parents[2] / "workflows"
    if candidate.is_dir():
        return candidate
    return Path("workflows")


def load_workflow(name: str) -> dict[str, Any]:
    """Load a ComfyUI API-format workflow JSON by file name (fresh dict)."""
    path = _workflow_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"workflow not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def music_workflow_path() -> Path | None:
    """Path to the ACE-Step 1.5 workflow JSON, or None when it is not installed."""
    path = _workflow_dir() / ACE_STEP_WORKFLOW
    return path if path.is_file() else None


def mmaudio_workflow_path() -> Path | None:
    """Path to the MMAudio foley workflow JSON, or None when not installed."""
    path = _workflow_dir() / MMAUDIO_WORKFLOW
    return path if path.is_file() else None


def vace_workflow_path() -> Path | None:
    """Path to the Wan VACE v2v workflow JSON, or None when not installed."""
    path = _workflow_dir() / WAN_VACE_WORKFLOW
    return path if path.is_file() else None


def flf2v_workflow_path() -> Path | None:
    """Path to the Wan 2.2 FLF2V workflow JSON, or None when not installed."""
    path = _workflow_dir() / WAN_FLF2V_WORKFLOW
    return path if path.is_file() else None


def minimax_h3_workflow_path() -> Path | None:
    """Path to the MiniMax H3 FL2VA workflow JSON, or None when not installed."""
    path = _workflow_dir() / MINIMAX_H3_WORKFLOW
    return path if path.is_file() else None


def minimax_h3_ref2va_workflow_path() -> Path | None:
    """Path to the MiniMax H3 Ref2VA workflow JSON, or None when not installed."""
    path = _workflow_dir() / MINIMAX_H3_REF2VA_WORKFLOW
    return path if path.is_file() else None


def continuum_workflow_path() -> Path | None:
    """Path to the MiniMax H3 Continuum EZ workflow JSON, or None when not installed."""
    path = _workflow_dir() / CONTINUUM_WORKFLOW
    return path if path.is_file() else None


def depth_control_workflow_path() -> Path | None:
    """Path to the optional FASE B depth-control workflow JSON, or None.

    The pre-vis depth maps are useful without this workflow (the numeric
    Framing directives are stamped into every image prompt either way),
    so a missing file is never an error: callers simply skip the depth pass.
    """
    path = _workflow_dir() / DEPTH_CONTROL_WORKFLOW
    return path if path.is_file() else None


def video_upscale_workflow_path() -> Path | None:
    """Path to the optional RealESRGAN clip-upscale workflow JSON, or None.

    The neural upscale is a pure quality upgrade: when the JSON is not
    installed the pipeline keeps the native-resolution clips and the
    assembly is unchanged, so a missing file is never an error.
    """
    path = _workflow_dir() / VIDEO_UPSCALE_WORKFLOW
    return path if path.is_file() else None


def find_nodes_by_class(workflow: dict[str, Any], class_type: str) -> list[str]:
    """Node ids whose ``class_type`` matches, in workflow order."""
    return [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict) and node.get("class_type") == class_type
    ]


def find_nodes_by_title(workflow: dict[str, Any], title: str) -> list[str]:
    """Node ids whose ``_meta.title`` matches exactly."""
    return [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict) and (node.get("_meta") or {}).get("title") == title
    ]


def _require_single(workflow: dict[str, Any], class_type: str) -> str:
    ids = find_nodes_by_class(workflow, class_type)
    if len(ids) != 1:
        raise ValueError(f"expected exactly one {class_type} node, found {len(ids)}")
    return ids[0]


def _link_target(value: Any) -> str | None:
    """Return the node id of a ``[node_id, slot]`` input link, or ``None``."""
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
        return value[0]
    return None


def _prune_unreachable_nodes(workflow: dict[str, Any]) -> dict[str, Any]:
    """Drop every node no ``Save*`` node transitively consumes.

    Patchers can orphan whole subgraphs: bypassing a ``ResolutionSelector``
    with literal sizes leaves the selector (and any helper chain only it
    referenced, e.g. the H3 workflow's scale/size pair) unreachable. Keeping
    dead nodes only confuses ComfyUI logs and debugging, so the pruned graph
    retains exactly the nodes on a path from an input to a save node.
    """
    roots = [
        node_id
        for node_id, node in workflow.items()
        if isinstance(node, dict)
        and str(node.get("class_type", "")).startswith("Save")
    ]
    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        node_id = stack.pop()
        if node_id in reachable or node_id not in workflow:
            continue
        reachable.add(node_id)
        for value in (workflow[node_id].get("inputs") or {}).values():
            target = _link_target(value)
            if target is not None:
                stack.append(target)
    return {node_id: node for node_id, node in workflow.items() if node_id in reachable}


def _workflow_ancestors(workflow: dict[str, Any], node_id: str) -> set[str]:
    """Every transitive upstream node id of ``node_id`` (excluding itself).

    Walks ALL input links (not just ``model``) — any input of any upstream
    node can feed the target. Workflow patchers use it to stay acyclic:
    splicing a new node between a source and its consumers is only safe
    when a consumer is not itself a transitive input of that source
    (rewiring an ancestor would close a dependency cycle and ComfyUI
    rejects the graph with "Dependency cycle detected").
    """
    ancestors: set[str] = set()
    stack = [node_id]
    while stack:
        current = stack.pop()
        node = workflow.get(current)
        if not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            target = _link_target(value)
            if target is not None and target not in ancestors:
                ancestors.add(target)
                stack.append(target)
    return ancestors


def _trace_to_class(
    workflow: dict[str, Any], node_id: str, input_key: str, target_class: str
) -> str | None:
    """Follow ``input_key`` links until a node of ``target_class`` is found.

    Intermediate conditioning-transform nodes are traversed via their
    ``conditioning`` input (e.g. FluxKontextMultiReferenceLatentMethod).
    """
    seen: set[str] = set()
    current, key = node_id, input_key
    while current not in seen:
        seen.add(current)
        node = workflow.get(current)
        if not isinstance(node, dict):
            return None
        link = _link_target((node.get("inputs") or {}).get(key))
        if link is None:
            return None
        target = workflow.get(link)
        if not isinstance(target, dict):
            return None
        if target.get("class_type") == target_class:
            return link
        current, key = link, "conditioning"
    return None


def qwen_text_encode_nodes(workflow: dict[str, Any]) -> tuple[str, str]:
    """Return ``(positive_id, negative_id)`` TextEncodeQwenImageEditPlus ids."""
    ksampler = _require_single(workflow, "KSampler")
    positive = _trace_to_class(
        workflow, ksampler, "positive", "TextEncodeQwenImageEditPlus"
    )
    negative = _trace_to_class(
        workflow, ksampler, "negative", "TextEncodeQwenImageEditPlus"
    )
    if positive is None or negative is None:
        raise ValueError("could not trace the Qwen Edit positive/negative text encoders")
    return positive, negative


def z_image_text_encode_nodes(workflow: dict[str, Any]) -> tuple[str, str]:
    """Return ``(positive_id, negative_id)`` CLIPTextEncode ids."""
    ksampler = _require_single(workflow, "KSampler")
    positive = _trace_to_class(workflow, ksampler, "positive", "CLIPTextEncode")
    negative = _trace_to_class(workflow, ksampler, "negative", "CLIPTextEncode")
    if positive is None or negative is None:
        raise ValueError("could not trace the Z-Image positive/negative text encoders")
    return positive, negative


def wan_prompt_nodes(workflow: dict[str, Any]) -> tuple[str, str]:
    """Return ``(positive_id, negative_id)`` CLIPTextEncode ids via WanImageToVideo."""
    i2v = _require_single(workflow, "WanImageToVideo")
    inputs = workflow[i2v].get("inputs") or {}
    positive = _link_target(inputs.get("positive"))
    negative = _link_target(inputs.get("negative"))
    if positive is None or negative is None:
        raise ValueError("WanImageToVideo has no positive/negative conditioning links")
    return positive, negative


def wan_flf2v_nodes(workflow: dict[str, Any]) -> tuple[str, str]:
    """Return ``(positive_id, negative_id)`` CLIPTextEncode ids via
    ``WanFirstLastFrameToVideo`` (the FLF2V conditioning node)."""
    flf2v = _require_single(workflow, "WanFirstLastFrameToVideo")
    inputs = workflow[flf2v].get("inputs") or {}
    positive = _link_target(inputs.get("positive"))
    negative = _link_target(inputs.get("negative"))
    if positive is None or negative is None:
        raise ValueError(
            "WanFirstLastFrameToVideo has no positive/negative conditioning links"
        )
    return positive, negative


# ---------------------------------------------------------------------------
# Dynamic workflow patching (deepcopy only: on-disk JSONs are never mutated)
# ---------------------------------------------------------------------------


def _next_clone_id(workflow: dict[str, Any]) -> str:
    candidate = _CLONE_ID_START
    while str(candidate) in workflow:
        candidate += 1
    return str(candidate)


def patch_qwen_edit_workflow(
    workflow: dict[str, Any],
    *,
    uploaded_images: list[str],
    prompt: str,
    negative_prompt: str = "",
    seed: int | None = None,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Patch the Qwen Edit workflow for 1-3 uploaded reference images.

    The first image feeds the existing ``LoadImage`` (reaching ``image1`` through
    ``FluxKontextImageScale``); each additional image clones a ``LoadImage`` node
    with a fresh id and wires ``[clone_id, 0]`` into ``image2``/``image3`` of ALL
    ``TextEncodeQwenImageEditPlus`` nodes (positive AND negative).

    When BOTH ``width`` and ``height`` are given (the keyframe routes pin the
    output latent to the reel geometry — adult_gon_vs_meruem v2: vertical
    reference frames leaked their aspect into 16:9 reels), an
    ``EmptySD3LatentImage`` node with a fresh id is injected and EVERY
    ``KSampler`` is rewired to ``[latent_id, 0]``. With either size ``None``
    the workflow's historical VAEEncode latent path stays untouched (100%
    backward compatible — the v2v and end-frame callers keep the defaults).
    """
    count = len(uploaded_images)
    if not 1 <= count <= _MAX_REF_IMAGES:
        raise ValueError(
            f"Qwen Edit accepts between 1 and {_MAX_REF_IMAGES} reference images, got {count}"
        )
    patched = copy.deepcopy(workflow)

    primary = _require_single(patched, "LoadImage")
    patched[primary]["inputs"]["image"] = uploaded_images[0]

    clone_ids: list[str] = []
    for name in uploaded_images[1:]:
        clone_id = _next_clone_id(patched)
        patched[clone_id] = {"class_type": "LoadImage", "inputs": {"image": name}}
        clone_ids.append(clone_id)

    positive, negative = qwen_text_encode_nodes(patched)
    patched[positive]["inputs"]["prompt"] = prompt
    patched[negative]["inputs"]["prompt"] = negative_prompt
    for slot, clone_id in enumerate(clone_ids, start=2):
        key = f"image{slot}"
        patched[positive]["inputs"][key] = [clone_id, 0]
        patched[negative]["inputs"][key] = [clone_id, 0]

    if width is not None and height is not None:
        latent_id = _next_clone_id(patched)
        patched[latent_id] = {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        }
        for ksampler_id in find_nodes_by_class(patched, "KSampler"):
            patched[ksampler_id]["inputs"]["latent_image"] = [latent_id, 0]

    if seed is not None:
        patched[_require_single(patched, "KSampler")]["inputs"]["seed"] = seed
    return patched


def patch_z_image_workflow(
    workflow: dict[str, Any],
    *,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
) -> dict[str, Any]:
    """Patch Z-Image-Turbo for a pure environment keyframe (text-to-image)."""
    patched = copy.deepcopy(workflow)
    positive, negative = z_image_text_encode_nodes(patched)
    patched[positive]["inputs"]["text"] = prompt
    patched[negative]["inputs"]["text"] = negative_prompt
    latent = _require_single(patched, "EmptySD3LatentImage")
    patched[latent]["inputs"]["width"] = width
    patched[latent]["inputs"]["height"] = height
    patched[_require_single(patched, "KSampler")]["inputs"]["seed"] = seed
    return patched


def _trace_conditioning(
    workflow: dict[str, Any], node_id: str, input_key: str, target_class: str
) -> str | None:
    """Follow ``input_key`` links through ControlNet nodes until ``target_class``.

    Like :func:`_trace_to_class`, intermediate conditioning nodes are
    traversed via their ``conditioning`` input — but ``ControlNetApply`` /
    ``ControlNetApplyAdvanced`` nodes first offer the SAME-polarity branch
    (``positive`` / ``negative``) and only then fall back to ``conditioning``
    (the plain ``ControlNetApply`` shape, which carries a single conditioning
    link for both polarities).
    """
    seen: set[str] = set()
    current, key = node_id, input_key
    while current not in seen:
        seen.add(current)
        node = workflow.get(current)
        if not isinstance(node, dict):
            return None
        link = _link_target((node.get("inputs") or {}).get(key))
        if link is None:
            return None
        target = workflow.get(link)
        if not isinstance(target, dict):
            return None
        if target.get("class_type") == target_class:
            return link
        if target.get("class_type") in ("ControlNetApply", "ControlNetApplyAdvanced"):
            t_inputs = target.get("inputs") or {}
            next_key = next(
                (
                    candidate
                    for candidate in (key, "conditioning")
                    if _link_target(t_inputs.get(candidate)) is not None
                ),
                None,
            )
            if next_key is None:
                return None
            current, key = link, next_key
            continue
        current, key = link, "conditioning"
    return None


def depth_control_text_encode_nodes(workflow: dict[str, Any]) -> tuple[str, str]:
    """Return ``(positive_id, negative_id)`` CLIPTextEncode ids for a
    depth-ControlNet workflow: KSampler -> ControlNetApply[Advanced] -> encoders.
    """
    ksampler = _require_single(workflow, "KSampler")
    positive = _trace_conditioning(workflow, ksampler, "positive", "CLIPTextEncode")
    negative = _trace_conditioning(workflow, ksampler, "negative", "CLIPTextEncode")
    if positive is None or negative is None:
        raise ValueError(
            "could not trace the depth-ControlNet positive/negative text encoders"
        )
    return positive, negative


def patch_depth_control_workflow(
    workflow: dict[str, Any],
    *,
    depth_image: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    seed: int,
    strength: float | None = None,
    model_patch: str | None = None,
) -> dict[str, Any]:
    """Patch a ControlNet Depth workflow for a FASE B pre-vis depth map.

    Purely structural — zero hard-coded node ids, every node located by class
    or ``_meta.title``:

    * the depth ``LoadImage`` is the one whose ``_meta.title`` contains
      "depth" (case-insensitive), else the unique ``LoadImage`` node;
    * an ``ImageScale`` node fed by that depth ``LoadImage`` is resized to
      the reel geometry (the raw depth sheet must land at the same size as
      the latent — critical for 16:9, where a 720x1280 sheet has to become
      1280x720);
    * the positive/negative ``CLIPTextEncode`` nodes are traced from the
      ``KSampler`` through ``ControlNetApply``/``ControlNetApplyAdvanced``
      (or wired straight into it, as the shipped Z-Image depth workflow);
    * ``EmptySD3LatentImage`` (or ``EmptyLatentImage``) is resized to the
      reel geometry;
    * ``model_patch`` (when given) replaces the ``ModelPatchLoader`` node's
      ``name`` — the depth-ControlNet sheet the workflow applies;
    * ``strength`` is written only when given AND a ControlNet node exists
      (``ControlNetApply`` / ``ControlNetApplyAdvanced`` /
      ``QwenImageDiffsynthControlnet``; a workflow without ControlNet keeps
      its own defaults);
    * the seed lands on the ``KSampler``.

    The input workflow is never mutated (deepcopy discipline).
    """
    patched = copy.deepcopy(workflow)

    depth_nodes = [
        node_id
        for node_id, node in patched.items()
        if isinstance(node, dict)
        and node.get("class_type") == "LoadImage"
        and "depth" in str((node.get("_meta") or {}).get("title", "")).lower()
    ]
    depth_id = depth_nodes[0] if depth_nodes else _require_single(patched, "LoadImage")
    patched[depth_id]["inputs"]["image"] = depth_image

    # The depth LoadImage usually feeds an ImageScale node: resize THAT node
    # to the reel geometry as well, or the depth sheet stays at its native
    # size and the ControlNet condition no longer matches the latent.
    for node in patched.values():
        if (
            isinstance(node, dict)
            and node.get("class_type") == "ImageScale"
            and _link_target((node.get("inputs") or {}).get("image")) == depth_id
        ):
            node["inputs"]["width"] = width
            node["inputs"]["height"] = height

    positive, negative = depth_control_text_encode_nodes(patched)
    patched[positive]["inputs"]["text"] = prompt
    patched[negative]["inputs"]["text"] = negative_prompt

    latent_ids = find_nodes_by_class(patched, "EmptySD3LatentImage") or find_nodes_by_class(
        patched, "EmptyLatentImage"
    )
    if latent_ids:
        patched[latent_ids[0]]["inputs"]["width"] = width
        patched[latent_ids[0]]["inputs"]["height"] = height

    if model_patch is not None:
        patch_loader_ids = find_nodes_by_class(patched, "ModelPatchLoader")
        if patch_loader_ids:
            patched[patch_loader_ids[0]]["inputs"]["name"] = model_patch

    if strength is not None:
        apply_ids = (
            find_nodes_by_class(patched, "ControlNetApply")
            + find_nodes_by_class(patched, "ControlNetApplyAdvanced")
            + find_nodes_by_class(patched, "QwenImageDiffsynthControlnet")
        )
        for apply_id in apply_ids:
            if "strength" in (patched[apply_id].get("inputs") or {}):
                patched[apply_id]["inputs"]["strength"] = strength

    patched[_require_single(patched, "KSampler")]["inputs"]["seed"] = seed
    return patched


def _apply_wan_hq_mode(patched: dict[str, Any]) -> None:
    """Pin the Wan 2.2 workflow to the full-quality (non-turbo) route, in place.

    Three layers of defence, all structural (node titles, never hard-coded ids):

    1. the master ``PrimitiveBoolean`` "Enable 4steps LoRA?" is forced OFF, so
       every ``ComfySwitchNode`` takes its on_false branch (raw UNET loaders,
       20 steps, CFG 3.5, split at step 10);
    2. both 4-step ``LoraLoaderModelOnly`` strengths are zeroed anyway;
    3. the on_false Steps/CFG/Split-Step primitives are pinned to 20 / 3.5 / 10.
    """
    for node_id in find_nodes_by_class(patched, "PrimitiveBoolean"):
        title = (patched[node_id].get("_meta") or {}).get("title")
        if title == _HQ_MASTER_TITLE:
            patched[node_id]["inputs"]["value"] = False
    for node_id in find_nodes_by_class(patched, "LoraLoaderModelOnly"):
        lora_name = str((patched[node_id].get("inputs") or {}).get("lora_name", ""))
        if "4steps" in lora_name or "lightx2v" in lora_name:
            patched[node_id]["inputs"]["strength_model"] = 0.0
    for node_id in find_nodes_by_class(patched, "ComfySwitchNode"):
        title = (patched[node_id].get("_meta") or {}).get("title")
        if title not in _HQ_SWITCH_TITLES:
            continue
        target = _link_target((patched[node_id].get("inputs") or {}).get("on_false"))
        if target is not None and target in patched:
            patched[target]["inputs"]["value"] = _HQ_SWITCH_TITLES[title]


#: Motion-drift guards appended to the Wan negative prompt from the scene's
#: motion_prompt. Wan 2.2 hallucinates motion nobody asked for: a cheerful
#: grin on a dead or tense face, a corpse sitting up. The guards are English
#: negative tokens, appended ONLY when the motion_prompt does not already ask
#: for that expression/motion, so the workflow's own negative base is kept.
_SMILE_REQUEST_WORDS = ("smil", "laugh", "grin", "cheerful")
_MOTIONLESS_REQUEST_WORDS = ("motionless", "corpse", "dead", "lying", "unconscious")
_ANTI_SMILE_GUARD = (
    ", smiling, grinning, laughing, cheerful happy expression, "
    "wide open laughing mouth"
)
_ANTI_MOTION_GUARD = ", sitting up, standing up, lifting head, waking up, moving body"


def _wan_motion_negative_guards(motion_prompt: str) -> str:
    """Negative-prompt suffix suppressing Wan's motion drift for this scene.

    - No smile/laugh words in the request -> append the anti-smile guard
      (Wan otherwise grins on dead or tense faces).
    - Motionless/dead/lying words in the request -> append the anti-motion
      guard (Wan otherwise makes the body sit up, lift its head or wake up).
    """
    lowered = motion_prompt.lower()
    guards = ""
    if not any(word in lowered for word in _SMILE_REQUEST_WORDS):
        guards += _ANTI_SMILE_GUARD
    if any(word in lowered for word in _MOTIONLESS_REQUEST_WORDS):
        guards += _ANTI_MOTION_GUARD
    return guards


def _append_wan_negative_guards(
    patched: dict[str, Any], negative_id: str, motion_prompt: str
) -> None:
    """Append the motion-drift guards to one Wan negative CLIPTextEncode, in place."""
    guards = _wan_motion_negative_guards(motion_prompt)
    if not guards:
        return
    inputs = patched[negative_id].get("inputs")
    if not isinstance(inputs, dict):
        return
    inputs["text"] = str(inputs.get("text", "")) + guards


def _finish_wan_clip_patch(
    patched: dict[str, Any], *, duration_sec: float, seed: int, hq: bool
) -> None:
    """Duration value, HQ mode and the active KSamplerAdvanced seed, in place.

    Shared tail of the Wan 2.2 I2V and FLF2V patchers: the single
    ``Float (Duration)`` node drives the latent length through the workflow's
    own math chain, ``hq=True`` pins the Bloque 6 cinema route, and only the
    active (``add_noise='enable'``) sampler receives the seed.
    """
    duration_ids = find_nodes_by_title(patched, "Float (Duration)")
    if len(duration_ids) != 1:
        raise ValueError(
            f"expected one 'Float (Duration)' node, found {len(duration_ids)}"
        )
    patched[duration_ids[0]]["inputs"]["value"] = duration_sec

    if hq:
        _apply_wan_hq_mode(patched)

    active = [
        node_id
        for node_id in find_nodes_by_class(patched, "KSamplerAdvanced")
        if (patched[node_id].get("inputs") or {}).get("add_noise") == "enable"
    ]
    if len(active) != 1:
        raise ValueError(
            "expected exactly one active KSamplerAdvanced (add_noise='enable'), "
            f"found {len(active)}"
        )
    patched[active[0]]["inputs"]["noise_seed"] = seed


def patch_wan_i2v_workflow(
    workflow: dict[str, Any],
    *,
    image: str,
    motion_prompt: str,
    width: int,
    height: int,
    duration_sec: float,
    seed: int,
    hq: bool = False,
) -> dict[str, Any]:
    """Patch Wan 2.2 I2V for one animated clip.

    Only the active ``KSamplerAdvanced`` (``add_noise='enable'``) gets the seed.
    The workflow's own negative base is preserved and EXTENDED with the
    motion-drift guards (:func:`_wan_motion_negative_guards`): an anti-smile
    token block unless the motion_prompt asks for a smile, and an anti-motion
    token block when the motion_prompt describes a motionless/dead/lying body
    (Wan 2.2 otherwise grins on dead faces and animates corpses).

    ``hq=True`` selects the Bloque 6 cinema-quality route: the 4-step
    acceleration LoRAs are disabled (strength 0 and the master switch OFF), the
    sampler runs 20 steps at CFG 3.5 with the noise split at step 10.
    """
    patched = copy.deepcopy(workflow)
    patched[_require_single(patched, "LoadImage")]["inputs"]["image"] = image

    positive, negative = wan_prompt_nodes(patched)
    patched[positive]["inputs"]["text"] = motion_prompt
    _append_wan_negative_guards(patched, negative, motion_prompt)

    i2v = _require_single(patched, "WanImageToVideo")
    patched[i2v]["inputs"]["width"] = width
    patched[i2v]["inputs"]["height"] = height

    _finish_wan_clip_patch(patched, duration_sec=duration_sec, seed=seed, hq=hq)
    return patched


def patch_wan_flf2v_workflow(
    workflow: dict[str, Any],
    *,
    image: str,
    end_image: str,
    motion_prompt: str,
    width: int,
    height: int,
    duration_sec: float,
    seed: int,
    hq: bool = False,
) -> dict[str, Any]:
    """Patch the Wan 2.2 First-Last-Frame-to-Video workflow for one clip.

    Mirrors :func:`patch_wan_i2v_workflow` but the clip is animated from the
    START keyframe to the END keyframe: ``image`` lands on the LoadImage wired
    into ``WanFirstLastFrameToVideo.start_image`` and ``end_image`` on the one
    wired into ``end_image`` (traced structurally, never by hard-coded id).
    The motion-drift negative guards and the shared duration/HQ/seed tail are
    identical to the I2V route.
    """
    patched = copy.deepcopy(workflow)
    flf2v = _require_single(patched, "WanFirstLastFrameToVideo")
    flf2v_inputs = patched[flf2v].get("inputs") or {}
    start_id = _link_target(flf2v_inputs.get("start_image"))
    end_id = _link_target(flf2v_inputs.get("end_image"))
    if start_id is None or end_id is None:
        raise ValueError(
            "WanFirstLastFrameToVideo needs start_image/end_image links to "
            "LoadImage nodes"
        )
    patched[start_id]["inputs"]["image"] = image
    patched[end_id]["inputs"]["image"] = end_image

    positive, negative = wan_flf2v_nodes(patched)
    patched[positive]["inputs"]["text"] = motion_prompt
    _append_wan_negative_guards(patched, negative, motion_prompt)

    patched[flf2v]["inputs"]["width"] = width
    patched[flf2v]["inputs"]["height"] = height

    _finish_wan_clip_patch(patched, duration_sec=duration_sec, seed=seed, hq=hq)
    return patched


def vace_frame_length(duration_sec: float) -> int:
    """Wan VACE latent length for a segment: 16 fps, clamped to 25-81 frames."""
    return max(VACE_MIN_FRAMES, min(VACE_MAX_FRAMES, round(duration_sec * 16) + 1))


def patch_vace_workflow(
    workflow: dict[str, Any],
    *,
    video: str,
    image: str,
    motion_prompt: str,
    width: int,
    height: int,
    duration_sec: float,
    seed: int,
    hq: bool = False,
) -> dict[str, Any]:
    """Patch the Wan VACE v2v workflow for one source-segment clip (Bloque 7).

    ``LoadVideo`` receives the uploaded source segment (``seg_XX.mp4``),
    ``LoadImage`` the rendered keyframe (fed to ``WanVaceToVideo`` as
    ``reference_image``), the positive ``CLIPTextEncode`` the scene's
    ``motion_prompt`` with the 35mm live-action reinforcement prefix, and
    ``WanVaceToVideo`` the target size and the 16 fps frame count
    (:func:`vace_frame_length`, clamped to 25-81 frames).

    ``hq=True`` disables the CausVid 4-step acceleration LoRA (both strengths
    zeroed — this workflow has no master-switch primitive) and runs the
    ``KSampler`` at 20 steps / CFG 6.0; ``hq=False`` keeps the workflow's fast
    defaults untouched (4 steps, CFG 1.0, CausVid LoRA active).
    """
    patched = copy.deepcopy(workflow)
    patched[_require_single(patched, "LoadVideo")]["inputs"]["file"] = video
    patched[_require_single(patched, "LoadImage")]["inputs"]["image"] = image

    vace = _require_single(patched, "WanVaceToVideo")
    patched[vace]["inputs"]["width"] = width
    patched[vace]["inputs"]["height"] = height
    patched[vace]["inputs"]["length"] = vace_frame_length(duration_sec)
    positive = _link_target((patched[vace].get("inputs") or {}).get("positive"))
    if positive is None:
        raise ValueError("WanVaceToVideo has no positive conditioning link")
    patched[positive]["inputs"]["text"] = VACE_MOTION_PREFIX + motion_prompt

    ksampler = _require_single(patched, "KSampler")
    patched[ksampler]["inputs"]["seed"] = seed
    if hq:
        patched[ksampler]["inputs"]["steps"] = 20
        patched[ksampler]["inputs"]["cfg"] = 6.0
        for node_id in find_nodes_by_class(patched, "LoraLoader"):
            patched[node_id]["inputs"]["strength_model"] = 0.0
            patched[node_id]["inputs"]["strength_clip"] = 0.0
    return patched


def patch_minimax_h3_workflow(
    workflow: dict[str, Any],
    *,
    image: str,
    motion_prompt: str,
    width: int,
    height: int,
    duration_sec: float,
    seed: int,
    hq: bool = False,
    end_image: str | None = None,
    upscale: bool | None = None,
) -> dict[str, Any]:
    """Patch the MiniMax H3 FL2VA workflow for one uploaded keyframe clip.

    The workflow is a two-pass cascade: a base ``MiniMaxH3ImageToVideo`` pass
    and a refine pass that re-denoises a latent-upscaled version. The
    ``ResolutionSelector`` picks the size for the base pass and feeds the
    refine upscale math; this patcher BYPASSES it: the base pass takes literal
    width/height ints (normalized to multiples of 32 — H3 crashes on any
    other size), and the refine math chain is pinned to the same base size.
    ``hq`` drives the cascade's turbo master switch (fast route = 8-step
    turbo LoRA, HQ route = 20 steps without the LoRA, mirrors the Wan
    ``--hq`` contract). ``upscale`` DECOUPLES the cascade's native latent
    upscale from ``hq``: ``None`` follows ``hq`` (HQ switches it ON at
    factor 1.5 — ~704x1280 refine pass; the fast route keeps it OFF,
    factor flattened to 1.0, refine at base size); ``True``/``False`` force
    the upscale independently; the now-orphaned selector/helper nodes are
    pruned.

    ``duration_sec`` pins the "Float (duration)" primitive (the workflow math
    derives the frame count from it) and ``seed`` pins the ``RandomNoise``
    seed.

    ``end_image`` enables Auto-FLF2V: the single ``LoadImage`` is cloned and
    the clone's output is wired as ``last_frame`` on BOTH i2v nodes, so the
    clip interpolates from the first to the last frame. MiniMax H3 generates
    NATIVE stereo audio in the same pass — there is no negative-prompt node
    (the prompt is inline on the i2v nodes) and no separate audio sampler.
    """
    patched = copy.deepcopy(workflow)
    i2v_nodes = find_nodes_by_class(patched, "MiniMaxH3ImageToVideo")
    if len(i2v_nodes) != 2:
        raise ValueError(
            f"expected exactly 2 MiniMaxH3ImageToVideo nodes, found {len(i2v_nodes)}"
        )
    for node_id in i2v_nodes:
        patched[node_id]["inputs"]["prompt"] = motion_prompt

    # H3 requires sizes that are EXACT multiples of 32 (any other size
    # crashes the backend): normalize both passes to the nearest multiple,
    # floored at 64.
    width = max(64, round(int(width) / 32) * 32)
    height = max(64, round(int(height) / 32) * 32)

    # Size bypass: the base pass (its width link points at the ResolutionSelector)
    # takes literal ints; the refine pass keeps its math link but the math is
    # pinned to the base size, so the whole cascade renders at the requested size.
    selector_ids = find_nodes_by_class(patched, "ResolutionSelector")
    selector_id = selector_ids[0] if selector_ids else None
    for node_id in i2v_nodes:
        if selector_id is not None and _link_target(patched[node_id]["inputs"].get("width")) == selector_id:
            patched[node_id]["inputs"]["width"] = int(width)
            patched[node_id]["inputs"]["height"] = int(height)
            continue
        for key, size in (("width", width), ("height", height)):
            math_id = _link_target(patched[node_id]["inputs"].get(key))
            if math_id is not None and math_id in patched:
                patched[math_id]["inputs"]["values.a"] = int(size)
    # Two-pass cascade control: an explicit ``upscale`` DECOUPLES the NATIVE
    # latent upscale from the HQ route (None follows hq: HQ switches it ON at
    # factor 1.5 -> ~704x1280 refine pass; the fast route keeps it OFF with
    # the factor flattened to 1.0, refine at base size).
    enable_upscale = bool(hq) if upscale is None else bool(upscale)
    factor_ids = find_nodes_by_title(patched, "Float (upscale factor)")
    if len(factor_ids) == 1:
        patched[factor_ids[0]]["inputs"]["value"] = 1.5 if enable_upscale else 1.0
    upscale_ids = find_nodes_by_title(patched, "Boolean (enable latent upscale)")
    if len(upscale_ids) == 1:
        patched[upscale_ids[0]]["inputs"]["value"] = enable_upscale

    duration_ids = find_nodes_by_title(patched, "Float (duration)")
    if len(duration_ids) != 1:
        raise ValueError(
            f"expected exactly one 'Float (duration)' node, found {len(duration_ids)}"
        )
    patched[duration_ids[0]]["inputs"]["value"] = float(duration_sec)

    noise_id = _require_single(patched, "RandomNoise")
    patched[noise_id]["inputs"]["noise_seed"] = int(seed)

    turbo_ids = find_nodes_by_title(patched, "Boolean (Turbo mode)")
    if len(turbo_ids) != 1:
        raise ValueError(
            f"expected exactly one 'Boolean (Turbo mode)' node, found {len(turbo_ids)}"
        )
    # Fast route keeps the 8-step turbo LoRA ON; HQ runs the full 20-step base.
    patched[turbo_ids[0]]["inputs"]["value"] = not hq

    # Keyframe wiring: the start image feeds the existing LoadImage; an end
    # image clones it (Auto-FLF2V) and both i2v nodes take the clone as last_frame.
    load_id = _require_single(patched, "LoadImage")
    patched[load_id]["inputs"]["image"] = image
    if end_image is not None:
        clone_id = _next_clone_id(patched)
        clone = copy.deepcopy(patched[load_id])
        clone["inputs"]["image"] = end_image
        patched[clone_id] = clone
        for node_id in i2v_nodes:
            patched[node_id]["inputs"]["last_frame"] = [clone_id, 0]

    return _prune_unreachable_nodes(patched)


def patch_minimax_h3_ref2va_workflow(
    workflow: dict[str, Any],
    *,
    ref_images: list[str],
    prompt: str,
    width: int,
    height: int,
    duration_sec: float,
    seed: int,
    hq: bool = False,
    upscale: bool | None = None,
    h3_model: str = "workflow",
    sigma_shift_video: float | None = None,
    sigma_shift_audio: float | None = None,
) -> dict[str, Any]:
    """Patch the MiniMax H3 Ref2VA workflow for 1-9 uploaded references.

    Ref2VA is the FL2VA sibling that casts DIRECTLY from reference images:
    the ``MiniMaxH3ReferenceToVideo`` node takes ``ref_image_0..8`` (the
    ``<Picture 1..9>`` slots the prompt references), so multi-character
    combat scenes animate the ``00_refs/*_real.png`` cast portraits with no
    keyframe and no Qwen Edit face-fusion. The mp4 again carries the NATIVE
    stereo audio track H3 generates with the video.

    Wiring (mirrors :func:`patch_minimax_h3_workflow`'s contract):

    - ``ref_images`` (1-9 server-side upload names, capped at
      :data:`REF2VA_MAX_REFS`): the first references reuse the workflow's
      existing ``LoadImage`` nodes; each additional one clones a
      ``LoadImage`` with a fresh id. Stale ``ref_images.*`` keys from the
      validated JSON are cleaned first, so the wired slots always match the
      reference count exactly.
    - ``prompt`` lands on the ``PrimitiveStringMultiline`` the i2v node's
      ``prompt`` link points at (``inputs["value"]``).
    - ``width``/``height`` BYPASS the ``ResolutionSelector``: the base pass
      takes literal ints normalized to exact multiples of 32 (floored at 64
      — H3 crashes on any other size), and the refine cascade's
      ``ComfyMathExpression`` chain (traced from
      ``MiniMaxH3LatentUpscaleWithModel``) is pinned to the same base size;
      the orphaned selector is pruned.
    - ``duration_sec`` pins the "Float (Duration)" primitive (capital D,
      unlike FL2VA's lowercase "Float (duration)"); ``seed`` pins the
      ``RandomNoise`` seed.
    - ``hq`` drives the turbo master switch: fast route = "Boolean (Turbo
      mode)" ON (4-step turbo LoRA); HQ route = turbo OFF (full 20-step
      base). Checkpoints with distillation/turbo already baked in (a
      ``unet_name`` containing "prism", "turbofusion" or "fasth3",
      case-insensitive) keep the turbo switch OFF on BOTH routes.
      ``upscale`` DECOUPLES the latent upscale from ``hq``: ``None``
      follows ``hq`` (HQ = latent upscale ON at factor 1.5, fast route OFF
      at factor 1.0); ``True``/``False`` force it independently.
    - ``h3_model`` selects the Ref2VA checkpoint preset: ``"workflow"``
      (default) keeps whatever the on-disk JSON carries;
      ``"prism"``/``"nvfp4"``/``"singularity"`` (:data:`REF2VA_MODELS`)
      pin the UNet plus its validated sampler/scheduler/steps, so the
      render no longer depends on the disk state.
    - ``sigma_shift_video``/``sigma_shift_audio`` (Bloque A) inject a
      ``MiniMaxH3SigmaShift`` node ONLY when at least one value is provided
      (the validated JSON carries none by default). The injection is
      structural — no hardcoded node ids: the switch feeding the terminal
      sampling pair (BasicScheduler/BasicGuider) is spliced behind ONE
      injected shift node, rewiring ONLY that switch's downstream consumers
      that are NOT transitive inputs of it (rewiring an ancestor — e.g.
      ``MiniMaxH3ContextWindows``, which reads a different switch feeding
      the source — closes a dependency cycle and ComfyUI rejects the graph).
      A provided value of ``None`` falls back to the continuum template
      defaults (video 12.0, audio 3.0); a workflow that ALREADY carries a
      ``MiniMaxH3SigmaShift`` node gets its shift values set instead of
      stacking a second node.
    """
    if not 1 <= len(ref_images) <= REF2VA_MAX_REFS:
        raise ValueError(
            f"Ref2VA needs between 1 and {REF2VA_MAX_REFS} reference images, "
            f"got {len(ref_images)}"
        )
    patched = copy.deepcopy(workflow)
    r2v_id = _require_single(patched, "MiniMaxH3ReferenceToVideo")
    r2v_inputs = patched[r2v_id]["inputs"]

    # Prompt: the i2v node's prompt link points at a PrimitiveStringMultiline.
    prompt_id = _link_target(r2v_inputs.get("prompt"))
    if prompt_id is None or prompt_id not in patched:
        raise ValueError("MiniMaxH3ReferenceToVideo has no prompt link")
    patched[prompt_id]["inputs"]["value"] = prompt

    # H3 requires sizes that are EXACT multiples of 32 (any other size
    # crashes the backend): normalize, floored at 64.
    width = max(64, round(int(width) / 32) * 32)
    height = max(64, round(int(height) / 32) * 32)

    # Size bypass: the base pass (its width link points at the ResolutionSelector)
    # takes literal ints; the refine math chain (traced from the latent-upscale
    # node) is pinned to the same base size, so the whole cascade renders at
    # the requested size and the selector becomes an unreachable orphan.
    selector_ids = find_nodes_by_class(patched, "ResolutionSelector")
    selector_id = selector_ids[0] if selector_ids else None
    if selector_id is not None and _link_target(r2v_inputs.get("width")) == selector_id:
        r2v_inputs["width"] = int(width)
        r2v_inputs["height"] = int(height)
    for upscale_id in find_nodes_by_class(patched, "MiniMaxH3LatentUpscaleWithModel"):
        for key, size in (("width", width), ("height", height)):
            math_id = _link_target(patched[upscale_id]["inputs"].get(key))
            if math_id is not None and math_id in patched:
                patched[math_id]["inputs"]["values.a"] = int(size)

    # Two-pass cascade control (same contract as the FL2VA patcher): an
    # explicit ``upscale`` DECOUPLES the latent upscale from the HQ route.
    enable_upscale = bool(hq) if upscale is None else bool(upscale)
    factor_ids = find_nodes_by_title(patched, "Float (upscale factor)")
    if len(factor_ids) == 1:
        patched[factor_ids[0]]["inputs"]["value"] = 1.5 if enable_upscale else 1.0
    upscale_ids = find_nodes_by_title(patched, "Boolean (enable latent upscale)")
    if len(upscale_ids) == 1:
        patched[upscale_ids[0]]["inputs"]["value"] = enable_upscale

    duration_ids = find_nodes_by_title(patched, "Float (Duration)")
    if len(duration_ids) != 1:
        raise ValueError(
            f"expected exactly one 'Float (Duration)' node, found {len(duration_ids)}"
        )
    patched[duration_ids[0]]["inputs"]["value"] = float(duration_sec)

    noise_id = _require_single(patched, "RandomNoise")
    patched[noise_id]["inputs"]["noise_seed"] = int(seed)

    turbo_ids = find_nodes_by_title(patched, "Boolean (Turbo mode)")
    if len(turbo_ids) != 1:
        raise ValueError(
            f"expected exactly one 'Boolean (Turbo mode)' node, found {len(turbo_ids)}"
        )
    # Model presets: pin the checkpoint AND its validated sampler/
    # scheduler/steps BEFORE the distilled guard below runs, so the guard
    # reads the PRESET's unet_name — prism ("prism") and singularity
    # ("turbofusion") keep the turbo LoRA OFF on both routes, nvfp4 has no
    # marker and follows the hq contract.
    if h3_model != "workflow":
        preset = REF2VA_MODELS.get(h3_model)
        if preset is None:
            raise ValueError(
                f"unknown h3_model {h3_model!r}: expected 'workflow', "
                f"'prism', 'nvfp4' or 'singularity'"
            )
        unet_ids = find_nodes_by_class(patched, "UNETLoader")
        if len(unet_ids) != 1:
            raise ValueError(
                f"expected exactly one UNETLoader node, found {len(unet_ids)}"
            )
        patched[unet_ids[0]]["inputs"]["unet_name"] = preset.unet_name
        sampler_ids = find_nodes_by_class(patched, "KSamplerSelect")
        if len(sampler_ids) != 1:
            raise ValueError(
                f"expected exactly one KSamplerSelect node, found {len(sampler_ids)}"
            )
        patched[sampler_ids[0]]["inputs"]["sampler_name"] = preset.sampler_name
        scheduler_ids = find_nodes_by_class(patched, "BasicScheduler")
        if len(scheduler_ids) != 1:
            raise ValueError(
                f"expected exactly one BasicScheduler node, found {len(scheduler_ids)}"
            )
        patched[scheduler_ids[0]]["inputs"]["scheduler"] = preset.scheduler
        full_ids = find_nodes_by_title(patched, "Int (Full)")
        if len(full_ids) != 1:
            raise ValueError(
                f"expected exactly one 'Int (Full)' node, found {len(full_ids)}"
            )
        patched[full_ids[0]]["inputs"]["value"] = preset.steps_full
        lora_ids = find_nodes_by_title(patched, "Int (Lightning LoRA)")
        if len(lora_ids) != 1:
            raise ValueError(
                "expected exactly one 'Int (Lightning LoRA)' node, "
                f"found {len(lora_ids)}"
            )
        patched[lora_ids[0]]["inputs"]["value"] = preset.steps_lora
    # Checkpoints with distillation/turbo already baked in (the PRISM,
    # TurboFusion and FastH3 families) are INCOMPATIBLE with the turbo
    # LoRA: the baked-in accelerator collapses the sampler. When the
    # UNETLoader loads one of them the turbo switch stays OFF regardless
    # of ``hq`` — on those the fast route differs only in the latent
    # upscale (decoupled above). Any other UNet keeps the fast/HQ
    # contract.
    distilled_markers = ("prism", "turbofusion", "fasth3")
    distilled_unet = any(
        any(
            marker in str(patched[node_id]["inputs"].get("unet_name", "")).lower()
            for marker in distilled_markers
        )
        for node_id in find_nodes_by_class(patched, "UNETLoader")
    )
    # Fast route keeps the turbo LoRA ON; HQ runs the full 20-step base.
    patched[turbo_ids[0]]["inputs"]["value"] = (not hq) and not distilled_unet

    # Reference wiring: clean the validated JSON's stale ref slots, then feed
    # the existing LoadImages first and clone only for a third reference.
    for key in [k for k in r2v_inputs if k.startswith("ref_images.")]:
        del r2v_inputs[key]
    load_ids = find_nodes_by_class(patched, "LoadImage")
    if not load_ids:
        raise ValueError("the Ref2VA workflow has no LoadImage node for the references")
    for index, ref in enumerate(ref_images):
        slot = f"ref_images.ref_image_{index}"
        if index < len(load_ids):
            patched[load_ids[index]]["inputs"]["image"] = ref
            r2v_inputs[slot] = [load_ids[index], 0]
        else:
            clone_id = _next_clone_id(patched)
            clone = copy.deepcopy(patched[load_ids[0]])
            clone["inputs"]["image"] = ref
            patched[clone_id] = clone
            r2v_inputs[slot] = [clone_id, 0]

    # Bloque A SigmaShift: injected ONLY when the operator provides shift
    # values (the validated JSON carries none; an unshifted schedule keeps
    # the backend's own defaults). STRUCTURAL discovery — no hardcoded node
    # ids: the switch feeding the terminal sampling pair (BasicScheduler/
    # BasicGuider in the validated Ref2VA graph) is spliced behind ONE
    # injected MiniMaxH3SigmaShift, rewiring ONLY its downstream consumers
    # (never a transitive input of the source), BEFORE pruning so the new
    # node stays reachable. Unspecified values fall
    # back to the continuum template defaults (video 12.0, audio 3.0).
    if sigma_shift_video is not None or sigma_shift_audio is not None:
        for name, value in (
            ("sigma_shift_video", sigma_shift_video),
            ("sigma_shift_audio", sigma_shift_audio),
        ):
            if value is not None and not value >= 0:
                raise ValueError(
                    f"{name} must be a non-negative number, got {value!r}"
                )
        shift_video = 12.0 if sigma_shift_video is None else float(sigma_shift_video)
        shift_audio = 3.0 if sigma_shift_audio is None else float(sigma_shift_audio)
        existing_sigma = find_nodes_by_class(patched, "MiniMaxH3SigmaShift")
        if existing_sigma:
            # A hand-authored workflow already carries the node: set the
            # provided shifts on it instead of stacking a second one.
            for sigma_id in existing_sigma:
                sigma_inputs = patched[sigma_id]["inputs"]
                if sigma_shift_video is not None:
                    sigma_inputs["shift_video"] = shift_video
                if sigma_shift_audio is not None:
                    sigma_inputs["shift_audio"] = shift_audio
        else:
            switch_ids = set(find_nodes_by_class(patched, "ComfySwitchNode"))
            # model_source is the switch feeding the terminal sampling pair
            # (BasicScheduler + BasicGuider): structurally, the common `model`
            # source those two nodes read. The old scan rewired EVERY node
            # reading ANY switch — including MiniMaxH3ContextWindows, which
            # reads a DIFFERENT switch upstream and is a transitive INPUT of
            # the source (on_true) — closing the cycle
            # 1000 -> 152 -> 151 -> 1000 that ComfyUI rejected.
            terminal_ids = find_nodes_by_class(
                patched, "BasicScheduler"
            ) + find_nodes_by_class(patched, "BasicGuider")
            model_source: str | None = None
            for node_id in terminal_ids:
                source_id = _link_target(
                    (patched[node_id].get("inputs") or {}).get("model")
                )
                if source_id is None or source_id not in switch_ids:
                    raise ValueError(
                        "cannot inject MiniMaxH3SigmaShift: BasicScheduler/"
                        "BasicGuider must read a ComfySwitchNode output in "
                        "the Ref2VA workflow"
                    )
                if model_source is None:
                    model_source = source_id
                elif source_id != model_source:
                    raise ValueError(
                        "cannot inject MiniMaxH3SigmaShift: BasicScheduler "
                        "and BasicGuider read different model sources"
                    )
            if model_source is None:
                raise ValueError(
                    "cannot inject MiniMaxH3SigmaShift: no BasicScheduler/"
                    "BasicGuider model consumer reads a ComfySwitchNode "
                    "output in the Ref2VA workflow"
                )
            # Consumers to rewire: nodes whose `model` link reads the source
            # AND that are NOT transitive inputs of it — splicing the shift
            # node between source and consumer is only acyclic when the
            # consumer sits downstream of the source.
            source_ancestors = _workflow_ancestors(patched, model_source)
            consumers = [
                node_id
                for node_id, node in patched.items()
                if node_id not in source_ancestors
                and _link_target((node.get("inputs") or {}).get("model"))
                == model_source
            ]
            if not consumers:
                raise ValueError(
                    "cannot inject MiniMaxH3SigmaShift: no rewirable model "
                    "consumer reads the ComfySwitchNode output in the Ref2VA "
                    "workflow"
                )
            sigma_id = _next_clone_id(patched)
            patched[sigma_id] = {
                "inputs": {
                    "model": [model_source, 0],
                    "shift_video": shift_video,
                    "shift_audio": shift_audio,
                },
                "class_type": "MiniMaxH3SigmaShift",
                "_meta": {"title": "H3 Sigma Shift"},
            }
            for consumer_id in consumers:
                patched[consumer_id]["inputs"]["model"] = [sigma_id, 0]

    return _prune_unreachable_nodes(patched)


_ACE_STEP_BPM_RE = re.compile(r"\b(\d{2,3})\s*bpm\b", re.IGNORECASE)
_ACE_STEP_BPM_MIN = 60
_ACE_STEP_BPM_MAX = 180


def patch_ace_step_workflow(
    workflow: dict[str, Any],
    *,
    tags: str | None = None,
    lyrics: str | None = None,
    duration_sec: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Patch the ACE-Step 1.5 music workflow for an original soundtrack bed.

    ``tags``/``lyrics`` feed ``TextEncodeAceStepAudio1.5``; ``duration_sec`` is
    applied to BOTH the text encoder's ``duration`` and the empty latent's
    ``seconds`` (they must agree or ComfyUI truncates the bed); ``seed`` is set
    on the text encoder AND the KSampler so a run is fully reproducible.

    Dynamic BPM: when ``tags`` carry an explicit ``<n> bpm`` marker (e.g.
    "driving 140bpm battle theme"), the text encoder's ``bpm`` input is
    patched to that value clamped to the 60-180 range ACE-Step renders
    musically. Tags without the marker keep the workflow's fixed default BPM.
    """
    patched = copy.deepcopy(workflow)
    text_node = _require_single(patched, "TextEncodeAceStepAudio1.5")
    latent_node = _require_single(patched, "EmptyAceStep1.5LatentAudio")
    if tags is not None:
        patched[text_node]["inputs"]["tags"] = tags
        bpm_match = _ACE_STEP_BPM_RE.search(tags)
        if bpm_match is not None and "bpm" in patched[text_node]["inputs"]:
            bpm = min(
                _ACE_STEP_BPM_MAX, max(_ACE_STEP_BPM_MIN, int(bpm_match.group(1)))
            )
            patched[text_node]["inputs"]["bpm"] = bpm
    if lyrics is not None:
        patched[text_node]["inputs"]["lyrics"] = lyrics
    if duration_sec is not None:
        patched[text_node]["inputs"]["duration"] = duration_sec
        patched[latent_node]["inputs"]["seconds"] = duration_sec
    if seed is not None:
        patched[text_node]["inputs"]["seed"] = seed
        patched[_require_single(patched, "KSampler")]["inputs"]["seed"] = seed
    return patched


def patch_mmaudio_workflow(
    workflow: dict[str, Any],
    *,
    video: str,
    prompt: str,
    negative_prompt: str = MMAUDIO_NEGATIVE_PROMPT,
    duration_sec: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Patch the MMAudio foley workflow for one clip (Bloque 6).

    ``video`` is the server-side name of the uploaded clip (feeds
    ``VHS_LoadVideo``); ``prompt`` is the scene's ``sfx_cue``; the negative
    prompt keeps music/voice/speech out of the foley bed; ``duration_sec``
    replaces the sampler's ``VHS_VideoInfo`` duration link with the literal
    clip length; ``seed`` makes the take reproducible.
    """
    patched = copy.deepcopy(workflow)
    loader = _require_single(patched, "VHS_LoadVideo")
    patched[loader]["inputs"]["video"] = video
    sampler = _require_single(patched, "MMAudioSampler")
    patched[sampler]["inputs"]["prompt"] = prompt
    patched[sampler]["inputs"]["negative_prompt"] = negative_prompt
    if duration_sec is not None:
        patched[sampler]["inputs"]["duration"] = duration_sec
    if seed is not None:
        patched[sampler]["inputs"]["seed"] = seed
    return patched


#: Node class types whose fps-ish input ``patch_video_upscale_workflow`` may
#: retarget when ``target_fps`` is given (CreateVideo carries ``fps``,
#: VHS_VideoCombine carries ``frame_rate``; RIFE-family nodes are matched by
#: substring so custom interpolation nodes join when they expose either name).
_VIDEO_UPSCALE_FPS_EXACT_NODES = ("CreateVideo", "VHS_VideoCombine")
_VIDEO_UPSCALE_FPS_INPUTS = ("fps", "frame_rate")


def _patch_upscale_fps(workflow: dict[str, Any], target_fps: float) -> None:
    """Point every fps-ish input of the upscale chain at ``target_fps``.

    Fail-soft by design: a workflow without ANY fps-bearing node (no RIFE
    interpolation node, no CreateVideo/VHS_VideoCombine) is left untouched —
    the clip simply keeps whatever cadence its encoder produces.
    """
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type", ""))
        if (
            class_type not in _VIDEO_UPSCALE_FPS_EXACT_NODES
            and "RIFE" not in class_type.upper()
        ):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for name in _VIDEO_UPSCALE_FPS_INPUTS:
            if name in inputs:
                inputs[name] = target_fps


def patch_video_upscale_workflow(
    workflow: dict[str, Any],
    *,
    video: str,
    target_fps: float | None = None,
) -> dict[str, Any]:
    """Patch the RealESRGAN clip-upscale workflow for one rendered clip.

    ``video`` is the server-side name of the uploaded clip. Discovery is
    100% structural (no hardcoded node ids): the VideoHelperSuite loader
    (``VHS_LoadVideo`` -> ``inputs["video"]``) wins when present, otherwise
    the ComfyUI core loader (``LoadVideo`` -> ``inputs["file"]``) is wired;
    a workflow with neither raises ``ValueError``. ``target_fps`` retargets
    the chain's cadence (``fps`` on ``CreateVideo``, ``frame_rate`` on
    ``VHS_VideoCombine`` or any RIFE-family node) and NEVER fails when no
    such node exists. The input dict is deep-copied: the on-disk workflow is
    never mutated.
    """
    patched = copy.deepcopy(workflow)
    vhs_loaders = find_nodes_by_class(patched, "VHS_LoadVideo")
    core_loaders = find_nodes_by_class(patched, "LoadVideo")
    if vhs_loaders:
        for node_id in vhs_loaders:
            patched[node_id]["inputs"]["video"] = video
    elif core_loaders:
        for node_id in core_loaders:
            patched[node_id]["inputs"]["file"] = video
    else:
        raise ValueError(
            "video upscale workflow has no VHS_LoadVideo or LoadVideo node "
            "to receive the uploaded clip"
        )
    if target_fps is not None:
        _patch_upscale_fps(patched, target_fps)
    return patched


# ---------------------------------------------------------------------------
# Incremental render selection
# ---------------------------------------------------------------------------


def select_scenes(
    manifest: ProjectManifest,
    *,
    status_field: str,
    scene: int | None = None,
    force: bool = False,
    project_dir: Path | None = None,
    path_attr: str | None = None,
) -> list[Scene]:
    """Return the scenes a render stage should process.

    Batch mode selects scenes whose ``status_field`` is ``"pending"`` or
    ``"needs_redo"``; ``force=True`` selects every scene; ``scene=N`` selects
    exactly scene N regardless of status (unknown numbers raise ``ValueError``).
    When ``project_dir`` and ``path_attr`` are given, only scenes whose
    ``path_attr`` file exists on disk are kept (e.g. clips need a keyframe).
    """
    if scene is not None:
        for candidate in manifest.scenes:
            if candidate.scene_id == scene:
                return [candidate]
        raise ValueError(f"scene {scene} does not exist in this manifest")
    if force:
        selected = list(manifest.scenes)
    else:
        selected = [
            candidate
            for candidate in manifest.scenes
            if getattr(candidate, status_field) in ("pending", "needs_redo")
        ]
    if project_dir is not None and path_attr is not None:
        selected = [
            candidate
            for candidate in selected
            if _asset_exists(project_dir, getattr(candidate, path_attr))
        ]
    return selected


def _asset_exists(project_dir: Path, relative_path: str | None) -> bool:
    if not relative_path:
        return False
    candidate = Path(relative_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate.is_file()


def scene_asset_filename(scene_id: int, extension: str) -> str:
    """Zero-padded asset name: ``scene_asset_filename(7, "png")`` -> ``scene_07.png``."""
    return f"scene_{scene_id:02d}.{extension}"


# ---------------------------------------------------------------------------
# REST helpers
# ---------------------------------------------------------------------------


def default_client() -> httpx.Client:
    """An httpx client tuned for a local ComfyUI server."""
    return httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))


def upload_image(client: httpx.Client, base_url: str, path: Path) -> str:
    """Upload a local image to ComfyUI; returns the server-side file name."""
    path = Path(path)
    with path.open("rb") as handle:
        response = client.post(
            f"{base_url.rstrip('/')}/upload/image",
            files={"image": (path.name, handle, "application/octet-stream")},
            data={"overwrite": "true"},
        )
    response.raise_for_status()
    return response.json()["name"]


def _server_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except (json.JSONDecodeError, ValueError):
        return response.text or f"HTTP {response.status_code}"
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    if isinstance(error, str) and error:
        return error
    return response.text or f"HTTP {response.status_code}"


def queue_prompt(
    client: httpx.Client, base_url: str, workflow: dict[str, Any], client_id: str
) -> str:
    """Queue a workflow; returns the ``prompt_id``. Raises RuntimeError on rejection."""
    response = client.post(
        f"{base_url.rstrip('/')}/prompt",
        json={"prompt": workflow, "client_id": client_id},
    )
    if response.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected the prompt: {_server_error(response)}")
    return response.json()["prompt_id"]


#: Node classes whose outputs are the workflow's real deliverables. A
#: ComfyUI /history ``outputs`` dict also carries loader echoes of uploaded
#: inputs (``type: "input"``, e.g. LoadVideo/VHS_LoadVideo) and preview frames
#: (``type: "temp"``, e.g. PreviewAudio/VHS_VideoCombine). Callers take
#: ``items[0]``, so an unfiltered flatten downloaded the source segment
#: instead of the generated clip (36 VACE clips came back byte-identical to
#: their LoadVideo inputs).
_SAVE_NODE_TYPES = frozenset(
    {
        "SaveImage",
        "SaveImageAdvanced",
        "SaveVideo",
        "SaveAudio",
        "SaveAudioAdvanced",
    }
)


def _prompt_node_types(entry: dict[str, Any] | None) -> dict[str, str]:
    """Map node_id -> class_type from the workflow graph embedded in an entry.

    ComfyUI history entries carry the submitted workflow at ``prompt[2]``;
    when it is missing the map is empty and :func:`extract_output_items`
    falls back to the item-level ``type`` marker.
    """
    prompt = (entry or {}).get("prompt")
    if not (isinstance(prompt, list) and len(prompt) > 2 and isinstance(prompt[2], dict)):
        return {}
    types: dict[str, str] = {}
    for node_id, node in prompt[2].items():
        if isinstance(node, dict) and isinstance(node.get("class_type"), str):
            types[str(node_id)] = node["class_type"]
    return types


def _flatten_output_items(outputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten every dict item under ``outputs`` regardless of node or key."""
    items: list[dict[str, Any]] = []
    for node_outputs in outputs.values():
        if not isinstance(node_outputs, dict):
            continue
        for values in node_outputs.values():
            if isinstance(values, list):
                items.extend(item for item in values if isinstance(item, dict))
    return items


def extract_output_items(entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Flatten ONLY the Save-node outputs of a /history entry.

    Two-layer filter, in order of preference:

    1. When the entry embeds the workflow graph (``prompt[2]``), keep only
       items whose node class is a real save node (:data:`_SAVE_NODE_TYPES` —
       SaveVideo/SaveImage/SaveAudio/SaveImageAdvanced/SaveAudioAdvanced).
       Loaders (``type: "input"``) and previews (``type: "temp"``) are
       structurally excluded.
    2. When the graph is absent — or no node matches (a custom save node) —
       fall back to the item-level ``type == "output"`` marker, which save
       nodes always set and loader/preview nodes never do.
    """
    outputs = (entry or {}).get("outputs") or {}
    if not isinstance(outputs, dict):
        return []
    node_types = _prompt_node_types(entry)
    items: list[dict[str, Any]] = []
    if node_types:
        for node_id, node_outputs in outputs.items():
            if node_types.get(str(node_id)) not in _SAVE_NODE_TYPES:
                continue
            if isinstance(node_outputs, dict):
                for values in node_outputs.values():
                    if isinstance(values, list):
                        items.extend(
                            item for item in values if isinstance(item, dict)
                        )
    if not items:
        items = [
            item for item in _flatten_output_items(outputs) if item.get("type") == "output"
        ]
    return items


def ws_url_for(base_url: str) -> str:
    """Map an http(s) ComfyUI URL to its WebSocket scheme."""
    url = base_url.rstrip("/")
    if url.startswith("https://"):
        return "wss://" + url[len("https://") :]
    if url.startswith("http://"):
        return "ws://" + url[len("http://") :]
    return url


def download_view(client: httpx.Client, base_url: str, item: dict[str, Any], dest: Path) -> Path:
    """Download one /view output item to ``dest`` and return the path."""
    response = client.get(
        f"{base_url.rstrip('/')}/view",
        params={
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        },
    )
    response.raise_for_status()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)
    return dest


# ---------------------------------------------------------------------------
# Completion waiting (WebSocket best-effort, /history authoritative)
# ---------------------------------------------------------------------------


def _history_entry(client: httpx.Client, base_url: str, prompt_id: str) -> dict[str, Any] | None:
    response = client.get(f"{base_url.rstrip('/')}/history/{prompt_id}")
    response.raise_for_status()
    payload = response.json()
    entry = payload.get(prompt_id) if isinstance(payload, dict) else None
    return entry if isinstance(entry, dict) else None


def _is_done(entry: dict[str, Any] | None) -> bool:
    if not entry:
        return False
    if entry.get("outputs"):
        return True
    status = entry.get("status")
    return bool(isinstance(status, dict) and status.get("completed"))


def _completion_event(message: dict[str, Any], prompt_id: str) -> bool:
    """Best-effort completion detection across ComfyUI WebSocket event names."""
    data = message.get("data")
    data = data if isinstance(data, dict) else {}
    event_prompt = data.get("prompt_id")
    if event_prompt is not None and prompt_id and event_prompt != prompt_id:
        return False
    message_type = str(message.get("type", ""))
    if message_type in {
        "executed",
        "execution_success",
        "execution_complete",
        "execution_error",
    }:
        return True
    return message_type == "executing" and data.get("node") is None


async def _watch_progress(
    ws_url: str,
    prompt_id: str,
    client: httpx.Client,
    base_url: str,
    budget: float,
) -> None:
    """Best-effort: watch ComfyUI's WebSocket until the prompt finishes.

    Exits early on a completion-like event or as soon as /history shows outputs;
    the caller always verifies through /history regardless of event names.
    """
    deadline = time.monotonic() + budget
    async with websockets.asyncio.client.connect(
        ws_url, open_timeout=5.0, max_size=None
    ) as ws:
        while time.monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except TimeoutError:
                raw = None
            if raw is not None:
                try:
                    message = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    message = None
                if isinstance(message, dict) and _completion_event(message, prompt_id):
                    return
            entry = await asyncio.to_thread(_history_entry, client, base_url, prompt_id)
            if _is_done(entry):
                return


def wait_for_completion(
    client: httpx.Client,
    base_url: str,
    prompt_id: str,
    *,
    client_id: str | None = None,
    timeout: float = 900.0,
    poll_interval: float = 1.0,
) -> dict[str, Any]:
    """Block until ``prompt_id`` finishes; returns its /history entry.

    A best-effort WebSocket progress channel (bounded) is observed first; if the
    WebSocket is unreachable or silent, ``/history`` polling takes over and is
    the authoritative completion signal.
    """
    ws_url = ws_url_for(base_url) + "/ws"
    if client_id:
        ws_url += f"?clientId={client_id}"
    deadline = time.monotonic() + timeout
    # The WebSocket is a best-effort progress channel; any failure here simply
    # falls through to the authoritative /history polling below.
    with suppress(OSError, WebSocketException, httpx.HTTPError, RuntimeError):
        asyncio.run(
            _watch_progress(ws_url, prompt_id, client, base_url, min(timeout, 15.0))
        )
    while time.monotonic() < deadline:
        entry = _history_entry(client, base_url, prompt_id)
        if _is_done(entry):
            return entry
        time.sleep(poll_interval)
    raise TimeoutError(f"ComfyUI did not finish prompt {prompt_id} within {timeout:.0f}s")


# ---------------------------------------------------------------------------
# Stage A: universal live-action casting
# ---------------------------------------------------------------------------


def _is_settei_sheet(path: Path) -> bool:
    """True when ``path`` is a ``<slug>_settei.*`` turnaround model sheet."""
    return path.stem.endswith("_settei")


def _normalize_ref_aspect(image_path: Path, *, landscape: bool, dest_dir: Path) -> Path:
    """Center-crop a horizontal reference to a 3:4 vertical frame (9:16 reels).

    A 16:9 web reference (levi_vs_beast_v3: ``beast_titan.jpg``) fed to
    ``FluxKontextImageScale`` drags the whole portrait AND every keyframe of a
    9:16 project horizontal. When the project is 9:16 (``landscape=False``)
    and the reference is horizontal (``width > height``), crop the CENTER to a
    3:4 vertical window (``new_w = max(64, round(height * 0.75))``,
    horizontally centered, full height kept) and save it as a temp PNG in
    ``dest_dir``; the original file is NEVER mutated. Vertical references,
    16:9 projects and unreadable images all return ``image_path`` untouched
    (fail-safe: corrupt references and fake-byte fixtures keep uploading under
    their original names).

    Cinema v7: references WITH an alpha channel (RGBA/LA mode or a ``transparency``
    info chunk — settei sheets exported as transparent PNGs) are FIRST composited
    onto the opaque studio background ``(28, 28, 32)`` IN MEMORY: Qwen Edit reads
    transparent pixels as unpredictable noise (adult_gon_vs_meruem: white bleed
    around the casting portrait). The flattened image then flows through the
    aspect logic above, so a horizontal transparent reference in a 9:16 project
    is cropped to the 3:4 window exactly like an opaque one (``_vertical.png``);
    only references that skip the crop are saved as ``_flat.png``.
    """
    try:
        with Image.open(image_path) as img:
            work_img = img
            flattened = False
            if img.mode in ("RGBA", "LA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (28, 28, 32, 255))
                work_img = Image.alpha_composite(background, rgba).convert("RGB")
                flattened = True
            width, height = work_img.size
            if not landscape and width > height:
                new_w = max(64, round(height * 0.75))
                left = (width - new_w) // 2
                cropped = work_img.crop((left, 0, left + new_w, height))
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"{image_path.stem}_vertical.png"
                cropped.save(dest, format="PNG")
                return dest
            if not flattened:
                return image_path
            dest_dir.mkdir(parents=True, exist_ok=True)
            flat_path = dest_dir / f"{image_path.stem}_flat.png"
            work_img.save(flat_path, format="PNG")
            return flat_path
    except (OSError, ValueError):  # corrupt/non-image reference: keep original
        return image_path


def _casting_note_clause(note: str | None) -> str:
    """Operator casting note clause (bonus --note): a PUNTUAL note given on
    the command line ('youthful 19yo face, zero wrinkles', 'completely bald,
    uniform sage-green alien skin, zero hair') rides LAST in every casting
    prompt — strongest recency against the fidelity anchors. Empty or
    whitespace-only notes produce no clause."""
    note = (note or "").strip()
    if not note:
        return ""
    return f" Operator casting note: {note}."


def _casting_prompt(
    refs: list[Path],
    profile: str = "",
    *,
    erase_overlays: bool = False,
    note: str | None = None,
    creature: bool = False,
) -> str:
    """Compose the casting prompt for the discovered references.

    Settei sheet first -> turnaround cross-reference prefix; 2-3 photos ->
    multi-angle triangulation prefix; a single photo -> the plain universal
    casting prompt (``creature=True`` swaps that base for
    :data:`CREATURE_CASTING_PROMPT` — the non-human anatomy route, the
    profile sheet itself NEVER re-enters as an anchor; the flag is what
    carries the creature intent, see :func:`_is_creature_profile`). A
    non-empty profile is appended as the ``Character fidelity anchor`` in
    every case. ``erase_overlays`` (v2v projects, where the reference is a
    source-video frame carrying burned-in subtitles) appends
    :data:`_OVERLAY_ERASE_CLAUSE` right after the base prompt, before any
    prefix or fidelity anchor. ``note`` (bonus --note) appends the
    operator casting note LAST — after the fidelity anchor (strongest
    recency).
    """
    prompt = CREATURE_CASTING_PROMPT if creature else CASTING_PROMPT
    if erase_overlays:
        prompt = f"{prompt}{_OVERLAY_ERASE_CLAUSE}"
    if refs and _is_settei_sheet(refs[0]):
        prompt = f"{SETTEI_CASTING_PREFIX}{prompt}"
    elif len(refs) >= 2:
        prompt = f"{MULTI_ANGLE_CASTING_PREFIX}{prompt}"
    profile = (profile or "").strip()
    if profile:
        prompt = f"{prompt} Character fidelity anchor: {profile}."
    prompt = f"{prompt}{_casting_note_clause(note)}"
    return prompt


def _find_character_image(project_dir: Path, slug: str) -> Path | None:
    """Prefer the cast live-action portrait; fall back to the anime reference."""
    refs_dir = project_dir / "00_refs"
    for candidate in (
        refs_dir / f"{slug}_real.png",
        refs_dir / f"{slug}_real.jpg",
        refs_dir / f"{slug}.jpg",
        refs_dir / f"{slug}.png",
    ):
        if candidate.is_file():
            return candidate
    return None


#: Casting-reference scoring markers for ``_v2v_fallback_ref``: shots whose
#: ``visual_hint`` carries a bonus marker (a face or a frontal/medium
#: framing) are good casting references; shots carrying a penalty marker
#: (hidden, turned-away, degraded or un-castable content) are avoided.
#: Fix 4a: WORD-BOUNDARY REGEXES, not substrings. The gon_vs_pitou failures
#: were hints like "lying face down on cold stone floor" and "extreme
#: close-up of a massive muscular hand": the old substring scan handed the
#: "face" bonus to "face down" and the "close-up" bonus to "extreme
#: close-up", so un-castable body-part frames still entered picture 2.
#: The occlusion penalty stays NARROWED to "no visible face/person/human":
#: the broad "no visible" false-positived on VLM hints like "no visible
#: non-human traits" (missing feline ears, not an occluded face).
_V2V_CAST_PENALTY_PATTERNS = (
    r"\bface[\s-]down\b",
    r"\bno\s+face\b",
    r"\bno\s+visible\s+(?:face|person|human)\b",
    r"\bfaceless\b",
    r"\bfrom\s+behind\b",
    r"\bback\s+of\b",
    r"\bback\s+view\b",
    r"\blower\s+body\b",
    r"\blegs\b",
    r"\bhand\b",
    r"\bfist\b",
    r"\btorso\b",
    r"\bsilhouette\b",
    r"\bmacro\b",
    r"\bextreme\s+close[\s-]up\b",
    r"\bmonochrome\b",
    r"\bblack\s+and\s+white\b",
    r"\bblurry\b",
    r"\babstract\b",
    r"\beye\b",
)

_V2V_CAST_PENALTY = -5.0
_V2V_CAST_BONUS = 1.0


def _v2v_cast_score(visual_hint: str) -> float:
    """Score one frame's ``visual_hint`` as a casting reference (higher = better).

    Fix 4a: every marker is a word-boundary regex (no substring false
    positives like "hands" tripping ``hand`` or "eyes" tripping ``eye``),
    each penalty costs -5.0, each bonus adds +1.0. The conditional bonuses
    mirror the penalties they must never survive: "eyes" only without a
    macro/extreme-close-up/eye penalty, "face" only without a
    face-down/no-face/faceless penalty, and "close-up" only when NO penalty
    fired at all — so a prone body or a hand macro can never score positive.
    """
    hint = visual_hint.lower()
    penalty_hits = [
        pattern
        for pattern in _V2V_CAST_PENALTY_PATTERNS
        if re.search(pattern, hint)
    ]
    score = _V2V_CAST_PENALTY * len(penalty_hits)
    # Unconditional bonuses.
    for pattern in (r"\bportrait\b", r"\bfacial\b", r"\bmedium\b"):
        if re.search(pattern, hint):
            score += _V2V_CAST_BONUS
    # Conditional bonuses (Fix 4a): suppressed by the penalties they
    # contradict, so body-part/occluded frames stay <= 0.
    if re.search(r"\beyes\b", hint) and not any(
        re.search(pattern, hint)
        for pattern in (r"\bmacro\b", r"\bextreme\s+close[\s-]up\b", r"\beye\b")
    ):
        score += _V2V_CAST_BONUS
    if re.search(r"\bface\b", hint) and not any(
        re.search(pattern, hint)
        for pattern in (r"\bface[\s-]down\b", r"\bno\s+face\b", r"\bfaceless\b")
    ):
        score += _V2V_CAST_BONUS
    if re.search(r"\bclose[\s-]up\b", hint) and not penalty_hits:
        score += _V2V_CAST_BONUS
    return score


#: Shot framings that by definition show NO castable face (Fix 1b): a frame
#: from any of these can never win the offline frame-copy casting branch,
#: whatever its visual_hint wording claims.
_V2V_UNCASTABLE_SHOT_TYPES = ("back_view", "silhouette", "macro_detail", "environment")


def _v2v_fallback_ref_scored(
    project_dir: Path, slug: str
) -> tuple[Path | None, float]:
    """Bloque 7 auto-cast: best source frame to cast from + its score.

    A v2v project is driven entirely by the source video, so casting must
    never depend on internet anime references: every scene frame where the
    character appears is scored by its ``visual_hint`` (bonus for face and
    frontal-framing markers, strong penalty for faceless / turned-away /
    degraded shots), then OVERRIDDEN by the Director's shot metadata (Fix
    1b): ``has_clear_face=False`` or an un-castable ``shot_type`` forces a
    negative score, ``has_clear_face=True`` boosts a penalty-free hint.
    Returns ``(frame, best_score)``:

    * ``best_score > 0``: the BEST on-disk frame (ties go to the earliest
      scene) — a faithful, offline casting reference.
    * ``best_score <= 0``: the FIRST on-disk frame with its (non-positive)
      best score — the character is genuinely faceless in every shot, so the
      caller may prefer a clean web reference instead, falling back to this
      frame to keep offline mode unbroken.
    * ``(None, 0.0)``: outside ``v2v_mode``, unreadable manifest, or no scene
      frame on disk — keeping the classic "run studio refs first" failure for
      ordinary text-to-image projects.
    """
    if not (project_dir / "manifest.json").is_file():
        return None, 0.0
    try:
        manifest = load_manifest(project_dir)
    except (OSError, ValueError):  # unreadable/corrupt manifest: no fallback
        return None, 0.0
    if not manifest.v2v_mode:
        return None, 0.0
    best: tuple[float, Path] | None = None
    first: Path | None = None
    for scene in manifest.scenes:
        if slug not in scene.character_refs or not scene.source_frame_path:
            continue
        frame = project_dir / scene.source_frame_path
        if not frame.is_file():
            continue
        if first is None:
            first = frame
        score = _v2v_cast_score(scene.visual_hint or "")
        # Fix 1b: the Director's shot metadata OVERRIDES the hint wording.
        # A shot the plan KNOWS has no castable face (back view / silhouette
        # / macro / pure environment framing, or has_clear_face=False) can
        # never win the frame-copy branch, whatever its visual_hint says;
        # a confirmed clear face boosts a penalty-free hint by +2.0.
        if scene.has_clear_face is False or scene.shot_type in _V2V_UNCASTABLE_SHOT_TYPES:
            score = -5.0
        elif scene.has_clear_face is True and score >= 0:
            score += 2.0
        # Strict > keeps the earliest scene on ties (deterministic).
        if best is None or score > best[0]:
            best = (score, frame)
    if best is None:
        return None, 0.0
    if best[0] > 0:
        return best[1], best[0]
    return first, best[0]


def _v2v_fallback_ref(project_dir: Path, slug: str) -> Path | None:
    """Back-compatible wrapper: the fallback frame only, score discarded."""
    frame, _score = _v2v_fallback_ref_scored(project_dir, slug)
    return frame


def _v2v_series_context(project_dir: Path) -> str:
    """Short series-title keywords for the web reference search (v2v projects).

    Prefers the manifest ``anime_series`` (the canonical series name the Gemini
    director observes in the source video), then the ``title`` (e.g. "Hunter x
    Hunter"), falling back to the ``project_id`` slug with separators restored
    ("gon_vs_pitou" -> "gon vs pitou"). The web-search step uses it so
    ambiguous character names ("Kite") never search alone when the series is
    known.
    """
    try:
        manifest = load_manifest(project_dir)
    except (OSError, ValueError):
        return ""
    series = (manifest.anime_series or "").strip()
    if series:
        return series
    title = (manifest.title or "").strip()
    if title:
        return title
    return manifest.project_id.replace("_", " ").strip()


def _project_v2v_mode(project_dir: Path) -> bool:
    """True when the project manifest declares ``v2v_mode`` (unreadable -> False).

    Drives the casting overlay-erase clause: a v2v reference is a frame of the
    source video (burned-in subtitles), while every other reference source
    (web images, settei sheets, manual photos) keeps the plain neutral
    casting prompt.
    """
    try:
        return load_manifest(project_dir).v2v_mode
    except (OSError, ValueError):
        return False


def _project_landscape(project_dir: Path) -> bool:
    """True when the project manifest declares a 16:9 aspect (unreadable -> False).

    Drives casting reference normalization: a 9:16 project center-crops
    horizontal web references to a vertical 3:4 frame before upload (the
    levi_vs_beast_v3 16:9 beast_titan.jpg dragged every keyframe landscape).
    The fail-safe False never crops when the manifest cannot be read.
    """
    try:
        return load_manifest(project_dir).aspect_ratio == "16:9"
    except (OSError, ValueError):
        return False


def _v2v_auto_ref_has_clear_face(
    candidate: Path, name: str, profile: str, settings: Settings
) -> bool:
    """Fix 4b: VLM face gate for an AUTO-OBTAINED v2v casting reference.

    Returns True when ``candidate`` may cast. ``VISION_ENABLED=false``
    accepts unvalidated (the gate is a pure add-on: the pre-gate behavior).
    Otherwise the local VLM reads the candidate against the Director's text
    ``profile`` and reports whether it clearly shows a single person's face
    (lazy import: VLM domain, no import cycle).
    """
    if not settings.vision_enabled:
        return True
    from studio.vision import validate_character_ref  # lazy: no import cycle

    usable, _reason = validate_character_ref(
        candidate, name, profile, settings=settings
    )
    return usable


def _no_clear_face_skip(name: str) -> CastResult:
    """The exact skip result for a character with no clear facial reference.

    Shared by every no-face exit of the v2v hybrid auto-cast so the detail
    string never drifts between routes.
    """
    return CastResult(
        name,
        "skipped",
        detail=(
            "no clear facial reference available; "
            "scenes will rely on source frame + text profile"
        ),
    )


BODY_SHEET_PROMPT = (
    "Using the exact live-action actor shown in picture 1, generate a "
    "HEADLESS full-body costume reference sheet of the same character: "
    "canonical wardrobe, materials, clothing details, footwear and "
    "silhouette, framed full body head-to-toe on a plain neutral gray "
    "studio background. The head and face must be completely absent — the "
    "neck is the topmost element (never draw a head, a face, hair on top "
    "or a mannequin head): this sheet is copied for wardrobe and silhouette "
    "ONLY, the cast portraits own the faces. Ultra-photorealistic 35mm "
    "film photograph, identical lighting to picture 1, no text, no labels, "
    "no watermark."
)


def _render_body_sheet(
    project_dir: Path,
    slug: str,
    client: httpx.Client,
    base_url: str,
    client_id: str,
    *,
    force: bool,
    profile: str = "",
) -> Path | None:
    """Render ``00_refs/<slug>_body.png`` from the cast portrait; None on skip.

    The headless full-body costume sheet lets Ref2VA copy wardrobe,
    materials and silhouette while the cast portraits keep the faces
    (:func:`_ref2va_body_sheet` consumes it as the extra ``<Picture N>``
    slot). Gated on the portrait existing — no portrait, no sheet. An
    existing sheet is kept unless ``force`` (same idempotency discipline as
    the portraits). Body sheets are an optional extra: any render failure
    warns and returns None instead of failing the cast.

    ``profile`` is the Director's costume sheet for the character: when it
    carries text its canonical costume is appended to the sheet prompt so
    Qwen Edit depicts the real wardrobe (Akatsuki cloak, Jujutsu uniform,
    ...) instead of inventing one from a headshot (Itachi rendered in
    samurai armor / Gojo with spiked pauldrons without it).
    """
    real_path = project_dir / "00_refs" / f"{slug}_real.png"
    if not real_path.is_file():
        return None
    body_path = project_dir / "00_refs" / f"{slug}_body.png"
    if body_path.is_file() and not force:
        return None
    body_prompt = BODY_SHEET_PROMPT
    if profile.strip():
        body_prompt = (
            f"{BODY_SHEET_PROMPT} Canonical costume to depict accurately: "
            f"{profile.strip()}."
        )
    try:
        workflow = patch_qwen_edit_workflow(
            load_workflow(QWEN_WORKFLOW),
            uploaded_images=[upload_image(client, base_url, real_path)],
            prompt=body_prompt,
            # Portrait-only sheet: no negative tokens (same discipline as
            # classic casting — a negative could erase wardrobe details).
            negative_prompt="",
            width=Z_IMAGE_WIDTH,
            height=Z_IMAGE_HEIGHT,
            seed=_new_seed(),
        )
        prompt_id = queue_prompt(client, base_url, workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            return None
        return download_view(client, base_url, items[0], body_path)
    except _RENDER_ERRORS as exc:
        warnings.warn(
            f"body sheet for '{slug}' failed ({exc}); casting continues "
            "without it",
            stacklevel=2,
        )
        return None


def cast_characters(
    project_dir: Path,
    characters: list[str],
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    force: bool = False,
    character_profiles: dict[str, str] | None = None,
    note: str | None = None,
    with_body_sheets: bool = False,
    ignore_refs: bool = False,
) -> list[CastResult]:
    """Turn each character's references into a live-action portrait.

    For every character with references in ``00_refs/`` (settei sheet, numbered
    multi-angle photos or a plain portrait — see
    :func:`studio.refs.find_character_refs`) and no existing
    ``00_refs/<slug>_real.png`` (or ``force=True``, or ANY reference newer than
    the portrait — a swapped-in photo auto-refreshes), upload the references to
    Qwen Edit and save the result to ``00_refs/<slug>_real.png``. A settei sheet
    is fed as picture 1 with the turnaround cross-reference prompt (an optional
    second close-up joins as picture 2); 2-3 multi-angle photos are uploaded
    together with the triangulation prompt (cloned ``LoadImage`` nodes wire
    ``image2``/``image3``); a single photo uses the universal
    :data:`CASTING_PROMPT` (empty negative prompt). The Director's
    ``character_profiles`` sheet NEVER joins as a ``Character fidelity
    anchor`` while references exist: the photo itself is the source of truth
    for hairstyle and face (levi_vs_beast_v3: "East Asian + undercut" re-cast
    Levi as a shaved military soldier over his official photo). Profiles
    survive only for the Z-Image text-only fallback (no photo) and the VLM
    reconciliation gate. In 9:16 projects horizontal references are
    center-cropped to a vertical 3:4 frame before upload (temp copies only;
    ``00_refs/`` is never mutated). The workflow's 25-step non-turbo path is
    never modified.

    Bloque 7 hybrid auto-cast: in a ``v2v_mode`` project a character with NO
    references in ``00_refs/`` is cast from its source frames — the best
    ``visual_hint``-scored frame (copied to ``00_refs/<slug>.png``) when one
    scores positively, so every v2v project can produce ``*_real.png``
    portraits fully offline. When every frame scores <= 0 (faceless in every
    shot), a clean full-body reference is attempted first via the web image
    search (series-title context). When that lands nothing either, the
    character is SKIPPED: casting from a faceless/headless-torso frame
    invents a human face, so the scenes rely on the source frame + text
    profile instead of a hallucinated portrait. Fix 4b: every AUTO-OBTAINED
    candidate (frame copy or web image) additionally passes the VLM face
    gate (:func:`studio.vision.validate_character_ref`, skipped when
    ``VISION_ENABLED=false``); a rejected frame copy is deleted and the web
    search gets a chance, and when no candidate survives the gate the
    character is SKIPPED with the no-clear-face detail.

    ``with_body_sheets=True`` additionally renders a headless full-body
    costume sheet ``00_refs/<slug>_body.png`` for every character whose
    portrait exists (an existing sheet is kept unless ``force``): Ref2VA
    copies wardrobe/materials/silhouette from it while the cast portraits
    keep the faces. Body-sheet failures never fail the cast.

    ``ignore_refs=True`` (the ``studio cast --from-profile`` flag) forces
    the Z-Image-Turbo text-only profile route EVEN WHEN references exist
    in ``00_refs/``: the on-disk web reference is bad and the Director's
    ``character_profiles`` sheet is the only trustworthy source (a profile
    per cast character is required; characters without one still fall
    through to the reference route). The v2v source-frame casting and the
    ``erase_overlays`` gate are unchanged.
    """
    # Bonus --note: a puntual operator casting note ('youthful 19yo face,
    # zero wrinkles') applies to every character of the call (the CLI
    # narrows the call to one character with --character) and rides LAST in
    # every casting prompt — strongest recency against the fidelity anchors.
    settings = settings or get_settings()
    base_url = settings.comfyui_url
    owns_client = client is None
    client = client or default_client()
    client_id = uuid.uuid4().hex
    # v2v references are source-video frames: burned-in subtitles must be
    # erased from the portrait (see _OVERLAY_ERASE_CLAUSE). Computed once:
    # the manifest cannot change mid-cast.
    erase_overlays = _project_v2v_mode(project_dir)
    # 9:16 projects center-crop horizontal web references to a vertical frame
    # before upload (levi_vs_beast_v3). Computed once: the manifest cannot
    # change mid-cast. Fail-safe False when the manifest is unreadable.
    landscape = _project_landscape(project_dir)
    results: list[CastResult] = []
    try:
        for name in characters:
            slug = slugify_name(name)
            # The Director's costume sheet for this character: feeds the
            # body-sheet canonical-costume clause (see _render_body_sheet).
            profile = (character_profiles or {}).get(slug, "")
            real_path = project_dir / "00_refs" / f"{slug}_real.png"
            refs = find_character_refs(project_dir / "00_refs", slug)
            # Auto-refresh: when ANY reference (settei sheet, numbered
            # multi-angle photo or plain portrait) is newer than the existing
            # live-action portrait, the user swapped it in ("cambié la foto",
            # "re-castea"), so re-cast even without --force. Casting runs when
            # ``force or not real_path.is_file() or stale``.
            stale = real_path.is_file() and any(
                ref.stat().st_mtime > real_path.stat().st_mtime for ref in refs
            )
            if real_path.is_file() and not force and not stale:
                body_note = ""
                if with_body_sheets and _render_body_sheet(
                    project_dir, slug, client, base_url, client_id, force=force,
                    profile=profile,
                ) is not None:
                    body_note = " + headless body sheet"
                results.append(
                    CastResult(
                        name,
                        "skipped",
                        path=real_path,
                        detail=f"live-action ref exists{body_note}",
                    )
                )
                continue
            # Live-Action Actor-First default: a NON-v2v project (the
            # erase_overlays gate excludes --strict-v2v) whose Director wrote
            # a character_profiles sheet and has NO anime reference on disk
            # casts the actor from TEXT ONLY — Z-Image-Turbo renders a clean
            # studio headshot (no upload, no web search, no source frame).
            # The portrait becomes picture 1/2 of every keyframe that
            # references the character (v2v_mode=False routes keyframes
            # through the classic Qwen Edit character path).
            # ``ignore_refs`` (--from-profile) takes this route EVEN with
            # refs on disk: the web reference is bad, the sheet is truth.
            if (ignore_refs or not refs) and profile and not erase_overlays:
                try:
                    # Creature sheets cast on the non-human anatomy route
                    # (mahoraga_casting): the human head-and-shoulders
                    # framing would draw a human face on the creature.
                    profile_template = (
                        PROFILE_CREATURE_CASTING_PROMPT
                        if _is_creature_profile(profile)
                        else PROFILE_CASTING_PROMPT
                    )
                    workflow = patch_z_image_workflow(
                        load_workflow(Z_IMAGE_WORKFLOW),
                        # Bonus --note: the operator note rides LAST here
                        # too (strongest recency, same as the Qwen path).
                        prompt=f"{profile_template.format(profile=profile)}"
                        f"{_casting_note_clause(note)}",
                        # Identity reference only: the safe negative guards
                        # the photorealistic 35mm sheet (never 2D/anime).
                        negative_prompt=V2V_SAFE_NEGATIVE,
                        # Fixed portrait framing, never the reel aspect.
                        width=Z_IMAGE_WIDTH,
                        height=Z_IMAGE_HEIGHT,
                        seed=_new_seed(),
                    )
                    prompt_id = queue_prompt(client, base_url, workflow, client_id)
                    entry = wait_for_completion(
                        client, base_url, prompt_id, client_id=client_id
                    )
                    items = extract_output_items(entry)
                    if not items:
                        raise RuntimeError(
                            "ComfyUI returned no output for the casting prompt"
                        )
                    download_view(client, base_url, items[0], real_path)
                except _RENDER_ERRORS as exc:
                    results.append(CastResult(name, "failed", detail=str(exc)))
                    continue
                body_note = ""
                if with_body_sheets and _render_body_sheet(
                    project_dir, slug, client, base_url, client_id, force=force,
                    profile=profile,
                ) is not None:
                    body_note = " + headless body sheet"
                results.append(
                    CastResult(
                        name,
                        "cast",
                        path=real_path,
                        detail="actor-first portrait generated from the "
                        "Director character profile (Z-Image-Turbo)"
                        f"{body_note}",
                    )
                )
                continue
            if not refs:
                # Bloque 7 hybrid auto-cast: score the character's source
                # frames by visual_hint. A positively scored frame (face /
                # frontal markers) casts offline from the source video —
                # faithful, no internet needed. When EVERY frame scores <= 0
                # (the character is faceless in every shot), first try a clean
                # full-body reference from the web image search (context-aware
                # query from the series title). If that lands nothing too, the
                # character is SKIPPED: casting from a faceless/headless-torso
                # frame invents a human face (the gon_vs_pitou women), so the
                # scenes rely on the source frame + text profile instead.
                # Fix 4b: EVERY auto-obtained candidate (the frame copy or
                # the web image) passes the VLM face gate before it may cast
                # — a frame the VLM reads as face-down/body-part is deleted
                # and the web search gets a chance; when no candidate
                # survives the gate, the character is SKIPPED.
                fallback, best_score = _v2v_fallback_ref_scored(project_dir, slug)
                if fallback is not None and best_score > 0:
                    refs_dir = project_dir / "00_refs"
                    refs_dir.mkdir(parents=True, exist_ok=True)
                    frame_copy = refs_dir / f"{slug}.png"
                    shutil.copyfile(fallback, frame_copy)
                    if _v2v_auto_ref_has_clear_face(
                        frame_copy, name, (character_profiles or {}).get(slug, ""), settings
                    ):
                        refs = find_character_refs(refs_dir, slug)
                    else:
                        # The VLM reads NO clear face in the frame: delete
                        # the copy and give the web image search a chance.
                        frame_copy.unlink(missing_ok=True)
                        try:
                            ensure_character_refs(
                                [name],
                                project_dir,
                                context=_v2v_series_context(project_dir),
                            )
                        except Exception as exc:  # noqa: BLE001 -- best-effort web step
                            warnings.warn(
                                f"web reference search failed for '{name}': {exc}",
                                stacklevel=2,
                            )
                        refs = find_character_refs(project_dir / "00_refs", slug)
                        if refs and not _v2v_auto_ref_has_clear_face(
                            refs[0], name, (character_profiles or {}).get(slug, ""), settings
                        ):
                            refs[0].unlink(missing_ok=True)
                            refs = []
                        if not refs:
                            results.append(_no_clear_face_skip(name))
                            continue
                elif fallback is not None:
                    try:
                        ensure_character_refs(
                            [name],
                            project_dir,
                            context=_v2v_series_context(project_dir),
                        )
                    except Exception as exc:  # noqa: BLE001 -- best-effort web step
                        warnings.warn(
                            f"web reference search failed for '{name}': {exc}",
                            stacklevel=2,
                        )
                    refs = find_character_refs(project_dir / "00_refs", slug)
                    if refs and not _v2v_auto_ref_has_clear_face(
                        refs[0], name, (character_profiles or {}).get(slug, ""), settings
                    ):
                        # The web image also fails the face gate: delete it
                        # and skip rather than cast an unvalidated face.
                        refs[0].unlink(missing_ok=True)
                        refs = []
                    if not refs:
                        # No clear facial reference exists anywhere: skip this
                        # character rather than hallucinate a face from a
                        # faceless frame. No copy, no portrait, no upload.
                        results.append(_no_clear_face_skip(name))
                        continue
            if not refs:
                results.append(
                    CastResult(
                        name,
                        "failed",
                        detail=(
                            f"no anime reference in 00_refs/ for '{name}' "
                            "(run studio refs first)"
                        ),
                    )
                )
                continue
            # The reference photo IS the fidelity anchor (root-cause fix,
            # levi_vs_beast_v3): the Director's text sheet — which carried
            # traits like "East Asian + undercut" that re-cast Levi as a
            # shaved military soldier over his official photo — NEVER joins
            # the Qwen Edit prompt while references exist. v2v casting stays
            # faithful for the same reason (gon_vs_pitou_v5: the profile
            # steered Qwen Edit toward an INVENTED identity, Pitou cast as a
            # man in shorts). Profiles survive only for the Z-Image no-photo
            # fallback and the VLM reconciliation gate. The creature flag
            # (mahoraga_casting) is the ONE thing the profile still decides
            # here — it swaps the prompt BASE for the non-human anatomy
            # route without re-activating the text anchor.
            prompt = _casting_prompt(
                refs, "", erase_overlays=erase_overlays, note=note,
                creature=_is_creature_profile(profile),
            )
            # Settei case: the sheet is picture 1 and at most one extra face
            # close-up joins as picture 2. Multi-angle case: every numbered
            # photo (2-3) is uploaded; patch_qwen_edit_workflow clones the
            # LoadImage nodes and wires image2/image3.
            upload_refs = refs[:2] if _is_settei_sheet(refs[0]) else refs
            try:
                # 9:16 projects center-crop horizontal references to a vertical
                # 3:4 frame before upload (levi_vs_beast_v3: the 16:9
                # beast_titan.jpg dragged scenes 02/05/08/11 landscape through
                # FluxKontextImageScale). Normalized copies live in a
                # TemporaryDirectory: 00_refs/ is NEVER mutated.
                with TemporaryDirectory() as norm_dir:
                    normalized_refs = [
                        _normalize_ref_aspect(
                            ref, landscape=landscape, dest_dir=Path(norm_dir)
                        )
                        for ref in upload_refs
                    ]
                    uploaded_images = [
                        upload_image(client, base_url, ref)
                        for ref in normalized_refs
                    ]
                workflow = patch_qwen_edit_workflow(
                    load_workflow(QWEN_WORKFLOW),
                    uploaded_images=uploaded_images,
                    prompt=prompt,
                    # v2v casting gets the same safe negative as the v2v
                    # keyframe route: the reference is a 2D source-video frame
                    # and the portrait must come out photorealistic, never
                    # 2D/anime/lineart. Classic casting keeps the negative
                    # empty: any negative token could push Qwen Edit to erase
                    # facial tattoos or "normalize" dyed anime hair.
                    negative_prompt=V2V_SAFE_NEGATIVE if erase_overlays else "",
                )
                prompt_id = queue_prompt(client, base_url, workflow, client_id)
                entry = wait_for_completion(
                    client, base_url, prompt_id, client_id=client_id
                )
                items = extract_output_items(entry)
                if not items:
                    raise RuntimeError("ComfyUI returned no output for the casting prompt")
                download_view(client, base_url, items[0], real_path)
            except _RENDER_ERRORS as exc:
                results.append(CastResult(name, "failed", detail=str(exc)))
                continue
            body_note = ""
            if with_body_sheets and _render_body_sheet(
                project_dir, slug, client, base_url, client_id, force=force,
                profile=profile,
            ) is not None:
                body_note = " + headless body sheet"
            results.append(
                CastResult(
                    name,
                    "cast",
                    path=real_path,
                    detail=f"live-action reference generated{body_note}",
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


def _find_state_base_image(project_dir: Path, base_slug: str) -> Path | None:
    """The base character's CAST portrait (``<base>_real.png``/``.jpg``), or None.

    States derive from the cast live-action portrait ONLY — never from the raw
    anime reference: :data:`STATE_CASTING_PROMPT` preserves the portrait's
    identity, bone structure, apparent age and 35mm casting style, so an
    uncast base has nothing to derive from and the state FAILS with a detail
    naming the missing portrait instead of hallucinating a new identity.
    """
    refs_dir = project_dir / "00_refs"
    for suffix in (".png", ".jpg"):
        candidate = refs_dir / f"{base_slug}_real{suffix}"
        if candidate.is_file():
            return candidate
    return None


def cast_character_states(
    project_dir: Path,
    character_states: dict[str, CharacterStateSpec],
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    force: bool = False,
    with_body_sheets: bool = False,
) -> list[CastResult]:
    """Derive alternate casting states from already-cast character portraits.

    Multi-state casting: each ``(state_slug, spec)`` entry of
    ``manifest.character_states`` uploads the base character's cast portrait
    ``00_refs/<base>_real.png`` as picture 1 of Qwen Edit with
    :data:`STATE_CASTING_PROMPT` — identity, bone structure, apparent age and
    the 35mm casting style are preserved and ONLY ``spec.prompt`` is applied
    (battle damage, an armor variant, an aged-up look) — and saves the result
    to ``00_refs/<state_slug>_real.png`` at the fixed portrait framing
    (``Z_IMAGE_WIDTH``x``Z_IMAGE_HEIGHT``, :data:`V2V_SAFE_NEGATIVE`). The
    state portrait is found automatically by every downstream consumer once
    it exists (``_find_character_image`` probes ``<slug>_real.png``), so
    scenes referencing the state slug through ``character_refs`` cast from it
    with zero extra wiring.

    Idempotency mirrors :func:`cast_characters`: an existing state portrait is
    skipped unless ``force`` or the base portrait is NEWER than it (a re-cast
    base auto-refreshes its states). A state whose base has no cast portrait
    FAILS with a detail naming the missing base (cast the character first).
    ``with_body_sheets=True`` additionally renders the headless
    ``00_refs/<state_slug>_body.png`` sheet for every state portrait (an
    existing sheet is kept unless ``force``; failures never fail the state).
    """
    settings = settings or get_settings()
    base_url = settings.comfyui_url
    owns_client = client is None
    client = client or default_client()
    client_id = uuid.uuid4().hex
    results: list[CastResult] = []
    try:
        for state_slug, spec in character_states.items():
            if not state_slug:
                continue
            base_image = _find_state_base_image(project_dir, spec.base)
            dest = project_dir / "00_refs" / f"{state_slug}_real.png"
            # Auto-refresh: a re-cast base portrait (newer mtime) invalidates
            # the derived states — same discipline as cast_characters.
            stale = (
                base_image is not None
                and dest.is_file()
                and base_image.stat().st_mtime > dest.stat().st_mtime
            )
            if dest.is_file() and not force and not stale:
                body_note = ""
                if with_body_sheets and _render_body_sheet(
                    project_dir, state_slug, client, base_url, client_id, force=force
                ) is not None:
                    body_note = " + headless body sheet"
                results.append(
                    CastResult(
                        state_slug,
                        "skipped",
                        path=dest,
                        detail=f"state portrait exists{body_note}",
                    )
                )
                continue
            if base_image is None:
                results.append(
                    CastResult(
                        state_slug,
                        "failed",
                        detail=(
                            f"no cast portrait 00_refs/{spec.base}_real.png for "
                            f"state '{state_slug}' (cast the base character first)"
                        ),
                    )
                )
                continue
            try:
                uploaded = upload_image(client, base_url, base_image)
                workflow = patch_qwen_edit_workflow(
                    load_workflow(QWEN_WORKFLOW),
                    uploaded_images=[uploaded],
                    prompt=STATE_CASTING_PROMPT.format(
                        state_prompt=spec.prompt.strip()
                    ),
                    negative_prompt=V2V_SAFE_NEGATIVE,
                    # Fixed portrait framing, never the reel aspect (same
                    # contract as the base casting portraits).
                    width=Z_IMAGE_WIDTH,
                    height=Z_IMAGE_HEIGHT,
                    seed=_new_seed(),
                )
                prompt_id = queue_prompt(client, base_url, workflow, client_id)
                entry = wait_for_completion(
                    client, base_url, prompt_id, client_id=client_id
                )
                items = extract_output_items(entry)
                if not items:
                    raise RuntimeError(
                        "ComfyUI returned no output for the state casting prompt"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                download_view(client, base_url, items[0], dest)
            except _RENDER_ERRORS as exc:
                results.append(CastResult(state_slug, "failed", detail=str(exc)))
                continue
            body_note = ""
            if with_body_sheets and _render_body_sheet(
                project_dir, state_slug, client, base_url, client_id, force=force
            ) is not None:
                body_note = " + headless body sheet"
            results.append(
                CastResult(
                    state_slug,
                    "cast",
                    path=dest,
                    detail=f"casting state derived from {spec.base}{body_note}",
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


# ---------------------------------------------------------------------------
# Stage B: keyframes (Qwen Edit multi-character / Z-Image-Turbo environment)
# ---------------------------------------------------------------------------


def _new_seed() -> int:
    return random.SystemRandom().getrandbits(48)


def load_manifest(project_dir: Path) -> ProjectManifest:
    """Read and validate ``<project_dir>/manifest.json``.

    Counterpart of :func:`persist_manifest`; every pipeline stage that starts
    from an existing project uses this so the strict Pydantic contract is
    enforced on load, not just on save.
    """
    manifest_path = project_dir / "manifest.json"
    return ProjectManifest.model_validate(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )


def persist_manifest(project_dir: Path, manifest: ProjectManifest) -> None:
    """Serialize ``manifest`` to ``<project_dir>/manifest.json``.

    The studio-wide persistence format: ``indent=2``, ``ensure_ascii=False``
    and a trailing newline. Shared by every pipeline stage that mutates the
    manifest (comfy renders, TTS, assembly, revision, MCP server).
    """
    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


# Scene prompts that explicitly declare the absence of a normal human face
# (faceless specters, pure aura shots, torso-only/headless frames). Forcing
# the youth-facial preservation formula on these made Qwen Edit invent a
# human head with cartoon eyes on top of a dark torso.
_FACELESS_SHOT_MARKERS = (
    "no visible human face",
    "no human facial features",
    "faceless",
    "no face",
    "torso-only",
    "no head",
)

#: Fix 5a: framings/wordings in which a cast portrait must NOT join the v2v
#: keyframe as picture 2/3. These shots show no castable face (macro body
#: parts, silhouettes, back views, faceless/aura specters, pure
#: environments), and the portrait injection was dragging a second face or
#: body into the frame (the gon_vs_pitou extra_person scenes). Word-boundary
#: regexes, matched against ``image_prompt`` + ``visual_hint`` together.
_PORTRAIT_GATE_SHOT_TYPES = ("macro_detail", "silhouette", "back_view", "environment")
_PORTRAIT_GATE_MARKERS = (
    r"\bmacro\b",
    r"\bextreme\s+close[\s-]up\b",
    r"\bhand\b",
    r"\bfist\b",
    r"\btorso[\s-]only\b",
    r"\bsilhouette\b",
    r"\bfaceless\b",
    r"\bface[\s-]down\b",
    r"\bfrom\s+behind\b",
    r"\bback\s+view\b",
    r"\bno\s+face\b",
    r"\bno\s+head\b",
)


def _scene_uses_portrait_refs(scene: Scene) -> bool:
    """True when a v2v scene may take cast portraits as picture 2/3 (Fix 5a).

    False for shots that cannot show a cast face: an un-castable ``shot_type``
    (macro/silhouette/back_view/environment), ``has_clear_face=False``
    metadata, or faceless/body-part framing wording in ``image_prompt`` or
    the Bloque 8 ``visual_hint``. The portrait would inject a second face or
    body into exactly those shots.
    """
    if scene.shot_type in _PORTRAIT_GATE_SHOT_TYPES:
        return False
    if scene.has_clear_face is False:
        return False
    lowered = f"{scene.image_prompt} {scene.visual_hint or ''}".lower()
    return not any(re.search(pattern, lowered) for pattern in _PORTRAIT_GATE_MARKERS)

# The safe negative shared by the photorealistic KEYFRAME/CASTING routes:
# v2v keyframes, the classic Qwen Edit character route and actor-first
# Z-Image casting (classic casting from manual refs keeps it empty — any
# negative token could push Qwen Edit to erase facial tattoos or "normalize"
# dyed anime hair). It names every known 2D->real translation failure mode:
# the 2D art style itself (2d/anime/anime face/lineart/cel shading/flat
# color/cartoon/illustration/drawing — the gon_vs_pitou_v5 keyframes kept 2D
# faces pasted onto the translation), the split-screen diptych and the
# doll-face/oversized-eyes artifact (scene_06), burned-in text, the
# adult_gon_vs_meruem v3 collage family (boxing gloves on bare-knuckle
# cast, split collages, inset faces, floating disembodied heads and the
# same character duplicated into two bodies) and the asta_yuno_vs_licht
# film-set artifact family: the environment-plate prompts' "cinema"/
# "location plate" jargon made the models render clapperboards and movie
# slates into the plates, so every physical film-production object is
# named in the negative (ENV_SAFE_NEGATIVE inherits it by derivation).
V2V_SAFE_NEGATIVE = (
    "2d, anime, anime face, lineart, cel shading, flat color, cartoon, "
    "illustration, drawing, 3d cgi, split screen, diptych, collage, two "
    "panels, oversized eyes, doll face, subtitles, watermark, text, "
    "boxing gloves, split collage, inset face, floating disembodied head, "
    "duplicate character, clapperboard, movie slate, clapboard, film "
    "slate, director board, camera, cinema camera, tripod, film crew, "
    "production equipment"
)

# FASE A Continuity Engine: the empty location plate prompt (zero people,
# consistent sky/ground/atmosphere) and its negative — the v2v safe negative
# plus every people blocker, so a stray figure on the plate can never leak
# into the keyframes and clips grounded on it. The wide establishing
# framing adds the depth cues Z-Image-Turbo needs for a convincing plate;
# the "cinema"/"location plate" jargon is gone so no clapperboard or movie
# slate is ever painted into it.
ENVIRONMENT_ANCHOR_PROMPT = (
    "Ultra-photorealistic wide establishing landscape photograph of an empty "
    "background scene, completely uninhabited setting with zero people and "
    "zero characters, consistent sky, lighting, ground and atmosphere: "
    "{description}"
)
ENV_SAFE_NEGATIVE = (
    V2V_SAFE_NEGATIVE
    + ", person, human, character, crowd, portrait, silhouette, "
    "shack, sign, signboard, hut, bush, shrub, "
    "neon puddles, glowing paint, energy beam, laser beam"
)

# Production finding (asta_yuno_vs_licht_canon): static-VFX plates grew
# "neon puddle"/"energy beam" artifacts and fairy-tale castles the location
# never asked for. The VFX blockers ride ENV_SAFE_NEGATIVE unconditionally;
# the castle blockers are appended per description by
# :func:`_env_safe_negative` UNLESS the description explicitly asks for a
# castle (blocking castles in a castle location fights the plate itself).
_ENV_CASTLE_BLOCKERS = "medieval castle, fairytale castle"
_CASTLE_REQUEST_RE = re.compile(r"\bcastles?\b", re.IGNORECASE)


def _env_safe_negative(description: str) -> str:
    """The plate negative plus castle blockers, unless the location
    description (or a phase prompt over it) explicitly requests a castle."""
    if _CASTLE_REQUEST_RE.search(description or ""):
        return ENV_SAFE_NEGATIVE
    return f"{ENV_SAFE_NEGATIVE}, {_ENV_CASTLE_BLOCKERS}"

# Evolving environment phases: picture 1 is the BASE location plate
# (00_refs/env_<base>.png) and the phase changes ONLY sky/lighting/weather/
# destruction — geography, horizon, architecture and camera framing stay
# locked, so scenes grounding on the phase plate still read as the SAME
# location (the Continuity Engine contract). {phase_prompt} carries the
# state change (already through _strip_negative_noun_clauses). Rendered
# through Qwen Edit at the project aspect with ENV_SAFE_NEGATIVE.
LOCATION_PHASE_PROMPT = (
    "Transform the empty background scene in picture 1 into a new "
    "state of the SAME location: keep the exact geography, horizon line, "
    "architecture, ground layout and camera framing of picture 1 UNCHANGED, "
    "and change ONLY the following: {phase_prompt}. Ultra-photorealistic "
    "empty background scene, completely uninhabited setting with "
    "zero people and zero characters."
)

# Negated scene nouns are word-traps for the image models: "zero buildings"
# or "no trees" in a location description paints the negated noun as a
# positive prompt token (the adult_gon_vs_meruem v5 plates grew shacks and
# signs from "zero shacks, zero signs"). The strip removes every
# zero/no/without + scene-noun clause BEFORE the description reaches
# ENVIRONMENT_ANCHOR_PROMPT; the template's own "zero people and zero
# characters" stays (proven safe: ENV_SAFE_NEGATIVE blocks every people
# token). Clause nouns follow the negative_noun_trap_in_location linter rule.
_NEGATIVE_NOUN_CLAUSE_RE = re.compile(
    # The optional leading connector makes inline phrases vanish whole:
    # "sand with zero buildings under a sky" -> "sand under a sky", never
    # a dangling "with".
    r"(?:\b(?:with|and|or)\s+)?"
    r"\b(?:zero|no|without)\s+"
    r"(?:(?:any|the|a|an)\s+)?"
    r"(?:[A-Za-z]+\s+){0,2}"
    r"(?:buildings?|shacks?|signs?|houses?|structures?|towers?|temples?|"
    r"trees?|grass|vegetation|bush(?:es)?|plants?|people|crowds?|"
    r"figures?|characters?)\b",
    re.IGNORECASE,
)


def _strip_negative_noun_clauses(description: str) -> str:
    """Drop negated scene nouns from a location description (word-trap fix).

    ``"a cracked arena of red sand, zero buildings, no trees, overcast sky"``
    becomes ``"a cracked arena of red sand, overcast sky"``: every
    ``zero/no/without + scene-noun`` clause goes (list items vanish whole,
    inline phrases vanish with their dangling connector), leftover
    punctuation and whitespace are cleaned, and the result is stripped. Only
    the negated noun is removed — positive descriptions of what EXISTS are
    never touched. Applied to ``manifest.locations`` descriptions in
    :func:`render_environments`; ``ENVIRONMENT_ANCHOR_PROMPT`` itself is not
    modified.
    """
    text = description
    # Comma-separated clauses that ARE the negation phrase vanish whole.
    parts = [part.strip() for part in text.split(",")]
    kept = [
        part
        for part in parts
        if part and not _NEGATIVE_NOUN_CLAUSE_RE.fullmatch(part)
    ]
    text = ", ".join(kept)
    # Inline negation phrases inside a kept clause ("sand with zero
    # buildings, sky") vanish with a space.
    text = _NEGATIVE_NOUN_CLAUSE_RE.sub(" ", text)
    # Dangling connectors left by an inline removal ("sand with, sky",
    # "a desert with ").
    text = re.sub(r"\b(?:with|and|or)\s*(?=\s*,)", "", text)
    text = re.sub(r"\b(?:with|and|or)\s*$", "", text)
    # Comma/whitespace hygiene from the list-item removals.
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"\s+([.;])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip(" ,;.")


# Production finding (asta_yuno_vs_licht_canon): 2D style words inside
# color_atmosphere ("anime grading", "cel-shaded highlights") leak 2D
# rendering into the supposedly photorealistic environment plates. The
# atmosphere phrase must describe ONLY real-world light/color, so the style
# tokens are stripped before the atmosphere is stamped into the plate prompt.
_2D_STYLE_TOKEN_RE = re.compile(
    r"\b(?:anime|manga|cel[-\s]?shaded|2d)\b",
    re.IGNORECASE,
)


def _strip_2d_style_tokens(text: str) -> str:
    """Drop 2D-style tokens from a color-atmosphere phrase (2D-leak guard).

    ``"anime teal grading, cel-shaded rim light"`` becomes ``"teal grading,
    rim light"``: every anime/manga/cel-shaded/2d token vanishes (any case,
    ``cel shaded`` included), leftover separators and whitespace are cleaned.
    Only the style tokens are removed — the real light/color words stay.
    """
    cleaned = _2D_STYLE_TOKEN_RE.sub(" ", text)
    cleaned = re.sub(r"\s+,", ",", cleaned)
    cleaned = re.sub(r",\s*,+", ",", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,;.")


def _find_environment_image(project_dir: Path, location_id: str | None) -> Path | None:
    """The ``00_refs/env_<slug>.png`` (or ``.jpg``) plate for a location, or None.

    Casting safety: the ``env_`` prefix can never collide with a character
    pattern — ``_find_character_image``/``refs.find_character_refs`` probe
    exact ``<slug>_settei``/``<slug>_1..3``/``<slug>_real``/``<slug>`` names
    and ``supervisor._ref_portraits`` globs ``*_real.*`` only.
    """
    if not location_id:
        return None
    refs_dir = project_dir / "00_refs"
    if not refs_dir.is_dir():
        return None
    for suffix in (".png", ".jpg"):
        candidate = refs_dir / f"env_{slugify_name(location_id)}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def render_environments(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    force: bool = False,
) -> list[CastResult]:
    """Render one empty Z-Image-Turbo location plate per manifest location.

    FASE A Continuity Engine: each ``(location_id, description)`` entry of
    ``manifest.locations`` becomes ``00_refs/env_<slug>.png`` — a completely
    uninhabited 35mm plate (``ENVIRONMENT_ANCHOR_PROMPT`` +
    ``ENV_SAFE_NEGATIVE``) at the project aspect (720x1280 / 1280x720) that
    keyframes and clips ground their sky/lighting/palette on. Existing plates
    are skipped unless ``force``. Cast portraits (``*_real.png``) are NEVER
    touched, and the ``env_`` prefix is invisible to
    ``refs.find_character_refs`` / ``supervisor._ref_portraits``.

    Evolving environments: AFTER the base plates, each
    ``(phase_slug, spec)`` entry of ``manifest.location_phases`` derives
    ``00_refs/env_<phase_slug>.png`` from its base plate
    ``00_refs/env_<spec.base>.png`` through Qwen Edit
    (:data:`LOCATION_PHASE_PROMPT` + ``ENV_SAFE_NEGATIVE``): geography,
    horizon and architecture stay locked while ONLY sky/lighting/weather/
    destruction evolve per ``spec.prompt`` (negated-noun clauses stripped).
    A phase whose base plate is missing FAILS with a detail naming it; an
    existing phase plate is skipped unless ``force`` or the base plate is
    newer (a re-rendered base auto-refreshes its phases).
    """
    settings = settings or get_settings()
    base_url = settings.comfyui_url
    owns_client = client is None
    client = client or default_client()
    landscape = manifest.aspect_ratio == "16:9"
    width = Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH
    height = Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT
    results: list[CastResult] = []
    try:
        for loc_id, description in manifest.locations.items():
            if not loc_id or not description.strip():
                continue
            dest = project_dir / "00_refs" / f"env_{slugify_name(loc_id)}.png"
            if dest.is_file() and not force:
                results.append(
                    CastResult(
                        loc_id,
                        "skipped",
                        path=dest,
                        detail="environment anchor exists",
                    )
                )
                continue
            try:
                client_id = uuid.uuid4().hex
                prompt = ENVIRONMENT_ANCHOR_PROMPT.format(
                    # Word-trap fix: negated scene nouns ("zero buildings")
                    # never reach the image model — only what EXISTS does.
                    description=_strip_negative_noun_clauses(description)
                )
                # 2D-leak guard: color_atmosphere style words ("anime",
                # "cel-shaded") must never reach the photorealistic plate.
                atmosphere = _strip_2d_style_tokens(
                    (manifest.color_atmosphere or "").strip()
                )
                if atmosphere:
                    prompt = f"{prompt} Color atmosphere: {atmosphere}."
                dest.parent.mkdir(parents=True, exist_ok=True)
                workflow = patch_z_image_workflow(
                    load_workflow(Z_IMAGE_WORKFLOW),
                    prompt=prompt,
                    negative_prompt=_env_safe_negative(description),
                    width=width,
                    height=height,
                    seed=_new_seed(),
                )
                prompt_id = queue_prompt(client, base_url, workflow, client_id)
                entry = wait_for_completion(
                    client, base_url, prompt_id, client_id=client_id
                )
                items = extract_output_items(entry)
                if not items:
                    raise RuntimeError(
                        "ComfyUI returned no output for the environment plate"
                    )
                download_view(client, base_url, items[0], dest)
            except _RENDER_ERRORS as exc:
                results.append(CastResult(loc_id, "failed", detail=str(exc)))
                continue
            results.append(
                CastResult(
                    loc_id,
                    "rendered",
                    path=dest,
                    detail="environment anchor plate (Z-Image-Turbo)",
                )
            )
        # Evolving environments: derive each phase plate from its base plate
        # (rendered above in this same call, so the base is always fresh on
        # disk). Qwen Edit keeps the geography locked and evolves ONLY the
        # requested sky/lighting/weather/destruction state.
        for phase_slug, spec in manifest.location_phases.items():
            if not phase_slug:
                continue
            base_plate = _find_environment_image(project_dir, spec.base)
            dest = project_dir / "00_refs" / f"env_{phase_slug}.png"
            # Auto-refresh: a re-rendered base plate (newer mtime) invalidates
            # the derived phases — same discipline as the casting states.
            stale = (
                base_plate is not None
                and dest.is_file()
                and base_plate.stat().st_mtime > dest.stat().st_mtime
            )
            if dest.is_file() and not force and not stale:
                results.append(
                    CastResult(
                        phase_slug,
                        "skipped",
                        path=dest,
                        detail="environment phase exists",
                    )
                )
                continue
            if base_plate is None:
                results.append(
                    CastResult(
                        phase_slug,
                        "failed",
                        detail=(
                            f"no base environment plate "
                            f"00_refs/env_{slugify_name(spec.base)}.png for phase "
                            f"'{phase_slug}' (render the base location first)"
                        ),
                    )
                )
                continue
            try:
                client_id = uuid.uuid4().hex
                prompt = LOCATION_PHASE_PROMPT.format(
                    # Word-trap fix (same as the base plates): negated scene
                    # nouns never reach the image model.
                    phase_prompt=_strip_negative_noun_clauses(spec.prompt)
                )
                # 2D-leak guard: same strip as the base plates.
                atmosphere = _strip_2d_style_tokens(
                    (manifest.color_atmosphere or "").strip()
                )
                if atmosphere:
                    prompt = f"{prompt} Color atmosphere: {atmosphere}."
                dest.parent.mkdir(parents=True, exist_ok=True)
                uploaded = upload_image(client, base_url, base_plate)
                workflow = patch_qwen_edit_workflow(
                    load_workflow(QWEN_WORKFLOW),
                    uploaded_images=[uploaded],
                    prompt=prompt,
                    # Castle blockers consider BOTH the phase prompt and the
                    # base location description: a phase evolving a castle
                    # base must not block the castles it inherits.
                    negative_prompt=_env_safe_negative(
                        f"{spec.prompt} {manifest.locations.get(spec.base, '')}"
                    ),
                    width=width,
                    height=height,
                    seed=_new_seed(),
                )
                prompt_id = queue_prompt(client, base_url, workflow, client_id)
                entry = wait_for_completion(
                    client, base_url, prompt_id, client_id=client_id
                )
                items = extract_output_items(entry)
                if not items:
                    raise RuntimeError(
                        "ComfyUI returned no output for the environment phase"
                    )
                download_view(client, base_url, items[0], dest)
            except _RENDER_ERRORS as exc:
                results.append(CastResult(phase_slug, "failed", detail=str(exc)))
                continue
            results.append(
                CastResult(
                    phase_slug,
                    "rendered",
                    path=dest,
                    detail="environment phase plate (Qwen Edit over base plate)",
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


def _extract_last_frame(clip_path: Path, dest: Path) -> Path | None:
    """Write the last frame of ``clip_path`` to ``dest`` via ffmpeg, or None.

    FASE A visual chaining: ``-sseof -0.15`` seeks 0.15s before the end so
    the grabbed frame IS the clip's final frame (the exact pose/lighting the
    next scene must continue from). Fail-soft: a missing clip, a broken
    ffmpeg or an empty output all return None — the caller falls back to the
    previous keyframe instead of failing the render.
    """
    if not clip_path.is_file():
        return None
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-sseof",
                "-0.15",
                "-i",
                str(clip_path),
                "-frames:v",
                "1",
                str(dest),
            ],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, OSError):
        return None
    if not dest.is_file() or dest.stat().st_size == 0:
        return None
    return dest


def _chain_reference_valid(manifest: ProjectManifest, scene: Scene) -> bool:
    """True when the scene declares a valid backward chain reference.

    ``chain_last_frame`` scenes chain from ``continue_from_scene``; the schema
    validator already rejects self/forward references, but both render stages
    re-check defensively (a hand-edited manifest must never chain into the
    future) and require the referenced scene to exist.
    """
    if scene.continue_from_scene is None:
        return False
    if scene.continue_from_scene >= scene.scene_id:
        return False
    return any(s.scene_id == scene.continue_from_scene for s in manifest.scenes)


def _resolve_chained_keyframe(
    project_dir: Path,
    manifest: ProjectManifest,
    scene: Scene,
) -> Path | None:
    """The previous clip's last frame as this scene's FL2VA start keyframe.

    Chained hybrid route (``chain_last_frame``): when the previous scene's
    rendered clip is on disk, its exact final frame is extracted with
    :func:`_extract_last_frame` into ``01_images/scene_<id>_chained.png`` and
    fed to MiniMax H3 FL2VA as the start keyframe — the chain continues from
    the real animated end-state (pose/lighting the previous clip actually
    landed on) instead of a fresh Qwen Edit keyframe. None when the scene has
    no valid backward ``continue_from_scene`` reference or the previous clip
    cannot be read; the caller falls back to the scene keyframe (or skips)
    instead of failing the render.
    """
    if not _chain_reference_valid(manifest, scene):
        return None
    prev = next(
        s for s in manifest.scenes if s.scene_id == scene.continue_from_scene
    )
    if not prev.clip_path:
        return None
    clip = project_dir / prev.clip_path
    dest = project_dir / "01_images" / f"scene_{scene.scene_id:02d}_chained.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    return _extract_last_frame(clip, dest)


def _resolve_continuity_frame(
    project_dir: Path,
    manifest: ProjectManifest,
    scene: Scene,
    *,
    temp_dir: Path,
) -> Path | None:
    """The previous shot's final frame (or keyframe), or None.

    Priority 1: the previous scene's rendered clip — its LAST frame is
    extracted into ``temp_dir`` (``cont_<prev>.png``) so the chain continues
    from the exact animated end-state. Priority 2: the previous scene's
    keyframe (already on disk). None when the scene has no backward
    ``continue_from_scene`` reference, the reference is defensive-invalid
    (self/forward/unknown), or the previous scene has neither asset on disk.
    """
    if scene.continue_from_scene is None or scene.continue_from_scene >= scene.scene_id:
        return None
    prev = next(
        (s for s in manifest.scenes if s.scene_id == scene.continue_from_scene), None
    )
    if prev is None:
        return None
    if (
        scene.character_refs
        and prev.character_refs
        and set(scene.character_refs).isdisjoint(prev.character_refs)
    ):
        # Cinema v7: a HARD cast swap between two chained scenes. Carrying
        # the previous scene's last frame would drag the old actor's face and
        # body into the new scene (adult_gon_vs_meruem: Meruem's continuity
        # frame bled into Gon's shots). Two non-empty, disjoint cast lists
        # break the chain and let the scene start fresh; empty lists stay on
        # the historical behavior (environment plates / untagged scenes).
        return None
    if prev.clip_path:
        clip = project_dir / prev.clip_path
        frame = _extract_last_frame(clip, temp_dir / f"cont_{prev.scene_id:02d}.png")
        if frame is not None:
            return frame
    if prev.image_path:
        image = project_dir / prev.image_path
        if image.is_file():
            return image
    return None


def _v2v_keyframe_prompt(
    landscape: bool,
    portraits: int,
    scene_prompt: str = "",
    *,
    has_characters: bool = True,
    is_faceless: bool = False,
    profile_anchor: str = "",
    qa_note: str = "",
) -> str:
    """Qwen Edit prompt for the v2v keyframe route: PURE translation.

    Root-cause fix (gon_vs_pitou_v5): the old prompt injected ~300 words of
    T2I text (the Gemini ``image_prompt`` as "Scene and character context"
    plus the ``character_profiles`` text anchor) and Qwen Edit IGNORED
    picture 1, inventing an alternate cast and location (castillos, cabezotas
    en ventanas de piedra, Pitou as a man, a 2D face pasted onto scene_10).
    picture 1 is now the ONLY creative input: composition, framing, zoom,
    pose, apparent age, gender, hairstyle, clothing, lighting and background
    are preserved literally, and the cast portraits (picture 2/3) contribute
    facial identity ONLY.

    Three branches: pure environment (``has_characters=False``),
    faceless/silhouette (``is_faceless`` OR a ``_FACELESS_SHOT_MARKERS`` hit
    in ``scene_prompt``), normal character. ``scene_prompt`` and
    ``profile_anchor`` are kept for retrocompat but NEVER injected:
    ``scene_prompt`` only drives the faceless-marker detection and
    ``profile_anchor`` is ignored on every branch. ``qa_note`` appends the
    QA-retry reinforcement (the retry used to concatenate it into
    ``image_prompt``, which this pure-translation prompt never reads).
    """
    framing = "widescreen 16:9 anamorphic" if landscape else "vertical 9:16"
    if not has_characters:
        # Pure environment / aura / energy shot (scene.character_refs == []):
        # 100% POSITIVE wording only — the human branch made Qwen Edit
        # hallucinate strangers (a child, a doll, a neon back) inside
        # abstract frames, and noun-negations ("NO people, NO characters...")
        # backfired: the negated nouns became tokens the model drew anyway.
        # Describe the empty scene that must be there instead — the model
        # gets nothing to populate.
        prompt = (
            "Transform the 2D anime frame in picture 1 into a photorealistic "
            "35mm live-action film still in "
            f"{framing} framing. Pure uninhabited empty environment and "
            "atmosphere only. Preserve picture 1's exact composition, camera "
            "distance, zoom level, lighting, shadows, and energy effects "
            "without adding or changing any objects. Cleanly erase any "
            "subtitle text at the bottom. Replace only the 2D cel-shaded art "
            "style with realistic textures, volumetric smoke, and 35mm film "
            "grain."
        )
    elif is_faceless or any(marker in scene_prompt.lower() for marker in _FACELESS_SHOT_MARKERS):
        # Faceless/aura/torso-only shots preserve silhouettes, darkness and
        # glowing aura highlights WITHOUT any facial formula — and WITHOUT a
        # portrait addendum even when portraits were uploaded: demanding
        # performer matching on a faceless shot is what invented the extra
        # face (the scene_08 sabotage). Faceless scenes never take portraits
        # on the render path (Fix 5a); this pins the prompt too.
        prompt = (
            "Transform the 2D anime frame in picture 1 into a photorealistic "
            "35mm live-action dark-fantasy film still in "
            f"{framing} framing. Preserve picture 1's exact silhouette, hair "
            "shape, pose, camera distance, zoom level, darkness, shadows, "
            "glowing aura highlights, and background without adding any "
            "objects, changing the location, or inventing extra faces. "
            "Cleanly erase any subtitle text at the bottom. Replace only the "
            "2D cel-shaded style with realistic 35mm film grain, smoke, and "
            "light."
        )
    else:
        # Normal character shot: pure shot-for-shot translation of picture 1.
        # The cast portraits pin facial identity ONLY — matching "attire" or
        # age/gender too let Qwen Edit restyle the whole frame around the
        # portrait (the scene_06 split-screen failure), and referencing
        # "picture 2" when no portrait was uploaded hallucinated a second
        # person (hence the portraits-conditional clause).
        prompt = (
            "Transform the 2D anime frame in picture 1 into a photorealistic "
            "35mm live-action movie still in "
            f"{framing} framing. Strictly preserve picture 1's exact "
            "composition, camera angle, zoom level, pose, facial expression, "
            "apparent age and gender, hairstyle, clothing, lighting, "
            "shadows, and background without zooming out, reframing, or "
            "adding any objects. "
        )
        if portraits >= 2:
            prompt += (
                "Use ONLY the facial identities of the real actors in "
                "picture 2 and picture 3 while keeping picture 1's exact "
                "framing, pose, expression, clothing, and lighting. "
            )
        elif portraits == 1:
            prompt += (
                "Use ONLY the facial identity of the real actor in picture 2 "
                "while keeping picture 1's exact framing, pose, expression, "
                "clothing, and lighting. "
            )
        prompt += (
            "Cleanly erase any subtitle text at the bottom. Replace 100% of "
            "the 2D anime cel-shaded drawing style with realistic human skin "
            "pores, real individual hair strands, natural-sized human eyes, "
            "real fabric textures, and 35mm cinema film grain."
        )
    note = qa_note.strip().lstrip(",").strip()
    if note:
        prompt = f"{prompt} {note}"
    return prompt


# ---------------------------------------------------------------------------
# Depth-staging 2-step route + render-time Framing injection
# ---------------------------------------------------------------------------

# Close-ups and intimate framings skip the depth route entirely: a depth
# ControlNet pass flattens them into a generic mid-shot composition, so the
# direct portrait route (where the cast pictures pin the face) wins.
_DEPTH_EXEMPT_SHOT_TYPES = frozenset({"face_portrait", "macro_detail"})
_DEPTH_EXEMPT_PROMPT_MARKERS = ("extreme close-up", "close-up")

# Render-time pre-vis cache: project dir -> (previs.json mtime, plan | None).
# Repeated scene renders reuse the parsed plan; a rebuilt pre-vis (new mtime)
# refreshes it. Keyed by resolved path so tmp projects never collide.
_PREVIS_PLAN_CACHE: dict[str, tuple[float, Any]] = {}


def _depth_route_exempt(scene: Scene) -> bool:
    """True when the depth route must NOT run for this scene.

    ``face_portrait`` / ``macro_detail`` shot types and prompts containing
    "extreme close-up" / "close-up" keep the direct portrait route: depth
    ControlNet would flatten the intimate framing into a generic mid-shot.
    """
    if scene.shot_type in _DEPTH_EXEMPT_SHOT_TYPES:
        return True
    lowered = scene.image_prompt.lower()
    return any(marker in lowered for marker in _DEPTH_EXEMPT_PROMPT_MARKERS)


def _depth_two_step_eligible(
    project_dir: Path,
    scene: Scene,
    *,
    use_depth: bool,
    v2v_mode: bool,
    depth_for_characters: bool = False,
) -> bool:
    """True when a character scene can take the depth-staging 2-step route.

    adult_gon_vs_meruem v3 armor: the rigid previs cylinders of
    ``depth_control_api.json`` deform dynamic character poses (kneeling
    fighters, rock heads, side-by-side trots), so the character route is
    OPT-IN via ``depth_for_characters`` (default OFF): character scenes go
    DIRECTLY to the classic Qwen Edit portrait workflow (cast portraits +
    env plate). The environment ControlNet route (``not
    scene.character_refs``) is untouched and stays active by default.

    When opted in, the historical requirements apply: depth enabled,
    outside v2v, a pre-vis depth map on disk, the workflow JSON installed,
    the shot not exempt, AND the slot budget fits — picture 1 carries the
    depth-locked base frame, so base + 3 portraits would overflow
    ``_MAX_REF_IMAGES``. Three-character scenes fall through to the classic
    direct-portrait route.
    """
    if not use_depth or v2v_mode or not depth_for_characters:
        return False
    if not scene.character_refs or not scene.previs_depth_path:
        return False
    if depth_control_workflow_path() is None:
        return False
    if len(scene.character_refs) + 1 > _MAX_REF_IMAGES:
        return False
    if _depth_route_exempt(scene):
        return False
    return (project_dir / scene.previs_depth_path).is_file()


def _load_previs_plan(project_dir: Path) -> Any:
    """Cached ``00_previs/previs.json`` plan, or None when absent/corrupt.

    The import is lazy on purpose: previs.py imports comfy.py at module
    level (``load_manifest`` / ``persist_manifest``), so a top-level import
    here would be a circular import. Corrupt JSON degrades to None (no
    framing clause) instead of failing the render.
    """
    plan_path = project_dir / "00_previs" / "previs.json"
    if not plan_path.is_file():
        return None
    try:
        mtime = plan_path.stat().st_mtime
    except OSError:
        return None
    cache_key = str(project_dir.resolve())
    cached = _PREVIS_PLAN_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    from pydantic import ValidationError

    from studio.previs import PrevisPlan

    try:
        plan: Any = PrevisPlan.model_validate_json(
            plan_path.read_text(encoding="utf-8")
        )
    except ValidationError:
        plan = None
    _PREVIS_PLAN_CACHE[cache_key] = (mtime, plan)
    return plan


def _framed_scene_prompt(
    project_dir: Path, scene: Scene, manifest: ProjectManifest | None
) -> str:
    """``scene.image_prompt`` with the pre-vis Framing clause injected IN MEMORY.

    Cinema v7 used to stamp the numeric ``Framing:`` clause into
    ``manifest.image_prompt`` at build_previs time; the stamp polluted the
    manifest and needed idempotent stripping on every re-stamp. The clause
    is now derived at render time from the cached ``00_previs/previs.json``
    plan and appended to the prompt in memory only — the manifest never
    changes. Any legacy stamped ``Framing:``/``Camera rig:`` block (and the
    ``Color atmosphere:`` suffix) is stripped first, so previously stamped
    projects re-inject cleanly and repeated renders never duplicate.
    """
    plan = _load_previs_plan(project_dir)
    if plan is None:
        return scene.image_prompt
    shot = next((s for s in plan.scenes if s.scene_id == scene.scene_id), None)
    if shot is None:
        return scene.image_prompt
    # Lazy import: previs.py imports comfy.py at module level, so a
    # top-level import here would be circular.
    from studio.previs import _stamp_camera_rig, derive_camera_directive

    aspect_ratio = manifest.aspect_ratio if manifest is not None else "9:16"
    directive = derive_camera_directive(shot, aspect_ratio)
    atmosphere = manifest.color_atmosphere if manifest is not None else ""
    return _stamp_camera_rig(scene.image_prompt, directive, atmosphere)


#: Any ``picture N`` mention in a prompt (Director prompts name the cast
#: references as picture 1/2/3 in order, so these tokens are everywhere).
_PICTURE_REF_RE = re.compile(r"\b(picture)\s+(\d+)\b", re.IGNORECASE)


def _shift_picture_refs(prompt: str) -> str:
    """Shift every ``picture N`` mention up by one, in a SINGLE pass.

    The depth-staging route rides the depth-locked base frame as picture 1,
    so the cast portraits move from pictures 1..N to pictures 2..N+1 and the
    identity anchor must name the NEW slots. One ``re.sub`` pass is the only
    safe shape: cascading ``.replace`` calls would double-shift (picture 2 ->
    3 -> 4). The matched word keeps its capitalization (``Picture 1`` ->
    ``Picture 2``).
    """

    def _shift(match: re.Match[str]) -> str:
        return f"{match.group(1)} {int(match.group(2)) + 1}"

    return _PICTURE_REF_RE.sub(_shift, prompt)


#: adult_gon_vs_meruem v3: the step-1 profile snippet cap — enough texture to
#: stage the right hair/build/wardrobe, short enough to never fight the depth
#: map for attention.
_DEPTH_PROFILE_SNIPPET_MAX = 180


def _depth_step1_actor_prompt(
    prompt: str,
    n_refs: int,
    character_refs: list[str] | None = None,
    character_profiles: dict[str, str] | None = None,
) -> str:
    """Replace orphan ``picture N`` tokens for the depth T2I pass.

    Step 1 is pure text-to-image (depth map + text, NO reference images), so
    every ``picture N`` mention is an orphan token the model resolves by
    inventing an image. Name the fighters by their screen position instead:
    picture 1 -> ``the left fighter``, picture 2 -> ``the right fighter``;
    a single-reference scene uses ``the fighter`` for every token.

    adult_gon_vs_meruem v3 fix: when the cast ``character_refs`` +
    ``character_profiles`` are supplied, each named fighter also carries its
    profile snippet (trimmed to ~180 chars) so step 1 already stages the
    right hair/build/wardrobe instead of a generic faceless fighter that
    step 2 would have to fight. Without refs/profiles the output is
    byte-identical to the historical position-only naming.
    """
    refs = character_refs or []
    profiles = character_profiles or {}

    def _snippet_for(index: int) -> str:
        if index >= len(refs):
            return ""
        profile = " ".join(profiles.get(refs[index], "").split())
        if not profile:
            return ""
        if len(profile) > _DEPTH_PROFILE_SNIPPET_MAX:
            profile = (
                profile[:_DEPTH_PROFILE_SNIPPET_MAX].rsplit(" ", 1)[0] + "..."
            )
        return f" ({profile})"

    def _replace(match: re.Match[str]) -> str:
        number = int(match.group(2))
        if n_refs >= 2:
            if number == 1:
                return f"the left fighter{_snippet_for(0)}"
            if number == 2:
                return f"the right fighter{_snippet_for(1)}"
            return f"the fighter {number}"
        return f"the fighter{_snippet_for(0)}"

    return _PICTURE_REF_RE.sub(_replace, prompt)


def _depth_step2_identity_prompt(framed_prompt: str, n_portraits: int) -> str:
    """Step-2 identity prompt for the depth-staging route.

    Picture 1 is the depth-locked base frame (staged composition, NO
    identity), so the cast fidelity anchor must name pictures 2..N+1 — the
    portrait slots — and explicitly preserve picture 1's framing/blocking.
    Mirrors the v2v keyframe route's picture-2/3 identity wording.

    adult_gon_vs_meruem v3 fix: with exactly two portraits the anchor also
    pins each portrait to its own screen-position fighter — the route kept
    merging both faces onto one body (double collage) or freezing the staged
    pose into a duplicated fighter.
    """
    if n_portraits <= 0:
        return framed_prompt
    slots = [f"picture {i}" for i in range(2, 2 + n_portraits)]
    if len(slots) == 1:
        faces = f"{slots[0]}'s exact face"
        hairstyle = "hairstyle/headgear"
    else:
        faces = ", ".join(slots[:-1]) + f" and {slots[-1]}'s exact faces"
        hairstyle = "hairstyles/headgear"
    clause = (
        f"{framed_prompt} Use {faces}, apparent age, skin color, head "
        f"structure, {hairstyle}, and canonical wardrobe verbatim; never "
        f"alter species, invent manes/fur/hair, or replace clothing. Keep "
        f"picture 1's exact framing, blocking, pose scale and environment — "
        f"it is the staged composition; only swap in the cast identities."
    )
    if n_portraits == 2:
        clause += (
            f" {slots[0]} is ONLY the left fighter's face and {slots[1]} is "
            f"ONLY the right fighter's face: each face stays on its own "
            f"body — never merge two faces onto one fighter, never duplicate "
            f"a fighter, and keep both posed bodies exactly as staged in "
            f"picture 1."
        )
    return clause


def _depth_staged_keyframe(
    project_dir: Path,
    scene: Scene,
    client: httpx.Client,
    base_url: str,
    *,
    landscape: bool,
    qa_note: str,
    seed: int,
    depth_mode: str,
    framed_prompt: str,
    character_profiles: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Depth-staging 2-step route for character scenes; None when unavailable.

    Step 1 renders the depth-locked composition pass: the pre-vis depth map
    pins camera position, actor placement and scale before a single pixel of
    identity exists. Step 2 re-injects identity: the depth-locked base frame
    rides as picture 1 and the cast portraits as pictures 2/3, so Qwen Edit
    keeps the staged geometry and only swaps in the faces. Every soft
    failure (missing workflow/depth map, empty ComfyUI output) returns None
    and the caller falls through to the classic direct-portrait route — the
    depth staging never blocks a render.
    """
    depth_workflow_path = depth_control_workflow_path()
    depth_map = project_dir / scene.previs_depth_path
    if depth_workflow_path is None or not depth_map.is_file():
        return None
    client_id = uuid.uuid4().hex
    width = Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH
    height = Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT
    qa_clean = qa_note.strip().lstrip(",").strip()
    # Step 1 is pure T2I (depth map + text, NO reference images): orphan
    # 'picture N' tokens would make the model invent an image — name the
    # fighters by their screen position, with the cast profile snippet so
    # step 1 never stages a generic faceless fighter.
    step1_prompt = _depth_step1_actor_prompt(
        framed_prompt,
        len(scene.character_refs),
        character_refs=scene.character_refs,
        character_profiles=character_profiles,
    )
    if qa_clean:
        step1_prompt = f"{step1_prompt} {qa_clean}"
    with TemporaryDirectory(prefix="studio_depth2_") as step_dir:
        step1_workflow = patch_depth_control_workflow(
            json.loads(depth_workflow_path.read_text(encoding="utf-8")),
            depth_image=upload_image(client, base_url, depth_map),
            prompt=step1_prompt,
            negative_prompt=scene.negative_prompt,
            width=width,
            height=height,
            seed=seed,
            model_patch=DEPTH_MODEL_PATCHES[depth_mode],
        )
        prompt_id = queue_prompt(client, base_url, step1_workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            return None
        base_frame = download_view(
            client, base_url, items[0], Path(step_dir) / "depth_base.png"
        )
        uploaded_images = [upload_image(client, base_url, base_frame)]
        for ref in scene.character_refs:
            ref_path = _find_character_image(project_dir, ref)
            if ref_path is None:
                raise FileNotFoundError(
                    f"no reference image for '{ref}' in 00_refs/ "
                    "(run studio refs and studio cast)"
                )
            uploaded_images.append(upload_image(client, base_url, ref_path))
        # The depth-locked base frame rides as picture 1, so the cast
        # portraits live at pictures 2..N+1: shift every 'picture N'
        # mention in the scene prompt BEFORE the identity anchor names
        # the new slots (single pass — cascading replaces would
        # double-shift picture 2 -> 3 -> 4).
        prompt = _depth_step2_identity_prompt(
            _shift_picture_refs(framed_prompt), len(scene.character_refs)
        )
        if qa_clean:
            prompt = f"{prompt} {qa_clean}"
        damage = scene.damage_for_refs(scene.character_refs).strip()
        if damage:
            prompt = f"{prompt} Visible damage/blood state: {damage}."
        return patch_qwen_edit_workflow(
            load_workflow(QWEN_WORKFLOW),
            uploaded_images=uploaded_images,
            prompt=prompt,
            # Same latent pinning as every other Qwen Edit keyframe route:
            # the base frame's aspect must not dictate the output latent.
            width=width,
            height=height,
            negative_prompt=V2V_SAFE_NEGATIVE,
            seed=seed,
        )


def _direct_character_keyframe_workflow(
    project_dir: Path,
    scene: Scene,
    client: httpx.Client,
    base_url: str,
    *,
    landscape: bool,
    qa_note: str,
    seed: int,
    framed_prompt: str,
) -> dict[str, Any]:
    """Classic direct-portrait keyframe route (the historical character branch).

    Cast portraits are pictures 1..N; the scene's empty environment plate
    (location anchor) may join as the next slot under the 3-image cap.
    ``framed_prompt`` is the scene prompt with the render-time Framing
    clause already injected.

    adult_gon_vs_meruem v3 fix: the previous shot's frame NO LONGER rides as
    an extra reference here — re-staging the previous composition produced
    the double-collage / frozen-pose keyframes. ``_resolve_continuity_frame``
    stays alive for the clip route; the keyframe anchors on the location
    plate alone.
    """
    uploaded_images = []
    for ref in scene.character_refs:
        ref_path = _find_character_image(project_dir, ref)
        if ref_path is None:
            raise FileNotFoundError(
                f"no reference image for '{ref}' in 00_refs/ "
                "(run studio refs and studio cast)"
            )
        uploaded_images.append(upload_image(client, base_url, ref_path))
    # Actor-First QA fix: the classic character route used to inject ONLY
    # scene.image_prompt, so a qa_retry reinforcement routed through
    # qa_note (which the v2v pure-translation prompt appends) was
    # silently lost here — the retry re-rendered with the ORIGINAL prompt
    # and the defect came back (levi_vs_beast_v4 broken_scale). The
    # reinforcement now rides on top of the scene prompt; image_prompt
    # itself is never mutated.
    # adult_gon_vs_meruem v2 fix 2: the fidelity anchor LEADS the prompt —
    # the uploaded cast pictures are named as the only identity truth and
    # the species/mane/wardrobe hallucinations are explicitly forbidden.
    # The anchor counts ONLY the cast references (picture 1..N), never the
    # continuity/env plate that may join as a later slot.
    anchor = _cast_wardrobe_anchor(framed_prompt, len(scene.character_refs))
    prompt = f"{anchor}{framed_prompt}" if anchor else framed_prompt
    if qa_note.strip():
        prompt = f"{prompt}{qa_note}"
    # adult_gon_vs_meruem v3 fix: ONLY the empty environment plate may join
    # as an extra reference slot (never beyond the 3-image cap). The
    # previous shot's frame used to ride here and re-staged its composition
    # (double collage / frozen pose); visual chaining lives on the clip
    # route alone.
    continuity_clause = ""
    if scene.location_id and len(uploaded_images) < _MAX_REF_IMAGES:
        env_plate = _find_environment_image(project_dir, scene.location_id)
        if env_plate is not None:
            slot = len(uploaded_images) + 1
            uploaded_images.append(upload_image(client, base_url, env_plate))
            continuity_clause = (
                f" Place the subject inside the exact location, "
                f"sky, lighting and color palette shown in picture "
                f"{slot}."
            )
    if continuity_clause:
        prompt = f"{prompt}{continuity_clause}"
    # Per-character damage: a dict damage_state contributes only the
    # entries whose slug matches this shot's cast; a plain-string
    # damage_state (old manifests) passes through untouched.
    damage = scene.damage_for_refs(scene.character_refs).strip()
    if damage:
        prompt = f"{prompt} Visible damage/blood state: {damage}."
    return patch_qwen_edit_workflow(
        load_workflow(QWEN_WORKFLOW),
        uploaded_images=uploaded_images,
        prompt=prompt,
        # adult_gon_vs_meruem v2 fix 1: pin the output latent to the reel
        # geometry — a vertical reference frame must never leak its aspect
        # into a 16:9 (or 9:16) keyframe through the VAEEncode path.
        width=Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH,
        height=Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT,
        # Live-Action Actor-First default: the classic character route
        # shares the v2v safe negative — keyframes must come out
        # photorealistic 35mm, never 2D/anime/lineart (the old empty
        # negative let 2D faces leak through onto the live-action cast).
        # (Z-Image-Turbo environment shots keep scene.negative_prompt.)
        negative_prompt=V2V_SAFE_NEGATIVE,
        seed=seed,
    )


def _render_one_image(
    project_dir: Path,
    scene: Scene,
    settings: Settings,
    client: httpx.Client,
    landscape: bool = False,
    v2v_mode: bool = False,
    use_refs: bool = True,
    character_profiles: dict[str, str] | None = None,
    qa_note: str = "",
    use_depth: bool = True,
    depth_mode: str = "lite",
    depth_for_characters: bool = False,
    manifest: ProjectManifest | None = None,
) -> tuple[Path, int]:
    if depth_mode not in DEPTH_MODEL_PATCHES:
        raise ValueError(
            f"unknown depth_mode '{depth_mode}' "
            f"(expected one of: {', '.join(sorted(DEPTH_MODEL_PATCHES))})"
        )
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    source_frame = (
        (project_dir / scene.source_frame_path) if scene.source_frame_path else None
    )
    # Dynamic Framing injection (in-memory, never persisted): the numeric
    # 'Framing:' clause used to be stamped into manifest.image_prompt by
    # build_previs; render time now derives it from the cached pre-vis plan
    # instead. v2v keeps the raw prompt — its keyframe is a pure translation
    # of picture 1 and v2v projects never build a pre-vis plan.
    _v2v_route = v2v_mode and source_frame is not None and source_frame.is_file()
    framed_prompt = (
        scene.image_prompt
        if _v2v_route
        else _framed_scene_prompt(project_dir, scene, manifest)
    )
    if _v2v_route:
        # Bloque 7 v2v: picture 1 is the source segment's representative frame
        # and the ONLY creative input — the keyframe prompt is a pure
        # shot-for-shot translation of it (root-cause fix: the injected T2I
        # text made Qwen Edit ignore picture 1 and invent an alternate cast
        # and location). Cast live-action portraits (*_real.png) join as
        # picture 2/3 and pin facial identity ONLY. ``use_refs=False`` (QA
        # extra_person retry, ``studio render --no-refs``) skips the portrait
        # uploads: the keyframe renders from picture 1 alone.
        from studio.vision import (  # lazy: VLM domain, no import cycle
            scene_is_faceless,
            v2v_scene_has_people,
        )

        uploaded_images = [upload_image(client, base_url, source_frame)]
        portraits = 0
        # Fix 5a: portraits join as picture 2/3 ONLY for shots that can
        # actually show a cast face (_scene_uses_portrait_refs) — in
        # faceless/macro/back-view shots the injection was dragging a
        # second face or body into the frame.
        if use_refs and _scene_uses_portrait_refs(scene):
            for ref in scene.character_refs:
                real_path = project_dir / "00_refs" / f"{ref}_real.png"
                if real_path.is_file() and len(uploaded_images) < _MAX_REF_IMAGES:
                    uploaded_images.append(upload_image(client, base_url, real_path))
                    portraits += 1
        # character_refs == [] does NOT mean "empty shot": an anonymous-extras
        # shot (visual_hint shows 1+ people) keeps the human branch with ZERO
        # portraits — Qwen Edit translates picture 1 directly, no picture-2
        # performer clause. Only a truly empty shot (no hint or a zero-person
        # hint) takes the people-free environment branch.
        has_characters = bool(scene.character_refs) or v2v_scene_has_people(scene)
        # Fix 5b threading kept for retrocompat: ``character_profiles`` still
        # feeds a text anchor, but the pure-translation prompt NEVER injects
        # it (the anchor carried clothing/androgynous traits that steered
        # Qwen Edit toward an invented cast — gon_vs_pitou_v5). The metadata
        # faceless flag (scene_is_faceless: has_clear_face=False / faceless
        # shot_type / markers) selects the silhouette branch instead.
        is_faceless = scene_is_faceless(scene, _FACELESS_SHOT_MARKERS)
        profile_anchor = ""
        if portraits == 0 and character_profiles:
            profile_anchor = "; ".join(
                character_profiles[ref].strip()
                for ref in scene.character_refs
                if character_profiles.get(ref, "").strip()
            )
        workflow = patch_qwen_edit_workflow(
            load_workflow(QWEN_WORKFLOW),
            uploaded_images=uploaded_images,
            prompt=_v2v_keyframe_prompt(
                landscape,
                portraits,
                scene_prompt=scene.image_prompt,
                has_characters=has_characters,
                is_faceless=is_faceless,
                profile_anchor=profile_anchor,
                qa_note=qa_note,
            ),
            # The v2v route names its known failure modes (2D-artifact
            # leftovers, split-screen diptych, Pixar doll eyes, burned-in
            # subtitles) in a safe negative; the classic Qwen Edit routes
            # (character keyframes below, Z-Image casting) share the same
            # safe negative so every photorealistic frame stays 35mm.
            negative_prompt=V2V_SAFE_NEGATIVE,
            seed=seed,
        )
    elif scene.character_refs:
        # Depth-staging 2-step route (character scenes): step 1 renders the
        # depth-locked composition from the pre-vis depth map, step 2
        # re-injects identity (base frame as picture 1, cast portraits as
        # pictures 2/3). adult_gon_vs_meruem v3 armor: the route is OPT-IN
        # (``depth_for_characters``) — the rigid previs cylinders deform
        # dynamic character poses, so by default character scenes go
        # DIRECTLY to the classic Qwen Edit portrait workflow. When opted
        # in, eligibility still gates everything: depth enabled, workflow +
        # depth map on disk, <= 2 characters (the slot budget: base + 3
        # portraits would overflow _MAX_REF_IMAGES) and no
        # close-up/face-portrait exemption. Any soft failure falls through
        # to the classic direct-portrait route — never an error.
        depth_staged_workflow = (
            _depth_staged_keyframe(
                project_dir,
                scene,
                client,
                base_url,
                landscape=landscape,
                qa_note=qa_note,
                seed=seed,
                depth_mode=depth_mode,
                framed_prompt=framed_prompt,
                character_profiles=character_profiles,
            )
            if _depth_two_step_eligible(
                project_dir,
                scene,
                use_depth=use_depth,
                v2v_mode=v2v_mode,
                depth_for_characters=depth_for_characters,
            )
            else None
        )
        workflow = (
            depth_staged_workflow
            if depth_staged_workflow is not None
            else _direct_character_keyframe_workflow(
                project_dir,
                scene,
                client,
                base_url,
                landscape=landscape,
                qa_note=qa_note,
                seed=seed,
                framed_prompt=framed_prompt,
            )
        )
    else:
        # FASE B depth-ControlNet route: a pre-vis depth map pins the exact
        # staging geometry (camera position, actor placement, scale) before a
        # single pixel is generated. Priority inside the no-character branch:
        # depth ControlNet > env-plate Qwen Edit > Z-Image T2I. It activates
        # ONLY outside v2v_mode, for character-less scenes, with the workflow
        # JSON installed and the depth map on disk; every missing piece falls
        # through to the next route (never an error).
        depth_workflow_path = (
            depth_control_workflow_path()
            if (
                use_depth
                and not v2v_mode
                and not scene.character_refs
                and scene.previs_depth_path
                and not _depth_route_exempt(scene)
            )
            else None
        )
        depth_map = (
            project_dir / scene.previs_depth_path
            if depth_workflow_path is not None and scene.previs_depth_path
            else None
        )
        # FASE A Continuity Engine: an environment-only scene with a location
        # plate on disk grounds the shot through Qwen Edit (the empty plate
        # rides as picture 1) instead of pure Z-Image T2I — the sky, ground
        # and palette stay locked to the master location across scenes.
        env_plate = (
            _find_environment_image(project_dir, scene.location_id)
            if manifest is not None and scene.location_id
            else None
        )
        qa_note_clean = qa_note.strip().lstrip(",").strip()
        if depth_workflow_path is not None and depth_map is not None and depth_map.is_file():
            depth_prompt = framed_prompt
            if qa_note_clean:
                depth_prompt = f"{depth_prompt} {qa_note_clean}"
            workflow = patch_depth_control_workflow(
                json.loads(depth_workflow_path.read_text(encoding="utf-8")),
                depth_image=upload_image(client, base_url, depth_map),
                prompt=depth_prompt,
                negative_prompt=scene.negative_prompt,
                width=Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH,
                height=Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT,
                seed=seed,
                model_patch=DEPTH_MODEL_PATCHES[depth_mode],
            )
        elif env_plate is not None:
            # The plate IS picture 1: anchor the shot to it explicitly (and
            # skip the clause when the prompt already references picture 1,
            # so it is never stamped twice).
            prompt = framed_prompt
            if "picture 1" not in prompt.lower():
                prompt = (
                    f"{prompt} Keep the exact location, sky, lighting and "
                    f"color palette shown in picture 1."
                )
            if qa_note_clean:
                prompt = f"{prompt} {qa_note_clean}"
            workflow = patch_qwen_edit_workflow(
                load_workflow(QWEN_WORKFLOW),
                uploaded_images=[upload_image(client, base_url, env_plate)],
                prompt=prompt,
                # adult_gon_vs_meruem v2 fix 1: same latent pinning as the
                # character route — the plate's aspect must not dictate the
                # output latent's aspect.
                width=Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH,
                height=Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT,
                negative_prompt=V2V_SAFE_NEGATIVE,
                seed=seed,
            )
        else:
            # Qwen Edit follows the prompt's orientation; the fixed-size Z-Image
            # environment path switches to its landscape resolution for 16:9 reels.
            width = Z_IMAGE_LANDSCAPE_WIDTH if landscape else Z_IMAGE_WIDTH
            height = Z_IMAGE_LANDSCAPE_HEIGHT if landscape else Z_IMAGE_HEIGHT
            prompt = framed_prompt
            if qa_note_clean:
                prompt = f"{prompt} {qa_note_clean}"
            workflow = patch_z_image_workflow(
                load_workflow(Z_IMAGE_WORKFLOW),
                prompt=prompt,
                negative_prompt=scene.negative_prompt,
                width=width,
                height=height,
                seed=seed,
            )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the keyframe prompt")
    dest = project_dir / "01_images" / scene_asset_filename(scene.scene_id, "png")
    return download_view(client, base_url, items[0], dest), seed


def _end_keyframe_prompt(scene: Scene) -> str:
    """Prompt that evolves a keyframe into its Auto-FLF2V ending moment.

    Picture 1 (the rendered keyframe) pins identity and environment; only the
    pose/action/energy state may evolve toward ``scene.end_image_prompt``.
    """
    return (
        "Keep the exact same actor identity, face, hair, wardrobe, lighting, "
        "color atmosphere, camera angle and background environment from "
        "picture 1. Seamlessly evolve ONLY the pose, action and energy state "
        f"into this ending moment: {scene.end_image_prompt.strip()}"
    )


def _render_end_frame(
    project_dir: Path,
    scene: Scene,
    settings: Settings,
    client: httpx.Client,
) -> Path | None:
    """Render the Auto-FLF2V end keyframe for ``scene`` (None on any failure).

    Qwen Edit evolves the just-rendered keyframe (picture 1) into the ending
    moment described by ``scene.end_image_prompt`` while keeping actor
    identity and environment. The frame lands in
    ``01_images/scene_XX_end.png``; the seed shifts by +1 so the ending take
    decorrelates from the start take. Every failure warns and returns None,
    leaving the scene on the plain Wan 2.2 I2V route (``end_image_path``
    stays None) — Auto-FLF2V is best-effort and must never break a keyframe
    run, and the FLF2V workflow JSON may simply not be installed.
    """
    base_url = settings.comfyui_url
    try:
        keyframe = (
            project_dir / "01_images" / scene_asset_filename(scene.scene_id, "png")
        )
        if not keyframe.is_file():
            return None
        client_id = uuid.uuid4().hex
        workflow = patch_qwen_edit_workflow(
            load_workflow(QWEN_WORKFLOW),
            uploaded_images=[upload_image(client, base_url, keyframe)],
            prompt=_end_keyframe_prompt(scene),
            negative_prompt=V2V_SAFE_NEGATIVE,
            seed=(scene.seed or 0) + 1,
        )
        prompt_id = queue_prompt(client, base_url, workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            raise RuntimeError("ComfyUI returned no output for the end-frame prompt")
        end_name = scene_asset_filename(scene.scene_id, "png")[: -len(".png")] + "_end.png"
        dest = project_dir / "01_images" / end_name
        return download_view(client, base_url, items[0], dest)
    except Exception as exc:  # noqa: BLE001 — Auto-FLF2V is best-effort by design
        warnings.warn(
            f"scene {scene.scene_id:02d}: Auto-FLF2V end frame failed ({exc}); "
            "falling back to the plain I2V route",
            stacklevel=2,
        )
        return None


def render_images(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    scene: int | None = None,
    force: bool = False,
    use_refs: bool = True,
    video_backend: str = "auto",
    use_depth: bool = True,
    depth_mode: str = "lite",
) -> list[SceneRenderResult]:
    """Render keyframes for every selected scene (stage ``images``).

    Scenes with ``character_refs`` go through Qwen Edit (1-3 characters); scenes
    without references go through Z-Image-Turbo text-to-image. Character-less
    scenes with a FASE B pre-vis depth map on disk AND the depth-ControlNet
    workflow installed instead render through ControlNet Depth (``use_depth``),
    then fall back to the env-plate Qwen Edit route, then Z-Image-Turbo.
    ``depth_mode`` picks the depth-ControlNet model patch applied to the
    workflow's ``ModelPatchLoader`` node (``"lite"`` default, ``"full"`` for
    the full-quality sheet; anything else raises ``ValueError``). In
    ``v2v_mode``
    manifests, a scene whose ``source_frame_path`` is on disk instead renders
    through Qwen Edit over that source frame (Bloque 7: shot-for-shot live-action
    remake of the source composition). ``use_refs=False`` (``studio render
    --no-refs``) skips the ``00_refs/*_real.png`` portrait uploads on the v2v
    path: the keyframe renders from picture 1 alone. ``manifest.json`` is
    persisted immediately after each scene.

    ``video_backend`` enables the Ref2VA keyframe skip: outside ``v2v_mode``,
    when the MiniMax H3 Ref2VA workflow is installed and the scene is
    Ref2VA-eligible (2+ ``character_refs`` in ``auto``, 1+ explicit, every
    portrait on disk), the scene is SKIPPED without a keyframe — Ref2VA
    animates the ``00_refs`` portraits directly, so no Qwen Edit face-fusion
    keyframe (and no Auto-QA/Supervisor pass on a Ref2VA prompt) is needed.

    Chained hybrid route: a ``chain_last_frame`` scene with a valid backward
    ``continue_from_scene`` is SKIPPED without a keyframe too (outside
    ``v2v_mode``, on any non-Wan backend with the H3 workflow installed) —
    :func:`render_clips` extracts the previous clip's last frame and feeds it
    to MiniMax H3 FL2VA as the start keyframe. ``clip_route="fl2va"`` scenes
    ALWAYS keep their keyframe, even on h3_native auto.
    """
    if depth_mode not in DEPTH_MODEL_PATCHES:
        raise ValueError(
            f"unknown depth_mode '{depth_mode}' "
            f"(expected one of: {', '.join(sorted(DEPTH_MODEL_PATCHES))})"
        )
    settings = settings or get_settings()
    selected = {
        candidate.scene_id
        for candidate in select_scenes(
            manifest, status_field="image_status", scene=scene, force=force
        )
    }
    landscape = manifest.aspect_ratio == "16:9"
    owns_client = client is None
    client = client or default_client()
    results: list[SceneRenderResult] = []
    try:
        for target in manifest.scenes:
            if scene is not None and target.scene_id != scene:
                continue
            if target.scene_id not in selected:
                results.append(
                    SceneRenderResult(
                        target.scene_id, "skipped", detail="image already rendered"
                    )
                )
                continue
            if (
                not manifest.v2v_mode
                and target.chain_last_frame
                and _chain_reference_valid(manifest, target)
                and video_backend != "wan"
                and minimax_h3_workflow_path() is not None
            ):
                # Chained hybrid route: this scene needs NO keyframe of its
                # own — render_clips extracts the previous clip's last frame
                # and feeds it to MiniMax H3 FL2VA as the start keyframe, so
                # the chain continues from the real animated end-state.
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail="chained from previous clip last frame (FL2VA)",
                    )
                )
                continue
            if (
                not manifest.v2v_mode
                and minimax_h3_ref2va_workflow_path() is not None
                and target.clip_route != "staged_ref2va"
                and _ref2va_scene_refs(
                    project_dir,
                    target,
                    video_backend=video_backend,
                    dialogue_engine=manifest.dialogue_engine,
                )
                is not None
            ):
                # Ref2VA animates the cast portraits directly: this scene
                # needs NO keyframe (and no Auto-QA/Supervisor pass over a
                # prompt that will never reach Qwen Edit). The staged
                # sibling (clip_route="staged_ref2va") is the exception: its
                # keyframe is the composition anchor the clip renders FROM,
                # so it MUST be rendered (and reviewed) here first.
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail="routed to Ref2VA (direct portrait casting)",
                    )
                )
                continue
            try:
                path, seed = _render_one_image(
                    project_dir,
                    target,
                    settings,
                    client,
                    landscape,
                    manifest.v2v_mode,
                    use_refs,
                    manifest.character_profiles,
                    use_depth=use_depth,
                    depth_mode=depth_mode,
                    manifest=manifest,
                )
            except _RENDER_ERRORS as exc:
                results.append(SceneRenderResult(target.scene_id, "failed", detail=str(exc)))
                continue
            target.image_status = "rendered"
            target.image_path = f"01_images/{path.name}"
            # Auto-FLF2V: when the director declared an ending moment and the
            # FLF2V workflow is installed, render the end keyframe from the
            # one we just produced (best-effort: failures warn and leave the
            # scene on the plain I2V route). v2v projects keep their source
            # frame as the single creative input and never auto-generate end
            # frames. The keyframe status stays "rendered" either way.
            if (
                target.end_image_prompt.strip()
                and not manifest.v2v_mode
                and flf2v_workflow_path() is not None
            ):
                end_path = _render_end_frame(project_dir, target, settings, client)
                if end_path is not None:
                    target.end_image_path = f"01_images/{end_path.name}"
            persist_manifest(project_dir, manifest)
            results.append(
                SceneRenderResult(
                    target.scene_id, "rendered", path=path, detail=f"seed {seed}"
                )
            )
    finally:
        if owns_client:
            client.close()
    # Storyboard review gallery (v3 armor): refresh 01_images/review.html so
    # the operator can approve every keyframe with xdg-open BEFORE any clip
    # spends GPU time. Pure file I/O over the manifest — never touches VRAM.
    write_storyboard_review(project_dir, manifest)
    return results


# ---------------------------------------------------------------------------
# Storyboard review gallery (01_images/review.html)
# ---------------------------------------------------------------------------


def write_storyboard_review(project_dir: Path, manifest: ProjectManifest) -> Path:
    """Write the self-contained storyboard gallery to ``01_images/review.html``.

    adult_gon_vs_meruem v3 armor: after the keyframes render, the operator
    approves the whole storyboard in one second (``xdg-open``) BEFORE any
    clip spends GPU time. One card per scene: the keyframe (plus the
    Auto-FLF2V end frame when present), ``#scene_id``, ``duration_sec``,
    ``shot_type``, ``character_refs``, the narration/subtitle line and the
    image/motion prompts. Images are referenced relatively (the HTML lives
    next to the keyframes) and every style is inline: one portable file,
    no server, no CDN.
    """
    images_dir = project_dir / "01_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cards: list[str] = []
    rendered = 0
    for scene in manifest.scenes:
        keyframe_name = scene_asset_filename(scene.scene_id, "png")
        end_name = keyframe_name[: -len(".png")] + "_end.png"
        has_keyframe = (images_dir / keyframe_name).is_file()
        has_end = (images_dir / end_name).is_file()
        rendered += int(has_keyframe)
        media = ""
        if has_keyframe:
            media += (
                f'<img src="{keyframe_name}" '
                f'alt="Scene {scene.scene_id:02d} keyframe" loading="lazy">'
            )
        else:
            media += '<div class="missing">keyframe not rendered yet</div>'
        if has_end:
            media += (
                f'<img class="end" src="{end_name}" '
                f'alt="Scene {scene.scene_id:02d} end frame" loading="lazy">'
            )
        speech = (scene.narration_text or "").strip() or (
            scene.subtitle_text or ""
        ).strip()
        refs = ", ".join(scene.character_refs) if scene.character_refs else "—"
        shot_type = scene.shot_type or "—"
        speech_html = (
            f'<div class="speech">&ldquo;{html.escape(speech)}&rdquo;</div>'
            if speech
            else ""
        )
        cards.append(
            "\n".join(
                (
                    '<figure class="card">',
                    f'<div class="media">{media}</div>',
                    "<figcaption>",
                    (
                        '<div class="meta">'
                        f"#{scene.scene_id:02d} &middot; {scene.duration_sec:.1f}s "
                        f"&middot; {html.escape(shot_type)} &middot; {html.escape(refs)}"
                        "</div>"
                    ),
                    speech_html,
                    (
                        '<p class="prompt"><span>Image</span>'
                        f"{html.escape(scene.image_prompt)}</p>"
                    ),
                    (
                        '<p class="prompt"><span>Motion</span>'
                        f"{html.escape(scene.motion_prompt)}</p>"
                    ),
                    "</figcaption>",
                    "</figure>",
                )
            )
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Storyboard review — {html.escape(manifest.title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0d0d10; color: #e8e6e1;
         font-family: system-ui, -apple-system, sans-serif; }}
  header {{ padding: 20px 24px 6px; }}
  h1 {{ margin: 0 0 4px; font-size: 20px; }}
  header p {{ margin: 0; color: #9a968e; font-size: 13px; }}
  .grid {{ display: grid; gap: 16px; padding: 16px 24px 32px;
           grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); }}
  .card {{ margin: 0; background: #17171c; border: 1px solid #2a2a32;
           border-radius: 10px; overflow: hidden;
           display: flex; flex-direction: column; }}
  .media img {{ width: 100%; display: block; }}
  .media img.end {{ border-top: 2px solid #3a3a44; }}
  .missing {{ padding: 48px 12px; text-align: center; color: #6c6860;
              font-size: 13px;
              background: repeating-linear-gradient(45deg, #131318, #131318 12px,
                                                    #17171c 12px, #17171c 24px); }}
  figcaption {{ padding: 10px 12px 12px; display: flex; flex-direction: column;
                gap: 6px; }}
  .meta {{ font-family: ui-monospace, monospace; font-size: 12px; color: #8fd4a0; }}
  .speech {{ font-style: italic; color: #d8cfa8; font-size: 13px; }}
  .prompt {{ margin: 0; font-size: 12.5px; color: #b9b5ac; line-height: 1.45; }}
  .prompt span {{ display: inline-block; font-weight: 700; color: #7fb2e5;
                  margin-right: 6px; text-transform: uppercase; font-size: 10.5px; }}
</style>
</head>
<body>
<header>
  <h1>Storyboard review — {html.escape(manifest.title)}</h1>
  <p>{len(manifest.scenes)} scenes &middot; {rendered} keyframe(s) on disk
     &middot; approve every frame before animating clips</p>
</header>
<main class="grid">
{chr(10).join(cards)}
</main>
</body>
</html>
"""
    review_path = images_dir / "review.html"
    review_path.write_text(page, encoding="utf-8")
    return review_path


def write_candidates_review(project_dir: Path, manifest: ProjectManifest) -> Path:
    """Write the Best-of-N comparison gallery to ``02_clips/review_candidates.html``.

    One card per parked candidate: an inline ``<video controls muted loop
    preload="metadata">`` player pointing at the relative
    ``candidates/scene_XX_cand_0Y.mp4`` path, the candidate number and its
    seed (read from ``candidates/scene_XX_meta.json``) and the EXACT
    ``uv run studio pick projects/<id> --scene <N> --candidate <K>`` command
    that promotes it. Self-contained dark page (no server, no CDN) mirroring
    the storyboard gallery: open it with ``xdg-open`` and pick the winner.
    """
    clips_dir = project_dir / "02_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = clips_dir / "candidates"
    ratio = "16 / 9" if manifest.aspect_ratio == "16:9" else "9 / 16"
    cards: list[str] = []
    total = 0
    for scene in manifest.scenes:
        meta_path = cand_dir / f"scene_{scene.scene_id:02d}_meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for entry in meta.get("candidates") or []:
            number = entry.get("candidate")
            name = Path(str(entry.get("file", ""))).name
            if number is None or not name or not (cand_dir / name).is_file():
                continue
            total += 1
            seed = entry.get("seed")
            seed_html = f" &middot; seed {seed}" if seed is not None else ""
            pick_cmd = (
                f"uv run studio pick projects/{manifest.project_id} "
                f"--scene {scene.scene_id} --candidate {number}"
            )
            speech = (scene.narration_text or "").strip()
            cards.append(
                "\n".join(
                    (
                        '<figure class="card">',
                        (
                            '<video controls muted loop preload="metadata" '
                            f'src="candidates/{html.escape(name)}"></video>'
                        ),
                        "<figcaption>",
                        (
                            '<div class="meta">'
                            f"#&nbsp;{scene.scene_id:02d} &middot; candidate {number}"
                            f"{seed_html}"
                            "</div>"
                        ),
                        (
                            f'<p class="speech">&ldquo;{html.escape(speech)}&rdquo;</p>'
                            if speech
                            else ""
                        ),
                        f'<code class="pick">{html.escape(pick_cmd)}</code>',
                        "</figcaption>",
                        "</figure>",
                    )
                )
            )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Candidates review — {html.escape(manifest.title)}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0d0d10; color: #e8e6e1;
         font-family: system-ui, -apple-system, sans-serif; }}
  header {{ padding: 20px 24px 6px; }}
  h1 {{ margin: 0 0 4px; font-size: 20px; }}
  header p {{ margin: 0; color: #9a968e; font-size: 13px; }}
  .grid {{ display: grid; gap: 16px; padding: 16px 24px 32px;
           grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); }}
  .card {{ margin: 0; background: #17171c; border: 1px solid #2a2a32;
           border-radius: 10px; overflow: hidden;
           display: flex; flex-direction: column; }}
  .card video {{ width: 100%; display: block; background: #000;
                 aspect-ratio: {ratio}; object-fit: contain; }}
  figcaption {{ padding: 10px 12px 12px; display: flex; flex-direction: column;
                gap: 6px; }}
  .meta {{ font-family: ui-monospace, monospace; font-size: 12px; color: #8fd4a0; }}
  .speech {{ margin: 0; font-style: italic; color: #d8cfa8; font-size: 13px; }}
  .pick {{ display: block; font-family: ui-monospace, monospace; font-size: 11.5px;
           color: #7fb2e5; background: #101014; border: 1px solid #2a2a32;
           border-radius: 6px; padding: 6px 8px; word-break: break-all; }}
  .empty {{ padding: 48px 24px; text-align: center; color: #6c6860; }}
</style>
</head>
<body>
<header>
  <h1>Candidates review — {html.escape(manifest.title)}</h1>
  <p>{total} candidate(s) &middot; Best-of-N comparison
     &middot; promote the winner with the pick command on each card</p>
</header>
<main class="grid">
{chr(10).join(cards) if cards else '<p class="empty">no candidates on disk</p>'}
</main>
</body>
</html>
"""
    review_path = clips_dir / "review_candidates.html"
    review_path.write_text(page, encoding="utf-8")
    return review_path


def pick_clip_candidate(project_dir: Path, scene_id: int, candidate: int) -> Path:
    """Promote one Best-of-N candidate to the scene's active clip.

    Copies ``candidates/scene_XX_cand_0Y.mp4`` over ``02_clips/scene_XX.mp4``,
    restores the candidate's seed on the scene (from
    ``candidates/scene_XX_meta.json``), re-extracts the native foley when the
    winner carries one (an ``h3_native`` project, a candidate rendered through
    H3 as recorded in the meta ``backend``, or a scene that already has a WAV
    foley bed), clears ``upscaled_clip_path`` (the upscale was computed for
    the OLD clip — the new winner must be upscaled again) and marks the scene
    rendered. Returns the promoted path.
    """
    manifest = load_manifest(project_dir)
    scene = next((s for s in manifest.scenes if s.scene_id == scene_id), None)
    if scene is None:
        raise ValueError(f"scene {scene_id} does not exist in this manifest")
    if candidate < 1:
        raise ValueError(f"candidate must be >= 1 (got {candidate})")
    cand_dir = project_dir / "02_clips" / "candidates"
    meta_path = cand_dir / f"scene_{scene_id:02d}_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"scene {scene_id} has no candidates on disk — run "
            "studio render --candidates N first"
        )
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"corrupt candidate meta {meta_path}: {exc}") from exc
    entries = meta.get("candidates") or []
    entry = next((e for e in entries if e.get("candidate") == candidate), None)
    if entry is None:
        available = sorted(
            e.get("candidate") for e in entries if e.get("candidate") is not None
        )
        raise ValueError(
            f"scene {scene_id} has no candidate {candidate} (available: {available})"
        )
    src = project_dir / str(entry.get("file", ""))
    if not src.is_file():
        raise FileNotFoundError(f"candidate file missing on disk: {src}")
    dest = project_dir / "02_clips" / scene_asset_filename(scene_id, "mp4")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    seed = entry.get("seed")
    if seed is not None:
        scene.seed = int(seed)
    if (
        manifest.dialogue_engine == "h3_native"
        or "minimax h3" in str(meta.get("backend", ""))
        or (scene.foley_path and scene.foley_path.endswith(".wav"))
    ):
        _extract_clip_foley(project_dir, scene, dest)
    scene.upscaled_clip_path = None
    scene.clip_status = "rendered"
    scene.clip_path = f"02_clips/{dest.name}"
    persist_manifest(project_dir, manifest)
    return dest


# ---------------------------------------------------------------------------
# Auto-QA: targeted reinforcement + single smart retry for failed keyframes
# ---------------------------------------------------------------------------

#: Positive reinforcements routed through ``qa_note`` per QA defect (the v2v
#: keyframe prompt is a pure translation that NEVER injects ``image_prompt``,
#: so the old concatenation into it was silently lost). ``stray_person`` has
#: NO text reinforcement: its fix is mechanical (clear ``character_refs`` so
#: the scene routes through the people-free ``has_characters=False`` branch).
#: Every reinforcement is 100% positive — negations with nouns make Qwen Edit
#: draw the negated noun.
_QA_DEFECT_REINFORCEMENTS = {
    "extra_person": (
        ", single solo subject only, completely empty floor and background "
        "around them"
    ),
    "doll_or_laser_eyes": (
        ", natural normal-sized human eyes catching soft dim ambient light"
    ),
    "burned_text": (
        ", completely clean bottom frame edge with uninterrupted floor surface"
    ),
    "broken_scale": (
        ", extreme worm's-eye low-angle shot looking steeply upward, "
        "towering massive scale dwarfing nearby architectural and "
        "environmental anchors for clear relative size, strong "
        "atmospheric depth"
    ),
    "absurd_artifact": (
        ", clean human anatomy, intact skin without perforations, dark "
        "matte steel weapons held cleanly in the hands"
    ),
}


def _qa_reinforcement_is_destructive(scene: Scene, defect: str) -> bool:
    """True when a defect's reinforcement would DESTROY a faceless shot.

    The doll-eyes reinforcement ("natural normal-sized human eyes ...") is
    face-specific: appending it to a faceless/dark-silhouette shot demands a
    face the shot must not have. scene_08 sabotage: the inspector read the
    INTENDED white light flares of a faceless shadow specter as
    doll_or_laser_eyes, and the retry rewrote the shot. The other
    reinforcements (extra_person, burned_text) are face-agnostic and stay
    valid on every shot. Detection mirrors :func:`studio.vision.
    scene_is_faceless` (lazy import: VLM domain, no import cycle).
    """
    if defect != "doll_or_laser_eyes":
        return False
    from studio.vision import scene_is_faceless  # lazy: no import cycle

    return scene_is_faceless(scene, _FACELESS_SHOT_MARKERS)


def qa_retry_keyframes(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    audit_results: list[dict[str, Any]],
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> list[SceneRenderResult]:
    """Smart retry: reinforce each QA-failed keyframe ONCE, then re-render it.

    Verdicts tagged ``is_end_frame`` (Auto-FLF2V end frames the audit
    already discarded safely) are IGNORED: their main keyframe passed and
    the end frame no longer exists, so there is nothing to re-render.

    Per failed scene: ``stray_person`` clears ``character_refs`` (pure empty
    environment route); the other defects route their positive reinforcement
    through ``qa_note`` (:data:`_QA_DEFECT_REINFORCEMENTS`), which BOTH the
    pure-translation v2v prompt AND the Actor-First character route append
    verbatim — the old concatenation into ``image_prompt`` was silently lost
    because that text is never injected anymore, and the Actor-First branch
    used to drop ``qa_note`` entirely (levi_vs_beast_v4 broken_scale retry)
    — except the doll-eyes reinforcement, which is SKIPPED on faceless
    shots (:func:`_qa_reinforcement_is_destructive`): demanding human eyes on
    a faceless silhouette destroys the shot; every failed scene gets a fresh
    ``seed`` (the old seed reproduced the defect) and is re-rendered exactly
    once through the normal keyframe route. Fix 6b: an ``extra_person`` scene
    re-renders with ``use_refs=False`` — the portrait injection (picture 2/3)
    is what dragged the second body into the shot, so cutting the refs removes
    the cause instead of only reinforcing the text. The manifest is persisted
    before the retry and after every re-rendered scene.
    """
    settings = settings or get_settings()
    by_id = {scene.scene_id: scene for scene in manifest.scenes}
    # (scene, use_refs, qa_note) per failed scene — extra_person re-renders
    # without portrait injection (Fix 6b), every other defect keeps the refs.
    targets: list[tuple[Scene, bool, str]] = []
    for result in audit_results:
        if result.get("pass"):
            continue
        if result.get("is_end_frame") is True:
            # End-frame verdicts never retry: audit_keyframes already
            # discarded the broken *_end.png and cleared its prompt (Auto-
            # FLF2V degrades to the plain I2V route), so re-rendering would
            # chase a main keyframe that passed.
            continue
        scene = by_id.get(int(result["scene_id"]))
        if scene is None:
            continue
        defect = str(result.get("defect", "none"))
        if defect == "stray_person":
            # Pure empty environment shot: clear the cast so the scene routes
            # through the people-free branch instead of dragging a performer.
            scene.character_refs = []
        reinforcement = _QA_DEFECT_REINFORCEMENTS.get(defect) or ""
        if reinforcement and _qa_reinforcement_is_destructive(scene, defect):
            reinforcement = ""
        scene.seed = None
        scene.image_status = "needs_redo"
        targets.append((scene, defect != "extra_person", reinforcement))
    if not targets:
        return []
    persist_manifest(project_dir, manifest)
    results: list[SceneRenderResult] = []
    owns_client = client is None
    client = client or default_client()
    try:
        landscape = manifest.aspect_ratio == "16:9"
        for scene, use_refs, qa_note in targets:
            try:
                path, seed = _render_one_image(
                    project_dir,
                    scene,
                    settings,
                    client,
                    landscape,
                    manifest.v2v_mode,
                    use_refs,
                    manifest.character_profiles,
                    qa_note=qa_note,
                    manifest=manifest,
                )
            except _RENDER_ERRORS as exc:
                results.append(
                    SceneRenderResult(scene.scene_id, "failed", detail=str(exc))
                )
                continue
            scene.image_status = "rendered"
            scene.image_path = f"01_images/{path.name}"
            persist_manifest(project_dir, manifest)
            results.append(
                SceneRenderResult(
                    scene.scene_id, "rendered", path=path, detail=f"seed {seed}"
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


def run_keyframe_qa(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    no_unload: bool = False,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], list[SceneRenderResult]]:
    """Audit every existing keyframe, then smart-retry the failures once.

    One VLM load audits all keyframes (:func:`studio.vision.audit_keyframes`,
    which marks failures ``needs_redo`` and persists the manifest); each
    failed scene then receives ONE targeted positive reinforcement per defect
    and is re-rendered exactly once (:func:`qa_retry_keyframes`). Returns
    ``(audit_verdicts, retry_results)`` — the verdicts are the PRE-retry
    verdicts.
    """
    from studio.vision import audit_keyframes  # lazy: VLM domain, no import cycle

    settings = settings or get_settings()
    verdicts = audit_keyframes(
        project_dir, manifest, settings=settings, no_unload=no_unload
    )
    retries = (
        qa_retry_keyframes(
            project_dir,
            manifest,
            audit_results=verdicts,
            settings=settings,
            client=client,
        )
        if any(not verdict["pass"] for verdict in verdicts)
        else []
    )
    return verdicts, retries


# ---------------------------------------------------------------------------
# Stage C: Wan 2.2 image-to-video clips
# ---------------------------------------------------------------------------


def _resolve_keyframe(project_dir: Path, scene: Scene) -> Path | None:
    if not scene.image_path:
        return None
    candidate = Path(scene.image_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate if candidate.is_file() else None


def _resolve_source_segment(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's v2v source segment on disk, or None (Bloque 7)."""
    if not scene.source_clip_path:
        return None
    candidate = Path(scene.source_clip_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate if candidate.is_file() else None


def _resolve_end_image(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's FLF2V end keyframe on disk, or None.

    Scenes without ``end_image_path`` (the normal case) never touch the
    First-Last-Frame route: a missing end frame degrades to plain Wan 2.2 I2V
    instead of failing the clip.
    """
    if not scene.end_image_path:
        return None
    candidate = Path(scene.end_image_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate if candidate.is_file() else None


def _resolve_vace_clip_size(
    manifest: ProjectManifest,
    width: int | None,
    height: int | None,
    hq: bool,
) -> tuple[int, int]:
    """Resolve the Wan VACE clip size: explicit values win, else aspect + hq.

    9:16 stays 544x960 (fast) / 720x1280 (HQ); 16:9 transposes the pair
    (960x544 / 1280x720).
    """
    landscape = manifest.aspect_ratio == "16:9"
    if hq:
        default_width, default_height = VACE_HQ_WIDTH, VACE_HQ_HEIGHT
    else:
        default_width, default_height = VACE_WIDTH, VACE_HEIGHT
    if landscape:
        default_width, default_height = default_height, default_width
    return width or default_width, height or default_height


#: Assembly tail pad (mirrors ``assemble.TAIL_PAD``): every narration wav is
#: followed by this much silence before the next scene starts, so a clip
#: sized to ``wav + NARRATION_TAIL_SEC`` matches the assembly's effective
#: duration exactly and the setpts slow-motion stretch ratio stays 1.0.
#: ``assemble`` imports from this module, so the constant is duplicated here
#: on purpose (the other direction would be a circular import).
NARRATION_TAIL_SEC = 0.35

#: The validated ``<d>[Language] line</d>`` vocal syntax opening tag inside a
#: Director-written ``h3_script`` — its presence marks the scene as speaking.
#: Detection is the bare ``<d>`` opening tag (same fail-safe substring the
#: linter uses): any stray ``<d>`` counts as dialogue, so pacing can NEVER
#: compress a speaking scene by a detection miss.
_H3_DIALOGUE_TAG_RE = re.compile(r"<d\s*>", re.IGNORECASE)


def _scene_has_dialogue(scene: Scene) -> bool:
    """True when the scene carries spoken content (Bloque A pacing guard).

    Either narration text (the TTS engine speaks it) or an h3_script ``<d>``
    tag (MiniMax H3 native dialogue) counts: those scenes MUST keep their
    full planned length because lip-sync and the native audio track ride the
    rendered clip duration — compressing them desyncs voice from motion.
    """
    if (scene.narration_text or "").strip():
        return True
    return bool(_H3_DIALOGUE_TAG_RE.search(scene.h3_script or ""))


def _effective_clip_duration(
    project_dir: Path, scene: Scene, *, max_duration: float = 6.0
) -> float:
    """Narration-derived clip length, clamped to the scene plan and ``max_duration``.

    Cinema v5 exact TTS->clip timing: when the scene's narration wav already
    exists on disk, clips render at ``max(scene, wav + NARRATION_TAIL_SEC)``
    capped at ``max_duration``. The floor keeps a short narration from
    truncating the planned scene (and from forcing a setpts slow-motion
    stretch); the cap keeps the length inside what the render route produces
    in one pass — the Wan 2.2 routes cap at 6.0 s (the default; the assembly's
    setpts stretches a clamped clip to cover the narration) while the
    MiniMax H3 routes pass ``H3_MAX_CLIP_SEC`` (15.0 s native multi-shot
    block). Scenes without a wav on disk (``audio_path`` unset or the file
    missing) keep their planned ``duration_sec``.

    Bloque A kinetic pacing: dialogue-free scenes (no narration, no h3_script
    ``<d>`` tag) additionally compress to ``duration_sec * action_pace_ratio``
    so fast action cuts land tighter. Spoken scenes are NEVER compressed
    (lip-sync/native audio would desync), and ``action_pace_ratio=1.0`` (the
    default) keeps the historical duration untouched.
    """
    audio_rel = scene.audio_path
    duration: float
    if audio_rel:
        audio_path = project_dir / audio_rel
        if audio_path.is_file():
            import soundfile as sf

            info = sf.info(str(audio_path))
            narration = float(info.duration) + NARRATION_TAIL_SEC
            duration = min(max_duration, max(float(scene.duration_sec), narration))
        else:
            duration = float(scene.duration_sec)
    else:
        duration = float(scene.duration_sec)
    if scene.action_pace_ratio < 1.0 and not _scene_has_dialogue(scene):
        duration *= scene.action_pace_ratio
    return round(duration, 3)


def _render_one_vace_clip(
    project_dir: Path,
    scene: Scene,
    segment: Path,
    keyframe: Path,
    settings: Settings,
    client: httpx.Client,
    width: int,
    height: int,
    hq: bool = False,
    duration_sec: float | None = None,
) -> tuple[Path, int]:
    """Render one Bloque 7 VACE clip over a source segment.

    The segment is uploaded through ``/upload/image`` (ComfyUI stores it in
    ``input/`` for ``LoadVideo``) and the rendered keyframe joins as the
    ``reference_image``; the result lands in ``02_clips/scene_XX.mp4``.
    ``duration_sec`` overrides the narration-exact length from
    :func:`_effective_clip_duration` (None = derive it from the scene).
    """
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    clip_duration = (
        duration_sec
        if duration_sec is not None
        else _effective_clip_duration(project_dir, scene)
    )
    uploaded_video = upload_image(client, base_url, segment)
    uploaded_image = upload_image(client, base_url, keyframe)
    workflow = patch_vace_workflow(
        load_workflow(WAN_VACE_WORKFLOW),
        video=uploaded_video,
        image=uploaded_image,
        motion_prompt=scene.motion_prompt,
        width=width,
        height=height,
        duration_sec=clip_duration,
        seed=seed,
        hq=hq,
    )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the VACE prompt")
    dest = project_dir / "02_clips" / scene_asset_filename(scene.scene_id, "mp4")
    return download_view(client, base_url, items[0], dest), seed


def _render_one_clip(
    project_dir: Path,
    scene: Scene,
    keyframe: Path,
    settings: Settings,
    client: httpx.Client,
    width: int,
    height: int,
    hq: bool = False,
    duration_sec: float | None = None,
) -> tuple[Path, int]:
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    clip_duration = (
        duration_sec
        if duration_sec is not None
        else _effective_clip_duration(project_dir, scene)
    )
    uploaded = upload_image(client, base_url, keyframe)
    workflow = patch_wan_i2v_workflow(
        load_workflow(WAN_WORKFLOW),
        image=uploaded,
        motion_prompt=scene.motion_prompt,
        width=width,
        height=height,
        duration_sec=clip_duration,
        seed=seed,
        hq=hq,
    )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the I2V prompt")
    dest = project_dir / "02_clips" / scene_asset_filename(scene.scene_id, "mp4")
    return download_view(client, base_url, items[0], dest), seed


def _render_one_clip_flf2v(
    project_dir: Path,
    scene: Scene,
    keyframe: Path,
    end_image: Path,
    settings: Settings,
    client: httpx.Client,
    width: int,
    height: int,
    hq: bool = False,
    duration_sec: float | None = None,
) -> tuple[Path, int]:
    """One clip animated from the start keyframe to the end keyframe (FLF2V).

    Mirrors :func:`_render_one_clip` but queues ``wan22_flf2v_api.json``:
    both keyframes are uploaded and wired into ``WanFirstLastFrameToVideo``
    (start_image/end_image), so the clip interpolates between the two poses
    instead of drifting freely from the first one. ``duration_sec`` overrides
    the narration-exact length from :func:`_effective_clip_duration`.
    """
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    clip_duration = (
        duration_sec
        if duration_sec is not None
        else _effective_clip_duration(project_dir, scene)
    )
    uploaded_start = upload_image(client, base_url, keyframe)
    uploaded_end = upload_image(client, base_url, end_image)
    workflow = patch_wan_flf2v_workflow(
        load_workflow(WAN_FLF2V_WORKFLOW),
        image=uploaded_start,
        end_image=uploaded_end,
        motion_prompt=scene.motion_prompt,
        width=width,
        height=height,
        duration_sec=clip_duration,
        seed=seed,
        hq=hq,
    )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the FLF2V prompt")
    dest = project_dir / "02_clips" / scene_asset_filename(scene.scene_id, "mp4")
    return download_view(client, base_url, items[0], dest), seed


#: Language label used inside the official H3-Context-IR ``<d>[...]</d>``
#: dialogue tags (manifest language codes -> spoken-language names).
_H3_DIALOGUE_LANGUAGES = {"ja": "Japanese", "en": "English", "es": "Spanish"}


def format_h3_official_prompt(
    description: str,
    soundscape: str,
    *,
    music: str = "N/A",
    alignment_line: str = "",
) -> str:
    """Compose the official MiniMax H3 H3-Context-IR prompt script.

    H3-Context-IR is the official prompt contract for native multi-shot +
    joint audio/lip-sync direction: an optional ``alignment_line`` (a
    one-line style/consistency anchor), a blank line, then the three
    official fields in order:

    - ``integrated_multimodal_description:`` — the visual AND vocal
      direction; spoken dialogue rides inside it as ``<d>[<language>]
      <line></d>`` tags (the tag is what triggers H3's joint lip-sync
      audio pass).
    - ``overall_soundscape:`` — the diegetic foley/ambience of the shot.
    - ``non_diegetic_music:`` — the score, or ``"N/A"`` (the default) when
      the reel must carry NO ghost music.
    """
    lines: list[str] = []
    alignment = alignment_line.strip()
    if alignment:
        lines.append(alignment)
        lines.append("")
    lines.append(f"integrated_multimodal_description: {description.strip()}")
    lines.append(f"overall_soundscape: {soundscape.strip()}")
    lines.append(f"non_diegetic_music: {music.strip()}")
    return "\n".join(lines)


def format_h3_ref2va_prompt(
    subject_definitions: str,
    summary: str,
    retention_analysis: str,
    detailed_description: str,
    soundscape: str,
    *,
    music: str = "N/A",
) -> str:
    """Compose the validated 6-section MiniMax H3 Ref2VA prompt script.

    The RTX-5090-validated Ref2VA shape (``test_gon_meruem_ref2va.txt``):
    SIX blank-line-separated sections in the official order —

    - ``subject_definitions:`` — one ``<Subject N>`` per uploaded reference
      (``<Picture N>`` slot), identity + wardrobe + environment anchors.
    - ``summary:`` — the ``[reference generation]`` one-liner.
    - ``retention_analysis:`` — per-subject ``fully_preserved`` contract
      naming the ``<Picture N>`` that owns the identity.
    - ``detailed_description:`` — the multi-shot visual direction
      (``[Shot N] At MM:SS.mmm,`` structure + ``<d>[...]</d>`` dialogue).
    - ``overall_soundscape:`` — the diegetic foley/ambience.
    - ``non_diegetic_music:`` — the score, or ``"N/A"`` (the default) when
      the reel must carry NO ghost music.
    """
    sections = (
        ("subject_definitions", subject_definitions),
        ("summary", summary),
        ("retention_analysis", retention_analysis),
        ("detailed_description", detailed_description),
        ("overall_soundscape", soundscape),
        ("non_diegetic_music", music),
    )
    return "\n\n".join(f"{label}: {body.strip()}" for label, body in sections)


def _h3_native_description(scene: Scene, visual: str, *, language: str) -> str:
    """The official ``integrated_multimodal_description`` for h3_native mode.

    Every H3 clip is a NATIVE MULTI-SHOT block: when the visual direction
    carries no ``[Shot N]`` marker the code prepends ``[Shot 1] At
    00:00.000,`` so H3 reads it as shot 1 of 1 at the block start. Voiced
    scenes carry the validated vocal syntax — ``speaking in a
    <voice_instruct> voice (S1), says: <d>[<language>] <line></d>`` — the
    vocal description rides BEFORE the ``<d>`` tag (the tag is what
    triggers H3's joint lip-sync audio pass; never a "no spoken dialogue"
    guard, which would kill the lip-sync H3 just rendered). Without a
    ``voice_instruct`` the reel's narrator voice is the fallback. Silent
    scenes state that no one speaks and every character keeps their lips
    closed (H3 then animates breathing and eye movement only).
    """
    visual = visual.strip()
    if not visual.endswith("."):
        visual += "."
    if "[Shot " not in visual:
        visual = f"[Shot 1] At 00:00.000, {visual}"
    narration = (scene.narration_text or "").strip()
    if not narration:
        return f"{visual} no one speaks; all characters keep their lips closed."
    lang_name = _H3_DIALOGUE_LANGUAGES.get(language, "Japanese")
    vocal = (scene.voice_instruct or "").strip().rstrip(".")
    if vocal:
        vocal_clause = f"speaking in a {vocal} voice (S1), says:"
    else:
        vocal_clause = "speaking in the reel's narrator voice (S1), says:"
    return f"{visual} {vocal_clause} <d>[{lang_name}] {narration}</d>."


def _h3_native_soundscape(scene: Scene) -> str:
    """The official ``overall_soundscape`` field: the scene's ``sfx_cue``, or
    generic realistic ambience when the cue is empty."""
    sfx = (scene.sfx_cue or "").strip()
    if sfx:
        return sfx.rstrip(".")
    return "subtle realistic ambient sound effects"


def _h3_clip_prompt(
    scene: Scene,
    *,
    dialogue_engine: str = "tts",
    language: str = "ja",
    alignment_line: str = "",
) -> str:
    """The MiniMax H3 clip prompt: visual direction + native-audio clause.

    H3 renders the clip's stereo audio track in the SAME pass as the video,
    so the prompt always carries an ``Audio: ...`` clause with an explicit
    anti-dialogue/anti-music guard (no separate foley model to feed). The
    scene's ``sfx_cue`` becomes the concrete sound content; without one the
    clause falls back to generic ambience. A visual direction that ALREADY
    carries its own ``audio:`` clause (the Director sometimes writes one)
    passes through untouched — appending a second ``Audio:`` would double
    the guard and confuse H3. The visual part prefers ``motion_prompt`` and
    falls back to ``image_prompt`` when the motion field is empty/whitespace;
    a scene with NEITHER fails loudly — the ValueError is caught per-scene
    by ``_RENDER_ERRORS`` as "failed".

    ``dialogue_engine="h3_native"`` switches to the official H3-Context-IR
    format (:func:`format_h3_official_prompt`): the three official fields
    with ``non_diegetic_music: N/A`` (never ghost music), the narration
    inside ``integrated_multimodal_description`` with the validated vocal
    syntax (``speaking in a ... voice (S1), says: <d>[<language>]
    ...</d>``, lip-synced by H3 in the same pass) and the hits/ambience in
    ``overall_soundscape``. ``alignment_line`` is the optional one-line
    picture-alignment anchor prepended to the script (I2VA single-reference
    or Auto-FLF2V start/end marks). A scene whose ``h3_script`` is filled
    in is sent to H3 VERBATIM in h3_native mode (alignment line dropped).
    """
    if dialogue_engine == "h3_native":
        script = (scene.h3_script or "").strip()
        if script:
            return script
    visual = (scene.motion_prompt or "").strip() or (scene.image_prompt or "").strip()
    if not visual:
        raise ValueError(
            f"scene {scene.scene_id} has neither motion_prompt nor image_prompt "
            "— MiniMax H3 needs a visual direction to animate"
        )
    if dialogue_engine == "h3_native":
        return format_h3_official_prompt(
            _h3_native_description(scene, visual, language=language),
            _h3_native_soundscape(scene),
            music="N/A",
            alignment_line=alignment_line,
        )
    if "audio:" in visual.lower():
        return visual
    if not visual.endswith("."):
        visual += "."
    sfx = (scene.sfx_cue or "").strip()
    if sfx:
        return (
            f"{visual} Audio: {sfx.rstrip('.')},"
            " diegetic foley and ambient sound effects only,"
            " no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
        )
    return (
        f"{visual} Audio: subtle realistic ambient sound effects only,"
        " no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )


def _render_one_clip_h3(
    project_dir: Path,
    scene: Scene,
    keyframe: Path,
    end_image: Path | None,
    settings: Settings,
    client: httpx.Client,
    width: int,
    height: int,
    hq: bool = False,
    duration_sec: float | None = None,
    *,
    dialogue_engine: str = "tts",
    language: str = "ja",
    upscale: bool | None = None,
) -> tuple[Path, int]:
    """One MiniMax H3 FL2VA clip: keyframe (+ optional end frame) -> mp4.

    Mirrors :func:`_render_one_clip` but queues ``minimax_h3_fl2va_api.json``:
    the keyframe uploads into the single ``LoadImage`` (an ``end_image``
    clones it as ``last_frame`` on both i2v nodes — Auto-FLF2V) and the
    rendered mp4 carries the NATIVE stereo audio track H3 generates with the
    video (extracted as foley by :func:`_extract_clip_foley`). ``duration_sec``
    overrides the narration-exact length from :func:`_effective_clip_duration`
    (capped at :data:`H3_MAX_CLIP_SEC`). ``dialogue_engine``/``language``
    select the prompt format handed to :func:`_h3_clip_prompt` (``tts`` keeps
    the audio-guard clause; ``h3_native`` emits the official H3-Context-IR
    script with the validated vocal syntax, lip-synced by H3 in the same
    pass). In h3_native mode the code also prepends the official alignment
    line: the single-reference ``<Picture 1> (from [Shot 1])`` anchor for
    I2VA, or the start/end second marks for Auto-FLF2V. ``upscale`` decouples
    the workflow's native latent upscale from ``hq`` (``None`` follows
    ``hq``; ``True``/``False`` force the 1.5x/1.0x refine factor).
    """
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    clip_duration = (
        duration_sec
        if duration_sec is not None
        else _effective_clip_duration(project_dir, scene, max_duration=H3_MAX_CLIP_SEC)
    )
    alignment_line = ""
    if dialogue_engine == "h3_native":
        if end_image is not None:
            alignment_line = (
                "How the reference pictures align with the target video — "
                "Picture 1 (from Shot 1) aligns with the 0.00-second mark of "
                f"the target video; Picture 2 (from Shot 1) aligns with the "
                f"{clip_duration:.2f}-second mark of the target video."
            )
        else:
            alignment_line = (
                "For the target video, at 0.00 seconds into the target video, "
                "<Picture 1> (from [Shot 1]) is fully referenced."
            )
    uploaded = upload_image(client, base_url, keyframe)
    uploaded_end = (
        upload_image(client, base_url, end_image) if end_image is not None else None
    )
    workflow = patch_minimax_h3_workflow(
        load_workflow(MINIMAX_H3_WORKFLOW),
        image=uploaded,
        motion_prompt=_h3_clip_prompt(
            scene,
            dialogue_engine=dialogue_engine,
            language=language,
            alignment_line=alignment_line,
        ),
        width=width,
        height=height,
        duration_sec=clip_duration,
        seed=seed,
        hq=hq,
        end_image=uploaded_end,
        upscale=upscale,
    )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the MiniMax H3 prompt")
    dest = project_dir / "02_clips" / scene_asset_filename(scene.scene_id, "mp4")
    return download_view(client, base_url, items[0], dest), seed


#: Colossal vocabulary for the Ref2VA relative-scale note (mirrors
#: ``vision._COLOSSAL_MARKER_RE``): a profile sheet carrying any of these
#: words is a giant/titan and must be scaled against its human-scale cast
#: mates — the video model has NO sense of absolute scale.
_REF2VA_COLOSSAL_RE = re.compile(
    r"\b(titan|giant|colossal|kaiju|17-meter)\b", re.IGNORECASE
)

#: Bare ``Picture N`` token -> angle-bracketed ``<Picture N>`` reference slot.
#: The lookbehind/lookahead skip tokens the Director already wrapped, so an
#: existing ``<Picture 1>`` is never double-wrapped.
_REF2VA_PICTURE_RE = re.compile(r"(?<!<)\bPicture\s+(\d+)\b(?!>)", re.IGNORECASE)

#: Angle-bracketed ``<Subject N>``/``<Picture N>`` slot tokens inside a
#: Director-written h3_script (both forms the H3-Context-IR uses). The
#: staged Ref2VA route shifts EVERY slot one position right (Subject AND
#: Picture together, preserving the Subject<->Picture numbering invariant)
#: so the reviewed keyframe can claim ``<Picture 1>``/``<Subject 1>``.
_H3_SLOT_REF_RE = re.compile(r"<(Subject|Picture)\s+(\d+)>")


def _shift_h3_slot_refs(text: str, offset: int) -> str:
    """Shift every ``<Subject N>``/``<Picture N>`` token by ``offset`` slots.

    Subject and Picture numbers move TOGETHER by the same offset: the staged
    Ref2VA route feeds the keyframe as ``<Picture 1>``, so the cast the
    Director wrote as ``<Picture 1..N>`` must land on ``<Picture 2..N+1>``
    with their ``<Subject N>`` definitions following one slot behind.
    """
    if offset == 0:
        return text
    return _H3_SLOT_REF_RE.sub(
        lambda match: f"<{match.group(1)} {int(match.group(2)) + offset}>", text
    )


def _ref2va_scale_note(
    ref_slugs: list[str], character_profiles: dict[str, str] | None
) -> str | None:
    """Relative-scale line for a cast that mixes colossal and human-scale refs.

    Returns ``None`` for single-reference scenes and uniform casts (all
    colossal or none); a MIXED cast (>= 2 refs, at least one colossal-marked
    profile sheet and at least one not) gains an explicit "Keep <Picture N>
    as colossal ~17-meter giant and <Picture M> as ~1.6-meter human-scale."
    line following the ``character_refs`` order — without it the render
    happily shrinks the titan to human size (or vice versa).
    """
    profiles = character_profiles or {}
    if len(ref_slugs) < 2:
        return None
    colossal = [
        bool(_REF2VA_COLOSSAL_RE.search((profiles.get(slug) or "").lower()))
        for slug in ref_slugs
    ]
    if not any(colossal) or all(colossal):
        return None
    giant_picture = colossal.index(True) + 1
    human_picture = colossal.index(False) + 1
    return (
        f"Keep <Picture {giant_picture}> as colossal ~17-meter giant and "
        f"<Picture {human_picture}> as ~1.6-meter human-scale."
    )


def _ref2va_h3_native_script(
    scene: Scene,
    visual: str,
    ref_slugs: list[str],
    character_profiles: dict[str, str] | None,
    *,
    body_sheet_pictures: tuple[int, ...] = (),
    env_picture: int | None,
    language: str,
) -> str:
    """The validated 6-section H3 Ref2VA script for h3_native mode.

    Built MECHANICALLY from the resolved reference slots (the RTX-5090-
    validated Ref2VA script shape, via :func:`format_h3_ref2va_prompt`):
    one ``<Subject N>`` definition and one ``fully_preserved`` retention
    line per ``<Picture N>`` — cast portraits first (identity text from
    ``character_profiles``), then EVERY headless body sheet that fit the
    reference budget (``body_sheet_pictures``) and the optional environment
    anchor plate. The ``detailed_description`` reuses the shot-structured
    visual direction (:func:`_h3_native_description` prepends the ``[Shot 1]``
    marker when the visual carries none and adds the validated vocal syntax);
    the retention lines list EVERY ``[Shot N]`` marker actually present in
    that description (``appears in [Shot 1], [Shot 2], ...``) instead of
    hardcoding ``[Shot 1]``. ``overall_soundscape`` carries the scene's
    ``sfx_cue`` and ``non_diegetic_music`` stays ``N/A`` (never ghost
    music).
    """
    profiles = character_profiles or {}
    description = _h3_native_description(scene, visual, language=language)
    # Multi-shot retention: every [Shot N] marker the detailed description
    # actually carries (dict.fromkeys dedupes, order preserved). The renderer
    # prepends [Shot 1] when the visual has no markers, so a single-shot
    # block still reads "appears in [Shot 1]".
    shots = list(dict.fromkeys(re.findall(r"\[Shot \d+\]", description)))
    appears_in = ", ".join(shots) if shots else "[Shot 1]"
    subject_lines: list[str] = []
    retention_lines: list[str] = []
    for index, slug in enumerate(ref_slugs, start=1):
        profile = (profiles.get(slug) or "").strip().rstrip(".")
        if profile:
            subject_lines.append(
                f"<Subject {index}> is the character from <Picture {index}>, "
                f"{profile}."
            )
        else:
            subject_lines.append(
                f"<Subject {index}> is the character from <Picture {index}>."
            )
        retention_lines.append(
            f"<Subject {index}> (appears in {appears_in}): fully_preserved - "
            f"exact face, hair, wardrobe and proportions from "
            f"<Picture {index}>."
        )
    for picture in body_sheet_pictures:
        subject_lines.append(
            f"<Subject {picture}> is a headless full-body costume "
            f"sheet from <Picture {picture}>: copy its wardrobe, "
            "materials and silhouette exactly; never use its head or face."
        )
        retention_lines.append(
            f"<Subject {picture}>: fully_preserved - wardrobe, "
            "materials and silhouette only; its head and face are never used."
        )
    if env_picture is not None:
        subject_lines.append(
            f"<Subject {env_picture}> is the environment anchor from "
            f"<Picture {env_picture}>: exact location, sky, lighting, ground "
            "and color palette."
        )
        retention_lines.append(
            f"<Subject {env_picture}>: fully_preserved - exact location, sky, "
            "lighting, ground and color palette."
        )
    summary = (
        # S4 anti-2D-leak: the mechanical summary never says "anime" —
        # H3 renders the words it reads, and "live-action anime sequence"
        # pulled 2D styling into supposedly live-action footage.
        "[reference generation] A photorealistic 35mm live-action "
        "dark-fantasy cinema footage, real human actors, animated "
        f"directly from {len(subject_lines)} reference pictures, "
        "preserving every subject's identity, wardrobe and the environment "
        "exactly as defined."
    )
    return format_h3_ref2va_prompt(
        subject_definitions=" ".join(subject_lines),
        summary=summary,
        retention_analysis=" ".join(retention_lines),
        detailed_description=description,
        soundscape=_h3_native_soundscape(scene),
        music="N/A",
    )


#: The six official H3-Context-IR section labels (:func:`format_h3_ref2va_prompt`).
#: Used to locate each section's last line when augmenting a Director-written
#: ``h3_script`` with mechanically-resolved reference subjects.
_H3_SCRIPT_SECTION_LABELS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)


def _augment_h3_script_with_extra_refs(
    script: str,
    *,
    body_sheet_pictures: tuple[int, ...] = (),
    env_picture: int | None = None,
    keyframe_picture: int | None = None,
) -> str:
    """Append body-sheet, environment-anchor and staged-keyframe subjects.

    The Director writes ``h3_script`` knowing only the cast portraits
    (``<Picture 1..N>`` for ``character_refs``), but the renderer resolves
    EXTRA reference slots after them: the headless body sheets that fit the
    reference budget (``body_sheet_pictures``) and the optional environment
    anchor plate (``env_picture``). Without the augmentation those slots ride
    as pictures with NO ``<Subject N>`` definition and NO ``fully_preserved``
    retention line, so H3 invents their identity instead of copying the
    wardrobe/environment (the adult_gon_vs_meruem v5 hallucination route).

    ``keyframe_picture`` is the staged Ref2VA slot (Bloque A): the scene's
    REVIEWED keyframe rides as that picture and anchors the animation, so it
    gains its own composition-locking subject definition + retention line.
    Callers shift the script's own cast tokens BEFORE calling this helper
    (:func:`_shift_h3_slot_refs`), which is why the keyframe slot is always
    the one the script never mentions.

    This helper appends — to the ``subject_definitions:`` and
    ``retention_analysis:`` sections, matching the exact line shapes
    :func:`_ref2va_h3_native_script` produces — one headless body-sheet pair,
    one environment-anchor pair and one staged-keyframe pair, but ONLY for
    pictures the script does not mention yet (``<Picture {n}>`` absent): a
    Director script that already defines a slot keeps its own wording, never
    duplicated. Scripts without both section labels (a non-Ref2VA
    ``h3_script``) pass through untouched; the rest of the script is always
    verbatim.
    """
    if "subject_definitions:" not in script or "retention_analysis:" not in script:
        return script

    additions: list[tuple[str, str]] = []
    if keyframe_picture is not None and f"<Picture {keyframe_picture}>" not in script:
        additions.append(
            (
                "subject_definitions",
                (
                    f"<Subject {keyframe_picture}> is the scene's reviewed "
                    f"keyframe from <Picture {keyframe_picture}>: reproduce "
                    "its composition, camera framing, pose staging and "
                    "lighting exactly — the animation stays inside this "
                    "frame and never re-stages it."
                ),
            )
        )
        additions.append(
            (
                "retention_analysis",
                (
                    f"<Subject {keyframe_picture}>: fully_preserved - "
                    "composition, camera framing, pose staging and lighting "
                    "of the keyframe."
                ),
            )
        )
    for picture in body_sheet_pictures:
        if f"<Picture {picture}>" in script:
            continue
        additions.append(
            (
                "subject_definitions",
                (
                    f"<Subject {picture}> is a headless full-body costume sheet "
                    f"from <Picture {picture}>: copy its wardrobe, materials and "
                    "silhouette exactly; never use its head or face."
                ),
            )
        )
        additions.append(
            (
                "retention_analysis",
                (
                    f"<Subject {picture}>: fully_preserved - wardrobe, materials "
                    "and silhouette only; its head and face are never used."
                ),
            )
        )
    if env_picture is not None and f"<Picture {env_picture}>" not in script:
        additions.append(
            (
                "subject_definitions",
                (
                    f"<Subject {env_picture}> is the environment anchor from "
                    f"<Picture {env_picture}>: exact location, sky, lighting, "
                    "ground and color palette."
                ),
            )
        )
        additions.append(
            (
                "retention_analysis",
                (
                    f"<Subject {env_picture}>: fully_preserved - exact location, "
                    "sky, lighting, ground and color palette."
                ),
            )
        )
    if not additions:
        return script

    lines = script.split("\n")
    # Map each section label to the index of its LAST content line (the
    # blank line or the next section label ends the section; a section that
    # runs to the end of the script ends at the last line).
    section_ends: dict[str, int] = {}
    current: str | None = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        label = next(
            (
                name
                for name in _H3_SCRIPT_SECTION_LABELS
                if stripped.startswith(f"{name}:")
            ),
            None,
        )
        if label is not None:
            if current is not None and current not in section_ends:
                section_ends[current] = index - 1
            current = label
        elif not stripped and current is not None and current not in section_ends:
            section_ends[current] = index - 1
    if current is not None and current not in section_ends:
        section_ends[current] = len(lines) - 1

    for label, text in additions:
        end = section_ends.get(label)
        if end is None:
            continue
        lines[end] = f"{lines[end].rstrip()} {text}"
    return "\n".join(lines)


def _ref2va_clip_prompt(
    scene: Scene,
    ref_slugs: list[str],
    character_profiles: dict[str, str] | None = None,
    *,
    body_sheet_pictures: tuple[int, ...] = (),
    env_picture: int | None = None,
    keyframe_picture: int | None = None,
    dialogue_engine: str = "tts",
    language: str = "ja",
) -> str:
    """The MiniMax H3 Ref2VA clip prompt: visual direction + native-audio clause.

    Ref2VA animates the ``00_refs`` portraits directly, so this prompt is the
    ONLY direction the render receives (there is no keyframe carrying the
    composition): ``image_prompt`` and ``motion_prompt`` are COMBINED when
    both exist and differ, every bare ``Picture N`` token becomes the
    angle-bracketed ``<Picture N>`` the model reads as a reference-image
    slot, and a cast mixing a colossal-marked profile with a human-scale one
    gains the explicit relative-scale line from :func:`_ref2va_scale_note`.
    The ``Audio:`` clause and its anti-dialogue/anti-music guard mirror
    :func:`_h3_clip_prompt` — H3 renders the stereo track in the same pass;
    a visual direction that already carries its own ``audio:`` clause passes
    through untouched (a second ``Audio:`` would double the guard). A scene
    with neither prompt fails loudly — the ValueError is caught per-scene by
    ``_RENDER_ERRORS`` as "failed".

    ``body_sheet_pictures`` are the ``<Picture N>`` slots of the headless
    body sheets that fit the reference budget (one or many): wardrobe/
    materials/silhouette are copied from them and their heads/faces are
    NEVER used (the cast portraits own the faces).

    ``keyframe_picture`` (Bloque A staged Ref2VA) marks the scene's reviewed
    keyframe riding as that picture slot: every cast ``<Subject N>``/
    ``<Picture N>`` token the Director wrote (or the mechanical path built)
    shifts ONE slot right (:func:`_shift_h3_slot_refs`), the caller-supplied
    body-sheet/environment slots are already shifted by the renderer, and a
    composition-locking line pins the animation to the keyframe's framing.

    ``dialogue_engine="h3_native"`` switches to the validated 6-section
    Ref2VA shape (:func:`format_h3_ref2va_prompt` via
    :func:`_ref2va_h3_native_script`): subject definitions and retention
    lines built mechanically from the resolved ``<Picture N>`` slots, the
    shot-structured visual with the validated vocal syntax inside
    ``detailed_description`` and ``non_diegetic_music: N/A``; a filled
    ``scene.h3_script`` is sent to H3 VERBATIM except for the mechanical
    augmentation of the extra reference slots (:func:`_augment_h3_script_with_extra_refs`).
    """
    if dialogue_engine == "h3_native":
        script = (scene.h3_script or "").strip()
        if script:
            # The Director writes only the cast-portrait subjects; the
            # mechanically-resolved body sheets and environment plate still
            # need their <Subject N> definitions and retention lines, or H3
            # invents their identity (never duplicated for mentioned slots).
            # Staged Ref2VA: the keyframe claims slot 1, so the cast tokens
            # shift one slot right BEFORE the augmentation runs (the
            # caller-supplied body/env slots are already shifted).
            if keyframe_picture is not None:
                script = _shift_h3_slot_refs(script, 1)
            return _augment_h3_script_with_extra_refs(
                script,
                body_sheet_pictures=body_sheet_pictures,
                env_picture=env_picture,
                keyframe_picture=keyframe_picture,
            )
    image = (scene.image_prompt or "").strip()
    motion = (scene.motion_prompt or "").strip()
    if image and motion and image != motion:
        visual = f"{image} {motion}"
    else:
        visual = image or motion
    if not visual:
        raise ValueError(
            f"scene {scene.scene_id} has neither motion_prompt nor image_prompt "
            "— MiniMax H3 Ref2VA needs a visual direction to animate"
        )
    visual = _REF2VA_PICTURE_RE.sub(r"<Picture \1>", visual)
    if keyframe_picture is not None:
        # Staged Ref2VA: every cast slot the mechanical path just built moves
        # one position right (the keyframe owns <Picture 1>), and the render
        # is pinned to the keyframe's composition before the direction.
        visual = _shift_h3_slot_refs(visual, 1)
        visual = (
            f"Reproduce the composition, camera framing and pose staging of "
            f"the reviewed keyframe <Picture {keyframe_picture}> exactly; "
            f"animate the cast within that framing. {visual}"
        )
    scale_note = _ref2va_scale_note(ref_slugs, character_profiles)
    if scale_note:
        if keyframe_picture is not None:
            # The scale note numbers the CAST pictures (ref order); staged
            # mode moved them one slot right.
            scale_note = _shift_h3_slot_refs(scale_note, 1)
        if "human-scale" not in visual.lower():
            # The visual direction already states the human scale: appending the
            # note a second time would duplicate it in the prompt.
            visual = f"{visual} {scale_note}"
    if body_sheet_pictures:
        # Cinema v5 headless body sheet(s): the extra <Picture N> slot(s)
        # carry full-body costume sheet(s) — wardrobe/materials/silhouette
        # are copied from them, their heads and faces are NEVER used (the
        # cast portraits own the faces).
        if len(body_sheet_pictures) == 1:
            visual = (
                f"{visual} The last reference <Picture {body_sheet_pictures[0]}> "
                "is a HEADLESS full-body costume sheet: copy its wardrobe, "
                "materials and silhouette exactly; never use the sheet's head "
                "or face."
            )
        else:
            slots = " and ".join(f"<Picture {p}>" for p in body_sheet_pictures)
            visual = (
                f"{visual} The references {slots} are HEADLESS full-body "
                "costume sheets: copy their wardrobe, materials and "
                "silhouettes exactly; never use the sheets' heads or faces."
            )
    # FASE A Continuity Engine: cumulative damage/wardrobe state and the
    # 180-degree screen-direction axis pin the scene's continuity contract
    # into the prompt itself (no reference picture required). Ghost-cut fix:
    # continuity stays TEXT-ONLY — the previous shot's frame never rides as
    # a <Picture N> slot anymore (it re-staged the previous composition).
    # The damage text is per-character: only the entries matching this
    # shot's cast are consumed (dict manifests) or the whole string
    # (historical plain-string manifests).
    damage = scene.damage_for_refs(ref_slugs).strip()
    if damage:
        visual = f"{visual} Continuity damage state: {damage.rstrip('.')}."
    if scene.screen_direction:
        visual = (
            f"{visual} Screen direction axis: "
            f"{scene.screen_direction.replace('_', ' ')}."
        )
    if env_picture is not None:
        # Location anchor: the empty environment plate pins the sky, ground
        # and palette to the master location.
        visual = (
            f"{visual} Match the exact location, sky, lighting, ground and "
            f"color palette from <Picture {env_picture}> (empty environment "
            "anchor plate)."
        )
    if dialogue_engine == "h3_native":
        return _ref2va_h3_native_script(
            scene,
            visual,
            ref_slugs,
            character_profiles,
            body_sheet_pictures=body_sheet_pictures,
            env_picture=env_picture,
            language=language,
        )
    if "audio:" in visual.lower():
        return visual
    if not visual.endswith("."):
        visual += "."
    sfx = (scene.sfx_cue or "").strip()
    if sfx:
        return (
            f"{visual} Audio: {sfx.rstrip('.')},"
            " diegetic foley and ambient sound effects only,"
            " no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
        )
    return (
        f"{visual} Audio: subtle realistic ambient sound effects only,"
        " no spoken dialogue, no whispers, no voice, no vocalizations, no background music."
    )


_REF2VA_BODY_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def _ref2va_body_sheet(project_dir: Path, ref_slugs: list[str]) -> Path | None:
    """First ``00_refs/<slug>_body.*`` headless costume sheet, or None.

    An optional full-body sheet (``levi_body.png``) can ride along the cast
    portraits as an extra ``<Picture N>`` slot: Ref2VA then copies wardrobe,
    materials and silhouette from it while the prompt forbids using the
    sheet's head or face (Cinema v5 headless body-sheet support). Casting
    safety: ``_find_character_image`` and ``refs.find_character_refs`` probe
    exact filename patterns only, and ``*_real.*`` stems are skipped here,
    so body sheets never contaminate the cast portraits.
    """
    refs_dir = project_dir / "00_refs"
    if not refs_dir.is_dir():
        return None
    for slug in ref_slugs:
        for path in sorted(refs_dir.glob(f"{slug}_body.*")):
            if path.stem.endswith("_real"):
                continue
            if path.suffix.lower() in _REF2VA_BODY_SUFFIXES:
                return path
    return None


def _ref2va_body_sheets(project_dir: Path, ref_slugs: list[str]) -> list[tuple[str, Path]]:
    """EVERY ``00_refs/<slug>_body.*`` headless costume sheet, in slug order.

    The multi-sheet evolution of :func:`_ref2va_body_sheet` (kept for
    back-compat): instead of the first sheet only, this returns every
    ``(slug, path)`` pair found, so the renderer can attach as many sheets
    as the :data:`REF2VA_MAX_REFS` budget allows AFTER the cast portraits
    (and before the environment plate). Same casting safety: ``*_real``
    stems and suffixes outside :data:`_REF2VA_BODY_SUFFIXES` are never
    treated as sheets, so body sheets never contaminate the cast portraits.
    """
    refs_dir = project_dir / "00_refs"
    if not refs_dir.is_dir():
        return []
    sheets: list[tuple[str, Path]] = []
    for slug in ref_slugs:
        for path in sorted(refs_dir.glob(f"{slug}_body.*")):
            if path.stem.endswith("_real"):
                continue
            if path.suffix.lower() in _REF2VA_BODY_SUFFIXES:
                sheets.append((slug, path))
    return sheets


def _ref2va_scene_refs(
    project_dir: Path,
    scene: Scene,
    *,
    video_backend: str,
    dialogue_engine: str = "tts",
) -> list[Path] | None:
    """Resolve a scene's Ref2VA reference portraits, or None when ineligible.

    ``auto`` routing, ``tts`` dialogue: scenes carrying >= 2
    ``character_refs`` earn the Ref2VA route (the multi-character combat
    case the Qwen Edit keyframe path fuses faces on) ONLY when a headless
    full-body costume sheet (``00_refs/<slug>_body.*``) is on disk —
    without it, auto falls through to the keyframe route (Three.js Depth
    Stage -> Qwen Edit keyframe -> Auto-QA -> Supervisor -> H3 FL2VA).

    ``auto`` routing, ``h3_native`` dialogue: the bar drops to >= 1
    ``character_refs`` whose portraits exist on disk — h3_native rides the
    clip's NATIVE audio, so a single-cast scene casts DIRECTLY from the
    portrait without needing a body sheet (Ref2VA is the whole point of
    h3_native; the keyframe path would just re-fuse the face).

    The explicit ``minimax_h3_ref2va`` backend lowers the bar to >= 1
    reference and bypasses keyframes on portraits alone; any other backend
    never routes here. The cast is capped at :data:`REF2VA_MAX_REFS`
    references (the workflow's ``ref_image_0..8`` slots): a bigger cast is
    INELIGIBLE for Ref2VA and keeps the keyframe routes. Every referenced
    portrait must be on disk (cast ``*_real.png`` first, anime reference as
    fallback via :func:`_find_character_image`): a single missing one
    returns None and the scene falls back to the keyframe routes instead of
    half-casting.

    Per-scene ``clip_route`` overrides the routing: ``"fl2va"`` and
    ``chain_last_frame`` scenes NEVER ride Ref2VA (the chained route needs
    the previous clip's real end-state as its FL2VA start keyframe; the
    explicit FL2VA route always keeps its keyframe), while
    ``clip_route="ref2va"`` forces the direct portrait route with the bar
    at >= 1 reference and WITHOUT the auto/tts body-sheet gate (the
    director's explicit override supersedes it) on any backend except
    ``"wan"``. ``clip_route="staged_ref2va"`` (Bloque A) gets the SAME
    eligibility as ``"ref2va"`` — the keyframe slot is resolved at render
    time (a missing keyframe degrades to plain ref2va with a warning), so
    eligibility stays purely about the cast portraits on disk.
    """
    # Chained hybrid + explicit route overrides: a scene that chains from
    # the previous clip's last frame (chain_last_frame) or explicitly pins
    # the FL2VA keyframe route (clip_route="fl2va") NEVER rides Ref2VA.
    if scene.chain_last_frame or scene.clip_route == "fl2va":
        return None
    explicit_ref2va = scene.clip_route in ("ref2va", "staged_ref2va")
    if video_backend == "wan":
        return None
    if not explicit_ref2va and video_backend not in ("auto", "minimax_h3_ref2va"):
        return None
    refs = list(scene.character_refs)
    h3_native_auto = video_backend == "auto" and dialogue_engine == "h3_native"
    minimum = 1 if (
        explicit_ref2va or video_backend == "minimax_h3_ref2va" or h3_native_auto
    ) else 2
    if len(refs) < minimum:
        return None
    if len(refs) > REF2VA_MAX_REFS:
        return None
    # Auto routing gate (tts): Ref2VA copies wardrobe/materials/silhouette
    # from the headless body sheet; without one, tts auto must NOT bypass
    # the keyframe route. h3_native auto already lowered the bar to
    # portraits alone above, so it skips this gate — as does an explicit
    # clip_route="ref2va" (the director's override supersedes the body-sheet
    # requirement).
    if (
        video_backend == "auto"
        and not h3_native_auto
        and not explicit_ref2va
        and _ref2va_body_sheet(project_dir, refs) is None
    ):
        return None
    paths: list[Path] = []
    for slug in refs:
        path = _find_character_image(project_dir, slug)
        if path is None:
            return None
        paths.append(path)
    return paths


def _render_one_clip_h3_ref2va(
    project_dir: Path,
    scene: Scene,
    ref_slugs: list[str],
    ref_paths: list[Path],
    character_profiles: dict[str, str],
    settings: Settings,
    client: httpx.Client,
    width: int,
    height: int,
    *,
    landscape: bool = False,
    hq: bool = False,
    duration_sec: float | None = None,
    manifest: ProjectManifest | None = None,
    dialogue_engine: str = "tts",
    language: str = "ja",
    upscale: bool | None = None,
    h3_model: str = "workflow",
    sigma_shift_video: float | None = None,
    sigma_shift_audio: float | None = None,
) -> tuple[Path, int]:
    """One MiniMax H3 Ref2VA clip: 00_refs portraits -> mp4 (no keyframe).

    Mirrors :func:`_render_one_clip_h3` but the references are the cast
    live-action portraits: each uploads into a ``ref_image_0..8`` slot
    (``<Picture N>`` in the prompt, capped at :data:`REF2VA_MAX_REFS`), so
    the render casts the characters DIRECTLY from the portraits —
    multi-character combat scenes need no keyframe and suffer no Qwen Edit
    face-fusion. Horizontal references are center-cropped to vertical for
    9:16 projects inside a temp dir (the originals are never mutated); the
    mp4 carries the NATIVE stereo audio track H3 generates with the video
    (extracted as foley by :func:`_extract_clip_foley`).

    ``clip_route="staged_ref2va"`` (Bloque A) makes the exception: the
    scene's REVIEWED keyframe uploads FIRST as ``<Picture 1>`` (composition/
    pose staging anchor), every cast portrait shifts one slot right, and the
    prompt locks the animation to the keyframe's framing. A missing keyframe
    degrades to plain ref2va with a warning.

    An optional set of headless body sheets (``00_refs/<slug>_body.*``)
    rides along AFTER the cast portraits while the 9-reference budget
    allows: the prompt copies their wardrobe/materials/silhouette and
    forbids their heads (see :func:`_ref2va_body_sheets`). ``duration_sec``
    overrides the narration-exact length from
    :func:`_effective_clip_duration`. ``upscale`` decouples the workflow's
    native latent upscale from ``hq`` (``None`` follows ``hq``;
    ``True``/``False`` force the 1.5x/1.0x refine factor). ``sigma_shift_
    video``/``sigma_shift_audio`` inject the MiniMaxH3SigmaShift node into
    the workflow (unspecified = the workflow keeps its own schedule; see
    :func:`patch_minimax_h3_ref2va_workflow`).
    """
    base_url = settings.comfyui_url
    client_id = uuid.uuid4().hex
    seed = scene.seed
    if seed is None:
        seed = _new_seed()
        scene.seed = seed
    clip_duration = (
        duration_sec
        if duration_sec is not None
        else _effective_clip_duration(project_dir, scene, max_duration=H3_MAX_CLIP_SEC)
    )
    # Bloque A staged Ref2VA: the reviewed keyframe claims <Picture 1> and
    # anchors the composition; the cast portraits shift one slot right.
    # Fail-soft: no keyframe on disk degrades to plain ref2va (warning) —
    # the images stage is what renders it first.
    staged = scene.clip_route == "staged_ref2va"
    keyframe_path = _resolve_keyframe(project_dir, scene) if staged else None
    if staged and keyframe_path is None:
        warnings.warn(
            f"scene {scene.scene_id}: clip_route='staged_ref2va' but no "
            "keyframe on disk — falling back to plain ref2va (the first "
            "cast portrait becomes <Picture 1>). Render the images stage "
            "first to stage the composition.",
            UserWarning,
            stacklevel=2,
        )
        staged = False
    keyframe_picture = 1 if staged else None
    body_sheets = _ref2va_body_sheets(project_dir, ref_slugs)
    # Budget: keyframe slot first (staged), then portraits, then as many
    # body sheets as the 9-slot workflow allows (the environment plate may
    # still claim the last one).
    body_budget = max(
        0, REF2VA_MAX_REFS - len(ref_paths) - (1 if keyframe_picture else 0)
    )
    body_sheets = body_sheets[:body_budget]
    body_sheet_pictures = tuple(
        len(ref_paths) + (1 if keyframe_picture else 0) + index + 1
        for index in range(len(body_sheets))
    )
    with TemporaryDirectory(prefix="studio_ref2va_") as tmp_dir:
        upload_paths: list[Path] = []
        if keyframe_path is not None:
            upload_paths.append(
                _normalize_ref_aspect(
                    keyframe_path, landscape=landscape, dest_dir=Path(tmp_dir)
                )
            )
        upload_paths.extend(
            _normalize_ref_aspect(path, landscape=landscape, dest_dir=Path(tmp_dir))
            for path in ref_paths
        )
        for _, sheet_path in body_sheets:
            upload_paths.append(
                _normalize_ref_aspect(
                    sheet_path, landscape=landscape, dest_dir=Path(tmp_dir)
                )
            )
        # Ghost-cut fix: the previous shot's final frame used to ride as an
        # extra <Picture N> slot, but Ref2VA re-animates the cast portraits
        # from scratch — feeding it the previous frame made the model
        # reproduce the previous shot's pose and composition (the "ghost
        # cut"). Continuity now stays TEXT-ONLY (the per-character damage
        # clause in :func:`_ref2va_clip_prompt`); the remaining slot budget
        # goes to the environment plate, which anchors location without
        # re-staging the previous shot. ``use_env_plate=False`` is the
        # production escape hatch for leaky 2D / static-VFX plates: no
        # upload, no mechanical environment anchor, slot freed for refs.
        env_picture: int | None = None
        if (
            manifest is not None
            and scene.location_id
            and scene.use_env_plate
            and len(upload_paths) < REF2VA_MAX_REFS
        ):
            env_plate = _find_environment_image(project_dir, scene.location_id)
            if env_plate is not None:
                env_picture = len(upload_paths) + 1
                upload_paths.append(env_plate)
        prompt = _ref2va_clip_prompt(
            scene,
            ref_slugs,
            character_profiles,
            body_sheet_pictures=body_sheet_pictures,
            env_picture=env_picture,
            keyframe_picture=keyframe_picture,
            dialogue_engine=dialogue_engine,
            language=language,
        )
        uploaded_refs = [upload_image(client, base_url, path) for path in upload_paths]
        # Per-scene preset override: a scene pinned to a Ref2VA checkpoint
        # preset wins over the run-wide h3_model; "auto" (the Scene
        # default) inherits the run-wide choice.
        scene_h3_model = scene.h3_model if scene.h3_model != "auto" else h3_model
        workflow = patch_minimax_h3_ref2va_workflow(
            load_workflow(MINIMAX_H3_REF2VA_WORKFLOW),
            ref_images=uploaded_refs,
            prompt=prompt,
            width=width,
            height=height,
            duration_sec=clip_duration,
            seed=seed,
            hq=hq,
            upscale=upscale,
            h3_model=scene_h3_model,
            sigma_shift_video=sigma_shift_video,
            sigma_shift_audio=sigma_shift_audio,
        )
        prompt_id = queue_prompt(client, base_url, workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            raise RuntimeError(
                "ComfyUI returned no output for the MiniMax H3 Ref2VA prompt"
            )
        dest = project_dir / "02_clips" / scene_asset_filename(scene.scene_id, "mp4")
        return download_view(client, base_url, items[0], dest), seed


def _resolve_clip_size(
    manifest: ProjectManifest,
    width: int | None,
    height: int | None,
    hq: bool,
) -> tuple[int, int]:
    """Resolve the Wan clip size: explicit values win, else aspect + hq defaults.

    9:16 stays 576x1024 (fast) / 720x1280 (HQ); 16:9 transposes the pair
    (1024x576 / 1280x720).
    """
    landscape = manifest.aspect_ratio == "16:9"
    if hq:
        default_width, default_height = WAN_HQ_WIDTH, WAN_HQ_HEIGHT
    else:
        default_width, default_height = WAN_WIDTH, WAN_HEIGHT
    if landscape:
        default_width, default_height = default_height, default_width
    return width or default_width, height or default_height


def _resolve_h3_clip_size(
    manifest: ProjectManifest,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    """Resolve the MiniMax H3 clip size: explicit values win (rounded to the
    nearest multiple of 32, floored at 64), else the H3 native defaults —
    480x864 (~0.41 MP) for 9:16, transposed 864x480 for 16:9.

    H3 requires sizes that are EXACT multiples of 32 (any other size crashes
    the backend), so even explicit CLI values are normalized here. The base
    size is hq-independent: the HQ route scales it through the workflow's
    native latent upscale (factor 1.5 -> ~704x1280).
    """
    if manifest.aspect_ratio == "16:9":
        default_width, default_height = H3_HEIGHT, H3_WIDTH
    else:
        default_width, default_height = H3_WIDTH, H3_HEIGHT
    resolved_width = width if width is not None else default_width
    resolved_height = height if height is not None else default_height
    return (
        max(64, round(resolved_width / 32) * 32),
        max(64, round(resolved_height / 32) * 32),
    )


def render_h3_script(
    script: str,
    ref_paths: list[Path],
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    duration_sec: float = 10.0,
    aspect: str = "16:9",
    hq: bool = False,
    fl2va: bool = False,
    upscale: bool | None = None,
    h3_model: str = "workflow",
    dest: Path,
) -> tuple[Path, int]:
    """One-off MiniMax H3 render from an OFFICIAL H3-Context-IR script.

    Standalone test harness for the ``h3_native`` dialogue engine: no project,
    no manifest — the script text (``integrated_multimodal_description`` /
    ``overall_soundscape`` / ``non_diegetic_music`` with ``<d>[...]</d>``
    dialogue tags) is sent VERBATIM as the workflow prompt, and the rendered
    mp4 carries the native stereo audio + lip-sync H3 bakes in the same pass.

    Routing mirrors :func:`render_clips`:

    - default (Ref2VA, ``minimax_h3_ref2va_api.json``): 1-9 reference images
      uploaded into the ``ref_image_0..8`` slots — direct portrait/plate
      animation, keyframe-free.
    - ``fl2va=True`` (``minimax_h3_fl2va_api.json``): the FIRST reference is
      the keyframe; an optional SECOND one rides as ``last_frame``
      (Auto-FLF2V interpolation).

    Returns ``(dest, seed)``. The caller owns the VRAM handshake and the
    client lifecycle (see the ``studio h3-test`` CLI command).
    """
    if not script.strip():
        raise ValueError("the H3-Context-IR script is empty")
    settings = settings or get_settings()
    owns_client = client is None
    client = client or default_client()
    base_url = settings.comfyui_url
    seed = _new_seed()
    try:
        if aspect not in ("9:16", "16:9"):
            raise ValueError(f"aspect must be '9:16' or '16:9', got {aspect!r}")
        width, height = (
            (H3_HEIGHT, H3_WIDTH) if aspect == "16:9" else (H3_WIDTH, H3_HEIGHT)
        )
        duration = max(4.0, min(float(duration_sec), H3_MAX_CLIP_SEC))
        if fl2va:
            if not (1 <= len(ref_paths) <= 2):
                raise ValueError(
                    "the FL2VA route needs 1-2 images (keyframe + optional "
                    f"end frame), got {len(ref_paths)}"
                )
            if minimax_h3_workflow_path() is None:
                raise RuntimeError(
                    "workflows/minimax_h3_fl2va_api.json is not installed"
                )
            uploaded = [upload_image(client, base_url, path) for path in ref_paths]
            workflow = patch_minimax_h3_workflow(
                load_workflow(MINIMAX_H3_WORKFLOW),
                image=uploaded[0],
                motion_prompt=script,
                width=width,
                height=height,
                duration_sec=duration,
                seed=seed,
                hq=hq,
                end_image=uploaded[1] if len(uploaded) > 1 else None,
                upscale=upscale,
            )
        else:
            if not (1 <= len(ref_paths) <= REF2VA_MAX_REFS):
                raise ValueError(
                    f"Ref2VA needs 1-{REF2VA_MAX_REFS} reference images, "
                    f"got {len(ref_paths)}"
                )
            if minimax_h3_ref2va_workflow_path() is None:
                raise RuntimeError(
                    "workflows/minimax_h3_ref2va_api.json is not installed"
                )
            uploaded = [upload_image(client, base_url, path) for path in ref_paths]
            workflow = patch_minimax_h3_ref2va_workflow(
                load_workflow(MINIMAX_H3_REF2VA_WORKFLOW),
                ref_images=uploaded,
                prompt=script,
                width=width,
                height=height,
                duration_sec=duration,
                seed=seed,
                hq=hq,
                upscale=upscale,
                h3_model=h3_model,
            )
        client_id = uuid.uuid4().hex
        prompt_id = queue_prompt(client, base_url, workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            raise RuntimeError("ComfyUI returned no output for the MiniMax H3 prompt")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return download_view(client, base_url, items[0], dest), seed
    finally:
        if owns_client:
            client.close()


# ---------------------------------------------------------------------------
# MiniMax H3 Continuum EZ — one long continuous reel (timeline_json schema 1)
# ---------------------------------------------------------------------------

#: Matches both ``<Picture N>`` (angle-bracketed, what the Director writes)
#: and bare ``Picture N`` in a prompt, so either form can be rewritten to
#: the timeline ``@R<slot>`` token space. ``Pictures``/``picture book`` style
#: words never match (the regex demands whitespace + digits).
_CONTINUUM_PICTURE_RE = re.compile(r"<?Picture\s+(\d+)>?", re.IGNORECASE)


def _continuum_rewrite_pictures(text: str, slot_map: dict[int, int]) -> str:
    """Rewrite ``<Picture N>`` tokens to the timeline ``@R<slot>`` tokens.

    ``slot_map`` maps the 1-based reference position (Ref2VA upload order:
    cast portraits, then body sheets, then the environment plate) to the
    allocated timeline reference slot (1..9). The node recompiles every
    ``@R<slot>`` per shot into the shot-local ``<Picture K>`` the model
    reads; positions without an allocated slot stay verbatim.
    """

    def repl(match: re.Match[str]) -> str:
        slot = slot_map.get(int(match.group(1)))
        return f"@R{slot}" if slot is not None else match.group(0)

    return _CONTINUUM_PICTURE_RE.sub(repl, text)


def _continuum_body_clause(slots: list[int]) -> str:
    """The headless body-sheet clause in ``@R`` space (1 or many sheets)."""
    refs_text = (
        f"@R{slots[0]}"
        if len(slots) == 1
        else " and ".join(f"@R{slot}" for slot in slots)
    )
    if len(slots) == 1:
        return (
            f"The reference {refs_text} is a HEADLESS full-body costume "
            "sheet: copy its wardrobe, materials and silhouette exactly; "
            "never use the sheet's head or face."
        )
    return (
        f"The references {refs_text} are HEADLESS full-body costume sheets: "
        "copy their wardrobe, materials and silhouettes exactly; never use "
        "the sheets' heads or faces."
    )


def _continuum_env_clause(slot: int) -> str:
    """The environment anchor-plate clause in ``@R`` space."""
    return (
        f"Match the exact location, sky, lighting, ground and color palette "
        f"from @R{slot} (empty environment anchor plate)."
    )


def _continuum_scene_refs(
    project_dir: Path, scene: Scene
) -> tuple[list[Path], list[tuple[str, Path]], Path | None, Path | None]:
    """One scene's continuum references: (portraits, body sheets, env, end image).

    Portraits are the cast live-action portraits ONLY — ``00_refs/<slug>_real.*``
    with NO anime fallback (the continuum reel casts the whole episode from
    the live-action portraits): a scene whose ``character_refs`` include a
    slug without a portrait on disk is a hard error naming the slug. Body
    sheets and the environment plate are optional (skipped when absent); the
    end image rides only when ``scene.end_image_path`` exists on disk
    (:func:`_resolve_end_image`).
    """
    refs_dir = project_dir / "00_refs"
    portraits: list[Path] = []
    missing: list[str] = []
    for slug in scene.character_refs:
        found = None
        for suffix in (".png", ".jpg"):
            candidate = refs_dir / f"{slug}_real{suffix}"
            if candidate.is_file():
                found = candidate
                break
        if found is None:
            missing.append(slug)
        else:
            portraits.append(found)
    if missing:
        raise ValueError(
            f"scene {scene.scene_id} is missing the cast portrait(s) for "
            f"{', '.join(missing)} — studio continuum casts from "
            "00_refs/<slug>_real.* only (run `studio cast` first)"
        )
    body_sheets = _ref2va_body_sheets(project_dir, list(scene.character_refs))
    env_plate = _find_environment_image(project_dir, scene.location_id)
    return portraits, body_sheets, env_plate, _resolve_end_image(project_dir, scene)


def _continuum_shot_prompt(
    scene: Scene,
    ref_slugs: list[str],
    character_profiles: dict[str, str] | None,
    *,
    slot_map: dict[int, int],
    portrait_slots: list[int],
    body_slots: list[int],
    env_slot: int | None,
    dialogue_engine: str,
    language: str,
) -> str:
    """One continuum shot's prompt, in the timeline ``@R<slot>`` space.

    Mirrors :func:`_ref2va_clip_prompt`'s contract, but every reference
    token is the shot-agnostic ``@R<slot>`` (the node recompiles it per
    shot into the shot-local ``<Picture K>``):

    - a filled ``scene.h3_script`` rides through VERBATIM except the
      ``<Picture N>`` -> ``@R<slot>`` rewrite and the mechanical @R-space
      additions (body-sheet clause, environment-plate clause, continuity
      damage, screen-direction axis) for slots the script does not mention;
    - otherwise ``image_prompt`` + ``motion_prompt`` are combined, the
      ``Picture N`` tokens and the relative-scale line are rewritten, and
      the same mechanical clauses are appended;
    - ``dialogue_engine="h3_native"`` wraps the visual in the official
      H3-Context-IR shape (:func:`format_h3_official_prompt` with the
      validated vocal syntax inside); ``tts`` scenes get the ``Audio:``
      clause with its anti-dialogue/anti-music guard (continuum carries NO
      node-native dialogue array — dialogue travels only through the prompt).
    """
    script = (scene.h3_script or "").strip()
    if script:
        text = _continuum_rewrite_pictures(script, slot_map)
        additions: list[str] = []
        unmentioned_bodies = [s for s in body_slots if f"@R{s}" not in text]
        if unmentioned_bodies:
            additions.append(_continuum_body_clause(unmentioned_bodies))
        if env_slot is not None and f"@R{env_slot}" not in text:
            additions.append(_continuum_env_clause(env_slot))
        damage = scene.damage_for_refs(ref_slugs).strip()
        if damage:
            additions.append(f"Continuity damage state: {damage.rstrip('.')}.")
        if scene.screen_direction:
            additions.append(
                f"Screen direction axis: {scene.screen_direction.replace('_', ' ')}."
            )
        if additions:
            text = f"{text}\n\n{' '.join(additions)}"
        return text

    image = (scene.image_prompt or "").strip()
    motion = (scene.motion_prompt or "").strip()
    if image and motion and image != motion:
        visual = f"{image} {motion}"
    else:
        visual = image or motion
    if not visual:
        raise ValueError(
            f"scene {scene.scene_id} has neither motion_prompt nor image_prompt "
            "— the continuum reel needs a visual direction to animate"
        )
    visual = _continuum_rewrite_pictures(visual, slot_map)
    scale_note = _ref2va_scale_note(ref_slugs, character_profiles)
    if scale_note and "human-scale" not in visual.lower():
        # The scale note speaks in 1-based cast positions: rewrite those to
        # the allocated slots before appending (no double append when the
        # visual already states the human scale).
        visual = f"{visual} {_continuum_rewrite_pictures(scale_note, slot_map)}"
    unmentioned_bodies = [s for s in body_slots if f"@R{s}" not in visual]
    if unmentioned_bodies:
        visual = f"{visual} {_continuum_body_clause(unmentioned_bodies)}"
    damage = scene.damage_for_refs(ref_slugs).strip()
    if damage:
        visual = f"{visual} Continuity damage state: {damage.rstrip('.')}."
    if scene.screen_direction:
        visual = (
            f"{visual} Screen direction axis: "
            f"{scene.screen_direction.replace('_', ' ')}."
        )
    if env_slot is not None and f"@R{env_slot}" not in visual:
        visual = f"{visual} {_continuum_env_clause(env_slot)}"
    if dialogue_engine == "h3_native":
        return format_h3_official_prompt(
            _h3_native_description(scene, visual, language=language),
            _h3_native_soundscape(scene),
        )
    if "audio:" in visual.lower():
        return visual
    if not visual.endswith("."):
        visual += "."
    sfx = (scene.sfx_cue or "").strip()
    if sfx:
        return (
            f"{visual} Audio: {sfx.rstrip('.')},"
            " diegetic foley and ambient sound effects only,"
            " no spoken dialogue, no whispers, no voice, no vocalizations, "
            "no background music."
        )
    return (
        f"{visual} Audio: subtle realistic ambient sound effects only,"
        " no spoken dialogue, no whispers, no voice, no vocalizations, "
        "no background music."
    )


def build_continuum_timeline_json(
    project_dir: Path,
    manifest: ProjectManifest,
    uploaded_refs: dict[str, str],
    *,
    model_key: str = "fasth3",
) -> dict[str, Any]:
    """Build the schema-1 ``timeline_json`` for the project's continuum reel.

    Self-contained: every per-scene reference is resolved from disk again
    (:func:`_continuum_scene_refs`), so the builder is testable without any
    upload; ``uploaded_refs`` is just the local-path -> server-name registry
    the renderer filled. Slot allocation is three-phase first-come-first-
    served ACROSS scenes: every cast portrait first (deduplicated by file,
    more than :data:`CONTINUUM_MAX_REFS` unique portraits is an error), then
    the headless body sheets, then the environment plates — optional assets
    are skipped when the nine-slot budget runs out. End images ride as
    per-shot ``last_image`` assets (never reference slots).

    Timeline contract (verified against the node's plan.py, schema 1):
    shots ``scene-XX`` with the scene's clamped duration (2..600 s),
    ``continue`` when ``chain_last_frame`` or ``continue_from_scene`` points
    at the previous scene (the first shot is always ``cut``), ``refs`` the
    shot's allocated slots, ``resolution.source="studio"`` at
    :data:`CONTINUUM_MEGAPIXELS` MP and the manifest aspect, ``output_mode``
    ``"Long video"``, automatic 7.5 s chunking. The node's hard limits
    (1-16 shots, 3600 s total, same frame math) are pre-checked here so the
    reel fails before any upload or GPU work.
    """
    if model_key not in CONTINUUM_MODELS:
        raise ValueError(
            f"unknown continuum model {model_key!r} — choose from "
            f"{', '.join(sorted(CONTINUUM_MODELS))}"
        )
    scenes = manifest.scenes
    if not scenes:
        raise ValueError("the manifest has no scenes — nothing to render")
    if len(scenes) > CONTINUUM_MAX_SHOTS:
        raise ValueError(
            f"the continuum timeline supports {CONTINUUM_MAX_SHOTS} shots, "
            f"the manifest has {len(scenes)}"
        )

    # Resolve every scene's references first: a missing cast portrait is a
    # hard error here, before any upload or GPU work.
    resolved = [_continuum_scene_refs(project_dir, scene) for scene in scenes]

    # Phase 1 — cast portraits: the hard budget, slots 1..N in first-seen
    # order across scenes (one asset per unique portrait FILE).
    unique_portraits: dict[str, tuple[Path, str]] = {}
    for scene, refs in zip(scenes, resolved):
        for slug, path in zip(scene.character_refs, refs[0]):
            unique_portraits.setdefault(str(path), (path, slug))
    if len(unique_portraits) > CONTINUUM_MAX_REFS:
        raise ValueError(
            f"the continuum reference registry holds {CONTINUUM_MAX_REFS} "
            f"slots; the manifest cast needs {len(unique_portraits)} unique "
            "portraits"
        )
    path_slot: dict[str, int] = {}
    slot_meta: dict[int, dict[str, str]] = {}
    for path, slug in unique_portraits.values():
        slot = len(path_slot) + 1
        path_slot[str(path)] = slot
        slot_meta[slot] = {
            "id_base": f"char_{slugify_name(slug)}",
            "path": str(path),
            "label": slug,
        }
    scene_portrait_slots = [
        [path_slot[str(path)] for path in refs[0]] for refs in resolved
    ]

    # Phase 2 — headless body sheets, then phase 3 — environment plates:
    # optional, allocated only while the nine-slot budget lasts.
    scene_body_slots: list[list[int]] = []
    for refs in resolved:
        slots: list[int] = []
        for slug, path in refs[1]:
            key = str(path)
            slot = path_slot.get(key)
            if slot is None:
                if len(path_slot) >= CONTINUUM_MAX_REFS:
                    break
                slot = len(path_slot) + 1
                path_slot[key] = slot
                slot_meta[slot] = {
                    "id_base": f"body_{slugify_name(slug)}",
                    "path": key,
                    "label": slug,
                }
            slots.append(slot)
        scene_body_slots.append(slots)
    scene_env_slots: list[int | None] = []
    for scene, refs in zip(scenes, resolved):
        env_plate = refs[2]
        slot: int | None = None
        if env_plate is not None:
            key = str(env_plate)
            existing = path_slot.get(key)
            if existing is not None:
                slot = existing
            elif len(path_slot) < CONTINUUM_MAX_REFS:
                slot = len(path_slot) + 1
                path_slot[key] = slot
                location = scene.location_id or env_plate.stem.removeprefix("env_")
                slot_meta[slot] = {
                    "id_base": f"env_{slugify_name(location)}",
                    "path": key,
                    "label": location,
                }
        scene_env_slots.append(slot)

    # Asset registry: one image asset per unique reference file, in slot
    # order; the nine registry slots map slot -> asset id (plan.py: one
    # image cannot occupy two slots, and every selected slot must hold one).
    assets: list[dict[str, Any]] = []
    reference_slots: list[str | None] = [None] * CONTINUUM_MAX_REFS
    used_ids: set[str] = set()

    def _asset_name(path_key: str) -> str:
        name = uploaded_refs.get(path_key)
        if name is None:
            raise ValueError(f"reference {path_key} was not uploaded to ComfyUI")
        return name

    def _unique_asset_id(base: str) -> str:
        candidate = base
        suffix = 2
        while candidate in used_ids:
            candidate = f"{base}-{suffix}"
            suffix += 1
        used_ids.add(candidate)
        return candidate

    for slot in sorted(slot_meta):
        meta = slot_meta[slot]
        assets.append(
            {
                "id": _unique_asset_id(meta["id_base"]),
                "kind": "image",
                "file": {
                    "name": _asset_name(meta["path"]),
                    "subfolder": "",
                    "type": "input",
                },
                "label": meta["label"],
            }
        )
        reference_slots[slot - 1] = assets[-1]["id"]

    # End images: per-shot last_image assets (only when the file exists AND
    # the renderer uploaded it); they never consume a reference slot.
    scene_end_ids: list[str | None] = []
    for scene, refs in zip(scenes, resolved):
        end_image = refs[3]
        end_id: str | None = None
        if end_image is not None:
            name = uploaded_refs.get(str(end_image))
            if name is not None:
                end_id = _unique_asset_id(f"end_{scene.scene_id:02d}")
                assets.append(
                    {
                        "id": end_id,
                        "kind": "image",
                        "file": {"name": name, "subfolder": "", "type": "input"},
                        "label": f"scene {scene.scene_id} end frame",
                    }
                )
        scene_end_ids.append(end_id)

    shots: list[dict[str, Any]] = []
    for index, (scene, refs) in enumerate(zip(scenes, resolved)):
        ref_slugs = list(scene.character_refs)
        portrait_slots = scene_portrait_slots[index]
        body_slots = scene_body_slots[index]
        env_slot = scene_env_slots[index]

        # 1-based reference position (Ref2VA upload order) -> allocated slot.
        slot_map: dict[int, int] = {
            position: slot
            for position, slot in enumerate(portrait_slots, start=1)
        }
        for offset, slot in enumerate(body_slots):
            slot_map[len(ref_slugs) + offset + 1] = slot
        if env_slot is not None:
            slot_map[len(ref_slugs) + len(body_slots) + 1] = env_slot

        prompt = _continuum_shot_prompt(
            scene,
            ref_slugs,
            manifest.character_profiles,
            slot_map=slot_map,
            portrait_slots=portrait_slots,
            body_slots=body_slots,
            env_slot=env_slot,
            dialogue_engine=manifest.dialogue_engine,
            language=manifest.language,
        )

        continue_next = scene.chain_last_frame or (
            scene.continue_from_scene is not None
            and scene.continue_from_scene == scene.scene_id - 1
        )
        transition = "continue" if continue_next else "cut"
        if index == 0:
            transition = "cut"
        seconds = min(
            CONTINUUM_MAX_SHOT_SECONDS,
            max(CONTINUUM_MIN_SHOT_SECONDS, float(scene.duration_sec)),
        )
        scene_refs = sorted(
            [*portrait_slots, *body_slots, *([env_slot] if env_slot else [])]
        )
        shot: dict[str, Any] = {
            "id": f"scene-{scene.scene_id:02d}",
            "label": f"Scene {scene.scene_id}",
            "seconds": seconds,
            "transition": transition,
            "prompt": prompt,
            "prompt_mode": "append",
            "refs": scene_refs if scene_refs else None,
            "first_image": None,
        }
        if scene_end_ids[index] is not None:
            shot["last_image"] = scene_end_ids[index]
        shots.append(shot)

    # Pre-check the node's hard limits with the SAME frame math
    # (plan.shot_geometry at 24 fps) so an over-long reel fails here —
    # before any upload or GPU work — instead of inside the ComfyUI run.
    total_frames = 0
    for index, shot in enumerate(shots):
        requested = round(float(shot["seconds"]) * CONTINUUM_FPS)
        if index == 0 or shot["transition"] == "cut":
            total_frames += requested + (5 - requested) % 17
        else:
            total_frames += max(17, ((requested + 8) // 17) * 17)
    if total_frames / CONTINUUM_FPS > CONTINUUM_MAX_TIMELINE_SECONDS:
        raise ValueError(
            f"the continuum timeline would render "
            f"{total_frames / CONTINUUM_FPS:.1f}s — the node's limit is "
            f"{CONTINUUM_MAX_TIMELINE_SECONDS:.0f}s"
        )

    return {
        "schema": 1,
        "assets": assets,
        "reference_slots": reference_slots,
        "global_refs": [],
        "first_image": None,
        "global_prompt": "",
        "shots": shots,
        "audio": [],
        "chunking": {"enabled": True, "seconds": CONTINUUM_CHUNK_SECONDS},
        "resolution": {
            "source": "studio",
            "aspect": manifest.aspect_ratio,
            "megapixels": CONTINUUM_MEGAPIXELS,
        },
        "output_mode": "Long video",
        "prompt_source": "studio",
    }


def patch_continuum_workflow(
    workflow: dict[str, Any],
    *,
    model: str,
    seed: int,
    timeline: dict[str, Any],
) -> dict[str, Any]:
    """Patch the Continuum EZ workflow for one ``model``/``seed``/``timeline``.

    The JSON ships with the fasth3 defaults; this patcher rewrites exactly
    three things (deepcopy-only, structural ``class_type`` discovery — the
    node ids never matter):

    - ``UNETLoader.unet_name`` <- :data:`CONTINUUM_MODELS`[``model``];
    - ``H3ContinuumEZEngine.seed`` <- ``seed``;
    - ``H3ContinuumEZTimeline.timeline_json`` <- the serialized timeline.

    The attention selection follows the model: fasth3 rides ``vsa``
    (``selection.keep_percent`` 10, full range, no dense blocks), prism
    rides ``sol-attn`` (``selection.tau`` 1.3, start 0.1, dense blocks
    "0,1"). Switching selection REMOVES the other option's dot-keys, so the
    API-format prompt never carries stale option parameters. The Engine's
    width/height/aspect widgets stay untouched: the timeline pins
    ``resolution.source="studio"``, which the engine overrides at runtime.
    """
    if model not in CONTINUUM_MODELS:
        raise ValueError(
            f"unknown continuum model {model!r} — choose from "
            f"{', '.join(sorted(CONTINUUM_MODELS))}"
        )
    patched = copy.deepcopy(workflow)
    unet_id = _require_single(patched, "UNETLoader")
    patched[unet_id]["inputs"]["unet_name"] = CONTINUUM_MODELS[model]
    engine_id = _require_single(patched, "H3ContinuumEZEngine")
    patched[engine_id]["inputs"]["seed"] = seed
    timeline_id = _require_single(patched, "H3ContinuumEZTimeline")
    patched[timeline_id]["inputs"]["timeline_json"] = json.dumps(
        timeline, ensure_ascii=False
    )
    bsa_id = _require_single(patched, "BlockSparseAttention")
    bsa_inputs = patched[bsa_id]["inputs"]
    if model == "prism":
        bsa_inputs["selection"] = "sol-attn"
        bsa_inputs["selection.tau"] = 1.3
        bsa_inputs["start_percent"] = 0.1
        bsa_inputs["end_percent"] = 1.0
        bsa_inputs["dense_blocks"] = "0,1"
        bsa_inputs.pop("selection.keep_percent", None)
    else:
        bsa_inputs["selection"] = "vsa"
        bsa_inputs["selection.keep_percent"] = 10.0
        bsa_inputs["start_percent"] = 0.0
        bsa_inputs["end_percent"] = 1.0
        bsa_inputs["dense_blocks"] = ""
        bsa_inputs.pop("selection.tau", None)
    return patched


def _unwrap_continuum_ui(value: Any) -> Any:
    """Unwrap the one-element list ComfyUI wraps every UI value in."""
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _write_continuum_report(
    entry: dict[str, Any], workflow: dict[str, Any], dest_dir: Path
) -> None:
    """Best-effort ``continuum_report.txt`` from the run's /history entry.

    The Timeline node's UI carries the compiled per-shot prompts, the shot
    geometry and the assistant warnings; the Engine node's UI carries the
    final video preview info. The Engine's ``report`` string itself never
    reaches /history, so a missing UI payload skips the report silently —
    the reel is the deliverable, the report is a bonus.
    """
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return
    timeline_ids = find_nodes_by_class(workflow, "H3ContinuumEZTimeline")
    engine_ids = find_nodes_by_class(workflow, "H3ContinuumEZEngine")
    timeline_ui = (outputs.get(timeline_ids[0]) if timeline_ids else None) or {}
    engine_ui = (outputs.get(engine_ids[0]) if engine_ids else None) or {}
    if not isinstance(timeline_ui, dict) or not timeline_ui:
        return
    lines: list[str] = ["H3 Continuum EZ run report", "=" * 28, ""]
    prompts = _unwrap_continuum_ui(timeline_ui.get("h3ez_prompts"))
    geometry = _unwrap_continuum_ui(timeline_ui.get("h3ez_geometry"))
    warnings = _unwrap_continuum_ui(timeline_ui.get("h3ez_assist_warnings"))
    if isinstance(prompts, list):
        for index, row in enumerate(prompts, start=1):
            if not isinstance(row, dict):
                continue
            lines.append(f"--- shot {row.get('id', index)} ---")
            lines.append(str(row.get("prompt", "")))
            lines.append("")
    if isinstance(geometry, list):
        lines.append("Geometry:")
        for row in geometry:
            if isinstance(row, dict):
                lines.append(
                    f"  {row.get('id', '?')}: {row.get('frames', '?')} frames"
                    f" ({float(row.get('seconds', 0.0)):.3f}s)"
                )
        lines.append("")
    if warnings:
        lines.append(f"Assistant warnings: {warnings}")
        lines.append("")
    video = _unwrap_continuum_ui(engine_ui.get("h3ez_video"))
    if isinstance(video, dict) and video.get("filename"):
        subfolder = str(video.get("subfolder", ""))
        prefix = f"{subfolder}/" if subfolder else ""
        lines.append(f"Video: {prefix}{video['filename']}")
    (dest_dir / "continuum_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def render_continuum_reel(
    project_dir: Path,
    manifest: ProjectManifest,
    settings: Settings,
    client: httpx.Client,
    *,
    model: str = "fasth3",
    seed: int | None = None,
    out_path: Path | None = None,
) -> Path:
    """Render ONE long continuous reel for the project via the continuum node.

    The whole manifest becomes a single timeline: every scene is one shot,
    cast portraits/body sheets/environment plates share the nine-slot
    reference registry, and the H3 Continuum EZ engine renders the episode
    as one long streaming video with native stereo audio. Returns the path
    of the downloaded mp4 (``05_output/continuum.mp4`` unless ``out_path``).

    The caller owns the VRAM handshake and the client lifecycle (see the
    ``studio continuum`` CLI command). A missing cast portrait is a hard
    error; end images upload as-is (frame content, never aspect-cropped);
    a best-effort ``continuum_report.txt`` lands next to the reel when the
    history entry carries the node UI payloads.
    """
    if model not in CONTINUUM_MODELS:
        raise ValueError(
            f"unknown continuum model {model!r} — choose from "
            f"{', '.join(sorted(CONTINUUM_MODELS))}"
        )
    if continuum_workflow_path() is None:
        raise RuntimeError(f"workflows/{CONTINUUM_WORKFLOW} is not installed")
    base_url = settings.comfyui_url
    resolved_seed = _new_seed() if seed is None else seed
    landscape = manifest.aspect_ratio == "16:9"

    # Resolve + upload every reference once (the three-phase slot budget is
    # claimed by the builder, which re-resolves the same paths); the
    # registry maps local path -> server upload name.
    with TemporaryDirectory(prefix="studio_continuum_") as tmp_dir:
        upload_targets: dict[str, Path] = {}
        for scene in manifest.scenes:
            portraits, body_sheets, env_plate, end_image = _continuum_scene_refs(
                project_dir, scene
            )
            optional = [path for _, path in body_sheets]
            if env_plate is not None:
                optional.append(env_plate)
            for path in [*portraits, *optional]:
                key = str(path)
                if key not in upload_targets:
                    upload_targets[key] = _normalize_ref_aspect(
                        path, landscape=landscape, dest_dir=Path(tmp_dir)
                    )
            if end_image is not None:
                # Frame content, not a casting reference: upload as-is.
                upload_targets.setdefault(str(end_image), end_image)
        uploaded_refs = {
            key: upload_image(client, base_url, path)
            for key, path in upload_targets.items()
        }
        timeline = build_continuum_timeline_json(
            project_dir, manifest, uploaded_refs, model_key=model
        )

    workflow = patch_continuum_workflow(
        load_workflow(CONTINUUM_WORKFLOW), model=model, seed=resolved_seed, timeline=timeline
    )
    client_id = uuid.uuid4().hex
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(
        client,
        base_url,
        prompt_id,
        client_id=client_id,
        timeout=CONTINUUM_RENDER_TIMEOUT,
    )
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the continuum prompt")
    dest = out_path if out_path is not None else project_dir / "05_output" / "continuum.mp4"
    result = download_view(client, base_url, items[0], dest)
    with suppress(OSError):
        _write_continuum_report(entry, workflow, result.parent)
    return result


def render_clips(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    scene: int | None = None,
    force: bool = False,
    width: int | None = None,
    height: int | None = None,
    hq: bool = False,
    upscale: bool | None = None,
    use_vace: bool = False,
    video_backend: str = "auto",
    candidates: int = 1,
    candidates_scope: str = "bookends",
    h3_model: str = "workflow",
    sigma_shift_video: float | None = None,
    sigma_shift_audio: float | None = None,
) -> list[SceneRenderResult]:
    """Render Wan 2.2 I2V clips for scenes that already have a keyframe.

    Scenes without ``clip_status`` in ``("pending", "needs_redo")`` are skipped
    unless ``force``; ``scene=N`` processes exactly that scene. Scenes without a
    keyframe on disk are skipped with a ``no keyframe`` detail. ``width``/
    ``height`` default to the manifest's aspect ratio (576x1024 or 1024x576;
    720x1280 or 1280x720 with ``hq=True``). ``manifest.json`` is persisted
    immediately after each clip.

    Video backend (``video_backend``): ``"auto"`` (default) renders through
    MiniMax H3 — hybrid per-scene routing when ``minimax_h3_ref2va_api.json``
    is installed: scenes with >= 2 ``character_refs`` whose cast portraits are
    ALL on disk animate the ``00_refs`` portraits DIRECTLY through Ref2VA (no
    keyframe, no Qwen Edit face-fusion), everything else keeps the FL2VA
    keyframe route (``minimax_h3_fl2va_api.json``). H3 generates the clip's
    NATIVE stereo audio track (extracted into the foley slot, replacing the
    MMAudio pass) and supports I2V, Auto-FLF2V (``last_frame``), ``--hq``
    and ``upscale`` (decouples the native latent upscale from ``hq``:
    ``None`` follows ``hq``, ``True``/``False`` force the 1.5x/1.0x refine
    factor);
    ``"wan"`` pins the Wan 2.2 routes; ``"minimax_h3"`` forces the FL2VA
    keyframe route; ``"minimax_h3_ref2va"`` forces direct portrait animation
    (>= 1 reference, keyframe-free). An explicit H3 backend without its JSON
    warns and falls back to the other routes. While an H3 route is active the
    Wan VACE/FLF2V routes are disabled.

    Ref2VA checkpoint preset (``h3_model``): ``"workflow"`` (default) renders
    whatever ``minimax_h3_ref2va_api.json`` carries; ``"prism"``/``"nvfp4"``/
    ``"singularity"`` (:data:`REF2VA_MODELS`) pin the UNet plus its validated
    sampler/scheduler/steps, so the render no longer depends on the disk
    state. A scene whose ``Scene.h3_model`` is not ``"auto"`` overrides the
    run-wide choice for that scene only.

    Wan 2.2 I2V (keyframe -> clip via ``wan22_i2v_api.json``) is the safe
    DEFAULT route everywhere, ``v2v_mode`` projects included: the VACE depth
    preprocessor can misread burned-in subtitles and 2D cel art as 3D bumps,
    deforming faces and baking garbage text into the clip.

    Bloque 7 opt-in: ``use_vace=True`` in ``v2v_mode`` manifests (with the VACE
    workflow installed) renders scenes whose ``source_clip_path`` segment is on
    disk through Wan VACE over the source segment at the VACE sizes
    (544x960 / 720x1280; 16:9 transposes); scenes without a segment keep the
    I2V route.

    First-Last-Frame route: a scene whose ``end_image_path`` is set AND on disk
    (with ``wan22_flf2v_api.json`` installed) animates from the start keyframe
    to the end keyframe through ``WanFirstLastFrameToVideo`` instead of drifting
    freely; this route only applies when the VACE route is not active.

    Best-of-N (``candidates``): ``1`` (default) is the historical single-take
    behavior. ``>1`` renders that many INDEPENDENT takes (fresh seeds) for the
    HOOK (first) and CLIMAX (last) scenes — or every scene when the manifest
    has <= 4 scenes, or exactly scene ``N`` when ``scene=N`` is given —
    parking them in ``02_clips/candidates/`` with a per-scene seed manifest
    (``scene_XX_meta.json``) and promoting candidate 1 as the active clip;
    ``02_clips/review_candidates.html`` is written at the end so the operator
    can swap the winner with ``studio pick``. ``candidates_scope="all"``
    overrides the bookends heuristic: EVERY selected scene renders the N
    takes (N x full-episode GPU budget).
    """
    settings = settings or get_settings()
    if video_backend not in ("auto", "wan", "minimax_h3", "minimax_h3_ref2va"):
        raise ValueError(
            f"unknown video_backend {video_backend!r}: "
            "expected 'auto', 'wan', 'minimax_h3' or 'minimax_h3_ref2va'"
        )
    if candidates < 1:
        raise ValueError(f"candidates must be >= 1 (got {candidates})")
    if candidates > 5:
        raise ValueError(f"candidates must be <= 5 (got {candidates})")
    if h3_model not in ("workflow", *REF2VA_MODELS):
        raise ValueError(
            f"unknown h3_model {h3_model!r}: expected 'workflow', "
            f"'prism', 'nvfp4' or 'singularity'"
        )
    if candidates_scope not in ("bookends", "all"):
        raise ValueError(
            f"unknown candidates_scope {candidates_scope!r}: expected "
            "'bookends' or 'all'"
        )
    # Backend resolution: "auto" prefers MiniMax H3 when its workflow JSON is
    # installed; an explicit "minimax_h3" without the JSON warns and degrades
    # to Wan instead of failing the whole render. The Bloque 7 VACE route is
    # an explicit opt-in that H3 cannot serve (it consumes the source segment,
    # which H3 never sees): when --vace is active on a v2v project with the
    # VACE workflow installed, VACE wins and H3 stays out of the way.
    h3_installed = minimax_h3_workflow_path() is not None
    if video_backend == "minimax_h3" and not h3_installed:
        warnings.warn(
            f"MiniMax H3 workflow not installed ({MINIMAX_H3_WORKFLOW}); "
            "falling back to the Wan 2.2 routes"
        )
    ref2va_installed = minimax_h3_ref2va_workflow_path() is not None
    if video_backend == "minimax_h3_ref2va" and not ref2va_installed:
        warnings.warn(
            f"MiniMax H3 Ref2VA workflow not installed "
            f"({MINIMAX_H3_REF2VA_WORKFLOW}); falling back to the other backends"
        )
    vace_route_available = (
        use_vace and manifest.v2v_mode and vace_workflow_path() is not None
    )
    route_h3 = h3_installed and video_backend != "wan" and not vace_route_available
    # Ref2VA hybrid route: same guards as FL2VA (never on Wan/VACE runs), but
    # per-scene eligibility is decided by the cast portraits on disk — see
    # _ref2va_scene_refs. Scenes that earn it animate the 00_refs portraits
    # directly (no keyframe); everything else keeps the FL2VA/keyframe routes.
    route_ref2va = (
        ref2va_installed and video_backend != "wan" and not vace_route_available
    )
    selected = {
        candidate.scene_id
        for candidate in select_scenes(
            manifest, status_field="clip_status", scene=scene, force=force
        )
    }
    # Best-of-N targets: an explicit --scene takes exactly that scene; small
    # reels (<= 4 scenes) get every scene; larger ones only the HOOK (first)
    # and CLIMAX (last) — the middles keep the single-take route below.
    # ``candidates_scope="all"`` overrides the bookends heuristic: every
    # selected scene renders the N takes.
    candidate_ids: set[int] = set()
    if candidates > 1:
        if candidates_scope == "all":
            candidate_ids = set(selected)
        elif scene is not None:
            candidate_ids = {scene}
        elif len(manifest.scenes) <= 4:
            candidate_ids = {s.scene_id for s in manifest.scenes}
        elif manifest.scenes:
            candidate_ids = {
                manifest.scenes[0].scene_id,
                manifest.scenes[-1].scene_id,
            }
    clip_width, clip_height = _resolve_clip_size(manifest, width, height, hq)
    # H3 has its own size contract: native ~0.41 MP defaults (480x864 / 864x480),
    # any explicit value normalized to a multiple of 32.
    h3_width, h3_height = _resolve_h3_clip_size(manifest, width, height)
    # Wan 2.2 I2V is the default route. Bloque 7's VACE route is an explicit
    # opt-in (CLI ``--vace``): when the manifest is in v2v_mode and the VACE
    # workflow is installed, scenes whose source segment is on disk animate
    # through Wan VACE (source segment + keyframe); everything else keeps the
    # I2V route. Scenes with an end keyframe instead take the First-Last-Frame
    # route when the VACE route is not active. The MiniMax H3 backend replaces
    # both Wan routes when active.
    route_vace = vace_route_available and not route_h3
    route_flf2v = flf2v_workflow_path() is not None and not route_h3
    vace_width, vace_height = _resolve_vace_clip_size(manifest, width, height, hq)
    owns_client = client is None
    client = client or default_client()
    results: list[SceneRenderResult] = []

    def _render_one_take(target: Scene) -> SceneRenderResult:
        """Render exactly ONE take of ``target`` through the winning route.

        Every terminal path appends its :class:`SceneRenderResult` to the
        local ``_sink`` and breaks out; the closure returns that single
        result. The dispatch below is the historical inline loop body
        verbatim, so the single-take behavior is unchanged and Best-of-N
        can re-run this closure per take with a fresh seed.
        """
        _sink: list[SceneRenderResult] = []
        keyframe = _resolve_keyframe(project_dir, target)
        segment = _resolve_source_segment(project_dir, target) if route_vace else None
        if segment is not None and keyframe is not None:
            try:
                path, seed = _render_one_vace_clip(
                    project_dir,
                    target,
                    segment,
                    keyframe,
                    settings,
                    client,
                    vace_width,
                    vace_height,
                    hq,
                )
            except _RENDER_ERRORS as exc:
                _sink.append(
                    SceneRenderResult(target.scene_id, "failed", detail=str(exc))
                )
                return _sink[-1]
            target.clip_status = "rendered"
            target.clip_path = f"02_clips/{path.name}"
            target.upscaled_clip_path = None
            persist_manifest(project_dir, manifest)
            _sink.append(
                SceneRenderResult(
                    target.scene_id, "rendered", path=path, detail=f"seed {seed} (vace)"
                )
            )
            return _sink[-1]
        if route_ref2va:
            # MiniMax H3 Ref2VA: scenes whose character portraits are ALL
            # on disk animate the cast DIRECTLY (1-3 <Picture N> slots) —
            # no keyframe required and no Qwen Edit face-fusion for
            # multi-character combat. Scenes without complete portraits
            # fall through to the keyframe routes below.
            ref_paths = _ref2va_scene_refs(
                project_dir,
                target,
                video_backend=video_backend,
                dialogue_engine=manifest.dialogue_engine,
            )
            if ref_paths is not None:
                try:
                    path, seed = _render_one_clip_h3_ref2va(
                        project_dir,
                        target,
                        list(target.character_refs),
                        ref_paths,
                        manifest.character_profiles or {},
                        settings,
                        client,
                        h3_width,
                        h3_height,
                        landscape=manifest.aspect_ratio == "16:9",
                        hq=hq,
                        upscale=upscale,
                        manifest=manifest,
                        dialogue_engine=manifest.dialogue_engine,
                        language=manifest.language,
                        h3_model=h3_model,
                        sigma_shift_video=sigma_shift_video,
                        sigma_shift_audio=sigma_shift_audio,
                    )
                except _RENDER_ERRORS as exc:
                    _sink.append(
                        SceneRenderResult(target.scene_id, "failed", detail=str(exc))
                    )
                    return _sink[-1]
                _extract_clip_foley(project_dir, target, path)
                target.clip_status = "rendered"
                target.clip_path = f"02_clips/{path.name}"
                target.upscaled_clip_path = None
                persist_manifest(project_dir, manifest)
                _sink.append(
                    SceneRenderResult(
                        target.scene_id,
                        "rendered",
                        path=path,
                        detail=f"seed {seed} (minimax h3 ref2va)",
                    )
                )
                return _sink[-1]
        chained_route = False
        if (
            route_h3
            and not manifest.v2v_mode
            and target.chain_last_frame
            and _chain_reference_valid(manifest, target)
        ):
            # Chained hybrid route: the previous clip's LAST frame is this
            # scene's FL2VA start keyframe — the chain continues from the
            # real animated end-state (pose/lighting the previous clip
            # actually landed on) instead of a fresh Qwen Edit keyframe.
            # Fail-soft: no readable previous clip falls back to the
            # scene keyframe (warning) or skips when there is none.
            chained_keyframe = _resolve_chained_keyframe(
                project_dir, manifest, target
            )
            if chained_keyframe is not None:
                keyframe = chained_keyframe
                target.image_path = f"01_images/{chained_keyframe.name}"
                chained_route = True
            elif keyframe is None:
                _sink.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail="missing previous clip for chain_last_frame",
                    )
                )
                return _sink[-1]
            else:
                warnings.warn(
                    f"scene {target.scene_id}: chain_last_frame could not "
                    "read the previous clip's last frame — falling back to "
                    "the scene keyframe"
                )
        if keyframe is None:
            _sink.append(
                SceneRenderResult(
                    target.scene_id,
                    "skipped",
                    detail="no keyframe on disk — render images first",
                )
            )
            return _sink[-1]
        if route_h3:
            # MiniMax H3 FL2VA: the keyframe (plus any on-disk end frame as
            # last_frame — Auto-FLF2V) drives the two-pass cascade; the mp4
            # carries the NATIVE stereo audio track that becomes the scene's
            # foley bed (MMAudio is not needed for H3 clips).
            end_image = _resolve_end_image(project_dir, target)
            try:
                path, seed = _render_one_clip_h3(
                    project_dir,
                    target,
                    keyframe,
                    end_image,
                    settings,
                    client,
                    h3_width,
                    h3_height,
                    hq,
                    dialogue_engine=manifest.dialogue_engine,
                    language=manifest.language,
                    upscale=upscale,
                )
            except _RENDER_ERRORS as exc:
                _sink.append(
                    SceneRenderResult(target.scene_id, "failed", detail=str(exc))
                )
                return _sink[-1]
            _extract_clip_foley(project_dir, target, path)
            target.clip_status = "rendered"
            target.clip_path = f"02_clips/{path.name}"
            target.upscaled_clip_path = None
            persist_manifest(project_dir, manifest)
            _sink.append(
                SceneRenderResult(
                    target.scene_id,
                    "rendered",
                    path=path,
                    detail=(
                        f"seed {seed} (minimax h3 fl2va chained)"
                        if chained_route
                        else f"seed {seed} (minimax h3)"
                    ),
                )
            )
            return _sink[-1]
        # First-Last-Frame route: an end keyframe on disk (and the FLF2V
        # workflow installed) interpolates start -> end; otherwise plain
        # Wan 2.2 I2V drifts freely from the start keyframe.
        end_image = _resolve_end_image(project_dir, target) if route_flf2v else None
        route_detail = ""
        try:
            if end_image is not None:
                path, seed = _render_one_clip_flf2v(
                    project_dir,
                    target,
                    keyframe,
                    end_image,
                    settings,
                    client,
                    clip_width,
                    clip_height,
                    hq,
                )
                route_detail = " (flf2v)"
            else:
                path, seed = _render_one_clip(
                    project_dir,
                    target,
                    keyframe,
                    settings,
                    client,
                    clip_width,
                    clip_height,
                    hq,
                )
        except _RENDER_ERRORS as exc:
            _sink.append(SceneRenderResult(target.scene_id, "failed", detail=str(exc)))
            return _sink[-1]
        target.clip_status = "rendered"
        target.clip_path = f"02_clips/{path.name}"
        target.upscaled_clip_path = None
        persist_manifest(project_dir, manifest)
        _sink.append(
            SceneRenderResult(
                target.scene_id, "rendered", path=path, detail=f"seed {seed}{route_detail}"
            )
        )
        return _sink[-1]

    generated_any = False
    try:
        for target in manifest.scenes:
            if scene is not None and target.scene_id != scene:
                continue
            if target.scene_id not in selected:
                results.append(
                    SceneRenderResult(
                        target.scene_id, "skipped", detail="clip already rendered"
                    )
                )
                continue
            takes = candidates if target.scene_id in candidate_ids else 1
            if takes <= 1:
                results.append(_render_one_take(target))
                continue
            cand_dir = project_dir / "02_clips" / "candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)
            entries: list[dict[str, Any]] = []
            last_detail = ""
            for take in range(1, takes + 1):
                target.seed = _new_seed()  # fresh independent seed per take
                res = _render_one_take(target)
                if res.status != "rendered" or res.path is None:
                    if not entries:
                        results.append(res)  # first take failed: surface as-is
                    else:
                        # A later take failed but earlier takes parked fine:
                        # keep the parked candidates (candidate 1 is promoted
                        # below) instead of appending a duplicate failed row.
                        warnings.warn(
                            f"scene {target.scene_id}: best-of-{takes} take "
                            f"{take} failed ({res.status}: "
                            f"{res.detail or 'no detail'}) — keeping the "
                            f"{len(entries)} parked candidate(s)"
                        )
                    break
                last_detail = res.detail or ""
                src = project_dir / target.clip_path
                cand_name = f"scene_{target.scene_id:02d}_cand_{take:02d}.mp4"
                shutil.move(src, cand_dir / cand_name)
                entries.append(
                    {
                        "candidate": take,
                        "seed": target.seed,
                        "file": f"02_clips/candidates/{cand_name}",
                    }
                )
            if entries:
                first = entries[0]
                promoted = (
                    project_dir
                    / "02_clips"
                    / scene_asset_filename(target.scene_id, "mp4")
                )
                shutil.copy2(cand_dir / Path(first["file"]).name, promoted)
                target.seed = first["seed"]
                target.clip_status = "rendered"
                target.clip_path = f"02_clips/{promoted.name}"
                target.upscaled_clip_path = None
                if "minimax h3" in last_detail:
                    _extract_clip_foley(project_dir, target, promoted)
                meta_path = cand_dir / f"scene_{target.scene_id:02d}_meta.json"
                meta_path.write_text(
                    json.dumps(
                        {
                            "scene_id": target.scene_id,
                            "candidates": entries,
                            "backend": last_detail,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                persist_manifest(project_dir, manifest)
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "rendered",
                        path=promoted,
                        detail=(
                            f"seed {first['seed']} (best-of-{takes}, "
                            f"candidate 1 auto-promoted, {len(entries)} parked in candidates/)"
                        ),
                    )
                )
                generated_any = True
        if generated_any:
            write_candidates_review(project_dir, manifest)
    finally:
        if owns_client:
            client.close()
    return results


# ---------------------------------------------------------------------------
# Stage C (auto-QA): clip-level smart retry
# ---------------------------------------------------------------------------

#: Defects whose clip retry MUST strip aggressive eye/mouth direction from
#: ``motion_prompt``: Wan 2.2 amplifies whatever the motion text demands, so
#: a clip that glitched with rolled-back/laser eyes or a fire-spitting mouth
#: must never be re-rendered with the same aggressive instructions.
_CLIP_QA_MOTION_STRIP_DEFECTS = ("eye_artifact", "physics_or_mouth_glitch")

#: Clause markers identifying aggressive eye/mouth/fire direction to strip on
#: a clip-QA retry (case-insensitive substring match per comma/semicolon
#: clause). The collateral is deliberate and bounded: this runs ONLY on the
#: ONE retry of a clip that already failed, where re-demanding the same
#: eye/mouth motion is worse than losing an incidental "glowing sword"
#: clause.
_CLIP_QA_MOTION_STRIP_MARKERS = (
    "eye",
    "mouth",
    "teeth",
    "scream",
    "shout",
    "yell",
    "roar",
    "spit",
    "stare",
    "glare",
    "blink",
    "laser",
    "beam",
    "fire",
    "flame",
    "glow",
    "flare",
    "ray",
)

#: Safe replacement direction when sanitizing empties the prompt: the Scene
#: contract requires ``motion_prompt`` >= 10 chars, and a retry must still
#: ask for SOME motion.
_CLIP_QA_MOTION_FALLBACK = (
    "subtle natural motion, slow camera drift, calm steady framing"
)


def _sanitize_motion_prompt_for_clip_retry(motion_prompt: str) -> str:
    """Strip aggressive eye/mouth/fire clauses from a clip retry's motion text.

    Splits on commas and semicolons, drops every clause containing a
    :data:`_CLIP_QA_MOTION_STRIP_MARKERS` marker (case-insensitive) and
    rejoins the survivors. When nothing survives (or the remainder is
    shorter than the Scene contract's 10-char minimum), the neutral
    :data:`_CLIP_QA_MOTION_FALLBACK` direction is used instead — the retry
    always re-renders with a valid, non-aggressive ``motion_prompt``.
    """
    clauses = [
        clause.strip() for clause in re.split(r"[,;]", motion_prompt) if clause.strip()
    ]
    kept = [
        clause
        for clause in clauses
        if not any(
            marker in clause.lower() for marker in _CLIP_QA_MOTION_STRIP_MARKERS
        )
    ]
    sanitized = ", ".join(kept)
    if len(sanitized) < 10:
        return _CLIP_QA_MOTION_FALLBACK
    return sanitized


def qa_retry_clips(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    audit_results: list[dict[str, Any]],
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    width: int | None = None,
    height: int | None = None,
    hq: bool = False,
    upscale: bool | None = None,
    use_vace: bool = False,
    video_backend: str = "auto",
) -> list[SceneRenderResult]:
    """Smart retry: re-render each QA-failed clip ONCE with a fresh seed.

    Per failed scene (verdicts from :func:`studio.vision.audit_clips`):
    ``seed`` is cleared — the old seed reproduced the defect — and for
    ``eye_artifact`` / ``physics_or_mouth_glitch`` the ``motion_prompt`` is
    sanitized (:func:`_sanitize_motion_prompt_for_clip_retry` strips the
    aggressive eye/mouth/fire clauses so the retry never re-demands the very
    motion that glitched). The clip is then re-rendered exactly once through
    the SAME route resolution as the original render (``render_clips`` with
    ``force=True`` and the caller's width/height/hq/upscale/vace/backend, so
    an HQ or VACE clip retries at its own size and route). ``clip_status`` is set
    to ``needs_redo`` and the manifest persisted BEFORE the retry;
    ``render_clips`` persists it again after every re-rendered clip.
    """
    settings = settings or get_settings()
    by_id = {scene.scene_id: scene for scene in manifest.scenes}
    targets: list[int] = []
    for result in audit_results:
        if result.get("pass"):
            continue
        scene = by_id.get(int(result["scene_id"]))
        if scene is None:
            continue
        scene.seed = None
        defect = str(result.get("defect", "none"))
        if defect in _CLIP_QA_MOTION_STRIP_DEFECTS:
            scene.motion_prompt = _sanitize_motion_prompt_for_clip_retry(
                scene.motion_prompt
            )
        scene.clip_status = "needs_redo"
        targets.append(scene.scene_id)
    if not targets:
        return []
    persist_manifest(project_dir, manifest)
    results: list[SceneRenderResult] = []
    owns_client = client is None
    client = client or default_client()
    try:
        for scene_id in targets:
            results.extend(
                render_clips(
                    project_dir,
                    manifest,
                    settings=settings,
                    client=client,
                    scene=scene_id,
                    force=True,
                    width=width,
                    height=height,
                    hq=hq,
                    upscale=upscale,
                    use_vace=use_vace,
                    video_backend=video_backend,
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


def run_clip_qa(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    no_unload: bool = False,
    client: httpx.Client | None = None,
    width: int | None = None,
    height: int | None = None,
    hq: bool = False,
    upscale: bool | None = None,
    use_vace: bool = False,
    video_backend: str = "auto",
) -> tuple[list[dict[str, Any]], list[SceneRenderResult]]:
    """Audit every existing clip, then smart-retry the failures once.

    One VLM load audits all clips (:func:`studio.vision.audit_clips`, which
    marks failures ``needs_redo`` and persists the manifest); each failed
    clip then gets a fresh seed (plus a sanitized ``motion_prompt`` for eye/
    physics defects) and is re-rendered exactly once
    (:func:`qa_retry_clips`). Returns ``(audit_verdicts, retry_results)`` —
    the verdicts are the PRE-retry verdicts. The render parameters are
    forwarded to the retry so it runs on the same route and size as the
    original render.
    """
    from studio.vision import audit_clips  # lazy: VLM domain, no import cycle

    settings = settings or get_settings()
    verdicts = audit_clips(
        project_dir, manifest, settings=settings, no_unload=no_unload
    )
    retries = (
        qa_retry_clips(
            project_dir,
            manifest,
            audit_results=verdicts,
            settings=settings,
            client=client,
            width=width,
            height=height,
            hq=hq,
            upscale=upscale,
            use_vace=use_vace,
            video_backend=video_backend,
        )
        if any(not verdict["pass"] for verdict in verdicts)
        else []
    )
    return verdicts, retries


# ---------------------------------------------------------------------------
# Stage D: ACE-Step 1.5 original soundtrack bed
# ---------------------------------------------------------------------------


def render_music(
    project_dir: Path,
    *,
    tags: str | None = None,
    lyrics: str | None = None,
    duration_sec: float | None = None,
    force: bool = False,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> Path | None:
    """Render an original soundtrack bed with ACE-Step 1.5 and record it.

    Returns ``None`` when the ACE-Step workflow JSON is not installed. An
    existing on-disk ``manifest.music_path`` is respected unless ``force``.
    Defaults come from the manifest (``music_mood`` tags, ``music_lyrics``);
    the bed length is ``max(MUSIC_MIN_DURATION, total_duration + MUSIC_TAIL_SEC)``
    when ``duration_sec`` is not given. The result is downloaded via ``/view``
    to ``03_audio/bgm.<ext>`` following the server's real output extension,
    ``manifest.music_path`` is updated and the manifest persisted.
    """
    if music_workflow_path() is None:
        return None
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    if manifest.music_path:
        existing = project_dir / manifest.music_path
        if existing.is_file() and not force:
            return existing
    if tags is None:
        tags = manifest.music_mood
    if lyrics is None:
        lyrics = manifest.music_lyrics
    if duration_sec is None:
        total = sum(scene.duration_sec for scene in manifest.scenes)
        duration_sec = max(MUSIC_MIN_DURATION, total + MUSIC_TAIL_SEC)
    base_url = settings.comfyui_url
    owns_client = client is None
    client = client or default_client()
    client_id = uuid.uuid4().hex
    try:
        workflow = patch_ace_step_workflow(
            load_workflow(ACE_STEP_WORKFLOW),
            tags=tags,
            lyrics=lyrics,
            duration_sec=duration_sec,
            seed=_new_seed(),
        )
        prompt_id = queue_prompt(client, base_url, workflow, client_id)
        entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
        items = extract_output_items(entry)
        if not items:
            raise RuntimeError("ComfyUI returned no output for the music prompt")
        item = items[0]
        extension = Path(str(item.get("filename", ""))).suffix or ".mp3"
        dest = project_dir / BGM_SUBDIR / f"{BGM_BASENAME}{extension}"
        download_view(client, base_url, item, dest)
        manifest.music_path = f"{BGM_SUBDIR}/{dest.name}"
        persist_manifest(project_dir, manifest)
        return dest
    finally:
        if owns_client:
            client.close()


# ---------------------------------------------------------------------------
# Stage E: MMAudio per-clip foley (Bloque 6)
# ---------------------------------------------------------------------------


def foley_asset_filename(scene_id: int, extension: str) -> str:
    """Zero-padded foley name: ``foley_asset_filename(3, "mp3")`` -> ``scene_03_foley.mp3``."""
    return f"scene_{scene_id:02d}_foley.{extension}"


def _extract_clip_foley(project_dir: Path, scene: Scene, clip: Path) -> Path | None:
    """Extract a MiniMax H3 clip's NATIVE audio track into the foley slot.

    H3 renders the stereo audio (ambience, SFX, texture) in the same pass as
    the video, so the clip mp4 already IS its own foley bed: ffmpeg demuxes
    it to ``03_audio/scene_XX_foley.wav`` (44.1 kHz stereo PCM — the same
    format :func:`render_foley` produces) and stamps ``foley_path`` /
    ``foley_status`` so the assembly picks it up unchanged. Fail-soft: a clip
    without a decodable audio track (or a broken ffmpeg) warns and leaves the
    scene's foley fields untouched — the assembly then runs without a bed
    instead of failing the whole reel.
    """
    name = foley_asset_filename(scene.scene_id, "wav")
    dest = project_dir / FOLEY_SUBDIR / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(clip),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(dest),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        warnings.warn(
            f"scene {scene.scene_id:02d}: could not extract the MiniMax H3 "
            f"native audio track ({exc}); continuing without a foley bed"
        )
        return None
    scene.foley_path = f"{FOLEY_SUBDIR}/{name}"
    scene.foley_status = "rendered"
    return dest


def _resolve_clip(project_dir: Path, scene: Scene) -> Path | None:
    if not scene.clip_path:
        return None
    candidate = Path(scene.clip_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate if candidate.is_file() else None


def _measure_media_duration(path: Path, fallback: float) -> float:
    """ffprobe-measured duration of ``path`` in seconds, or ``fallback``.

    Any probe failure (missing ffprobe, unreadable file, unparseable output)
    silently falls back to the manifest's declared scene duration.
    """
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
            timeout=30,
            check=True,
        )
        duration = float(json.loads(result.stdout)["format"]["duration"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return fallback
    return duration if duration > 0 else fallback


def _measure_fps(path: Path, fallback: float = 24.0) -> float:
    """ffprobe-measured average frame rate of ``path``, or ``fallback``.

    The neural upscale stamps the OUTPUT cadence through ``CreateVideo``/
    ``VHS_VideoCombine``: re-stamping a 16 fps VACE segment at 24 fps would
    stretch it 1.5x, so the source clip's own average frame rate is carried
    through. Any probe failure falls back to 24 fps (the pipeline's default
    cadence).
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        raw = str(json.loads(result.stdout)["streams"][0]["avg_frame_rate"])
        num, _, den = raw.partition("/")
        fps = float(num) / float(den or 1)
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ZeroDivisionError,
    ):
        return fallback
    return fps if fps > 0 else fallback


def _render_one_foley(
    project_dir: Path,
    scene: Scene,
    clip: Path,
    settings: Settings,
    client: httpx.Client,
    client_id: str,
) -> Path:
    base_url = settings.comfyui_url
    uploaded = upload_image(client, base_url, clip)
    workflow = patch_mmaudio_workflow(
        load_workflow(MMAUDIO_WORKFLOW),
        video=uploaded,
        prompt=scene.sfx_cue,
        duration_sec=_measure_media_duration(clip, scene.duration_sec),
        seed=_new_seed(),
    )
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the foley prompt")
    item = items[0]
    extension = Path(str(item.get("filename", ""))).suffix or ".mp3"
    dest = project_dir / FOLEY_SUBDIR / foley_asset_filename(
        scene.scene_id, extension.lstrip(".")
    )
    return download_view(client, base_url, item, dest)


def render_foley(
    project_dir: Path,
    *,
    force: bool = False,
    scene_ids: list[int] | None = None,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    skip_voiced: bool = True,
) -> list[SceneRenderResult]:
    """Render per-clip MMAudio foley for scenes that already have a clip.

    Returns an empty list when the MMAudio workflow JSON is not installed (the
    stage is optional). Batch mode selects scenes whose ``foley_status`` is
    ``"pending"`` or ``"needs_redo"`` AND whose clip is on disk; ``force``
    re-renders every scene with a clip; ``scene_ids`` restricts processing to
    exactly those scenes regardless of status. The foley lands in
    ``03_audio/scene_0X_foley.<ext>`` following the server's real output
    extension; ``foley_path``/``foley_status`` are updated and ``manifest.json``
    persisted after each scene.

    ``skip_voiced`` (default True) never runs MMAudio over a scene whose
    ``narration_text`` is non-empty: Synchformer reads the narration's own
    speech as video motion and hallucinates phantom vocal foley over it
    (the "I bet" / "like sugar" artifacts). Voiced scenes are reported as
    ``skipped`` with a ``voiced scene`` detail instead; the narration (TTS)
    or the H3 native track already owns the voice there.
    """
    if mmaudio_workflow_path() is None:
        return []
    settings = settings or get_settings()
    manifest = load_manifest(project_dir)
    if scene_ids is not None:
        known = {scene.scene_id for scene in manifest.scenes}
        unknown = [scene_id for scene_id in scene_ids if scene_id not in known]
        if unknown:
            raise ValueError(f"scene(s) {unknown} do not exist in this manifest")
        selected = set(scene_ids)
    else:
        selected = {
            candidate.scene_id
            for candidate in select_scenes(
                manifest,
                status_field="foley_status",
                force=force,
                project_dir=project_dir,
                path_attr="clip_path",
            )
        }
    owns_client = client is None
    client = client or default_client()
    client_id = uuid.uuid4().hex
    results: list[SceneRenderResult] = []
    try:
        for target in manifest.scenes:
            if target.scene_id not in selected:
                results.append(
                    SceneRenderResult(
                        target.scene_id, "skipped", detail="foley already rendered"
                    )
                )
                continue
            if skip_voiced and (target.narration_text or "").strip():
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail=(
                            "voiced scene — MMAudio foley skipped (narration "
                            "owns the voice; Synchformer would hallucinate "
                            "phantom vocals)"
                        ),
                    )
                )
                continue
            clip = _resolve_clip(project_dir, target)
            if clip is None:
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail="no clip on disk — render clips first",
                    )
                )
                continue
            try:
                path = _render_one_foley(
                    project_dir, target, clip, settings, client, client_id
                )
            except _RENDER_ERRORS as exc:
                results.append(SceneRenderResult(target.scene_id, "failed", detail=str(exc)))
                continue
            target.foley_status = "rendered"
            target.foley_path = f"{FOLEY_SUBDIR}/{path.name}"
            persist_manifest(project_dir, manifest)
            results.append(
                SceneRenderResult(
                    target.scene_id, "rendered", path=path, detail="MMAudio foley"
                )
            )
    finally:
        if owns_client:
            client.close()
    return results


# ---------------------------------------------------------------------------
# Neural clip upscale: optional RealESRGAN x2 pass over rendered clips
# ---------------------------------------------------------------------------


def _resolve_upscaled_clip(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's upscaled clip on disk, or None when unset/missing."""
    if not scene.upscaled_clip_path:
        return None
    candidate = Path(scene.upscaled_clip_path)
    if not candidate.is_absolute():
        candidate = project_dir / candidate
    return candidate if candidate.is_file() else None


def _render_one_upscaled_clip(
    project_dir: Path,
    scene: Scene,
    clip: Path,
    settings: Settings,
    client: httpx.Client,
) -> Path:
    """Upscale ONE rendered clip through the RealESRGAN workflow.

    The source clip is uploaded through ``/upload/image`` and wired into the
    workflow's video loader (structural discovery — VHS or core); the result
    lands in ``02_clips/scene_XX_hq.mp4``. The source's own average frame
    rate is carried through so the upscaled clip keeps the exact cadence of
    its source (16 fps VACE segments included).
    """
    base_url = settings.comfyui_url
    uploaded = upload_image(client, base_url, clip)
    workflow = patch_video_upscale_workflow(
        load_workflow(VIDEO_UPSCALE_WORKFLOW),
        video=uploaded,
        target_fps=_measure_fps(clip),
    )
    client_id = uuid.uuid4().hex
    prompt_id = queue_prompt(client, base_url, workflow, client_id)
    entry = wait_for_completion(client, base_url, prompt_id, client_id=client_id)
    items = extract_output_items(entry)
    if not items:
        raise RuntimeError("ComfyUI returned no output for the video upscale prompt")
    dest = project_dir / "02_clips" / f"scene_{scene.scene_id:02d}_hq.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    return download_view(client, base_url, items[0], dest)


def upscale_clips(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    scene: int | None = None,
    force: bool = False,
) -> list[SceneRenderResult]:
    """Neural RealESRGAN x2 upscale for scenes that already have a clip.

    Returns an empty list when the ``video_upscale_api.json`` workflow is not
    installed — the stage is a pure quality upgrade and NEVER blocks the
    pipeline (the assembly just rides the native-resolution clips). Selection
    is disk-driven: scenes whose ``clip_path`` is on disk AND whose
    ``upscaled_clip_path`` is NOT on disk are upscaled; ``force`` re-upscales
    every scene with a clip on disk; ``scene=N`` restricts processing to
    exactly that scene. The result lands in ``02_clips/scene_XX_hq.mp4``,
    ``upscaled_clip_path`` is stamped and ``manifest.json`` persisted after
    each scene. The assembly (:func:`studio.assemble.plan_scenes`) prefers
    the upscaled clip over the native one whenever the file exists.
    """
    if video_upscale_workflow_path() is None:
        return []
    settings = settings or get_settings()
    if scene is not None:
        known = {s.scene_id for s in manifest.scenes}
        if scene not in known:
            raise ValueError(f"scene {scene} does not exist in this manifest")
    owns_client = client is None
    client = client or default_client()
    results: list[SceneRenderResult] = []
    try:
        for target in manifest.scenes:
            if scene is not None and target.scene_id != scene:
                continue
            clip = _resolve_clip(project_dir, target)
            if clip is None:
                results.append(
                    SceneRenderResult(
                        target.scene_id,
                        "skipped",
                        detail="no clip on disk — render clips first",
                    )
                )
                continue
            if not force and _resolve_upscaled_clip(project_dir, target) is not None:
                results.append(
                    SceneRenderResult(
                        target.scene_id, "skipped", detail="clip already upscaled"
                    )
                )
                continue
            try:
                path = _render_one_upscaled_clip(
                    project_dir, target, clip, settings, client
                )
            except _RENDER_ERRORS as exc:
                results.append(
                    SceneRenderResult(target.scene_id, "failed", detail=str(exc))
                )
                continue
            target.upscaled_clip_path = f"02_clips/{path.name}"
            persist_manifest(project_dir, manifest)
            results.append(
                SceneRenderResult(
                    target.scene_id, "rendered", path=path, detail="RealESRGAN x2 upscale"
                )
            )
    finally:
        if owns_client:
            client.close()
    return results