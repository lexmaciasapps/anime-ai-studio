"""Declarative capability catalog: what this studio can do and when.

Single source of truth for the production assistant (and for humans): every
option the pipeline exposes — dialogue engines, video backends, scene routes,
visual presets, framing/subtitles, casting/continuity, quality/selection,
audio/pacing — is documented here with its scope, allowed values, default,
what it does, when to use it, when NOT to use it and the workflow it needs.

The catalog is DATA plus a few dynamic reads (style bibles, grade presets,
subtitle styles, installed workflow JSONs, optional live service pings). It
never executes GPU work: :func:`get_studio_capabilities` is safe to call at
any time, including while ComfyUI holds the VRAM.

Public entry point: :func:`get_studio_capabilities`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx

from studio.assemble import GRADE_PRESETS
from studio.comfy import (
    ACE_STEP_WORKFLOW,
    CONTINUUM_WORKFLOW,
    DEPTH_CONTROL_WORKFLOW,
    MINIMAX_H3_REF2VA_WORKFLOW,
    MINIMAX_H3_WORKFLOW,
    MMAUDIO_WORKFLOW,
    QWEN_WORKFLOW,
    VIDEO_UPSCALE_WORKFLOW,
    WAN_FLF2V_WORKFLOW,
    WAN_VACE_WORKFLOW,
    WAN_WORKFLOW,
    Z_IMAGE_WORKFLOW,
    continuum_workflow_path,
    depth_control_workflow_path,
    flf2v_workflow_path,
    load_workflow,
    minimax_h3_ref2va_workflow_path,
    minimax_h3_workflow_path,
    mmaudio_workflow_path,
    music_workflow_path,
    vace_workflow_path,
    video_upscale_workflow_path,
)
from studio.config import Settings, get_settings
from studio.styles import list_style_bibles
from studio.subtitles import SUBTITLE_STYLES
from studio.vram import _strata_server_root

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pathlib import Path

#: Fail-soft timeout for the optional live service pings (seconds).
_SERVICE_TIMEOUT_SEC = 2.0

#: Human-readable grade look per ``GRADE_PRESETS`` key (mirrors the comments
#: in assemble.py so the assistant can explain the difference, not just the
#: name). "none" is the historical plain look.
_GRADE_LOOKS: dict[str, str] = {
    "none": "No grade: clips ship exactly as rendered.",
    "amber_epic": (
        "Warm golden epic: lifted amber shadows, hot midtones, protected "
        "highs. The default 'heroic' warmth for fantasy/drama reels."
    ),
    "cold_noir": (
        "Cool noir: desaturated, cold shadows with kept detail (soft gamma "
        "lift). Thriller/mystery and night-scene heavy episodes."
    ),
    "blockbuster_vfx": (
        "Blockbuster VFX: soft contrast/saturation, light sharpening, ZERO "
        "grain and ZERO vignette — keeps AI-generated VFX frames crisp "
        "instead of film-grainy."
    ),
}


def _option(
    key: str,
    *,
    scope: str,
    type_: str,
    default: Any,
    what_it_does: str,
    when_to_use: str,
    when_not_to_use: str,
    requires_workflow: str | None = None,
    value: str | None = None,
    values: list[Any] | None = None,
    rng: str | None = None,
) -> dict[str, Any]:
    """One catalog entry in the fixed public shape."""
    entry: dict[str, Any] = {
        "key": key,
        "scope": scope,
        "type": type_,
        "default": default,
        "what_it_does": what_it_does,
        "when_to_use": when_to_use,
        "when_not_to_use": when_not_to_use,
        "requires_workflow": requires_workflow,
    }
    if value is not None:
        entry["value"] = value
    if values is not None:
        entry["values"] = values
    if rng is not None:
        entry["range"] = rng
    return entry


def _static_catalog() -> dict[str, list[dict[str, Any]]]:
    """The hand-written part of the catalog (no dynamic reads)."""
    return {
        "dialogue_engines": [
            _option(
                "dialogue_engine",
                scope="project",
                type_="enum",
                values=["tts", "h3_native"],
                default="tts",
                value="tts",
                what_it_does=(
                    "Narration is synthesized separately by the local Qwen3-TTS "
                    "(voice design) and mixed over silent clips; scenes are short "
                    "buzzy micro-cuts of 1.5-2.8s with 7-10 word voice-over lines."
                ),
                when_to_use=(
                    "Default for story reels, narration-driven episodes and any "
                    "project where the voice-over carries the hook."
                ),
                when_not_to_use=(
                    "When you want the model to author diegetic dialogue and "
                    "native in-clip audio in ONE pass — that is h3_native."
                ),
            ),
            _option(
                "dialogue_engine",
                scope="project",
                type_="enum",
                values=["tts", "h3_native"],
                default="tts",
                value="h3_native",
                what_it_does=(
                    "MiniMax H3 renders video WITH a native stereo audio track: "
                    "each scene carries an h3_script (6-section multi-shot "
                    "structure with <d>[...]</d> dialogue tags) and the clip "
                    "ships with its own sound. No separate TTS pass."
                ),
                when_to_use=(
                    "Trailer-style reels with diegetic dialogue, multi-shot "
                    "scenes and native A/V; pairs with style_mode='trailer'."
                ),
                when_not_to_use=(
                    "When the workflow JSON is not installed (falls back), or "
                    "when you need word-level karaoke subtitles from a "
                    "narration script — h3_native has no narration_text."
                ),
                requires_workflow="minimax_h3_ref2va",
            ),
        ],
        "video_backends": [
            _option(
                "backend",
                scope="render",
                type_="enum",
                values=["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
                default="auto",
                value="auto",
                what_it_does=(
                    "Hybrid per-scene routing: MiniMax H3 when its workflows are "
                    "installed — scenes with 2+ character_refs whose cast "
                    "portraits are all on disk animate the portraits directly "
                    "through Ref2VA (no keyframe, no face-fusion), the rest keep "
                    "the FL2VA keyframe route; native stereo audio replaces "
                    "MMAudio foley. Falls back to Wan when H3 is not installed."
                ),
                when_to_use="The default for every render; you almost never pin a backend.",
                when_not_to_use="Never, unless you are A/B-testing a backend.",
            ),
            _option(
                "backend",
                scope="render",
                type_="enum",
                values=["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
                default="auto",
                value="wan",
                what_it_does=(
                    "Pins the Wan 2.2 routes: I2V for keyframe scenes, VACE for "
                    "v2v source segments, FLF2V when an end frame exists."
                ),
                when_to_use="When H3 output disappoints and you want the proven Wan path.",
                when_not_to_use="When you want native in-clip audio (H3 only).",
                requires_workflow="wan_i2v",
            ),
            _option(
                "backend",
                scope="render",
                type_="enum",
                values=["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
                default="auto",
                value="minimax_h3",
                what_it_does="Forces the H3 FL2VA keyframe route for every scene.",
                when_to_use="Single-character keyframe scenes where you want H3's native audio.",
                when_not_to_use=(
                    "Multi-character scenes — those are better served by "
                    "minimax_h3_ref2va (direct portrait animation)."
                ),
                requires_workflow="minimax_h3_fl2va",
            ),
            _option(
                "backend",
                scope="render",
                type_="enum",
                values=["auto", "wan", "minimax_h3", "minimax_h3_ref2va"],
                default="auto",
                value="minimax_h3_ref2va",
                what_it_does=(
                    "Forces direct portrait animation: 1+ reference portraits "
                    "drive the clip with no keyframe and no Qwen Edit "
                    "face-fusion in between."
                ),
                when_to_use="Character-centric scenes; keeps the cast portrait's identity end to end.",
                when_not_to_use="Environment-only shots (no character_refs) — they need the keyframe route.",
                requires_workflow="minimax_h3_ref2va",
            ),
        ],
        "h3_models": [
            _option(
                "h3_model",
                scope="render",
                type_="enum",
                values=["workflow", "prism", "nvfp4", "singularity"],
                default="workflow",
                value="workflow",
                what_it_does=(
                    "Renders whatever workflows/minimax_h3_ref2va_api.json "
                    "carries (no checkpoint pinning)."
                ),
                when_to_use="The default: your disk workflow is already the checkpoint you validated.",
                when_not_to_use="When the disk JSON drifted or you want a reproducible preset.",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "h3_model",
                scope="render",
                type_="enum",
                values=["workflow", "prism", "nvfp4", "singularity"],
                default="workflow",
                value="prism",
                what_it_does=(
                    "Pins PRISM_DMAD_PDMD_int8.safetensors at 8 steps, "
                    "euler/beta; the distilled checkpoint keeps the turbo "
                    "LoRA OFF on both routes."
                ),
                when_to_use="When you validated PRISM and want it independent of the disk JSON.",
                when_not_to_use="When the PRISM checkpoint is not installed in ComfyUI.",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "h3_model",
                scope="render",
                type_="enum",
                values=["workflow", "prism", "nvfp4", "singularity"],
                default="workflow",
                value="nvfp4",
                what_it_does=(
                    "Pins minimax_h3_ref2va_pruned_nvfp4.safetensors: 20 "
                    "steps with --hq, the 4-step turbo LoRA on the fast "
                    "route; res_multistep/simple."
                ),
                when_to_use="The VRAM-lean NVFP4 checkpoint with the full hq contract.",
                when_not_to_use="When the NVFP4 checkpoint is not installed in ComfyUI.",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "h3_model",
                scope="render",
                type_="enum",
                values=["workflow", "prism", "nvfp4", "singularity"],
                default="workflow",
                value="singularity",
                what_it_does=(
                    "Pins the SingularityV3 TurboFusion8s Ref2VA checkpoint "
                    "at 8 steps, euler/beta; the baked-in distillation keeps "
                    "the turbo LoRA OFF on both routes."
                ),
                when_to_use="When you validated Singularity and want it independent of the disk JSON.",
                when_not_to_use="When the Singularity checkpoint is not installed in ComfyUI.",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "h3_model",
                scope="scene",
                type_="enum",
                values=["auto", "workflow", "prism", "nvfp4", "singularity"],
                default="auto",
                value="auto",
                what_it_does=(
                    "Per-scene checkpoint override: 'auto' (default) inherits "
                    "the run-wide --h3-model; any preset pins just this scene."
                ),
                when_to_use="A/B-testing one checkpoint against another scene by scene.",
                when_not_to_use="Uniform episodes — set the run-wide --h3-model instead.",
            ),
            _option(
                "sigma_shift_video",
                scope="render",
                type_="float",
                default=None,
                rng=">=0",
                what_it_does=(
                    "Injects a MiniMaxH3SigmaShift node into the Ref2VA "
                    "workflow with this shift_video value (the validated JSON "
                    "carries none by default; the continuum template uses "
                    "12.0). Omitting BOTH shift flags leaves the workflow's "
                    "own schedule untouched."
                ),
                when_to_use="Tuning the noise schedule of validated Ref2VA renders.",
                when_not_to_use="Default renders — the validated workflow schedule is the reference.",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "sigma_shift_audio",
                scope="render",
                type_="float",
                default=None,
                rng=">=0",
                what_it_does=(
                    "Injects a MiniMaxH3SigmaShift node into the Ref2VA "
                    "workflow with this shift_audio value (continuum template "
                    "default 3.0). Providing only one of the two shift flags "
                    "falls back to the template default for the other."
                ),
                when_to_use="Tuning the audio-side noise schedule of Ref2VA renders.",
                when_not_to_use="Default renders — the validated workflow schedule is the reference.",
                requires_workflow="minimax_h3_ref2va",
            ),
        ],
        "scene_routes": [
            _option(
                "clip_route",
                scope="scene",
                type_="enum",
                values=["auto", "ref2va", "staged_ref2va", "fl2va"],
                default="auto",
                value="auto",
                what_it_does=(
                    "Per-scene override of the animation route: auto lets the "
                    "renderer pick (Ref2VA for 2+ refs with portraits on disk, "
                    "FL2VA/I2V otherwise)."
                ),
                when_to_use="Leave it auto; the hybrid router already makes the right call.",
                when_not_to_use="Only when you explicitly want to force one route for one scene.",
            ),
            _option(
                "clip_route",
                scope="scene",
                type_="enum",
                values=["auto", "ref2va", "staged_ref2va", "fl2va"],
                default="auto",
                value="ref2va",
                what_it_does=(
                    "Reference-to-video-audio: animates the cast portraits "
                    "directly (1-3 refs, keyframe-free)."
                ),
                when_to_use="Multi-character dialogue/action scenes; avoids Qwen Edit face-fusion drift.",
                when_not_to_use="Scenes with no character_refs, or v2v scenes (source segment wins).",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "clip_route",
                scope="scene",
                type_="enum",
                values=["auto", "ref2va", "staged_ref2va", "fl2va"],
                default="auto",
                value="staged_ref2va",
                what_it_does=(
                    "Staged Ref2VA: renders the scene's keyframe FIRST (the "
                    "images stage does NOT skip it), then the clip animates "
                    "that reviewed keyframe as <Picture 1> — the composition, "
                    "framing and pose staging anchor — with the cast portraits "
                    "shifted one slot right. A missing keyframe degrades to "
                    "plain ref2va with a warning."
                ),
                when_to_use="Action or composition-critical scenes you want to review before the GPU-heavy clip render.",
                when_not_to_use="Scenes with no character_refs, or v2v scenes (source segment wins).",
                requires_workflow="minimax_h3_ref2va",
            ),
            _option(
                "clip_route",
                scope="scene",
                type_="enum",
                values=["auto", "ref2va", "staged_ref2va", "fl2va"],
                default="auto",
                value="fl2va",
                what_it_does=(
                    "First-last-frame-to-video: a start keyframe (and an end "
                    "keyframe when end_image_prompt exists) drive the clip."
                ),
                when_to_use="Single-character scenes, environment shots, or when you authored an end_image_prompt.",
                when_not_to_use="Multi-character casts where portrait identity matters more than a fused keyframe.",
                requires_workflow="minimax_h3_fl2va",
            ),
            _option(
                "v2v_mode",
                scope="project",
                type_="bool",
                default=False,
                what_it_does=(
                    "Bloque 7: adapts an existing source video — each source "
                    "segment animates through Wan VACE (composition/pose "
                    "preserved) instead of a generated keyframe."
                ),
                when_to_use="studio from-video: turning a real/anime clip into a live-action reel.",
                when_not_to_use="Original episodes from an idea — there is no source video.",
                requires_workflow="wan_vace",
            ),
            _option(
                "continuum",
                scope="render",
                type_="command",
                default=None,
                what_it_does=(
                    "MiniMax H3 Continuum EZ: ONE long continuous reel rendered "
                    "from a timeline_json — the whole episode rides a single "
                    "queued run instead of per-scene clips."
                ),
                when_to_use="studio continuum: when per-scene cuts break continuity and you want one seamless take.",
                when_not_to_use="When you need per-scene candidates, per-scene QA or scene-level re-renders.",
                requires_workflow="minimax_h3_continuum",
            ),
            _option(
                "strict_v2v",
                scope="render",
                type_="bool",
                default=False,
                what_it_does=(
                    "Pins the Bloque 7 frame-first chain (v2v_mode=True): every "
                    "keyframe transforms its source frame directly through Wan "
                    "VACE and casting rides the source frames — the default "
                    "from-video route instead casts live-action actors from the "
                    "character_profiles sheets (Live-Action Actor-First)."
                ),
                when_to_use=(
                    "The source video's composition/pose IS the look you want "
                    "preserved exactly (concert footage, fight choreography)."
                ),
                when_not_to_use=(
                    "When you want a fresh live-action cast reinterpreting the "
                    "source — that is the Actor-First default (strict_v2v=False)."
                ),
                requires_workflow="wan_vace",
            ),
            _option(
                "chain_last_frame",
                scope="scene",
                type_="bool",
                default=False,
                what_it_does=(
                    "Chained hybrid route: with a backward continue_from_scene, "
                    "the scene skips its own keyframe — the PREVIOUS clip's last "
                    "frame is extracted and fed to MiniMax H3 FL2VA as the start "
                    "keyframe, so the chain continues from the real animated "
                    "end-state."
                ),
                when_to_use="Consecutive scenes of one continuous action (a slash, a chase) that must not jump.",
                when_not_to_use="Scenes without a backward continue_from_scene reference, or non-H3 backends.",
                requires_workflow="minimax_h3_fl2va",
            ),
        ],
        "visual_presets": [
            _option(
                "grade_preset",
                scope="assemble",
                type_="enum",
                values=sorted(GRADE_PRESETS),
                default="none",
                what_it_does="Color grade applied to every clip before subtitles burn in.",
                when_to_use="Pick per episode mood: amber_epic (warm heroic), cold_noir (cool thriller), blockbuster_vfx (crisp VFX).",
                when_not_to_use="When you want the raw render untouched ('none').",
            ),
            _option(
                "color_atmosphere",
                scope="project",
                type_="str",
                default="",
                what_it_does=(
                    "Global color clause (e.g. 'warm amber sunset haze, deep "
                    "teal shadows') the Director stamps into every scene's "
                    "image_prompt at generation time."
                ),
                when_to_use="To bind the whole episode to one light/color mood from the keyframe stage onward.",
                when_not_to_use="When a grade_preset already covers the look (avoid double-grading prompts).",
            ),
            _option(
                "letterbox",
                scope="assemble",
                type_="bool",
                default=False,
                what_it_does="Fits every scene into an inner cinematic frame with black bars.",
                when_to_use="16:9 reels that should read as anamorphic cinema.",
                when_not_to_use=(
                    "Portrait 9:16 reels — the bars waste the vertical frame "
                    "(the assembler warns); tiktok_frame owns portrait geometry."
                ),
            ),
            _option(
                "tiktok_frame",
                scope="assemble",
                type_="bool",
                default=False,
                what_it_does=(
                    "Cinema v7: scales every scene EXACTLY to the TikTok frame "
                    "with clean black bars; takes precedence over letterbox."
                ),
                when_to_use="Final TikTok delivery where the platform frame is the format.",
                when_not_to_use="Drafts you still want to re-frame, or 16:9 deliverables.",
            ),
            _option(
                "cinema_grade",
                scope="assemble",
                type_="bool",
                default=True,
                what_it_does=(
                    "The Bloque 6 35mm grade (contrast/saturation shaping, "
                    "vignette, fine film grain) applied to every clip before "
                    "subtitles burn in; the CLI flag is --no-cinema-grade."
                ),
                when_to_use="Default for story/trailer reels — it is the cinematic baseline.",
                when_not_to_use=(
                    "Clean AI-VFX looks (pair with blockbuster_vfx) or when the "
                    "grade_preset already owns the look and grain would double up."
                ),
            ),
        ],
        "framing_and_subtitles": [
            _option(
                "aspect_ratio",
                scope="project",
                type_="enum",
                values=["9:16", "16:9"],
                default="9:16",
                what_it_does="Master geometry: keyframes, clips and assembly all follow it.",
                when_to_use="9:16 for TikTok/Reels/Shorts; 16:9 for YouTube/widescreen.",
                when_not_to_use="Changing it mid-episode invalidates rendered assets — decide at creation.",
            ),
            _option(
                "fps",
                scope="project",
                type_="enum",
                values=[24, 30],
                default=24,
                what_it_does="Output frame rate of the final assembly.",
                when_to_use="24 for the cinematic look; 30 when the platform prefers it.",
                when_not_to_use="It is a delivery choice — clips render at 16/24fps internally regardless.",
            ),
            _option(
                "subtitle_style",
                scope="assemble",
                type_="enum",
                values=list(SUBTITLE_STYLES),
                default="karaoke",
                value="karaoke",
                what_it_does=(
                    "Word-level karaoke captions: a yellow base line with the "
                    "active word highlighted in cyan, synced word by word via "
                    "faster-whisper — the high-energy TikTok/Reels look."
                ),
                when_to_use=(
                    "Hook-driven, fast-paced reels where synced captions carry "
                    "the rhythm and reward sound-off scrolling."
                ),
                when_not_to_use=(
                    "Dialogue-driven trailers that read better with clean lines "
                    "(cinema), or silent/VFX cuts (none)."
                ),
            ),
            _option(
                "subtitle_style",
                scope="assemble",
                type_="enum",
                values=list(SUBTITLE_STYLES),
                default="karaoke",
                value="cinema",
                what_it_does=(
                    "Clean cinema subtitle lines: a single centered line of text "
                    "without word-level highlighting — the classic film/trailer "
                    "caption look."
                ),
                when_to_use=(
                    "Dialogue-driven trailers and narrative reels where the "
                    "subtitles should stay quiet and readable."
                ),
                when_not_to_use=(
                    "High-energy buzz cuts — karaoke's active-word highlight "
                    "reads faster there."
                ),
            ),
            _option(
                "subtitle_style",
                scope="assemble",
                type_="enum",
                values=list(SUBTITLE_STYLES),
                default="karaoke",
                value="none",
                what_it_does=(
                    "No burned-in subtitles at all — the assembler skips the "
                    "captions.ass burn entirely."
                ),
                when_to_use=(
                    "Silent cuts, pure VFX/score reels, or when the audience "
                    "reads diegetic in-frame text."
                ),
                when_not_to_use=(
                    "Any reel that needs captions for sound-off scrolling (most "
                    "TikTok/Reels/Shorts)."
                ),
            ),
            _option(
                "subtitle_language",
                scope="project",
                type_="enum-or-null",
                values=["en", "es", None],
                default=None,
                what_it_does=(
                    "Audience-facing subtitle/metadata language. For ja reels it "
                    "picks EN or ES captions while Japanese stays in the narration; "
                    "null for en/es reels (captions come from the whisper transcript)."
                ),
                when_to_use="Japanese-narrated reels targeted at an EN/ES audience.",
                when_not_to_use="en/es reels — leave it null.",
            ),
            _option(
                "show_hook",
                scope="project",
                type_="bool",
                default=True,
                what_it_does=(
                    "Whether hook_text_overlay is burned into the karaoke "
                    "subtitles (the first-seconds hook line). False drops the "
                    "hook for a cleaner opening."
                ),
                when_to_use="Default for hook-driven reels — the first 2.8s overlay is the scroll-stopper.",
                when_not_to_use="Cinema-style or silent cuts where the opening line would cheapen the look.",
            ),
        ],
        "casting_and_continuity": [
            _option(
                "character_states",
                scope="project",
                type_="dict",
                default=None,
                what_it_does=(
                    "Alternate casting states derived from a base portrait: "
                    "identity/bone structure locked, ONLY the prompt applied "
                    "(battle damage, armor variant, aged-up). Lands at "
                    "00_refs/<state>_real.png; scenes reference the state slug."
                ),
                when_to_use="A character changes look mid-episode (injury, time jump, disguise).",
                when_not_to_use="A genuinely different character — cast it as its own character instead.",
            ),
            _option(
                "location_phases",
                scope="project",
                type_="dict",
                default=None,
                what_it_does=(
                    "Evolving environment plates: geography/horizon/architecture "
                    "locked, ONLY sky/lighting/weather/destruction evolve per "
                    "prompt. Lands at 00_refs/env_<phase>.png."
                ),
                when_to_use="The same location must change state across scenes (storm arrives, city burns).",
                when_not_to_use="Static locations — the base plate is enough.",
            ),
            _option(
                "style_bible",
                scope="project",
                type_="str-or-null",
                default=None,
                what_it_does=(
                    "Numeric style contract (focal lengths, light temperatures, "
                    "grades) from a bundled bible or a custom .md path; stamped "
                    "into generation AND revision prompts."
                ),
                when_to_use="When you want a reproducible, quantitative look across the whole episode.",
                when_not_to_use="Quick one-offs where the Director's defaults suffice.",
            ),
            _option(
                "voice_instruct",
                scope="project-or-scene",
                type_="str",
                default=None,
                what_it_does=(
                    "Qwen3-TTS voice-design prompt (timbre/pitch/cadence). A "
                    "scene-level voice_instruct overrides the project one, giving "
                    "each character its own voice."
                ),
                when_to_use="Multi-voice episodes (raspy villain vs calm narrator).",
                when_not_to_use="h3_native episodes — audio is native, TTS never runs.",
            ),
            _option(
                "style_mode",
                scope="project",
                type_="enum",
                values=["story", "trailer"],
                default="story",
                what_it_does=(
                    "story: narrative micro-cuts. trailer: gritty 35mm "
                    "Seedance-style aesthetic, 50-70% pure-action scenes and "
                    "only 2-5 iconic voice-over phrases."
                ),
                when_to_use="trailer for action/hype reels; story for narrative episodes.",
                when_not_to_use="Mixing both in one episode — the pacing rules contradict.",
            ),
            _option(
                "body_sheets",
                scope="cast",
                type_="bool",
                default=False,
                what_it_does=(
                    "Also renders a headless full-body costume sheet "
                    "(00_refs/<slug>_body.png) per cast portrait, for Ref2VA "
                    "wardrobe/silhouette reference. The API accepts it via the "
                    "body_sheets cast flag; copies of an existing sheet are "
                    "one click in the web UI."
                ),
                when_to_use=(
                    "H3 Ref2VA episodes where wardrobe/silhouette continuity "
                    "matters (the body sheet is the costume reference)."
                ),
                when_not_to_use=(
                    "Plain I2V/Qwen Edit casts — the face portrait is the only "
                    "reference they consume."
                ),
            ),
            _option(
                "world_state",
                scope="scene",
                type_="dict-or-null",
                default=None,
                what_it_does=(
                    "Bloque B continuity contract per scene: environment zone, "
                    "every character's location/altitude/form/weapon/on_screen/"
                    "facing, the allied and opposing groups, and the change "
                    "from the previous scene (transition_delta). The linter "
                    "rejects prompts that contradict it (spatial teleport, "
                    "equipment, friendly fire, off-screen refs) and the "
                    "detailed clip audit judges the render against it "
                    "(world_state_mismatch)."
                ),
                when_to_use=(
                    "Fights or v2v adaptations where characters move between "
                    "levels, hold weapons or switch sides — the contract keeps "
                    "every cut physically honest."
                ),
                when_not_to_use=(
                    "Simple narrative reels — null (the default) keeps the "
                    "historical behavior; old manifests load unchanged."
                ),
            ),
            _option(
                "forensic_vision",
                scope="from-video",
                type_="bool",
                default=False,
                what_it_does=(
                    "Bloque B forensic pass for `studio from-video`: three "
                    "uncropped frames per segment (15%/50%/85%) go through one "
                    "VLM load and answer a strict-JSON world contract, attached "
                    "to the segment as forensic_hint and folded into "
                    "visual_hint so the Director casts from real spatial facts."
                ),
                when_to_use=(
                    "v2v sources with ambiguous staging (who is airborne, who "
                    "holds what) — the forensic hint is ground truth the "
                    "Director may never contradict."
                ),
                when_not_to_use=(
                    "Fast drafts or VISION_ENABLED=false — the pass fails open "
                    "and stays off by default."
                ),
            ),
        ],
        "quality_and_selection": [
            _option(
                "candidates",
                scope="render",
                type_="int",
                default=1,
                rng="1-5",
                what_it_does=(
                    "Best-of-N takes per target scene (fresh seeds): HOOK "
                    "(first) and CLIMAX (last) scenes, or every scene when the "
                    "reel has <= 4 scenes, or exactly --scene N. Parking in "
                    "02_clips/candidates/ + review_candidates.html; candidate 1 "
                    "auto-promoted, winner swappable with `studio pick`."
                ),
                when_to_use="Key money shots where one good take is worth N renders.",
                when_not_to_use=(
                    "Full-episode renders (budget); and note the automatic "
                    "clip-QA is SKIPPED with candidates > 1 — selection is human."
                ),
            ),
            _option(
                "candidates_scope",
                scope="render",
                type_="str",
                default="bookends",
                values=["bookends", "all"],
                what_it_does=(
                    "Which scenes receive the --candidates Best-of-N takes: "
                    "'bookends' (default) the HOOK/CLIMAX scenes (every scene "
                    "when the reel has <= 4 scenes, or exactly --scene N); "
                    "'all' every selected scene."
                ),
                when_to_use=(
                    "Style experiments or VFX-heavy episodes where EVERY "
                    "scene's look is worth N renders."
                ),
                when_not_to_use=(
                    "Budget-conscious full-episode renders — 'all' multiplies "
                    "the GPU cost by N x the whole episode."
                ),
            ),
            _option(
                "hq",
                scope="render",
                type_="bool",
                default=False,
                what_it_does=(
                    "Cinema HQ route: disables the 4-step acceleration LoRAs, "
                    "runs 20 steps / higher CFG, and defaults to 720x1280 "
                    "(9:16) / 1280x720 (16:9)."
                ),
                when_to_use="Final delivery renders where quality beats throughput.",
                when_not_to_use="Drafts, iterations and candidate sweeps — the fast 4-step route is there for that.",
            ),
            _option(
                "upscale",
                scope="render",
                type_="bool-or-null",
                default=None,
                what_it_does=(
                    "Decouples the workflow's native latent upscale from hq "
                    "(None follows hq; True/False force the 1.5x/1.0x refine "
                    "factor)."
                ),
                when_to_use="When you want HQ steps WITHOUT the upscale cost, or vice versa.",
                when_not_to_use="Leave None unless you are tuning the quality/cost tradeoff deliberately.",
            ),
            _option(
                "episode_upscale",
                scope="render",
                type_="command",
                default=None,
                what_it_does=(
                    "Optional RealESRGAN x2 neural pass over rendered clips "
                    "(upscale_clips). Pure quality upgrade: missing workflow = "
                    "native-resolution clips ship unchanged."
                ),
                when_to_use="Clips rendered at fast-route resolution that need a final quality lift.",
                when_not_to_use="Before assembly of a draft — spend the GPU on fixes first.",
                requires_workflow="video_upscale",
            ),
            _option(
                "clip_qa",
                scope="render",
                type_="automatic",
                default=None,
                what_it_does=(
                    "Local VLM audits every rendered clip (3 frames at "
                    "20%/55%/85%) and smart-retries failures ONCE (fresh seed; "
                    "aggressive eye/mouth clauses stripped). Skipped for single "
                    "--scene runs and Best-of-N runs."
                ),
                when_to_use="Normal full renders — it is on by default and catches eye/physics defects.",
                when_not_to_use="--no-clip-qa when you are iterating fast, or candidates > 1 (human picks).",
            ),
            _option(
                "supervise",
                scope="render",
                type_="command",
                default=None,
                what_it_does=(
                    "Supervisor pass: audits scenes/keyframes/clips and "
                    "auto-fixes flagged prompts (fixed_image_prompt / "
                    "fixed_end_image_prompt / fixed_motion_prompt), then "
                    "re-renders EXACTLY the flagged scenes."
                ),
                when_to_use="After a render you distrust: let the supervisor find and repair defects.",
                when_not_to_use="When you already know what to fix — use revise or update_scene instead.",
            ),
            _option(
                "pick",
                scope="render",
                type_="command",
                default=None,
                what_it_does=(
                    "Human candidate selection: `studio pick` (or "
                    "pick_clip_candidate) swaps the winning Best-of-N take into "
                    "the scene's clip slot."
                ),
                when_to_use="After any candidates > 1 render — the winner is always a human decision.",
                when_not_to_use="Single-candidate renders (nothing to pick).",
            ),
            _option(
                "depth_mode",
                scope="render",
                type_="enum",
                values=["lite", "full"],
                default="lite",
                what_it_does=(
                    "FASE B depth-ControlNet model patch for character-less "
                    "pre-vis keyframes: 'lite' is the 8-step distilled "
                    "ControlNet the workflow installs; 'full' is the "
                    "full-quality variant (slower, sharper depth edges)."
                ),
                when_to_use="Pre-vis passes (--previs) on character-less spatial frames.",
                when_not_to_use="No previs pass — the patch only touches pre-vis keyframes.",
                requires_workflow="depth_control",
            ),
            _option(
                "fast_nvenc",
                scope="assemble",
                type_="bool",
                default=False,
                what_it_does=(
                    "Switches the final encode to h264_nvenc (GPU) with an "
                    "automatic libx264 fallback; the default is libx264 HQ "
                    "(-preset slow -crf 16), slower but smaller/cleaner."
                ),
                when_to_use="Iterating on the assembly many times — GPU encode is much faster.",
                when_not_to_use="Final delivery where file size/quality beat iteration speed.",
            ),
            _option(
                "stop_after_images",
                scope="build",
                type_="bool",
                default=False,
                what_it_does=(
                    "Builds ONLY the keyframes (stage=images) and stops: review "
                    "them with studio inspect, mark bad scenes needs_redo, then "
                    "run build again to animate. No clips, foley, music, tts, "
                    "subtitles or assembly."
                ),
                when_to_use="GPU-budget sessions where you want to review keyframes before animating.",
                when_not_to_use="End-to-end builds you want finished in one run.",
            ),
        ],
        "audio_and_pacing": [
            _option(
                "music",
                scope="project",
                type_="command",
                default=None,
                what_it_does=(
                    "ACE-Step 1.5 renders an episode-original music bed from "
                    "music_mood (style tags) + music_lyrics (structure, default "
                    "'[Instrumental]'). The assembly prefers it over "
                    "assets/music/ and loops/trims it to the reel."
                ),
                when_to_use="Every episode that wants an original score instead of a stock bed.",
                when_not_to_use="Never use real copyrighted songs/artists in music_mood (security rule).",
                requires_workflow="ace_step_music",
            ),
            _option(
                "foley",
                scope="scene",
                type_="command",
                default=None,
                what_it_does=(
                    "MMAudio renders each scene's sfx_cue into per-clip foley; "
                    "when ANY scene has foley the WHOLE synthetic bed (whooshes "
                    "+ impacts) is dropped and foley owns the sound design."
                ),
                when_to_use="Action scenes with explicit sfx_cue; it replaces synthetic cut SFX.",
                when_not_to_use="h3_native episodes with native audio already in the clip.",
                requires_workflow="mmaudio",
            ),
            _option(
                "narration",
                scope="project",
                type_="command",
                default=None,
                what_it_does=(
                    "Qwen3-TTS voice-design renders 03_audio/scene_0X.wav per "
                    "narrated scene (language en/es/ja; ja is phoneticized to "
                    "hiragana/katakana). Trimmed of silence, guarded against "
                    "runaway loops."
                ),
                when_to_use="tts-engine episodes; the backbone of narration-driven reels.",
                when_not_to_use="h3_native episodes (native audio) — studio tts has nothing to render.",
            ),
            _option(
                "loudness",
                scope="assemble",
                type_="fixed",
                default="loudnorm=I=-14:TP=-1.5:LRA=11",
                what_it_does=(
                    "Broadcast-loudness normalization of the final mix (fixed, "
                    "not user-tunable) with music ducking under voice/foley."
                ),
                when_to_use="Always — it is the platform-safe delivery standard.",
                when_not_to_use="n/a (fixed).",
            ),
            _option(
                "native_audio_deharsh",
                scope="assemble",
                type_="command",
                default=False,
                what_it_does=(
                    "Softens MiniMax H3 native-audio harshness (sibilance and "
                    "brittle highs) BEFORE the final loudnorm: a gentle -2 dB "
                    "presence cut at 3.2 kHz plus a -4 dB high-shelf at "
                    "7.5 kHz. Loudness still lands on the same -14 LUFS "
                    "platform target."
                ),
                when_to_use="h3_native reels whose native track sounds sharp or brittle.",
                when_not_to_use="tts-engine reels (the voice is already clean) — the cut only dulls the mix.",
            ),
            _option(
                "trim_start_sec",
                scope="scene",
                type_="float",
                default=0.0,
                rng="0-5",
                what_it_does=(
                    "Assembly trim: seconds skipped from the head of the "
                    "scene's clip (video AND audio) — dead frames never reach "
                    "the reel and the subtitle alignment whispers the trimmed "
                    "window."
                ),
                when_to_use="Clips with dead lead-in frames (fade-in, static heads).",
                when_not_to_use="Clips that start on the action — trimming eats it.",
            ),
            _option(
                "trim_end_sec",
                scope="scene",
                type_="float",
                default=0.0,
                rng="0-5",
                what_it_does=(
                    "Assembly trim: seconds cut from the tail of the scene's "
                    "clip; the effective duration becomes "
                    "clip_dur - trim_start_sec - trim_end_sec. Trims that "
                    "would leave no playable clip are rejected at assembly."
                ),
                when_to_use="Clips with dead tail frames (freeze, drift after the beat).",
                when_not_to_use="The tail carries the scene's last beat — trimming cuts it.",
            ),
            _option(
                "action_pace_ratio",
                scope="scene",
                type_="float",
                default=1.0,
                rng="0.55-1.0",
                what_it_does=(
                    "Kinetic pacing: dialogue-free scenes (no narration_text "
                    "and no h3_script <d> tag) compress their clip duration to "
                    "duration_sec * action_pace_ratio, so fast action cuts land "
                    "tighter. Spoken scenes are NEVER compressed (lip-sync and "
                    "native H3 audio ride the rendered duration); 1.0 keeps the "
                    "historical duration."
                ),
                when_to_use="Pure-action scenes (slash volleys, chase beats) that need faster cuts.",
                when_not_to_use="Any narrated or h3_native dialogue scene — pacing would desync the voice.",
            ),
            _option(
                "impact_timestamps_sec",
                scope="scene",
                type_="list-of-float",
                default=[],
                what_it_does=(
                    "Impact FX: seconds — relative to the scene's CONTENT "
                    "start (black lead excluded) — where the assembly fires a "
                    "brightness flash (0.085 s) plus a 0.22 s micro-shake."
                ),
                when_to_use="Pinned hit moments (a slash landing, a reveal) that need a visual punch.",
                when_not_to_use="Ambient/dialogue scenes — flashes would cheapen them.",
            ),
            _option(
                "music_start_sec",
                scope="project",
                type_="float",
                default=0.0,
                rng=">=0",
                what_it_does=(
                    "Reactive score: seconds of SILENCE at the head of the "
                    "reel before the music bed starts (the bed is delayed, "
                    "faded in over 0.35 s and padded back to full duration)."
                ),
                when_to_use="Cold opens where the first seconds should ride dialogue/SFX alone.",
                when_not_to_use="Hook-driven reels — the bed from frame zero is the scroll-stopper.",
            ),
            _option(
                "music_volume",
                scope="scene",
                type_="float-or-null",
                default=None,
                rng="0-2",
                what_it_does=(
                    "Reactive score: per-scene music-bed gain override for "
                    "that scene's content window (acts that need a "
                    "louder/softer bed). None keeps the reel-wide bed gain."
                ),
                when_to_use="One act needs the score to swell or recede without touching the whole bed.",
                when_not_to_use="Uniform scoring — the project/CLI-wide gain already owns it.",
            ),
            _option(
                "black_lead_sec",
                scope="scene",
                type_="float",
                default=0.0,
                rng="0-2",
                what_it_does=(
                    "Seconds of black screen prepended to the scene before "
                    "its content starts (dip-to-black breathing room between "
                    "scenes); the scene audio is delayed and every downstream "
                    "offset shifts with it."
                ),
                when_to_use="Act breaks / time jumps that deserve a breath before the cut lands.",
                when_not_to_use="Buzzy pacing — tight cuts are the whole point there.",
            ),
            _option(
                "fade_in_sec",
                scope="scene",
                type_="float",
                default=0.0,
                rng="0-0.5",
                what_it_does=(
                    "Seconds of fade-in from black applied to the scene's "
                    "video track only (no duration change): 0.0 keeps hard "
                    "cuts, small values give dip-to-black transitions."
                ),
                when_to_use="Softening a scene entry without touching the timeline.",
                when_not_to_use="Hard-cut styles — the fade would read as a mistake.",
            ),
            _option(
                "foley_source",
                scope="build",
                type_="enum",
                values=["auto", "mmaudio", "h3"],
                default="auto",
                what_it_does=(
                    "Which sound-design source owns the foley bed: 'auto' "
                    "runs MMAudio when its workflow is installed and no H3 "
                    "native audio replaces it; 'mmaudio' always runs the "
                    "MMAudio pass; 'h3' never runs it (H3 native audio is "
                    "the foley source)."
                ),
                when_to_use="'auto' for normal builds; pin 'h3' on native-audio episodes.",
                when_not_to_use="'mmaudio' on h3_native episodes — it would double the sound design.",
                requires_workflow="mmaudio",
            ),
            _option(
                "no_music",
                scope="assemble",
                type_="bool",
                default=False,
                what_it_does=(
                    "Clean-audio build: skips the ACE-Step render AND the "
                    "music bed entirely (no real bed, no synthesized "
                    "drone/rain fallback) — the reel keeps its audio tracks "
                    "only."
                ),
                when_to_use="Dialogue/SFX-driven reels where any bed would muddy the mix.",
                when_not_to_use="Episodes that want a score — the bed is the emotional floor.",
            ),
        ],
    }


#: The production commands the assistant can drive (name -> one-liner).
_COMMANDS: dict[str, str] = {
    "new": "Scaffold an episode from an idea (Director writes the manifest).",
    "from-video": "Bloque 7: adapt a source video through Wan VACE (+ Bloque 8 VLM hints).",
    "refs": "Fetch official anime references into 00_refs/ (settei-first chain).",
    "cast": "Turn references into ultra-photorealistic live-action portraits (Qwen Edit).",
    "render": "Keyframes + clips (images/clips/all stages; --backend, --candidates, --hq, --scene).",
    "revise": "Director feedback loop: rewrite only the fields you complain about.",
    "tts": "Local narration synthesis (Qwen3-TTS voice design).",
    "music": "ACE-Step 1.5 episode-original music bed.",
    "foley": "MMAudio per-clip foley from sfx_cue.",
    "subtitles": "Word-level karaoke .ass subtitles (faster-whisper).",
    "assemble": "FFmpeg studio assembly (grade, ducking, loudnorm, subtitle burn, NVENC).",
    "build": "Run everything pending in order (render -> foley -> music -> tts -> subtitles -> assemble).",
    "pick": "Swap a Best-of-N winning candidate into the scene clip slot.",
    "continuum": "MiniMax H3 Continuum EZ: one long continuous reel from a timeline.",
    "upscale": "RealESRGAN x2 neural pass over rendered clips.",
    "validate": "Validate a project manifest against the schema + linter.",
    "inspect": "Show a project's scene/asset status table.",
    "upload": "Push the reel: TikTok inbox draft (default), or --platform youtube|all "
    "(YouTube Data API v3 resumable upload with --privacy/--category/--publish-at).",
    "auth-youtube": "Authorize YouTube via OAuth2 (loopback server) and store the local token.",
}


def _workflow_installed(name: str, helper: Callable[[], Path | None] | None) -> bool:
    """True when a workflow JSON is installed, via its comfy helper when one exists."""
    if helper is not None:
        return helper() is not None
    try:
        load_workflow(name)
    except (FileNotFoundError, ValueError):
        return False
    return True


def _workflow_report() -> dict[str, dict[str, Any]]:
    """Installed-vs-missing status for every workflow the catalog references."""
    checks: tuple[tuple[str, str, Callable[[], Path | None] | None], ...] = (
        ("qwen_edit", QWEN_WORKFLOW, None),
        ("z_image", Z_IMAGE_WORKFLOW, None),
        ("wan_i2v", WAN_WORKFLOW, None),
        ("wan_flf2v", WAN_FLF2V_WORKFLOW, flf2v_workflow_path),
        ("wan_vace", WAN_VACE_WORKFLOW, vace_workflow_path),
        ("minimax_h3_fl2va", MINIMAX_H3_WORKFLOW, minimax_h3_workflow_path),
        ("minimax_h3_ref2va", MINIMAX_H3_REF2VA_WORKFLOW, minimax_h3_ref2va_workflow_path),
        ("minimax_h3_continuum", CONTINUUM_WORKFLOW, continuum_workflow_path),
        ("depth_control", DEPTH_CONTROL_WORKFLOW, depth_control_workflow_path),
        ("ace_step_music", ACE_STEP_WORKFLOW, music_workflow_path),
        ("mmaudio", MMAUDIO_WORKFLOW, mmaudio_workflow_path),
        ("video_upscale", VIDEO_UPSCALE_WORKFLOW, video_upscale_workflow_path),
    )
    return {
        key: {"workflow": filename, "installed": _workflow_installed(filename, helper)}
        for key, filename, helper in checks
    }


def _service_report(settings: Settings) -> dict[str, dict[str, Any]]:
    """Fail-soft live pings to ComfyUI and Strata (2.0s timeout each).

    Never raises: an unreachable service is reported as ``reachable: false``
    with the error string, so the catalog is always usable offline.
    """
    services: dict[str, dict[str, Any]] = {}

    comfyui_url = settings.comfyui_url.rstrip("/")
    try:
        response = httpx.get(f"{comfyui_url}/system_stats", timeout=_SERVICE_TIMEOUT_SEC)
        services["comfyui"] = {
            "url": settings.comfyui_url,
            "reachable": response.status_code < 400,
            "status_code": response.status_code,
        }
    except Exception as exc:  # noqa: BLE001 -- fail-soft service probe
        services["comfyui"] = {"url": settings.comfyui_url, "reachable": False, "error": str(exc)}

    # ``LLM_BASE_URL`` points at the OpenAI-compatible API (``.../v1``) but
    # Strata's control plane lives at the SERVER ROOT: probe the root
    # ``/health`` first (the canonical probe), then the API ``/v1/models``,
    # then the bare root. A non-2xx/3xx answer falls through to the next.
    strata_base = settings.llm_base_url.rstrip("/")
    strata_root = _strata_server_root(settings.llm_base_url)
    strata_report: dict[str, Any] | None = None
    strata_error = ""
    for probe in (f"{strata_root}/health", f"{strata_base}/models", strata_root):
        try:
            response = httpx.get(probe, timeout=_SERVICE_TIMEOUT_SEC)
            if response.status_code < 400:
                strata_report = {
                    "url": settings.llm_base_url,
                    "root": strata_root,
                    "reachable": True,
                    "status_code": response.status_code,
                }
                break
            strata_error = f"HTTP {response.status_code}"
        except Exception as exc:  # noqa: BLE001 -- fail-soft service probe
            strata_error = str(exc)
    if strata_report is None:
        strata_report = {
            "url": settings.llm_base_url,
            "reachable": False,
            "error": strata_error,
        }
    services["strata"] = strata_report
    return services


def get_studio_capabilities(
    *,
    settings: Settings | None = None,
    check_services: bool = True,
) -> dict[str, Any]:
    """The full capability catalog: options, workflows, services and commands.

    Parameters
    ----------
    settings:
        Injected settings (tests); defaults to :func:`get_settings`.
    check_services:
        When True, fail-soft 2.0s pings to ComfyUI ``/system_stats`` and
        Strata ``/health`` (or root) add a ``services`` block. When False the
        catalog is pure static + filesystem reads — safe and instant.

    Returns a dict with the option categories (dialogue_engines,
    video_backends, h3_models, scene_routes, visual_presets,
    framing_and_subtitles, casting_and_continuity, quality_and_selection,
    audio_and_pacing),
    ``grade_looks`` (the human description of every ``grade_preset``),
    ``workflows`` (installed/missing per JSON), ``commands`` and — when
    ``check_services`` — ``services`` (Strata is probed at the SERVER ROOT,
    not under ``/v1``: the control plane lives there).
    """
    settings = settings or get_settings()
    catalog = _static_catalog()

    # Dynamic reads: style bibles ride the casting_and_continuity category.
    bibles = list_style_bibles()
    catalog["casting_and_continuity"].append(
        _option(
            "style_bible_bundled",
            scope="project",
            type_="list",
            default=None,
            values=bibles,
            what_it_does="Bundled numeric style bibles in assets/styles/ (loadable by name).",
            when_to_use="Pick one by name to bind the episode to a quantitative look contract.",
            when_not_to_use="When no bundled bible matches — write a custom .md and pass its path.",
        )
    )

    result: dict[str, Any] = {
        **catalog,
        "grade_looks": dict(_GRADE_LOOKS),
        "workflows": _workflow_report(),
        "commands": dict(_COMMANDS),
    }
    if check_services:
        result["services"] = _service_report(settings)
    return result