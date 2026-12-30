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
        "scene_routes": [
            _option(
                "clip_route",
                scope="scene",
                type_="enum",
                values=["auto", "ref2va", "fl2va"],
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
                values=["auto", "ref2va", "fl2va"],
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
                values=["auto", "ref2va", "fl2va"],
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
                what_it_does="Burned-in subtitle look: word-level karaoke, clean cinema lines, or none.",
                when_to_use="karaoke for high-energy reels; cinema for dialogue-driven trailers; none for silent/VFX cuts.",
                when_not_to_use="When the audience reads diegetic text in-frame already.",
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
    video_backends, scene_routes, visual_presets, framing_and_subtitles,
    casting_and_continuity, quality_and_selection, audio_and_pacing),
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