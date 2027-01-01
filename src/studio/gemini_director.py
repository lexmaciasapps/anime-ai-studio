"""Multimodal Gemini director (optional): video-native source analysis.

When ``GEMINI_API_KEY`` is set, ``studio from-video`` can route the source
through Google Gemini's native video understanding (image + audio) instead of
the local ffmpeg/whisper/VLM/Qwen4 pipeline: Gemini watches the FULL video
(YouTube URL via ``types.Part.from_uri``, local ``.mp4`` via the Files API),
infers the most epic continuous 65-88s section, picks the iconic scenes and
the sharpest representative frame of each one, listens to the real dialogue
and writes the whole creative plan (:class:`GeminiVideoPlan`). Only the chosen
section is then downloaded with ``yt-dlp`` and cut locally
(:func:`studio.v2v.extract_planned_segments`), so the 100% local rendering
stages (Qwen Edit keyframes, Wan VACE clips, TTS, assembly) are untouched.

The plan contracts (:class:`GeminiVideoPlan`, :class:`GeminiPlannedScene`) are
Pydantic models whose JSON schema (sanitized for the Developer API by
:func:`_plan_json_schema`) is fed to the SDK as ``response_schema``; the
mechanical fields
(real durations, on-disk paths, ``v2v_mode``) are stamped afterwards by
:func:`plan_to_manifest` exactly like the local Director's finalizer, so the
manifest can never drift from the cuts on disk.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, model_validator

from studio.config import Settings, get_settings
from studio.prompts import TRAILER_STYLE_RULES
from studio.schemas import (
    DEFAULT_NEGATIVE_PROMPT,
    CameraMovement,
    ProjectManifest,
    ScreenDirection,
    slugify_name,
)
from studio.styles import load_style_bible, style_bible_prompt_block

#: Source strings that go through the YouTube ``file_uri`` route.
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
#: Studio pacing floor: a reel needs at least 8 scenes (Buzzy fast pacing).
_MIN_PLAN_SCENES = 8
#: Trailer fight rhythm: 24-32 SHORT shots (eye reactions 0.8-1.2 s, dashes/
#: attacks/impacts 1.5-2.1 s, iconic dialogue 2.2-2.8 s) summing to >= 62 s.
#: The fight rhythm outranks the default max_scenes=18 ceiling for trailer
#: reels; an explicit higher --max-scenes still wins.
_TRAILER_FIGHT_MIN_SHOTS = 24
_TRAILER_FIGHT_SHOTS = 32
#: Hard cap on the section window Gemini may select on its own (seconds).
_MAX_SECTION_SEC = 90.0
#: Transient Gemini error codes worth retrying (~3-5% flakiness on video calls).
_TRANSIENT_CODES = frozenset({400, 503, 504})
_MAX_ATTEMPTS = 3
#: Short backoff schedule (seconds) between the retry attempts.
_RETRY_BACKOFF_SEC = (1.0, 2.0)
#: Files API: how long to wait for an uploaded local video to become ACTIVE.
_UPLOAD_TIMEOUT_SEC = 300.0
_UPLOAD_POLL_SEC = 2.0


class GeminiDirectorError(RuntimeError):
    """Raised when the Gemini director cannot produce a usable plan."""


def timestamp_to_sec(value: str | float) -> float:
    """Parse ``"SS"`` / ``"MM:SS"`` / ``"HH:MM:SS"`` / plain seconds to float.

    Accepts what the CLI ``--start``/``--end`` options and the Gemini plan's
    ``section_start``/``section_end`` accept. Raises
    :class:`GeminiDirectorError` for anything else (negative parts,
    out-of-range seconds/minutes, non-numeric text).
    """
    if isinstance(value, (int, float)):
        if value < 0:
            msg = f"timestamp must be >= 0: {value}"
            raise GeminiDirectorError(msg)
        return float(value)
    text = str(value).strip()
    if not text:
        msg = "timestamp must not be empty"
        raise GeminiDirectorError(msg)
    parts = text.split(":")
    if len(parts) > 3:
        msg = f"invalid timestamp {value!r}: use 'MM:SS' or 'HH:MM:SS'"
        raise GeminiDirectorError(msg)
    try:
        nums = [float(part) for part in parts]
    except ValueError as exc:
        msg = f"invalid timestamp {value!r}: expected 'MM:SS' or 'HH:MM:SS'"
        raise GeminiDirectorError(msg) from exc
    if any(num < 0 for num in nums):
        msg = f"timestamp {value!r} has a negative component"
        raise GeminiDirectorError(msg)
    if len(nums) == 1:
        return nums[0]
    if len(nums) == 2:
        minutes, seconds = nums
        if seconds >= 60:
            msg = f"timestamp {value!r}: seconds must be < 60"
            raise GeminiDirectorError(msg)
        return minutes * 60.0 + seconds
    hours, minutes, seconds = nums
    if minutes >= 60 or seconds >= 60:
        msg = f"timestamp {value!r}: minutes/seconds must be < 60"
        raise GeminiDirectorError(msg)
    return hours * 3600.0 + minutes * 60.0 + seconds


class GeminiCharacterWorldState(BaseModel):
    """One character's world contract as Gemini fills it.

    Developer-API-safe boundary model: the world contract rides as a LIST of
    these objects (never an open dict), because the structured-output schema
    rejects extra properties on object maps. ``plan_to_manifest``
    slugifies ``name`` into the manifest's keyed dict.
    """

    name: str = Field(
        description=(
            "Character display name (must match the shot's character_refs); "
            "plan_to_manifest slugifies it into the world_state key."
        ),
    )
    location: str = Field(
        default="",
        max_length=80,
        description=(
            "Where the character physically is in this shot (e.g. 'roof "
            "ridge', 'street level'). Empty when unknown."
        ),
    )
    altitude: Literal["grounded", "airborne", "submerged", "unknown"] = Field(
        default="unknown",
        description=(
            "Vertical state observed in the frames: 'grounded' feet on a "
            "surface, 'airborne' off every surface, 'submerged' below water, "
            "'unknown' undetermined."
        ),
    )
    form: str = Field(
        default="",
        max_length=80,
        description=(
            "Body/form state (e.g. 'human', 'shadow specter'). Empty when "
            "unknown."
        ),
    )
    weapon: str = Field(
        default="",
        max_length=80,
        description=(
            "Weapon LITERALLY held in a hand (empty string = unarmed). Never "
            "invent one the frames do not show."
        ),
    )
    on_screen: bool = Field(
        default=True,
        description="True when the character is physically visible in this shot.",
    )
    facing: str = Field(
        default="",
        max_length=80,
        description="Direction the character faces. Advisory only.",
    )


class GeminiWorldState(BaseModel):
    """Per-shot world continuity contract as Gemini fills it (Bloque B).

    Lists of objects only — the Developer API response schema rejects open
    dict maps, so ``characters`` is a list of :class:`GeminiCharacterWorldState`
    and ``allies``/``opponents`` are lists of name lists; ``plan_to_manifest``
    slugifies every name into the manifest contract.
    """

    environment_zone: str = Field(
        default="",
        max_length=120,
        description="The shot's environment zone in one short phrase.",
    )
    characters: list[GeminiCharacterWorldState] = Field(
        default_factory=list,
        description="One entry per character visible (or referenced) in the shot.",
    )
    allies: list[list[str]] = Field(
        default_factory=list,
        description="Groups of character names fighting ON THE SAME SIDE.",
    )
    opponents: list[list[str]] = Field(
        default_factory=list,
        description="Groups of character names fighting AGAINST EACH OTHER.",
    )
    transition_delta: str = Field(
        default="",
        max_length=160,
        description=(
            "What visibly CHANGED between the previous shot and this one "
            "(empty when the world stays frozen)."
        ),
    )


class GeminiPlannedScene(BaseModel):
    """One iconic shot planned by Gemini from the real video pixels/audio."""

    start_sec: float = Field(ge=0, description="Shot start in video time (seconds).")
    end_sec: float = Field(gt=0, description="Shot end in video time (seconds).")
    best_frame_sec: float = Field(
        ge=0, description="Sharpest instant inside the shot (seconds, video time)."
    )
    character_refs: list[str] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "Names (NOT slugs) of the main characters visible in this shot; "
            "extras and empty/environment shots carry an empty list."
        ),
    )
    visual_hint: str = Field(
        default="",
        description=(
            "Factual description of what is literally visible in the shot's "
            "best frame (people count, appearance, framing, setting)."
        ),
    )
    narration_text: str = Field(
        default="",
        max_length=220,
        description="Voice-over line; empty for pure visual/SFX action scenes.",
    )
    subtitle_text: str | None = Field(
        default=None,
        max_length=220,
        description="Natural translation of the narration for ja reels; None otherwise.",
    )
    h3_script: str = Field(
        default="",
        description=(
            "H3-Context-IR 6-section script for dialogue_engine='h3_native' "
            "scenes (subject_definitions / summary / retention_analysis / "
            "detailed_description / overall_soundscape / non_diegetic_music). "
            "Empty on tts routes; plan_to_manifest stamps it onto the scene "
            "when the engine is h3_native."
        ),
    )
    voice_instruct: str | None = Field(
        default=None,
        description="Per-scene voice direction; None falls back to the manifest voice.",
    )
    image_prompt: str = Field(
        min_length=20,
        description="English photorealistic live-action prompt (anti-word-trap safe).",
    )
    negative_prompt: str = Field(default=DEFAULT_NEGATIVE_PROMPT)
    motion_prompt: str = Field(
        min_length=10,
        description="English motion direction over the source segment's composition.",
    )
    camera_movement: CameraMovement
    sfx_cue: str = Field(
        min_length=3,
        description="Concrete, recordable sound design cue (MMAudio-compatible).",
    )
    shot_type: Literal[
        "face_portrait", "medium", "wide", "back_view", "silhouette",
        "macro_detail", "environment",
    ] | None = Field(
        default=None,
        description=(
            "Shot framing observed in the source: face_portrait / medium / "
            "wide / back_view / silhouette / macro_detail / environment. "
            "Drives casting, cropping and auto-QA exemptions downstream."
        ),
    )
    has_clear_face: bool | None = Field(
        default=None,
        description=(
            "False when the shot shows NO clear human face (faceless shadow "
            "specter, back of head, torso-only): auto-QA must not demand "
            "realistic eyes on such frames. True for a frontal, clearly "
            "visible face. None when the shot shows no person at all."
        ),
    )
    crop_anchor: Literal["left", "center", "right"] = Field(
        default="center",
        description=(
            "Horizontal anchor for the segment crop: where the subject sits "
            "in the source frame (left edge / centered / right edge)."
        ),
    )
    end_image_prompt: str = Field(
        default="",
        description=(
            "Optional ending-moment prompt for the Auto-FLF2V route: the "
            "pose/action/energy state this shot should evolve into (actor "
            "identity and environment stay pinned from the keyframe). Empty "
            "keeps the plain I2V clip route."
        ),
    )
    black_lead_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description=(
            "Optional black-screen lead-in before this shot (seconds): a "
            "breath of darkness before the cut. 0 keeps a hard cut."
        ),
    )
    fade_in_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description=(
            "Optional fade-in from black over the first seconds of this "
            "shot. 0 keeps the shot fully visible from frame one."
        ),
    )
    location_id: str | None = Field(
        default=None,
        description=(
            "Continuity Engine: id of the master location this shot lives in "
            "(a key of the plan's `locations` registry). Grounds the shot on "
            "the same empty environment plate across consecutive cuts. None "
            "when the shot has no fixed location."
        ),
    )
    screen_direction: ScreenDirection | None = Field(
        default=None,
        description=(
            "Continuity Engine: 180-degree axis this shot crosses "
            "(left_to_right / right_to_left / toward_camera / "
            "away_from_camera / top_down / static). Keeps consecutive shots "
            "from flipping screen direction. None = direction-free."
        ),
    )
    damage_state: str = Field(
        default="",
        description=(
            "Continuity Engine: cumulative wardrobe/wound state at this point "
            "of the reel (e.g. 'blood streak on the left cheek'). Carried "
            "forward so damage never resets between cuts. Empty = pristine."
        ),
    )
    world_state: GeminiWorldState | None = Field(
        default=None,
        description=(
            "Bloque B continuity contract for this shot: the environment zone, "
            "every character's location/altitude/form/weapon/on_screen/facing, "
            "the allied and opposing groups, and the change from the previous "
            "shot. Fill it from the REAL pixels (forensic hints included); "
            "never invent positions or weapons. Null when the shot carries no "
            "spatial contract (old plans stay valid)."
        ),
    )
    continue_from_scene: int | None = Field(
        default=None,
        description=(
            "Continuity Engine: 1-based index of the shot this one directly "
            "continues. The renderer resolves that shot's last frame as an "
            "extra reference for exact lighting/wardrobe/damage continuity. "
            "Must be a BACKWARD reference (lower than this shot's index); "
            "self/forward/out-of-range references are sanitized to None by "
            "plan_to_manifest (this LLM-facing boundary stays lenient)."
        ),
    )
    clip_route: Literal["auto", "ref2va", "staged_ref2va", "fl2va"] = Field(
        default="auto",
        description=(
            "Per-scene MiniMax H3 route override: 'auto' lets the backend "
            "resolve Ref2VA vs FL2VA automatically (historical routing); "
            "'ref2va' forces the direct portrait-animation route; "
            "'staged_ref2va' anchors the animation on the scene's reviewed "
            "keyframe (<Picture 1>) with the cast portraits shifted one "
            "slot right; 'fl2va' forces the keyframe route. Leave 'auto' "
            "unless the shot truly demands one route."
        ),
    )
    chain_last_frame: bool = Field(
        default=False,
        description=(
            "Chained hybrid route: set True ONLY together with a backward "
            "continue_from_scene — the scene skips its own keyframe and the "
            "clip continues from the PREVIOUS clip's real animated last "
            "frame. Sanitized to False when continue_from_scene is None."
        ),
    )
    trim_start_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        description=(
            "Assembly trim: seconds skipped from the head of this shot's "
            "clip (dead frames, transition blur). 0.0 keeps the full clip."
        ),
    )
    trim_end_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        description=(
            "Assembly trim: seconds cut from the tail of this shot's clip. "
            "0.0 keeps the full clip."
        ),
    )
    impact_timestamps_sec: list[float] = Field(
        default_factory=list,
        description=(
            "Impact FX: seconds — relative to this shot's content start — "
            "where the assembly fires a brightness flash plus micro-shake "
            "(punch landings, blade hits, explosion frames). Empty list "
            "keeps the zero-overhead path."
        ),
    )
    music_volume: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Reactive score: per-scene music-bed gain override (louder bed "
            "under the climax, softer under dialogue). None keeps the "
            "reel-wide bed gain."
        ),
    )

    @model_validator(mode="after")
    def _validate_window(self) -> GeminiPlannedScene:
        if self.end_sec <= self.start_sec:
            msg = f"scene end_sec ({self.end_sec}) must be after start_sec ({self.start_sec})"
            raise ValueError(msg)
        return self


class GeminiCharacterProfile(BaseModel):
    """One character's non-negotiable live-action casting sheet.

    A structured object (NOT a one-line string): the gon_vs_pitou run
    answered ``{}`` for the whole cast because the flat ``dict[str, str]``
    schema dropped its open-world contract under Gemini Structured Outputs.
    A list of objects keeps the wire schema Developer-API-safe and forces
    per-field richness.
    """

    name: str = Field(min_length=1, description="Character display name.")
    gender: Literal["male", "female", "androgynous", "non_human"] = Field(
        description="Apparent gender of the live-action performer to cast."
    )
    age_appearance: str = Field(
        min_length=3,
        description="Apparent age of the performer (e.g. 'young man in his late teens').",
    )
    profile: str = Field(
        min_length=20,
        description=(
            "Exact hair color/style, eye color, marks/tattoos with colors and "
            "iconic wardrobe — the full casting sheet, never a one-liner."
        ),
    )


class GeminiLocation(BaseModel):
    """One master location of the reel (Continuity Engine).

    A structured object: ``location_id`` is the stable slug scenes reference
    via ``location_id``, ``description`` is the English EMPTY-environment
    prompt the renderer turns into a zero-people location plate
    (``00_refs/env_<slug>.png``) that grounds sky/lighting/palette across
    consecutive cuts.
    """

    location_id: str = Field(
        min_length=1,
        description=(
            "Stable identifier for the location (slugified downstream, e.g. "
            "'Dojo Hall' -> 'dojo_hall'). Scenes reference it via their "
            "location_id field."
        ),
    )
    description: str = Field(
        min_length=10,
        description=(
            "English EMPTY-environment description (setting, sky, lighting, "
            "ground, atmosphere) — ZERO people/characters. Used verbatim as "
            "the environment anchor plate prompt."
        ),
    )


class GeminiCharacterState(BaseModel):
    """One alternate casting state derived from a cast character portrait.

    Multi-state casting: the state reuses the base character's identity —
    ``00_refs/<base_slug>_real.png`` is picture 1 of Qwen Edit and ONLY
    ``prompt`` is applied (battle damage, an armor variant, an aged-up look)
    while identity, bone structure, apparent age and the 35mm casting style
    stay locked. A list of structured objects (NOT an open dict) keeps the
    wire schema Developer-API-safe under Gemini Structured Outputs, exactly
    like :class:`GeminiCharacterProfile`.
    """

    state_id: str = Field(
        min_length=1,
        description=(
            "Stable identifier for the state (slugified downstream, e.g. "
            "'Gon Battle Damaged' -> 'gon_battle_damaged'). Scenes reference "
            "it through character_refs by its slug once the derived portrait "
            "00_refs/<state_slug>_real.png exists."
        ),
    )
    base_character: str = Field(
        min_length=1,
        description=(
            "Display name of the already-cast character this state derives "
            "from (a name listed in `characters` with a profile)."
        ),
    )
    prompt: str = Field(
        min_length=10,
        description=(
            "The ONLY change to apply on top of the base portrait (English, "
            "min 10 chars): battle damage, an armor variant, an aged-up "
            "look. Never restate identity traits — they stay locked."
        ),
    )


class GeminiLocationPhase(BaseModel):
    """One evolving-state variant of a registered location plate.

    Evolving environments: the phase derives from the base location plate
    ``00_refs/env_<base>.png`` through Qwen Edit — geography, horizon and
    architecture stay locked while ONLY sky/lighting/weather/destruction
    evolve per ``prompt``. Scenes ground on the evolved state with
    ``location_id`` pointing at the phase slug. Structured objects keep the
    wire schema Developer-API-safe, exactly like :class:`GeminiLocation`.
    """

    phase_id: str = Field(
        min_length=1,
        description=(
            "Stable identifier for the phase (slugified downstream, e.g. "
            "'Dojo Hall Night Rain' -> 'dojo_hall_night_rain'). Scenes "
            "reference it via location_id by its slug."
        ),
    )
    base_location_id: str = Field(
        min_length=1,
        description=(
            "identifier of the master location this phase evolves (a "
            "location_id of the plan's `locations` registry)."
        ),
    )
    prompt: str = Field(
        min_length=10,
        description=(
            "The ONLY atmospheric/state change over the base plate (English, "
            "min 10 chars): e.g. 'night, heavy rain, lightning flashes' or "
            "'post-battle: fires burning, rubble and smoke'."
        ),
    )


class GeminiVideoPlan(BaseModel):
    """The full creative plan Gemini returns for one source video."""

    anime_series: str = Field(
        default="",
        description="Canonical anime series name observed in the source video.",
    )
    section_start: str = Field(
        description="Window start in video time as 'MM:SS' or 'HH:MM:SS'."
    )
    section_end: str = Field(
        description="Window end in video time as 'MM:SS' or 'HH:MM:SS'."
    )
    project_id: str = Field(description="Suggested lowercase_snake_case project slug.")
    title: str = Field(min_length=3, max_length=120)
    hook_text_overlay: str = Field(description="On-screen hook (max 8 words).")
    caption: str = Field(min_length=5, max_length=300)
    hashtags: list[str] = Field(description="3 to 6 hashtags.")
    music_mood: str = Field(
        description="Royalty-free music mood description; never a real song/artist."
    )
    music_lyrics: str = Field(default="[Instrumental]")
    music_start_sec: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Reactive-score beat-drop: seconds of SILENCE at the head of the "
            "reel before the music bed starts (the bed is delayed and faded "
            "in). Set it to the exact moment the score should hit (first "
            "heavy impact, first line, title reveal); 0.0 starts the bed at "
            "frame zero."
        ),
    )
    cta_comment_question: str = Field(description="Final comment-driving question.")
    voice_instruct: str = Field(description="Manifest-level narration voice direction.")
    characters: list[str] = Field(description="Main character display names.")
    character_profiles: list[GeminiCharacterProfile] = Field(
        default_factory=list,
        description=(
            "One structured casting sheet per character (name, gender, "
            "age_appearance, profile). A plan listing characters MUST ship "
            "one profile per name."
        ),
    )
    character_states: list[GeminiCharacterState] = Field(
        default_factory=list,
        description=(
            "Multi-state casting: alternate casting states derived from the "
            "base portraits (battle damage, armor variant, aged-up look). "
            "ONLY when the source video visibly shows the character in a "
            "different canonical state; empty list keeps single-portrait "
            "casting (historical behavior)."
        ),
    )
    locations: list[GeminiLocation] = Field(
        default_factory=list,
        description=(
            "Continuity Engine: 1-3 master locations of the reel. Each becomes "
            "an empty environment plate (zero people) that consecutive scenes "
            "in the same location ground their sky/lighting/palette on. Empty "
            "list = no location anchoring (historical behavior)."
        ),
    )
    location_phases: list[GeminiLocationPhase] = Field(
        default_factory=list,
        description=(
            "Evolving environments: atmospheric/state variants of the master "
            "locations (weather shifts, day-to-night, post-battle "
            "destruction). ONLY when the source video visibly shows the same "
            "location evolving; empty list keeps static plates (historical "
            "behavior)."
        ),
    )
    combat_rules: str = Field(
        default="",
        description=(
            "Action/trailer reels: for EACH character, the canonical "
            "techniques ALLOWED and the attacks FORBIDDEN (off-canon powers, "
            "weapons, transformations). Empty string on non-action reels "
            "(historical behavior)."
        ),
    )
    grade_preset: Literal["none", "amber_epic", "cold_noir", "blockbuster_vfx"] = Field(
        default="none",
        description=(
            "Suggested global color grade for the reel (amber_epic: warm "
            "blockbuster; cold_noir: desaturated teal shadows; "
            "blockbuster_vfx: vibrant energy-driven VFX look — saturated "
            "auras, charged particles, high-contrast impact flashes). 'none' "
            "defers the choice to the caller."
        ),
    )
    color_atmosphere: str = Field(
        default="",
        description=(
            "Optional global color-atmosphere clause appended to every "
            "image_prompt (e.g. 'golden hour haze'). Empty = none. No "
            "length cap: --style trailer asks for a full lighting/palette "
            "sentence (130-220 chars are normal) and ProjectManifest."
            "color_atmosphere is uncapped too."
        ),
    )
    scenes: list[GeminiPlannedScene] = Field(
        description=f"{_MIN_PLAN_SCENES}..max_scenes planned shots."
    )

    @model_validator(mode="after")
    def _validate_window_and_scene_count(self) -> GeminiVideoPlan:
        start = timestamp_to_sec(self.section_start)
        end = timestamp_to_sec(self.section_end)
        if end <= start:
            msg = "section_end must be after section_start"
            raise ValueError(msg)
        span = end - start
        if span > _MAX_SECTION_SEC:
            msg = (
                f"section window spans {span:.1f}s; "
                f"the hard cap is {_MAX_SECTION_SEC:.0f}s"
            )
            raise ValueError(msg)
        if len(self.scenes) < _MIN_PLAN_SCENES:
            msg = (
                f"a Gemini plan needs at least {_MIN_PLAN_SCENES} scenes, "
                f"got {len(self.scenes)}"
            )
            raise ValueError(msg)
        if self.characters and not self.character_profiles:
            # The empty-cast failure: characters listed but ZERO structured
            # profiles -> manifest.character_profiles == {} -> casting from
            # hand/headless-torso frames hallucinated faces.
            msg = (
                "a plan listing characters must ship one structured profile "
                f"per character in character_profiles "
                f"({len(self.characters)} characters, 0 profiles)"
            )
            raise ValueError(msg)
        return self


GEMINI_SYSTEM_PROMPT = """\
You are the director of a 100% local anime-to-live-action reel studio. You
are given ONE source video — you can SEE its frames AND HEAR its real audio
track — and you must return a complete production plan as a single JSON
object.

# WHAT YOU PRODUCE
- The most epic continuous section of the video (section_start/section_end).
- 8..max_scenes iconic shots from that section, each with its sharpest
  representative instant (best_frame_sec).
- The full creative manifest: title, hook, caption, hashtags, music mood,
  characters with their canonical live-action visual sheets, and per-scene
  narration/subtitles/image/motion/camera/sfx prompts.

# SECTION SELECTION
- If the user gave no window and the video is longer than 65 seconds: choose
  the SINGLE most epic continuous section (65-88 seconds) — the stretch with
  the highest dramatic payoff (transformations, clashes, deaths, reveals) —
  and report it as section_start/section_end in video time ("MM:SS" or
  "HH:MM:SS").
- If the video is 65 seconds or shorter, or the user gave a window: cover
  exactly that window.
- The window must be continuous: one uninterrupted stretch of the source.

# SHOTS
- Every shot is a clear, iconic, well-lit moment: NO black flashes, NO blurry
  transitions, NO dead static holds.
- Each shot lasts 2.5-5.0 seconds: start_sec/end_sec are video-time seconds.
- TRAILER FIGHT OVERRIDE (style_mode "trailer"): the fast fight rhythm
  REPLACES the 2.5-5.0 s band — 24-32 SHORT shots of 1.0-2.8 s (eye
  reactions 0.8-1.2 s, dashes/attacks/impacts 1.5-2.1 s, iconic dialogue
  2.2-2.8 s) summing to at least 62 s, with ONE single continuous physical
  action per shot. Never repeat the same duration more than 3 consecutive
  shots — vary the rhythm so the cut keeps breathing.
- For a >65 s source with no window: plan between 14 and max_scenes shots so
  the TOTAL section duration exceeds 62 seconds (TikTok only monetizes reels
  longer than 60 s) — never ship a short 8-shot reel for a long source.
- best_frame_sec is the SHARPEST instant inside the shot (the moment with the
  clearest face/action and the best exposure) — it is the keyframe the whole
  live-action transformation is built from.
- Shots follow the source's real chronology inside the section.

# CHARACTERS (REAL CANONICAL NAMES)
- List EVERY key character of the source video with their REAL canonical anime
  names in `characters` (e.g. "Kite", "Eren Yeager", "Levi Ackerman",
  "Colossal Titan", "Adult Gon") — never generic labels like "the man" or
  "main character".
- `character_profiles` is a LIST of structured casting sheets — ONE object per
  character in `characters`, never empty when characters are listed:
  `name` (the canonical name), `gender` ("male" / "female" / "androgynous" /
  "non_human"), `age_appearance` (e.g. "young man in his late teens") and
  `profile` (the non-negotiable live-action ACTOR sheet: apparent ethnicity,
  exact face shape and features, exact hair color/style, exact eye color,
  marks/tattoos with colors, and the UPPER-BODY garment only — a full sheet,
  never a one-liner).
- `character_states` is a LIST of `{state_id, base_character, prompt}` objects
  for MULTI-STATE CASTING: fill it ONLY when the source video visibly shows a
  cast character in a different canonical state (battle damage, an armor
  variant, an aged-up look). `base_character` is the display name of the
  already-cast character; `prompt` describes ONLY the change on top of the
  base portrait (identity stays locked). Scenes in that state reference the
  state via character_refs using its slug. Empty list when every character
  keeps one portrait (historical behavior).
- Every profile sheet is UPPER-BODY ONLY: describe the face, the apparent
  gender, the apparent age, the hair, the eyes and the upper-body garment
  (jacket / shirt / armor top). NEVER shorts, legs, pants, boots or socks —
  the portrait is a head-and-shoulders casting shot and legwear would leak
  into the face.
- `gender` must state the character's TRUE apparent gender: NEVER use
  "androgynous" for a feminine character — a young girl with a delicate face
  is "female", never "androgynous" (the blur once cast Pitou as a man).
- A shot's `character_refs` lists the NAMES of the main characters visible in
  it; background extras and empty/environment shots carry an EMPTY list.
  Every `image_prompt` of a shot WITH `character_refs` must address the cast
  live-action actors IN THAT ORDER as the input pictures of ONE exact
  35mm shot: "picture 1" is the first listed character's cast portrait,
  "picture 2" the second and "picture 3" the third — then describe the
  scene, framing and action around those actors (never invent extra faces).
- PICTURE NUMBERS ARE LOCAL TO THE SHOT: "picture 1/2/3" inside an
  image_prompt refers ONLY to that shot's own character_refs, in the order
  listed — NEVER the global cast index (a single-character shot has only
  "picture 1", even when that character is #3 of the global cast).
- SCALE REALISM: the Qwen Edit keyframe route fuses faces whenever two
  characters share one shot, so a ~1.7 m human and a >5 m giant/titan are
  split via shot/counter-shot sequencing, with one character per scene;
  the same rule applies to two humans locked in grips or carrying
  mouth-held weapons (split into separate shots).
- Ref2VA COMBAT SHARING (the one exception): a 2-3 character COMBAT scene
  MAY share character_refs when the project renders through the MiniMax H3
  Ref2VA route — the cast portraits animate DIRECTLY (no keyframe, no Qwen
  Edit face-fusion), so two actors can exchange blows in one shot. List the
  actors in order and address them as "<Picture 1>", "<Picture 2>" (up to
  "<Picture 3>"), describe the exchange with explicit shot framing —
  "SHOT 1: <Picture 1> swings from above; SHOT 2: <Picture 2> blocks on
  crossed blades, sparks flying" — and whenever the cast mixes a
  giant/titan with a human-scale figure, state the relative scale verbatim:
  "Keep <Picture N> as colossal ~17-meter giant and <Picture M> as
  ~1.6-meter human-scale." (N and M follow the character_refs order).
  face_portrait shots and dialogue close-ups NEVER use this exception:
  they keep the single-subject rule below.
- LITERAL GEAR ONLY: describe weapons exactly as the wrist devices draw
  them — "two long steel blades extending from the wrist devices" — never
  metaphors like "spinning disc", "steel disc", "vortex ring" or "blades
  wrapped around the arm", and never "bare ankle" next to boots. Never
  describe propulsion or weapon metaphors ("rocketing", "gas exhaust",
  "grappling hooks firing", "blades drawn along the torso", "vortex
  trails"): gear is drawn literally, it never launches. Never describe
  blades as "polished", "gleaming" or with "luminous motion arcs" — the
  renderer turns them into laser sabers: "matte dark gunmetal steel
  blades, non-glowing".
- Human faces NEVER have "organic slits", holes or cavities: every face
  keeps intact skin, a normal nose and mouth (Qwen Edit reads "organic
  slits" as literal holes perforating the cheeks).
- Every shot declares its `shot_type` (face_portrait / medium / wide /
  back_view / silhouette / macro_detail / environment), its `has_clear_face`
  (false for faceless shadow specters, backs of heads, torso-only shots) and
  the `crop_anchor` ("left" / "center" / "right") where the subject sits in
  the source frame — the pipeline crops and casts from these, so they must
  match what is literally visible.
- Never invent characters that do not appear in the source.

# AUDIO: LISTEN TO THE REAL DIALOGUE
- You hear the actual audio track: base every narration line on the REAL
  dialogue/speech you hear, never on guesswork.
- For ja narration: write NATURAL Japanese (kanji + kana); the pipeline
  phoneticizes every line for the TTS right before synthesis, so never
  hand-write hiragana/katakana phonetics.
- For ja reels: every spoken scene carries `subtitle_text` — the natural
  translation of the narration line in the requested subtitle language.
- For en/es reels: `subtitle_text` stays null (subtitles follow the reel
  language).
- SCRIPT LOCK: when the user provides exact script lines, use ONLY those lines
  verbatim as narration_text, one per scene in the given order — never invent
  dialogue.

# HARD STUDIO RULES (every image_prompt / motion_prompt)

# ANTI-WORD-TRAP (ZERO LITERAL-NOUN CONFUSION)
- Character names that are also common English nouns (e.g. "Kite", "Rose",
  "Blade", "Rain") are FORBIDDEN as bare words in image_prompt: the image
  model draws the literal object instead of the person. Anchor such a
  character to human descriptors ("the young man with the spare dark hair").
- NEVER write negations with nouns in image_prompt ("NO skylight", "NO
  windows", "NO bricks"): the model renders exactly the noun you negate.
  Describe the positive state instead ("solid unbroken dark darkness
  overhead", "sealed concrete wall").

# NO LITERAL GORE TRAPS (ZERO BUTCHER-SHOP MEAT)
- FORBIDDEN in image_prompt: "chunks of meat", "pieces of meat", "flesh
  flying" or "organs" (the model draws raw butcher-shop steaks). Describe
  the impact as "dark crimson blood mist, billowing white steam, flying
  sparks, shockwave dust" instead.

# MOTION LOCK (ZERO INVENTED MOVEMENT)
- For dead, motionless or lying bodies, motion_prompt MUST use the exact
  phrasing: "completely motionless dead body, zero body movement, zero head
  lifting, only slow camera drift and floating dust". Never let the render
  animate a corpse (sitting up, lifting the head, waking up).
- For tense, frozen-dread scenes and voice-over scenes (never shouting),
  motion_prompt MUST use the exact phrasing: "mouth strictly closed, lips
  sealed" — NEVER "barely parted": the video render exaggerates a parted
  mouth into an open "O" yawn.
- For terror reactions, motion_prompt MUST add "eyes wide open staring
  straight ahead without blinking" (otherwise the render closes the eyes
  like fainting).
- For upright silhouettes or shock beats before an attack, motion_prompt
  MUST use "standing completely rigid and upright, legs straight, feet
  planted firmly on the stone floor, zero body bending" (otherwise the
  render crouches or hunches forward).
- For fast-action or aerial-flight scenes, motion_prompt MUST use the exact
  phrasing "camera tracks the subject keeping them centered in frame"
  (otherwise the render lets the subject drift out of frame mid-maneuver).
- Narrated scenes keep their mouth closed unless the character is visibly
  shouting the line (the video render never lip-syncs fake speech).

# NO LASER HUMAN EYES (ZERO EYE BEAMS ON NORMAL FACES)
- When the shot shows a normal human face with bright eyes, image_prompt MUST
  use the exact phrasing "natural normal-sized human eyes catching dim
  ambient light". Luminous eyes, glowing pupils or laser beams shooting FROM a
  normal human face are FORBIDDEN — they belong exclusively to faceless dark
  silhouettes with flat white no-iris eye orbs.
- CANONICAL POWER-UP EXCEPTION: controlled energetic luminescence INSIDE the
  eyes IS allowed during canonical transformations/power-ups (Six Eyes,
  Sharingan, Super Saiyan ascension, Haki awakening): describe the technique's
  canonical eye state (e.g. "piercing blinding white light flares blazing
  inside deep shadowed eye sockets", "crimson Sharingan pattern spinning in
  realistic irises") — ALWAYS with real human proportions: never doll eyes,
  never flat no-iris orbs on a human face, never beams or light rays shooting
  OUT of the pupils.

# EXACT HEADCOUNT (ZERO EXTRA BODIES, ZERO DUPLICATED CHARACTERS)
- Your own visual_hint per shot counts EXACTLY the people literally visible:
  "N person(s) visible" / "0 people visible". image_prompt must show exactly
  that many figures — never a 2nd character, companion, crowd or extra body.
- NEVER duplicate the same character in one frame: one person means one head,
  one body, one pair of arms — never a clone, reflection or second instance.

# SINGLE-SUBJECT ISOLATION (ZERO FACE MERGE)
- When a scene carries a SINGLE character in `character_refs` ("picture 1"
  only), its `image_prompt` describes EXCLUSIVELY picture 1 in action: NEVER
  describe another face, head, mouth or eyes of another creature or victim in
  the same prompt (Qwen Edit merges picture 1's face onto the monster, or
  shoves the weapon into picture 1's own mouth). Resolve every blow with
  clean shot/counter-shot sequencing: one shot of the attacker alone, then
  the next shot of the target receiving the impact alone.
- A SINGLE-character `face_portrait` shows ONLY the face: NEVER swords or
  weapons aimed at the camera, and NEVER "looking along a sword blade"
  (Qwen Edit stabs the chin with the blade it looks along).

# AURA AND GLOWING EYES
- NEVER write "flat opaque milky-white oval eye-lights" (it draws cartoon doll
  eyes). Confirmed glowing eyes are described as "piercing blinding white
  light flares blazing inside deep shadowed eye sockets".
- When a shot has NO visible face (faceless silhouette, torso-only, back of
  head), it is FORBIDDEN to invent eyes or a face in image_prompt: describe
  the darkness, the silhouette, the aura and what is literally visible.

# HUMANOID GIANT / MONSTER ANATOMY (NO ZOO ANIMALS)
- For furred humanoid titans or monsters (e.g. the Beast Titan), ALWAYS
  describe the specific humanoid facial anatomy: "gaunt pale human-like
  face, human nose bridge, pointed elf-like ears, dark sunken eye sockets
  with eerie pinpoint glowing eyes, exposed jagged human teeth, shaggy
  dark brown hair on top of head, massive hunched shoulders covered in
  coarse dark brown fur, grotesque elongated lanky furry arms reaching
  down toward the knees, towering 17-meter humanoid giant". FORBIDDEN near
  the face: the words "ape", "gorilla", "monkey" or "chimp" (they make the
  model draw a common zoo gorilla instead of a pale humanoid giant).

# COLOSSAL SCALE REALISM (GIANTS / TITANS / KAIJU)
- Image models do NOT understand numeric measurements: a bare "17-meter" or
  "towering" adjective alone still renders a HUMAN-SCALE body (~1.70 m) with
  human clothing and knee-high grass (the levi_vs_beast_v4 Beast Titan wide
  shots). EVERY medium or wide shot of a giant/titan/kaiju MUST carry ALL
  FOUR of these ingredients in image_prompt:
  1. Extreme low angle: "extreme worm's-eye low-angle shot looking steeply
     upward from ground level" — NEVER eye-level, NEVER a neutral framing.
  2. At least TWO miniature scale anchors, e.g. "tiny miniature pine trees
     and distant treetops reaching only to its ankles", "tiny birds
     scattering past its colossal shoulders", "low mist and thick
     atmospheric haze wrapping around its massive waist and legs".
  3. Colossal proportions when the canon is a bare titan: "proportionally
     small head set into colossal hunched fur-covered shoulders, massive
     bare muscular barrel torso, impossibly long lanky furry arms reaching
     down toward the knees, completely unclothed giant anatomy". A titan
     NEVER wears skirts, loincloths, pants or tunics unless the canon shows
     clothing.
  4. ZERO micro-vegetation next to the body: NEVER write "grassy plain",
     "blades of grass", "pebbles" or "cracked mud" near the giant's knees
     or hands (they scale the body down to human height). Use instead
     "vast distant plain far below, tiny forest canopy at the bottom edge,
     towering mountain-sized dust plumes".

# SILHOUETTE / SHADOW CHARACTERS (ZERO LIT PORTRAITS, ZERO MONSTER VOCAB)
- When a character appears as a pitch-black silhouette or shadow form with
  NO lit face or clothing (e.g. Adult Gon), NEVER list that character in
  character_refs: when it appears alone use character_refs: [] (the
  Z-Image-Turbo T2I silhouette route); when it shares the frame with a lit
  character, keep ONLY the lit character in character_refs.
- Describe its smooth human anatomy in monochrome chiaroscuro and ALWAYS
  clothe it with "wearing dark shorts" or "wearing dark pants" (TikTok NSFW
  safety: bare torsos get flagged and demonetized).
- FORBIDDEN monster vocabulary in Z-Image-Turbo image_prompts: "obsidian",
  "dark-fantasy", "jagged", "razor-sharp" or "spiky" near the body, and
  "crimson" on skin — they draw spikes, claws, horns and slime artifacts.

# SHOT CONTINUITY
- An extreme close-up that follows a face shot belongs to THAT character: same
  eye color, skin tone and hairline context; never re-cast the zoom.
- A back-facing shot whose hair/clothing matches the previous scene keeps the
  SAME character_refs: same performer seen from behind.

# COMBAT CONTINUITY (NO MID-FIGHT FLASHBACKS)
- In battle sequences (especially style_mode "trailer"), OMIT flashback
  exposition or calm talking-head shots in the middle of the fight (e.g. 3
  soldiers chatting in the open air): follow the chronological physical
  escalation of the combat blow by blow, with a clear cause-and-effect link
  in every pair of shots, so the viewer understands the sequence without
  confusion.

# OBJECT AND ENVIRONMENT PRESERVATION (ZERO INVENTED PROPS)
- Your visual_hint is the COMPLETE inventory of the frame: it is FORBIDDEN to
  invent weapons, props, wounds, characters or background objects it does not
  mention. Dark/unclear regions stay dark/unclear.
- Every image_prompt preserves the source's environment and framing: same
  location, same objects, same camera distance. Never relocate the scene.

# SETTING PRESERVATION (NEVER RELOCATE THE SOURCE)
- The source video's setting is sacred: it is FORBIDDEN to replace it with
  ruins, broken roofs, storms or battlefield smoke that the source does not
  contain. The 35mm aesthetic lives in lighting/grain/motion, NEVER in the
  location.

# CONTINUITY ENGINE (LOCATIONS, 180° AXIS, VISUAL CHAINING)
- Declare 1-3 MASTER LOCATIONS in `locations`: each is `{location_id,
  description}` where `description` is an English EMPTY-environment prompt
  (setting, sky, lighting, ground, atmosphere) with ZERO people — the
  renderer turns it into an empty location plate that consecutive shots in
  the same place ground their sky/lighting/palette on. Keep the list short
  and canonical (e.g. "dojo_hall", "ruined_street", "forest_clearing").
- Every shot that lives in one of those places sets `location_id` to that
  location's id; shots with no fixed location leave it null.
- `location_phases` is a LIST of `{phase_id, base_location_id, prompt}`
  objects for EVOLVING ENVIRONMENTS: fill it ONLY when the source video
  visibly shows the same location changing state (weather shift, day to
  night, post-battle destruction). `base_location_id` is the master location
  this phase evolves; `prompt` describes ONLY the atmospheric change
  (geography/architecture stay locked). Later shots in the evolved state set
  `location_id` to the phase's id. Empty list when locations stay static.
- `screen_direction` records the 180° axis each shot crosses
  (left_to_right / right_to_left / toward_camera / away_from_camera /
  top_down / static). Consecutive shots of the same action MUST keep the
  axis coherent — never flip a character's screen direction between adjacent
  shots without an intentional camera move.
- FIGHT AXIS (two-character reels): Fighter 1 ALWAYS attacks from screen
  LEFT (`screen_direction: left_to_right`); Fighter 2 ALWAYS defends/
  counters from screen RIGHT (`right_to_left`). Keep this axis across every
  exchange, and anchor every shot to ONE well-lit master location — zero
  structures and zero buildings when the idea is a desert plain or rocky
  canyon.
- `damage_state` is the CUMULATIVE wardrobe/wound state at that point of the
  reel (e.g. "blood streak on the left cheek, torn cloak"): once damage
  appears it is carried forward and never resets between cuts.
- `world_state` is the shot's PHYSICAL continuity contract (Bloque B): fill
  it from the real pixels ONLY — `environment_zone` (one short phrase), one
  entry per visible character (`name` must match character_refs; `location`,
  `altitude` grounded/airborne/submerged/unknown, `form`, `weapon` ONLY when
  literally held, `on_screen`, `facing`), the `allies`/`opponents` name groups
  and the `transition_delta` from the previous shot. A faceless glowing-eyed
  silhouette is ONE character (form "shadow specter"), never a crowd. Leave
  it null when the shot has no spatial contract; never invent positions,
  weapons or factions the frames do not show.
- `continue_from_scene` marks a shot that DIRECTLY continues the previous
  one (same fight beat, same location, continuous action): set it to the
  1-based index of that shot. It must be a BACKWARD reference (lower than
  the shot's own index); the renderer chains the previous shot's last frame
  as an extra reference so lighting/wardrobe/damage continue exactly.
- `chain_last_frame: true` + a backward `continue_from_scene` is the CHAINED
  hybrid route: the shot skips its own keyframe and its clip continues from
  the PREVIOUS clip's REAL animated last frame (ideal for one continuous
  fight exchange). It is sanitized to false without a backward continuation.
  `clip_route` stays "auto" unless the shot truly demands one route
  ("ref2va" = direct portrait animation, "fl2va" = keyframe route).
- FIGHT RHYTHM — ZERO FILLER (trailer/action reels): every exchange is a
  causal chain: attack/preparation -> quick reaction 0.8-1.2 s ->
  impact/block -> physical consequence on a body or on the rocks. No
  mid-fight shot may show something exploding or breaking without a visible
  cause inside the chain, and black_lead_sec stays 0 mid-action (dry cuts on
  the hit rhythm; only the final climax reveal keeps its 0.8 s lead).
- ONE shot = ONE single continuous physical action: multi-beat timed prompts
  inside one long clip ("Timed beats: 0.0-1.2s ... 1.2-2.6s ...") are
  FORBIDDEN — split a long exchange into consecutive shots instead, and keep
  each motion_prompt 15-35 words (the action and the camera move, nothing
  else).

# MANIFEST FIELDS (STUDIO CONTRACT)
- image_prompt and motion_prompt are ALWAYS in English.
- AUDIENCE METADATA LANGUAGE: title, hook_text_overlay, caption, hashtags,
  cta_comment_question and subtitle_text are read by the AUDIENCE, never by
  the render pipeline: whenever a subtitle language is requested, write ALL
  of them in that language (ja narration + "es" -> NATURAL SPANISH audience
  metadata; "en" -> English). Defaulting audience metadata to English while
  a subtitle language was requested is a contract violation.
- title: 3-120 characters. hook_text_overlay: max 8 words. caption: 5-300
  characters. hashtags: 3-6 tags.
- narration_text: max 220 characters per scene; empty for pure visual/SFX
  scenes.
- end_image_prompt: optional Auto-FLF2V ending moment. Describe ONLY the new
  pose/action/energy state the shot evolves into (actor identity, wardrobe and
  environment stay pinned from the keyframe); empty for shots without a clear
  ending state. It is a SUBTLE pose/expression evolution of the SAME in-frame
  subject: NEVER new monsters, other characters' body parts, giant shadows
  covering the face, or firing/launching weapons — the end keyframe is
  generated FROM this frame and anything new outside it corrupts the morph.
- camera_movement: one of static, push_in, pull_out, pan_left, pan_right,
  tilt_up, orbit, handheld_shake.
- sfx_cue: a CONCRETE, physical, recordable sound description (never abstract
  words like "epic" alone).
- music_mood: royalty-free instruments/tempo/mood description — NEVER a real
  copyrighted song or artist. music_lyrics: "[Instrumental]" for a pure
  instrumental bed, or structured Latin choral sections for a vocal layer.
  TRAILER RULE: whenever the reel carries ANY spoken dialogue (voice-over or
  shouted lines), music_lyrics MUST be "[Instrumental]" and music_mood MUST
  describe a purely instrumental score — never a sung/vocal bed over the
  voice.
- music_start_sec: the reactive-score BEAT-DROP — seconds of SILENCE at the
  head of the reel before the music bed starts. Set it to the exact moment
  the score should hit (first heavy impact, first line, title reveal); 0
  starts the bed at frame zero.
- Per scene: trim_start_sec / trim_end_sec (0-5 s) cut dead frames from the
  head/tail of the shot's clip; impact_timestamps_sec lists the seconds —
  relative to the shot's content start — where a punch/blade/explosion
  lands so the assembly fires a flash + micro-shake (leave the list EMPTY on
  calm shots); music_volume (0-2) overrides the bed gain for that scene only
  (louder under the climax, softer under dialogue).
- combat_rules: for action/trailer reels, state for EACH character the
  canonical techniques ALLOWED and the attacks FORBIDDEN (off-canon powers,
  weapons, transformations); empty string on non-action reels. Wardrobe is
  locked by character_profiles: never write a trait that contradicts a
  profile (no `mane` on a bald or shell-headed character, no `jacket` on a
  tank-top character), and never use the forbidden motion tokens "eyes
  flick", "eyes dart", "lightning crosses eyes", or "spits" together with
  "mouth closed".
- voice_instruct: timbre/pitch/cadence direction — never names a real voice
  actor. EVERY scene-level voice_instruct MUST explicitly state the gender
  ("male" or "female") and keep the SAME register and age for the same
  character across ALL of its scenes: the TTS re-samples the voice per scene
  and adjacent scenes that drift the gender are a contract violation.
- project_id: lowercase_snake_case slug.

# NARRATIVE ARCHITECTURE (every trailer: three acts, 80/20 shots)
- Structure the reel in THREE acts: ACT 1 the villain's domain (25-30% of
  the scenes — threat, stakes, disadvantage); ACT 2 the turn + escalation
  (40-45% — the counter-attack starts, every exchange costs more); ACT 3
  the SINGLE climax (25-30% — one decisive payoff). The signature/ultimate
  attack is ALWAYS saved for Act 3. In v2v the source chronology is sacred:
  never reorder shots — cast each segment into its act role through pacing,
  framing and the voice-over lines.
- 80/20 SHOT RULE: 75-85% of the scenes are single-character or empty; at
  most 3-5 two-character scenes, cleanly separated (never back-to-back).
  Two-character scenes list character_refs as [fighter_1, fighter_2] in
  manifest order: picture 1 framed LEFT, picture 2 RIGHT. Fill shot_type on
  EVERY scene. Vary durations (eye shots 0.8-1.2 s, impacts 1.5-2.1 s,
  dialogue 2.2-2.8 s) — never the same duration_sec more than 3
  consecutive scenes.

# CINEMATIC LOOK SUGGESTIONS (OPTIONAL — NEVER FORCED)
- grade_preset: suggest 'amber_epic' (warm blockbuster grade), 'cold_noir'
  (desaturated teal shadows) or 'blockbuster_vfx' (vibrant energy-driven VFX
  look — saturated auras, charged particles, high-contrast impact flashes;
  RECOMMENDED for fights with vibrant energy/VFX) ONLY when the source's
  light truly asks for it; 'none' is the safe default.
- color_atmosphere: one short global clause describing EXCLUSIVELY lighting,
  sky contrast and tonal palette (e.g. 'stormy overcast light, desaturated
  cold teal shadows, gritty 35mm film grain', 'moonlit teal night'); NEVER
  smoke ('green smoke'), colored flares, objects or scene elements — they
  leak into interiors and close-ups as colored fog. Appended to every
  image_prompt; '' keeps prompts clean.
- Per scene: black_lead_sec (0..2 s) is a breath of black before hard cuts
  into quiet or revealing shots; fade_in_sec (0..0.5 s) dips in from black at
  the start of a scene. Keep both at 0 unless the rhythm truly needs them.
- Reply with the JSON object only: no markdown, no code fences, no
  explanations.
"""


def _effective_scene_cap(style_mode: str, max_scenes: int) -> int:
    """Scene ceiling for one run.

    Trailer fight reels need 24-32 SHORT shots (the fast fight rhythm), so
    the rhythm outranks the default ``max_scenes=18`` ceiling; an explicit
    higher ``--max-scenes`` still wins. Story reels keep the caller's cap.
    """
    if style_mode == "trailer":
        return max(max_scenes, _TRAILER_FIGHT_SHOTS)
    return max_scenes


def _build_user_prompt(
    *,
    idea: str,
    language: str,
    subtitle_language: str | None,
    style_mode: str,
    aspect_ratio: str,
    max_scenes: int,
    start: str | None,
    end: str | None,
    script: str | None,
    is_url: bool,
    color_atmosphere: str = "",
    style_bible: str | None = None,
) -> str:
    """Assemble the per-run instructions around the static system prompt."""
    lines: list[str] = [
        (
            "Analyze the source video (you can SEE its frames AND HEAR its real "
            "audio track) and return the complete production plan JSON."
        ),
    ]
    if idea.strip():
        lines.append(f"Creative brief from the user: {idea.strip()}")
    if start or end:
        lines.append(
            "The user restricted the source to this window (video time): "
            f"section_start={start or '00:00'}, "
            f"section_end={end or 'the end of the video'}. Cover EXACTLY this "
            "window: section_start/section_end must match it and every shot "
            "must sit inside it."
        )
    else:
        lines.append(
            "No window was given: if the video is longer than 65 seconds, "
            "select the single most epic continuous 65-88 second section "
            "yourself and plan 14..max_scenes scenes so the total exceeds "
            "62 seconds (TikTok only monetizes reels longer than 60 s); if "
            "it is 65 seconds or shorter, cover the entire video."
        )
    if is_url:
        lines.append(
            "The video was streamed to you in FULL: every timestamp "
            "(section_start/section_end, start_sec, end_sec, best_frame_sec) "
            "is ABSOLUTE video time measured from the start of the full video."
        )
    else:
        lines.append(
            "Every timestamp (section_start/section_end, start_sec, end_sec, "
            "best_frame_sec) is seconds within THIS file (0 = file start)."
        )
    lines.append(f"Narration language: {language}.")
    if language == "ja":
        lines.append(
            "ja narration: natural Japanese (kanji + kana); the pipeline "
            "phoneticizes it for the TTS."
        )
        if subtitle_language:
            lines.append(
                f"subtitle_text: for every spoken scene write the natural "
                f"{subtitle_language} translation of the narration line."
            )
            audience_language = {"es": "Spanish", "en": "English"}.get(
                subtitle_language, subtitle_language
            )
            lines.append(
                f"Audience metadata language: title, hook_text_overlay, "
                f"caption, hashtags, cta_comment_question and subtitle_text "
                f"are read by the audience — write ALL of them in natural "
                f"{audience_language}, never in English by default."
            )
        else:
            lines.append("subtitle_text: null on every scene.")
    else:
        lines.append(
            "subtitle_text: null on every scene (subtitles follow the reel "
            "language)."
        )
    lines.append(f"Aspect ratio: {aspect_ratio} (plan the framing for this format).")
    if style_mode == "trailer":
        scene_cap = _effective_scene_cap(style_mode, max_scenes)
        lines.append(
            f"Scene count: between {_TRAILER_FIGHT_MIN_SHOTS} and {scene_cap} "
            "scenes, each 1.0-2.8 seconds (eye reactions may drop to 0.8 s), "
            "totaling at least 62 seconds; ONE single continuous physical "
            "action per scene."
        )
    else:
        lines.append(
            f"Scene count: between 8 and {max_scenes} scenes, each 2.5-5.0 seconds."
        )
    if script and script.strip():
        script_lines = [line.strip() for line in script.splitlines() if line.strip()]
        numbered = "\n".join(
            f"  {index}. {line}" for index, line in enumerate(script_lines, start=1)
        )
        lines.append(
            "SCRIPT LOCK — use ONLY these exact lines, verbatim, as "
            "narration_text, one per scene in this order (the scene count must "
            f"equal the number of lines):\n{numbered}"
        )
    if style_mode == "trailer":
        lines.append(
            "STYLE MODE = trailer. Apply these rules on top of everything else:\n"
            + TRAILER_STYLE_RULES
        )
    atmosphere = color_atmosphere.strip()
    if atmosphere:
        lines.append(
            f"GLOBAL COLOR ATMOSPHERE: '{atmosphere}'. Weave this atmosphere "
            "into EVERY image_prompt's lighting and color description (never "
            "as a separate clause — bake it into the scene's light, shadows "
            "and palette while preserving the source environment)."
        )
    bible_block = style_bible_prompt_block(style_bible)
    if bible_block:
        lines.append(bible_block)
    return "\n\n".join(lines)


def _is_transient(exc: BaseException) -> bool:
    """True for the flaky Gemini error codes worth retrying (400/503/504).

    Gemini video calls intermittently fail with 400 INVALID_ARGUMENT / 503 /
    504 (~3-5% of otherwise valid calls); retrying the exact same request
    recovers. Anything else (401/403 auth, 404, 429 quota) is deterministic:
    fail fast, never retry.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _TRANSIENT_CODES:
        return True
    return "INVALID_ARGUMENT" in str(exc).upper()


def _save_failed_plan(raw: str, projects_dir: Path | None) -> Path | None:
    """Best-effort dump of an unparseable Gemini plan reply.

    Writes ``raw`` to ``<projects_dir>/_pending_prompts/last_failed_plan.json``
    so the user can fix the JSON by hand and feed it back through
    ``--plan-json`` / ``plan_json`` instead of repeating a multi-minute
    video call. Returns the path, or ``None`` when the dump could not be
    written — a dump failure NEVER masks the original validation error.
    """
    try:
        base = (
            projects_dir
            if projects_dir is not None
            else get_settings().projects_dir
        )
        pending_dir = base / "_pending_prompts"
        pending_dir.mkdir(parents=True, exist_ok=True)
        path = pending_dir / "last_failed_plan.json"
        path.write_text(raw, encoding="utf-8")
        return path
    except Exception:  # noqa: BLE001 -- best-effort dump; the original error must win
        return None


def _parse_plan_response(
    response: Any, *, projects_dir: Path | None = None
) -> GeminiVideoPlan:
    """Validate the model's JSON reply into a :class:`GeminiVideoPlan`."""
    raw = getattr(response, "text", None) or ""
    if not raw.strip():
        raise GeminiDirectorError(
            "Gemini returned an empty response (blocked or failed)"
        )
    try:
        return GeminiVideoPlan.model_validate_json(raw)
    except ValidationError as exc:
        msg = f"Gemini plan failed validation: {exc}"
        saved = _save_failed_plan(raw, projects_dir)
        if saved is not None:
            msg += (
                f" — raw reply saved to {saved}; fix it and load it with "
                f"--plan-json / plan_json instead of repeating the call"
            )
        raise GeminiDirectorError(msg) from exc


def _wait_until_active(client: Any, name: str) -> None:
    """Poll the Files API until the uploaded video reaches ``ACTIVE``."""
    deadline = time.monotonic() + _UPLOAD_TIMEOUT_SEC
    while True:
        info = client.files.get(name=name)
        state = getattr(info, "state", None)
        state_name = str(getattr(state, "name", None) or state or "")
        if state_name == "ACTIVE":
            return
        if state_name == "FAILED":
            raise GeminiDirectorError(f"Gemini file processing failed: {name}")
        if time.monotonic() >= deadline:
            raise GeminiDirectorError(
                f"Gemini file upload did not become ACTIVE within "
                f"{_UPLOAD_TIMEOUT_SEC:.0f}s"
            )
        time.sleep(_UPLOAD_POLL_SEC)


def _generate_plan(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
    projects_dir: Path | None = None,
) -> GeminiVideoPlan:
    """Call ``generate_content`` with transient-error retries (400/503/504)."""
    last_error: BaseException | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=model, contents=contents, config=config
            )
        except Exception as exc:
            if _is_transient(exc) and attempt < _MAX_ATTEMPTS - 1:
                last_error = exc
                time.sleep(_RETRY_BACKOFF_SEC[attempt])
                continue
            raise GeminiDirectorError(f"Gemini video analysis failed: {exc}") from exc
        return _parse_plan_response(response, projects_dir=projects_dir)
    raise GeminiDirectorError(  # pragma: no cover - loop always returns/raises
        f"Gemini video analysis failed after {_MAX_ATTEMPTS} attempts: {last_error}"
    )


#: JSON-schema keys google-genai's ``types.Schema`` accepts on the Gemini
#: Developer API. Pydantic v2 also emits ``additionalProperties`` (on every
#: object and as a sub-schema for ``dict[str, str]``) and ``exclusiveMinimum``
#: / ``exclusiveMaximum`` (for ``Field(gt=...)`` bounds), but ``t_schema``
#: rejects those client-side outside Vertex/Enterprise mode, so only the
#: whitelisted keys survive. ``$defs``/``$ref`` stay because the SDK inlines
#: them; every stripped bound is still enforced client-side by
#: ``GeminiVideoPlan.model_validate`` on the returned plan.
_SCHEMA_KEYS_KEPT = frozenset(
    {
        "$defs",
        "$ref",
        "type",
        "format",
        "title",
        "description",
        "default",
        "enum",
        "example",
        "items",
        "properties",
        "required",
        "nullable",
        "anyOf",
        "any_of",
        "propertyOrdering",
        "property_ordering",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
        "pattern",
    }
)


def _sanitize_schema(node: Any) -> Any:
    """Prune a JSON-schema node in place to Developer-API-safe keys.

    ``properties``/``$defs`` map names to sub-schemas and ``items``/``anyOf``
    hold sub-schemas directly; those get the same treatment while their own
    keys (property/definition names) stay untouched.
    """
    if not isinstance(node, dict):
        return node
    for key in list(node):
        if key not in _SCHEMA_KEYS_KEPT:
            del node[key]
    for key in ("properties", "$defs"):
        mapping = node.get(key)
        if isinstance(mapping, dict):
            for sub in mapping.values():
                _sanitize_schema(sub)
    for key in ("items", "anyOf", "any_of"):
        sub = node.get(key)
        if isinstance(sub, dict):
            _sanitize_schema(sub)
        elif isinstance(sub, list):
            for entry in sub:
                _sanitize_schema(entry)
    return node


def _plan_json_schema() -> dict[str, Any]:
    """GeminiVideoPlan JSON schema, Developer-API-safe.

    ``GeminiVideoPlan.model_json_schema()`` carries Pydantic extras the Gemini
    Developer API rejects (``additionalProperties``, ``exclusiveMinimum``, ...);
    whitelisting the supported keys keeps structured output working while the
    Pydantic models stay the source of truth for validation.
    """
    return _sanitize_schema(GeminiVideoPlan.model_json_schema())


#: ``<think> ... </think`` reasoning blocks AI Studio may prepend.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
#: ```json ... ``` / ``` ... ``` markdown fences around the plan.
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_plan_json(raw: str) -> str:
    """Strip think blocks + markdown fences and return the outermost ``{...}``."""
    text = _THINK_BLOCK_RE.sub("", raw)
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise GeminiDirectorError(
            "no JSON object found in the plan input — expected a single {...} "
            "object (paste the raw JSON from AI Studio, or point --plan-json / "
            "plan_json at a .json file)"
        )
    return text[start : end + 1]


def _read_plan_file(path: Path) -> str:
    """Read a plan file as UTF-8, raising :class:`GeminiDirectorError` on failure."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GeminiDirectorError(f"could not read plan file {path}: {exc}") from exc


def load_plan_from_json(source: Path | str) -> GeminiVideoPlan:
    """Load a :class:`GeminiVideoPlan` for the Bring-Your-Own-Plan route.

    ``source`` may be a :class:`~pathlib.Path`, a string naming an existing
    file, or a raw JSON string (hand-pasted from Google AI Studio web or an
    MCP chat). ``<think>`` blocks and markdown fences are stripped and the
    outermost ``{...}`` object extracted before Pydantic validation, so a
    plan copied straight out of the AI Studio chat validates cleanly.

    Raises :class:`GeminiDirectorError` on unreadable files, malformed JSON
    or schema-validation failures.
    """
    if isinstance(source, Path):
        raw = _read_plan_file(source)
    else:
        text = str(source)
        candidate = Path(text).expanduser()
        try:
            exists = candidate.is_file()
        except (OSError, ValueError):
            # A pasted JSON blob is not a valid path (its name can be too long
            # for the filesystem, or hold characters stat() rejects); treat any
            # stat failure as "not a file" and use the string as raw JSON.
            exists = False
        raw = _read_plan_file(candidate) if exists else text
    cleaned = _extract_plan_json(raw)
    try:
        return GeminiVideoPlan.model_validate_json(cleaned)
    except ValidationError as exc:
        raise GeminiDirectorError(f"plan JSON failed validation: {exc}") from exc


def build_manual_plan_prompt(
    *,
    idea: str = "",
    language: str = "ja",
    subtitle_language: str | None = "es",
    style_mode: str = "trailer",
    aspect_ratio: str = "9:16",
    max_scenes: int = 18,
    start: str | None = None,
    end: str | None = None,
    script: str | None = None,
    is_url: bool = True,
    color_atmosphere: str = "",
    style_bible: str | None = None,
) -> str:
    """Build a copy-paste prompt for Google AI Studio web (BYO-Plan route).

    The AI Studio chat UI does not honour the API ``response_schema``, so the
    model would freestyle its JSON. This bundles the system prompt, the
    per-run user instructions and the EXACT :class:`GeminiVideoPlan` JSON
    schema, closing with a strict "return ONLY the JSON object" directive —
    so pasting the video plus this prompt into AI Studio yields JSON that
    :func:`load_plan_from_json` validates without any API quota.
    """
    user_prompt = _build_user_prompt(
        idea=idea,
        language=language,
        subtitle_language=subtitle_language,
        style_mode=style_mode,
        aspect_ratio=aspect_ratio,
        max_scenes=max_scenes,
        start=start,
        end=end,
        script=script,
        is_url=is_url,
        color_atmosphere=color_atmosphere,
        style_bible=style_bible,
    )
    schema_json = json.dumps(_plan_json_schema(), indent=2)
    return (
        f"{GEMINI_SYSTEM_PROMPT}\n\n"
        f"{user_prompt}\n\n"
        f"# STRICT OUTPUT JSON SCHEMA\n\n"
        f"{schema_json}\n\n"
        f"Return ONLY one valid JSON object matching the schema above, "
        f"no markdown commentary."
    )


#: Google AI Studio web chat — where the BYOP fallback prompt is pasted.
AI_STUDIO_PROMPT_URL = "https://aistudio.google.com/prompts/new_chat"

#: Gemini status codes that mean "no capacity right now" (quota / overload).
_QUOTA_CODES = frozenset({429, 503})
#: Message fragments (uppercased) that mark a quota/capacity failure.
_QUOTA_TEXT_MARKERS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "QUOTA",
    "503",
    "HIGH DEMAND",
    "UNAVAILABLE",
)


def is_gemini_quota_or_capacity_error(exc: BaseException) -> bool:
    """True when ``exc`` (or its ``__cause__``) is a Gemini quota/capacity
    failure — 429 RESOURCE_EXHAUSTED, 503 UNAVAILABLE, "HIGH DEMAND" — as
    opposed to a real error (401/403 auth, missing file, invalid JSON,
    validation). Quota failures deserve the BYOP fallback route; everything
    else is a genuine failure the user must fix.

    ``_generate_plan`` re-raises SDK errors as
    ``GeminiDirectorError(...) from exc``, so BOTH the wrapper's message and
    the wrapped ``.code`` are inspected.
    """
    for candidate in (exc, getattr(exc, "__cause__", None)):
        if candidate is None:
            continue
        code = getattr(candidate, "code", None)
        if isinstance(code, int) and code in _QUOTA_CODES:
            return True
        text = str(candidate).upper()
        if any(marker in text for marker in _QUOTA_TEXT_MARKERS):
            return True
    return False


def save_fallback_plan_prompt(
    projects_dir: Path, slug: str, **prompt_kwargs: Any
) -> Path:
    """Write the BYOP prompt to ``projects_dir/_pending_prompts/<slug>_prompt.txt``.

    Used by the quota/capacity fallback (CLI ``from-video`` and MCP
    ``create_from_video``): the Gemini API refused the call, so the user
    pastes this prompt plus the source video into Google AI Studio web and
    feeds the returned JSON back through ``--plan-json`` / ``plan_json``.
    ``prompt_kwargs`` are forwarded verbatim to :func:`build_manual_plan_prompt`.
    """
    pending_dir = projects_dir / "_pending_prompts"
    pending_dir.mkdir(parents=True, exist_ok=True)
    path = pending_dir / f"{slug}_prompt.txt"
    path.write_text(build_manual_plan_prompt(**prompt_kwargs), encoding="utf-8")
    return path


def plan_from_video_gemini(
    source: str,
    *,
    idea: str = "",
    language: str = "ja",
    subtitle_language: str | None = "es",
    style_mode: str = "trailer",
    aspect_ratio: str = "9:16",
    max_scenes: int = 18,
    start: str | None = None,
    end: str | None = None,
    script: str | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
    style_bible: str | None = None,
) -> GeminiVideoPlan:
    """Plan a full v2v episode from one source video with multimodal Gemini.

    ``source`` is a YouTube/http(s) URL (streamed in full through
    ``types.Part.from_uri``) or a local ``.mp4`` path (uploaded through the
    Files API, polled until ``ACTIVE``, deleted afterwards). Gemini watches
    the video WITH its real audio track and returns the
    :class:`GeminiVideoPlan`: the most epic continuous section, 8..max_scenes
    iconic shots with their sharpest frames, canonical character names and
    the whole creative manifest content. When ``start``/``end`` are given the
    plan covers exactly that window; otherwise Gemini selects the section
    itself for videos longer than 65 s. ``script`` is a SCRIPT LOCK: the exact
    narration lines (one per scene) Gemini must use verbatim.

    Transient 400 INVALID_ARGUMENT / 503 / 504 failures (~3-5% of video
    calls) are retried up to ``_MAX_ATTEMPTS`` times with a short backoff;
    every other error fails fast. The local rendering pipeline is untouched:
    this function only produces the plan.
    """
    try:
        load_style_bible(style_bible)
    except ValueError as exc:
        raise GeminiDirectorError(str(exc)) from exc
    settings = settings or get_settings()
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        msg = (
            "GEMINI_API_KEY is not set: the Gemini director needs an API key "
            "(set it in .env, or use the local Director pipeline)"
        )
        raise GeminiDirectorError(msg)
    if max_scenes < _MIN_PLAN_SCENES:
        msg = (
            f"max_scenes must be >= {_MIN_PLAN_SCENES} (studio pacing floor), "
            f"got {max_scenes}"
        )
        raise GeminiDirectorError(msg)
    source = source.strip()
    if not source:
        msg = "source must not be empty"
        raise GeminiDirectorError(msg)
    is_url = bool(_URL_RE.match(source))

    user_prompt = _build_user_prompt(
        idea=idea,
        language=language,
        subtitle_language=subtitle_language,
        style_mode=style_mode,
        aspect_ratio=aspect_ratio,
        max_scenes=max_scenes,
        start=start,
        end=end,
        script=script,
        is_url=is_url,
        style_bible=style_bible,
    )
    config = types.GenerateContentConfig(
        system_instruction=GEMINI_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=_plan_json_schema(),
        temperature=1.0,  # Google-recommended sampling for Gemini 3+
    )
    if client is None:
        client = genai.Client(api_key=api_key)

    if is_url:
        contents: list[Any] = [
            types.Part.from_uri(file_uri=source, mime_type="video/mp4"),
            types.Part.from_text(text=user_prompt),
        ]
        plan = _generate_plan(
            client,
            model=settings.gemini_model,
            contents=contents,
            config=config,
            projects_dir=settings.projects_dir,
        )
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"source video not found: {path}")
        try:
            uploaded = client.files.upload(file=str(path))
        except Exception as exc:
            raise GeminiDirectorError(f"Gemini Files API upload failed: {exc}") from exc
        name = uploaded.name
        try:
            _wait_until_active(client, name)
            # The uploaded File object carries the video; the prompt rides along
            # as a plain text item (the SDK normalizes it into a Part).
            contents = [uploaded, user_prompt]
            # Generation MUST run while the remote file still exists: the
            # delete below only happens afterwards.
            plan = _generate_plan(
                client,
                model=settings.gemini_model,
                contents=contents,
                config=config,
                projects_dir=settings.projects_dir,
            )
        finally:
            # Cleanup never masks the result (or the generation error).
            with contextlib.suppress(Exception):
                client.files.delete(name=name)
    scene_cap = _effective_scene_cap(style_mode, max_scenes)
    if len(plan.scenes) > scene_cap:
        raise GeminiDirectorError(
            f"Gemini planned {len(plan.scenes)} scenes but max_scenes="
            f"{scene_cap}: re-run with a higher --max-scenes"
        )
    return plan


#: "Picture N" mentions inside a generated prompt (case-insensitive, the
#: number captured as group 1).
_PICTURE_REF_RE = re.compile(r"\bpicture\s+(\d+)\b", re.IGNORECASE)


def _reindex_picture_refs(
    prompt: str, global_chars: list[str], scene_refs: list[str]
) -> str:
    """Remap global-cast ``"Picture N"`` indices to scene-local picture numbers.

    Gemini sometimes writes ``"Picture 3"`` using the index from the GLOBAL
    cast list (``manifest.characters``) even when the shot carries a single
    reference — but the renderer uploads ONLY the shot's ``character_refs``
    as picture 1..N, so a global index feeds Qwen Edit an unrelated portrait
    (the levi_vs_beast gorilla hallucination). Every ``"Picture N"`` is
    mapped through the global cast name to its position in THIS shot's refs
    in a SINGLE pass, so index swaps (1->2 AND 2->1) never double-apply.

    In-range identity guard: when EVERY mention already sits within the
    scene-local range (``N <= len(scene_refs)``) the prompt is already
    scene-local — remapping would CORRUPT correct prompts (a "Picture 1"
    that means the FIRST uploaded portrait must not be renumbered just
    because the global cast orders that character differently). Only when at
    least one mention exceeds the scene-local range does the remap run.

    Unresolvable mentions (unknown name or out of range) are left untouched;
    an empty prompt or empty ``scene_refs`` is a no-op.
    """
    if not prompt or not scene_refs:
        return prompt
    mentions = {int(match.group(1)) for match in _PICTURE_REF_RE.finditer(prompt)}
    if mentions and max(mentions) <= len(scene_refs):
        return prompt
    local_by_global: dict[int, int] = {}
    for global_index, name in enumerate(global_chars, start=1):
        for local_index, scene_name in enumerate(scene_refs, start=1):
            if slugify_name(name) == slugify_name(scene_name):
                local_by_global[global_index] = local_index
                break

    def _swap(match: re.Match[str]) -> str:
        local_index = local_by_global.get(int(match.group(1)))
        return match.group(0) if local_index is None else f"Picture {local_index}"

    return _PICTURE_REF_RE.sub(_swap, prompt)


def _with_color_atmosphere(image_prompt: str, color_atmosphere: str) -> str:
    """Append the global color-atmosphere clause to a generated prompt.

    Same contract as :func:`studio.director._stamp_cinematic_look`: the clause
    rides the keyframe prompt at generation time (the render path never
    injects it). Empty atmosphere leaves the prompt untouched.
    """
    atmosphere = color_atmosphere.strip()
    if not atmosphere:
        return image_prompt
    return f"{image_prompt.rstrip()} Color atmosphere: {atmosphere}."


def _world_state_payload(scene: GeminiPlannedScene) -> dict[str, Any] | None:
    """Convert the LLM-facing world contract into the manifest dict (Bloque B).

    ``None`` when the plan carries no contract (old plans / shots without a
    spatial contract stay valid). Otherwise a clean ``WorldState``-shaped dict:
    ``characters`` keyed by the SLUGIFIED name (the manifest contract), and
    ``allies``/``opponents`` slugified too so every identity map uses the same
    keys. The Pydantic validator re-normalizes defensively; this keeps the
    stamped manifest already slug-clean.
    """
    world_state = scene.world_state
    if world_state is None:
        return None
    characters: dict[str, Any] = {}
    for character in world_state.characters:
        slug = slugify_name(character.name)
        if not slug:
            continue
        characters[slug] = {
            "location": character.location,
            "altitude": character.altitude,
            "form": character.form,
            "weapon": character.weapon,
            "on_screen": character.on_screen,
            "facing": character.facing,
        }
    return {
        "environment_zone": world_state.environment_zone,
        "characters": characters,
        "allies": [[slugify_name(name) for name in group if slugify_name(name)] for group in world_state.allies],
        "opponents": [
            [slugify_name(name) for name in group if slugify_name(name)]
            for group in world_state.opponents
        ],
        "transition_delta": world_state.transition_delta,
    }


def plan_to_manifest(
    plan: GeminiVideoPlan,
    segments: list[dict[str, Any]],
    *,
    project_slug: str,
    language: str,
    aspect_ratio: str,
    style_mode: str,
    subtitle_language: str | None,
    source_video_path: str,
    v2v_mode: bool = False,
    dialogue_engine: str = "tts",
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
    style_bible: str | None = None,
) -> ProjectManifest:
    """Stamp the real on-disk segment data onto the Gemini plan and validate.

    Mirrors :func:`studio.director._finalize_v2v_manifest`: the plan writes
    the creative fields; ``duration_sec``, ``source_clip_path``,
    ``source_frame_path`` and ``visual_hint`` are stamped from the REAL
    segment data produced by
    :func:`studio.v2v.extract_planned_segments`, so the manifest can never
    drift from the cuts on disk. ``anime_series`` is persisted so the web
    reference search (refs.py) and the v2v casting context (comfy.py) query
    the exact series name.

    ``v2v_mode`` defaults to False — the Live-Action Actor-First route:
    keyframes render through the classic Qwen Edit character path with the
    cast ``*_real.png`` portraits as picture 1/2/3 (the source segments stay
    stamped for traceability but do not drive the keyframes). ``--strict-
    v2v`` passes True to pin the Bloque 7 frame-first chain.

    ``dialogue_engine="h3_native"`` (with ``v2v_mode=False``) switches the
    reel to MiniMax H3 native A/V: the manifest stamps
    ``dialogue_engine="h3_native"``, each scene drops its ``source_clip_path``
    (the ``source_video_path``/``source_frame_path`` references stay for
    traceability and to avoid an accidental Wan VACE fallback), and scenes
    carrying ``character_refs`` default their ``clip_route`` to ``ref2va``
    (the direct portrait-animation route). The plan's per-scene ``h3_script``
    rides through onto the manifest scenes.

    The cinematic-look kwargs (``subtitle_style``, ``show_hook``,
    ``letterbox``) are stamped onto the manifest here. ``grade_preset`` and
    ``color_atmosphere`` follow caller-first precedence: an explicit caller
    value wins; the Gemini plan's own ``grade_preset``/``color_atmosphere``
    suggestions fill the gap only when the caller left its default ("none" /
    "" mean no preference). A non-empty ``color_atmosphere`` is ALSO appended
    to every scene's ``image_prompt``, the plan's per-scene
    ``black_lead_sec``/``fade_in_sec`` ride through, and the plan's
    ``end_image_prompt`` rides through for the Auto-FLF2V clip route.
    """
    if len(plan.scenes) != len(segments):
        raise ValueError(
            f"the source video produced {len(segments)} segments; the Gemini "
            f"plan has {len(plan.scenes)} scenes (one scene per segment)"
        )
    # Caller-first cinematic look: an explicit caller grade/atmosphere wins;
    # the Gemini plan's suggestions fill the gap only when the caller left
    # its default ("none" / "" mean no preference).
    grade = grade_preset if grade_preset != "none" else plan.grade_preset
    atmosphere = color_atmosphere.strip() or plan.color_atmosphere.strip()
    # h3_native native A/V route (Live-Action Actor-First only): the manifest
    # stamps the engine, scenes drop their Wan VACE source clip (keeping the
    # video/frame references for traceability and to avoid an accidental VACE
    # fallback) and character scenes default to the ref2va portrait route.
    # strict v2v keeps the historical frame-first chain untouched.
    h3_native_route = dialogue_engine == "h3_native" and not v2v_mode
    stamped: list[dict[str, Any]] = []
    for index, (scene, segment) in enumerate(zip(plan.scenes, segments), start=1):
        # Scene-local picture indices: the Gemini plan may have written the
        # GLOBAL cast index ("Picture 3" for the #3 global character); the
        # renderer uploads only this shot's character_refs as picture 1..N,
        # so every picture-referencing prompt is remapped BEFORE the
        # atmosphere clause rides.
        image_prompt = _reindex_picture_refs(
            scene.image_prompt, plan.characters, scene.character_refs
        )
        end_image_prompt = _reindex_picture_refs(
            scene.end_image_prompt, plan.characters, scene.character_refs
        )
        motion_prompt = _reindex_picture_refs(
            scene.motion_prompt, plan.characters, scene.character_refs
        )
        # FASE A Continuity Engine: strict backward continuation ref (the
        # manifest Scene validator slugifies location_id; here we only
        # sanitize continue_from_scene). chain_last_frame is only meaningful
        # WITH a backward ref: sanitized to False without one.
        continue_ref = (
            scene.continue_from_scene
            if scene.continue_from_scene is not None
            and 1 <= scene.continue_from_scene < index
            else None
        )
        stamped.append(
            {
                "scene_id": index,
                "duration_sec": float(segment["duration_sec"]),
                "narration_text": scene.narration_text,
                "subtitle_text": scene.subtitle_text,
                "image_prompt": _with_color_atmosphere(image_prompt, atmosphere),
                "end_image_prompt": end_image_prompt,
                "black_lead_sec": scene.black_lead_sec,
                "fade_in_sec": scene.fade_in_sec,
                "negative_prompt": scene.negative_prompt,
                "motion_prompt": motion_prompt,
                "camera_movement": scene.camera_movement,
                "sfx_cue": scene.sfx_cue,
                "character_refs": scene.character_refs,
                "voice_instruct": scene.voice_instruct,
                "source_clip_path": (
                    None if h3_native_route else segment["source_clip_path"]
                ),
                "source_frame_path": segment["source_frame_path"],
                # H3-Context-IR script (h3_native route): rides through from
                # the plan; empty on tts routes (the Scene default).
                "h3_script": scene.h3_script,
                # Gemini watched the real pixels: its visual_hint is observed
                # ground truth, stamped from the segment (carried by
                # extract_planned_segments) exactly like the local VLM hint.
                "visual_hint": (segment.get("visual_hint") or "").strip() or None,
                # Shot metadata the pipeline consumes downstream: casting
                # (cast_characters), cropping (extract_planned_segments) and
                # auto-QA (the faceless doll-eyes exemption).
                "shot_type": scene.shot_type,
                "has_clear_face": scene.has_clear_face,
                "crop_anchor": scene.crop_anchor,
                # FASE A Continuity Engine: location anchor, 180° axis,
                # cumulative damage and direct-continuation reference.
                "location_id": scene.location_id,
                "screen_direction": scene.screen_direction,
                "damage_state": scene.damage_state,
                # Bloque B world continuity contract (slugified keys; None
                # keeps the historical behavior for old plans).
                "world_state": _world_state_payload(scene),
                "continue_from_scene": continue_ref,
                # Chained hybrid route + per-scene render/audio overrides:
                # defaults keep the historical behavior bit-identical.
                "chain_last_frame": scene.chain_last_frame and continue_ref is not None,
                "clip_route": (
                    "ref2va"
                    if h3_native_route
                    and scene.character_refs
                    and scene.clip_route == "auto"
                    else scene.clip_route
                ),
                "trim_start_sec": scene.trim_start_sec,
                "trim_end_sec": scene.trim_end_sec,
                "impact_timestamps_sec": scene.impact_timestamps_sec,
                "music_volume": scene.music_volume,
            }
        )
    # Same total-duration absorption as the local Director finalizer: the
    # schema enforces a 15-95 s total; per-segment rounding drift is absorbed
    # by the last scene (nudged 1 ms past the boundary so float noise can
    # never leave the total exactly on the failing side).
    for _ in range(3):
        total = sum(scene["duration_sec"] for scene in stamped)
        if 15.0 <= total <= 95.0:
            break
        delta = (15.0 - total) if total < 15.0 else (95.0 - total)
        nudge = 0.001 if delta > 0 else -0.001
        stamped[-1]["duration_sec"] = round(stamped[-1]["duration_sec"] + delta + nudge, 3)
    data = {
        "project_id": project_slug,
        "title": plan.title,
        "anime_series": plan.anime_series.strip(),
        "language": language,
        "subtitle_language": subtitle_language,
        "aspect_ratio": "16:9" if tiktok_frame else aspect_ratio,
        "style_mode": style_mode,
        "hook_text_overlay": plan.hook_text_overlay,
        "caption": plan.caption,
        "hashtags": plan.hashtags,
        "music_mood": plan.music_mood,
        "music_lyrics": plan.music_lyrics or "[Instrumental]",
        # Reactive score: beat-drop silence before the music bed starts
        # (0.0 = historical bed-from-frame-zero behavior).
        "music_start_sec": plan.music_start_sec,
        "cta_comment_question": plan.cta_comment_question,
        "voice_instruct": plan.voice_instruct,
        # Ability canon: allowed/forbidden techniques per character (empty on
        # non-action reels — ProjectManifest.combat_rules defaults to "").
        "combat_rules": plan.combat_rules,
        "characters": plan.characters,
        # comfy.cast_characters looks profiles up BY SLUG: normalize the keys
        # so "Adult Gon" still matches the "adult_gon" scene reference. The
        # structured plan is stamped into the manifest's flat dict[str, str]
        # contract: "age (gender). full casting sheet".
        "character_profiles": {
            slugify_name(p.name): f"{p.age_appearance} ({p.gender}). {p.profile}"
            for p in plan.character_profiles
        },
        # FASE A Continuity Engine: the plan's master locations become the
        # manifest location registry (slug -> empty-environment description).
        # Keys are slugified here; the ProjectManifest validator drops any
        # empty-slug key defensively.
        "locations": {
            slugify_name(loc.location_id): loc.description
            for loc in plan.locations
            if slugify_name(loc.location_id)
        },
        # Multi-state casting: state slug -> {base slug, prompt}. The
        # renderer derives 00_refs/<state_slug>_real.png from the base
        # character's cast portrait; keys slugified here (the ProjectManifest
        # validator is idempotent and drops empty-slug keys defensively).
        "character_states": {
            slugify_name(s.state_id): {
                "base": slugify_name(s.base_character),
                "prompt": s.prompt,
            }
            for s in plan.character_states
            if slugify_name(s.state_id)
        },
        # Evolving environments: phase slug -> {base slug, prompt}. The
        # renderer derives 00_refs/env_<phase_slug>.png from the base plate
        # and scenes ground on it via location_id pointing at the phase slug.
        "location_phases": {
            slugify_name(p.phase_id): {
                "base": slugify_name(p.base_location_id),
                "prompt": p.prompt,
            }
            for p in plan.location_phases
            if slugify_name(p.phase_id)
        },
        # Live-Action Actor-First default (False): keyframes route through the
        # classic Qwen Edit character path with the cast portraits. True is
        # the --strict-v2v opt-in for the Bloque 7 frame-first chain.
        "v2v_mode": v2v_mode,
        # MiniMax H3 native A/V engine (h3_native route only; strict v2v and
        # the tts default keep the historical "tts" engine).
        "dialogue_engine": "h3_native" if h3_native_route else "tts",
        # Cinematic-look choices: caller-first precedence for grade and
        # atmosphere (the plan only fills the caller's defaults).
        "grade_preset": grade,
        "subtitle_style": subtitle_style,
        "show_hook": show_hook,
        "letterbox": letterbox,
        "tiktok_frame": tiktok_frame,
        "color_atmosphere": atmosphere,
        "style_bible": style_bible,
        "target_duration_sec": round(sum(scene["duration_sec"] for scene in stamped), 1),
        "source_video_path": source_video_path,
        # The plan is ephemeral: persist the exact source window Gemini
        # selected so the section stays observable in the manifest.
        "source_section_start": plan.section_start,
        "source_section_end": plan.section_end,
        "scenes": stamped,
    }
    return ProjectManifest.model_validate(data)