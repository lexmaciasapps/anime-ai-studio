"""Pydantic v2 data contracts for episode projects (the single source of truth)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

CameraMovement = Literal[
    "static",
    "push_in",
    "pull_out",
    "pan_left",
    "pan_right",
    "tilt_up",
    "orbit",
    "handheld_shake",
]

AssetStatus = Literal["pending", "rendered", "approved", "needs_redo"]

ScreenDirection = Literal[
    "left_to_right",
    "right_to_left",
    "toward_camera",
    "away_from_camera",
    "top_down",
    "static",
]

DEFAULT_NEGATIVE_PROMPT = (
    "anime, cartoon, 2d, 3d render, cgi, illustration, painting, drawing, watermark, "
    "signature, logo, text, letters, words, subtitles, black bars, letterbox, borders, "
    "blurry, low quality, low resolution, deformed, disfigured, bad anatomy, extra limbs, "
    "extra fingers, mutated hands, plastic skin, oversaturated, doll-like face, "
    "camera, cinema camera, tripod, film crew, production equipment"
)

_PROJECT_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")
_MAX_HOOK_WORDS = 8
_MIN_HASHTAGS = 3
_MAX_HASHTAGS = 6
_MIN_SCENES = 4
#: h3_native multi-shot blocks carry whole beats (up to 15 s each), so a
#: native reel needs fewer cuts than a tts reel to tell the story.
_H3_NATIVE_MIN_SCENES = 2
_MIN_TOTAL_DURATION = 15.0
_MAX_TOTAL_DURATION = 95.0
_MAX_CHARACTER_REFS = 3


def slugify_name(name: str) -> str:
    """Normalize a character name to a lowercase underscore slug.

    ``"Ryomen Sukuna"`` -> ``"ryomen_sukuna"``; ``"  Megumi  Fushiguro! "`` ->
    ``"megumi_fushiguro"``. Non-alphanumeric runs collapse to a single underscore.
    """
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def slug_from_idea(idea: str, max_words: int = 5, fallback: str = "from_video") -> str:
    """Derive a short project slug from a free-form idea (Bloque 7 from-video).

    ``"Pain destroys Konoha again"`` -> ``"pain_destroys_konoha_again"``
    (capped at ``max_words`` words). Returns ``fallback`` when the idea yields
    no alphanumeric words at all.
    """
    slug = slugify_name(idea)
    if not slug:
        return fallback
    return "_".join(slug.split("_")[:max_words])


class CharacterWorldState(BaseModel):
    """One character's physical continuity contract inside a single scene.

    Bloque B anti-hallucination: every field is a short factual token the
    linter and the detailed clip auditor compare the prompts against. Nothing
    here is generated into the render by itself — the contract only CONSTRAINS
    what the prompts may say.
    """

    location: str = Field(
        default="",
        max_length=80,
        description=(
            "Where the character physically is in this scene (e.g. 'roof "
            "ridge', 'street level', 'underwater'). Empty when unknown."
        ),
    )
    altitude: Literal["grounded", "airborne", "submerged", "unknown"] = Field(
        default="unknown",
        description=(
            "Vertical state: 'grounded' feet on a surface, 'airborne' flying/"
            "jumping/falling, 'submerged' below water, 'unknown' undetermined "
            "(the linter never flags an unknown altitude)."
        ),
    )
    form: str = Field(
        default="",
        max_length=80,
        description=(
            "Body/form state (e.g. 'human', 'shadow specter', 'half-transformed'). "
            "Empty when unknown."
        ),
    )
    weapon: str = Field(
        default="",
        max_length=80,
        description=(
            "Weapon the character ACTUALLY holds (empty string = unarmed). The "
            "equipment rule flags any positive weapon token in the prompts that "
            "no armed character's contract accounts for."
        ),
    )
    on_screen: bool = Field(
        default=True,
        description=(
            "True when the character is physically visible in this scene. "
            "False characters must never appear in character_refs or the "
            "prompts (offscreen_character_in_refs rule)."
        ),
    )
    facing: str = Field(
        default="",
        max_length=80,
        description=(
            "Direction the character faces (e.g. 'toward camera left'). "
            "Advisory only; no linter rule flags it."
        ),
    )


class WorldState(BaseModel):
    """Per-scene world continuity contract (Bloque B).

    The single source of truth for WHERE every character is, WHAT they hold
    and WHO fights WHO in one scene. The linter cross-checks the scene's
    prompts against it (four error rules), the forensic multi-frame VLM pass
    feeds it from the real source pixels, and the detailed clip auditor judges
    the rendered clip against it. ``None`` on a :class:`Scene` keeps the
    historical behavior: old manifests load unchanged and every world-state
    rule is a no-op.
    """

    environment_zone: str = Field(
        default="",
        max_length=120,
        description=(
            "The scene's environment zone in one short phrase (e.g. 'ruined "
            "rooftop, night rain'). Empty when unknown."
        ),
    )
    characters: dict[str, CharacterWorldState] = Field(
        default_factory=dict,
        description=(
            "One entry per character present (or referenced) in the scene, "
            "keyed by the SLUGIFIED character name (:func:`slugify_name`). "
            "A before-validator slugifies non-slug keys defensively (empty "
            "slugs are dropped) so the same character always maps to the "
            "same key."
        ),
    )
    allies: list[list[str]] = Field(
        default_factory=list,
        description=(
            "Groups of character slugs fighting ON THE SAME SIDE (one list per "
            "allied group). A slug appearing in BOTH allies and opponents is a "
            "friendly_fire_contradiction linter error."
        ),
    )
    opponents: list[list[str]] = Field(
        default_factory=list,
        description=(
            "Groups of character slugs fighting AGAINST EACH OTHER (one list "
            "per opposing group)."
        ),
    )
    transition_delta: str = Field(
        default="",
        max_length=160,
        description=(
            "What CHANGED between the previous scene and this one (e.g. 'Gon's "
            "coat torn, sword broken'). The ONLY permitted change between "
            "consecutive scenes; empty keeps the world frozen."
        ),
    )

    @field_validator("characters", mode="before")
    @classmethod
    def _slugify_character_keys(cls, value: Any) -> Any:
        """Normalize the characters dict keys to slugs (defensive)."""
        if not isinstance(value, dict):
            return value
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            slug = slugify_name(str(key))
            if slug:
                normalized[slug] = item
        return normalized


class Scene(BaseModel):
    """One shot of the vertical reel, from script to final clip."""

    scene_id: int = Field(ge=1, description="Sequential scene number, starting at 1.")
    duration_sec: float = Field(
        ge=0.8,
        le=15.0,
        description=(
            "Shot duration in seconds (min 0.8 for micro reaction cuts; "
            "Buzzy AI fast pacing: 1.5-2.8s sweet spot). The MiniMax H3 "
            "multi-shot route accepts native blocks up to 15.0s; the Wan 2.2 "
            "routes still render one pass per <=6.0s scene."
        ),
    )
    narration_text: str = Field(
        default="",
        max_length=220,
        description="Voice-over line; may be empty for pure visual/SFX impact scenes.",
    )
    subtitle_text: str | None = Field(
        default=None,
        max_length=220,
        description=(
            "Exact on-screen subtitle for scenes whose narration is in another "
            "language (e.g. Japanese narration subtitled in English); None keeps "
            "the whisper word-by-word transcript as the subtitle source."
        ),
    )
    image_prompt: str = Field(
        min_length=20,
        description=(
            "English photorealistic live-action prompt for Z-Image-Turbo / FLUX: subject, "
            "realistic wardrobe, cinematic lighting, 85mm/35mm lens, skin texture. "
            "Never mention 'anime style'."
        ),
    )
    negative_prompt: str = Field(
        default=DEFAULT_NEGATIVE_PROMPT,
        description="Anti-2D/cartoon/watermark/black-bars guard for image generation.",
    )
    motion_prompt: str = Field(
        min_length=10,
        description="English motion direction for Wan 2.2 / LTX-2.5 image-to-video.",
    )
    camera_movement: CameraMovement
    sfx_cue: str = Field(
        min_length=3,
        description="Sound design cue, e.g. 'heavy rain, distant thunder, low bass impact'.",
    )
    h3_script: str = Field(
        default="",
        description=(
            "Verbatim MiniMax H3 H3-Context-IR script for this scene, used ONLY "
            "when the manifest runs dialogue_engine='h3_native': when filled it "
            "is sent to H3 exactly as written (must respect the three official "
            "fields integrated_multimodal_description / overall_soundscape / "
            "non_diegetic_music and the <d>[...]</d> dialogue tags). Empty keeps "
            "the automatic prompt build."
        ),
    )
    character_refs: list[str] = Field(
        default_factory=list,
        max_length=_MAX_CHARACTER_REFS,
        description=(
            "Slugs (lowercase/underscore) of the characters appearing in this scene, "
            "referenced as picture 1/2/3 in image_prompt; at most 3."
        ),
    )
    seed: int | None = Field(
        default=None,
        description="Deterministic seed used for this scene's image/clip generation.",
    )
    image_status: AssetStatus = "pending"
    clip_status: AssetStatus = "pending"
    audio_status: AssetStatus = "pending"
    foley_status: AssetStatus = "pending"
    image_path: str | None = None
    clip_path: str | None = None
    upscaled_clip_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the neural (RealESRGAN x2) upscaled clip "
            "for this scene (e.g. '02_clips/scene_01_hq.mp4'); the assembly "
            "prefers it over clip_path whenever the file exists on disk. None "
            "until the upscale stage runs (studio upscale / build "
            "--upscale-clips)."
        ),
    )
    audio_path: str | None = None
    foley_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the MMAudio-generated foley track for this "
            "clip (e.g. '03_audio/scene_01_foley.mp3'); None until it is rendered."
        ),
    )
    voice_instruct: str | None = Field(
        default=None,
        description=(
            "Per-scene voice-design instruction for Qwen3-TTS (Bloque 7): overrides "
            "manifest.voice_instruct for this scene's narration (distinct voices per "
            "character); None falls back to the manifest-level voice."
        ),
    )
    source_clip_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of this scene's source-video segment for the "
            "Bloque 7 Wan VACE v2v route (e.g. '00_source/seg_01.mp4'); None on "
            "text-to-image keyframe projects."
        ),
    )
    source_frame_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the representative frame of this scene's "
            "source segment (e.g. '00_source/frame_01.png'); None outside v2v_mode."
        ),
    )
    end_image_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of an END keyframe for the Wan 2.2 First-Last-"
            "Frame-to-Video route (e.g. '01_images/scene_01_end.png'): the clip is "
            "animated from start_image to end_image. None falls back to the plain "
            "Wan 2.2 I2V route."
        ),
    )
    visual_hint: str | None = Field(
        default=None,
        description=(
            "Bloque 8 ground truth: factual description observed by the local VLM "
            "directly from this scene's source frame (apparent age, gender "
            "appearance, faceless shadow-specter silhouettes, non-human traits). "
            "Stamped mechanically from the segment data — never from the LLM; "
            "None when vision was skipped or disabled."
        ),
    )
    previs_depth_path: str | None = Field(
        default=None,
        description=(
            "FASE B pre-vis: project-relative path of the Z-buffer depth map for "
            "this scene (e.g. '00_previs/scene_01_depth.png'), rendered by the "
            "pure-NumPy pinhole engine. Optional input for depth-control "
            "keyframe passes; None until the pre-vis is built."
        ),
    )
    previs_blocking_path: str | None = Field(
        default=None,
        description=(
            "FASE B pre-vis: project-relative path of the blocking diagram for "
            "this scene (e.g. '00_previs/scene_01_blocking.png'): actors as "
            "color-coded capsules with facing arrows and camera frustum. None "
            "until the pre-vis is built."
        ),
    )
    shot_type: Literal[
        "face_portrait", "medium", "wide", "back_view", "silhouette",
        "macro_detail", "environment",
    ] | None = Field(
        default=None,
        description=(
            "Director-declared shot framing: face_portrait / medium / wide / "
            "back_view / silhouette / macro_detail / environment. Drives "
            "casting, cropping and auto-QA exemptions (a silhouette or "
            "back-view shot has no face to judge). None when the plan did "
            "not declare one (backward compatible with old manifests)."
        ),
    )
    has_clear_face: bool | None = Field(
        default=None,
        description=(
            "False when the shot shows NO clear human face (faceless shadow "
            "specter, back of head, torso-only): auto-QA must not demand "
            "realistic eyes on such frames. None when unknown."
        ),
    )
    crop_anchor: Literal["left", "center", "right"] = Field(
        default="center",
        description=(
            "Horizontal anchor of the segment/frame crop: 'left' pins the "
            "frame edge, 'right' the opposite edge, 'center' the symmetric "
            "midpoint (the historical behavior). Keeps the subject the "
            "director described instead of blindly centering every cut."
        ),
    )
    end_image_prompt: str = Field(
        default="",
        description=(
            "Optional ending-moment prompt for the Wan 2.2 First-Last-Frame-"
            "to-Video route (Auto-FLF2V): when non-empty and the FLF2V "
            "workflow JSON is installed, the images stage renders an end "
            "keyframe from this prompt and the clips stage animates "
            "start_image -> end_image. Empty keeps the plain I2V route "
            "(backward compatible with old manifests)."
        ),
    )
    black_lead_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description=(
            "Seconds of black screen prepended to this scene before its "
            "content starts (dip-to-black breathing room between scenes). "
            "0.0 keeps the historical tight-cut behavior; assemble delays "
            "the scene audio and shifts every downstream offset."
        ),
    )
    fade_in_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description=(
            "Seconds of fade-in from black applied to this scene's video "
            "track (video-only, no duration change): 0.0 keeps hard cuts, "
            "small values give dip-to-black transitions."
        ),
    )
    location_id: str | None = Field(
        default=None,
        description=(
            "Continuity Engine: slug of the master location this scene lives "
            "in (key of ProjectManifest.locations). The render preflight "
            "grounds the shot on the matching empty environment plate "
            "(00_refs/env_<slug>.png). Non-empty values are slugified; empty "
            "becomes None (old manifests load unchanged)."
        ),
    )
    screen_direction: ScreenDirection | None = Field(
        default=None,
        description=(
            "Continuity Engine: 180-degree axis the scene crosses, so "
            "consecutive shots never flip screen direction by accident. None "
            "keeps the historical direction-free behavior."
        ),
    )
    damage_state: dict[str, str] | str = Field(
        default_factory=dict,
        description=(
            "Continuity Engine: cumulative wardrobe/wound state at this point "
            "of the reel. A plain string applies to the whole shot "
            "(historical behavior); a dict maps a character name to that "
            "character's state (e.g. {'Levi': 'blood streak on the left cheek'}) "
            "and each render consumes only the entries matching the shot's "
            "character_refs via Scene.damage_for_refs. The render prompts carry "
            "it forward so damage never resets between cuts. Empty keeps the "
            "historical prompts untouched."
        ),
    )
    world_state: WorldState | None = Field(
        default=None,
        description=(
            "Bloque B continuity contract: the exact physical world state of "
            "this scene (environment zone, every character's "
            "location/altitude/form/weapon/on_screen/facing, the allied and "
            "opposing groups, and the transition from the previous scene). "
            "The linter cross-checks the prompts against it and the detailed "
            "clip auditor judges the render against it. None (default) keeps "
            "the historical behavior: old manifests load unchanged and every "
            "world-state rule is a no-op."
        ),
    )
    continue_from_scene: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Continuity Engine: scene_id of the shot this scene directly "
            "continues. The render resolves the previous scene's last clip "
            "frame (or keyframe) as an extra reference picture for exact "
            "lighting/wardrobe/damage continuity. Must be a BACKWARD "
            "reference (< scene_id); self/forward references are rejected."
        ),
    )
    trim_start_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        description=(
            "Assembly trim: seconds skipped from the head of this scene's "
            "clip (video AND audio). The assembly prepends an ffmpeg trim "
            "stage so dead frames never reach the reel, and the subtitle "
            "alignment whispers the trimmed window. 0.0 keeps the historical "
            "full-clip behavior (old manifests load unchanged)."
        ),
    )
    trim_end_sec: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        description=(
            "Assembly trim: seconds cut from the tail of this scene's clip. "
            "The effective clip duration becomes clip_dur - trim_start_sec - "
            "trim_end_sec; trims that would leave no playable clip are "
            "rejected at assembly time. 0.0 keeps the historical behavior."
        ),
    )
    audio_bleed_sec: float = Field(
        default=0.08,
        ge=0.0,
        le=0.5,
        description=(
            "Native A/V (h3_native) L-cut: seconds of the scene's native "
            "audio that bleed PAST the video cut into the next scene's "
            "window (capped by the audio actually left on the clip), with a "
            "micro fade so cuts never click. 0.0 disables the bleed."
        ),
    )
    impact_timestamps_sec: list[float] = Field(
        default_factory=list,
        description=(
            "Impact FX: seconds — relative to this scene's CONTENT start "
            "(black lead excluded) — where the assembly fires a brightness "
            "flash (0.085 s) plus a 0.22 s micro-shake. Empty list keeps the "
            "historical zero-overhead path."
        ),
    )
    music_volume: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description=(
            "Reactive score: per-scene music-bed gain override for this "
            "scene's content window (acts that need a louder/softer bed). "
            "None keeps the reel-wide bed gain (manifest style / CLI "
            "override). Applied as a relative enable-window over the bed, so "
            "scenes without an override are untouched."
        ),
    )
    clip_route: Literal["auto", "ref2va", "staged_ref2va", "fl2va"] = Field(
        default="auto",
        description=(
            "Per-scene MiniMax H3 route override: 'auto' lets the backend "
            "resolve Ref2VA vs FL2VA automatically (historical routing); "
            "'ref2va' forces the direct portrait-animation route (>= 1 cast "
            "portrait, no keyframe, the body-sheet bar is dropped); "
            "'staged_ref2va' is the staged sibling of 'ref2va': the scene's "
            "REVIEWED keyframe rides as <Picture 1> and anchors the "
            "animation (composition/pose staging), every cast portrait "
            "shifts one slot right (<Picture 2>+) — render images FIRST so "
            "the keyframe exists (a missing keyframe degrades to plain "
            "'ref2va' with a warning); 'fl2va' forces the keyframe route — "
            "the keyframe is ALWAYS rendered, even on h3_native auto. Old "
            "manifests load unchanged ('auto')."
        ),
    )
    action_pace_ratio: float = Field(
        default=1.0,
        ge=0.55,
        le=1.0,
        description=(
            "Kinetic pacing: compresses this scene's RENDERED clip duration "
            "to duration_sec * action_pace_ratio so fast cuts land tighter "
            "(0.55 = 55% of the planned length). Only dialogue-free scenes "
            "are ever compressed (narration_text or an h3_script <d> tag "
            "disables it — lip-sync and native audio must keep their full "
            "length); the assembly follows the clip's real duration "
            "automatically. 1.0 (default) keeps the historical duration. "
            "Old manifests load unchanged."
        ),
    )
    h3_model: Literal["auto", "workflow", "prism", "nvfp4", "singularity"] = Field(
        default="auto",
        description=(
            "Per-scene MiniMax H3 Ref2VA checkpoint preset override: 'auto' "
            "(default) inherits the run-wide --h3-model choice; 'workflow' "
            "renders whatever workflows/minimax_h3_ref2va_api.json carries; "
            "'prism'/'nvfp4'/'singularity' pin the validated checkpoint plus "
            "its sampler/scheduler/steps (see comfy.REF2VA_MODELS). Old "
            "manifests load unchanged ('auto')."
        ),
    )
    use_env_plate: bool = Field(
        default=True,
        description=(
            "Whether the MiniMax H3 Ref2VA route may upload the location's "
            "empty environment plate (00_refs/env_<location_id>.png) as an "
            "extra <Picture N> anchor. False keeps leaky 2D or static-VFX "
            "plates OUT of the clip: no upload, no mechanical environment "
            "<Subject N> anchor in the h3_script, and the picture-range "
            "linter stops counting the slot. True (default) keeps the "
            "historical behavior; old manifests load unchanged."
        ),
    )
    chain_last_frame: bool = Field(
        default=False,
        description=(
            "Chained hybrid route: when True together with a backward "
            "continue_from_scene, the scene skips its own keyframe — the "
            "clip render extracts the PREVIOUS clip's last frame into "
            "01_images/scene_<id>_chained.png and feeds it to MiniMax H3 "
            "FL2VA as the start keyframe, so the chain continues from the "
            "real animated end-state. False keeps the historical keyframe "
            "route (old manifests load unchanged)."
        ),
    )

    @field_validator("damage_state", mode="before")
    @classmethod
    def _normalize_damage_state(cls, value: object) -> dict[str, str] | str:
        """Slugify dict keys, drop blank entries; strings pass through.

        Old manifests carry a plain string: it stays untouched so every
        historical prompt behaves exactly as before. New dicts get their
        keys normalized with the same ``slugify_name`` rule as
        ``character_refs`` (so ``damage_for_refs`` can match slugs), and
        empty/blank values are dropped instead of poisoning prompts.
        """
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            normalized: dict[str, str] = {}
            for key, val in value.items():
                if not isinstance(key, str) or not isinstance(val, str):
                    continue
                slug = slugify_name(key)
                text = val.strip()
                if slug and text:
                    normalized[slug] = text
            return normalized
        return value  # let pydantic report the type error

    @field_validator("location_id")
    @classmethod
    def _normalize_location_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        slug = slugify_name(value)
        return slug or None

    @field_validator("character_refs")
    @classmethod
    def _normalize_character_refs(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for name in value:
            slug = slugify_name(name)
            if slug and slug not in normalized:
                normalized.append(slug)
        if len(normalized) > _MAX_CHARACTER_REFS:
            raise ValueError(
                f"character_refs accepts at most {_MAX_CHARACTER_REFS} references "
                "(Qwen Edit multi-reference limit)"
            )
        return normalized

    def damage_for_refs(self, refs: list[str]) -> str:
        """Damage text relevant to this shot's ``character_refs``.

        Plain-string ``damage_state`` (old manifests) is returned as-is.
        For dicts, only the entries whose slugified key matches one of
        ``refs`` are kept, joined with ``"; "``. Returns ``""`` when no
        entry applies so callers can keep their "empty = untouched"
        branch.
        """
        if isinstance(self.damage_state, str):
            return self.damage_state
        wanted = {slugify_name(ref) for ref in refs}
        parts = [
            text
            for slug, text in self.damage_state.items()
            if slug in wanted
        ]
        return "; ".join(parts)


class CharacterStateSpec(BaseModel):
    """One alternate casting state derived from a cast character portrait.

    Multi-state casting: the state reuses the base character's identity —
    ``00_refs/<base>_real.png`` is picture 1 of Qwen Edit and ONLY ``prompt``
    is applied (battle damage, an armor variant, an aged-up look) while
    identity, bone structure, apparent age and the 35mm casting style are
    preserved. The derived portrait lands at ``00_refs/<state_slug>_real.png``
    (the dict key in ``ProjectManifest.character_states``), so every
    downstream consumer finds it automatically via ``_find_character_image``
    once a scene references the state slug.
    """

    base: str = Field(
        description=(
            "Slug of the already-cast character this state derives from "
            "(slugified; must have a 00_refs/<base>_real.png portrait)."
        )
    )
    prompt: str = Field(
        min_length=10,
        description=(
            "The ONLY change to apply on top of the base portrait (English, "
            "min 10 chars): e.g. 'heavy battle damage, torn cloak, blood "
            "streak on the jaw' or 'aged-up 40yo variant, gray temples'."
        ),
    )

    @field_validator("base")
    @classmethod
    def _normalize_base(cls, value: str) -> str:
        slug = slugify_name(value)
        if not slug:
            raise ValueError(
                "CharacterStateSpec.base must slugify to a non-empty name"
            )
        return slug


class LocationPhaseSpec(BaseModel):
    """One evolving-state variant of a registered location plate.

    Evolving environments: the phase derives from the base location plate
    ``00_refs/env_<base>.png`` through Qwen Edit — geography, horizon and
    architecture stay locked while ONLY sky/lighting/weather/destruction
    evolve per ``prompt``. The derived plate lands at
    ``00_refs/env_<phase_slug>.png`` (the dict key in
    ``ProjectManifest.location_phases``), so scenes can ground their shots on
    the evolved state with ``location_id`` pointing at the phase slug.
    """

    base: str = Field(
        description=(
            "Slug of the manifest location this phase evolves (slugified; "
            "must have a 00_refs/env_<base>.png plate on disk)."
        )
    )
    prompt: str = Field(
        min_length=10,
        description=(
            "The ONLY atmospheric/state change over the base plate (English, "
            "min 10 chars): e.g. 'night, heavy rain, lightning flashes' or "
            "'post-battle: fires burning, rubble and smoke'."
        ),
    )

    @field_validator("base")
    @classmethod
    def _normalize_base(cls, value: str) -> str:
        slug = slugify_name(value)
        if not slug:
            raise ValueError(
                "LocationPhaseSpec.base must slugify to a non-empty name"
            )
        return slug


class ProjectManifest(BaseModel):
    """Full contract of one episode project (persisted as manifest.json)."""

    project_id: str = Field(description="Slug: [a-z0-9_]+ only.")
    title: str = Field(min_length=3, max_length=120)
    anime_series: str = Field(
        default="",
        description=(
            "Canonical anime series name observed in the source video (e.g. "
            "'Hunter x Hunter 2011'): the Gemini director stamps it so the web "
            "reference search (refs.py) and the v2v casting context "
            "(comfy.py) query the exact series instead of a free-form title. "
            "Empty on local-director projects (old manifests load unchanged)."
        ),
    )
    language: Literal["en", "es", "ja"] = Field(
        default="en",
        description=(
            "Reel narration language; 'ja' pairs with per-scene subtitle_text "
            "(English) for the karaoke subtitles."
        ),
    )
    subtitle_language: Literal["en", "es"] | None = Field(
        default=None,
        description=(
            "Language of the on-screen subtitles when they differ from the "
            "narration (e.g. English subtitles over Japanese narration); None "
            "means subtitles follow the whisper transcript in the reel language."
        ),
    )
    target_duration_sec: float = Field(ge=15.0, le=95.0)
    aspect_ratio: Literal["9:16", "16:9"] = Field(
        default="9:16",
        description=(
            "Output frame: '9:16' vertical reels (TikTok/Reels default) or '16:9' "
            "widescreen cinematic format."
        ),
    )
    style_mode: Literal["story", "trailer"] = Field(
        default="story",
        description=(
            "'story' keeps the classic Buzzy narration pacing; 'trailer' switches to "
            "the gritty 35mm Seedance-style action trailer look: mostly silent "
            "action scenes with MMAudio foley and only a few iconic voice lines."
        ),
    )
    dialogue_engine: Literal["tts", "h3_native"] = Field(
        default="tts",
        description=(
            "'tts' renders narration with Qwen3-TTS and layers it over the clips "
            "(classic Bloque 3 flow); 'h3_native' lets MiniMax H3 generate the "
            "dialogue, SFX and ambience INSIDE the video pass (official "
            "H3-Context-IR prompts with <d>[...]</d> dialogue tags): TTS and "
            "MMAudio foley are both skipped and the H3 native 32 kHz stereo "
            "audio rides the assembly untouched."
        ),
    )
    fps: Literal[24, 30] = 24
    hook_text_overlay: str = Field(
        description="On-screen hook for the TikTok top safe zone (max 8 words)."
    )
    caption: str = Field(min_length=5, max_length=300)
    hashtags: list[str] = Field(
        description="3 to 6 hashtags; '#' is added automatically when missing."
    )
    music_mood: str = Field(
        description="Royalty-free music mood description; never a real copyrighted song."
    )
    music_lyrics: str = Field(
        default="[Instrumental]",
        description=(
            "ACE-Step 1.5 lyrics/structure input: '[Instrumental]' renders a pure "
            "instrumental bed; structured Latin choral sections (e.g. "
            "'[Choir - Haunting Dark Chants]') activate sung vocals."
        ),
    )
    music_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the generated soundtrack bed "
            "(e.g. '03_audio/bgm.mp3'); None until ACE-Step renders it."
        ),
    )
    music_start_sec: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Reactive score: seconds of SILENCE at the head of the reel "
            "before the music bed starts (the bed is delayed, faded in over "
            "0.35 s and padded back to the full duration). 0.0 keeps the "
            "historical bed-from-frame-zero behavior (old manifests load "
            "unchanged)."
        ),
    )
    cta_comment_question: str = Field(
        description="Final question designed to drive comments."
    )
    characters: list[str] = Field(
        default_factory=list,
        description=(
            "Recurring character display names (e.g. 'Ryomen Sukuna'); each scene's "
            "character_refs points at these by slug."
        ),
    )
    character_profiles: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Fixed visual sheet per character: slug -> non-negotiable live-action "
            "physical description in English (ethnicity, exact hair color/style, "
            "exact eye color, facial tattoos/marks with color, iconic wardrobe). "
            "Optional: manifests without this field load unchanged."
        ),
    )
    character_series: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Cross-anime support: slug -> canonical anime series title each "
            "character belongs to (e.g. 'satoru_gojo' -> 'Jujutsu Kaisen', "
            "'saitama' -> 'One-Punch Man'). Keys are slugified like "
            "character_profiles; entries with an empty title are dropped. The "
            "web-reference fetch and the casting-sheet reconciliation use the "
            "per-character series instead of the global anime_series, so "
            "crossover episodes (Gojo vs Saitama) resolve each character "
            "against its own canon. Empty keeps the historical single-series "
            "behavior (old manifests load unchanged)."
        ),
    )
    character_states: dict[str, CharacterStateSpec] = Field(
        default_factory=dict,
        description=(
            "Multi-state casting: state slug -> CharacterStateSpec deriving "
            "an alternate casting state (battle damage, armor variant, "
            "aged-up look) from the base character's cast portrait via Qwen "
            "Edit (keys slugified; empty keys dropped). Each state lands at "
            "00_refs/<state_slug>_real.png and scenes reference it through "
            "character_refs by its slug. Empty keeps the historical "
            "single-portrait casting (old manifests load unchanged)."
        ),
    )
    voice_instruct: str = Field(
        default=(
            "Deep, calm, authoritative male movie trailer narrator voice, "
            "dark cinematic cadence, crisp articulation"
        ),
        description=(
            "Voice-design instruction for Qwen3-TTS narration (Bloque 3): timbre, "
            "cadence and delivery; never names a real voice actor. Scenes may "
            "override it per scene with their own voice_instruct (Bloque 7)."
        ),
    )
    combat_rules: str = Field(
        default="",
        description=(
            "Project-wide choreography rules the action scenes must respect "
            "(e.g. 'the hero never uses his right arm after scene 4'): free "
            "text consumed by the action-direction prompts. Empty on manifests "
            "written before this field existed and on non-action episodes."
        ),
    )
    source_video_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the source video this episode is adapted "
            "from (e.g. '00_source/source.mp4'); None on text-to-video projects."
        ),
    )
    source_section_start: str | None = Field(
        default=None,
        description=(
            "Start of the source section this episode adapts, as the Gemini "
            "director reported it in video time ('MM:SS' or 'HH:MM:SS'); the "
            "plan is ephemeral, so the manifest keeps the window observable. "
            "None on text-to-video projects and on manifests written before "
            "this field existed."
        ),
    )
    source_section_end: str | None = Field(
        default=None,
        description=(
            "End of the source section this episode adapts, as the Gemini "
            "director reported it in video time ('MM:SS' or 'HH:MM:SS'); None "
            "on text-to-video projects and on manifests written before this "
            "field existed."
        ),
    )
    v2v_mode: bool = Field(
        default=False,
        description=(
            "Bloque 7 video-to-video mode: keyframes come from source segments "
            "(Qwen Edit transforms the frame) and clips from Wan VACE animated "
            "over the source segment. Old manifests load unchanged (default False)."
        ),
    )
    grade_preset: str = Field(
        default="none",
        description=(
            "Cinematic color-grade preset applied at assembly: 'none' (the "
            "historical plain look), 'amber_epic' (warm golden epic), "
            "'cold_noir' (cool desaturated noir) or 'blockbuster_vfx' "
            "(punchy VFX contrast + sharpening, zero grain/vignette). "
            "Validated at assembly time, not by the schema, so old manifests "
            "with arbitrary values keep loading unchanged."
        ),
    )
    subtitle_style: str = Field(
        default="karaoke",
        description=(
            "Subtitle rendering style: 'karaoke' (word-level highlight, the "
            "historical default), 'cinema' (one static line per scene, no "
            "karaoke, no hook) or 'none' (no subtitles burned). Validated at "
            "render time; old manifests load unchanged."
        ),
    )
    show_hook: bool = Field(
        default=True,
        description=(
            "Whether the hook_text_overlay is burned into the karaoke "
            "subtitles. True keeps the historical behavior; False drops the "
            "hook for a cleaner opening."
        ),
    )
    letterbox: bool = Field(
        default=False,
        description=(
            "True renders cinematic letterbox bars: the picture is fitted to "
            "a 2.39:1 (landscape) or 9:16 (portrait) inner frame and padded "
            "with black bars to the output size. False fills the whole frame "
            "(historical behavior)."
        ),
    )
    tiktok_frame: bool = Field(
        default=False,
        description=(
            "True renders the widescreen-in-vertical TikTok format: the whole "
            "reel is produced at native 16:9 (keyframes 1280x720, clips in "
            "the 16:9 render paths) and assembly scales each scene to "
            "1080x608 and pads it into a 1080x1920 portrait canvas with pure "
            "black bars — zero crop, zero distortion. Implies aspect_ratio "
            "'16:9'. False is the historical behavior."
        ),
    )
    color_atmosphere: str = Field(
        default="",
        description=(
            "Optional global color-atmosphere clause (e.g. 'warm amber sunset "
            "haze, deep teal shadows') stamped by the director into every "
            "scene's image_prompt at generation time. Empty keeps the "
            "historical prompts untouched."
        ),
    )
    style_bible: str | None = Field(
        default=None,
        description=(
            "Numeric style bible applied at creation: a bundled name in "
            "assets/styles/ (e.g. 'dark_anime_35mm') or a markdown file path. "
            "The director stamps it — the LLM never writes it. None keeps the "
            "historical prompt-only look (old manifests load unchanged)."
        ),
    )
    locations: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Continuity Engine: master location registry — slug to English "
            "EMPTY-environment description (keys slugified; empty keys "
            "dropped). The render preflight turns each entry into a "
            "00_refs/env_<slug>.png plate (Z-Image, zero people) that "
            "keyframes and clips ground their lighting/sky/palette on. "
            "Empty keeps the historical behavior (old manifests load "
            "unchanged)."
        ),
    )
    location_phases: dict[str, LocationPhaseSpec] = Field(
        default_factory=dict,
        description=(
            "Evolving environments: phase slug -> LocationPhaseSpec deriving "
            "an atmospheric/state variant (night, rain, post-battle "
            "destruction) of a registered location plate via Qwen Edit "
            "(keys slugified; empty keys dropped). Each phase lands at "
            "00_refs/env_<phase_slug>.png derived from the base plate "
            "00_refs/env_<base>.png; scenes ground shots on a phase through "
            "location_id pointing at the phase slug. Empty keeps the "
            "historical single-plate behavior (old manifests load "
            "unchanged)."
        ),
    )
    final_video_path: str | None = Field(
        default=None,
        description=(
            "Project-relative path of the assembled draft video "
            "(e.g. '05_output/draft.mp4'); None until the first assembly."
        ),
    )
    is_aigc: bool = Field(
        default=True,
        description="Must stay true: the content is AI-generated and must be labeled.",
    )
    #: At least one scene is structurally valid; the engine-specific minimum
    #: (4 for tts, 2 for h3_native) is enforced by ``_validate_scene_sequence``
    #: so the error message can name the dialogue engine.
    scenes: list[Scene] = Field(min_length=1)

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str) -> str:
        if not _PROJECT_ID_PATTERN.match(value):
            raise ValueError("project_id must match [a-z0-9_]+ (lowercase slug)")
        return value

    @field_validator("hook_text_overlay")
    @classmethod
    def _validate_hook_word_count(cls, value: str) -> str:
        words = value.split()
        if len(words) > _MAX_HOOK_WORDS:
            raise ValueError(f"hook_text_overlay must have at most {_MAX_HOOK_WORDS} words")
        return value

    @field_validator("hashtags")
    @classmethod
    def _normalize_hashtags(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for tag in value:
            tag = tag.strip()
            if not tag:
                continue
            if not tag.startswith("#"):
                tag = f"#{tag}"
            normalized.append(tag)
        if not _MIN_HASHTAGS <= len(normalized) <= _MAX_HASHTAGS:
            raise ValueError(
                f"hashtags must contain between {_MIN_HASHTAGS} and {_MAX_HASHTAGS} tags"
            )
        return normalized

    @field_validator("locations")
    @classmethod
    def _normalize_locations(cls, value: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for key, description in value.items():
            slug = slugify_name(key)
            if slug and description.strip():
                normalized[slug] = description.strip()
        return normalized

    @field_validator("character_states")
    @classmethod
    def _normalize_character_states(
        cls, value: dict[str, CharacterStateSpec]
    ) -> dict[str, CharacterStateSpec]:
        normalized: dict[str, CharacterStateSpec] = {}
        for key, spec in value.items():
            slug = slugify_name(key)
            if slug:
                normalized[slug] = spec
        return normalized

    @field_validator("location_phases")
    @classmethod
    def _normalize_location_phases(
        cls, value: dict[str, LocationPhaseSpec]
    ) -> dict[str, LocationPhaseSpec]:
        normalized: dict[str, LocationPhaseSpec] = {}
        for key, spec in value.items():
            slug = slugify_name(key)
            if slug:
                normalized[slug] = spec
        return normalized

    @field_validator("character_series")
    @classmethod
    def _normalize_character_series(cls, value: dict[str, str]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for key, series in value.items():
            slug = slugify_name(key)
            if slug and series.strip():
                normalized[slug] = series.strip()
        return normalized

    @model_validator(mode="after")
    def _validate_scene_sequence(self) -> ProjectManifest:
        min_scenes = (
            _H3_NATIVE_MIN_SCENES
            if self.dialogue_engine == "h3_native"
            else _MIN_SCENES
        )
        if len(self.scenes) < min_scenes:
            raise ValueError(
                f"dialogue_engine='{self.dialogue_engine}' requires at least "
                f"{min_scenes} scenes, got {len(self.scenes)}"
            )
        scene_ids = [scene.scene_id for scene in self.scenes]
        expected = list(range(1, len(scene_ids) + 1))
        if scene_ids != expected:
            raise ValueError("scene_id values must be sequential starting at 1")
        for scene in self.scenes:
            if (
                scene.continue_from_scene is not None
                and scene.continue_from_scene >= scene.scene_id
            ):
                raise ValueError(
                    f"scene {scene.scene_id}: continue_from_scene must be a "
                    "backward reference (< scene_id); self/forward references "
                    "would chain into the future"
                )
        total = sum(scene.duration_sec for scene in self.scenes)
        if not _MIN_TOTAL_DURATION <= total <= _MAX_TOTAL_DURATION:
            raise ValueError(
                f"total scene duration ({total:.1f}s) must be between "
                f"{_MIN_TOTAL_DURATION} and {_MAX_TOTAL_DURATION} seconds"
            )
        return self
