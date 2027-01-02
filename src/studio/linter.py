"""Deterministic anti-hallucination linter for ProjectManifest.

The Director (local Qwen4 and Gemini) keeps hallucinating the same handful
of defects across episodes: a bald shell-headed character growing a mane, a
tank-top fighter wearing a jacket, a ``mouth closed`` scene that spits fire,
doll-eye flicks, multi-beat timed prompts crammed into one 2-second clip and
off-canon beam attacks the reel's own ``combat_rules`` forbid. Every one of
these is detectable by pure text inspection — no VLM, no GPU, no network.

:func:`lint_manifest` runs the whole rule set over a validated manifest and
returns a flat list of :class:`LintIssue`. Three consumers share it:

* ``studio validate`` prints the issues (``--strict`` exits 1 on errors);
* the Director self-correction loops (``generate_manifest`` /
  ``revise_scenes``) feed the errors back to the LLM exactly like a Pydantic
  ``ValidationError``, so a manifest with a profile contradiction is never
  persisted;
* tests pin every rule.

Severity contract: ``error`` means a guaranteed visual contradiction or an
off-canon attack (the render WILL show the wrong thing); ``warning`` means a
pacing/stylistic violation or a cosmetic text defect. Only errors block the
Director loop and ``--strict``.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from studio.schemas import (
    CharacterWorldState,
    ProjectManifest,
    Scene,
    slugify_name,
)


#: One linter finding. ``scene_id`` is None for manifest-level issues
#: (hook overlay, caption, CTA, combat rules).
class LintIssue(BaseModel):
    """A single anti-hallucination finding."""

    scene_id: int | None = Field(
        default=None, description="Owning scene, or None for manifest-level issues."
    )
    severity: Literal["error", "warning"]
    code: str = Field(description="Stable snake_case rule identifier.")
    message: str = Field(description="Human-readable description of the finding.")


# ---------------------------------------------------------------------------
# Rule vocabulary
# ---------------------------------------------------------------------------

#: Profile markers proving a character has NO head hair. When any of these
#: appears in a profile (and the profile does not ALSO say ``mane``, which
#: self-resolves the contradiction), any hair token in a prompt is a
#: hallucination: the character cannot grow hair that the reference forbids.
_BALD_PROFILE_MARKERS = ("bald", "carapace", "helmet", "shell")

#: Hair tokens that contradict a bald/carapace/helmet profile.
_HAIR_CONTRADICTION_TOKENS = ("mane", "ponytail", "long hair", "white hair")

#: Profile markers proving a sleeveless wardrobe (and no outer layer).
_TANKTOP_PROFILE_MARKERS = ("tank top", "sleeveless")

#: Profile markers that legitimately coexist with a sleeveless wardrobe
#: (an open jacket over a tank top is not a contradiction).
_OUTER_LAYER_MARKERS = ("jacket", "coat")

#: Wardrobe tokens that contradict a tank-top/sleeveless profile.
_JACKET_CONTRADICTION_TOKENS = ("jacket", "collared shirt")

#: Traits a 2+ character scene's OTHER cast member may legitimately own: a
#: shared prompt describes the whole exchange, so a hair token mentioned
#: beside a bald fighter may belong to the non-bald one, and a jacket token
#: beside a sleeveless one may be the castmate's coat. Presence in another
#: profile (negation-aware) suppresses the contradiction flag.
_HAIR_OWNERSHIP_TOKENS = ("hair", "mane", "ponytail")
_OUTER_WARDROBE_OWNERSHIP_TOKENS = ("jacket", "coat", "shirt")

#: Negation prefixes that turn a token hit into an explicit denial
#: ("no jacket", "never a mane", "without a coat", "non-ponytail"): the
#: profile/prompt says the trait is ABSENT, so it cannot be a contradiction.
#: An optional article (a/an/the) may sit between the negator and the token.
#: One regex captures the optional negator instead of fixed-width lookbehinds
#: (Python's ``re`` rejects variable-length ones).
_TOKEN_NEGATION_RE = (
    r"(?P<neg>\b(?:no|never|zero|without|not\s+wearing)\b\s+"
    r"(?:a\s+|an\s+|the\s+)?|\bnon-)?"
)

#: Motion tokens that contradict a ``mouth closed`` / ``no talking`` scene.
_MOUTH_CLOSURE_MARKERS = ("mouth closed", "no talking")
_MOUTH_POISON_TOKENS = ("spit", "roar", "scream", "shout")

#: Eye-direction poisons: Wan 2.2 amplifies them into doll-eye flicks,
#: laser beams or strobe artifacts (TRAILER_STYLE_RULES forbids them).
_EYE_POISON_PATTERNS = (
    re.compile(r"eyes flick", re.IGNORECASE),
    re.compile(r"eyes dart", re.IGNORECASE),
    re.compile(r"lightning.*eyes", re.IGNORECASE | re.DOTALL),
    re.compile(r"strobe.*eyes", re.IGNORECASE | re.DOTALL),
    re.compile(r"laser eyes", re.IGNORECASE),
)

#: Multi-beat timed prompts ("Timed beats: 0.0-1.2s ...") crammed into one
#: short clip: TRAILER_STYLE_RULES allows ONE continuous action per shot.
_TIMED_BEATS_MARKER = re.compile(r"timed beats:", re.IGNORECASE)
_TIMED_RANGE_RE = re.compile(r"\d+\.\d+-\d+\.\d+s")

#: Basic direction desync between the still and the motion direction.
_DESYNC_IMAGE_TOKEN = "charging forward"
_DESYNC_MOTION_TOKEN = "skids backwards"

#: Ragdoll-pose tokens (adult_gon_vs_meruem v3 audit): Wan 2.2 renders them
#: as frozen mid-air bodies or uncontrollable spins — the frozen-pose
#: keyframes. Deliberately narrow ("upside-down flip", never bare
#: "upside-down"): an "upside-down kick" is legitimate combat.
_RAGDOLL_POSE_TOKENS = (
    "upside-down flip",
    "flip upside-down",
    "flips upside-down",
    "spin upside-down",
    "spins upside-down",
    "ragdoll",
    "frozen mid-air",
    "frozen in mid-air",
    "spinning uncontrollably",
    "tumbling uncontrollably",
)

#: combat_rules prohibitions that trigger the beam/shield scan.
_COMBAT_PROHIBITION_MARKERS = (
    "no beam",
    "zero beams",
    "no energy shield",
    "melee only",
    "cero rayos",
)

#: Off-canon attack tokens the combat-rule scan forbids.
_COMBAT_FORBIDDEN_TOKENS = (
    "beam",
    "laser",
    "kamehameha",
    "dbz",
    "energy shield",
    "violet shield",
)

#: Maximum timed ranges allowed inside one motion_prompt before the
#: multi-beat rule fires.
_MAX_TIMED_RANGES = 2

#: ``picture N`` references inside scene prompts. The Director contract
#: (DIRECTOR_SYSTEM_PROMPT): picture 1 is character_refs[0], picture 2 the
#: second, picture 3 the third — in v2v the source frame occupies picture 1,
#: so the cast portraits shift to picture 2..N+1. A reference beyond the
#: uploaded slots points at nothing (the adult_gon_vs_meruem v3 audit found
#: "picture 2" written into one-character scenes). Local regex on purpose:
#: the linter must never import comfy (import cycle).
_PICTURE_REF_RE = re.compile(r"\bpicture\s+(\d+)\b", re.IGNORECASE)

#: Trailer 80/20 pacing rule: at most ~35% of the scenes may carry 2+
#: character_refs (75-85% single-character/empty scenes), and the rule only
#: judges reels long enough for the ratio to mean something (>= 12 scenes).
_MAX_TWO_CHAR_RATIO = 0.35
_TRAILER_PACING_MIN_SCENES = 12

#: h3_native block-pacing guard: a native reel is a few long multi-shot
#: blocks (the H3 rules ask for 2-3 beats of 5-15 s), never the tts
#: 1.5-2.8 s micro-cuts. The Qwen4 trailer run saved a 14-scene
#: micro-scene manifest because TRAILER_STYLE_RULES and H3_MULTISHOT_RULES
#: contradicted each other; these bounds make that shape an error inside
#: the self-correction loop, before anything is persisted.
_H3_NATIVE_MIN_BLOCK_SEC = 4.0
_H3_NATIVE_MAX_SCENES = 8

#: h3_native dialogue-shot duration guard (RTX-5090 validated,
#: adult_gon_vs_meruem v5): every [Shot] carrying a <d> dialogue tag needs
#: >= 3.5 s (3.5-4.5 s ideal, close-up/static action only) or the native
#: audio overflows into the next shot and H3 hands the lip-sync to the WRONG
#: character. The lint floor is 3.2 s: a dialogue shot below it is a
#: guaranteed mismatch, so it fires at error severity and rides the
#: self-correction loop.
_H3_DIALOGUE_SHOT_MIN_SEC = 3.2

#: Shot-start marker inside an h3_script detailed_description:
#: "[Shot 3] At 00:04.500," — MM:SS with optional milliseconds.
_H3_SHOT_START_RE = re.compile(r"\[Shot (\d+)\] At (\d+):(\d+(?:\.\d+)?)")

#: Negated scene nouns in location descriptions are image-model word-traps:
#: "zero buildings" / "no trees" paint the negated noun as a positive token
#: (the adult_gon_vs_meruem v5 plates grew shacks and signs). The linter
#: flags every occurrence as a warning; ``comfy._strip_negative_noun_clauses``
#: removes them from the rendered plate prompt.
_LOCATION_NEGATIVE_TRAP_RE = re.compile(
    r"\b(zero|no|without)\s+"
    r"(buildings?|shacks?|signs?|houses?|structures?|trees?|grass|vegetation|"
    r"bushes?)\b",
    re.IGNORECASE,
)

#: Vocal tokens that must NEVER ride in ``sfx_cue``: MMAudio's Synchformer
#: hears them as speech and hallucinates vocal words over the foley bed
#: (the "I bet" / "like sugar" artifacts). Dialogue belongs in narration_text
#: (tts) or the <d>[...]</d> tag (h3_native) — never in the sound cue.
_VOCAL_SFX_TOKENS = (
    "vocal",
    "voice",
    "speech",
    "whisper",
    "talking",
    "mutter",
    "singing",
    "shout",
    "scream",
    "laugh",
    "giggle",
)

#: h3_native exception set: the speech traps that STILL error in native
#: mode. MiniMax H3 renders video, dialogue and foley in a single native
#: pass, and physical combat vocalizations (grunts, growls, pants, roars,
#: battle cries) are BY DESIGN part of the native soundscape the
#: BLOCKBUSTER prompt rules ask for in pure-action shots — so in h3_native
#: only the words that make the native audio hallucinate SPOKEN dialogue
#: (speech/talking/whisper/mutter/singing) fire vocal_word_in_sfx_cue.
#: The tts rule set (_VOCAL_SFX_TOKENS) is untouched.
_H3_NATIVE_VOCAL_SFX_TOKENS = (
    "speech",
    "talking",
    "whisper",
    "mutter",
    "singing",
)

#: Aura/dread roars that MMAudio resolves into a literal ENGINE roar: the
#: cue describes energy, not a machine, so the foley pass would render a
#: car engine over a dark-fantasy shot. Warning severity: the render still
#: ships, but the bed is wrong.
_ENGINE_ROAR_TOKENS = ("aura roar", "roar building")

#: Male-voice anchors that keep a ``male`` voice_instruct grounded. A male
#: instruction WITHOUT any of these but WITH a high/bright/cracked pitch
#: descriptor drifts toward a feminine/child timbre (Qwen3-TTS voice design
#: follows the pitch words, not the gender word).
_MALE_ANCHOR_TOKENS = ("deep", "baritone", "low")
_MALE_DRIFT_TOKENS = ("pitch rising", "high-pitched", "bright", "cracked")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _profile_of(manifest: ProjectManifest, slug: str) -> str:
    return manifest.character_profiles.get(slug, "")


def _effective_profile(manifest: ProjectManifest, slug: str) -> str:
    """Profile text a scene reference actually resolves to.

    A ``character_states`` slug has no profile of its own: it inherits the
    base character's profile and its ``prompt`` is the ONLY declared change,
    so the effective profile is the base profile plus the state prompt.
    Plain slugs resolve to their own profile (empty when unknown).
    """
    state = manifest.character_states.get(slug)
    if state is None:
        return _profile_of(manifest, slug)
    return f"{_profile_of(manifest, state.base)} {state.prompt}".strip()


def _scene_texts(scene: Scene) -> list[str]:
    """Every prompt surface of a scene that can carry a hallucinated token."""
    return [
        scene.image_prompt,
        scene.motion_prompt,
        scene.end_image_prompt,
        scene.damage_for_refs(scene.character_refs),
    ]


def _contains_token(text: str, token: str) -> bool:
    return token in text.lower()


def _any_token(text: str, tokens: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    for token in tokens:
        if token in lowered:
            return token
    return None


#: Compiled ``<optional negator><token>`` scans, one per distinct token.
_positive_token_patterns: dict[str, re.Pattern[str]] = {}


def _positive_token_pattern(token: str) -> re.Pattern[str]:
    pattern = _positive_token_patterns.get(token)
    if pattern is None:
        pattern = re.compile(
            rf"{_TOKEN_NEGATION_RE}\b{re.escape(token)}\b", re.IGNORECASE
        )
        _positive_token_patterns[token] = pattern
    return pattern


def _find_positive_token(text: str, tokens: tuple[str, ...]) -> str | None:
    """First token of ``tokens`` appearing in ``text`` NOT immediately negated.

    ``_any_token`` counts a denied trait ("no jacket", "without a mane",
    "non-ponytail") as a positive hit; this scan skips occurrences prefixed
    by ``no``/``never``/``zero``/``without``/``not wearing``/``non-`` (with
    an optional article) and keeps looking after each negated one, so only
    genuine positive mentions survive. Token order follows ``tokens``, like
    ``_any_token``.
    """
    for token in tokens:
        for match in _positive_token_pattern(token).finditer(text):
            if not match.group("neg"):
                return token
    return None


def _hair_owned_by_castmates(others: list[str]) -> bool:
    """True when a non-bald cast member positively owns hair/mane/ponytail."""
    return any(
        not _any_token(other, _BALD_PROFILE_MARKERS)
        and _find_positive_token(other, _HAIR_OWNERSHIP_TOKENS) is not None
        for other in others
    )


def _outer_wardrobe_owned_by_castmates(others: list[str]) -> bool:
    """True when a cast member positively owns jacket/coat/shirt."""
    return any(
        _find_positive_token(other, _OUTER_WARDROBE_OWNERSHIP_TOKENS) is not None
        for other in others
    )


def _state_declares(state_prompt: str, token: str) -> bool:
    """True when a casting state's own prompt positively declares ``token``.

    A ``character_states`` slug inherits its base character's profile, so a
    trait the state explicitly introduces (the mane, the jacket) is not a
    contradiction with the base profile. The scan is negation-aware: a state
    prompt saying "no mane" does NOT declare a mane.
    """
    return _find_positive_token(state_prompt, (token,)) is not None


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------


def _lint_profile_contradictions(manifest: ProjectManifest) -> list[LintIssue]:
    """Profile-vs-prompt contradictions (the mane-on-a-bald-head class).

    Three guards keep legitimate prompts from false-flagging: a trait the
    prompt explicitly DENIES ("no jacket") is not a hit
    (``_find_positive_token``), in a 2+ character scene a trait another cast
    member legitimately owns (the coat on the second fighter, the mane on the
    non-bald one) belongs to that cast member, and a ``character_states``
    slug inherits its BASE character's profile while the state's own prompt
    declares the ONLY trait change — so a trait the state explicitly
    introduces (battle-damage mane, armor jacket) never contradicts the base
    profile it derives from.
    """
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        # Effective profiles: a state slug resolves to base profile + state
        # prompt, so castmates' state-declared traits (the mane, the jacket)
        # are recognized by the ownership guards below.
        lowered_by_slug = {
            slug: _effective_profile(manifest, slug).lower()
            for slug in scene.character_refs
        }
        for slug in scene.character_refs:
            state = manifest.character_states.get(slug)
            # A state slug has no profile of its own: it inherits the base
            # character's profile, and its prompt is the ONLY declared change.
            profile = _profile_of(manifest, state.base if state else slug)
            if not profile:
                continue
            state_prompt = state.prompt.lower() if state else ""
            lowered_profile = profile.lower()
            # The scene's OTHER cast members; an empty list (single-character
            # scene) simply never suppresses.
            others = [p for s, p in lowered_by_slug.items() if s != slug]
            texts = _scene_texts(scene)
            # Hair contradiction: bald/carapace/helmet profile (without a
            # self-resolving 'mane') vs a POSITIVE hair token in any prompt.
            bald = _any_token(lowered_profile, _BALD_PROFILE_MARKERS)
            if (
                bald
                and "mane" not in lowered_profile
                and not _hair_owned_by_castmates(others)
            ):
                for text in texts:
                    hit = _find_positive_token(text, _HAIR_CONTRADICTION_TOKENS)
                    if hit and not _state_declares(state_prompt, hit):
                        issues.append(
                            LintIssue(
                                scene_id=scene.scene_id,
                                severity="error",
                                code="profile_hair_contradiction",
                                message=(
                                    f"scene {scene.scene_id:02d}: character '{slug}' "
                                    f"profile says '{bald}' (no head hair) but a "
                                    f"prompt asks for '{hit}'"
                                ),
                            )
                        )
                        break
            # Wardrobe contradiction: tank-top/sleeveless profile (without
            # an outer layer) vs a POSITIVE jacket/collared-shirt token.
            tanktop = _any_token(lowered_profile, _TANKTOP_PROFILE_MARKERS)
            if (
                tanktop
                and not any(
                    marker in lowered_profile for marker in _OUTER_LAYER_MARKERS
                )
                and not _outer_wardrobe_owned_by_castmates(others)
            ):
                for text in texts:
                    hit = _find_positive_token(text, _JACKET_CONTRADICTION_TOKENS)
                    if hit and not _state_declares(state_prompt, hit):
                        issues.append(
                            LintIssue(
                                scene_id=scene.scene_id,
                                severity="error",
                                code="profile_wardrobe_contradiction",
                                message=(
                                    f"scene {scene.scene_id:02d}: character '{slug}' "
                                    f"profile says '{tanktop}' (sleeveless) but a "
                                    f"prompt asks for '{hit}'"
                                ),
                            )
                        )
                        break
    return issues


def _lint_i2v_poisons(manifest: ProjectManifest) -> list[LintIssue]:
    """Motion-prompt poisons that Wan 2.2 turns into visible glitches."""
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        motion = scene.motion_prompt
        lowered = motion.lower()
        # Mouth contradiction: a closed-mouth scene demanding sound.
        if any(marker in lowered for marker in _MOUTH_CLOSURE_MARKERS):
            hit = _any_token(lowered, _MOUTH_POISON_TOKENS)
            if hit:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="i2v_mouth_contradiction",
                        message=(
                            f"scene {scene.scene_id:02d}: motion_prompt demands "
                            f"'{hit}' while the scene is mouth-closed/no-talking "
                            "(the model resolves the contradiction by moving the "
                            "mouth anyway)"
                        ),
                    )
                )
        # Eye poisons: doll-eye flicks, lightning/strobe eyes, laser eyes.
        for pattern in _EYE_POISON_PATTERNS:
            match = pattern.search(motion)
            if match is not None:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="i2v_eye_poison",
                        message=(
                            f"scene {scene.scene_id:02d}: motion_prompt contains "
                            f"forbidden eye direction '{match.group(0)}'"
                        ),
                    )
                )
                break
        # Multi-beat timed prompts inside one short clip.
        ranges = _TIMED_RANGE_RE.findall(motion)
        if _TIMED_BEATS_MARKER.search(motion) or len(ranges) > _MAX_TIMED_RANGES:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="warning",
                    code="i2v_multi_beat",
                    message=(
                        f"scene {scene.scene_id:02d}: motion_prompt packs multiple "
                        "timed beats into one clip — split the exchange into "
                        "consecutive shots (one continuous action per shot)"
                    ),
                )
            )
        # Basic direction desync between still and motion.
        if (
            _DESYNC_IMAGE_TOKEN in scene.image_prompt.lower()
            and _DESYNC_MOTION_TOKEN in lowered
        ):
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="i2v_direction_desync",
                    message=(
                        f"scene {scene.scene_id:02d}: image_prompt charges "
                        f"forward but motion_prompt '{_DESYNC_MOTION_TOKEN}'s — "
                        "the still and the motion fight each other"
                    ),
                )
            )
    return issues


def _lint_ragdoll_poses(manifest: ProjectManifest) -> list[LintIssue]:
    """Ragdoll-pose choreography that Wan 2.2 freezes into a glitch.

    adult_gon_vs_meruem v3: "upside-down flips" and ragdoll/spinning tokens
    in image_prompt or motion_prompt rendered as frozen mid-air bodies —
    a guaranteed visible artifact, so the rule fires at ``error`` severity
    (the Director loop self-corrects before the render, like the eye poisons).
    """
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        for text, surface in (
            (scene.image_prompt, "image_prompt"),
            (scene.motion_prompt, "motion_prompt"),
        ):
            hit = _any_token(text, _RAGDOLL_POSE_TOKENS)
            if hit is None:
                continue
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="i2v_ragdoll_pose",
                    message=(
                        f"scene {scene.scene_id:02d}: {surface} contains "
                        f"ragdoll-pose token '{hit}' — Wan 2.2 renders it as a "
                        "frozen mid-air body or an uncontrollable spin; use one "
                        "grounded physical action instead"
                    ),
                )
            )
    return issues


def _lint_picture_refs(manifest: ProjectManifest) -> list[LintIssue]:
    """Out-of-range ``picture N`` references in the scene prompt surfaces.

    The Director contract pins picture 1 to character_refs[0], picture 2 to
    character_refs[1], picture 3 to character_refs[2]. A ``picture 2`` inside
    a one-character scene points at a reference the classic Qwen Edit route
    never uploads — the adult_gon_vs_meruem v3 audit found exactly this
    hallucination in the trailer prompts. In v2v the source frame occupies
    picture 1, so every cast portrait shifts one slot up (picture 2..N+1)
    and the limit gains one.
    """
    issues: list[LintIssue] = []
    offset = 1 if manifest.v2v_mode else 0
    for scene in manifest.scenes:
        limit = len(scene.character_refs) + offset
        for text, surface in (
            (scene.image_prompt, "image_prompt"),
            (scene.motion_prompt, "motion_prompt"),
            (scene.end_image_prompt, "end_image_prompt"),
        ):
            for match in _PICTURE_REF_RE.finditer(text):
                ref_number = int(match.group(1))
                if ref_number > limit:
                    slots = (
                        f"picture 1..{limit} is all the route uploads"
                        if limit
                        else "no reference pictures are uploaded"
                    )
                    issues.append(
                        LintIssue(
                            scene_id=scene.scene_id,
                            severity="error",
                            code="out_of_range_picture_ref",
                            message=(
                                f"scene {scene.scene_id:02d}: {surface} references "
                                f"'{match.group(0)}' but the scene carries only "
                                f"{len(scene.character_refs)} character_ref(s) — "
                                f"{slots}"
                            ),
                        )
                    )
    return issues


def _lint_character_ref_order(manifest: ProjectManifest) -> list[LintIssue]:
    """``character_refs`` listed against the manifest.characters canonical order.

    The trailer 80/20 rule pins two-character shots to the canonical
    ``[fighter_1, fighter_2]`` order: picture 1 is framed LEFT, picture 2
    RIGHT. A reversed list swaps the fighters between consecutive shots and
    breaks the screen-direction continuity of the exchange, so it fires at
    ``error`` severity. Only judged when the manifest declares 2+ characters
    (with one character there is no order to violate).

    A ``character_states`` slug occupies its BASE character's canonical
    position: a battle-damaged variant of fighter 2 still IS fighter 2, so
    the position resolves through ``character_states[slug].base`` and a
    state reference never trips a false ``reversed_character_refs``.
    """
    if len(manifest.characters) < 2:
        return []
    order = {slugify_name(name): index for index, name in enumerate(manifest.characters)}
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        refs = scene.character_refs
        if len(refs) < 2:
            continue
        positions = [
            order.get(
                manifest.character_states[slug].base
                if slug in manifest.character_states
                else slug,
                -1,
            )
            for slug in refs
        ]
        if any(
            positions[index] > positions[index + 1]
            for index in range(len(positions) - 1)
        ):
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="reversed_character_refs",
                    message=(
                        f"scene {scene.scene_id:02d}: character_refs {refs} is not "
                        "in the canonical manifest.characters order — reorder this "
                        "scene's character_refs to match manifest.characters "
                        "exactly (or reorder manifest.characters so the first "
                        "fighter matches): picture 1 must be the first listed "
                        "fighter (framed left, picture 2 right)"
                    ),
                )
            )
    return issues


def _lint_state_and_phase_refs(manifest: ProjectManifest) -> list[LintIssue]:
    """Dangling state/phase bases and orphan chain_last_frame scenes.

    Multi-state casting and evolving environments hang derived portraits and
    plates off base slugs:

    * a ``character_states`` entry whose ``base`` matches no character in
      ``manifest.characters`` can never be cast (``00_refs/<base>_real.png``
      does not exist) — ``unknown_character_state_base``;
    * a ``location_phases`` entry whose ``base`` matches no registered
      ``locations`` key has no ``00_refs/env_<base>.png`` plate to evolve —
      ``unknown_location_phase_base``;
    * a ``chain_last_frame`` scene WITHOUT ``continue_from_scene`` has no
      previous clip to chain from — the renderer would fail the chain
      mid-pipeline — ``invalid_chain_last_frame`` (scene-level).

    All three are errors riding the Director self-correction loop.
    """
    issues: list[LintIssue] = []
    cast_slugs = {slugify_name(name) for name in manifest.characters}
    for state_slug, spec in manifest.character_states.items():
        if spec.base not in cast_slugs:
            issues.append(
                LintIssue(
                    scene_id=None,
                    severity="error",
                    code="unknown_character_state_base",
                    message=(
                        f"manifest: character_states['{state_slug}'].base "
                        f"'{spec.base}' matches no character in "
                        f"manifest.characters (known slugs: "
                        f"{sorted(cast_slugs) if cast_slugs else 'none'}) — add "
                        "the base character to the cast or fix the state's base "
                        "slug"
                    ),
                )
            )
    for phase_slug, spec in manifest.location_phases.items():
        if spec.base not in manifest.locations:
            issues.append(
                LintIssue(
                    scene_id=None,
                    severity="error",
                    code="unknown_location_phase_base",
                    message=(
                        f"manifest: location_phases['{phase_slug}'].base "
                        f"'{spec.base}' matches no registered location "
                        f"(known: "
                        f"{sorted(manifest.locations) if manifest.locations else 'none'}) "
                        "— declare the base location in 'locations' or fix the "
                        "phase's base slug"
                    ),
                )
            )
    for scene in manifest.scenes:
        if scene.chain_last_frame and scene.continue_from_scene is None:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="invalid_chain_last_frame",
                    message=(
                        f"scene {scene.scene_id:02d}: chain_last_frame is True "
                        "but continue_from_scene is None — a chained FL2VA clip "
                        "has no previous clip to chain its last frame from; set "
                        "continue_from_scene to the scene it continues or clear "
                        "chain_last_frame"
                    ),
                )
            )
    return issues


def _lint_trailer_two_char_pacing(manifest: ProjectManifest) -> list[LintIssue]:
    """Trailer 80/20 pacing: too many two-character scenes in one reel.

    adult_gon_vs_meruem v3: the audit trailer stacked back-to-back two-shot
    confrontations until every frame was a dialogue pair. The trailer style
    demands 75-85% single-character/empty scenes with at most 3-5 cleanly
    separated two-character scenes, so the rule fires only for
    ``style_mode == "trailer"`` reels with >= 12 scenes where the two-char
    ratio exceeds 35% (manifest-level issue: the defect is the reel, not a
    single scene).

    h3_native trailers are EXEMPT: a native multi-shot trailer conveys a
    confrontation as ONE multi-shot block (2-3 beats whose every shot is a
    two-character exchange by design), so the tts 80/20 scene pacing simply
    does not apply to it.
    """
    if manifest.dialogue_engine == "h3_native":
        return []
    if manifest.style_mode != "trailer" or len(manifest.scenes) < _TRAILER_PACING_MIN_SCENES:
        return []
    total = len(manifest.scenes)
    two_char = sum(1 for scene in manifest.scenes if len(scene.character_refs) >= 2)
    ratio = two_char / total
    if ratio <= _MAX_TWO_CHAR_RATIO:
        return []
    return [
        LintIssue(
            scene_id=None,
            severity="error",
            code="too_many_two_char_scenes",
            message=(
                f"manifest: {two_char}/{total} scenes ({ratio:.0%}) carry 2+ "
                "character_refs — the trailer 80/20 rule wants 75-85% "
                "single-character/empty scenes and at most 3-5 cleanly "
                "separated two-character scenes; split the exchanges into "
                "single-character shots"
            ),
        )
    ]


def _lint_h3_native_blocks(manifest: ProjectManifest) -> list[LintIssue]:
    """h3_native pacing guard: no tts-style micro-cuts, no micro-scene floods.

    ``dialogue_engine == "h3_native"`` renders each scene as ONE native
    multi-shot block (MiniMax H3 Ref2VA generates video, dialogue and foley
    in a single native pass). A Director answering the trailer micro-shot
    rules instead of the multi-shot rules saves a 14-scene 1.5-2.8 s
    manifest the native route was never designed for, so both shapes fire at
    ``error`` severity and ride the self-correction loop: any scene shorter
    than 4.0 s, or more than 8 scenes in the whole reel.
    """
    if manifest.dialogue_engine != "h3_native":
        return []
    issues: list[LintIssue] = []
    if len(manifest.scenes) > _H3_NATIVE_MAX_SCENES:
        issues.append(
            LintIssue(
                scene_id=None,
                severity="error",
                code="h3_native_micro_scenes",
                message=(
                    f"manifest: dialogue_engine='h3_native' got "
                    f"{len(manifest.scenes)} scenes — native mode renders 2-8 "
                    f"duration-scaled multi-shot blocks, never more than "
                    f"{_H3_NATIVE_MAX_SCENES}; merge the exchange into fewer, "
                    "longer native blocks (~5-15 s each)"
                ),
            )
        )
    for scene in manifest.scenes:
        if scene.duration_sec < _H3_NATIVE_MIN_BLOCK_SEC:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="h3_native_micro_scenes",
                    message=(
                        f"scene {scene.scene_id:02d}: duration_sec "
                        f"{scene.duration_sec:.1f}s is a tts-style micro-cut — "
                        f"h3_native blocks run at least "
                        f"{_H3_NATIVE_MIN_BLOCK_SEC:.1f}s (native beats run "
                        "~5-15 s); extend this beat or merge it into the next "
                        "one"
                    ),
                )
            )
    return issues


def _lint_h3_dialogue_shot_duration(manifest: ProjectManifest) -> list[LintIssue]:
    """h3_native dialogue shots shorter than the lip-sync-safe floor.

    adult_gon_vs_meruem v5 (3/10 -> 9.4/10): packing a full physical attack
    plus a long shout into a 2.0 s shot makes the native H3 audio overflow
    into the next shot, so the lip-sync lands on the WRONG character. Every
    ``[Shot N] At MM:SS.mmm,`` start is parsed from ``h3_script``; a shot's
    duration is the gap to the next start (the last shot runs to
    ``scene.duration_sec``). A shot carrying a ``<d>`` dialogue tag with a
    duration under :data:`_H3_DIALOGUE_SHOT_MIN_SEC` is an error: it feeds
    the Director self-correction loop, which must retime the shot (3.5-4.5 s
    ideal, close-up/static action only). Scripts without shot markers (tts
    mode, unfilled h3_script, prose directions) are ignored.
    """
    if manifest.dialogue_engine != "h3_native":
        return []
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        script = (scene.h3_script or "").strip()
        if not script:
            continue
        matches = list(_H3_SHOT_START_RE.finditer(script))
        if not matches:
            continue
        for index, match in enumerate(matches):
            start = int(match.group(2)) * 60 + float(match.group(3))
            if index + 1 < len(matches):
                nxt = matches[index + 1]
                end = int(nxt.group(2)) * 60 + float(nxt.group(3))
                shot_text = script[match.start() : nxt.start()]
            else:
                end = scene.duration_sec
                shot_text = script[match.start() :]
            duration = end - start
            if duration <= 0 or "<d>" not in shot_text.lower():
                continue
            if duration < _H3_DIALOGUE_SHOT_MIN_SEC:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="h3_dialogue_shot_too_short",
                        message=(
                            f"scene {scene.scene_id:02d}: [Shot {match.group(1)}] "
                            f"carries a <d> dialogue tag but lasts only "
                            f"{duration:.1f}s — the native audio overflows into "
                            "the next shot and H3 lip-syncs the WRONG character; "
                            "give every dialogue shot >= 3.5s (3.5-4.5s ideal, "
                            "close-up/static action only)"
                        ),
                    )
                )
    return issues


#: Angle-bracketed ``<Picture N>`` reference slot inside an h3_script.
_H3_PICTURE_REF_RE = re.compile(r"<Picture\s+(\d+)>")


def _lint_h3_script_picture_range(manifest: ProjectManifest) -> list[LintIssue]:
    """h3_native script referencing ``<Picture N>`` slots the renderer cannot resolve.

    The Director contract (prompts.py) tells the model to reference ONLY its
    own cast pictures because the renderer appends headless body sheets and
    the environment plate MECHANICALLY after the cast portraits. The old
    ``h3_missing_env_subject`` check contradicted that contract: it fired on
    exactly the well-formed cast-only scripts the contract demands. It is
    gone. What still breaks the render is a script that references
    ``<Picture N>`` BEYOND the slots that actually exist — cast portraits
    plus the environment plate when the scene declares a ``location_id``
    AND ``use_env_plate`` is not turned off (body sheets are disk-dependent
    and the linter cannot see them, but the contract forbids mentioning
    them anyway). Warning severity: the render ships, but H3 invents the
    identity of a picture that was never uploaded.

    Bloque A staged Ref2VA (``clip_route="staged_ref2va"``): the renderer
    claims ``<Picture 1>`` for the scene's keyframe and shifts the cast one
    slot right, so the scene resolves one MORE slot than its cast count —
    the Director still writes cast-only scripts (the shift is mechanical),
    and the raw cast numbers stay in range.
    """
    if manifest.dialogue_engine != "h3_native":
        return []
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        script = (scene.h3_script or "").strip()
        if not script:
            continue
        # use_env_plate=False keeps the plate OUT of the render, so the
        # slot stops counting here too (the reference genuinely cannot be
        # resolved anymore).
        env_slot = bool(scene.location_id) and scene.use_env_plate
        staged = scene.clip_route == "staged_ref2va"
        available = (
            len(scene.character_refs)
            + (1 if staged else 0)
            + (1 if env_slot else 0)
        )
        for match in _H3_PICTURE_REF_RE.finditer(script):
            ref_number = int(match.group(1))
            if ref_number > available:
                slot_parts = [f"{len(scene.character_refs)} cast portrait(s)"]
                if staged:
                    slot_parts.append("staged keyframe")
                if env_slot:
                    slot_parts.append("environment plate")
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="warning",
                        code="h3_picture_ref_out_of_range",
                        message=(
                            f"scene {scene.scene_id:02d}: h3_script references "
                            f"{match.group(0)} but the scene only resolves "
                            f"{available} reference slot(s) "
                            f"({', '.join(slot_parts)}) "
                            "— H3 will invent the missing picture"
                        ),
                    )
                )
                break  # one issue per scene is enough to flag the defect
    return issues


#: 2D style vocabulary that must never leak into an h3_native script (S4).
#: The Director sometimes carries the source medium's vocabulary over
#: ("anime grading", "manga panel composition", "cel-shaded rim light") and
#: H3 renders that 2D styling into supposedly live-action footage.
_ANIME_WORD_IN_SCRIPT_RE = re.compile(
    r"\b(?:anime|manga|cel[- ]shaded)\b", re.IGNORECASE
)

#: The ``detailed_description:`` section of the official 6-section script:
#: everything from the label up to the next section label (or the end of
#: the script). Used by the on-camera cast rule, which checks the shots —
#: subject_definitions/retention_analysis legitimately define EVERY cast
#: subject, on camera or not.
_H3_DETAILED_SECTION_RE = re.compile(
    r"detailed_description:\s*(.*?)"
    r"(?=\n\s*overall_soundscape:|\n\s*non_diegetic_music:|\Z)",
    re.DOTALL,
)


def _lint_anime_word_in_h3_script(manifest: ProjectManifest) -> list[LintIssue]:
    """2D style words inside h3_script (h3_native, anti-2D-leak guard S4).

    ``anime``/``manga``/``cel-shaded`` in the H3-Context-IR text pull 2D
    rendering into the native pass (the production scripts of
    asta_yuno_vs_licht_canon still carried "live-action anime sequence").
    Warning severity: the script still renders, but the footage comes back
    2D — describe real camera, light and physics instead.
    """
    if manifest.dialogue_engine != "h3_native":
        return []
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        script = scene.h3_script or ""
        if not script.strip():
            continue
        tokens = sorted(
            {
                match.group(0).lower()
                for match in _ANIME_WORD_IN_SCRIPT_RE.finditer(script)
            }
        )
        if tokens:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="warning",
                    code="anime_word_in_h3_script",
                    message=(
                        f"scene {scene.scene_id:02d}: h3_script contains 2D "
                        f"style word(s) "
                        f"{', '.join(repr(token) for token in tokens)} — H3 "
                        "renders 2D/anime styling into supposedly live-action "
                        "footage; describe real camera, light and physics "
                        "instead"
                    ),
                )
            )
    return issues


def _lint_unused_character_ref_in_h3_script(
    manifest: ProjectManifest,
) -> list[LintIssue]:
    """Cast hygiene rule (h3_native, S4): a ``character_refs`` member whose
    ``<Subject N>`` never appears in the script's ``detailed_description``.

    Every cast portrait is uploaded as ``<Picture N>`` and H3 stages that
    face somewhere in the block — an off-camera cast member produces ghost
    faces and stray close-ups. Only fires when the script actually carries
    ``[Shot N]`` markers (a script without shots has no on-camera beats to
    check); a malformed script without the ``detailed_description:`` label
    falls back to the whole script (lenient: any mention counts).
    """
    if manifest.dialogue_engine != "h3_native":
        return []
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        script = (scene.h3_script or "").strip()
        if not script or not _H3_SHOT_START_RE.search(script):
            continue
        if not scene.character_refs:
            continue
        section = _H3_DETAILED_SECTION_RE.search(script)
        detailed = section.group(1) if section else script
        for index, slug in enumerate(scene.character_refs, start=1):
            if f"<Subject {index}>" not in detailed:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="warning",
                        code="unused_character_ref_in_h3_script",
                        message=(
                            f"scene {scene.scene_id:02d}: <Subject {index}> "
                            f"({slug}) is in character_refs but never appears "
                            "in detailed_description — H3 stages every "
                            "uploaded face somewhere; cast only characters "
                            "physically on camera"
                        ),
                    )
                )
    return issues


def _lint_location_negative_traps(manifest: ProjectManifest) -> list[LintIssue]:
    """Negated scene nouns in ``locations`` (image-model word-traps).

    "zero buildings" / "no trees" / "without signs" in a location
    description paint the negated noun as a POSITIVE token on the plate
    (adult_gon_vs_meruem v5: "zero shacks, zero signs" grew shacks and
    signs). Warning severity: the plate still renders, but describe ONLY
    what exists — ``comfy._strip_negative_noun_clauses`` removes the traps
    from the rendered prompt as a second layer.
    """
    issues: list[LintIssue] = []
    for loc_id, description in manifest.locations.items():
        if not description:
            continue
        match = _LOCATION_NEGATIVE_TRAP_RE.search(description)
        if match:
            issues.append(
                LintIssue(
                    scene_id=None,
                    severity="warning",
                    code="negative_noun_trap_in_location",
                    message=(
                        f"location '{loc_id}': '{match.group(0)}' is a negated "
                        "scene noun — the image models render the negated noun "
                        "as a positive word-trap; describe ONLY what exists "
                        "(cracked arena sand, red pillars, a clean sky)"
                    ),
                )
            )
    return issues


def _lint_combat_rules(manifest: ProjectManifest) -> list[LintIssue]:
    """Off-canon beam/shield attacks the manifest's own combat_rules forbid."""
    rules = manifest.combat_rules.lower()
    if not any(marker in rules for marker in _COMBAT_PROHIBITION_MARKERS):
        return []
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        for text in _scene_texts(scene):
            hit = _any_token(text, _COMBAT_FORBIDDEN_TOKENS)
            if hit:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="combat_rule_violation",
                        message=(
                            f"scene {scene.scene_id:02d}: combat_rules forbid ray/"
                            f"shield attacks but a prompt asks for '{hit}'"
                        ),
                    )
                )
                break
    return issues


def _lint_vocal_tokens_in_audio_fields(manifest: ProjectManifest) -> list[LintIssue]:
    """Vocal words and engine roars hiding inside ``sfx_cue``.

    MMAudio's Synchformer turns vocal tokens into hallucinated speech over
    the foley bed (the "I bet" / "like sugar" artifacts the h3_native work
    unit exists to prevent), so ANY vocal token in ``sfx_cue`` is an error:
    dialogue belongs in ``narration_text`` (tts) or the ``<d>[...]</d>`` tag
    (h3_native). Aura/dread roars are a warning: MMAudio resolves them into
    a literal engine roar over a dark-fantasy shot.

    h3_native exception: the native A/V pass renders physical combat
    vocalizations (grunts, growls, pants, roars, battle cries) well and the
    BLOCKBUSTER prompt rules ASK for them in pure-action shots, so only the
    speech traps (:data:`_H3_NATIVE_VOCAL_SFX_TOKENS`) fire there; combat
    vocalizations never do. The tts rule set is untouched.
    """
    native = manifest.dialogue_engine == "h3_native"
    vocal_tokens = _H3_NATIVE_VOCAL_SFX_TOKENS if native else _VOCAL_SFX_TOKENS
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        cue = scene.sfx_cue
        if not cue.strip():
            continue
        hit = _any_token(cue, vocal_tokens)
        if hit:
            if native:
                message = (
                    f"scene {scene.scene_id:02d}: sfx_cue carries the speech "
                    f"word '{hit}' — H3 native audio hallucinates spoken "
                    "dialogue over the foley bed; physical combat "
                    "vocalizations (grunts, roars, battle cries) are allowed "
                    "in sfx_cue, but speech belongs in the <d>[Language] "
                    "...</d> tag inside h3_script"
                )
            else:
                message = (
                    f"scene {scene.scene_id:02d}: sfx_cue carries the vocal "
                    f"word '{hit}' — MMAudio hallucinates speech over the "
                    "foley bed; move the line to narration_text (tts) or "
                    "the <d>[...]</d> dialogue tag (h3_native)"
                )
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="vocal_word_in_sfx_cue",
                    message=message,
                )
            )
            continue
        roar = _any_token(cue, _ENGINE_ROAR_TOKENS)
        if roar:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="warning",
                    code="engine_roar_in_sfx_cue",
                    message=(
                        f"scene {scene.scene_id:02d}: sfx_cue '{roar}' resolves "
                        "into a literal engine roar in the foley bed — describe "
                        "the energy instead (e.g. 'pressure wave', 'dread hum')"
                    ),
                )
            )
    return issues


def _lint_male_pitch_drift(manifest: ProjectManifest) -> list[LintIssue]:
    """``voice_instruct`` instructions whose pitch drifts off a male anchor.

    Qwen3-TTS voice design follows the pitch words, not the gender word: a
    ``male`` instruction carrying ``pitch rising`` / ``high-pitched`` /
    ``bright`` / ``cracked`` WITHOUT a ``deep`` / ``baritone`` / ``low``
    anchor drifts toward a feminine/child timbre. Warning severity: the
    render ships, the voice is just wrong for the cast.
    """
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        instruct = scene.voice_instruct
        if not instruct:
            continue
        lowered = instruct.lower()
        if "male" not in lowered:
            continue
        if any(anchor in lowered for anchor in _MALE_ANCHOR_TOKENS):
            continue
        drift = _any_token(lowered, _MALE_DRIFT_TOKENS)
        if drift:
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="warning",
                    code="male_pitch_drift_in_voice_instruct",
                    message=(
                        f"scene {scene.scene_id:02d}: voice_instruct says 'male' "
                        f"but pairs it with '{drift}' and no deep/baritone/low "
                        "anchor — Qwen3-TTS will drift the timbre feminine or "
                        "childish; anchor the pitch explicitly"
                    ),
                )
            )
    return issues


def _lint_unclosed_signs(text: str, scene_id: int | None) -> list[LintIssue]:
    """Spanish-style duplicated unclosed signs (¡...¡ without the closing !)."""
    issues: list[LintIssue] = []
    if text.count("¡") > text.count("!"):
        issues.append(
            LintIssue(
                scene_id=scene_id,
                severity="warning",
                code="unclosed_sign",
                message=(
                    f"{'scene ' + f'{scene_id:02d}' if scene_id is not None else 'manifest'}: "
                    "unclosed '¡' — every ¡ needs its closing '!'"
                ),
            )
        )
    if text.count("¿") > text.count("?"):
        issues.append(
            LintIssue(
                scene_id=scene_id,
                severity="warning",
                code="unclosed_sign",
                message=(
                    f"{'scene ' + f'{scene_id:02d}' if scene_id is not None else 'manifest'}: "
                    "unclosed '¿' — every ¿ needs its closing '?'"
                ),
            )
        )
    return issues


def _lint_subtitle_signs(manifest: ProjectManifest) -> list[LintIssue]:
    """Unclosed ¡/¿ signs in subtitles and audience-facing strings."""
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        if scene.subtitle_text:
            issues.extend(_lint_unclosed_signs(scene.subtitle_text, scene.scene_id))
    for text in (
        manifest.hook_text_overlay,
        manifest.caption,
        manifest.cta_comment_question,
    ):
        issues.extend(_lint_unclosed_signs(text, None))
    return issues


# ---------------------------------------------------------------------------
# Bloque B: WorldState continuity rules
# ---------------------------------------------------------------------------
#
# Every rule below is a NO-OP when ``scene.world_state is None`` (old
# manifests keep their historical behavior). The world contract is the
# ground truth the prompts must obey: a prompt that puts a grounded
# character in flight, hands a weapon to an unarmed contract, makes declared
# allies attack each other or references an off-screen character is a
# guaranteed visual contradiction — error severity.

#: Aerial phrases that contradict altitude="grounded": the prompt cannot
#: have the character flying while the contract pins them to a surface.
_SPATIAL_AERIAL_PATTERNS = (
    re.compile(r"\bflying\b", re.IGNORECASE),
    re.compile(r"\bsoaring\b", re.IGNORECASE),
    re.compile(r"\bhovering\b", re.IGNORECASE),
    re.compile(r"\bfloating\b", re.IGNORECASE),
    re.compile(r"\bmid-air\b", re.IGNORECASE),
    re.compile(r"\bin the air\b", re.IGNORECASE),
    re.compile(r"\bgliding\b", re.IGNORECASE),
)

#: Ground phrases that contradict altitude="airborne".
_SPATIAL_GROUND_PATTERNS = (
    re.compile(r"\bstanding on the ground\b", re.IGNORECASE),
    re.compile(r"\bfeet on the ground\b", re.IGNORECASE),
    re.compile(r"\bplanted on the ground\b", re.IGNORECASE),
    re.compile(r"\bon solid ground\b", re.IGNORECASE),
)

#: Aquatic phrases that contradict a grounded/airborne altitude.
_SPATIAL_AQUATIC_PATTERNS = (
    re.compile(r"\bunderwater\b", re.IGNORECASE),
    re.compile(r"\bsubmerged\b", re.IGNORECASE),
    re.compile(r"\bswimming\b", re.IGNORECASE),
    re.compile(r"\bdiving\b", re.IGNORECASE),
    re.compile(r"\bbeneath the water\b", re.IGNORECASE),
)

#: Negation scan for regex banks: a match whose 24-character left context
#: ends in no/never/without/not (optionally + one intervening word) is an
#: explicit denial, not a positive mention ("not flying", "without a
#: weapon"). Word-boundary anchored so "nothing" never negates "flying".
_NEGATED_PATTERN_PREFIX_RE = re.compile(
    r"\b(?:no|not|never|without)\s*(?:\w+\s+)?$"
)

#: Inanimate object/prop/VFX vocabulary for the grounded-aerial exemption:
#: an aerial token whose short neighbourhood contains one of these nouns
#: describes the OBJECT moving, not the character ('floating golden Dharma
#: wheel', 'flying glass shards', 'flying cars' — the mahoraga_vs_sukuna_h3
#: false positives). Word-boundary anchored so 'moonlight' never matches
#: 'light' and 'scatter' never matches 'car'.
_AERIAL_OBJECT_NOUNS = (
    "wheel",
    "dharma",
    "halo",
    "ring",
    "rings",
    "orb",
    "orbs",
    "crown",
    "glass",
    "shard",
    "shards",
    "fragment",
    "fragments",
    "debris",
    "boulder",
    "boulders",
    "rock",
    "rocks",
    "rubble",
    "masonry",
    "concrete",
    "dust",
    "ash",
    "ember",
    "embers",
    "spark",
    "sparks",
    "smoke",
    "mist",
    "car",
    "cars",
    "sedan",
    "sedans",
    "vehicle",
    "vehicles",
    "weapon",
    "sword",
    "blade",
    "cable",
    "cables",
    "pillar",
    "slab",
    "slabs",
    "talisman",
    "aura",
    "light",
    "wisp",
    "wisps",
    "feather",
    "feathers",
    "rain",
    "water",
    "drop",
    "drops",
    "bird",
    "birds",
)

_AERIAL_OBJECT_NOUN_RE = re.compile(
    r"\b(?:" + "|".join(_AERIAL_OBJECT_NOUNS) + r")\b",
    re.IGNORECASE,
)

#: Characters scanned either side of an aerial token for object nouns.
_AERIAL_OBJECT_WINDOW = 32

#: Characters of left context scanned for the closest character mention
#: (display name, slug or <Subject N>) that ties an aerial token to a
#: specific character — the grammatical-subject position.
_AERIAL_TIE_WINDOW = 40

#: Weapon vocabulary for the equipment rule: a POSITIVE mention of any of
#: these tokens in a scene's prompts must be accounted for by some armed
#: character's ``world_state`` contract (empty weapon = unarmed).
_WEAPON_TOKENS = (
    "sword",
    "katana",
    "blade",
    "knife",
    "dagger",
    "spear",
    "axe",
    "bow",
    "arrow",
    "gun",
    "pistol",
    "rifle",
    "staff",
    "lance",
    "club",
    "mace",
    "harpoon",
    "crossbow",
)

#: Attack verbs for the friendly-fire proximity scan: when an ally's name
#: and ANOTHER ally's name both appear within the verb's neighbourhood,
#: the prompt describes allies fighting each other.
_ATTACK_VERB_RE = re.compile(
    r"\b(?:attacks?|attacking|strikes?|striking|punch(?:es|ing)?|kicks?|"
    r"kicking|slashes?|slashing|stabs?|stabbing|shoots?|shooting|hits?|"
    r"hitting|blasts?|smashes?|bites?|claws?)\b",
    re.IGNORECASE,
)

#: Character neighbourhood (characters) scanned around each attack verb.
_ALLY_PROXIMITY_WINDOW = 80


def _positive_pattern_hit(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> re.Match[str] | None:
    """First match of ``patterns`` in ``text`` that is NOT negated.

    Mirrors :func:`_find_positive_token` for regex banks: "not flying",
    "without a weapon" and "never submerged" are explicit denials and never
    contradict the world contract.
    """
    for pattern in patterns:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 24) : match.start()]
            if not _NEGATED_PATTERN_PREFIX_RE.search(prefix):
                return match
    return None


def _positive_pattern_hits(
    text: str, patterns: tuple[re.Pattern[str], ...]
) -> list[re.Match[str]]:
    """Every non-negated match of ``patterns`` in ``text``.

    Plural counterpart of :func:`_positive_pattern_hit`: the grounded-aerial
    exemption judges EACH occurrence on its own, so one exempt object-motion
    phrase ('flying glass shards') never masks a genuine aerial contradiction
    elsewhere in the same prompt ('Mahoraga hovering mid-air').
    """
    hits: list[re.Match[str]] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 24) : match.start()]
            if not _NEGATED_PATTERN_PREFIX_RE.search(prefix):
                hits.append(match)
    return hits


def _aerial_token_describes_object(text: str, match: re.Match[str]) -> bool:
    """True when an aerial token's neighbourhood names an inanimate object.

    'floating golden Dharma wheel', 'flying glass shards', 'flying cars':
    the token belongs to the prop/VFX in motion, not to a character's
    altitude, so it can never contradict the grounded contract.
    """
    window = text[
        max(0, match.start() - _AERIAL_OBJECT_WINDOW) : match.end()
        + _AERIAL_OBJECT_WINDOW
    ]
    return _AERIAL_OBJECT_NOUN_RE.search(window) is not None


def _closest_character_mention(
    text: str,
    token_start: int,
    characters: dict[str, CharacterWorldState],
    names: dict[str, str],
    character_refs: list[str],
) -> str | None:
    """Slug whose mention sits closest to the LEFT of an aerial token.

    The subject-verb position decides WHO moves: 'Sukuna flying above
    Mahoraga' ties the token to Sukuna (legitimately exempt for grounded
    Mahoraga when Sukuna is airborne), 'Mahoraga floating through the night
    sky' ties it to Mahoraga (a genuine contradiction). Mentions are the
    display name, the slug or the <Subject N> label of the scene's
    character_refs. None when no contract character is mentioned within the
    tie window — a global/scenery token ('mid-air' over a mixed scene).
    """
    lowered = text.lower()
    prefix = lowered[max(0, token_start - _AERIAL_TIE_WINDOW) : token_start]
    closest_slug: str | None = None
    closest_pos = -1
    for slug in characters:
        labels = [names.get(slug, slug).lower(), slug.lower()]
        if slug in character_refs:
            labels.append(f"<subject {character_refs.index(slug) + 1}>")
        for label in labels:
            pos = prefix.rfind(label)
            if pos > closest_pos:
                closest_pos = pos
                closest_slug = slug
    return closest_slug


def _first_aerial_contradiction(
    text: str,
    slug: str,
    characters: dict[str, CharacterWorldState],
    names: dict[str, str],
    scene: Scene,
) -> re.Match[str] | None:
    """First aerial phrase occurrence that truly contradicts grounded ``slug``.

    Two exemption classes keep production prompts honest (the six
    mahoraga_vs_sukuna_h3 false positives):
    1. OBJECT motion — an inanimate noun within :data:`_AERIAL_OBJECT_WINDOW`
       characters of the token ('floating golden Dharma wheel', 'flying glass
       shards', 'flying cars'): the prop/VFX moves, the character does not.
    2. AIRBORNE CASTMATE — an on-screen airborne character in the SAME
       scene's contract legitimately owns a global token ('mid-air' in a
       mixed scene), UNLESS the grounded character's own name/slug/<Subject
       N> is the closest mention to the token's left (the tie exception:
       'Mahoraga hovering mid-air while Sukuna lands' is still a lie).
    Negated occurrences ('not flying') are skipped as always, and the
    exemption never leaks across scenes: only the scene's own contract
    counts, so an airborne->grounded transition without transition_delta
    re-arms the rule immediately.
    """
    airborne_castmate = any(
        state.altitude == "airborne" and state.on_screen
        for other, state in characters.items()
        if other != slug
    )
    for match in _positive_pattern_hits(text, _SPATIAL_AERIAL_PATTERNS):
        if _aerial_token_describes_object(text, match):
            continue
        if airborne_castmate and (
            _closest_character_mention(
                text, match.start(), characters, names, scene.character_refs
            )
            != slug
        ):
            continue
        return match
    return None


def _world_state_characters(
    manifest: ProjectManifest, scene: Scene
) -> dict[str, CharacterWorldState]:
    """The scene's world contract characters (empty when None)."""
    if scene.world_state is None:
        return {}
    return dict(scene.world_state.characters)


def _display_name_map(manifest: ProjectManifest) -> dict[str, str]:
    """slugified character name -> original display name."""
    return {slugify_name(name): name for name in manifest.characters}


def _lint_spatial_teleport(manifest: ProjectManifest) -> list[LintIssue]:
    """Altitude contradictions between the prompts and world_state (Bloque B).

    Per character: ``grounded`` + an aerial phrase, ``airborne`` + a ground
    phrase, ``submerged`` + ground/aerial, or a grounded/airborne character
    + an aquatic phrase is a spatial teleport the render cannot honour.
    ``altitude="unknown"`` is never flagged (undetermined is legal).

    The grounded + aerial scan is exemption-aware
    (:func:`_first_aerial_contradiction`): an aerial token that describes an
    inanimate object in motion ('floating golden Dharma wheel', 'flying
    glass shards') or that belongs to an on-screen airborne castmate of the
    SAME scene ('mid-air' in a mixed scene) is not a contradiction of the
    grounded character — unless the grounded character's own name/slug/
    <Subject N> is tied to the token.
    """
    issues: list[LintIssue] = []
    names = _display_name_map(manifest)
    for scene in manifest.scenes:
        characters = _world_state_characters(manifest, scene)
        if not characters:
            continue
        texts = _scene_texts(scene)
        for slug, state in characters.items():
            altitude = state.altitude
            if altitude == "unknown":
                continue
            banks: tuple[tuple[re.Pattern[str], ...], ...] = ()
            if altitude == "grounded":
                banks = (_SPATIAL_AERIAL_PATTERNS,)
            elif altitude == "airborne":
                banks = (_SPATIAL_GROUND_PATTERNS,)
            elif altitude == "submerged":
                banks = (
                    _SPATIAL_AERIAL_PATTERNS + _SPATIAL_GROUND_PATTERNS,
                )
            for bank in banks:
                for text in texts:
                    # grounded only ever carries the aerial bank, so the
                    # exemption-aware scan replaces the plain one there;
                    # every other bank keeps the first-positive-hit scan.
                    hit = (
                        _first_aerial_contradiction(
                            text, slug, characters, names, scene
                        )
                        if altitude == "grounded"
                        else _positive_pattern_hit(text, bank)
                    )
                    if hit:
                        issues.append(
                            LintIssue(
                                scene_id=scene.scene_id,
                                severity="error",
                                code="spatial_teleport_violation",
                                message=(
                                    f"scene character '{slug}' has altitude "
                                    f"'{altitude}' but the prompt says "
                                    f"'{hit.group(0)}' — rewrite the prompt to "
                                    "match the world contract (or fix the "
                                    "contract)"
                                ),
                            )
                        )
                        break
            if altitude in ("grounded", "airborne"):
                for text in texts:
                    hit = _positive_pattern_hit(text, _SPATIAL_AQUATIC_PATTERNS)
                    if hit:
                        issues.append(
                            LintIssue(
                                scene_id=scene.scene_id,
                                severity="error",
                                code="spatial_teleport_violation",
                                message=(
                                    f"scene character '{slug}' has altitude "
                                    f"'{altitude}' but the prompt says "
                                    f"'{hit.group(0)}' — rewrite the prompt to "
                                    "match the world contract (or fix the "
                                    "contract)"
                                ),
                            )
                        )
                        break
    return issues


def _lint_equipment_contradiction(manifest: ProjectManifest) -> list[LintIssue]:
    """Weapon tokens in the prompts no armed world_state contract owns.

    A positive weapon mention (negation-aware, via
    :func:`_find_positive_token`) must belong to SOME character whose
    ``world_state`` weapon accounts for it — the armed castmate exemption:
    a shared prompt may legitimately hand the sword to the character that
    actually holds it.
    """
    issues: list[LintIssue] = []
    for scene in manifest.scenes:
        characters = _world_state_characters(manifest, scene)
        if not characters:
            continue
        armed = {
            state.weapon.strip().lower()
            for state in characters.values()
            if state.weapon.strip()
        }
        for text in _scene_texts(scene):
            hit = _find_positive_token(text, _WEAPON_TOKENS)
            if hit is None:
                continue
            owned = any(
                hit in weapon or weapon in hit for weapon in armed
            )
            if not owned:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="equipment_contradiction",
                        message=(
                            f"the prompt positively mentions '{hit}' but no "
                            "character's world_state carries that weapon — "
                            "arm the character in the contract or remove the "
                            "weapon from the prompt"
                        ),
                    )
                )
                break
    return issues


def _lint_friendly_fire(manifest: ProjectManifest) -> list[LintIssue]:
    """Declared allies attacking each other in the prompts (Bloque B).

    Two findings: (1) contract-level — a slug listed in BOTH ``allies`` and
    ``opponents`` is a broken faction declaration; (2) prompt-level — an
    attack verb whose ±80-character neighbourhood contains two DIFFERENT
    allies' names (display name or slug) describes allies fighting.
    """
    issues: list[LintIssue] = []
    names = _display_name_map(manifest)
    for scene in manifest.scenes:
        world = scene.world_state
        if world is None:
            continue
        ally_slugs = {slug for group in world.allies for slug in group}
        opponent_slugs = {slug for group in world.opponents for slug in group}
        for slug in sorted(ally_slugs & opponent_slugs):
            issues.append(
                LintIssue(
                    scene_id=scene.scene_id,
                    severity="error",
                    code="friendly_fire_contradiction",
                    message=(
                        f"character '{slug}' is declared in BOTH allies and "
                        "opponents — pick one side"
                    ),
                )
            )
        groups = [group for group in world.allies if len(group) >= 2]
        if not groups:
            continue
        texts = _scene_texts(scene)
        for group in groups:
            for text in texts:
                lowered = text.lower()
                for verb in _ATTACK_VERB_RE.finditer(text):
                    window = lowered[max(0, verb.start() - _ALLY_PROXIMITY_WINDOW) : verb.end() + _ALLY_PROXIMITY_WINDOW]
                    present = [
                        slug
                        for slug in group
                        if any(
                            name in window
                            for name in (names.get(slug, slug).lower(), slug.lower())
                        )
                    ]
                    if len(present) >= 2:
                        issues.append(
                            LintIssue(
                                scene_id=scene.scene_id,
                                severity="error",
                                code="friendly_fire_contradiction",
                                message=(
                                    f"allies {' and '.join(sorted(present))} "
                                    "are on the same side but the prompt has "
                                    "them attacking each other near "
                                    f"'{verb.group(0)}'"
                                ),
                            )
                        )
                        break
                else:
                    continue
                break
    return issues


def _lint_offscreen_character_refs(manifest: ProjectManifest) -> list[LintIssue]:
    """Off-screen characters referenced in refs or prompts (Bloque B).

    A character whose ``world_state.on_screen`` is False must never appear
    in ``character_refs`` nor be positively named in the scene's prompts —
    every reference renders a face the contract says is absent.
    """
    issues: list[LintIssue] = []
    names = _display_name_map(manifest)
    for scene in manifest.scenes:
        characters = _world_state_characters(manifest, scene)
        if not characters:
            continue
        texts = " ".join(_scene_texts(scene)).lower()
        for slug, state in sorted(characters.items()):
            if state.on_screen:
                continue
            if slug in scene.character_refs:
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="offscreen_character_in_refs",
                        message=(
                            f"character '{slug}' is off-screen per "
                            "world_state but appears in character_refs"
                        ),
                    )
                )
            display = names.get(slug, slug).lower()
            if display and re.search(rf"\b{re.escape(display)}\b", texts):
                issues.append(
                    LintIssue(
                        scene_id=scene.scene_id,
                        severity="error",
                        code="offscreen_character_in_refs",
                        message=(
                            f"character '{slug}' is off-screen per "
                            f"world_state but the prompts name '{display}'"
                        ),
                    )
                )
    return issues


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def lint_manifest(manifest: ProjectManifest) -> list[LintIssue]:
    """Run every anti-hallucination rule over a validated manifest.

    Returns one :class:`LintIssue` per finding (scene order, then rule
    order). The result is deterministic: the same manifest always yields the
    same issues in the same order.
    """
    issues: list[LintIssue] = []
    issues.extend(_lint_profile_contradictions(manifest))
    issues.extend(_lint_i2v_poisons(manifest))
    issues.extend(_lint_ragdoll_poses(manifest))
    issues.extend(_lint_picture_refs(manifest))
    issues.extend(_lint_character_ref_order(manifest))
    issues.extend(_lint_state_and_phase_refs(manifest))
    issues.extend(_lint_trailer_two_char_pacing(manifest))
    issues.extend(_lint_h3_native_blocks(manifest))
    issues.extend(_lint_h3_dialogue_shot_duration(manifest))
    issues.extend(_lint_h3_script_picture_range(manifest))
    issues.extend(_lint_anime_word_in_h3_script(manifest))
    issues.extend(_lint_unused_character_ref_in_h3_script(manifest))
    issues.extend(_lint_location_negative_traps(manifest))
    issues.extend(_lint_combat_rules(manifest))
    issues.extend(_lint_vocal_tokens_in_audio_fields(manifest))
    issues.extend(_lint_male_pitch_drift(manifest))
    issues.extend(_lint_subtitle_signs(manifest))
    issues.extend(_lint_spatial_teleport(manifest))
    issues.extend(_lint_equipment_contradiction(manifest))
    issues.extend(_lint_friendly_fire(manifest))
    issues.extend(_lint_offscreen_character_refs(manifest))
    return issues