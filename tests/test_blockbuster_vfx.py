"""Unit tests for the Blockbuster Anime VFX & Camera Physics work unit.

Three surfaces unlock the h3_native anime-blockbuster aesthetic WITHOUT
degrading the tts protections:

1. ``_lint_vocal_tokens_in_audio_fields``: h3_native allows physical
   combat vocalizations (grunts, roars, battle cries) in ``sfx_cue`` —
   MiniMax H3 renders them natively — while still erroring on the speech
   traps; the tts rule set is untouched.
2. ``character_states`` / ``location_phases`` awareness: a state slug
   occupies its base character's canonical order position and inherits the
   base profile (the state prompt declares the ONLY change), and dangling
   bases / orphan chains fire the three new error codes.
3. The prompt surface: H3_MULTISHOT_RULES carries the BLOCKBUSTER
   subsection, DIRECTOR_SYSTEM_PROMPT documents every new optional field,
   and the h3_native pacing line mentions the new tools without ever
   mentioning MMAudio (the trailer-drop test pins that).
"""

from __future__ import annotations

from typing import Any

import pytest

from studio import director
from studio.linter import lint_manifest
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_linter.py)
# ---------------------------------------------------------------------------


def make_scene(**overrides: Any) -> dict:
    """Return a valid scene dict, applying any overrides."""
    scene: dict = {
        "scene_id": 1,
        "duration_sec": 3.0,
        "narration_text": "",
        "image_prompt": (
            "Photorealistic cinematic portrait in the rain, 85mm lens, detailed "
            "skin texture, dark fantasy live-action film still"
        ),
        "negative_prompt": "cartoon, anime, watermark",
        "motion_prompt": "Slow push-in on the face as rain droplets fall",
        "camera_movement": "push_in",
        "sfx_cue": "heavy rain, distant thunder",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict:
    """Return a valid lint-clean manifest dict (4 scenes)."""
    manifest: dict = {
        "project_id": "lint_test",
        "title": "Lint Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Rain never stopped",
        "caption": "Dark fantasy short shot in 1989 Shibuya.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Would you walk past him?",
        "characters": ["Levi Ackerman"],
        "character_profiles": {
            "levi_ackerman": "pale slim man, black undercut, stern red eyes",
        },
        "scenes": [
            make_scene(scene_id=1, duration_sec=4.0, character_refs=["levi_ackerman"]),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    }
    manifest.update(overrides)
    return manifest


def _h3_native_manifest_dict() -> dict:
    """A lint-clean 2-scene h3_native manifest (the multi-shot minimum)."""
    return make_manifest(
        dialogue_engine="h3_native",
        target_duration_sec=16.0,
        scenes=[
            make_scene(scene_id=1, duration_sec=8.0, character_refs=["levi_ackerman"]),
            make_scene(scene_id=2, duration_sec=8.0),
        ],
    )


def _patch_scene(data: dict, scene_id: int, **overrides: Any) -> dict:
    """Patch one scene of the baseline manifest in place."""
    for scene in data["scenes"]:
        if scene["scene_id"] == scene_id:
            scene.update(overrides)
    return data


def lint_codes(manifest_dict: dict) -> list[tuple[str, str]]:
    """[(severity, code), ...] for a manifest dict, in emission order."""
    manifest = ProjectManifest.model_validate(manifest_dict)
    return [(issue.severity, issue.code) for issue in lint_manifest(manifest)]


# ---------------------------------------------------------------------------
# 1. Vocal rule: h3_native combat vocalizations vs tts speech traps
# ---------------------------------------------------------------------------


def _h3_manifest_with_cue(cue: str) -> dict:
    data = _h3_native_manifest_dict()
    data["scenes"][0]["sfx_cue"] = cue
    return data


@pytest.mark.parametrize(
    "cue",
    [
        "deep battle roar, armor plates clanging",
        "a raw grunt as the blade connects",
        "sharp shout, boots skidding in wet dirt",
        "distant scream echoing across the ruins",
        "heavy panting between swings",
        "a sharp gasp as the light fades",
        "one last yell before the charge",
        "battle cry over the collapsing bridge",
    ],
)
def test_h3_native_allows_combat_vocalizations_in_sfx_cue(cue: str) -> None:
    """H3 renders physical combat vocalizations natively and the BLOCKBUSTER
    prompt rules ASK for them in pure-action shots: they never fire
    vocal_word_in_sfx_cue in h3_native mode."""
    codes = lint_codes(_h3_manifest_with_cue(cue))
    assert ("error", "vocal_word_in_sfx_cue") not in codes, cue


@pytest.mark.parametrize(
    "token", ["speech", "talking", "whisper", "mutter", "singing"]
)
def test_h3_native_still_blocks_speech_tokens_in_sfx_cue(token: str) -> None:
    """The native exception is engine-scoped to COMBAT vocalizations: the
    speech traps (the words that make the native audio hallucinate spoken
    dialogue) still error, and the message points at the <d>[Language]
    ...</d> tag."""
    data = _h3_manifest_with_cue(f"rain, {token} between the swings")
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "vocal_word_in_sfx_cue"]
    assert len(hits) == 1, token
    assert hits[0].severity == "error"
    assert hits[0].scene_id == 1
    assert "<d>[Language]" in hits[0].message
    assert "combat vocalizations" in hits[0].message


@pytest.mark.parametrize(
    "token", ["vocal", "voice", "laugh", "giggle"]
)
def test_h3_native_error_set_is_exactly_the_speech_traps(token: str) -> None:
    """The h3_native error set is EXACTLY the speech traps: the remaining
    tts tokens (vocal/voice/laugh/giggle) no longer fire in native mode —
    the combat-vocalization allowance is implemented as a narrower error
    set, not a keyword exclusion list."""
    data = _h3_manifest_with_cue(f"rain, a distant {token}")
    codes = lint_codes(data)
    assert ("error", "vocal_word_in_sfx_cue") not in codes, token


@pytest.mark.parametrize(
    "token",
    [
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
    ],
)
def test_tts_vocal_rule_is_untouched(token: str) -> None:
    """Backward compatibility: the tts engine keeps erroring on EVERY
    vocal token — the h3_native exception never leaks into tts."""
    data = _patch_scene(make_manifest(), 1, sfx_cue=f"rain, {token} hits")
    codes = lint_codes(data)
    assert ("error", "vocal_word_in_sfx_cue") in codes, token


def test_h3_native_engine_roar_warning_is_unchanged() -> None:
    """The aura/dread engine-roar WARNING is not part of the combat
    vocalization exception: it still fires in native mode (the cue
    describes energy, not a machine)."""
    data = _h3_manifest_with_cue("aura roar swell")
    codes = lint_codes(data)
    assert ("warning", "engine_roar_in_sfx_cue") in codes
    assert ("error", "vocal_word_in_sfx_cue") not in codes


# ---------------------------------------------------------------------------
# 2. character_states: canonical order + profile inheritance
# ---------------------------------------------------------------------------


def _two_fighter_manifest(**overrides: Any) -> dict:
    """A 2-character lint-clean baseline with both profiles declared."""
    return make_manifest(
        characters=["Levi Ackerman", "Eren Yeager"],
        character_profiles={
            "levi_ackerman": "pale slim man, black undercut, stern red eyes",
            "eren_yeager": "brown-haired soldier, nape-length hair, green eyes",
        },
        target_duration_sec=15.0,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=4.0,
                character_refs=["levi_ackerman", "eren_yeager"],
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
        **overrides,
    )


_BATTLE_WORN_STATE = {
    "base": "eren_yeager",
    "prompt": "heavy battle damage, torn cloak, blood streak on the jaw",
}


def test_state_slug_occupies_its_base_characters_canonical_position() -> None:
    """A battle-damaged variant of fighter 2 still IS fighter 2: the order
    rule resolves the state slug through its .base, so a canonical-order
    scene referencing the state never trips reversed_character_refs."""
    data = _two_fighter_manifest(character_states={"eren_battle_worn": dict(_BATTLE_WORN_STATE)})
    data["scenes"][0]["character_refs"] = ["levi_ackerman", "eren_battle_worn"]
    codes = lint_codes(data)
    assert ("error", "reversed_character_refs") not in codes
    assert ("error", "unknown_character_state_base") not in codes


def test_reversed_state_refs_still_fire() -> None:
    """The state resolves to the base position, so a REVERSED list still
    fires (the fix removes the false positive, never the real one)."""
    data = _two_fighter_manifest(character_states={"eren_battle_worn": dict(_BATTLE_WORN_STATE)})
    data["scenes"][0]["character_refs"] = ["eren_battle_worn", "levi_ackerman"]
    codes = lint_codes(data)
    assert ("error", "reversed_character_refs") in codes


def _bald_state_manifest(state_prompt: str) -> dict:
    """Bald base profile + a mane state + a scene prompting the mane."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "bald shell-headed creature, no head hair"},
        character_states={
            "levi_mane_state": {"base": "levi_ackerman", "prompt": state_prompt}
        },
    )
    data["scenes"][0]["character_refs"] = ["levi_mane_state"]
    data["scenes"][0]["image_prompt"] = (
        "the shell-headed creature whips a long golden mane through the dust"
    )
    return data


def test_state_declared_mane_is_not_a_profile_contradiction() -> None:
    """The state slug inherits the base profile, but its own prompt declares
    the mane: the trait is an intentional state change, not a hallucination."""
    data = _bald_state_manifest("a long golden mane growing from the scalp")
    codes = lint_codes(data)
    assert ("error", "profile_hair_contradiction") not in codes


def test_state_without_the_trait_does_not_mask_a_contradiction() -> None:
    """A state that declares something ELSE (battle damage) does not
    suppress an undeclared trait change: the mane is still a hallucination."""
    data = _bald_state_manifest(
        "heavy battle damage, torn cloak, blood streak on the jaw"
    )
    codes = lint_codes(data)
    assert ("error", "profile_hair_contradiction") in codes


def test_state_negation_does_not_declare_a_trait() -> None:
    """The suppression scan is negation-aware: a state prompt saying
    'no mane' does NOT declare the mane, so the contradiction still fires."""
    data = _bald_state_manifest("bare head, no mane, no ponytail, ritual scars")
    codes = lint_codes(data)
    assert ("error", "profile_hair_contradiction") in codes


def _tanktop_state_manifest(state_prompt: str) -> dict:
    """Sleeveless base profile + a state + a scene prompting a jacket."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "muscular man, tank top, sleeveless arms"},
        character_states={
            "levi_armor_state": {"base": "levi_ackerman", "prompt": state_prompt}
        },
    )
    data["scenes"][0]["character_refs"] = ["levi_armor_state"]
    data["scenes"][0]["image_prompt"] = (
        "the soldier strides forward in a worn leather jacket"
    )
    return data


def test_state_declared_jacket_is_not_a_wardrobe_contradiction() -> None:
    data = _tanktop_state_manifest("wears a heavy leather jacket over the tank top")
    codes = lint_codes(data)
    assert ("error", "profile_wardrobe_contradiction") not in codes


def test_state_without_the_jacket_does_not_mask_a_contradiction() -> None:
    data = _tanktop_state_manifest(
        "battle-worn armor plates strapped over the tank top"
    )
    codes = lint_codes(data)
    assert ("error", "profile_wardrobe_contradiction") in codes


# ---------------------------------------------------------------------------
# 3. New error codes: dangling bases and orphan chains
# ---------------------------------------------------------------------------


def test_unknown_character_state_base_is_an_error() -> None:
    data = make_manifest(
        character_states={
            "ghost_rider_state": {
                "base": "ghost_rider",
                "prompt": "spectral armor variant with a tattered cloak",
            }
        }
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "unknown_character_state_base"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id is None
    assert "ghost_rider" in hits[0].message


def test_known_character_state_base_is_clean() -> None:
    """The base validator slugifies, so the display name 'Levi Ackerman'
    resolves to levi_ackerman and passes."""
    data = make_manifest(
        character_states={
            "levi_battle_worn": {
                "base": "Levi Ackerman",
                "prompt": "heavy battle damage, torn cloak, blood streak on the jaw",
            }
        }
    )
    codes = lint_codes(data)
    assert ("error", "unknown_character_state_base") not in codes


def test_unknown_location_phase_base_is_an_error() -> None:
    data = make_manifest(
        locations={"arena": "cracked arena sand, red pillars, dust haze"},
        location_phases={
            "arena_night": {
                "base": "castle_keep",
                "prompt": "night, heavy rain, cold fog rolling in",
            }
        },
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "unknown_location_phase_base"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id is None
    assert "castle_keep" in hits[0].message


def test_known_location_phase_base_is_clean() -> None:
    data = make_manifest(
        locations={"arena": "cracked arena sand, red pillars, dust haze"},
        location_phases={
            "arena_night": {
                "base": "arena",
                "prompt": "night, heavy rain, cold fog rolling in",
            }
        },
    )
    codes = lint_codes(data)
    assert ("error", "unknown_location_phase_base") not in codes


def test_chain_last_frame_without_continue_from_scene_is_an_error() -> None:
    """A chained FL2VA clip with no previous clip to chain from would fail
    the renderer mid-pipeline: scene-level error."""
    data = _patch_scene(make_manifest(), 2, chain_last_frame=True)
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "invalid_chain_last_frame"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id == 2
    assert "continue_from_scene" in hits[0].message


def test_chained_scene_with_continue_from_scene_is_clean() -> None:
    data = _patch_scene(
        make_manifest(),
        3,
        chain_last_frame=True,
        continue_from_scene=2,
        clip_route="fl2va",
    )
    codes = lint_codes(data)
    assert ("error", "invalid_chain_last_frame") not in codes


def test_clean_baselines_stay_clean_with_the_new_rules() -> None:
    """Regression pin: the new state/phase/chain rules and the narrowed
    native vocal set never fire on the historical lint-clean baselines."""
    assert lint_manifest(ProjectManifest.model_validate(make_manifest())) == []
    assert lint_manifest(ProjectManifest.model_validate(_h3_native_manifest_dict())) == []


# ---------------------------------------------------------------------------
# 4. Prompt surface: BLOCKBUSTER subsection + schema documentation
# ---------------------------------------------------------------------------


def test_h3_multishot_rules_carry_the_blockbuster_subsection() -> None:
    from studio.prompts import H3_MULTISHOT_RULES

    assert "# BLOCKBUSTER ANIME VFX & CAMERA PHYSICS (h3_native)" in H3_MULTISHOT_RULES
    # (a) controlled energy eyes: human-sized, bioluminescent, no doll eyes,
    # no beams from the pupils.
    assert "bioluminescent" in H3_MULTISHOT_RULES
    assert "human-sized" in H3_MULTISHOT_RULES
    assert "cheekbones" in H3_MULTISHOT_RULES
    assert "oversized eyes" in H3_MULTISHOT_RULES
    assert "laser beams" in H3_MULTISHOT_RULES
    # (b) diegetic combat vocalizations: no mouth-sealed demands on
    # pure-action shots, <d> tags reserved for iconic close-up lines.
    assert "mouth strictly closed" in H3_MULTISHOT_RULES
    assert "grunts, growls, pants, roars" in H3_MULTISHOT_RULES
    assert "overall_soundscape" in H3_MULTISHOT_RULES
    assert "1-3 iconic" in H3_MULTISHOT_RULES
    # (c) interactive VFX lighting bounce.
    assert "rim light" in H3_MULTISHOT_RULES
    assert "LIGHT ITS ENVIRONMENT" in H3_MULTISHOT_RULES
    # (d) kinetic camera physics language.
    assert "whip-pan" in H3_MULTISHOT_RULES
    assert "FPV dive tracking" in H3_MULTISHOT_RULES
    assert "micro-recoil" in H3_MULTISHOT_RULES
    assert "snap-zoom" in H3_MULTISHOT_RULES
    assert "speed-ramped" in H3_MULTISHOT_RULES
    # (e) multi-state cast, evolving plates and chained FL2VA continuations.
    assert "character_states" in H3_MULTISHOT_RULES
    assert "location_phases" in H3_MULTISHOT_RULES
    assert "fl2va" in H3_MULTISHOT_RULES
    assert "chain_last_frame" in H3_MULTISHOT_RULES


def test_h3_multishot_rules_carry_anti_2d_leak_and_optical_vfx() -> None:
    """S4 (asta_yuno_vs_licht_canon): the h3_native prompt surface never
    teaches 2D wording ("live-action anime sequence" pulled anime styling
    into the footage), and it carries the optical VFX physics guidance and
    the on-camera cast rule."""
    from studio.prompts import H3_MULTISHOT_RULES

    # (a) the 2D-leak phrase is gone; the photorealistic anchor replaced it.
    assert "live-action anime sequence" not in H3_MULTISHOT_RULES
    assert "photorealistic 35mm live-action" in H3_MULTISHOT_RULES
    assert "dark-fantasy cinema" in H3_MULTISHOT_RULES
    assert "real human actors" in H3_MULTISHOT_RULES
    # (b) optical VFX physics: the real-optics layers H3 must render.
    assert "OPTICAL VFX PHYSICS" in H3_MULTISHOT_RULES
    for marker in (
        "plasma core",
        "ionized corona",
        "anamorphic lens flare",
        "heat-haze",
        "Mach cones",
        "specular bounce light",
        "vaporizing",
    ):
        assert marker in H3_MULTISHOT_RULES
    # (c) on-camera cast rule: character_refs only holds visible faces.
    assert "ON-CAMERA CAST ONLY" in H3_MULTISHOT_RULES
    assert "physically appear on camera in that scene" in H3_MULTISHOT_RULES
    assert "ghost faces" in H3_MULTISHOT_RULES


def test_blockbuster_rules_stay_out_of_the_base_director_prompt() -> None:
    """The subsection lives inside H3_MULTISHOT_RULES (appended ONLY in
    h3_native mode): the base DIRECTOR_SYSTEM_PROMPT constant never
    carries it, so the default tts engine keeps its untouched prompt."""
    from studio.prompts import DIRECTOR_SYSTEM_PROMPT, H3_MULTISHOT_RULES

    assert "BLOCKBUSTER ANIME VFX" in H3_MULTISHOT_RULES
    assert "BLOCKBUSTER ANIME VFX" not in DIRECTOR_SYSTEM_PROMPT


def test_director_system_prompt_documents_the_new_optional_fields() -> None:
    from studio.prompts import DIRECTOR_SYSTEM_PROMPT

    for field in (
        "character_states",
        "location_phases",
        "music_start_sec",
        "clip_route",
        "chain_last_frame",
        "trim_start_sec",
        "trim_end_sec",
        "impact_timestamps_sec",
        "music_volume",
    ):
        assert field in DIRECTOR_SYSTEM_PROMPT, field


def test_h3_native_line_mentions_the_new_tools_and_never_mmaudio() -> None:
    """The pacing line carries the new tools (states, phases, combat
    vocalizations, VFX lighting, chained routes) while keeping the
    trailer-drop invariants: never MMAudio, never the 50-70% mute rule."""
    line = director._h3_native_line(24)
    for token in (
        "character_states",
        "location_phases",
        "grunts",
        "rim light",
        "whip-pan",
        "chain_last_frame",
        "fl2va",
    ):
        assert token in line, token
    assert "MMAudio" not in line
    assert "50-70%" not in line


def test_h3_native_line_scales_the_block_budget_with_duration() -> None:
    """A >60 s target needs a proportional block budget: the old fixed
    "3 blocks (2 to 4 maximum)" line made the Director ship short reels
    for e.g. --duration 65 (~6 blocks of ~11 s are needed). Short reels
    keep the legacy 8.0-12.0 s beat band and never get the 61 s clause."""
    line = director._h3_native_line(65)
    assert (
        "generate 6 native multi-shot blocks (5 to 7), each ONE continuous "
        "beat of 9.0-13.0 s, summing to about 65 seconds "
        "(STRICTLY >= 61 s when Target duration >= 60 s)" in line
    )
    assert "2 to 4 maximum" not in line
    short = director._h3_native_line(24)
    assert (
        "generate 2 native multi-shot blocks (2 to 3), each ONE continuous "
        "beat of 8.0-12.0 s, summing to about 24 seconds" in short
    )
    assert "STRICTLY >= 61 s" not in short