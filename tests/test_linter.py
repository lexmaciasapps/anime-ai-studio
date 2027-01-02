"""Unit tests for the deterministic anti-hallucination linter (studio.linter).

The linter is the Director's last line of defense: schema-valid JSON can
still contradict the cast profiles (a bald shell-headed creature growing a
mane), the I2V motion rules (a mouth-closed scene that roars, doll-eye
direction poisons), the reel's own ``combat_rules`` (off-canon beam attacks)
or basic Spanish subtitle typography (unclosed ``¡``/``¿``). Every rule is
pure text inspection — no VLM, no GPU, no network — and these tests pin each
rule, the Director self-correction integration (lint errors feed the retry
loop exactly like a Pydantic ``ValidationError``) and the ``studio validate``
CLI surface (Rich table + ``--strict`` exit code).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from studio import cli, director
from studio.config import Settings
from studio.linter import LintIssue, _find_positive_token, lint_manifest
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures (same patterns as test_block2/test_block3)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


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


def lint_codes(manifest_dict: dict) -> list[tuple[str, str]]:
    """[(severity, code), ...] for a manifest dict, in emission order."""
    manifest = ProjectManifest.model_validate(manifest_dict)
    return [(issue.severity, issue.code) for issue in lint_manifest(manifest)]


def test_lint_issue_contract() -> None:
    """The public finding shape: severity is exactly error|warning (no
    'info' third tier — warnings never block), and every finding carries a
    machine-readable code, a human message and an optional scene_id."""
    issue = LintIssue(
        severity="error",
        code="profile_hair_contradiction",
        message="profile says 'bald' but a prompt asks for 'mane'",
        scene_id=1,
    )
    dumped = issue.model_dump()
    assert dumped == {
        "severity": "error",
        "code": "profile_hair_contradiction",
        "message": "profile says 'bald' but a prompt asks for 'mane'",
        "scene_id": 1,
    }
    with pytest.raises(ValidationError):
        LintIssue(
            severity="info",  # type: ignore[arg-type]
            code="x",
            message="y",
        )


# ---------------------------------------------------------------------------
# 1. Clean baseline
# ---------------------------------------------------------------------------


def test_clean_manifest_lints_clean() -> None:
    assert lint_manifest(ProjectManifest.model_validate(make_manifest())) == []


# ---------------------------------------------------------------------------
# 2. Profile contradictions (the mane-on-a-bald-head class)
# ---------------------------------------------------------------------------


def test_bald_profile_with_hair_token_is_error() -> None:
    data = make_manifest(
        character_profiles={"levi_ackerman": "bald shell-headed creature, no head hair"},
    )
    data["scenes"][0]["image_prompt"] = (
        "the bald shell-headed creature whips a long golden mane through the dust"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "profile_hair_contradiction") in codes
    issue = next(i for i in issues if i.code == "profile_hair_contradiction")
    assert issue.scene_id == 1
    assert "mane" in issue.message


def test_bald_profile_mentioning_mane_self_resolves() -> None:
    """A profile that legitimately says 'mane' (a lion-maned titan) does not
    contradict its own prompts."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "colossal titan, shaggy dark mane of fur"},
    )
    data["scenes"][0]["image_prompt"] = "the colossal titan's shaggy mane billows"
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


def test_tanktop_profile_with_jacket_is_error() -> None:
    data = make_manifest(
        character_profiles={"levi_ackerman": "muscular man, tank top, sleeveless arms"},
    )
    data["scenes"][0]["image_prompt"] = "the soldier strides in a worn leather jacket"
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "profile_wardrobe_contradiction") in codes


def test_tanktop_profile_with_open_jacket_self_resolves() -> None:
    data = make_manifest(
        character_profiles={
            "levi_ackerman": "muscular man, tank top under an open green jacket"
        },
    )
    data["scenes"][0]["image_prompt"] = "the soldier strides in his open jacket"
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


def test_find_positive_token_skips_negated_occurrences() -> None:
    """Unit pin for the negation-aware scan: an explicit denial ('no jacket',
    'without a mane', 'non-ponytail') is not a hit, a positive mention still
    is, and the scan keeps looking after each negated occurrence."""
    assert _find_positive_token("no jacket", ("jacket",)) is None
    assert _find_positive_token("never jacket", ("jacket",)) is None
    assert _find_positive_token("without a jacket", ("jacket",)) is None
    assert _find_positive_token("not wearing a jacket", ("jacket",)) is None
    assert _find_positive_token("non-ponytail", ("ponytail",)) is None
    assert _find_positive_token("zero mane", ("mane",)) is None
    # Positive mentions survive, including after a negated one, and token
    # order follows the tuple (like _any_token).
    assert _find_positive_token("worn leather jacket", ("jacket",)) == "jacket"
    assert (
        _find_positive_token("no jacket, but a real leather jacket", ("jacket",))
        == "jacket"
    )
    assert (
        _find_positive_token("no mane, only a ponytail", ("mane", "ponytail"))
        == "ponytail"
    )


@pytest.mark.parametrize(
    "phrase", ["no jacket", "never jacket", "without a jacket"]
)
def test_negated_wardrobe_tokens_never_contradict(phrase: str) -> None:
    """The audit prompts deny wardrobe explicitly; the denial itself must
    not trip profile_wardrobe_contradiction (the old substring scan counted
    'no jacket' as a positive jacket hit)."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "muscular man, tank top, sleeveless arms"},
    )
    data["scenes"][0]["image_prompt"] = f"the soldier strides — {phrase}, arms bare"
    assert ("error", "profile_wardrobe_contradiction") not in lint_codes(data)


def test_negated_hair_token_never_contradicts() -> None:
    """'no mane' is a denial, not a mane-on-a-bald-head hallucination."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "bald shell-headed creature, no head hair"},
    )
    data["scenes"][0]["image_prompt"] = (
        "the bald shell-headed creature carries no mane, no ponytail — bare head"
    )
    assert ("error", "profile_hair_contradiction") not in lint_codes(data)


def test_shared_two_character_hair_belongs_to_the_non_bald_castmate() -> None:
    """A shared 2-character prompt describes the whole exchange: the 'mane'
    belongs to the non-bald titan shifter, not to the bald shell-headed
    fighter — no false profile_hair_contradiction."""
    data = make_manifest(
        characters=["Levi Ackerman", "Eren Yeager"],
        character_profiles={
            "levi_ackerman": "bald shell-headed creature, no head hair",
            "eren_yeager": "titan shifter, shaggy dark mane of fur, yellow eyes",
        },
        target_duration_sec=19.0,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "eren_yeager"],
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    data["scenes"][0]["image_prompt"] = (
        "the two fighters clash — the shaggy dark mane billows while the "
        "shell-headed creature stays bald"
    )
    assert ("error", "profile_hair_contradiction") not in lint_codes(data)


def test_shared_two_character_jacket_belongs_to_the_coat_wearing_castmate() -> None:
    """Same exchange logic for wardrobe: the jacket in the shared prompt is
    the beast king's coat, so the sleeveless profile is not contradicted."""
    data = make_manifest(
        characters=["Levi Ackerman", "Meruem"],
        character_profiles={
            "levi_ackerman": "muscular man, tank top, sleeveless arms",
            "meruem": "pale child-like beast king, worn brown jacket over a tunic",
        },
        target_duration_sec=19.0,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "meruem"],
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    data["scenes"][0]["image_prompt"] = (
        "the soldier strides in a worn leather jacket beside the beast king"
    )
    assert ("error", "profile_wardrobe_contradiction") not in lint_codes(data)


def test_state_castmate_traits_resolve_through_the_base_profile() -> None:
    """A scene referencing a ``character_states`` slug resolves it to the
    base profile + state prompt: a castmate state that DECLARES the mane
    owns it, so the bald subject's scene is not flagged — ``_profile_of``
    alone saw an EMPTY profile for the state slug and false-flagged the
    shared exchange."""
    data = make_manifest(
        characters=["Levi Ackerman", "Beast Titan"],
        character_profiles={
            "levi_ackerman": "bald shell-headed creature, no head hair",
            "beast_titan": "muscular furred titan, gray eyes, massive frame",
        },
        character_states={
            "beast_battle_damaged": {
                "base": "beast_titan",
                "prompt": "battle-damaged variant with a long gray mane",
            }
        },
        target_duration_sec=19.0,
        scenes=[
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "beast_battle_damaged"],
            ),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    )
    data["scenes"][0]["image_prompt"] = (
        "the two fighters clash — the battle-damaged titan's long gray mane "
        "billows while the shell-headed creature stays bald"
    )
    assert ("error", "profile_hair_contradiction") not in lint_codes(data)

    # Control: when NO cast member owns the trait, the flag still fires.
    data["character_states"]["beast_battle_damaged"]["prompt"] = (
        "battle-damaged variant, torn cloak, blood streak on the jaw"
    )
    assert ("error", "profile_hair_contradiction") in lint_codes(data)


# ---------------------------------------------------------------------------
# 3. I2V motion poisons
# ---------------------------------------------------------------------------


def test_mouth_closed_scene_demanding_roar_is_error() -> None:
    data = make_manifest()
    data["scenes"][0]["motion_prompt"] = (
        "mouth closed, no talking, subtle natural breathing — then he roars "
        "at the titan"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "i2v_mouth_contradiction") in codes


def test_eye_direction_poison_is_error() -> None:
    for poison in ("his eyes dart between the fighters", "twin laser eyes ignite"):
        data = make_manifest()
        data["scenes"][0]["motion_prompt"] = f"static wide shot — {poison}"
        issues = lint_manifest(ProjectManifest.model_validate(data))
        codes = [(i.severity, i.code) for i in issues]
        assert ("error", "i2v_eye_poison") in codes, poison


def test_multi_beat_timed_prompt_is_warning() -> None:
    data = make_manifest()
    data["scenes"][0]["motion_prompt"] = (
        "Timed beats: 0.0-1.2s dash forward, 1.2-2.4s blade slash, "
        "2.4-3.0s landing crouch"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("warning", "i2v_multi_beat") in codes


def test_direction_desync_is_error() -> None:
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = "the soldier is charging forward mid-stride"
    data["scenes"][0]["motion_prompt"] = "the soldier skids backwards through the debris"
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "i2v_direction_desync") in codes


def test_ragdoll_pose_tokens_are_error() -> None:
    """adult_gon_vs_meruem v3 audit: 'upside-down flips', ragdoll and
    frozen mid-air tokens render as frozen-pose glitches — the rule fires at
    error severity (a guaranteed visible artifact, like the eye poisons) so
    the Director loop self-corrects before the render."""
    for poison in (
        "the fighter does an upside-down flip off the cliff",
        "he flips upside-down into the pit",
        "his body goes ragdoll mid-blow",
        "the warrior hangs frozen mid-air over the rubble",
        "he is spinning uncontrollably across the arena",
    ):
        data = make_manifest()
        data["scenes"][0]["motion_prompt"] = f"static wide shot — {poison}"
        issues = lint_manifest(ProjectManifest.model_validate(data))
        codes = [(i.severity, i.code) for i in issues]
        assert ("error", "i2v_ragdoll_pose") in codes, poison


def test_ragdoll_rule_scans_image_prompt_too() -> None:
    """The rule is not motion-only: a frozen pose written into the still's
    image_prompt renders the same glitch."""
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = (
        "the fighter frozen mid-air over the rubble, 35mm cinema still"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "i2v_ragdoll_pose") in codes


def test_upside_down_kick_is_not_a_ragdoll_pose() -> None:
    """The token list is deliberately narrow: an 'upside-down kick' is
    legitimate combat and must NOT trip the rule."""
    data = make_manifest()
    data["scenes"][0]["motion_prompt"] = "he lands an upside-down kick on the beast"
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "i2v_ragdoll_pose") not in codes


# ---------------------------------------------------------------------------
# 4. Combat-rule violations
# ---------------------------------------------------------------------------


def test_off_canon_beam_under_combat_rules_is_error() -> None:
    data = make_manifest(combat_rules="NO BEAMS, NO ENERGY SHIELDS — melee only")
    data["scenes"][0]["image_prompt"] = "the fighter fires a searing beam from his hands"
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "combat_rule_violation") in codes


def test_beam_without_combat_prohibition_is_clean() -> None:
    """No prohibition markers in combat_rules -> the beam scan never runs."""
    data = make_manifest(combat_rules="fast blade exchanges, grounded choreography")
    data["scenes"][0]["image_prompt"] = "the fighter fires a searing beam from his hands"
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


# ---------------------------------------------------------------------------
# 5. Subtitle typography
# ---------------------------------------------------------------------------


def test_unclosed_open_sign_is_warning() -> None:
    data = make_manifest()
    data["scenes"][0]["subtitle_text"] = "¡Cuidado con la sombra"
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("warning", "unclosed_sign") in codes
    issue = next(i for i in issues if i.code == "unclosed_sign")
    assert issue.scene_id == 1


def test_closed_signs_are_clean() -> None:
    data = make_manifest()
    data["scenes"][0]["subtitle_text"] = "¡Cuidado con la sombra!"
    data["hook_text_overlay"] = "¿Lo harías?"
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


def test_manifest_level_unclosed_sign_has_no_scene_id() -> None:
    data = make_manifest(caption="Un caption ¿sin cerrar")
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code, i.scene_id) for i in issues]
    assert ("warning", "unclosed_sign", None) in codes


# ---------------------------------------------------------------------------
# 6. adult_gon_vs_meruem v3 rules (picture refs, ref order, trailer pacing)
# ---------------------------------------------------------------------------


def test_picture_refs_within_slot_budget_are_clean() -> None:
    """The canonical contract: picture N maps to character_refs[N-1]; a
    two-character scene naming picture 1 and picture 2 in canonical order
    lints clean."""
    data = make_manifest(
        characters=["Levi Ackerman", "Meruem"],
        character_profiles={
            "levi_ackerman": "pale slim man, black undercut, stern red eyes",
            "meruem": "pale child-like beast king, long golden hair",
        },
    )
    data["scenes"][0]["character_refs"] = ["levi_ackerman", "meruem"]
    data["scenes"][0]["image_prompt"] = (
        "picture 1 framed on the left in a fighting stance, picture 2 on the "
        "right, gritty 35mm film still"
    )
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


def test_out_of_range_picture_ref_is_error() -> None:
    """A one-character scene writing 'picture 2' points at a slot the
    classic Qwen Edit route never uploads (the audit trailer did it in every
    two-character prompt)."""
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = (
        "levi alone in the rain while picture 2 looms behind him"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "out_of_range_picture_ref") in codes
    issue = next(i for i in issues if i.code == "out_of_range_picture_ref")
    assert issue.scene_id == 1
    assert "picture 2" in issue.message


def test_out_of_range_picture_ref_scans_every_prompt_surface() -> None:
    """image_prompt, motion_prompt AND end_image_prompt are all scanned."""
    for field in ("image_prompt", "motion_prompt", "end_image_prompt"):
        data = make_manifest()
        data["scenes"][0][field] = "the fighter turns toward picture 3"
        codes = [
            (i.severity, i.code)
            for i in lint_manifest(ProjectManifest.model_validate(data))
        ]
        assert ("error", "out_of_range_picture_ref") in codes, field


def test_environment_scene_picture_ref_is_error() -> None:
    """An empty (no character_refs) scene referencing picture 1 hallucinates
    a reference the environment route never uploads."""
    data = make_manifest()
    data["scenes"][1]["image_prompt"] = (
        "empty rain-soaked alley, picture 1 abandoned under the neon"
    )
    codes = [
        (i.severity, i.code) for i in lint_manifest(ProjectManifest.model_validate(data))
    ]
    assert ("error", "out_of_range_picture_ref") in codes


def test_v2v_picture_ref_limit_gains_the_source_frame_slot() -> None:
    """In v2v the source frame occupies picture 1, so a one-character scene
    may legitimately reference picture 2 (its cast portrait) — picture 3 is
    still out of range."""
    data = make_manifest(v2v_mode=True)
    data["scenes"][0]["image_prompt"] = (
        "picture 1's exact composition preserved, picture 2's exact face re-lit"
    )
    assert lint_manifest(ProjectManifest.model_validate(data)) == []
    data["scenes"][0]["image_prompt"] = "picture 1, picture 2 and picture 3 all clash"
    codes = [
        (i.severity, i.code)
        for i in lint_manifest(ProjectManifest.model_validate(data))
    ]
    assert ("error", "out_of_range_picture_ref") in codes


def _two_fighter_manifest(*, style_mode: str = "story") -> dict:
    """Manifest with two canonical characters (levi_ackerman first)."""
    return make_manifest(
        characters=["Levi Ackerman", "Meruem"],
        character_profiles={
            "levi_ackerman": "pale slim man, black undercut, stern red eyes",
            "meruem": "pale child-like beast king, long golden hair",
        },
        style_mode=style_mode,
    )


def test_reversed_character_refs_is_error() -> None:
    """character_refs must follow the canonical manifest.characters order:
    a reversed list swaps the fighters between shots (picture 1 left,
    picture 2 right) and breaks the exchange continuity."""
    data = _two_fighter_manifest()
    data["scenes"][0]["character_refs"] = ["meruem", "levi_ackerman"]
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "reversed_character_refs") in codes
    issue = next(i for i in issues if i.code == "reversed_character_refs")
    assert issue.scene_id == 1


def test_single_character_manifest_never_fires_ref_order() -> None:
    """With one declared character there is no order to violate — the rule
    stays silent even if the scene lists its only ref."""
    data = make_manifest()
    data["scenes"][0]["character_refs"] = ["levi_ackerman"]
    codes = [
        (i.severity, i.code) for i in lint_manifest(ProjectManifest.model_validate(data))
    ]
    assert ("error", "reversed_character_refs") not in codes


def _flooded_trailer_manifest(two_char_count: int, *, style_mode: str = "trailer") -> dict:
    """12 trailer scenes where the first ``two_char_count`` carry both
    fighters in canonical order and the rest carry only fighter 1."""
    data = _two_fighter_manifest(style_mode=style_mode)
    scenes = []
    for index in range(12):
        refs = ["levi_ackerman", "meruem"] if index < two_char_count else ["levi_ackerman"]
        scenes.append(
            make_scene(scene_id=index + 1, duration_sec=2.5, character_refs=refs)
        )
    data["scenes"] = scenes
    return data


def test_trailer_pacing_rule_fires_on_two_char_flood() -> None:
    """6/12 (50%) two-character scenes blow the trailer 80/20 rule."""
    data = _flooded_trailer_manifest(6)
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "too_many_two_char_scenes") in codes
    issue = next(i for i in issues if i.code == "too_many_two_char_scenes")
    assert issue.scene_id is None  # the defect is the reel, not one scene


def test_trailer_pacing_rule_allows_compliant_ratio() -> None:
    """4/12 (33%) two-character scenes sit under the 35% ceiling: clean."""
    data = _flooded_trailer_manifest(4)
    assert lint_manifest(ProjectManifest.model_validate(data)) == []


def test_trailer_pacing_rule_ignores_short_and_story_reels() -> None:
    """The pacing rule judges trailer reels of 12+ scenes only: a story-mode
    flood and a short trailer never fire it."""
    story = _flooded_trailer_manifest(6, style_mode="story")
    assert (
        "too_many_two_char_scenes"
        not in [i.code for i in lint_manifest(ProjectManifest.model_validate(story))]
    )
    data = _two_fighter_manifest()
    scenes = [
        make_scene(scene_id=index + 1, duration_sec=2.5, character_refs=["levi_ackerman", "meruem"])
        for index in range(8)
    ]
    data["scenes"] = scenes
    assert (
        "too_many_two_char_scenes"
        not in [i.code for i in lint_manifest(ProjectManifest.model_validate(data))]
    )


# ---------------------------------------------------------------------------
# 7. Determinism
# ---------------------------------------------------------------------------


def test_lint_is_deterministic() -> None:
    data = make_manifest(combat_rules="melee only, no beams")
    data["scenes"][0]["motion_prompt"] = "his eyes dart around, mouth closed, no talking"
    manifest = ProjectManifest.model_validate(data)
    first = lint_manifest(manifest)
    second = lint_manifest(manifest)
    assert [i.model_dump() for i in first] == [i.model_dump() for i in second]


# ---------------------------------------------------------------------------
# 8. Director self-correction integration
# ---------------------------------------------------------------------------


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._index = 0
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        content = self._responses[min(self._index, len(self._responses) - 1)]
        self._index += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _hallucinated_manifest_dict() -> dict:
    """Schema-valid but lint-erroneous: bald profile + a mane in the prompt."""
    data = make_manifest(
        character_profiles={"levi_ackerman": "bald shell-headed creature, no head hair"},
    )
    data["scenes"][0]["image_prompt"] = (
        "the bald shell-headed creature whips a long golden mane through the dust"
    )
    return data


def test_director_feeds_lint_errors_into_correction_loop() -> None:
    """A schema-valid manifest with lint ERRORS is never accepted: the errors
    ride the self-correction loop exactly like a Pydantic ValidationError and
    the second (clean) reply wins."""
    bad = json.dumps(_hallucinated_manifest_dict())
    good = json.dumps(make_manifest())
    client = _FakeOpenAIClient([bad, good])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client
    )
    assert manifest.project_id == "lint_test"
    calls = client.chat.completions.calls
    assert len(calls) == 2
    # The correction message names the anti-hallucination contract + the error.
    correction = calls[1]["messages"][-1]["content"]
    assert "anti-hallucination" in correction
    assert "profile_hair_contradiction" in correction or "mane" in correction


def test_director_lint_warnings_do_not_block() -> None:
    """Warnings are pacing/stylistic guidance: a manifest carrying one is
    accepted on the first attempt."""
    data = make_manifest()
    data["scenes"][0]["motion_prompt"] = (
        "Timed beats: 0.0-1.2s dash, 1.2-2.4s slash, 2.4-3.0s crouch"
    )
    client = _FakeOpenAIClient([json.dumps(data)])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client
    )
    assert len(client.chat.completions.calls) == 1
    assert manifest.project_id == "lint_test"


def test_director_exhausts_attempts_on_persistent_lint_errors() -> None:
    """Lint errors that never get fixed exhaust MAX_ATTEMPTS and raise
    DirectorError (the manifest is never persisted)."""
    bad = json.dumps(_hallucinated_manifest_dict())
    client = _FakeOpenAIClient([bad])
    with pytest.raises(director.DirectorError) as exc_info:
        director.generate_manifest("idea", settings=make_settings(), client=client)
    assert len(client.chat.completions.calls) == director.MAX_ATTEMPTS
    last_error = str(exc_info.value)
    assert "failed after" in last_error
    assert "mane" in last_error  # the persistent lint error is reported


def test_director_revise_rejects_lint_errors(tmp_path: Path) -> None:
    """The revision loop applies the same contract: a revision reintroducing
    an I2V poison is retried; the clean second reply is persisted."""
    project_dir = tmp_path / "revise_lint"
    project_dir.mkdir()
    (project_dir / "manifest.json").write_text(
        json.dumps(make_manifest(), indent=2), encoding="utf-8"
    )
    poisoned = json.dumps(
        {
            "scenes": [
                {
                    "scene_id": 2,
                    "motion_prompt": "mouth closed, no talking — then he screams",
                }
            ]
        }
    )
    cleaned = json.dumps({"scenes": [{"scene_id": 2, "sfx_cue": "wind howling"}]})
    client = _FakeOpenAIClient([poisoned, cleaned])
    manifest = director.revise_scenes(
        project_dir,
        "ajusta la escena 2",
        scene_ids=[2],
        client=client,
        settings=make_settings(),
    )
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert "anti-hallucination" in calls[1]["messages"][-1]["content"]
    assert manifest.scenes[1].sfx_cue == "wind howling"


def test_director_normalizes_single_ref_picture_mentions() -> None:
    """A one-character scene writing 'picture 2/3' (the audit trailer did it
    in every two-character prompt) is remapped to picture 1 BEFORE the lint
    contract runs: the hallucinating first reply is accepted, repaired."""
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = (
        "levi alone in the rain, picture 2 out of frame, picture 3 too"
    )
    data["scenes"][0]["motion_prompt"] = "the camera orbits picture 2 slowly"
    client = _FakeOpenAIClient([json.dumps(data)])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client
    )
    assert len(client.chat.completions.calls) == 1
    assert "picture 1 out of frame" in manifest.scenes[0].image_prompt
    assert "picture 2" not in manifest.scenes[0].image_prompt
    assert "picture 1" in manifest.scenes[0].motion_prompt


def test_director_normalizer_leaves_v2v_picture_slots_alone() -> None:
    """v2v scenes are untouched: the source frame occupies picture 1 there,
    so 'picture 2' is a legitimate cast-portrait reference (the linter's v2v
    limit agrees)."""
    data = make_manifest(v2v_mode=True)
    data["scenes"][0]["image_prompt"] = "picture 2's exact face re-lit over picture 1"
    client = _FakeOpenAIClient([json.dumps(data)])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client
    )
    assert len(client.chat.completions.calls) == 1
    assert "picture 2's exact face" in manifest.scenes[0].image_prompt


def test_director_revise_normalizes_picture_refs(tmp_path: Path) -> None:
    """The revision loop runs the same deterministic repair: a patch writing
    'picture 2' into the one-character scene is remapped to picture 1 and
    accepted on the first attempt."""
    project_dir = tmp_path / "revise_pics"
    project_dir.mkdir()
    (project_dir / "manifest.json").write_text(
        json.dumps(make_manifest(), indent=2), encoding="utf-8"
    )
    patch = json.dumps(
        {
            "scenes": [
                {
                    "scene_id": 1,
                    "image_prompt": "levi alone in the rain, picture 2 out of frame",
                }
            ]
        }
    )
    client = _FakeOpenAIClient([patch])
    manifest = director.revise_scenes(
        project_dir,
        "reencuadre",
        scene_ids=[1],
        client=client,
        settings=make_settings(),
    )
    assert len(client.chat.completions.calls) == 1
    assert "picture 1" in manifest.scenes[0].image_prompt
    assert "picture 2" not in manifest.scenes[0].image_prompt


# ---------------------------------------------------------------------------
# 9. studio validate CLI surface
# ---------------------------------------------------------------------------


def _validate_project(tmp_path: Path, data: dict) -> Path:
    project_dir = tmp_path / "lint_cli"
    project_dir.mkdir()
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project_dir


def test_validate_reports_lint_clean_manifest(tmp_path: Path) -> None:
    project_dir = _validate_project(tmp_path, make_manifest())
    result = CliRunner().invoke(cli.app, ["validate", str(project_dir)])
    assert result.exit_code == 0, result.output
    assert "no anti-hallucination issues" in result.output


def test_validate_prints_lint_table_and_strict_fails(tmp_path: Path) -> None:
    project_dir = _validate_project(tmp_path, _hallucinated_manifest_dict())
    runner = CliRunner()
    # Without --strict: report-only, exit 0.
    result = runner.invoke(cli.app, ["validate", str(project_dir)])
    assert result.exit_code == 0, result.output
    assert "profile_hair_contradiction" in result.output
    assert "1 error(s)" in result.output
    # With --strict: error-severity findings exit 1 (CI gate).
    strict = runner.invoke(cli.app, ["validate", str(project_dir), "--strict"])
    assert strict.exit_code == 1


# ---------------------------------------------------------------------------
# 10. Audio-field rules (h3_native / MMAudio Synchformer protection)
# ---------------------------------------------------------------------------


def _patch_scene(data: dict, scene_id: int, **overrides: Any) -> dict:
    """Patch one scene of the 4-scene baseline in place (the schema
    requires >= 4 scenes, so single-scene manifests are not an option)."""
    for scene in data["scenes"]:
        if scene["scene_id"] == scene_id:
            scene.update(overrides)
    return data


def test_vocal_word_in_sfx_cue_is_an_error() -> None:
    """MMAudio's Synchformer turns vocal tokens into hallucinated speech:
    ANY vocal word in sfx_cue is a guaranteed-foley-defect error."""
    data = _patch_scene(
        make_manifest(), 1, sfx_cue="sword clash, he screams in pain"
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "vocal_word_in_sfx_cue"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id == 1
    # The message quotes the matched token ('scream'), not the inflected word.
    assert "scream" in hits[0].message


def test_every_vocal_token_trips_the_rule() -> None:
    tokens = (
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
    for token in tokens:
        data = _patch_scene(make_manifest(), 1, sfx_cue=f"rain, {token} hits")
        codes = lint_codes(data)
        assert ("error", "vocal_word_in_sfx_cue") in codes, token


def test_physical_sfx_cues_stay_clean() -> None:
    """The rule must NOT fire on concrete physical sound design — including
    'groaning metal' (not a vocal token) and the Director prompt's own
    examples."""
    for cue in (
        "heavy rain, distant thunder",
        "groaning metal",
        "clashing steel katana blades, heavy boots skidding in dry dirt",
        "deep electric thunder crackle, giant energy roar, shattering boulders",
        "booming footsteps",
        "   ",  # whitespace-only: passes min_length=3, the strip() guard skips it
    ):
        data = _patch_scene(make_manifest(), 1, sfx_cue=cue)
        codes = lint_codes(data)
        assert ("error", "vocal_word_in_sfx_cue") not in codes, cue
        assert ("warning", "engine_roar_in_sfx_cue") not in codes, cue


def test_engine_roar_in_sfx_cue_is_a_warning() -> None:
    """Aura/dread roars resolve into a literal engine roar: warning severity
    (the render ships, the bed is wrong)."""
    for cue in ("aura roar swell", "the roar building behind him"):
        data = _patch_scene(make_manifest(), 2, sfx_cue=cue)
        issues = lint_manifest(ProjectManifest.model_validate(data))
        hits = [i for i in issues if i.code == "engine_roar_in_sfx_cue"]
        assert len(hits) == 1, cue
        assert hits[0].severity == "warning"
        assert hits[0].scene_id == 2


def test_vocal_error_wins_over_engine_roar_on_the_same_cue() -> None:
    data = _patch_scene(
        make_manifest(), 1, sfx_cue="aura roar, he screams"
    )
    codes = lint_codes(data)
    assert ("error", "vocal_word_in_sfx_cue") in codes
    assert ("warning", "engine_roar_in_sfx_cue") not in codes


def test_male_pitch_drift_in_voice_instruct_is_a_warning() -> None:
    """A 'male' voice_instruct with high/bright/cracked pitch and no
    deep/baritone/low anchor drifts feminine/childish: warning."""
    for instruct in (
        "male voice, pitch rising at the end",
        "male narrator, high-pitched tone",
        "male, bright and cracked delivery",
    ):
        data = _patch_scene(make_manifest(), 3, voice_instruct=instruct)
        issues = lint_manifest(ProjectManifest.model_validate(data))
        hits = [i for i in issues if i.code == "male_pitch_drift_in_voice_instruct"]
        assert len(hits) == 1, instruct
        assert hits[0].severity == "warning"
        assert hits[0].scene_id == 3


def test_male_voice_with_a_low_anchor_stays_clean() -> None:
    for instruct in (
        "deep male narrator, slow cadence",
        "male baritone, low and steady",
        "male, low gravel voice",
        "calm documentary narrator",  # no 'male' at all
        "raspy old villain voice",  # no drift tokens either
    ):
        data = _patch_scene(make_manifest(), 1, voice_instruct=instruct)
        codes = lint_codes(data)
        assert ("warning", "male_pitch_drift_in_voice_instruct") not in codes, instruct


def test_audio_field_rules_do_not_break_the_clean_baseline() -> None:
    assert lint_manifest(ProjectManifest.model_validate(make_manifest())) == []


# ---------------------------------------------------------------------------
# 9. h3_native multi-shot engine (S5): linter exemption + Director injection
# ---------------------------------------------------------------------------


def test_trailer_two_char_pacing_is_exempt_for_h3_native() -> None:
    """A native multi-shot trailer conveys a confrontation as ONE multi-shot
    block (2-3 beats whose every shot is a two-character exchange by design):
    the tts 80/20 scene pacing simply does not apply to it."""
    scenes = []
    for i in range(1, 13):
        refs = ["levi_ackerman", "zeke_yeager"] if i <= 5 else ["levi_ackerman"]
        scenes.append(make_scene(scene_id=i, duration_sec=1.5, character_refs=refs))
    data = make_manifest(
        style_mode="trailer",
        characters=["Levi Ackerman", "Zeke Yeager"],
        character_profiles={
            "levi_ackerman": "pale slim man, black undercut, stern red eyes",
            "zeke_yeager": "blond soldier, athletic build",
        },
        scenes=scenes,
    )
    # 5/12 two-character scenes (41.7%) blow the tts 35% ceiling.
    assert ("error", "too_many_two_char_scenes") in lint_codes(data)
    native = ProjectManifest.model_validate({**data, "dialogue_engine": "h3_native"})
    native_codes = [(issue.severity, issue.code) for issue in lint_manifest(native)]
    assert ("error", "too_many_two_char_scenes") not in native_codes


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


def test_director_h3_native_injects_multishot_rules_and_stamps_engine() -> None:
    """``dialogue_engine="h3_native"`` appends H3_MULTISHOT_RULES to the system
    prompt and stamps the engine onto the payload BEFORE validation — the LLM
    never writes it, so even a wrong value in its reply is overridden."""
    from studio.prompts import H3_MULTISHOT_RULES

    data = _h3_native_manifest_dict()
    data["dialogue_engine"] = "tts"  # the LLM's wrong guess: the stamp wins
    client = _FakeOpenAIClient([json.dumps(data)])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client, dialogue_engine="h3_native"
    )
    assert manifest.dialogue_engine == "h3_native"
    assert len(client.chat.completions.calls) == 1
    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    assert system_prompt.endswith(H3_MULTISHOT_RULES)


def test_director_tts_default_keeps_the_system_prompt_untouched() -> None:
    """Backward compatibility: the default tts engine never sees the
    multi-shot rules in its system prompt."""
    from studio.prompts import H3_MULTISHOT_RULES

    client = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest("idea", settings=make_settings(), client=client)
    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    assert H3_MULTISHOT_RULES not in system_prompt


def test_director_h3_native_scene_count_rule_fires_in_correction_loop() -> None:
    """The engine is stamped BEFORE validation, so a 1-scene h3_native reply
    fails with the engine-specific scene-count error INSIDE the self-correction
    loop (the LLM gets the exact message to fix), never after it."""
    one_scene = _h3_native_manifest_dict()
    one_scene["scenes"] = [dict(one_scene["scenes"][0], duration_sec=15.0)]
    bad = json.dumps(one_scene)
    good = json.dumps(_h3_native_manifest_dict())
    client = _FakeOpenAIClient([bad, good])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client, dialogue_engine="h3_native"
    )
    assert len(client.chat.completions.calls) == 2
    correction = client.chat.completions.calls[1]["messages"][-1]["content"]
    assert "requires at least 2 scenes, got 1" in correction
    assert manifest.dialogue_engine == "h3_native"
    assert len(manifest.scenes) == 2


def test_director_h3_native_trailer_drops_the_micro_shot_rules() -> None:
    """trailer + h3_native: the full TRAILER_STYLE_RULES demand 24-32
    micro-shots of 1.0-2.8 s, the 80/20 rule and MMAudio foley — every one
    of them contradicts the native multi-shot blocks (the Qwen4 run saved 14
    micro-scenes because of it). The system prompt carries only the short
    35mm aesthetic note + H3_MULTISHOT_RULES, and the user prompt carries
    the multi-shot pacing override instead of the MMAudio/mute trailer
    line."""
    from studio.prompts import H3_MULTISHOT_RULES, TRAILER_STYLE_RULES

    data = _h3_native_manifest_dict()
    data["style_mode"] = "trailer"
    client = _FakeOpenAIClient([json.dumps(data)])
    manifest = director.generate_manifest(
        "idea",
        settings=make_settings(),
        client=client,
        style_mode="trailer",
        dialogue_engine="h3_native",
    )
    assert manifest.style_mode == "trailer"
    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    # The micro-shot pacing block is gone; the native rules + note stay.
    assert TRAILER_STYLE_RULES not in system_prompt
    assert "24-32" not in system_prompt
    assert "HIGH-SPEED FIGHT RHYTHM" not in system_prompt
    assert H3_MULTISHOT_RULES in system_prompt
    assert "35mm" in system_prompt
    # User prompt: multi-shot block directive, never the MMAudio/mute line.
    assert "multi-shot blocks" in user_prompt
    assert "h3_script" in user_prompt
    assert "MMAudio" not in user_prompt
    assert "50-70%" not in user_prompt


def test_director_tts_trailer_keeps_the_full_trailer_rules() -> None:
    """Backward compatibility of the fix: the tts engine keeps the COMPLETE
    TRAILER_STYLE_RULES block and the MMAudio/mute trailer line in the user
    prompt — only h3_native swaps them out."""
    from studio.prompts import TRAILER_STYLE_RULES

    data = make_manifest(style_mode="trailer")
    client = _FakeOpenAIClient([json.dumps(data)])
    director.generate_manifest(
        "idea", settings=make_settings(), client=client, style_mode="trailer"
    )
    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert TRAILER_STYLE_RULES in system_prompt
    assert "MMAudio" in user_prompt


def test_director_system_prompt_output_format_exposes_h3_script() -> None:
    """The OUTPUT FORMAT example must show h3_script, or the Director never
    learns the field exists and leaves every h3_native scene empty (the
    Qwen4 trailer run omitted it entirely)."""
    from studio.prompts import DIRECTOR_SYSTEM_PROMPT

    assert '"h3_script"' in DIRECTOR_SYSTEM_PROMPT
    assert "6-section Ref2VA script" in DIRECTOR_SYSTEM_PROMPT
    assert "empty string in tts mode" in DIRECTOR_SYSTEM_PROMPT


def test_h3_native_micro_scenes_fires_on_short_blocks_and_floods() -> None:
    """The h3_native block guard: a tts-style micro-cut (< 4.0 s) or a
    micro-scene flood (> 8 scenes) is an error; the clean 2-3 block native
    reel stays lint-clean."""
    clean = _h3_native_manifest_dict()
    assert ("error", "h3_native_micro_scenes") not in lint_codes(clean)

    # A 3.5 s micro-cut inside an otherwise-clean native reel fires once,
    # at scene level (3 scenes x 19.5 s total keeps the schema happy).
    short = {
        **clean,
        "scenes": [
            dict(clean["scenes"][0], duration_sec=3.5),
            dict(clean["scenes"][1], duration_sec=8.0),
            make_scene(scene_id=3, duration_sec=8.0),
        ],
        "target_duration_sec": 19.5,
    }
    issues = lint_manifest(ProjectManifest.model_validate(short))
    hits = [i for i in issues if i.code == "h3_native_micro_scenes"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id == 1
    assert "3.5s" in hits[0].message
    # The message cites the CURRENT beat band (the stale 8.0-12.0 s band
    # predates the duration-scaled 2-8 block budget).
    assert "~5-15 s" in hits[0].message
    assert "8.0-12.0" not in hits[0].message

    # A 9-scene native reel (every block >= 4.0 s) fires the count rule
    # once, at manifest level — the 14-micro-scene shape it exists to stop.
    flooded = make_manifest(
        dialogue_engine="h3_native",
        target_duration_sec=45.0,
        scenes=[make_scene(scene_id=i, duration_sec=5.0) for i in range(1, 10)],
    )
    issues = lint_manifest(ProjectManifest.model_validate(flooded))
    hits = [i for i in issues if i.code == "h3_native_micro_scenes"]
    assert len(hits) == 1
    assert hits[0].severity == "error"
    assert hits[0].scene_id is None
    assert "9 scenes" in hits[0].message
    # The count rule advertises the duration-scaled 2-8 budget (the stale
    # "2-4" wording predates it) and the same current beat band.
    assert "2-8" in hits[0].message
    assert "2-4" not in hits[0].message
    assert "~5-15 s" in hits[0].message


def test_h3_native_micro_scenes_never_fires_on_tts() -> None:
    """The block guard only judges h3_native: tts micro-cuts ARE the Buzzy
    pacing the tts Director is told to write, and tts reels legitimately
    run 10-14 short scenes."""
    data = make_manifest()
    data["scenes"] = [make_scene(scene_id=i, duration_sec=1.5) for i in range(1, 13)]
    data["target_duration_sec"] = 18.0
    codes = lint_codes(data)
    assert ("error", "h3_native_micro_scenes") not in codes


def test_reversed_character_refs_message_names_the_fix() -> None:
    """The error feeds the LLM self-correction loop: it must state the exact
    repair (reorder character_refs to match manifest.characters, or reorder
    the manifest cast) — the trailer run burned 3 attempts without it."""
    data = _two_fighter_manifest()
    data["scenes"][0]["character_refs"] = ["meruem", "levi_ackerman"]
    issues = lint_manifest(ProjectManifest.model_validate(data))
    issue = next(i for i in issues if i.code == "reversed_character_refs")
    assert "reorder this scene's character_refs" in issue.message
    assert "manifest.characters" in issue.message


# ---------------------------------------------------------------------------
# 9. RTX-5090 anti-hallucination guards (adult_gon_vs_meruem v5, 3/10 -> 9.4/10)
# ---------------------------------------------------------------------------


def _native_script(
    shots: list[tuple[float, str]],
    *,
    subject: str = "<Subject 1> is the character from <Picture 1>.",
) -> str:
    """A valid 6-section h3_script: each shot is (start_sec, body), the body
    may carry <d>[...]</d> dialogue tags."""
    detailed = "\n".join(
        f"[Shot {index}] At {int(start // 60):02d}:{start % 60:06.3f}, {body}"
        for index, (start, body) in enumerate(shots, start=1)
    )
    return (
        f"subject_definitions: {subject}\n\n"
        "summary: A duel in the arena.\n\n"
        "retention_analysis: <Subject 1>: fully_preserved - face and wardrobe.\n\n"
        f"detailed_description: {detailed}\n\n"
        "overall_soundscape: wind and sand\n\n"
        "non_diegetic_music: N/A"
    )


def _h3_native_data(scenes: list[dict]) -> dict:
    """h3_native manifest fixture: scenes sum into the 15-95s band."""
    data = make_manifest(dialogue_engine="h3_native", scenes=scenes)
    data["target_duration_sec"] = float(sum(scene["duration_sec"] for scene in scenes))
    return data


def test_lint_h3_dialogue_shot_too_short_is_error() -> None:
    """A <d> dialogue shot under the 3.2s floor is an error: the native audio
    overflows into the next shot and H3 lip-syncs the WRONG character (the
    adult_gon_vs_meruem v5 defect), so the Director self-correction loop must
    retime it."""
    script = _native_script(
        [
            (0.0, "wide shot of the arena, dust swirling"),  # 0-4s, no dialogue
            (4.0, "<d>[English] You again!</d> close-up"),  # 4-6s = 2.0s -> error
            (6.0, "sprint through the dust"),  # 6-15s, no dialogue
        ]
    )
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=15.0, h3_script=script),
            make_scene(scene_id=2, duration_sec=4.0),
        ]
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("error", "h3_dialogue_shot_too_short") in codes
    issue = next(i for i in issues if i.code == "h3_dialogue_shot_too_short")
    assert issue.scene_id == 1
    assert "Shot 2" in issue.message
    assert "3.5" in issue.message  # the fix guidance names the ideal range


def test_lint_h3_dialogue_shot_duration_accepts_safe_timings() -> None:
    """3.5s dialogue shots (the ideal band) never fire; a shot WITHOUT <d>
    under the floor is a legitimate sprint/action cut and stays silent."""
    script = _native_script(
        [
            (0.0, "wide shot"),
            (3.5, "<d>[English] Line!</d>"),  # 3.5s dialogue: OK
            (7.0, "quick sprint"),  # 3.5s, no dialogue: OK even if short
        ]
    )
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=10.5, h3_script=script),
            make_scene(scene_id=2, duration_sec=4.5),
        ]
    )
    assert ("error", "h3_dialogue_shot_too_short") not in lint_codes(data)


def test_lint_h3_dialogue_shot_last_shot_measured_to_scene_end() -> None:
    """The LAST shot has no next start: its duration runs to
    scene.duration_sec, so a 2.5s final dialogue shot still fires."""
    script = _native_script(
        [
            (0.0, "wide shot"),
            (8.0, "<d>[English] Final!</d>"),  # 8.0 -> 10.5 = 2.5s -> error
        ]
    )
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=10.5, h3_script=script),
            make_scene(scene_id=2, duration_sec=4.5),
        ]
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    issue = next(i for i in issues if i.code == "h3_dialogue_shot_too_short")
    assert issue.scene_id == 1
    assert "Shot 2" in issue.message


def test_lint_h3_dialogue_shot_duration_ignores_tts_and_unmarked_scripts() -> None:
    """The rule is h3_native-exclusive (tts shots have no lip-sync audio) and
    only judges scripts that carry [Shot N] At MM:SS.mmm, markers."""
    # The SAME script fires under h3_native (shot 2: 2.0 -> 4.0 = 2.0s)...
    short_script = _native_script(
        [
            (0.0, "wide shot of the arena"),
            (2.0, "<d>[English] You again!</d>"),  # 2.0 -> 4.0 = 2.0s
        ]
    )
    native_control = make_manifest(dialogue_engine="h3_native")
    native_control["scenes"][0]["h3_script"] = short_script
    assert ("error", "h3_dialogue_shot_too_short") in lint_codes(native_control)
    # ...and is ignored under tts (no native lip-sync audio to mismatch).
    tts = make_manifest()
    tts["scenes"][0]["h3_script"] = short_script
    assert ("error", "h3_dialogue_shot_too_short") not in lint_codes(tts)
    unmarked = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                h3_script=(
                    "Wide shot of the arena. <d>[English] You again!</d> "
                    "The fighter closes the distance."
                ),
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    assert ("error", "h3_dialogue_shot_too_short") not in lint_codes(unmarked)


def test_lint_location_negative_traps_is_warning() -> None:
    """Negated scene nouns in a location description are image-model
    word-traps ("zero buildings" paints buildings): warning severity — the
    plate still renders, and the strip in render_environments is the second
    layer."""
    data = make_manifest(
        locations={
            "arena": "a cracked arena of red sand, zero buildings, overcast sky"
        }
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("warning", "negative_noun_trap_in_location") in codes
    issue = next(i for i in issues if i.code == "negative_noun_trap_in_location")
    assert issue.scene_id is None  # manifest-level finding
    assert "arena" in issue.message
    assert "zero buildings" in issue.message


def test_lint_location_negative_traps_clean_description_is_silent() -> None:
    """Positive descriptions of what EXISTS never fire — including the
    template-safe 'zero people' phrasing people blockers (not scene nouns)."""
    data = make_manifest(
        locations={
            "arena": "a cracked arena of red sand, red pillars, a clean sky"
        }
    )
    assert ("warning", "negative_noun_trap_in_location") not in lint_codes(data)


def test_lint_h3_script_cast_only_subjects_is_silent_by_contract() -> None:
    """The renderer appends body sheets and the environment plate
    MECHANICALLY after the cast portraits (prompts.py contract), so an
    h3_native script that defines only its cast subjects is CORRECT — the
    old ``h3_missing_env_subject`` warning contradicted the contract and
    must never fire on a cast-only script again."""
    script = _native_script([(0.0, "wide shot of the arena")])
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman"],
                location_id="arena",
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    data["locations"] = {"arena": "a cracked arena of red sand, overcast sky"}
    codes = [code for _severity, code in lint_codes(data)]
    assert "h3_missing_env_subject" not in codes
    assert "h3_picture_ref_out_of_range" not in codes


def test_lint_h3_script_env_picture_in_range_is_silent() -> None:
    """A script that explicitly contracts the environment anchor slot (a
    <Picture N> within cast + plate budget) never fires."""
    script = _native_script(
        [(0.0, "wide shot of the arena")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the environment anchor from <Picture 2>."
        ),
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman"],
                location_id="arena",
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    data["locations"] = {"arena": "a cracked arena of red sand, overcast sky"}
    codes = [code for _severity, code in lint_codes(data)]
    assert "h3_picture_ref_out_of_range" not in codes


def test_lint_h3_script_picture_ref_out_of_range_is_warning() -> None:
    """A script referencing <Picture N> beyond the resolvable slots (cast
    portraits + environment plate) is a hallucination magnet: warning."""
    script = _native_script(
        [(0.0, "wide shot of the arena, <Picture 3> looms over <Subject 1>")],
        subject="<Subject 1> is the character from <Picture 3>.",
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman"],
                location_id="arena",
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    data["locations"] = {"arena": "a cracked arena of red sand, overcast sky"}
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("warning", "h3_picture_ref_out_of_range") in codes
    issue = next(i for i in issues if i.code == "h3_picture_ref_out_of_range")
    assert issue.scene_id == 1
    assert "<Picture 3>" in issue.message


def test_lint_h3_script_picture_range_shrinks_with_disabled_env_plate() -> None:
    """use_env_plate=False keeps the plate OUT of the render, so the slot
    stops counting: a script that contracted the environment anchor
    (<Picture 2> with one cast portrait) is now out of range — and the
    message no longer promises an environment plate. The same script with
    the plate enabled (the default) stays silent."""
    script = _native_script(
        [(0.0, "wide shot of the arena")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the environment anchor from <Picture 2>."
        ),
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman"],
                location_id="arena",
                use_env_plate=False,
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    data["locations"] = {"arena": "a cracked arena of red sand, overcast sky"}
    issues = lint_manifest(ProjectManifest.model_validate(data))
    codes = [(i.severity, i.code) for i in issues]
    assert ("warning", "h3_picture_ref_out_of_range") in codes
    issue = next(i for i in issues if i.code == "h3_picture_ref_out_of_range")
    assert "<Picture 2>" in issue.message
    assert "environment plate" not in issue.message
    # Control: the identical script with the plate enabled is in range.
    data["scenes"][0]["use_env_plate"] = True
    codes = [code for _severity, code in lint_codes(data)]
    assert "h3_picture_ref_out_of_range" not in codes


def test_lint_h3_script_picture_ref_at_cast_boundary_is_silent() -> None:
    """References inside the cast budget (2 characters, <Picture 2>, no
    location) never fire — the boundary itself is valid."""
    script = _native_script(
        [(0.0, "the two fighters face off, <Picture 1> against <Picture 2>")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the character from <Picture 2>."
        ),
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "erwin_smith"],
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "h3_picture_ref_out_of_range" not in codes


def test_lint_h3_script_picture_range_ignores_tts() -> None:
    """The rule is h3_native-exclusive: the tts route never resolves
    <Picture> slots inside h3_script."""
    script = _native_script([(0.0, "wide shot of the arena")])
    data = make_manifest()
    data["scenes"][0]["location_id"] = "arena"
    data["scenes"][0]["h3_script"] = script
    data["locations"] = {"arena": "a cracked arena of red sand, overcast sky"}
    codes = [code for _severity, code in lint_codes(data)]
    assert "h3_picture_ref_out_of_range" not in codes


# -------------------------------------------------------------------
# S4 anti-2D-leak + on-camera cast rules (h3_native)
# -------------------------------------------------------------------


def test_lint_anime_word_in_h3_script_flags_2d_tokens() -> None:
    """2D style words inside h3_script pull anime rendering into the
    native pass: one warning per scene listing every distinct token."""
    script = _native_script(
        [(0.0, "anime grading washes the arena, cel-shaded rim light")],
    )
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=8.0, h3_script=script),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "anime_word_in_h3_script"]
    assert len(hits) == 1
    assert hits[0].severity == "warning"
    assert hits[0].scene_id == 1
    assert "'anime'" in hits[0].message
    assert "'cel-shaded'" in hits[0].message


@pytest.mark.parametrize("token", ["manga", "Cel-Shaded", "cel shaded"])
def test_lint_anime_word_in_h3_script_catches_variants(token: str) -> None:
    """Case-insensitive, both cel-shaded spellings, manga included."""
    script = _native_script([(0.0, f"the arena looks like a {token} poster")])
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=8.0, h3_script=script),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "anime_word_in_h3_script" in codes


def test_lint_anime_word_in_h3_script_silent_when_clean_or_tts() -> None:
    """A clean h3_native script never fires; the same script on the tts
    engine is ignored (the rule is h3_native-exclusive)."""
    script = _native_script([(0.0, "wide shot of the arena")])
    data = _h3_native_data(
        [
            make_scene(scene_id=1, duration_sec=8.0, h3_script=script),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "anime_word_in_h3_script" not in codes
    tts_data = make_manifest()
    tts_data["scenes"][0]["h3_script"] = script
    codes = [code for _severity, code in lint_codes(tts_data)]
    assert "anime_word_in_h3_script" not in codes


def test_lint_unused_character_ref_in_h3_script_flags_off_camera_cast() -> None:
    """A <Subject N> defined but never staged in the shots is a ghost-face
    risk: the portrait is uploaded as <Picture N> and H3 will stage the
    face somewhere anyway."""
    script = _native_script(
        [(0.0, "<Subject 1> charges across the arena")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the character from <Picture 2>."
        ),
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "erwin_smith"],
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    issues = lint_manifest(ProjectManifest.model_validate(data))
    hits = [i for i in issues if i.code == "unused_character_ref_in_h3_script"]
    assert len(hits) == 1
    assert hits[0].severity == "warning"
    assert hits[0].scene_id == 1
    assert "<Subject 2>" in hits[0].message
    assert "erwin_smith" in hits[0].message


def test_lint_unused_character_ref_in_h3_script_checks_detailed_only() -> None:
    """subject_definitions/retention_analysis legitimately define EVERY
    cast subject: a <Subject 2> mentioned ONLY there still counts as
    off-camera (the check is the detailed_description shots)."""
    script = _native_script(
        [(0.0, "<Subject 1> charges across the arena")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the character from <Picture 2>."
        ),
    )
    script += "\nretention_note: <Subject 2> fully_preserved."
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "erwin_smith"],
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "unused_character_ref_in_h3_script" in codes


def test_lint_unused_character_ref_in_h3_script_silent_when_all_on_camera() -> None:
    """Both subjects staged in the shots: no ghost-face risk, no issue."""
    script = _native_script(
        [(0.0, "<Subject 1> charges"), (3.5, "<Subject 2> blocks the slash")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the character from <Picture 2>."
        ),
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "erwin_smith"],
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "unused_character_ref_in_h3_script" not in codes


def test_lint_unused_character_ref_in_h3_script_needs_shot_markers() -> None:
    """Without [Shot N] markers there are no on-camera beats to check:
    the rule stays silent even with an all-subject cast."""
    script = (
        "subject_definitions: <Subject 1> is the character from "
        "<Picture 1>. <Subject 2> is the character from <Picture 2>.\n\n"
        "summary: A duel in the arena.\n\n"
        "retention_analysis: <Subject 1>: fully_preserved. "
        "<Subject 2>: fully_preserved.\n\n"
        "detailed_description: the two fighters face off in silence.\n\n"
        "overall_soundscape: wind and sand\n\n"
        "non_diegetic_music: N/A"
    )
    data = _h3_native_data(
        [
            make_scene(
                scene_id=1,
                duration_sec=8.0,
                character_refs=["levi_ackerman", "erwin_smith"],
                h3_script=script,
            ),
            make_scene(scene_id=2, duration_sec=7.0),
        ]
    )
    codes = [code for _severity, code in lint_codes(data)]
    assert "unused_character_ref_in_h3_script" not in codes


def test_lint_unused_character_ref_in_h3_script_ignores_tts() -> None:
    """The rule is h3_native-exclusive: the tts route never resolves
    <Subject N> slots inside h3_script."""
    script = _native_script(
        [(0.0, "<Subject 1> charges across the arena")],
        subject=(
            "<Subject 1> is the character from <Picture 1>. "
            "<Subject 2> is the character from <Picture 2>."
        ),
    )
    data = make_manifest()
    data["scenes"][0]["character_refs"] = ["levi_ackerman", "erwin_smith"]
    data["scenes"][0]["h3_script"] = script
    codes = [code for _severity, code in lint_codes(data)]
    assert "unused_character_ref_in_h3_script" not in codes


# ---------------------------------------------------------------------------
# Bloque B: WorldState continuity rules (world_state=None = no-op everywhere)
# -------------------------------------------------------------------


BLOQUE_B_CODES = {
    "spatial_teleport_violation",
    "equipment_contradiction",
    "friendly_fire_contradiction",
    "offscreen_character_in_refs",
}


def bloque_b_issues(manifest_dict: dict) -> list[LintIssue]:
    """Only the Bloque B world-state findings, in emission order."""
    manifest = ProjectManifest.model_validate(manifest_dict)
    return [issue for issue in lint_manifest(manifest) if issue.code in BLOQUE_B_CODES]


def _with_world_state(world_state: dict, **scene_overrides: Any) -> dict:
    """make_manifest with scene 1 carrying a world contract + overrides."""
    data = make_manifest()
    data["scenes"][0]["world_state"] = world_state
    data["scenes"][0].update(scene_overrides)
    return data


# -- spatial_teleport_violation ------------------------------------------------


def test_spatial_teleport_grounded_contract_with_aerial_prompt() -> None:
    """A grounded character whose prompt says 'flying' is a spatial
    teleport the render cannot honour: one error per scene."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, Levi Ackerman flying over the ruined "
            "city, 85mm lens, rain"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "spatial_teleport_violation"
    assert issues[0].severity == "error"
    assert "levi_ackerman" in issues[0].message
    assert issues[0].scene_id == 1


def test_spatial_teleport_negated_aerial_phrase_is_clean() -> None:
    """'not flying' is an explicit denial, never a contradiction: the
    negation-aware scan skips it exactly like _find_positive_token."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic portrait, Levi Ackerman stands motionless and is "
            "not flying anywhere, 85mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


def test_spatial_teleport_unknown_altitude_never_flagged() -> None:
    """altitude='unknown' is undetermined, not a claim: the rule skips it
    even when the prompt says 'flying'."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "unknown"}}},
        image_prompt=(
            "Photorealistic wide shot, Levi Ackerman flying over the ruined "
            "city, 85mm lens, rain"
        ),
    )
    assert bloque_b_issues(data) == []


def test_spatial_teleport_airborne_contract_with_ground_prompt() -> None:
    """An airborne character pinned to 'standing on the ground' by the
    prompt contradicts the contract in the other direction."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "airborne"}}},
        image_prompt=(
            "Photorealistic low-angle shot, Levi Ackerman standing on the "
            "ground exhausted, 35mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert [issue.code for issue in issues] == ["spatial_teleport_violation"]
    assert "airborne" in issues[0].message


def test_spatial_teleport_grounded_contract_with_aquatic_prompt() -> None:
    """A grounded character swimming/underwater in the prompt is a spatial
    teleport too (aquatic bank applies to grounded AND airborne)."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic shot, Levi Ackerman swimming through the flooded "
            "street, 35mm lens, rain"
        ),
    )
    issues = bloque_b_issues(data)
    assert [issue.code for issue in issues] == ["spatial_teleport_violation"]
    assert "grounded" in issues[0].message


def test_spatial_teleport_submerged_contract_with_aerial_prompt() -> None:
    """A submerged character cannot be flying: the submerged bank checks
    aerial AND ground phrases."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "submerged"}}},
        image_prompt=(
            "Photorealistic shot, Levi Ackerman hovering above the flooded "
            "street, 35mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert [issue.code for issue in issues] == ["spatial_teleport_violation"]


def test_spatial_teleport_floating_object_noun_is_exempt() -> None:
    """'floating golden Dharma wheel' — the WHEEL floats, not the grounded
    character (mahoraga_vs_sukuna_h3 scene 02/03 false positive): an object
    noun within the token's short window exempts the occurrence."""
    data = _with_world_state(
        {"characters": {"mahoraga": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, the ornate golden eight-spoked Dharma "
            "wheel floating independently above the pale shikigami's head, "
            "35mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


def test_spatial_teleport_flying_object_nouns_are_exempt() -> None:
    """'flying glass shards' (scene 04) and 'flying cars' (scene 07): the
    DEBRIS and VEHICLES fly, not the grounded character — each object noun
    sits inside its token's short window."""
    data = _with_world_state(
        {"characters": {"mahoraga": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, cascading crystal shards scatter "
            "while flying glass and flying cars tumble through the night, "
            "35mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


def test_spatial_teleport_mixed_scene_mid_air_belongs_to_airborne_castmate() -> (
    None
):
    """Scene 07: Sukuna IS airborne in the SAME scene, so the global
    'mid-air' token belongs to him — the grounded Mahoraga is never
    re-flagged for it (no name ties Mahoraga to the token)."""
    data = _with_world_state(
        {
            "characters": {
                "mahoraga": {"altitude": "grounded"},
                "ryomen_sukuna": {"altitude": "airborne"},
            }
        },
        image_prompt=(
            "Photorealistic wide shot, the agile demon king carving glowing "
            "cross-slashes mid-air above the pale shikigami, 35mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


def test_spatial_teleport_solo_ground_character_aerial_still_flagged() -> None:
    """No airborne castmate in the scene: 'floating through the night sky'
    and 'hovering mid-air' remain genuine spatial teleports."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, Levi Ackerman floating through the "
            "night sky over Shibuya, 35mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "spatial_teleport_violation"
    assert "grounded" in issues[0].message

    hovering = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, Levi Ackerman hovering mid-air above "
            "the ruined street, 35mm lens"
        ),
    )
    issues = bloque_b_issues(hovering)
    assert len(issues) == 1
    assert issues[0].code == "spatial_teleport_violation"


def test_spatial_teleport_tie_to_grounded_character_overrides_castmate() -> (
    None
):
    """The castmate exemption has ONE exception: the grounded character's
    OWN name is the closest mention to the token's left ('Levi Ackerman
    hovering mid-air' with Sukuna airborne) — still a real teleport."""
    data = _with_world_state(
        {
            "characters": {
                "levi_ackerman": {"altitude": "grounded"},
                "ryomen_sukuna": {"altitude": "airborne"},
            }
        },
        image_prompt=(
            "Photorealistic shot, Levi Ackerman hovering mid-air above the "
            "street as the demon king lands below, 35mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "spatial_teleport_violation"
    assert "levi_ackerman" in issues[0].message


def test_spatial_teleport_exemption_never_masks_later_violation() -> None:
    """The exemptions judge EACH occurrence on its own: the object-motion
    'floating golden Dharma wheel' does not mask the genuine 'Levi
    Ackerman is floating upward' later in the SAME prompt."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"altitude": "grounded"}}},
        image_prompt=(
            "Photorealistic wide shot, the floating golden Dharma wheel "
            "spins while Levi Ackerman is floating upward over the ruined "
            "city, 35mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "spatial_teleport_violation"
    assert "levi_ackerman" in issues[0].message


def test_spatial_teleport_airborne_to_ground_transition_still_flagged() -> (
    None
):
    """Scene 1 has Levi airborne; scene 2 drops him to grounded with NO
    transition_delta. The airborne-castmate exemption never leaks across
    scenes: scene 2's grounded 'hovering mid-air' is flagged even though
    the PREVIOUS scene's contract carried an airborne character."""
    data = make_manifest()
    data["scenes"][0]["world_state"] = {
        "characters": {"levi_ackerman": {"altitude": "airborne"}}
    }
    data["scenes"][0]["image_prompt"] = (
        "Photorealistic wide shot, Levi Ackerman soaring over the neon "
        "Shibuya skyline, 35mm lens"
    )
    data["scenes"][1]["world_state"] = {
        "characters": {"levi_ackerman": {"altitude": "grounded"}}
    }
    data["scenes"][1]["image_prompt"] = (
        "Photorealistic wide shot, Levi Ackerman hovering mid-air above the "
        "ruined street, 35mm lens"
    )
    issues = [
        issue
        for issue in bloque_b_issues(data)
        if issue.code == "spatial_teleport_violation"
    ]
    assert len(issues) == 1
    assert issues[0].scene_id == 2
    assert "levi_ackerman" in issues[0].message


# -- equipment_contradiction ---------------------------------------------------


def test_equipment_unarmed_contract_with_positive_weapon_prompt() -> None:
    """A positive 'sword' mention with every contract unarmed is a
    contradiction: arm the contract or remove the weapon."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"weapon": ""}}},
        image_prompt=(
            "Photorealistic portrait, Levi Ackerman draws his sword in the "
            "rain, 85mm lens, detailed skin texture"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "equipment_contradiction"
    assert issues[0].severity == "error"
    assert "sword" in issues[0].message


def test_equipment_armed_castmate_exemption() -> None:
    """The armed castmate exemption: a shared prompt may hand the weapon
    to the character that actually holds it — the katana is owned by
    Erwin's contract, Levi staying unarmed is legal."""
    data = _with_world_state(
        {
            "characters": {
                "levi_ackerman": {"weapon": ""},
                "erwin_smith": {"weapon": "katana"},
            }
        },
        image_prompt=(
            "Photorealistic portrait, Erwin Smith draws his katana while "
            "Levi watches, 85mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


def test_equipment_negated_weapon_mention_is_clean() -> None:
    """'no sword' / 'without a weapon' are denials, never positive
    mentions: the negation-aware token scan skips them."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"weapon": ""}}},
        image_prompt=(
            "Photorealistic portrait, Levi Ackerman stands with no sword, "
            "hands empty, 85mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


# -- friendly_fire_contradiction -----------------------------------------------


def _two_ally_manifest(world_state: dict, prompt: str) -> dict:
    """make_manifest with two cast characters + scene 1 contract/prompt."""
    data = make_manifest()
    data["characters"] = ["Levi Ackerman", "Erwin Smith"]
    data["character_profiles"] = {
        "levi_ackerman": "pale slim man, black undercut, stern red eyes",
        "erwin_smith": "blond determined man, survey corps scarf",
    }
    data["scenes"][0]["world_state"] = world_state
    data["scenes"][0]["image_prompt"] = prompt
    return data


def test_friendly_fire_slug_in_both_allies_and_opponents() -> None:
    """A slug declared in BOTH allies and opponents is a broken faction
    declaration: contract-level error, prompts irrelevant."""
    data = _two_ally_manifest(
        {
            "characters": {"levi_ackerman": {}, "erwin_smith": {}},
            "allies": [["levi_ackerman", "erwin_smith"]],
            "opponents": [["levi_ackerman"]],
        },
        "Photorealistic portrait, Levi Ackerman and Erwin Smith stand "
        "together in the rain, 85mm lens",
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "friendly_fire_contradiction"
    assert "levi_ackerman" in issues[0].message
    assert "BOTH allies and opponents" in issues[0].message


def test_friendly_fire_allies_attacking_each_other_in_prompt() -> None:
    """An attack verb whose neighbourhood contains TWO different allies
    (display names or slugs) describes allies fighting each other."""
    data = _two_ally_manifest(
        {
            "characters": {"levi_ackerman": {}, "erwin_smith": {}},
            "allies": [["levi_ackerman", "erwin_smith"]],
            "opponents": [],
        },
        "Photorealistic action shot, Levi Ackerman attacks Erwin Smith in "
        "the pouring rain, 35mm lens",
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "friendly_fire_contradiction"
    assert "attacks" in issues[0].message


def test_friendly_fire_ally_attacking_opponent_is_clean() -> None:
    """The SAME prompt shape against an OPPONENT group is legal combat:
    only two members of the SAME ally group trigger the rule."""
    data = _two_ally_manifest(
        {
            "characters": {"levi_ackerman": {}, "erwin_smith": {}},
            "allies": [["levi_ackerman", "erwin_smith"]],
            "opponents": [["gon_freecss"]],
        },
        "Photorealistic action shot, Levi Ackerman punches gon_freecss in "
        "the pouring rain, 35mm lens",
    )
    assert bloque_b_issues(data) == []


def test_friendly_fire_single_ally_group_never_scanned() -> None:
    """An ally group of one has nobody to friendly-fire: the prompt-level
    scan only runs on groups with 2+ members."""
    data = _with_world_state(
        {
            "characters": {"levi_ackerman": {}},
            "allies": [["levi_ackerman"]],
            "opponents": [["eren_jaeger"]],
        },
        image_prompt=(
            "Photorealistic action shot, Levi Ackerman attacks the intruder "
            "in the rain, 35mm lens"
        ),
    )
    assert bloque_b_issues(data) == []


# -- offscreen_character_in_refs -----------------------------------------------


def test_offscreen_character_in_character_refs() -> None:
    """An off-screen character in character_refs renders a face the
    contract says is absent: error."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"on_screen": False}}},
        character_refs=["levi_ackerman"],
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "offscreen_character_in_refs"
    assert "character_refs" in issues[0].message


def test_offscreen_character_named_in_prompts() -> None:
    """An off-screen character positively named in the scene prompts is
    the same violation through the text surface."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"on_screen": False}}},
        character_refs=[],
        image_prompt=(
            "Photorealistic empty rooftop, Levi Ackerman waits in the rain "
            "off-camera, 85mm lens"
        ),
    )
    issues = bloque_b_issues(data)
    assert len(issues) == 1
    assert issues[0].code == "offscreen_character_in_refs"
    assert "levi ackerman" in issues[0].message


def test_offscreen_on_screen_true_is_clean() -> None:
    """on_screen=True (the default) characters are never flagged."""
    data = _with_world_state(
        {"characters": {"levi_ackerman": {"on_screen": True}}},
        character_refs=["levi_ackerman"],
    )
    assert bloque_b_issues(data) == []


# -- backward compatibility: world_state=None is a no-op -----------------------


def test_world_state_none_keeps_historical_behavior() -> None:
    """Old manifests (no world_state anywhere) keep their historical
    behavior even when the prompts carry every Bloque B violation token:
    all four rules are no-ops without a contract."""
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = (
        "Photorealistic wide shot, Levi Ackerman flying over the city and "
        "drawing his sword, swimming afterwards, 85mm lens"
    )
    assert bloque_b_issues(data) == []
