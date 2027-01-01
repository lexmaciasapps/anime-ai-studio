"""Bloque B: WorldState continuity contract validation (studio.schemas).

The contract is the anti-hallucination ground truth: every scene MAY carry
``world_state`` (location/altitude/form/weapon/on_screen/facing per
character, allied/opposing groups, transition delta) and every world-state
consumer (linter, detailed clip auditor, forensic pass, Director prompts)
reads it. These tests pin the SCHEMA half of that guarantee:

1. Backward compatibility is absolute: ``Scene.world_state`` defaults to
   ``None`` and old manifests (no ``world_state`` key anywhere) validate and
   round-trip unchanged.
2. ``CharacterWorldState`` defaults are the safe ones: ``altitude`` is
   ``"unknown"`` (the linter never flags it) and ``on_screen`` is True;
   anything outside the altitude Literal is rejected.
3. ``WorldState.characters`` keys are ALWAYS slugified (defensive
   before-validator): a display-name key maps to the same slug the rest of
   the pipeline uses, and empty slugs are dropped.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from studio.schemas import CharacterWorldState, ProjectManifest, Scene, WorldState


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
    """Return a valid manifest dict (4 scenes), applying any overrides."""
    manifest: dict = {
        "project_id": "world_state_test",
        "title": "World State Test Reel",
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
            make_scene(scene_id=1, duration_sec=4.0),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    }
    manifest.update(overrides)
    return manifest


# ---------------------------------------------------------------------------
# CharacterWorldState: safe defaults + the altitude Literal
# ---------------------------------------------------------------------------


def test_character_world_state_safe_defaults() -> None:
    """An empty contract is legal and safe: altitude 'unknown' (never
    flagged), on_screen True, every free-text field empty."""
    state = CharacterWorldState()
    assert state.altitude == "unknown"
    assert state.on_screen is True
    assert state.location == ""
    assert state.form == ""
    assert state.weapon == ""
    assert state.facing == ""


def test_character_world_state_full_contract() -> None:
    """Every field carries its short factual token."""
    state = CharacterWorldState(
        location="roof ridge",
        altitude="airborne",
        form="shadow specter",
        weapon="broken odachi",
        on_screen=True,
        facing="toward camera left",
    )
    assert state.location == "roof ridge"
    assert state.altitude == "airborne"
    assert state.form == "shadow specter"
    assert state.weapon == "broken odachi"
    assert state.on_screen is True
    assert state.facing == "toward camera left"


@pytest.mark.parametrize(
    "altitude", ["grounded", "airborne", "submerged", "unknown"]
)
def test_character_world_state_altitude_literal(altitude: str) -> None:
    """The four legal altitude tokens validate; anything else is rejected."""
    assert CharacterWorldState(altitude=altitude).altitude == altitude


def test_character_world_state_rejects_unknown_altitude_token() -> None:
    """A typo'd altitude ('flying', 'in the air') fails validation instead
    of silently becoming an unflagged 'unknown'."""
    with pytest.raises(ValidationError):
        CharacterWorldState(altitude="flying")


# ---------------------------------------------------------------------------
# WorldState: slug-key normalization + defaults
# ---------------------------------------------------------------------------


def test_world_state_defaults() -> None:
    """An empty WorldState is a frozen world: no zone, no characters, no
    factions, no delta."""
    world = WorldState()
    assert world.environment_zone == ""
    assert world.characters == {}
    assert world.allies == []
    assert world.opponents == []
    assert world.transition_delta == ""


def test_world_state_slugifies_character_keys() -> None:
    """Display-name keys are slugified defensively: 'Levi Ackerman' and
    'levi_ackerman' map to the SAME key, so the linter and the auditor
    always look the same character up the same way."""
    world = WorldState.model_validate(
        {
            "characters": {
                "Levi Ackerman": {"altitude": "grounded"},
                "adult_gon": {"altitude": "airborne"},
            }
        }
    )
    assert set(world.characters) == {"levi_ackerman", "adult_gon"}
    assert world.characters["levi_ackerman"].altitude == "grounded"


def test_world_state_drops_empty_slug_keys() -> None:
    """A key that slugifies to nothing ('!!!', '???') is dropped, never kept
    as an unmatchable empty entry."""
    world = WorldState.model_validate({"characters": {"!!!": {"altitude": "grounded"}}})
    assert world.characters == {}


def test_world_state_faction_groups() -> None:
    """allies/opponents are lists of slug GROUPS (one list per faction),
    not a flat list."""
    world = WorldState(
        allies=[["gon", "killua"]],
        opponents=[["silva"], ["zeno", "knov"]],
    )
    assert world.allies == [["gon", "killua"]]
    assert world.opponents == [["silva"], ["zeno", "knov"]]


# ---------------------------------------------------------------------------
# Scene.world_state: back-compat is absolute
# ---------------------------------------------------------------------------


def test_scene_world_state_defaults_to_none() -> None:
    """Old scenes (no world_state key) load with world_state=None — the
    historical behavior every rule keys off."""
    scene = Scene.model_validate(make_scene())
    assert scene.world_state is None


def test_scene_accepts_world_state_contract() -> None:
    """A scene with a full contract validates and round-trips."""
    scene = Scene.model_validate(
        make_scene(
            world_state={
                "environment_zone": "ruined rooftop, night rain",
                "characters": {
                    "levi_ackerman": {
                        "location": "roof ridge",
                        "altitude": "grounded",
                        "weapon": "",
                        "on_screen": True,
                    }
                },
                "allies": [["levi_ackerman"]],
                "transition_delta": "rain intensified",
            }
        )
    )
    assert scene.world_state is not None
    assert scene.world_state.environment_zone == "ruined rooftop, night rain"
    assert scene.world_state.characters["levi_ackerman"].altitude == "grounded"
    assert scene.world_state.allies == [["levi_ackerman"]]
    # Round-trip through JSON keeps the contract intact.
    restored = Scene.model_validate(scene.model_dump())
    assert restored.world_state == scene.world_state


def test_manifest_without_world_state_round_trips() -> None:
    """A historical manifest (zero world_state keys) validates, dumps and
    reloads unchanged: the contract is purely additive."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert all(scene.world_state is None for scene in manifest.scenes)
    dumped = manifest.model_dump()
    assert all("world_state" in scene for scene in dumped["scenes"])
    assert all(scene["world_state"] is None for scene in dumped["scenes"])
    reloaded = ProjectManifest.model_validate(dumped)
    assert reloaded == manifest


def test_manifest_with_world_state_scenes_round_trips() -> None:
    """A manifest mixing contract scenes and plain scenes validates: the
    None default keeps both shapes in one reel."""
    scenes = [
        make_scene(scene_id=1, duration_sec=4.0),
        make_scene(scene_id=2, duration_sec=4.0),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=3.0),
    ]
    scenes[0] = make_scene(
        scene_id=1,
        duration_sec=4.0,
        world_state={
            "environment_zone": "street level, night",
            "characters": {"levi_ackerman": {"altitude": "grounded"}},
        },
    )
    manifest = ProjectManifest.model_validate(make_manifest(scenes=scenes))
    assert manifest.scenes[0].world_state is not None
    assert manifest.scenes[1].world_state is None
    reloaded = ProjectManifest.model_validate(manifest.model_dump())
    assert reloaded.scenes[0].world_state == manifest.scenes[0].world_state