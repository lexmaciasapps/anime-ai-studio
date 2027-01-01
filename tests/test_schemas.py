"""Unit tests for the Pydantic contracts and the Director JSON utilities."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from studio.director import _extract_json, scaffold_project_dir
from studio.schemas import ProjectManifest


def make_scene(**overrides: object) -> dict:
    """Return a valid scene dict, applying any overrides."""
    scene: dict = {
        "scene_id": 1,
        "duration_sec": 3.0,
        "narration_text": "",
        "image_prompt": (
            "A battle-worn knight in realistic rain-soaked armor, cinematic moonlight, "
            "85mm lens, detailed skin texture, 100% photorealistic live-action"
        ),
        "motion_prompt": "Slow push-in on the knight's face as rain droplets fall",
        "camera_movement": "push_in",
        "sfx_cue": "heavy rain, distant thunder, low bass impact",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: object) -> dict:
    """Return a valid manifest dict (4 scenes summing to 15.0s), applying overrides."""
    manifest: dict = {
        "project_id": "knight_reel",
        "title": "The Last Knight",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "He was never supposed to survive",
        "caption": "Dark fantasy short about a knight who trades everything.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral with taiko drums, royalty-free",
        "cta_comment_question": "Would you take this deal?",
        "scenes": [
            make_scene(scene_id=1, duration_sec=4.0),
            make_scene(scene_id=2, duration_sec=4.0),
            make_scene(scene_id=3, duration_sec=4.0),
            make_scene(scene_id=4, duration_sec=3.0),
        ],
    }
    manifest.update(overrides)
    return manifest


def test_valid_manifest_passes() -> None:
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.project_id == "knight_reel"
    assert manifest.aspect_ratio == "9:16"
    assert len(manifest.scenes) == 4


def test_invalid_project_id_rejected() -> None:
    with pytest.raises(ValidationError, match="project_id"):
        ProjectManifest.model_validate(make_manifest(project_id="Invalid Slug!"))


def test_hook_with_more_than_eight_words_rejected() -> None:
    with pytest.raises(ValidationError, match="at most 8 words"):
        ProjectManifest.model_validate(
            make_manifest(hook_text_overlay="one two three four five six seven eight nine")
        )


def test_non_sequential_scene_ids_rejected() -> None:
    scenes = make_manifest()["scenes"]
    scenes[2]["scene_id"] = 9
    with pytest.raises(ValidationError, match="sequential"):
        ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_total_duration_out_of_range_rejected() -> None:
    scenes = [make_scene(scene_id=i, duration_sec=1.5) for i in range(1, 5)]
    with pytest.raises(ValidationError, match="total scene duration"):
        ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_hashtags_normalized_with_hash() -> None:
    manifest = ProjectManifest.model_validate(
        make_manifest(hashtags=["darkfantasy", "#liveaction", " aigc "])
    )
    assert manifest.hashtags == ["#darkfantasy", "#liveaction", "#aigc"]


def test_source_section_window_defaults_to_none() -> None:
    """Manifests written before the field existed load unchanged."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.source_section_start is None
    assert manifest.source_section_end is None


def test_source_section_window_roundtrips_through_json() -> None:
    manifest = ProjectManifest.model_validate(
        make_manifest(source_section_start="01:00", source_section_end="02:20")
    )
    assert manifest.source_section_start == "01:00"
    assert manifest.source_section_end == "02:20"
    reloaded = ProjectManifest.model_validate_json(manifest.model_dump_json())
    assert reloaded.source_section_start == "01:00"
    assert reloaded.source_section_end == "02:20"


# ---------------------------------------------------------------------------
# Buzzy floor 0.8 s + combat_rules + per-character damage_state (dict)
# ---------------------------------------------------------------------------


def test_duration_floor_0_8_accepted_and_below_rejected() -> None:
    """Buzzy pacing floor lowered 1.2 -> 0.8 s for snap-cut scenes."""
    scene = ProjectManifest.model_validate(
        make_manifest(scenes=[make_scene(scene_id=i, duration_sec=d) for i, d in
                              enumerate((0.8, 5.0, 5.0, 5.0), start=1)])
    ).scenes[0]
    assert scene.duration_sec == 0.8
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(
            make_manifest(scenes=[make_scene(scene_id=i, duration_sec=d) for i, d in
                                  enumerate((0.7, 5.0, 5.0, 5.0), start=1)])
        )


def test_combat_rules_defaults_empty_for_old_manifests() -> None:
    """combat_rules is schema-only: old manifests without the field load
    with the empty-string default (backward compatible)."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.combat_rules == ""
    assert "combat_rules" not in make_manifest()  # not required anywhere


def test_combat_rules_roundtrips_through_json() -> None:
    rules = "No killing blows before the final scene; weapons stay sheathed until scene 3."
    manifest = ProjectManifest.model_validate(make_manifest(combat_rules=rules))
    assert manifest.combat_rules == rules
    reloaded = ProjectManifest.model_validate_json(manifest.model_dump_json())
    assert reloaded.combat_rules == rules


def _scenes_with_damage(**scene1_overrides: object) -> list[dict]:
    """The standard 4-scene layout with scene 1 carrying extra fields."""
    scenes = [
        make_scene(scene_id=i, duration_sec=d)
        for i, d in enumerate((4.0, 4.0, 4.0, 3.0), start=1)
    ]
    scenes[0].update(scene1_overrides)
    return scenes


def test_damage_state_plain_string_passes_through() -> None:
    """Old manifests carry a plain string: it stays untouched."""
    scene = ProjectManifest.model_validate(
        make_manifest(scenes=_scenes_with_damage(damage_state="blood on left cheek"))
    ).scenes[0]
    assert scene.damage_state == "blood on left cheek"
    assert scene.damage_for_refs(["levi"]) == "blood on left cheek"


def test_damage_state_dict_slugifies_keys_and_drops_blanks() -> None:
    scene = ProjectManifest.model_validate(
        make_manifest(
            scenes=_scenes_with_damage(
                damage_state={
                    "Levi Ackerman": " blood on left cheek ",
                    "": "dropped-key",
                    "Zeke Yeager": "   ",
                }
            )
        )
    ).scenes[0]
    assert scene.damage_state == {"levi_ackerman": "blood on left cheek"}


def test_damage_for_refs_dict_matches_only_the_cast() -> None:
    scene = ProjectManifest.model_validate(
        make_manifest(
            scenes=_scenes_with_damage(
                damage_state={"levi": "blood on left cheek", "zeke": "burned arm"}
            )
        )
    ).scenes[0]
    assert scene.damage_for_refs(["levi"]) == "blood on left cheek"
    assert scene.damage_for_refs(["levi", "zeke"]) == "blood on left cheek; burned arm"
    assert scene.damage_for_refs(["eren"]) == ""


def test_damage_for_refs_defaults_to_empty_untouched() -> None:
    """Empty damage (default dict) keeps the historical 'untouched' branch."""
    scene = ProjectManifest.model_validate(make_manifest()).scenes[0]
    assert scene.damage_state == {}
    assert scene.damage_for_refs(["levi"]) == ""


def test_extract_json_strips_think_block() -> None:
    raw = "<think>Let me plan this reel scene by scene...</think>\n" + json.dumps(make_manifest())
    assert json.loads(_extract_json(raw))["project_id"] == "knight_reel"


def test_extract_json_strips_markdown_fence() -> None:
    raw = "Here is the manifest:\n```json\n" + json.dumps(make_manifest()) + "\n```\nDone!"
    assert json.loads(_extract_json(raw))["project_id"] == "knight_reel"


def test_extract_json_plain_object() -> None:
    raw = json.dumps(make_manifest())
    assert json.loads(_extract_json(raw))["project_id"] == "knight_reel"


def test_scaffold_project_dir_creates_structure(tmp_path) -> None:
    manifest = ProjectManifest.model_validate(make_manifest())
    project_dir = scaffold_project_dir(tmp_path, manifest)

    assert project_dir == tmp_path / "knight_reel"
    for name in ("01_images", "02_clips", "03_audio", "04_subtitles", "05_output"):
        assert (project_dir / name).is_dir()

    manifest_path = project_dir / "manifest.json"
    assert manifest_path.is_file()
    reloaded = ProjectManifest.model_validate(
        json.loads(manifest_path.read_text(encoding="utf-8"))
    )
    assert reloaded == manifest


# ---------------------------------------------------------------------------
# Scene shot metadata: shot_type / has_clear_face / crop_anchor
# ---------------------------------------------------------------------------


def _manifest_with_first_scene(**overrides: object) -> ProjectManifest:
    """A valid 15.0s manifest (4 scenes, per-scene cap 6s) whose FIRST scene
    carries the overrides under test."""
    scenes = [make_scene(scene_id=1, duration_sec=4.0, **overrides)]
    scenes += [make_scene(scene_id=i, duration_sec=4.0) for i in (2, 3)]
    scenes.append(make_scene(scene_id=4, duration_sec=3.0))
    return ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_scene_shot_metadata_defaults_keep_old_manifests_valid() -> None:
    """Backward compatibility: scenes serialized before these fields existed
    (no shot_type / has_clear_face / crop_anchor keys) still validate, and
    the defaults are shot-agnostic: crop centered, metadata unknown."""
    scene = _manifest_with_first_scene().scenes[0]
    assert scene.shot_type is None
    assert scene.has_clear_face is None
    assert scene.crop_anchor == "center"


@pytest.mark.parametrize(
    "shot_type",
    [
        "face_portrait",
        "medium",
        "wide",
        "back_view",
        "silhouette",
        "macro_detail",
        "environment",
    ],
)
def test_scene_shot_type_accepts_known_values(shot_type: str) -> None:
    scene = _manifest_with_first_scene(shot_type=shot_type).scenes[0]
    assert scene.shot_type == shot_type


def test_scene_shot_type_rejects_unknown_values() -> None:
    with pytest.raises(ValidationError, match="shot_type"):
        _manifest_with_first_scene(shot_type="extreme_closeup_macro")


def test_scene_has_clear_face_roundtrips_through_json() -> None:
    raw = make_manifest(
        scenes=[make_scene(scene_id=1, duration_sec=4.0, has_clear_face=False)]
        + [make_scene(scene_id=i, duration_sec=4.0) for i in (2, 3)]
        + [make_scene(scene_id=4, duration_sec=3.0)]
    )
    reloaded = ProjectManifest.model_validate(json.loads(json.dumps(raw)))
    assert reloaded.scenes[0].has_clear_face is False


@pytest.mark.parametrize("anchor", ["left", "center", "right"])
def test_scene_crop_anchor_accepts_known_values(anchor: str) -> None:
    scene = _manifest_with_first_scene(crop_anchor=anchor).scenes[0]
    assert scene.crop_anchor == anchor


def test_scene_crop_anchor_rejects_unknown_values() -> None:
    with pytest.raises(ValidationError, match="crop_anchor"):
        _manifest_with_first_scene(crop_anchor="diagonal")


# ---------------------------------------------------------------------------
# MiniMax H3 native multi-shot: duration blocks up to 15s, dialogue_engine,
# verbatim h3_script (S3)
# ---------------------------------------------------------------------------


def test_scene_duration_accepts_native_multishot_block_up_to_15s() -> None:
    """The MiniMax H3 multi-shot route renders native blocks up to 15.0s."""
    scenes = [make_scene(scene_id=1, duration_sec=15.0)]
    scenes += [make_scene(scene_id=i, duration_sec=4.0) for i in (2, 3)]
    scenes.append(make_scene(scene_id=4, duration_sec=3.0))
    manifest = ProjectManifest.model_validate(make_manifest(scenes=scenes))
    assert manifest.scenes[0].duration_sec == 15.0


def test_scene_duration_above_15s_rejected() -> None:
    scenes = [make_scene(scene_id=1, duration_sec=15.1)]
    scenes += [make_scene(scene_id=i, duration_sec=4.0) for i in (2, 3)]
    scenes.append(make_scene(scene_id=4, duration_sec=3.0))
    with pytest.raises(ValidationError, match="duration_sec"):
        ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_dialogue_engine_defaults_to_tts() -> None:
    """Backward compatibility: manifests written before the field existed
    load unchanged and keep the historical TTS narration engine."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.dialogue_engine == "tts"


def test_dialogue_engine_h3_native_accepted() -> None:
    manifest = ProjectManifest.model_validate(
        make_manifest(dialogue_engine="h3_native")
    )
    assert manifest.dialogue_engine == "h3_native"


def test_dialogue_engine_rejects_unknown_values() -> None:
    with pytest.raises(ValidationError, match="dialogue_engine"):
        ProjectManifest.model_validate(make_manifest(dialogue_engine="elevenlabs"))


def test_h3_script_defaults_empty_and_roundtrips_verbatim() -> None:
    """Old manifests (no h3_script key) keep the empty default; a filled
    script survives a JSON round-trip byte-for-byte."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.scenes[0].h3_script == ""
    script = (
        "integrated_multimodal_description: A knight draws his blade. "
        "(S1) <d>[English] I will not fall.</d>\n"
        "overall_soundscape: rain, steel\n"
        "non_diegetic_music: N/A"
    )
    scenes = [make_scene(scene_id=1, duration_sec=4.0, h3_script=script)]
    scenes += [make_scene(scene_id=i, duration_sec=4.0) for i in (2, 3)]
    scenes.append(make_scene(scene_id=4, duration_sec=3.0))
    reloaded = ProjectManifest.model_validate(
        json.loads(json.dumps(make_manifest(scenes=scenes)))
    )
    assert reloaded.scenes[0].h3_script == script


# ---------------------------------------------------------------------------
# Engine-specific scene-count floor (S4): >= 2 for h3_native multi-shot
# blocks, >= 4 for tts snap-cuts; the scenes list itself accepts >= 1.
# ---------------------------------------------------------------------------


def test_h3_native_two_scene_manifest_accepted() -> None:
    """An h3_native reel is TWO multi-shot blocks (never tts-style 1.5-2.8s
    cuts): the 4-scene tts floor no longer applies to it."""
    scenes = [
        make_scene(scene_id=1, duration_sec=8.0),
        make_scene(scene_id=2, duration_sec=8.0),
    ]
    manifest = ProjectManifest.model_validate(
        make_manifest(dialogue_engine="h3_native", target_duration_sec=16.0, scenes=scenes)
    )
    assert manifest.dialogue_engine == "h3_native"
    assert len(manifest.scenes) == 2


def test_h3_native_single_scene_rejected_with_engine_message() -> None:
    """One scene cannot carry a multi-shot confrontation: the engine-specific
    error names the engine and the count the self-correction loop can act on."""
    scenes = [make_scene(scene_id=1, duration_sec=15.0)]
    with pytest.raises(
        ValidationError,
        match=r"dialogue_engine='h3_native' requires at least 2 scenes, got 1",
    ):
        ProjectManifest.model_validate(make_manifest(dialogue_engine="h3_native", scenes=scenes))


def test_tts_manifest_still_requires_four_scenes() -> None:
    """Backward compatibility: the tts route keeps its historical 4-scene
    floor with the same engine-specific message shape."""
    scenes = [
        make_scene(scene_id=1, duration_sec=5.0),
        make_scene(scene_id=2, duration_sec=5.0),
        make_scene(scene_id=3, duration_sec=5.0),
    ]
    with pytest.raises(
        ValidationError, match=r"dialogue_engine='tts' requires at least 4 scenes, got 3"
    ):
        ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_scene_h3_model_defaults_to_auto_and_roundtrips() -> None:
    """Old manifests (no h3_model key) load with 'auto'; an explicit preset
    survives a JSON roundtrip; an unknown preset is rejected."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.scenes[0].h3_model == "auto"

    data = make_manifest()
    data["scenes"][0]["h3_model"] = "prism"
    pinned = ProjectManifest.model_validate(data)
    assert pinned.scenes[0].h3_model == "prism"
    roundtripped = ProjectManifest.model_validate(
        json.loads(pinned.model_dump_json())
    )
    assert roundtripped.scenes[0].h3_model == "prism"

    data["scenes"][0]["h3_model"] = "flux"
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)
