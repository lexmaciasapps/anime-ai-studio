"""Colossal-scale realism fixes from the ``projects/levi_vs_beast_v4`` audit.

The wide shots of the Beast Titan (``scene_05``, ``scene_09``) came out at
HUMAN scale (~1.70 m, loincloth/shorts, knee-high grass) instead of a
17-meter colossus, and Auto-QA approved them because it never audited
scale. These tests pin the structural fix for ANY giant/titan/kaiju:

1. ``gemini_director.GEMINI_SYSTEM_PROMPT`` and
   ``prompts.DIRECTOR_SYSTEM_PROMPT`` carry a
   ``# COLOSSAL SCALE REALISM (GIANTS / TITANS / KAIJU)`` section: image
   models do NOT understand numeric measurements ("17-meter" alone only
   produces human scale), so every medium/wide giant shot must carry the
   extreme worm's-eye low angle, at least two miniature scale anchors,
   colossal unclothed proportions (when the canon is a bare titan) and
   ZERO micro-vegetation next to the body.
2. ``vision`` grows the 5th objective Auto-QA defect ``broken_scale``
   (:func:`vision.scene_is_colossal` decides mechanically whether the
   manifest casts a colossal subject; the exemption suppresses the false
   positive on normal humans and pure face close-ups).
3. ``comfy`` reinforces the ``broken_scale`` retry AND — the Actor-First
   bug — ``qa_retry_keyframes`` never reached ``_render_one_image``'s
   ``elif scene.character_refs:`` branch before (``qa_note`` only rode the
   v2v pure-translation prompt), so non-v2v retries silently lost the
   reinforcement. The branch now concatenates ``qa_note`` onto the prompt.

Everything is mocked (httpx MockTransport): no GPU, no real network and no
workflow side effects beyond the real ``workflows/qwen_edit_api.json``
shape.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage

from studio import comfy, vision
from studio.config import Settings
from studio.gemini_director import GEMINI_SYSTEM_PROMPT
from studio.prompts import DIRECTOR_SYSTEM_PROMPT
from studio.schemas import ProjectManifest, Scene

BEAST_TITAN_PROFILE = (
    "towering 17-meter humanoid giant, gaunt pale human-like face, "
    "shaggy dark brown fur, impossibly long lanky furry arms"
)


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def _jpg_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (20, 140, 20)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _settings() -> Settings:
    return Settings(_env_file=None, comfyui_url="http://127.0.0.1:8188")


def _scene(**overrides: Any) -> Scene:
    base: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 2.0,
        "image_prompt": "Photorealistic 35mm live-action frame, dark fantasy film still",
        "motion_prompt": "slow push-in",
        "camera_movement": "static",
        "sfx_cue": "wind",
        "character_refs": [],
    }
    base.update(overrides)
    return Scene(**base)


def _titan_scene(**overrides: Any) -> Scene:
    base: dict[str, Any] = {
        "image_prompt": (
            "Photorealistic 35mm wide shot of the towering 17-meter humanoid "
            "giant looming over a ruined city, dark crimson blood mist"
        ),
        "shot_type": "wide",
        "character_refs": ["beast_titan"],
    }
    base.update(overrides)
    return _scene(**base)


def _manifest(scenes: list[dict[str, Any]], **overrides: Any) -> ProjectManifest:
    # ProjectManifest requires >= 4 scenes and target_duration_sec >= 15.
    def _filler(offset: int) -> dict[str, Any]:
        return {
            "scene_id": len(scenes) + 1 + offset,
            "duration_sec": 4.0,
            "narration_text": "",
            "image_prompt": "Photorealistic 35mm frame, dark fantasy",
            "motion_prompt": "slow push-in over the composition",
            "camera_movement": "static",
            "sfx_cue": "wind",
            "character_refs": [],
            "image_status": "rendered",
            "seed": 100 + offset,
        }

    scenes = [*scenes, *(_filler(i) for i in range(4 - len(scenes)))]
    base: dict[str, Any] = {
        "project_id": "colossal_stub",
        "title": "Colossal scale stub episode",
        "target_duration_sec": sum(scene["duration_sec"] for scene in scenes),
        "hook_text_overlay": "The ground shakes",
        "caption": "Colossal scale unit test reel.",
        "hashtags": ["darkfantasy", "aigc", "animeedit", "cinematic"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Lo harías?",
        "characters": ["Beast Titan"],
        "character_profiles": {"beast_titan": BEAST_TITAN_PROFILE},
        "scenes": scenes,
    }
    base.update(overrides)
    return ProjectManifest.model_validate(base)


def _comfy_mock(*, view_content: bytes) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view (same shape as the
    suite-wide ComfyUI mock): records every workflow submitted to /prompt."""
    state: dict[str, Any] = {"uploads": 0, "prompts": 0, "workflows": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"] += 1
            return httpx.Response(
                200,
                json={
                    "name": f"upload_{state['uploads']}.png",
                    "subfolder": "",
                    "type": "input",
                },
            )
        if path == "/prompt":
            state["prompts"] += 1
            state["workflows"].append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": f"pid-{state['prompts']}"})
        if path.startswith("/history/"):
            prompt_id = path.rsplit("/", 1)[-1]
            return httpx.Response(
                200,
                json={
                    prompt_id: {
                        "outputs": {
                            "195": {
                                "images": [
                                    {
                                        "filename": "result.bin",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        if path == "/view":
            return httpx.Response(200, content=view_content)
        return httpx.Response(404, json={"error": f"unexpected {path}"})

    return httpx.Client(transport=httpx.MockTransport(handler)), state


def _normalized(prompt: str) -> str:
    """Whitespace-normalized prompt: pins survive section reflowing."""
    return " ".join(prompt.split())


# ---------------------------------------------------------------------------
# 1. Director prompts: COLOSSAL SCALE REALISM section
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prompt_source", "prompt_name"),
    [(GEMINI_SYSTEM_PROMPT, "GEMINI_SYSTEM_PROMPT"), (DIRECTOR_SYSTEM_PROMPT, "DIRECTOR_SYSTEM_PROMPT")],
)
def test_director_prompts_pin_colossal_scale_realism(
    prompt_source: str, prompt_name: str
) -> None:
    """levi_vs_beast_v4: the Beast Titan wide shots rendered at HUMAN scale
    (~1.70 m, loincloth, knee-high grass) because image models do NOT
    understand numeric measurements — a bare "17-meter" is ignored. Both
    Director prompts must carry the four mandatory scale ingredients for
    every medium/wide shot of a giant/titan/kaiju."""
    prompt = _normalized(prompt_source)
    assert "# COLOSSAL SCALE REALISM (GIANTS / TITANS / KAIJU)" in prompt
    # The core insight: numbers alone produce human scale.
    assert "do NOT understand numeric measurements" in prompt
    # Ingredient 1: extreme worm's-eye low angle (never eye-level).
    assert (
        "extreme worm's-eye low-angle shot looking steeply upward from "
        "ground level" in prompt
    )
    # Ingredient 2: miniature scale anchors (at least two concrete ones).
    assert (
        "tiny miniature pine trees and distant treetops reaching only to "
        "its ankles" in prompt
    )
    assert "tiny birds scattering past its colossal shoulders" in prompt
    assert (
        "low mist and thick atmospheric haze wrapping around its massive "
        "waist and legs" in prompt
    )
    # Ingredient 3: colossal proportions, no human clothing on bare titans.
    assert (
        "proportionally small head set into colossal hunched "
        "fur-covered shoulders, massive bare muscular barrel torso, "
        "impossibly long lanky furry arms reaching down toward the knees, "
        "completely unclothed giant anatomy" in prompt
    )
    assert "loincloth" in prompt.lower()
    # Ingredient 4: zero micro-vegetation next to the body.
    assert '"grassy plain"' in prompt
    assert '"blades of grass"' in prompt
    assert '"pebbles"' in prompt
    assert '"cracked mud"' in prompt
    assert (
        "vast distant plain far below, tiny forest canopy at the bottom "
        "edge, towering mountain-sized dust plumes" in prompt
    )


# ---------------------------------------------------------------------------
# 2. vision.scene_is_colossal: mechanical colossal-subject detection
# ---------------------------------------------------------------------------


def test_scene_is_colossal_detects_titan_markers() -> None:
    """A wide shot whose image_prompt OR any referenced character_profiles
    entry carries a colossal marker (titan/giant/colossal/kaiju/17-meter/
    monstrous giant) is a colossal-subject scene. Cinema v7: the bare
    ``towering`` marker is gone (it described ENVIRONMENT scale on human
    shots) and an EMPTY ``character_refs`` list (environment plate) is
    never colossal — the signal is about the CAST, never the scenery."""
    # Marker in the image_prompt itself.
    assert vision.scene_is_colossal(_titan_scene()) is True
    # Marker ONLY in the referenced character_profiles entry.
    plain = _scene(
        image_prompt="Photorealistic 35mm wide shot of a massive furred creature in the mist",
        shot_type="wide",
        character_refs=["beast_titan"],
    )
    assert vision.scene_is_colossal(plain, {"beast_titan": BEAST_TITAN_PROFILE}) is True
    # No profiles and no prompt marker: not colossal.
    assert vision.scene_is_colossal(plain) is False


def test_scene_is_colossal_skips_face_portrait_and_macro_detail() -> None:
    """A pure face close-up or macro detail has no full-body scale to judge:
    even with colossal markers everywhere, broken_scale does not apply."""
    closeup = _titan_scene(shot_type="face_portrait")
    assert vision.scene_is_colossal(closeup, {"beast_titan": BEAST_TITAN_PROFILE}) is False
    macro = _titan_scene(shot_type="macro_detail")
    assert vision.scene_is_colossal(macro, {"beast_titan": BEAST_TITAN_PROFILE}) is False


def test_scene_is_colossal_false_for_normal_human() -> None:
    """A normal human shot (Levi) never triggers the colossal path: the
    broken_scale exemption must stay OFF for ordinary cast characters."""
    levi = _scene(
        image_prompt=(
            "Photorealistic 35mm medium shot of a pale slim man with an "
            "undercut, stern eyes, green hooded cloak"
        ),
        shot_type="medium",
        character_refs=["levi_ackerman"],
    )
    assert (
        vision.scene_is_colossal(
            levi, {"levi_ackerman": "pale slim man, black undercut, red eyes"}
        )
        is False
    )


def test_scene_is_colossal_explicit_small_height_cancels_marker() -> None:
    """Mahoraga leak: the profile declares a 3.2-meter shikigami — colossal
    next to humans, but tiny against an urban skyline. An explicit height
    below 10 m cancels the colossal marker, so the >15 m broken_scale audit
    (and its 17-meter/trees recipe) never fires on it, even though the text
    carries the word 'Colossal'."""
    scene = _scene(
        image_prompt="Photorealistic 35mm medium shot in a narrow Tokyo alley",
        shot_type="medium",
        character_refs=["mahoraga"],
    )
    assert (
        vision.scene_is_colossal(
            scene,
            {
                "mahoraga": (
                    "Colossal 3.2-meter shikigami, white hair, six arms, "
                    "towering over the street"
                )
            },
        )
        is False
    )


def test_scene_is_colossal_marker_without_small_height_still_fires() -> None:
    """Regression pin: no declared height (or >= 10 m) keeps the marker
    logic — '17-meter titan' and a bare 'colossal titan' are colossal."""
    scene = _scene(
        image_prompt="Photorealistic 35mm wide shot in the mist",
        shot_type="wide",
        character_refs=["titan"],
    )
    assert vision.scene_is_colossal(scene, {"titan": "a 17-meter titan"}) is True
    assert vision.scene_is_colossal(scene, {"titan": "colossal titan"}) is True


def test_audit_defects_vocabulary_includes_broken_scale() -> None:
    """broken_scale is the 5th objective Auto-QA defect and AUDIT_PROMPT
    documents it inside the allowed-defect list."""
    assert "broken_scale" in vision.AUDIT_DEFECTS
    assert "broken_scale" in vision.AUDIT_PROMPT


def test_audit_scene_context_flags_colossal_subject() -> None:
    """The per-frame brief tells the inspector that a colossal scene must
    read as a >15 m giant with worm's-eye perspective and tiny scale
    anchors — and that a 1.70 m lookalike in normal grass or human
    clothing is broken_scale. Normal scenes keep the brief unchanged."""
    titan = _titan_scene()
    context = vision._audit_scene_context(
        titan, ("faceless",), {"beast_titan": BEAST_TITAN_PROFILE}
    )
    assert "broken_scale" in context
    assert "colossal" in context.lower()
    # Backward compatible: the 2-argument call still works.
    assert "broken_scale" in vision._audit_scene_context(titan, ("faceless",))
    # A normal human scene never mentions broken_scale.
    levi = _scene(
        image_prompt="Photorealistic 35mm medium shot of a pale slim man, green cloak",
        shot_type="medium",
        character_refs=["levi_ackerman"],
    )
    assert "broken_scale" not in vision._audit_scene_context(
        levi, ("faceless",), {"levi_ackerman": "pale slim man, red eyes"}
    )


# ---------------------------------------------------------------------------
# 3. _apply_audit_exemptions: broken_scale false-positive suppression
# ---------------------------------------------------------------------------

_BROKEN_SCALE_VERDICT = {
    "pass": False,
    "defect": "broken_scale",
    "reason": "the giant stands at human height in knee-high grass",
}


def test_audit_exemptions_keep_broken_scale_on_colossal_scene() -> None:
    """A broken_scale verdict on a REAL colossal scene is a true positive:
    it survives untouched (the retry must fire)."""
    titan = _titan_scene()
    verdict = vision._apply_audit_exemptions(
        dict(_BROKEN_SCALE_VERDICT),
        titan,
        ("faceless",),
        {"beast_titan": BEAST_TITAN_PROFILE},
    )
    assert verdict["pass"] is False
    assert verdict["defect"] == "broken_scale"


def test_audit_exemptions_suppress_broken_scale_on_normal_scene() -> None:
    """A normal human shot (Levi/Zeke) or a pure face_portrait can never
    carry broken_scale: the false positive is suppressed exactly like the
    doll-eyes exemption on faceless shots."""
    levi = _scene(
        image_prompt="Photorealistic 35mm medium shot of a pale slim man, green cloak",
        shot_type="medium",
        character_refs=["levi_ackerman"],
    )
    verdict = vision._apply_audit_exemptions(
        dict(_BROKEN_SCALE_VERDICT),
        levi,
        ("faceless",),
        {"levi_ackerman": "pale slim man, black undercut, red eyes"},
    )
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"
    assert "suppressed" in verdict["reason"]
    # A giant face_portrait: no full-body scale to judge either.
    closeup = _titan_scene(shot_type="face_portrait")
    verdict = vision._apply_audit_exemptions(
        dict(_BROKEN_SCALE_VERDICT),
        closeup,
        ("faceless",),
        {"beast_titan": BEAST_TITAN_PROFILE},
    )
    assert verdict["pass"] is True
    assert verdict["defect"] == "none"


# ---------------------------------------------------------------------------
# 4. comfy: broken_scale reinforcement reaches the Actor-First prompt
# ---------------------------------------------------------------------------


def test_qa_retry_actor_first_injects_broken_scale_reinforcement(
    tmp_path: Path,
) -> None:
    """levi_vs_beast_v4 root cause #2: in Actor-First projects
    (v2v_mode=False) qa_retry_keyframes routed the reinforcement through
    qa_note, but _render_one_image's ``elif scene.character_refs:`` branch
    never applied it (only the v2v pure-translation prompt consumed
    qa_note) — the retry re-rendered with the ORIGINAL prompt. The branch
    now concatenates qa_note onto the Qwen Edit prompt, and the manifest's
    image_prompt stays untouched."""
    project = tmp_path / "proj"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir(parents=True)
    (project / "00_refs" / "beast_titan.jpg").write_bytes(_jpg_bytes())
    manifest = _manifest(
        [
            {
                "scene_id": 1,
                "duration_sec": 4.0,
                "narration_text": "",
                "image_prompt": (
                    "Photorealistic 35mm wide shot of a massive furred "
                    "humanoid creature over a ruined city"
                ),
                "motion_prompt": "slow tilt up",
                "camera_movement": "tilt_up",
                "sfx_cue": "booming footsteps",
                "character_refs": ["beast_titan"],
                "image_status": "rendered",
                "seed": 777,
            }
        ]
    )
    assert manifest.v2v_mode is False  # Actor-First route
    original_prompt = manifest.scenes[0].image_prompt

    client, state = _comfy_mock(view_content=_png_bytes())
    results = comfy.qa_retry_keyframes(
        project,
        manifest,
        audit_results=[
            {
                "scene_id": 1,
                "pass": False,
                "defect": "broken_scale",
                "reason": "human-scale titan in knee-high grass",
            }
        ],
        settings=_settings(),
        client=client,
    )

    assert [result.status for result in results] == ["rendered"]
    assert state["prompts"] == 1
    workflow = state["workflows"][0]
    positive, _ = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    # The original scene prompt is the base ...
    assert original_prompt in text
    # ... and the broken_scale reinforcement rides on top of it.
    assert (
        "extreme worm's-eye low-angle shot looking steeply upward" in text
    )
    assert (
        "towering massive scale dwarfing nearby architectural and "
        "environmental anchors for clear relative size" in text
    )
    assert "strong atmospheric depth" in text
    # Scenario-agnostic: no hardcoded Attack-on-Titan recipe (17-meter,
    # trees) — urban shots have no trees to anchor against.
    assert "17-meter" not in text
    assert "trees" not in text
    # image_prompt is NEVER mutated (the reinforcement is prompt-local).
    assert manifest.scenes[0].image_prompt == original_prompt


def test_broken_scale_reinforcement_is_scenario_agnostic() -> None:
    """The broken_scale retry reinforcement must not hardcode the
    Attack-on-Titan recipe: a 3.2-meter shikigami in Shibuya once got a
    '17-meter silhouette with tiny miniature trees' prompt and rendered as
    a giant over Tokyo. The fix is environment-relative scale, valid for
    urban and natural scenes alike."""
    reinforcement = comfy._QA_DEFECT_REINFORCEMENTS["broken_scale"]
    assert "17-meter" not in reinforcement
    assert "trees" not in reinforcement
    assert (
        "towering massive scale dwarfing nearby architectural and "
        "environmental anchors for clear relative size" in reinforcement
    )


def test_render_images_landscape_injects_reel_latent_and_fidelity_anchor(
    tmp_path: Path,
) -> None:
    """adult_gon_vs_meruem v2 fixes 1+2: a 16:9 reel must NEVER leak vertical
    geometry through the Qwen Edit character route — the workflow gets an
    EmptySD3LatentImage at the landscape reel size (1280x720) wired into the
    KSampler, and the sent prompt LEADS with the cast-fidelity anchor (the
    reference photos are the only identity truth) without mutating
    scene.image_prompt."""
    project = tmp_path / "proj"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir(parents=True)
    (project / "00_refs" / "meruem_real.png").write_bytes(_png_bytes())
    manifest = _manifest(
        [
            {
                "scene_id": 1,
                "duration_sec": 4.0,
                "narration_text": "",
                "image_prompt": (
                    "Photorealistic 35mm medium shot of the ant king throne "
                    "room, rain falling through the broken ceiling"
                ),
                "motion_prompt": "slow push-in",
                "camera_movement": "push_in",
                "sfx_cue": "low drone",
                "character_refs": ["meruem"],
                "image_status": "pending",
                "seed": 4242,
            }
        ],
        aspect_ratio="16:9",
    )
    original_prompt = manifest.scenes[0].image_prompt
    client, state = _comfy_mock(view_content=_png_bytes())
    results = comfy.render_images(
        project, manifest, settings=_settings(), client=client, scene=1
    )
    by_id = {result.scene_id: result.status for result in results}
    assert by_id[1] == "rendered"
    workflow = state["workflows"][0]
    # Fix 1: the latent is pinned to the landscape reel geometry.
    latent_ids = comfy.find_nodes_by_class(workflow, "EmptySD3LatentImage")
    assert len(latent_ids) == 1
    assert workflow[latent_ids[0]]["inputs"] == {
        "width": 1280,
        "height": 720,
        "batch_size": 1,
    }
    ksamplers = comfy.find_nodes_by_class(workflow, "KSampler")
    assert ksamplers
    for ks in ksamplers:
        assert workflow[ks]["inputs"]["latent_image"] == [latent_ids[0], 0]
    # Fix 2: the prompt leads with the fidelity anchor ...
    positive, _negative = comfy.qwen_text_encode_nodes(workflow)
    text = workflow[positive]["inputs"]["prompt"]
    assert text.startswith("Use picture 1's exact face, apparent age, skin color")
    # ... and the scene prompt is never mutated.
    assert manifest.scenes[0].image_prompt == original_prompt
    assert original_prompt in text