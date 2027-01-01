"""Character-fidelity automation suite (levi_vs_beast_v1 failure chain).

The real run exposed three compounding defects:

1. Gemini wrote ``"Picture 3"`` using the GLOBAL cast index while the
   renderer uploads ONLY the scene's ``character_refs`` as picture 1..N —
   Qwen Edit received one unrelated image and hallucinated gorillas.
2. Actor-First mode skipped the official web-reference fetch, so casting
   fell back to Z-Image-Turbo text sheets invented from wiki memory (the
   Beast Titan came out as a common gorilla).
3. Nothing ever validated the manifest profile sheets against the official
   references that DO exist on disk.

These tests pin the fixes: ``_reindex_picture_refs`` (single-pass global ->
scene-local remap applied in ``plan_to_manifest``), the system/trailer prompt
rules, ``vision.reconcile_character_profiles`` (one VLM load, fail-open), and
the ``ensure -> reconcile -> cast`` ordering with web refs ON by default.
Everything is mocked: no GPU, no network, no model downloads.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image
from typer.testing import CliRunner

from studio import cli, comfy, gemini_director, mcp_server, refs, vision, vram
from studio.config import Settings
from studio.gemini_director import (
    GEMINI_SYSTEM_PROMPT,
    GeminiVideoPlan,
    plan_to_manifest,
)
from studio.prompts import TRAILER_STYLE_RULES
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------

#: The levi_vs_beast global cast: Gemini indexed pictures against THIS list.
GLOBAL_CHARS = ["Levi Ackerman", "Zeke Yeager", "Beast Titan"]

_PNG = b"\x89PNG\r\n\x1a\n"


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def _manifest_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "project_id": "fidelity_ep",
        "title": "Fidelity Episode",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "hook",
        "caption": "Character-fidelity unit-test reel.",
        "hashtags": ["fidelity", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "voice_instruct": "raspy narrator",
        "characters": [],
        "character_profiles": {},
        "scenes": [
            {
                "scene_id": scene_id,
                "duration_sec": 4.0,
                "narration_text": f"line {scene_id}",
                "image_prompt": f"gritty 35mm live-action frame of scene {scene_id}",
                "motion_prompt": "slow push in",
                "camera_movement": "static",
                "sfx_cue": "wind",
            }
            for scene_id in range(1, 5)
        ],
    }
    base.update(overrides)
    return base


def _write_project(tmp_path: Path, data: dict[str, Any], *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project_dir


def _load_manifest(project_dir: Path) -> ProjectManifest:
    return ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def _make_comfy_mock(*, view_content: bytes) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view (test_block2 pattern)."""
    state: dict[str, Any] = {"uploads": 0, "prompts": 0, "workflows": []}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            state["uploads"] += 1
            return httpx.Response(
                200,
                json={"name": f"upload_{state['uploads']}.png", "subfolder": "", "type": "input"},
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
                                    {"filename": "result.bin", "subfolder": "", "type": "output"}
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


# ---------------------------------------------------------------------------
# 1. _reindex_picture_refs — global -> scene-local "Picture N" remap
# ---------------------------------------------------------------------------


def test_reindex_maps_global_picture_index_to_scene_local_one() -> None:
    """Scene has ONE ref (Beast Titan = global Picture 3): the prompt's
    "Picture 3" must become "Picture 1" — the renderer uploads ONLY the
    scene's refs (the gorilla-hallucination root cause)."""
    assert hasattr(gemini_director, "_reindex_picture_refs")
    out = gemini_director._reindex_picture_refs(
        "Picture 3 roars above the rooftops",
        GLOBAL_CHARS,
        ["Beast Titan"],
    )
    assert out == "Picture 1 roars above the rooftops"


def test_reindex_leaves_unresolvable_references_unchanged() -> None:
    """An out-of-range "Picture 9" cannot be mapped: it stays untouched
    (never silently dropped or renumbered)."""
    out = gemini_director._reindex_picture_refs(
        "Picture 3 roars, Picture 9 is a typo",
        GLOBAL_CHARS,
        ["Beast Titan"],
    )
    assert out == "Picture 1 roars, Picture 9 is a typo"


def test_reindex_two_ref_scene_maps_to_local_order() -> None:
    """Global ["Levi","Zeke","Beast"], scene ["Zeke","Beast"]: Picture 2 -> 1,
    Picture 3 -> 2 (scene-local order, not the global one)."""
    out = gemini_director._reindex_picture_refs(
        "Picture 2 strikes, Picture 3 blocks",
        GLOBAL_CHARS,
        ["Zeke Yeager", "Beast Titan"],
    )
    assert out == "Picture 1 strikes, Picture 2 blocks"


def test_reindex_leaves_in_range_mentions_untouched() -> None:
    """Scene ["Levi","Zeke"] against global ["Zeke","Levi"]: mentions Picture 1
    and Picture 2 are BOTH within the scene-local range (<= 2 refs), so the
    prompt is already scene-local and stays untouched — remapping a correct
    prompt (Zeke global 1 -> local 2) would corrupt it. The remap only fires
    when a mention exceeds the scene-local range."""
    out = gemini_director._reindex_picture_refs(
        "Picture 1 attacks, Picture 2 defends",
        ["Zeke Yeager", "Levi Ackerman"],
        ["Levi Ackerman", "Zeke Yeager"],
    )
    assert out == "Picture 1 attacks, Picture 2 defends"


def test_reindex_matches_case_insensitively_and_normalizes_output() -> None:
    out = gemini_director._reindex_picture_refs(
        "picture 3 and PICTURE 2 both appear",
        GLOBAL_CHARS,
        ["Beast Titan", "Zeke Yeager"],
    )
    # local: 1 = Beast Titan (global 3), 2 = Zeke (global 2)
    assert out == "Picture 1 and Picture 2 both appear"


def test_reindex_matches_slugified_scene_refs() -> None:
    """Scene refs may arrive already slugified (["zeke_yeager"]): matching
    normalizes BOTH sides with slugify_name."""
    out = gemini_director._reindex_picture_refs(
        "Picture 2 lunges",
        GLOBAL_CHARS,
        ["zeke_yeager"],
    )
    assert out == "Picture 1 lunges"


def test_reindex_is_identity_without_scene_refs_or_when_already_local() -> None:
    prompt = "Picture 1 stands alone"
    assert gemini_director._reindex_picture_refs(prompt, GLOBAL_CHARS, []) == prompt
    assert gemini_director._reindex_picture_refs("", GLOBAL_CHARS, ["Beast Titan"]) == ""
    # Full coverage in the same order -> nothing changes.
    assert (
        gemini_director._reindex_picture_refs(
            prompt, GLOBAL_CHARS, ["Levi Ackerman", "Zeke Yeager", "Beast Titan"]
        )
        == prompt
    )


# ---------------------------------------------------------------------------
# 2. plan_to_manifest applies the reindex + prompt rules
# ---------------------------------------------------------------------------


def _fidelity_plan_dict() -> dict[str, Any]:
    scenes: list[dict[str, Any]] = []
    for index in range(1, 9):
        scene: dict[str, Any] = {
            "start_sec": 60.0 + (index - 1) * 3.0,
            "end_sec": 60.0 + index * 3.0,
            "best_frame_sec": 60.0 + (index - 1) * 3.0 + 1.5,
            "character_refs": [],
            "visual_hint": "",
            "narration_text": "",
            "subtitle_text": None,
            "voice_instruct": None,
            "image_prompt": "empty rooftop at dusk, 35mm",
            "motion_prompt": "slow push-in, floating dust",
            "camera_movement": "push_in",
            "sfx_cue": "wind, distant debris",
        }
        if index == 1:
            # Gemini used the GLOBAL cast index: Levi is character #2 of
            # ["Eren Yeager", "Levi Ackerman", "Beast Titan"] but the ONLY
            # ref in this scene (scene-local picture 1).
            scene["character_refs"] = ["Levi Ackerman"]
            scene["image_prompt"] = "Picture 2 narrows her eyes over the ruins, 35mm"
            scene["end_image_prompt"] = "Picture 2 lunges forward, blur of motion"
        elif index == 2:
            # Two refs already in global order: scene-local == global, stays.
            scene["character_refs"] = ["Eren Yeager", "Levi Ackerman"]
            scene["image_prompt"] = "Picture 1 swings, Picture 2 lands the hit"
            scene["end_image_prompt"] = ""
        scenes.append(scene)
    return {
        "anime_series": "Attack on Titan",
        "section_start": "01:00",
        "section_end": "02:20",
        "project_id": "fidelity_ep",
        "title": "Fidelity Episode",
        "hook_text_overlay": "hook",
        "caption": "caption",
        "hashtags": ["aot", "attack_on_titan", "anime"],
        "music_mood": "dark orchestral",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "question?",
        "voice_instruct": "raspy narrator",
        "characters": ["Eren Yeager", "Levi Ackerman", "Beast Titan"],
        "character_profiles": [
            {
                "name": name,
                "gender": "male",
                "age_appearance": "young man",
                "profile": f"casting sheet for {name}",
            }
            for name in ("Eren Yeager", "Levi Ackerman", "Beast Titan")
        ],
        "scenes": scenes,
    }


def _fidelity_segments() -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "duration_sec": 3.0,
            "source_clip_path": f"00_source/seg_{index - 1:02d}.mp4",
            "source_frame_path": f"00_source/frame_{index - 1:02d}.png",
            "transcript_hint": "",
        }
        for index in range(1, 9)
    ]


def test_plan_to_manifest_reindexes_global_picture_refs_to_scene_local() -> None:
    """The stamped manifest must never carry a global-index "Picture N":
    scene 1's only ref (Levi, global Picture 2) becomes scene-local
    Picture 1 in BOTH image_prompt and end_image_prompt."""
    plan = GeminiVideoPlan.model_validate(_fidelity_plan_dict())
    manifest = plan_to_manifest(
        plan,
        _fidelity_segments(),
        project_slug="fidelity_ep",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="en",
        source_video_path="00_source/source.mp4",
    )
    first, second = manifest.scenes[0], manifest.scenes[1]
    assert "Picture 1 narrows" in first.image_prompt
    assert "Picture 2" not in first.image_prompt
    assert first.end_image_prompt == "Picture 1 lunges forward, blur of motion"
    assert first.character_refs == ["levi_ackerman"]
    # Scene 2's refs are already in scene-local order: untouched.
    assert "Picture 1 swings, Picture 2 lands" in second.image_prompt
    assert second.character_refs == ["eren_yeager", "levi_ackerman"]


def test_system_prompt_pins_local_indices_scale_and_literal_rules() -> None:
    """The Director prompt must forbid the three levi_vs_beast failure
    patterns: global-index pictures, human+titan shared shots, and literal
    metaphors ("spinning disc", "vortex ring", "blades wrapped around arm")."""
    lowered = GEMINI_SYSTEM_PROMPT.lower()
    assert "picture numbers are local" in lowered
    assert "never the global cast index" in lowered
    assert "shot/counter-shot" in lowered
    assert "one character per scene" in lowered
    assert "spinning disc" in lowered
    assert "vortex ring" in lowered


def test_trailer_rules_suggest_real_grade_black_lead_and_end_images() -> None:
    """Trailer mode must steer toward a REAL grade decision, one coherent
    atmosphere, a climax black-lead breath and Auto-FLF2V end images —
    the levi run shipped grade_preset=none, empty atmosphere, no end frames."""
    lowered = TRAILER_STYLE_RULES.lower()
    assert "amber_epic" in lowered
    assert "cold_noir" in lowered
    assert "black_lead_sec: 0.8" in lowered
    assert "end_image_prompt" in lowered


# ---------------------------------------------------------------------------
# 3. vision.reconcile_character_profiles — VLM audit against official refs
# ---------------------------------------------------------------------------


def _vlm_json(
    *,
    discrepancy: bool,
    traits: str = "pale slim man, black undercut, red eyes",
    corrected: str = "",
    gender: str = "male",
) -> str:
    return json.dumps(
        {
            "apparent_gender": gender,
            "visual_traits": traits,
            "discrepancy": discrepancy,
            "corrected_profile": corrected,
        }
    )


def test_reconcile_skips_vlm_when_vision_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "stern man with black undercut"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_load_vlm must not run with vision disabled")

    monkeypatch.setattr(vision, "_load_vlm", _boom)
    assert hasattr(vision, "reconcile_character_profiles")
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_enabled=False, vision_device="cpu")
    )
    assert report == {}


def test_reconcile_noop_without_refs_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "stern man"},
        ),
    )
    manifest = _load_manifest(project)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("_load_vlm must not run without references")

    monkeypatch.setattr(vision, "_load_vlm", _boom)
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert report == {}


def test_reconcile_rewrites_profile_on_discrepancy_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reference that contradicts the profile sheet (the wiki-memory
    "gorilla" sheet) rewrites the profile in place, persists the manifest
    exactly once, and shows the VLM the WRONG sheet it had to correct.
    mahoraga_casting fix: this legacy overwrite now needs the EXPLICIT
    ``rewrite_profiles=True`` — the advisory default keeps a non-empty
    sheet (pinned by test_reconcile_advisory_default...)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "gorilla-like brute, dark fur"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    (project / "00_refs" / "levi_ackerman_1.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    responses = [
        _vlm_json(
            discrepancy=True,
            traits="pale slim man, black undercut, red eyes",
            corrected="pale slim man, black undercut, red eyes, Survey Corps jacket",
        ),
        _vlm_json(discrepancy=False, traits="same man, frontal view"),
    ]
    prompts: list[str] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        prompts.append(prompt)
        return responses[len(prompts) - 1]

    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy,
        "persist_manifest",
        lambda project_dir, manifest: persisted.append(project_dir),
    )
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu"),
        rewrite_profiles=True,
    )
    assert manifest.character_profiles["levi_ackerman"] == (
        "pale slim man, black undercut, red eyes, Survey Corps jacket"
    )
    assert persisted == [project]
    assert "gorilla-like brute" in prompts[0]
    entry = report["levi_ackerman"]
    assert entry["discrepancy"] == "true"
    assert entry["original_profile"] == "gorilla-like brute, dark fur"
    assert entry["corrected_profile"] == manifest.character_profiles["levi_ackerman"]


def test_reconcile_keeps_profile_when_references_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(
        vision,
        "_generate_for_images",
        lambda model, processor, paths, prompt, *, max_new_tokens=256: _vlm_json(
            discrepancy=False
        ),
    )
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy, "persist_manifest", lambda project_dir, manifest: persisted.append(project_dir)
    )
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert manifest.character_profiles["levi_ackerman"] == "pale slim man, black undercut"
    assert persisted == []  # nothing changed -> no persist
    assert report["levi_ackerman"]["discrepancy"] == "false"
    assert report["levi_ackerman"]["parse_error"] == "false"


def test_reconcile_fails_open_on_unparseable_vlm_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parser hiccup never rewrites a profile and never raises: the
    character is reported as matching (fail-open, same discipline as
    validate_character_ref)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(
        vision,
        "_generate_for_images",
        lambda model, processor, paths, prompt, *, max_new_tokens=256: "I am not JSON",
    )
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy, "persist_manifest", lambda project_dir, manifest: persisted.append(project_dir)
    )
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert manifest.character_profiles["levi_ackerman"] == "pale slim man"
    assert persisted == []
    assert report["levi_ackerman"]["discrepancy"] == "false"
    # adult_gon_vs_meruem v2 fix 4a: the parse failure is now VISIBLE —
    # fail-open still holds (nothing rewritten), but the report flags it so
    # the CLI can surface it instead of passing silently as OK.
    assert report["levi_ackerman"]["parse_error"] == "true"


def test_reconcile_loads_the_vlm_once_for_every_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two characters x two references: ONE _load_vlm call, one VLM pass per
    reference in deterministic order (settei first, then numbered photos)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Zeke Yeager"],
            character_profiles={},
        ),
    )
    for name in ("levi_ackerman_settei.jpg", "levi_ackerman_1.jpg", "zeke_yeager_1.jpg", "zeke_yeager_2.jpg"):
        (project / "00_refs" / name).write_bytes(_PNG)
    manifest = _load_manifest(project)
    loads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        vision,
        "_load_vlm",
        lambda model, device: loads.append((model, device)) or (object(), object()),
    )
    gens: list[Path] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        gens.append(Path(paths[0]))
        return _vlm_json(discrepancy=False, traits="tall pale humanoid, pointed ears")

    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert len(loads) == 1
    assert [p.name for p in gens] == [
        "levi_ackerman_settei.jpg",
        "levi_ackerman_1.jpg",
        "zeke_yeager_1.jpg",
        "zeke_yeager_2.jpg",
    ]
    assert set(report) == {"levi_ackerman", "zeke_yeager"}


def test_reconcile_uses_the_512_token_cap_for_every_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """asta_yuno_vs_licht: the reconcile verdict is a strict-JSON payload
    that can carry a FULLY REWRITTEN profile sheet; the 120-token
    description cap truncated the JSON mid-object whenever
    ``discrepancy=true`` (the ``parse_error``). Every reconcile VLM pass —
    reference verdict AND web-candidate verdict — runs with
    ``RECONCILE_MAX_NEW_TOKENS`` (512), while ``describe_frames`` /
    ``audit_keyframes`` keep ``MAX_NEW_TOKENS`` (120)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    # Ref verdict: rejected (wrong ref) -> the web candidate is judged too,
    # so BOTH reconcile call sites run inside one reconcile.
    responses = [
        json.dumps(
            {"same_character": False, "visual_traits": "wiki logo",
             "discrepancy": False, "corrected_profile": ""}
        ),
        json.dumps(
            {"same_character": True, "quality_score": 5,
             "visual_traits": "slim soldier, black undercut",
             "discrepancy": True,
             "corrected_profile": "pale slim man, black undercut, Survey Corps jacket"}
        ),
    ]
    caps: list[int] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        caps.append(max_new_tokens)
        return responses[len(caps) - 1]

    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    cand = tmp_path / "cand.jpg"
    cand.write_bytes(_PNG)
    monkeypatch.setattr(refs, "search_web_ref_candidates", lambda name, **kw: [cand])
    monkeypatch.setattr(
        comfy, "persist_manifest", lambda project_dir, manifest: None
    )
    vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    # BOTH VLM passes (ref verdict + candidate verdict) ran at 512 tokens.
    assert caps == [vision.RECONCILE_MAX_NEW_TOKENS] * 2
    assert vision.RECONCILE_MAX_NEW_TOKENS == 512
    # The description passes keep their own cap.
    assert vision.MAX_NEW_TOKENS == 120


def test_reconcile_characters_filter_narrows_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``characters`` narrows the audit to the requested slugs (display
    names normalize to slugs): ``studio cast --character X`` and
    ``cast_episode(character=X)`` pass ``[X]`` so re-casting ONE character
    never re-audits the whole cast (one VLM load per reference of every
    character). An explicit empty list audits nobody."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Zeke Yeager"],
            character_profiles={},
        ),
    )
    for name in (
        "levi_ackerman_settei.jpg",
        "levi_ackerman_1.jpg",
        "zeke_yeager_1.jpg",
    ):
        (project / "00_refs" / name).write_bytes(_PNG)
    manifest = _load_manifest(project)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    gens: list[Path] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        gens.append(Path(paths[0]))
        return _vlm_json(discrepancy=False, traits="tall pale humanoid")

    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    report = vision.reconcile_character_profiles(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        # A display name normalizes to the slug: Zeke is never touched.
        characters=["levi ackerman"],
    )
    assert set(report) == {"levi_ackerman"}
    assert [p.name for p in gens] == [
        "levi_ackerman_settei.jpg",
        "levi_ackerman_1.jpg",
    ]
    # An explicit empty subset audits nobody (the caller asked for a
    # specific subset, and this one is empty).
    gens.clear()
    report = vision.reconcile_character_profiles(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        characters=[],
    )
    assert report == {}
    assert gens == []


def test_reconcile_performs_the_vram_handshake_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same VRAM discipline as audit_keyframes: on CUDA, Strata is unloaded
    and ComfyUI freed BEFORE the VLM loads, and the CUDA cache is released
    after."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "stern man"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    events: list[str] = []
    monkeypatch.setattr(vision, "unload_strata", lambda **kw: events.append("unload"))
    monkeypatch.setattr(vision, "free_comfyui", lambda **kw: events.append("free"))
    monkeypatch.setattr("torch.cuda.empty_cache", lambda: None)
    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(
        vision,
        "_generate_for_images",
        lambda model, processor, paths, prompt, *, max_new_tokens=256: events.append(
            "gen"
        )
        or _vlm_json(discrepancy=False),
    )
    vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cuda:0")
    )
    assert events[:2] == ["unload", "free"]
    assert "gen" in events


def test_reconcile_prompt_pins_identity_and_quality_keys() -> None:
    """The reconcile prompt carries the identity judge (same_character), the
    candidate quality gate (quality_score) and the character/series context
    so the VLM knows WHO it is auditing."""
    prompt = vision.RECONCILE_PROMPT
    assert "same_character" in prompt
    assert "quality_score" in prompt
    assert "{name}" in prompt
    assert "{series}" in prompt
    assert "{profile}" in prompt


def test_reconcile_rejects_wrong_reference_and_refetches_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """levi_vs_beast_v2: a Wiki logo/cosplay sheet was accepted as the
    character reference. The VLM now judges identity (same_character); a
    False verdict rejects the sheet, deletes it (never the *_real.png
    portrait) and re-fetches web candidates, keeping the best
    same-character one."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
    )
    refs_dir = project / "00_refs"
    (refs_dir / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    (refs_dir / "levi_ackerman_real.png").write_bytes(_PNG)  # portrait: never deleted
    manifest = _load_manifest(project)
    # VLM replies in order: (1) settei -> wrong character, (2) candidate A
    # -> same character, mediocre score, (3) candidate B -> same character,
    # best score AND a profile correction.
    responses = [
        json.dumps(
            {
                "same_character": False,
                "apparent_gender": "male",
                "visual_traits": "anime logo collage",
                "discrepancy": False,
                "corrected_profile": "",
            }
        ),
        json.dumps(
            {
                "same_character": True,
                "quality_score": 2,
                "apparent_gender": "male",
                "visual_traits": "blurry distant shot",
                "discrepancy": False,
                "corrected_profile": "",
            }
        ),
        json.dumps(
            {
                "same_character": True,
                "quality_score": 5,
                "apparent_gender": "male",
                "visual_traits": "slim soldier, black undercut",
                "discrepancy": True,
                "corrected_profile": "pale slim man, black undercut, Survey Corps jacket",
            }
        ),
    ]
    prompts: list[str] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        prompts.append(prompt)
        return responses[len(prompts) - 1]

    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    cand_a = tmp_path / "cand_a.jpg"
    cand_b = tmp_path / "cand_b.jpg"
    cand_a.write_bytes(_PNG)
    cand_b.write_bytes(_PNG)
    fetched: list[dict[str, Any]] = []

    def fake_candidates(
        name: str,
        *,
        context: str = "",
        max_candidates: int = 3,
        client: Any = None,
        dest_dir: Path,
    ) -> list[Path]:
        fetched.append({"name": name, "context": context, "dest_dir": dest_dir})
        return [cand_a, cand_b]

    monkeypatch.setattr(refs, "search_web_ref_candidates", fake_candidates)
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy,
        "persist_manifest",
        lambda project_dir, manifest: persisted.append(project_dir),
    )
    report = vision.reconcile_character_profiles(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        # force=True: the audit-fix default skips characters whose
        # *_real.png is already current; the identity-rejection path is
        # pinned here through the explicit re-audit entry point.
        force=True,
        # mahoraga_casting fix: the winning candidate carries a profile
        # correction — the legacy overwrite needs the explicit flag.
        rewrite_profiles=True,
    )
    # wrong sheet deleted; the cast portrait is never touched
    assert not (refs_dir / "levi_ackerman_settei.jpg").exists()
    assert (refs_dir / "levi_ackerman_real.png").is_file()
    # the best candidate (quality 5) was copied to <slug>.jpg
    assert (refs_dir / "levi_ackerman.jpg").is_file()
    # the winning candidate carried a correction -> profile refined + persisted
    assert manifest.character_profiles["levi_ackerman"] == (
        "pale slim man, black undercut, Survey Corps jacket"
    )
    assert persisted == [project]
    entry = report["levi_ackerman"]
    assert entry["rejected_wrong_ref"] == "true"
    assert entry["discrepancy"] == "true"
    assert entry["corrected_profile"] == manifest.character_profiles["levi_ackerman"]
    assert entry["observed_traits"] == "slim soldier, black undercut"
    # the prompt carried the character name and the series context
    assert "Levi Ackerman" in prompts[0]
    # context: no anime_series on the manifest -> title fallback
    assert fetched[0]["name"] == "Levi Ackerman"
    assert fetched[0]["context"] == "Fidelity Episode"


def test_reconcile_rejected_ref_leaves_no_reference_when_candidates_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All web candidates also fail the identity judge: 00_refs/ is left
    empty for the slug (a wrong sheet is worse than none) and the profile
    is untouched (nothing to persist)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    responses = [
        json.dumps({"same_character": False, "visual_traits": "wiki logo",
                    "discrepancy": False, "corrected_profile": ""}),
        json.dumps({"same_character": False, "quality_score": 1,
                    "visual_traits": "cosplay photo", "discrepancy": False,
                    "corrected_profile": ""}),
    ]
    calls: list[str] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        calls.append(prompt)
        return responses[len(calls) - 1]

    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    cand_x = tmp_path / "cand_x.jpg"
    cand_x.write_bytes(_PNG)
    monkeypatch.setattr(
        refs, "search_web_ref_candidates", lambda name, **kw: [cand_x]
    )
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy,
        "persist_manifest",
        lambda project_dir, manifest: persisted.append(project_dir),
    )
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    assert not (project / "00_refs" / "levi_ackerman_settei.jpg").exists()
    assert not (project / "00_refs" / "levi_ackerman.jpg").exists()
    assert manifest.character_profiles["levi_ackerman"] == "pale slim man"
    assert persisted == []  # nothing changed -> no persist
    assert report["levi_ackerman"]["rejected_wrong_ref"] == "true"
    assert report["levi_ackerman"]["discrepancy"] == "false"
    assert report["levi_ackerman"]["corrected_profile"] == "pale slim man"


def test_reconcile_advisory_default_reports_discrepancy_but_keeps_the_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mahoraga_casting fix: the audit is ADVISORY by default. A reference
    that contradicts a NON-EMPTY sheet is reported (discrepancy=true,
    profile_rewritten=false) but the sheet is KEPT — the 8B VLM's
    corrected_profile invents a human head on non-human anatomy. Only an
    EMPTY sheet is filled (the manifest is persisted once for that fill)."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Zeke Yeager"],
            # levi keeps his sheet; zeke has NO sheet (empty profile).
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    (project / "00_refs" / "zeke_yeager_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    responses = [
        _vlm_json(
            discrepancy=True,
            traits="tall blond soldier",
            corrected="tall blond soldier, yellow jacket",
        ),
        _vlm_json(
            discrepancy=True,
            traits="blond athlete",
            corrected="blond athlete, sports uniform",
        ),
    ]
    audited: list[Path] = []

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        audited.append(Path(paths[0]))
        return responses[len(audited) - 1]

    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy,
        "persist_manifest",
        lambda project_dir, manifest: persisted.append(project_dir),
    )
    report = vision.reconcile_character_profiles(
        project, manifest, settings=make_settings(vision_device="cpu")
    )
    # The non-empty sheet SURVIVES the contradiction (advisory only)...
    assert manifest.character_profiles["levi_ackerman"] == (
        "pale slim man, black undercut"
    )
    # ...while the EMPTY sheet is filled, and the fill persists exactly once.
    assert manifest.character_profiles["zeke_yeager"] == "blond athlete, sports uniform"
    assert persisted == [project]
    levi = report["levi_ackerman"]
    assert levi["discrepancy"] == "true"
    assert levi["profile_rewritten"] == "false"
    # The VLM's correction is still REPORTED (the operator decides).
    assert levi["corrected_profile"] == "tall blond soldier, yellow jacket"
    assert report["zeke_yeager"]["profile_rewritten"] == "true"


def test_reconcile_creature_sheet_is_never_rejected_nor_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mahoraga_casting fix: the 8B VLM compares sheets against HUMAN
    expectations — a faceless shikigami reference reads as "not the same
    character" and its corrected_profile invents a human face. A sheet
    declaring a non-human creature (non-human/non_human/monster/shikigami/
    titan/kaiju) is NEVER identity-rejected (the ref stays, no web
    re-fetch) and NEVER rewritten — even with rewrite_profiles=True."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Mahoraga"],
            character_profiles={
                "mahoraga": "faceless shikigami, white wheel-shaped halo, "
                "six arms, no human facial features"
            },
        ),
    )
    (project / "00_refs" / "mahoraga_settei.jpg").write_bytes(_PNG)
    manifest = _load_manifest(project)
    # The VLM misreads the creature: wrong identity + a human-face "fix".
    responses = [
        json.dumps(
            {
                "same_character": False,
                "apparent_gender": "male",
                "visual_traits": "dark figure, no visible human face",
                "discrepancy": True,
                "corrected_profile": "young man, black hair, human face",
            }
        ),
    ]

    def fake_generate(
        model: Any, processor: Any, paths: Any, prompt: str, *, max_new_tokens: int = 256
    ) -> str:
        return responses[0]

    monkeypatch.setattr(
        vision, "_load_vlm", lambda model, device: (object(), object())
    )
    monkeypatch.setattr(vision, "_generate_for_images", fake_generate)
    monkeypatch.setattr(
        refs,
        "search_web_ref_candidates",
        lambda name, **kw: pytest.fail(
            "a creature ref must never be identity-rejected / re-fetched"
        ),
    )
    persisted: list[Path] = []
    monkeypatch.setattr(
        comfy,
        "persist_manifest",
        lambda project_dir, manifest: persisted.append(project_dir),
    )
    report = vision.reconcile_character_profiles(
        project,
        manifest,
        settings=make_settings(vision_device="cpu"),
        # Even the legacy overwrite mode cannot touch a creature sheet.
        rewrite_profiles=True,
    )
    # The settei ref SURVIVES the same_character=False verdict...
    assert (project / "00_refs" / "mahoraga_settei.jpg").exists()
    # ...the human-face "correction" is NEVER applied...
    assert manifest.character_profiles["mahoraga"] == (
        "faceless shikigami, white wheel-shaped halo, six arms, "
        "no human facial features"
    )
    assert persisted == []
    entry = report["mahoraga"]
    assert entry["rejected_wrong_ref"] == "false"
    assert entry["discrepancy"] == "true"
    assert entry["profile_rewritten"] == "false"
    # The VLM's (untrusted) observation is still reported for the operator.
    assert entry["observed_traits"] == "dark figure, no visible human face"


# ---------------------------------------------------------------------------
# 4. Ordering: ensure -> reconcile -> cast (CLI + MCP), web refs ON by default
# ---------------------------------------------------------------------------


def _patch_render_mocks(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple]
) -> None:
    """Common render mocks: settings, VRAM, client, ensure/reconcile/cast/images."""
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )

    def fake_ensure(
        characters: Any,
        project: Any,
        *,
        client: Any = None,
        context: str = "",
        character_contexts: Any = None,
    ) -> list:
        calls.append(("ensure", list(characters), context))
        return []

    def fake_reconcile(project: Any, manifest: Any, **kwargs: Any) -> dict:
        calls.append(("reconcile",))
        return {}

    def fake_cast(*args: Any, **kwargs: Any) -> list:
        calls.append(("cast",))
        return []

    monkeypatch.setattr(cli, "ensure_character_refs", fake_ensure)
    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    monkeypatch.setattr(comfy, "render_images", lambda *a, **k: calls.append(("images",)) or [])


def test_render_cli_defaults_to_fetch_reconcile_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Web refs are ON by default: refs for ALL characters (profiled or
    not) are fetched first, profiles reconciled against them, THEN the
    cast and the images stage run."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Beast Titan"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
        ),
        name="cli_order",
    )
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa"],
    )
    assert result.exit_code == 0, result.output
    assert calls == [
        ("ensure", ["Levi Ackerman", "Beast Titan"], "Fidelity Episode"),
        ("reconcile",),
        ("cast",),
        ("images",),
    ]


def test_render_cli_no_web_refs_skips_fetch_but_still_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-web-refs opts out of ALL web fetching (not even the profileless
    subset), but the on-disk references are still reconciled and cast."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(characters=["Levi Ackerman"]),
        name="cli_no_webrefs",
    )
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert calls == [("reconcile",), ("cast",), ("images",)]


def test_render_cli_points_at_storyboard_review_gallery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """adult_gon_vs_meruem v3 armor: after the images stage the CLI prints
    the path of the review.html gallery render_images just refreshed, so the
    operator approves every keyframe with xdg-open BEFORE clips spend GPU
    time. The print is guarded on the file existing (a failed/empty stage
    never points at a missing page)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(characters=["Levi Ackerman"]),
        name="cli_gallery",
    )
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)

    def fake_render_images(project: Any, manifest: Any, **kwargs: Any) -> list:
        # The real render_images refreshes this page at the end of the
        # stage; the fake mirrors the observable effect only.
        gallery = project / "01_images" / "review.html"
        gallery.parent.mkdir(parents=True, exist_ok=True)
        gallery.write_text("<html><body>gallery</body></html>", encoding="utf-8")
        calls.append(("images",))
        return []

    monkeypatch.setattr(comfy, "render_images", fake_render_images)
    # Keep Rich from wrapping the printed path across lines.
    monkeypatch.setenv("COLUMNS", "300")
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa"],
    )
    assert result.exit_code == 0, result.output
    assert "Storyboard review:" in result.output
    assert str(project_dir / "01_images" / "review.html") in result.output


def test_render_cli_silent_when_gallery_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No review.html on disk (mocked empty stage) -> no gallery line."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(characters=["Levi Ackerman"]),
        name="cli_no_gallery",
    )
    _patch_render_mocks(monkeypatch, [])
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project_dir), "--stage", "images", "--no-unload", "--no-qa"],
    )
    assert result.exit_code == 0, result.output
    assert "Storyboard review:" not in result.output


def test_cast_cli_reconciles_before_casting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`studio cast` keeps its contract (refs come from `studio refs` or by
    hand) but reconciles the profile sheets against them BEFORE casting."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
        name="cli_cast",
    )
    calls: list[tuple] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda project, manifest, **kw: calls.append(("reconcile",)) or {},
    )
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append(("cast",)) or []
    )
    result = CliRunner().invoke(cli.app, ["cast", str(project_dir), "--no-unload"])
    assert result.exit_code == 0, result.output
    assert calls == [("reconcile",), ("cast",)]


def test_cast_cli_character_flag_narrows_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``studio cast --character X`` passes ``characters=[X]`` into
    reconcile_character_profiles: re-casting ONE character only re-audits
    THAT character (the whole cast would cost one VLM load per reference
    of every other character for nothing)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Zeke Yeager"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
        name="cli_cast_narrow",
    )
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )

    def fake_reconcile(project, manifest, **kw):
        seen.append(kw)
        return {}

    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **kw: [])
    result = CliRunner().invoke(
        cli.app,
        ["cast", str(project_dir), "--character", "Levi Ackerman", "--no-unload"],
    )
    assert result.exit_code == 0, result.output
    assert seen and seen[0]["characters"] == ["Levi Ackerman"]


def test_cast_cli_from_profile_forces_the_z_image_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``studio cast --from-profile`` passes ``ignore_refs=True`` into
    cast_characters: the Z-Image-Turbo text-only profile route is taken
    EVEN when 00_refs/ holds references (the web reference is bad; the
    Director's character_profiles sheet is the only trustworthy source)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
        name="cli_cast_from_profile",
    )
    cast_kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        vision, "reconcile_character_profiles", lambda project, manifest, **kw: {}
    )

    def fake_cast(*args, **kwargs):
        cast_kwargs.append(kwargs)
        return []

    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    result = CliRunner().invoke(
        cli.app, ["cast", str(project_dir), "--from-profile", "--no-unload"]
    )
    assert result.exit_code == 0, result.output
    assert cast_kwargs and cast_kwargs[0]["ignore_refs"] is True


def test_cast_cli_prints_per_character_reconcile_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """adult_gon_vs_meruem v2 fix 4b: reconcile failures were invisible — an
    unparseable VLM answer passed as OK and the wrong sheet reached the
    portrait prompt. `studio cast` now prints ONE line per reconciled
    character (OK / corrected / discrepancy (advisory) / parse_error +
    observed traits). mahoraga_casting fix: "corrected" is printed ONLY for
    a sheet that was ACTUALLY rewritten (profile_rewritten=true) — an
    advisory discrepancy keeps the existing sheet and says so."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman", "Meruem", "Pitou", "Mahoraga"],
        ),
        name="cli_reconcile_summary",
    )
    report = {
        "levi_ackerman": {
            "original_profile": "pale slim man",
            "corrected_profile": "pale slim man",
            "discrepancy": "false",
            "observed_traits": "pale slim man, black undercut",
            "rejected_wrong_ref": "false",
            "parse_error": "false",
            "profile_rewritten": "false",
        },
        "meruem": {
            "original_profile": "ant-like humanoid",
            "corrected_profile": "golden-skinned chimera ant king",
            "discrepancy": "true",
            "observed_traits": "golden skin, black carapace crown",
            "rejected_wrong_ref": "false",
            "parse_error": "false",
            # A REAL rewrite (rewrite_profiles=True) -> "corrected".
            "profile_rewritten": "true",
        },
        "pitou": {
            "original_profile": "petit cougar ant",
            "corrected_profile": "petit cougar ant",
            "discrepancy": "false",
            "observed_traits": "",
            "rejected_wrong_ref": "false",
            "parse_error": "true",
            "profile_rewritten": "false",
        },
        "mahoraga": {
            "original_profile": "faceless shikigami",
            "corrected_profile": "young man, black hair",
            "discrepancy": "true",
            "observed_traits": "dark figure, no visible human face",
            "rejected_wrong_ref": "false",
            "parse_error": "false",
            # Advisory default: reported but the sheet is KEPT.
            "profile_rewritten": "false",
        },
    }
    calls: list[tuple] = []
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda project, manifest, **kw: calls.append(("reconcile",)) or report,
    )
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append(("cast",)) or []
    )
    # Keep Rich from wrapping the (long) advisory status across lines.
    monkeypatch.setenv("COLUMNS", "300")
    result = CliRunner().invoke(cli.app, ["cast", str(project_dir), "--no-unload"])
    assert result.exit_code == 0, result.output
    assert "Reconcile levi_ackerman: OK" in result.output
    assert "traits: pale slim man, black undercut" in result.output
    assert "Reconcile meruem: corrected" in result.output
    assert "Reconcile pitou: parse_error" in result.output
    assert (
        "Reconcile mahoraga: discrepancy (advisory, profile kept)" in result.output
    )


def test_cast_cli_no_reconcile_flag_skips_the_vlm_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mahoraga_casting fix: ``studio cast --no-reconcile`` skips the VLM
    audit entirely — the Director's sheets are used exactly as written (no
    reconcile call at all) and the cast still runs."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man"},
        ),
        name="cli_no_reconcile",
    )
    calls: list[tuple] = []

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("reconcile must be skipped with --no-reconcile")

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(vision, "reconcile_character_profiles", _boom)
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append(("cast",)) or []
    )
    result = CliRunner().invoke(
        cli.app, ["cast", str(project_dir), "--no-unload", "--no-reconcile"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [("cast",)]


def test_cast_cli_note_without_character_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """adult_gon_vs_meruem v2 bonus: --note is a PUNTUAL casting note — it
    only makes sense narrowed to one character, so --note without
    --character is a red error and exit 1. The check runs BEFORE the
    manifest loads (a bad invocation never touches the project)."""
    result = CliRunner().invoke(
        cli.app,
        ["cast", str(tmp_path), "--note", "youthful 19yo face, zero wrinkles"],
    )
    assert result.exit_code == 1
    assert "--character" in result.output


def test_cast_cli_passes_note_to_cast_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bonus --note end-to-end at the CLI: --character + --note narrows the
    cast to that character and the note reaches cast_characters verbatim
    (it rides last in the casting prompt — pinned in test_block2)."""
    project_dir = _write_project(
        tmp_path,
        _manifest_dict(characters=["Meruem", "Pitou"]),
        name="cli_note_pass",
    )
    captured: dict[str, Any] = {}

    def fake_cast(*args: Any, **kwargs: Any) -> list:
        captured["characters"] = args[1]
        captured["note"] = kwargs.get("note")
        return []

    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        vision, "reconcile_character_profiles", lambda project, manifest, **kw: {}
    )
    monkeypatch.setattr(comfy, "cast_characters", fake_cast)
    result = CliRunner().invoke(
        cli.app,
        [
            "cast",
            str(project_dir),
            "--no-unload",
            "--character",
            "Meruem",
            "--note",
            "golden skin, black carapace crown, zero human hair",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["characters"] == ["Meruem"]
    assert captured["note"] == "golden skin, black carapace crown, zero human hair"


def test_mcp_render_episode_defaults_to_fetch_reconcile_cast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity: render_episode fetches web refs by default (web_refs=True),
    reconciles, then casts and renders — one ordered pipeline."""
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(
            _manifest_dict(
                project_id="ep1",
                characters=["Levi Ackerman"],
                character_profiles={"levi_ackerman": "pale slim man"},
            )
        ),
        encoding="utf-8",
    )
    calls: list[str] = []
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        mcp_server,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append("ensure") or [],
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda project, manifest, **kw: calls.append("reconcile") or {},
    )
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append("cast") or []
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **kw: calls.append("images") or []
    )
    mcp_server.render_episode("ep1", stage="images", no_unload=True, auto_qa=False)
    assert calls == ["ensure", "reconcile", "cast", "images"]


def test_mcp_cast_episode_ensures_refs_reconciles_then_casts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """cast_episode used to cast straight from whatever 00_refs/ held (the
    Z-Image-only gorilla cast): it must now fetch missing references first,
    reconcile the profiles, and only then cast."""
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(
            _manifest_dict(
                project_id="ep1",
                characters=["Levi Ackerman"],
                character_profiles={"levi_ackerman": "pale slim man"},
            )
        ),
        encoding="utf-8",
    )
    calls: list[str] = []
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        mcp_server,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append("ensure") or [],
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda project, manifest, **kw: calls.append("reconcile") or {},
    )
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append("cast") or []
    )
    summary = mcp_server.cast_episode("ep1", no_unload=True)
    assert calls == ["ensure", "reconcile", "cast"]
    assert summary["project_id"] == "ep1"


def test_mcp_cast_episode_no_reconcile_skips_the_vlm_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mahoraga_casting fix: ``cast_episode(no_reconcile=True)`` skips the
    VLM audit entirely (sheets used exactly as written); the flags also
    ride through to reconcile_character_profiles verbatim."""
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(
            _manifest_dict(
                project_id="ep1",
                characters=["Levi Ackerman"],
                character_profiles={"levi_ackerman": "pale slim man"},
            )
        ),
        encoding="utf-8",
    )
    calls: list[str] = []
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: make_settings(projects_dir=projects)
    )
    monkeypatch.setattr(vram, "check_comfyui_health", lambda **kw: None)
    monkeypatch.setattr(vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        mcp_server,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append("ensure") or [],
    )

    def fake_reconcile(project_dir, manifest, **kw):
        calls.append("reconcile")
        captured.update(kw)
        return {}

    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    monkeypatch.setattr(
        comfy, "cast_characters", lambda *a, **kw: calls.append("cast") or []
    )
    # no_reconcile=True: the audit never runs...
    summary = mcp_server.cast_episode(
        "ep1", no_unload=True, no_reconcile=True
    )
    assert calls == ["ensure", "cast"]
    assert summary["project_id"] == "ep1"
    # ...and without it, rewrite_profiles rides through verbatim.
    calls.clear()
    mcp_server.cast_episode("ep1", no_unload=True, rewrite_profiles=True)
    assert calls == ["ensure", "reconcile", "cast"]
    assert captured["rewrite_profiles"] is True


# ---------------------------------------------------------------------------
# 5. cast_characters hardening — Qwen Edit wins whenever refs exist
# ---------------------------------------------------------------------------


def test_cast_characters_prefers_qwen_edit_over_z_image_when_refs_exist(
    tmp_path: Path,
) -> None:
    """Characterization pin (true today, protected forever): a character
    WITH references on disk AND a profile sheet casts through Qwen Edit
    (reference-driven). Z-Image-Turbo text casting is the NO-refs fallback
    only — the gorilla cast happened because refs were never fetched, not
    because the Qwen route lost."""
    project = _write_project(
        tmp_path,
        _manifest_dict(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut, red eyes"},
        ),
        name="cast_pin",
    )
    (project / "00_refs" / "levi_ackerman_settei.jpg").write_bytes(_PNG)
    settings = make_settings(comfyui_url="http://127.0.0.1:9")  # never dialled
    client, state = _make_comfy_mock(view_content=_png_bytes())
    results = comfy.cast_characters(
        project, ["Levi Ackerman"], settings=settings, client=client
    )
    assert results[0].status == "cast"
    assert state["uploads"] == 1
    assert state["prompts"] == 1
    assert "Z-Image" not in results[0].detail
    assert (project / "00_refs" / "levi_ackerman_real.png").is_file()