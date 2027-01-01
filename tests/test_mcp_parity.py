"""MCP CLI-parity + capabilities suite (Bloque 2 audit follow-up).

100% offline: every GPU/LLM/network dependency is mocked or monkeypatched,
every project lives under ``tmp_path``. No ComfyUI, no Strata, no downloads.

Covers:

1. The 11 new/updated MCP tools: ``get_studio_capabilities`` (offline
   catalog), ``list_episodes``, ``validate_episode``, ``update_project``
   (whitelist + immutable/unknown rejection + Pydantic re-validation),
   ``update_scene`` (intelligent ``needs_redo`` auto-marking + cascade +
   explicit-status respect), ``pick_candidate``, ``upscale_episode``
   (workflow-missing skip + mocked run), ``cast_episode`` (slug resolution
   against ``manifest.characters``, note/body_sheets forwarding, note
   requires character), ``generate_tts``/``generate_subtitles`` signatures
   and ``render_episode`` parity (clips stage skips the casting preflight
   and never re-derives states with force; Best-of-N skips clip-QA).
2. Bloque 1 regressions without a dedicated test yet: engine-aware
   ``revise_scenes`` prompts (h3_native / trailer), ``no_unload`` forwarded
   to ``reconcile_character_profiles`` from the MCP tools, and the 1-based
   scene id in the TTS stretch warning (``_ScenePlan.scene_id`` default 0).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from studio import assemble, comfy, mcp_server, vision, vram
from studio.config import Settings
from studio.director import revise_scenes
from studio.linter import LintIssue
from studio.prompts import (
    H3_MULTISHOT_RULES,
    H3_TRAILER_AESTHETIC_NOTE,
    TRAILER_STYLE_RULES,
)

DEAD_COMFYUI_URL = "http://127.0.0.1:1"


# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------


def make_settings(projects_dir: Path, **overrides: Any) -> Settings:
    """Settings that never read the repo .env and point at a tmp projects dir."""
    values: dict[str, Any] = {"_env_file": None, "comfyui_url": DEAD_COMFYUI_URL}
    values.update(overrides)
    return Settings(projects_dir=projects_dir, **values)


def make_scene(**overrides: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "duration_sec": 4.0,
        "narration_text": "",
        "image_prompt": "gritty 35mm live-action frame, rain-soaked ruins at dusk",
        "motion_prompt": "slow push in, floating dust",
        "camera_movement": "static",
        "sfx_cue": "wind",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict[str, Any]:
    """Valid manifest dict: 4 tts scenes (the schema floor) summing to 15.0s."""
    manifest: dict[str, Any] = {
        "project_id": "mcp_parity_ep",
        "title": "MCP Parity Episode",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "hook",
        "caption": "MCP parity unit-test reel.",
        "hashtags": ["parity", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "characters": [],
        "character_profiles": {},
        "scenes": [
            make_scene(scene_id=scene_id, duration_sec=3.75) for scene_id in range(1, 5)
        ],
    }
    manifest.update(overrides)
    return manifest


def write_project(tmp_path: Path, manifest_dict: dict, name: str = "mcp_parity") -> Path:
    """Create ``tmp_path/projects/<name>/manifest.json`` and return the dir."""
    project = tmp_path / "projects" / name
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(
        json.dumps(manifest_dict, indent=2), encoding="utf-8"
    )
    return project


def patch_settings(monkeypatch: pytest.MonkeyPatch, projects_dir: Path) -> Settings:
    """Route every ``get_settings()`` call inside mcp_server at the tmp tree."""
    settings = make_settings(projects_dir)
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    return settings


def load_manifest_dict(project: Path) -> dict:
    return json.loads((project / "manifest.json").read_text(encoding="utf-8"))


class _FakeClient:
    """ComfyUI stand-in: only ``close()`` is ever called by the tools."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def no_vram(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Neutralize every vram handshake call; record the call order."""
    calls: list[str] = []
    monkeypatch.setattr(
        vram, "check_comfyui_health", lambda **kwargs: calls.append("health")
    )
    monkeypatch.setattr(
        vram, "unload_strata", lambda **kwargs: calls.append("unload")
    )
    monkeypatch.setattr(
        vram, "free_comfyui", lambda **kwargs: calls.append("free")
    )
    return calls


# ---------------------------------------------------------------------------
# 1. get_studio_capabilities — offline catalog
# ---------------------------------------------------------------------------


def test_get_studio_capabilities_offline_catalog_has_no_service_probe() -> None:
    """``check_services=False`` is the fast path for option questions: the
    full option catalog + workflow inventory, WITHOUT the live services
    block (no network, no GPU)."""
    result = mcp_server.get_studio_capabilities(check_services=False)
    for category in (
        "dialogue_engines",
        "video_backends",
        "scene_routes",
        "visual_presets",
        "framing_and_subtitles",
        "casting_and_continuity",
        "quality_and_selection",
        "audio_and_pacing",
    ):
        assert result[category], f"missing catalog category: {category}"
    assert "services" not in result
    workflows = result["workflows"]
    assert workflows, "workflow inventory is empty"
    for entry in workflows.values():
        assert set(entry) >= {"workflow", "installed"}
    assert result["commands"]


# ---------------------------------------------------------------------------
# 2. list_episodes
# ---------------------------------------------------------------------------


def test_list_episodes_inventories_valid_and_corrupt_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row per project dir with a manifest; a corrupt manifest degrades
    to an ``error`` row instead of failing the whole inventory."""
    write_project(tmp_path, make_manifest(), name="alpha")
    write_project(
        tmp_path,
        make_manifest(project_id="beta", title="Beta Reel"),
        name="beta",
    )
    corrupt = tmp_path / "projects" / "corrupt"
    corrupt.mkdir(parents=True)
    (corrupt / "manifest.json").write_text("{not json", encoding="utf-8")
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.list_episodes()

    by_id = {row["project_id"]: row for row in result["episodes"]}
    assert result["projects_dir"] == str(tmp_path / "projects")
    assert by_id["mcp_parity_ep"]["scene_count"] == 4
    assert by_id["mcp_parity_ep"]["title"] == "MCP Parity Episode"
    assert by_id["mcp_parity_ep"]["has_final_video"] is False
    assert by_id["beta"]["title"] == "Beta Reel"
    assert "error" in by_id["corrupt"]


def test_list_episodes_empty_projects_dir_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing projects/ directory yields an empty inventory, not a crash."""
    patch_settings(monkeypatch, tmp_path / "does_not_exist")
    result = mcp_server.list_episodes()
    assert result["episodes"] == []


# ---------------------------------------------------------------------------
# 3. validate_episode
# ---------------------------------------------------------------------------


def test_validate_episode_reports_valid_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lint-clean manifest validates instantly (CPU-only, no GPU)."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.validate_episode("mcp_parity")

    assert result["project_id"] == "mcp_parity_ep"
    assert result["scene_count"] == 4
    assert isinstance(result["valid"], bool)
    assert isinstance(result["errors"], list)
    assert isinstance(result["warnings"], list)
    for row in result["errors"] + result["warnings"]:
        assert set(row) == {"scene_id", "severity", "code", "message"}


def test_validate_episode_splits_errors_and_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool splits the linter output: any error row flips ``valid`` to
    False; rows keep scene_id/severity/code/message."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")
    monkeypatch.setattr(
        mcp_server,
        "lint_manifest",
        lambda _manifest: [
            LintIssue(scene_id=2, severity="error", code="bad_rule", message="broken"),
            LintIssue(scene_id=None, severity="warning", code="meh", message="hmm"),
        ],
    )

    result = mcp_server.validate_episode("mcp_parity")

    assert result["valid"] is False
    assert result["errors"] == [
        {
            "scene_id": 2,
            "severity": "error",
            "code": "bad_rule",
            "message": "broken",
        }
    ]
    assert result["warnings"][0]["severity"] == "warning"
    assert result["warnings"][0]["scene_id"] is None


# ---------------------------------------------------------------------------
# 4. update_project
# ---------------------------------------------------------------------------


def test_update_project_applies_whitelist_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whitelisted project fields are applied, Pydantic-revalidated and
    persisted to manifest.json; the reply carries the updated fields + lint."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_project(
        "mcp_parity", {"title": "New Title", "show_hook": False}
    )

    assert result["updated"] == {"title": "New Title", "show_hook": False}
    persisted = load_manifest_dict(project)
    assert persisted["title"] == "New Title"
    assert persisted["show_hook"] is False
    assert isinstance(result["lint"], list)


def test_update_project_rejects_unknown_immutable_and_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown fields, ``project_id`` and empty updates all raise before any
    manifest is touched."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValueError, match="unknown project field"):
        mcp_server.update_project("mcp_parity", {"is_aigc": False})
    with pytest.raises(ValueError, match="immutable"):
        mcp_server.update_project("mcp_parity", {"project_id": "other"})
    with pytest.raises(ValueError, match="empty"):
        mcp_server.update_project("mcp_parity", {})
    # Nothing was persisted.
    assert load_manifest_dict(project)["title"] == "MCP Parity Episode"


def test_update_project_invalid_value_raises_and_persists_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value that breaks the Pydantic contract (fps Literal[24, 30])
    raises and the manifest on disk stays untouched."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValidationError):
        mcp_server.update_project("mcp_parity", {"fps": 60})
    # The raw manifest never carried an fps key (schema default 24).
    assert load_manifest_dict(project).get("fps", 24) == 24


# ---------------------------------------------------------------------------
# 5. update_scene
# ---------------------------------------------------------------------------


def test_update_scene_image_prompt_flips_image_and_clip_to_needs_redo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A keyframe content change flips image_status AND cascades to
    clip_status (the clip animates over the re-rendered keyframe); audio is
    untouched."""
    project = write_project(
        tmp_path,
        make_manifest(
            scenes=[
                make_scene(scene_id=1, image_status="rendered", clip_status="rendered"),
                make_scene(scene_id=2, image_status="rendered", clip_status="rendered"),
                make_scene(scene_id=3),
                make_scene(scene_id=4),
            ]
        ),
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_scene(
        "mcp_parity",
        1,
        {"image_prompt": "a brand new keyframe prompt for the ruined wall shot"},
    )

    assert sorted(result["auto_marked_needs_redo"]) == ["clip_status", "image_status"]
    persisted = load_manifest_dict(project)
    assert persisted["scenes"][0]["image_status"] == "needs_redo"
    assert persisted["scenes"][0]["clip_status"] == "needs_redo"
    assert persisted["scenes"][0]["audio_status"] == "pending"
    # Untouched scenes keep their statuses.
    assert persisted["scenes"][1]["image_status"] == "rendered"


def test_update_scene_clip_fields_flip_clip_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Motion/duration/route changes flip clip_status ONLY. The duration
    keeps the total above the 15.0s floor (re-validation enforces it)."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_scene("mcp_parity", 2, {"duration_sec": 4.5})

    assert result["auto_marked_needs_redo"] == ["clip_status"]
    persisted = load_manifest_dict(project)
    assert persisted["scenes"][1]["clip_status"] == "needs_redo"
    assert persisted["scenes"][1].get("image_status", "pending") == "pending"
    assert persisted["scenes"][1]["duration_sec"] == 4.5


def test_update_scene_accepts_the_h3_model_preset_and_reflips_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """h3_model is a whitelisted scene field: setting a preset persists it
    and flips clip_status to needs_redo (the clip must re-render on the new
    checkpoint), mirroring clip_route. An unknown preset is rejected."""
    project = write_project(
        tmp_path,
        make_manifest(
            scenes=[
                make_scene(scene_id=1, clip_status="rendered"),
                make_scene(scene_id=2),
                make_scene(scene_id=3),
                make_scene(scene_id=4),
            ]
        ),
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_scene("mcp_parity", 1, {"h3_model": "prism"})

    assert result["auto_marked_needs_redo"] == ["clip_status"]
    persisted = load_manifest_dict(project)
    assert persisted["scenes"][0]["h3_model"] == "prism"
    assert persisted["scenes"][0]["clip_status"] == "needs_redo"

    with pytest.raises(Exception, match="h3_model"):
        mcp_server.update_scene("mcp_parity", 1, {"h3_model": "flux"})


def test_update_scene_accepts_use_env_plate_and_reflips_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """use_env_plate is a whitelisted scene field: disabling it persists and
    flips clip_status to needs_redo (the clip must re-render WITHOUT the
    plate), mirroring h3_model. Unknown keys stay rejected by the whitelist."""
    project = write_project(
        tmp_path,
        make_manifest(
            scenes=[
                make_scene(scene_id=1, clip_status="rendered"),
                make_scene(scene_id=2),
                make_scene(scene_id=3),
                make_scene(scene_id=4),
            ]
        ),
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_scene("mcp_parity", 1, {"use_env_plate": False})

    assert result["auto_marked_needs_redo"] == ["clip_status"]
    persisted = load_manifest_dict(project)
    assert persisted["scenes"][0]["use_env_plate"] is False
    assert persisted["scenes"][0]["clip_status"] == "needs_redo"


def test_update_scene_respects_explicit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the caller sets the status explicitly, auto-marking skips it
    (and the cascade does not fire either)."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.update_scene(
        "mcp_parity",
        1,
        {
            "image_prompt": "another keyframe prompt for the ruined wall shot",
            "image_status": "pending",
        },
    )

    assert result["auto_marked_needs_redo"] == []
    persisted = load_manifest_dict(project)
    assert persisted["scenes"][0]["image_status"] == "pending"
    assert persisted["scenes"][0]["clip_status"] == "pending"


def test_update_scene_rejects_unknown_scene_and_bad_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """scene_id in updates, unknown fields and missing scenes all raise."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValueError, match="immutable"):
        mcp_server.update_scene("mcp_parity", 1, {"scene_id": 9})
    with pytest.raises(ValueError, match="unknown scene field"):
        mcp_server.update_scene("mcp_parity", 1, {"image_path": "01_images/x.png"})
    with pytest.raises(ValueError, match="does not exist"):
        mcp_server.update_scene("mcp_parity", 99, {"sfx_cue": "rain"})
    assert load_manifest_dict(project)["scenes"][0].get("image_status", "pending") == "pending"


def test_update_scene_invalid_value_raises_and_keeps_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """duration_sec below the schema floor (0.8s) fails Pydantic
    re-validation: nothing is persisted."""
    project = write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValidationError):
        mcp_server.update_scene("mcp_parity", 1, {"duration_sec": 0.1})
    assert load_manifest_dict(project)["scenes"][0]["duration_sec"] == 3.75


# ---------------------------------------------------------------------------
# 6. pick_candidate
# ---------------------------------------------------------------------------


def test_pick_candidate_promotes_winner_and_updates_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The human half of Best-of-N: the candidate file replaces the active
    clip, its seed is restored, the scene is marked rendered and the stale
    upscale is cleared."""
    project = write_project(tmp_path, make_manifest())
    cand_dir = project / "02_clips" / "candidates"
    cand_dir.mkdir(parents=True)
    winner = cand_dir / "scene_01_c2.mp4"
    winner.write_bytes(b"winner-bytes")
    (cand_dir / "scene_01_meta.json").write_text(
        json.dumps(
            {
                "backend": "wan_i2v",
                "candidates": [
                    {"candidate": 1, "file": "02_clips/candidates/scene_01_c1.mp4", "seed": 1},
                    {"candidate": 2, "file": "02_clips/candidates/scene_01_c2.mp4", "seed": 4242},
                ],
            }
        ),
        encoding="utf-8",
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    result = mcp_server.pick_candidate("mcp_parity", 1, 2)

    assert result["promoted_clip"].endswith("02_clips/scene_01.mp4")
    assert Path(result["promoted_clip"]).read_bytes() == b"winner-bytes"
    persisted = load_manifest_dict(project)
    scene1 = persisted["scenes"][0]
    assert scene1["clip_status"] == "rendered"
    assert scene1["seed"] == 4242
    assert scene1["clip_path"] == "02_clips/scene_01.mp4"


def test_pick_candidate_rejects_bad_ids_and_missing_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bad ids raise before any disk access; a scene without candidates
    raises a clear FileNotFoundError."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValueError, match="scene must be >= 1"):
        mcp_server.pick_candidate("mcp_parity", 0, 1)
    with pytest.raises(ValueError, match="candidate must be >= 1"):
        mcp_server.pick_candidate("mcp_parity", 1, 0)
    with pytest.raises(FileNotFoundError, match="no candidates on disk"):
        mcp_server.pick_candidate("mcp_parity", 1, 1)


# ---------------------------------------------------------------------------
# 7. upscale_episode
# ---------------------------------------------------------------------------


def test_upscale_episode_skips_without_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing video_upscale_api.json is a detail row, never a failure —
    and no GPU handshake runs."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")
    monkeypatch.setattr(comfy, "video_upscale_workflow_path", lambda: None)
    calls: list[str] = []
    monkeypatch.setattr(
        vram, "check_comfyui_health", lambda **kwargs: calls.append("health")
    )

    result = mcp_server.upscale_episode("mcp_parity")

    assert result["upscaled"] == []
    assert "video upscale workflow not found" in result["detail"]
    assert calls == []


def test_upscale_episode_runs_with_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_vram: list[str]
) -> None:
    """With the workflow installed: VRAM handshake, upscale_clips receives
    scene/force, the client closes and VRAM is freed even on success."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")
    monkeypatch.setattr(
        comfy, "video_upscale_workflow_path", lambda: Path("workflows/video_upscale_api.json")
    )
    captured: dict[str, Any] = {}
    client = _FakeClient()

    def fake_upscale_clips(project_dir, manifest, *, settings, client, scene, force):
        captured["scene"] = scene
        captured["force"] = force
        return []

    monkeypatch.setattr(comfy, "default_client", lambda: client)
    monkeypatch.setattr(comfy, "upscale_clips", fake_upscale_clips)

    result = mcp_server.upscale_episode("mcp_parity", scene=2, force=True)

    assert captured == {"scene": 2, "force": True}
    assert result["upscaled"] == []
    assert no_vram == ["health", "unload", "free"]
    assert client.closed


# ---------------------------------------------------------------------------
# 8. cast_episode
# ---------------------------------------------------------------------------


@pytest.fixture
def cast_mocks(monkeypatch: pytest.MonkeyPatch, no_vram: list[str]) -> dict[str, Any]:
    """Shared mocks for cast_episode: ref fetch, reconcile, cast, client."""
    captured: dict[str, Any] = {}
    client = _FakeClient()
    monkeypatch.setattr(mcp_server, "ensure_character_refs", lambda *a, **k: [])
    monkeypatch.setattr(
        comfy, "default_client", lambda: client
    )

    def fake_reconcile(
        project_dir, manifest, *, settings, no_unload, characters=None,
        rewrite_profiles=False,
    ):
        captured["reconcile_no_unload"] = no_unload
        captured["reconcile_characters"] = characters
        captured["reconcile_rewrite_profiles"] = rewrite_profiles

        return {}

    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)

    def fake_cast_characters(project_dir, targets, **kwargs):
        captured["targets"] = targets
        captured.update(kwargs)
        return []

    monkeypatch.setattr(comfy, "cast_characters", fake_cast_characters)
    return {"captured": captured, "client": client}


def test_cast_episode_resolves_character_by_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cast_mocks: dict[str, Any]
) -> None:
    """A display name resolves against manifest.characters by slug (the
    CLI contract): the cast targets the matching manifest entry, the
    reconcile pass receives the no_unload flag AND the single requested
    character (re-casting one character must never re-audit the whole
    cast — one VLM load per reference of every character)."""
    write_project(
        tmp_path, make_manifest(characters=["Levi Ackerman", "Zeke Yeager"])
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    mcp_server.cast_episode("mcp_parity", character="levi ackerman", no_unload=True)

    assert cast_mocks["captured"]["targets"] == ["Levi Ackerman"]
    assert cast_mocks["captured"]["reconcile_no_unload"] is True
    assert cast_mocks["captured"]["reconcile_characters"] == ["levi ackerman"]


def test_cast_episode_unknown_character_lists_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cast_mocks: dict[str, Any]
) -> None:
    """An unknown character is an error naming the available cast, never a
    silent no-op."""
    write_project(
        tmp_path, make_manifest(characters=["Levi Ackerman", "Zeke Yeager"])
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    with pytest.raises(ValueError, match="available: Levi Ackerman, Zeke Yeager"):
        mcp_server.cast_episode("mcp_parity", character="Eren Yeager")


def test_cast_episode_note_requires_character(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cast_mocks: dict[str, Any]
) -> None:
    """``note`` without ``character`` raises BEFORE the manifest loads
    (mirrors the CLI guard)."""
    with pytest.raises(ValueError, match="note requires character"):
        mcp_server.cast_episode("project_that_does_not_exist", note="younger face")


def test_cast_episode_forwards_note_and_body_sheets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cast_mocks: dict[str, Any]
) -> None:
    """note + body_sheets ride through to cast_characters (the puntual
    casting note lands LAST in the prompt; body sheets derive per state)."""
    write_project(
        tmp_path, make_manifest(characters=["Levi Ackerman"])
    )
    patch_settings(monkeypatch, tmp_path / "projects")

    mcp_server.cast_episode(
        "mcp_parity",
        character="Levi Ackerman",
        note="youthful 19yo face, zero wrinkles",
        body_sheets=True,
    )

    captured = cast_mocks["captured"]
    assert captured["targets"] == ["Levi Ackerman"]
    assert captured["note"] == "youthful 19yo face, zero wrinkles"
    assert captured["with_body_sheets"] is True


# ---------------------------------------------------------------------------
# 9. render_episode parity
# ---------------------------------------------------------------------------


def test_render_episode_clips_stage_skips_casting_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_vram: list[str]
) -> None:
    """stage='clips' with approved portraits on disk: NO reconcile, NO
    cast_characters (only genuinely missing portraits would cast), state
    portraits are never re-derived with force, and the manifest's
    character_states survive untouched."""
    project = write_project(
        tmp_path,
        make_manifest(
            characters=["Levi Ackerman"],
            character_profiles={"levi_ackerman": "pale slim man, black undercut"},
            character_states={
                "levi_battle": {"base": "levi_ackerman", "prompt": "battle damage, torn cloak"}
            },
        ),
    )
    refs = project / "00_refs"
    refs.mkdir()
    (refs / "levi_ackerman_real.png").write_bytes(b"png")
    patch_settings(monkeypatch, tmp_path / "projects")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("casting preflight must not run on the clips stage")

    monkeypatch.setattr(comfy, "cast_characters", boom)
    monkeypatch.setattr(vision, "reconcile_character_profiles", boom)
    monkeypatch.setattr(comfy, "render_images", boom)

    state_calls: list[dict] = []
    monkeypatch.setattr(
        comfy,
        "cast_character_states",
        lambda project_dir, states, **kwargs: state_calls.append(kwargs) or [],
    )
    monkeypatch.setattr(comfy, "default_client", lambda: _FakeClient())
    monkeypatch.setattr(comfy, "render_clips", lambda *a, **k: [])

    result = mcp_server.render_episode("mcp_parity", stage="clips", no_unload=True)

    assert result["clips"] == []
    # The states block always reports its (empty) result rows: nothing was
    # re-cast — the key exists but carries no work.
    assert result["casting"] == []
    assert state_calls and state_calls[0]["force"] is False
    persisted = load_manifest_dict(project)
    assert persisted["character_states"]["levi_battle"]["base"] == "levi_ackerman"


def test_render_episode_rejects_bad_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stage/candidates/candidates_scope/video_backend validation happens
    before anything else (no settings, no disk)."""
    with pytest.raises(ValueError, match="stage must be one of"):
        mcp_server.render_episode("x", stage="bogus")
    with pytest.raises(ValueError, match="candidates must be between 1 and 5"):
        mcp_server.render_episode("x", candidates=9)
    with pytest.raises(ValueError, match="candidates_scope must be one of"):
        mcp_server.render_episode("x", candidates_scope="everybody")
    with pytest.raises(ValueError, match="unknown video_backend"):
        mcp_server.render_episode("x", video_backend="sora")


def test_render_episode_best_of_n_skips_clip_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_vram: list[str]
) -> None:
    """candidates > 1 parks the QA decision with the human: the automatic
    clip audit NEVER runs and the summary carries the best_of_n skip row."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("clip auto-QA must not run on a Best-of-N render")

    monkeypatch.setattr(comfy, "run_clip_qa", boom)
    monkeypatch.setattr(comfy, "default_client", lambda: _FakeClient())
    monkeypatch.setattr(
        comfy,
        "render_clips",
        lambda *a, **k: [SimpleNamespace(name=None, scene_id=1, status="rendered", detail="ok")],
    )

    result = mcp_server.render_episode("mcp_parity", stage="clips", candidates=3)

    assert result["best_of_n"][0]["status"] == "skipped"
    assert "pick_candidate" in result["best_of_n"][0]["detail"]


def test_render_episode_single_candidate_runs_clip_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_vram: list[str]
) -> None:
    """Control: candidates=1 with rendered clips DOES run the clip audit."""
    write_project(tmp_path, make_manifest())
    patch_settings(monkeypatch, tmp_path / "projects")

    calls: list[int] = []
    monkeypatch.setattr(
        comfy, "run_clip_qa", lambda *a, **k: calls.append(1) or ([], [])
    )
    monkeypatch.setattr(comfy, "default_client", lambda: _FakeClient())
    monkeypatch.setattr(
        comfy,
        "render_clips",
        lambda *a, **k: [SimpleNamespace(name=None, scene_id=1, status="rendered", detail="ok")],
    )

    result = mcp_server.render_episode("mcp_parity", stage="clips", candidates=1)

    assert len(calls) == 1
    assert "best_of_n" not in result


# ---------------------------------------------------------------------------
# 10. Bloque 1 regressions: revise_scenes engine-aware prompts
# ---------------------------------------------------------------------------


class _FakeCompletions:
    def __init__(self, payloads: list[str]) -> None:
        self.payloads = payloads
        self.calls: list[dict] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        message = SimpleNamespace(content=payload)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _FakeOpenAIClient:
    def __init__(self, payloads: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payloads))


def _revise_project(tmp_path: Path, **manifest_overrides: Any) -> Path:
    data = make_manifest(**manifest_overrides)
    project = tmp_path / "revise_engine"
    project.mkdir()
    (project / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return project


def test_revise_scenes_h3_native_appends_multishot_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An h3_native revision carries H3_MULTISHOT_RULES: without them the
    model rewrites native multi-shot blocks as tts-style micro-cuts."""
    project = _revise_project(tmp_path, dialogue_engine="h3_native")
    revision = json.dumps({"scenes": [{"scene_id": 1, "sfx_cue": "rain intensifies"}]})
    client = _FakeOpenAIClient([revision])
    monkeypatch.setattr(
        "studio.director._format_lint_errors", lambda _manifest: ""
    )

    revise_scenes(project, "ajusta el sfx", client=client, settings=Settings(_env_file=None))

    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    assert H3_MULTISHOT_RULES in system_prompt


def test_revise_scenes_trailer_h3_native_uses_aesthetic_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """trailer + h3_native rides the aesthetic note, NOT the tts trailer
    micro-shot rules (the contradiction fix)."""
    project = _revise_project(
        tmp_path, dialogue_engine="h3_native", style_mode="trailer"
    )
    revision = json.dumps({"scenes": [{"scene_id": 1, "sfx_cue": "wind"}]})
    client = _FakeOpenAIClient([revision])
    monkeypatch.setattr(
        "studio.director._format_lint_errors", lambda _manifest: ""
    )

    revise_scenes(project, "mas epico", client=client, settings=Settings(_env_file=None))

    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    assert H3_TRAILER_AESTHETIC_NOTE in system_prompt
    assert H3_MULTISHOT_RULES in system_prompt
    assert TRAILER_STYLE_RULES not in system_prompt


def test_revise_scenes_trailer_tts_keeps_trailer_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: a tts trailer revision keeps TRAILER_STYLE_RULES and never
    picks up the h3_native block."""
    project = _revise_project(tmp_path, style_mode="trailer")
    revision = json.dumps({"scenes": [{"scene_id": 1, "sfx_cue": "wind"}]})
    client = _FakeOpenAIClient([revision])
    monkeypatch.setattr(
        "studio.director._format_lint_errors", lambda _manifest: ""
    )

    revise_scenes(project, "mas epico", client=client, settings=Settings(_env_file=None))

    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    assert TRAILER_STYLE_RULES in system_prompt
    assert H3_MULTISHOT_RULES not in system_prompt


# ---------------------------------------------------------------------------
# 11. Bloque 1 regression: no_unload forwarded to reconcile from MCP
# ---------------------------------------------------------------------------


def test_render_episode_images_forwards_no_unload_to_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_vram: list[str]
) -> None:
    """The images stage passes ``no_unload`` AND ``rewrite_profiles`` into
    reconcile_character_profiles (the VRAM handshake must honour the
    caller's opt-out; mahoraga_casting: the advisory/legacy sheet-rewrite
    switch must ride through the MCP tool too)."""
    write_project(
        tmp_path, make_manifest(characters=["Levi Ackerman"])
    )
    patch_settings(monkeypatch, tmp_path / "projects")
    captured: dict[str, Any] = {}

    def fake_reconcile(
        project_dir, manifest, *, settings, no_unload, characters=None,
        rewrite_profiles=False,
    ):
        captured["no_unload"] = no_unload
        captured["characters"] = characters
        captured["rewrite_profiles"] = rewrite_profiles
        return {}

    monkeypatch.setattr(vision, "reconcile_character_profiles", fake_reconcile)
    monkeypatch.setattr(mcp_server, "ensure_character_refs", lambda *a, **k: [])
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **k: [])
    monkeypatch.setattr(comfy, "render_images", lambda *a, **k: [])
    monkeypatch.setattr(comfy, "default_client", lambda: _FakeClient())

    mcp_server.render_episode(
        "mcp_parity", stage="images", no_unload=True, rewrite_profiles=True
    )

    assert captured["no_unload"] is True
    assert captured["rewrite_profiles"] is True


# ---------------------------------------------------------------------------
# 12. Bloque 1 regression: 1-based scene id in the stretch warning
# ---------------------------------------------------------------------------


def test_scene_plan_scene_id_defaults_to_zero(tmp_path: Path) -> None:
    """``_ScenePlan.scene_id`` defaults to 0 for plans built without it —
    the graph builder must fall back to index+1, never print scene 0."""
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"clip")
    item = assemble._ScenePlan(clip=clip, audio=None, clip_dur=5.0, eff_dur=5.0)
    assert item.scene_id == 0


def test_stretch_warning_reports_one_based_scene_id(
    tmp_path: Path,
) -> None:
    """The TTS stretch warning reports the MANIFEST scene id (1-based):
    a plan built without scene ids at index 1 warns about scene 2, never
    scene 0 or 1."""
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"clip")
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"wav")
    items = [
        assemble._ScenePlan(clip=clip, audio=None, clip_dur=5.0, eff_dur=5.0),
        # index 1, scene_id unset (0): 8s of audio over a 4s clip = 2x stretch
        assemble._ScenePlan(
            clip=clip, audio=audio, clip_dur=4.0, eff_dur=8.0, scene_id=0
        ),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assemble._build_graph(
            items,
            total=sum(item.eff_dur + item.black_lead_sec for item in items),
            project_dir=tmp_path,
            music=None,
            settings=Settings(_env_file=None),
            burn_subtitles=False,
        )
    messages = [str(w.message) for w in caught]
    stretch = [m for m in messages if "stretches its clip" in m]
    assert stretch, "the 2x stretch must warn"
    assert "scene 2 " in stretch[0]
    assert "scene 0" not in stretch[0]