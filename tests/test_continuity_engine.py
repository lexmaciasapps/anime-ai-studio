"""FASE A — Continuity Engine suite.

Eliminates visual jumps between consecutive scenes:

1. ``schemas``: optional per-scene continuity fields (``location_id``,
   ``screen_direction``, ``damage_state``, ``continue_from_scene``) plus the
   project-level ``locations`` plate registry (slug -> English empty-environment
   description). Every field is optional with empty/None defaults: old
   manifests must load unchanged.
2. ``comfy.render_environments``: Z-Image-Turbo empty location plates
   (``00_refs/env_<slug>.png``) that NEVER contaminate character casting
   (``refs.find_character_refs`` / ``supervisor._ref_portraits``).
3. Visual chaining: ``_resolve_continuity_frame`` extracts the previous
   scene's last clip frame (or falls back to its keyframe) and both render
   routes (Qwen Edit keyframes, MiniMax H3 Ref2VA clips) upload it as an
   extra reference picture with explicit continuity clauses — never beyond
   the 3-image cap.
4. ``gemini_director``: the plan schema accepts ``locations`` and the scene
   continuity fields; ``plan_to_manifest`` stamps them (sanitizing invalid
   ``continue_from_scene``) and the system prompt documents the engine.
5. CLI/MCP preflight: ``render`` / ``render_episode`` render the environment
   plates before the images stage and top up missing plates on the clips
   stage.

Everything is mocked: no GPU, no network, no model downloads, no ffmpeg.
"""

from __future__ import annotations

import copy
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage
from pydantic import ValidationError
from typer.testing import CliRunner

from studio import cli, comfy, gemini_director, mcp_server, prompts, refs, vision, vram
from studio.config import Settings
from studio.gemini_director import GeminiVideoPlan, plan_to_manifest
from studio.schemas import ProjectManifest

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# Shared fixtures (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None, "comfyui_url": DEAD_COMFYUI_URL}
    values.update(overrides)
    return Settings(**values)


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_scene(**overrides: Any) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "duration_sec": 4.0,
        "narration_text": "the line",
        "image_prompt": "gritty 35mm live-action frame, rain-soaked ruins",
        "motion_prompt": "slow push in, floating dust",
        "camera_movement": "static",
        "sfx_cue": "wind",
    }
    scene.update(overrides)
    return scene


def make_manifest(**overrides: Any) -> dict[str, Any]:
    """Valid manifest dict: 4 scenes summing to 16.0s."""
    manifest: dict[str, Any] = {
        "project_id": "cont_ep",
        "title": "Continuity Episode",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "hook",
        "caption": "Continuity-engine unit-test reel.",
        "hashtags": ["cont", "aigc", "dark_fantasy"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who survives?",
        "characters": [],
        "character_profiles": {},
        "scenes": [
            make_scene(scene_id=scene_id) for scene_id in range(1, 5)
        ],
    }
    manifest.update(overrides)
    return manifest


def make_comfy_mock(
    *, view_content: bytes, save_key: str = "images", save_node: str = "9"
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating upload/prompt/history/view; records every
    workflow submitted to /prompt and the upload count (per suite convention).
    """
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
                            save_node: {
                                save_key: [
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


def fake_ffmpeg_success(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Stand-in for ``subprocess.run``: writes the command's destination file."""
    dest = Path(cmd[-1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"RIFF-fake-wav")
    return subprocess.CompletedProcess(cmd, 0)


def _write_project(tmp_path: Path, data: dict[str, Any], *, name: str = "proj") -> Path:
    project_dir = tmp_path / name
    (project_dir / "00_refs").mkdir(parents=True, exist_ok=True)
    (project_dir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project_dir


def _load_manifest(project_dir: Path) -> ProjectManifest:
    return ProjectManifest.model_validate(
        json.loads((project_dir / "manifest.json").read_text(encoding="utf-8"))
    )


# ---------------------------------------------------------------------------
# 1. schemas: locations registry + per-scene continuity fields
# ---------------------------------------------------------------------------


def test_manifest_locations_default_empty_and_backward_compatible() -> None:
    """Old manifests (no 'locations' key) load unchanged: empty dict default."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.locations == {}


def test_manifest_locations_keys_normalized_and_empty_dropped() -> None:
    data = make_manifest(
        locations={"Dojo Hall": "abandoned dojo", "": "dropped", "Ruined Street!": "rain"}
    )
    manifest = ProjectManifest.model_validate(data)
    assert manifest.locations == {
        "dojo_hall": "abandoned dojo",
        "ruined_street": "rain",
    }


def test_scene_continuity_fields_default_empty() -> None:
    scene = ProjectManifest.model_validate(make_manifest()).scenes[0]
    assert scene.location_id is None
    assert scene.screen_direction is None
    # damage_state now defaults to an empty dict (per-character damage map);
    # damage_for_refs("") keeps the "empty = untouched" contract.
    assert scene.damage_state == {}
    assert scene.damage_for_refs([]) == ""
    assert scene.continue_from_scene is None


def test_scene_location_id_normalized_empty_becomes_none() -> None:
    data = make_manifest()
    data["scenes"][0]["location_id"] = "  Dojo Hall! "
    data["scenes"][1]["location_id"] = ""
    manifest = ProjectManifest.model_validate(data)
    assert manifest.scenes[0].location_id == "dojo_hall"
    assert manifest.scenes[1].location_id is None


def test_scene_screen_direction_accepts_the_six_literals() -> None:
    valid = (
        "left_to_right",
        "right_to_left",
        "toward_camera",
        "away_from_camera",
        "top_down",
        "static",
    )
    for value in valid:
        data = make_manifest()
        data["scenes"][0]["screen_direction"] = value
        scene = ProjectManifest.model_validate(data).scenes[0]
        assert scene.screen_direction == value


def test_scene_screen_direction_rejects_unknown_values() -> None:
    data = make_manifest()
    data["scenes"][0]["screen_direction"] = "diagonal"
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_accepts_backward_reference() -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = 2  # scene 3 continues scene 2
    manifest = ProjectManifest.model_validate(data)
    assert manifest.scenes[2].continue_from_scene == 2


@pytest.mark.parametrize("bad_value", [0, -1])
def test_continue_from_scene_rejects_below_one(bad_value: int) -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = bad_value
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_rejects_self_reference() -> None:
    data = make_manifest()
    data["scenes"][2]["continue_from_scene"] = 3
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


def test_continue_from_scene_rejects_forward_reference() -> None:
    data = make_manifest()
    data["scenes"][0]["continue_from_scene"] = 2
    with pytest.raises(ValidationError):
        ProjectManifest.model_validate(data)


# ---------------------------------------------------------------------------
# 2. comfy: environment plates (constants, discovery, render_environments)
# ---------------------------------------------------------------------------


def test_environment_prompt_constants() -> None:
    assert "{description}" in comfy.ENVIRONMENT_ANCHOR_PROMPT
    assert "zero people" in comfy.ENVIRONMENT_ANCHOR_PROMPT
    assert comfy.ENVIRONMENT_ANCHOR_PROMPT.startswith(
        "Ultra-photorealistic wide establishing landscape photograph"
    )
    # ENV_SAFE_NEGATIVE extends the v2v safe negative with people blockers,
    # the scene-noun word-trap blockers (adult_gon_vs_meruem v5: "zero
    # shacks, zero signs" grew shacks and signs on the plate) and the
    # static-VFX blockers (asta_yuno_vs_licht_canon: plates grew "neon
    # puddles"/"energy beams" the location never asked for).
    assert comfy.ENV_SAFE_NEGATIVE.startswith(comfy.V2V_SAFE_NEGATIVE)
    for blocker in (
        "person",
        "human",
        "character",
        "crowd",
        "portrait",
        "silhouette",
        "shack",
        "sign",
        "signboard",
        "hut",
        "bush",
        "shrub",
        "neon puddles",
        "glowing paint",
        "energy beam",
        "laser beam",
    ):
        assert blocker in comfy.ENV_SAFE_NEGATIVE
    assert comfy.ENV_SAFE_NEGATIVE.endswith(
        "shack, sign, signboard, hut, bush, shrub, "
        "neon puddles, glowing paint, energy beam, laser beam"
    )


def test_find_environment_image_png_then_jpg_then_none(tmp_path: Path) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir()
    assert comfy._find_environment_image(tmp_path, "dojo_hall") is None
    (refs_dir / "env_dojo_hall.jpg").write_bytes(png_bytes())
    assert comfy._find_environment_image(tmp_path, "dojo_hall") == (
        refs_dir / "env_dojo_hall.jpg"
    )
    (refs_dir / "env_dojo_hall.png").write_bytes(png_bytes())
    assert comfy._find_environment_image(tmp_path, "dojo_hall") == (
        refs_dir / "env_dojo_hall.png"
    )
    # None/empty location id never resolves a plate.
    assert comfy._find_environment_image(tmp_path, None) is None
    assert comfy._find_environment_image(tmp_path, "") is None


def test_render_environments_renders_z_image_plate_per_location(
    tmp_path: Path,
) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo at dusk"}),
        name="env_render",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )

    assert [r.status for r in results] == ["rendered"]
    assert results[0].name == "dojo_hall"
    assert results[0].path == project / "00_refs" / "env_dojo_hall.png"
    assert (project / "00_refs" / "env_dojo_hall.png").is_file()
    # Z-Image-Turbo route at the 9:16 plate size, description in the prompt.
    sent = state["workflows"][0]
    latent = comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")
    assert len(latent) == 1
    assert sent[latent[0]]["inputs"]["width"] == 720
    assert sent[latent[0]]["inputs"]["height"] == 1280
    positive, negative = comfy.z_image_text_encode_nodes(sent)
    assert "abandoned wooden dojo at dusk" in sent[positive]["inputs"]["text"]
    assert sent[negative]["inputs"]["text"]


def test_render_environments_honors_16_9_aspect(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(
            aspect_ratio="16:9", locations={"Dojo Hall": "abandoned wooden dojo"}
        ),
        name="env_wide",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    latent = comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")
    assert sent[latent[0]]["inputs"]["width"] == 1280
    assert sent[latent[0]]["inputs"]["height"] == 720


def test_render_environments_appends_color_atmosphere(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(
            color_atmosphere="warm amber sunset haze",
            locations={"Dojo Hall": "abandoned wooden dojo"},
        ),
        name="env_atmo",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    positive, _negative = comfy.z_image_text_encode_nodes(sent)
    assert "Color atmosphere: warm amber sunset haze." in sent[positive]["inputs"]["text"]


def test_strip_2d_style_tokens_removes_style_words() -> None:
    """2D-leak guard (asta_yuno_vs_licht_canon): color_atmosphere style words
    ("anime", "cel-shaded") leak 2D rendering into the photorealistic plates;
    the tokens vanish while the real light/color words stay."""
    assert comfy._strip_2d_style_tokens(
        "anime teal grading, cel-shaded rim light"
    ) == "teal grading, rim light"
    assert comfy._strip_2d_style_tokens(
        "manga ink sky and 2D poster light"
    ) == "ink sky and poster light"
    # Case-insensitive, both cel-shaded spellings, bare token -> empty.
    assert comfy._strip_2d_style_tokens("Cel-Shaded highlights") == "highlights"
    assert comfy._strip_2d_style_tokens("cel shaded haze") == "haze"
    assert comfy._strip_2d_style_tokens("anime") == ""
    # Positive descriptions pass through untouched.
    assert comfy._strip_2d_style_tokens("warm amber sunset haze") == (
        "warm amber sunset haze"
    )


def test_render_environments_strips_2d_tokens_from_color_atmosphere(
    tmp_path: Path,
) -> None:
    """The plate prompt never sees the 2D style words: the atmosphere is
    stamped cleaned (the real light/color words survive)."""
    project = _write_project(
        tmp_path,
        make_manifest(
            color_atmosphere="anime cel-shaded teal grading, cold moonlight rim",
            locations={"Dojo Hall": "abandoned wooden dojo"},
        ),
        name="env_2d_strip",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    positive, _negative = comfy.z_image_text_encode_nodes(sent)
    text = sent[positive]["inputs"]["text"]
    assert "cold moonlight rim" in text
    assert "teal grading" in text
    assert "anime" not in text
    assert "cel-shaded" not in text


def test_env_safe_negative_blocks_castles_unless_the_description_asks() -> None:
    """Static-VFX/castle blockers (asta_yuno_vs_licht_canon): a plain plate
    negative blocks medieval/fairytale castles; a location that EXPLICITLY
    asks for a castle must not block the castles it wants (the VFX blockers
    stay unconditional)."""
    plain = comfy._env_safe_negative("a cracked arena of red sand")
    assert "medieval castle" in plain
    assert "fairytale castle" in plain
    assert "energy beam" in plain
    castle = comfy._env_safe_negative("the medieval castle of the Demon Moon")
    assert "medieval castle" not in castle
    assert "fairytale castle" not in castle
    assert castle == comfy.ENV_SAFE_NEGATIVE  # base negative untouched
    assert "energy beam" in castle


def test_strip_negative_noun_clauses_removes_scene_nouns() -> None:
    """Word-trap fix (adult_gon_vs_meruem v5: "zero shacks, zero signs" grew
    shacks and signs on the plate): every zero/no/without + scene-noun clause
    goes — list items vanish whole, inline phrases vanish WITH their dangling
    connector — while everything that EXISTS stays."""
    # List-style clauses vanish whole.
    assert comfy._strip_negative_noun_clauses(
        "a cracked arena of red sand, zero buildings, no trees, overcast sky"
    ) == "a cracked arena of red sand, overcast sky"
    # The v5 trap verbatim.
    assert comfy._strip_negative_noun_clauses(
        "a dusty mountain road, zero shacks, zero signs"
    ) == "a dusty mountain road"
    assert comfy._strip_negative_noun_clauses(
        "rolling hills, no grass, no bushes, morning fog"
    ) == "rolling hills, morning fog"
    # Inline phrases vanish with their dangling connector.
    assert comfy._strip_negative_noun_clauses(
        "a desert with zero buildings under a clean sky"
    ) == "a desert under a clean sky"
    # A negation that ends the description leaves no dangling connector.
    assert comfy._strip_negative_noun_clauses(
        "a cracked arena of red sand with zero buildings"
    ) == "a cracked arena of red sand"
    # "without" is caught too.
    assert comfy._strip_negative_noun_clauses(
        "a neon alley, without signs, steam rising"
    ) == "a neon alley, steam rising"
    # People blockers are scene nouns as well (the template's own "zero
    # people" stays — the strip only ever touches the description).
    assert comfy._strip_negative_noun_clauses(
        "an empty station platform, no people, flickering lights"
    ) == "an empty station platform, flickering lights"


def test_strip_negative_noun_clauses_keeps_positive_descriptions() -> None:
    """Positive descriptions of what EXISTS are never touched."""
    positive = (
        "a neon-lit Tokyo alley, steam rising from grates, rain-slick "
        "asphalt, distant pagoda silhouette"
    )
    assert comfy._strip_negative_noun_clauses(positive) == positive
    # Words that merely CONTAIN a trap noun are safe ("no signal" is not a
    # scene noun; "signs" only traps with zero/no/without in front).
    assert comfy._strip_negative_noun_clauses(
        "a quiet signal tower on the ridge at dawn"
    ) == "a quiet signal tower on the ridge at dawn"


def test_render_environments_strips_negative_traps_from_plate_prompt(
    tmp_path: Path,
) -> None:
    """Integration: the plate prompt carries ONLY what exists — the negated
    scene nouns never reach the image model — while the template's own
    proven-safe "zero people and zero characters" blocker stays."""
    project = _write_project(
        tmp_path,
        make_manifest(
            locations={
                "Arena": (
                    "a cracked arena of red sand, zero buildings, no trees, "
                    "overcast sky"
                )
            }
        ),
        name="env_strip",
    )
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    sent = state["workflows"][0]
    positive, _negative = comfy.z_image_text_encode_nodes(sent)
    text = sent[positive]["inputs"]["text"]
    assert "a cracked arena of red sand, overcast sky" in text
    assert "zero buildings" not in text
    assert "no trees" not in text
    # The anchor template's own people blocker is proven safe (ENV_SAFE_NEGATIVE
    # blocks every people token) and is never stripped.
    assert "zero people" in text


def test_render_environments_skips_existing_unless_force(tmp_path: Path) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="env_skip",
    )
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client
    )
    assert [r.status for r in results] == ["skipped"]
    assert results[0].detail == "environment anchor exists"
    assert state["prompts"] == 0  # nothing re-rendered

    results = comfy.render_environments(
        project, manifest, settings=make_settings(), client=client, force=True
    )
    assert [r.status for r in results] == ["rendered"]
    assert state["prompts"] == 1


def test_environment_plates_never_contaminate_character_casting(
    tmp_path: Path,
) -> None:
    """``env_*.png`` plates are invisible to casting: find_character_refs
    probes exact character patterns only, and _ref_portraits globs
    ``*_real.*`` only."""
    from studio import supervisor

    project = _write_project(
        tmp_path,
        make_manifest(
            characters=["Levi"], locations={"Dojo Hall": "abandoned wooden dojo"}
        ),
        name="env_cast",
    )
    manifest = _load_manifest(project)
    client, _state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    comfy.render_environments(project, manifest, settings=make_settings(), client=client)
    refs_dir = project / "00_refs"
    assert (refs_dir / "env_dojo_hall.png").is_file()
    (refs_dir / "levi_real.png").write_bytes(png_bytes())
    (refs_dir / "levi.jpg").write_bytes(png_bytes())

    found = refs.find_character_refs(refs_dir, "levi")
    assert {p.name for p in found} <= {"levi_real.png", "levi.jpg"}
    assert not any(p.name.startswith("env_") for p in found)
    portraits = supervisor._ref_portraits(project)
    assert [(slug, path.name) for slug, path in portraits] == [("levi", "levi_real.png")]


# ---------------------------------------------------------------------------
# 3. comfy: continuity frame extraction + resolution
# ---------------------------------------------------------------------------


def test_extract_last_frame_runs_the_sseof_ffmpeg_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    dest = tmp_path / "last.png"
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        recorded.append(cmd)
        Path(cmd[-1]).write_bytes(png_bytes())
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(comfy.subprocess, "run", fake_run)
    result = comfy._extract_last_frame(clip, dest)
    assert result == dest
    assert dest.is_file()
    assert recorded == [
        ["ffmpeg", "-y", "-sseof", "-0.15", "-i", str(clip), "-frames:v", "1", str(dest)]
    ]


def test_extract_last_frame_fail_soft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "scene_01.mp4"
    clip.write_bytes(b"fake-mp4")
    dest = tmp_path / "last.png"

    def boom(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(comfy.subprocess, "run", boom)
    assert comfy._extract_last_frame(clip, dest) is None

    # A missing clip never even invokes ffmpeg.
    missing = tmp_path / "nope.mp4"
    assert comfy._extract_last_frame(missing, dest) is None


def _continuity_project(tmp_path: Path, **scene_overrides: Any) -> tuple[Path, Any]:
    """Project whose scene 2 continues scene 1 (clip + keyframe on disk)."""
    project = tmp_path / "cont"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    (project / "02_clips").mkdir()
    (project / "02_clips" / "scene_01.mp4").write_bytes(b"fake-mp4")
    data = make_manifest()
    data["scenes"][0].update(
        {
            "clip_path": "02_clips/scene_01.mp4",
            "image_path": "01_images/scene_01.png",
        }
    )
    data["scenes"][1].update(
        {
            "continue_from_scene": 1,
            **{k: v for k, v in scene_overrides.items() if v is not None},
        }
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return project, ProjectManifest.model_validate(data)


def test_resolve_continuity_frame_prefers_previous_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _continuity_project(tmp_path)
    scene = manifest.scenes[1]
    calls: list[tuple[Path, Path]] = []

    def fake_extract(clip_path: Path, dest: Path) -> Path | None:
        calls.append((clip_path, dest))
        dest.write_bytes(png_bytes())
        return dest

    monkeypatch.setattr(comfy, "_extract_last_frame", fake_extract)
    with comfy.TemporaryDirectory() as tmp_dir:
        result = comfy._resolve_continuity_frame(
            project, manifest, scene, temp_dir=Path(tmp_dir)
        )
    assert result is not None
    assert result.name == "cont_01.png"
    assert calls == [(project / "02_clips" / "scene_01.mp4", result)]


def test_resolve_continuity_frame_falls_back_to_previous_keyframe(
    tmp_path: Path,
) -> None:
    project, manifest = _continuity_project(tmp_path)
    (project / "02_clips" / "scene_01.mp4").unlink()  # clip gone, keyframe stays
    scene = manifest.scenes[1]
    with comfy.TemporaryDirectory() as tmp_dir:
        result = comfy._resolve_continuity_frame(
            project, manifest, scene, temp_dir=Path(tmp_dir)
        )
    assert result == project / "01_images" / "scene_01.png"


def test_resolve_continuity_frame_none_cases(tmp_path: Path) -> None:
    project, manifest = _continuity_project(tmp_path)
    with comfy.TemporaryDirectory() as tmp_dir:
        temp = Path(tmp_dir)
        # No continue_from_scene at all.
        plain = manifest.scenes[0]
        assert comfy._resolve_continuity_frame(project, manifest, plain, temp_dir=temp) is None
        # Self/forward reference (defensive: the schema rejects these, but the
        # helper must never chain into the future).
        self_ref = manifest.scenes[1].model_construct(
            **{**manifest.scenes[1].model_dump(), "scene_id": 2, "continue_from_scene": 2}
        )
        assert comfy._resolve_continuity_frame(project, manifest, self_ref, temp_dir=temp) is None
        # Previous scene does not exist.
        ghost = manifest.scenes[1].model_construct(
            **{**manifest.scenes[1].model_dump(), "scene_id": 2, "continue_from_scene": 9}
        )
        assert comfy._resolve_continuity_frame(project, manifest, ghost, temp_dir=temp) is None
        # Previous scene has neither clip nor keyframe on disk.
        stripped = manifest.model_construct(
            **{
                **manifest.model_dump(),
                "scenes": [
                    manifest.scenes[0].model_construct(
                        **{**manifest.scenes[0].model_dump(), "clip_path": None,
                           "image_path": None}
                    ),
                    *manifest.scenes[1:],
                ],
            }
        )
        assert (
            comfy._resolve_continuity_frame(
                project, stripped, stripped.scenes[1], temp_dir=temp
            )
            is None
        )


# ---------------------------------------------------------------------------
# 4. comfy: Ref2VA clip prompt clauses (unit level)
# ---------------------------------------------------------------------------


def _ref2va_scene(**overrides: Any) -> Any:
    return comfy.Scene.model_construct(
        **{**make_scene(scene_id=1, duration_sec=2.5), **overrides}
    )


def test_ref2va_prompt_injects_text_only_continuity_clauses() -> None:
    """Ghost-cut fix: continuity rides TEXT-ONLY — damage + screen direction
    pin the contract into the prompt; no previous-shot frame slot exists."""
    scene = _ref2va_scene(
        damage_state="blood on left cheek",
        screen_direction="left_to_right",
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["levi"], env_picture=2)
    assert "Continuity damage state: blood on left cheek." in prompt
    assert "Screen direction axis: left to right." in prompt
    assert "<Picture 2>" in prompt
    assert "empty environment anchor plate" in prompt
    # The previous shot's frame never rides as a <Picture N> slot anymore.
    assert "previous shot reference" not in prompt
    assert "<Picture 3>" not in prompt
    # The regex must not double-wrap angle-bracketed references.
    assert "<<Picture" not in prompt


def test_ref2va_prompt_consumes_per_character_damage_dict() -> None:
    """Dict damage_state: only the entries matching this shot's cast ride."""
    scene = _ref2va_scene(
        damage_state={"levi": "blood on left cheek", "zeke": "burned arm"},
    )
    prompt = comfy._ref2va_clip_prompt(scene, ["levi"])
    assert "Continuity damage state: blood on left cheek." in prompt
    assert "burned arm" not in prompt


def test_ref2va_prompt_identical_without_continuity_fields() -> None:
    scene = _ref2va_scene()
    prompt = comfy._ref2va_clip_prompt(scene, ["levi"])
    for marker in (
        "Continuity damage state",
        "Screen direction axis",
        "previous shot reference",
        "empty environment anchor plate",
    ):
        assert marker not in prompt


# ---------------------------------------------------------------------------
# 5. comfy: Ref2VA clip wiring through render_clips (mocked ComfyUI)
# ---------------------------------------------------------------------------


def _ref2va_project(
    tmp_path: Path,
    *,
    refs: tuple[str, ...] = ("levi", "beast"),
    name: str = "ref2va",
    **scene_data: Any,
) -> tuple[Path, ProjectManifest]:
    project = tmp_path / name
    (project / "00_refs").mkdir(parents=True)
    for slug in refs:
        (project / "00_refs" / f"{slug}_real.png").write_bytes(png_bytes())
    scenes = [
        make_scene(scene_id=1, duration_sec=2.0, character_refs=list(refs)),
        make_scene(scene_id=2, duration_sec=4.5, character_refs=list(refs)),
        make_scene(scene_id=3, duration_sec=4.5),
        make_scene(scene_id=4, duration_sec=5.0),
    ]
    if scene_data:
        scenes[1].update(scene_data)
    # Scene 1 owns the previous-shot assets so continuity resolution can
    # find them through the manifest (not just on disk).
    scenes[0].update(
        {
            "clip_path": "02_clips/scene_01.mp4",
            "image_path": "01_images/scene_01.png",
        }
    )
    data = make_manifest(
        characters=[slug.capitalize() for slug in refs],
        scenes=scenes,
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    (project / "01_images").mkdir(exist_ok=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    return project, ProjectManifest.model_validate(data)


def test_render_clips_ref2va_uploads_env_plate_as_third_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, manifest = _ref2va_project(
        tmp_path,
        name="r2va_env",
        locations={"Dojo Hall": "abandoned wooden dojo"},
    )
    manifest_data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    manifest_data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    manifest_data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(manifest_data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # two portraits + the environment plate
    sent = json.dumps(state["workflows"][0])
    assert "<Picture 3>" in sent
    assert "empty environment anchor plate" in sent


def test_render_clips_ref2va_use_env_plate_false_skips_the_plate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """use_env_plate=False (the leaky 2D / static-VFX escape hatch) keeps the
    environment plate OUT of the Ref2VA clip even when the plate exists on
    disk: no extra upload, no environment anchor clause — the portraits
    render alone."""
    project, _ = _ref2va_project(tmp_path, name="r2va_noenv")
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    data["scenes"][1]["location_id"] = "dojo_hall"
    data["scenes"][1]["use_env_plate"] = False
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # the two portraits, plate NOT uploaded
    sent = json.dumps(state["workflows"][0])
    assert "empty environment anchor plate" not in sent
    assert "<Picture 3>" not in sent


def test_scene_use_env_plate_defaults_true_and_roundtrips() -> None:
    """Old manifests (no use_env_plate key) load with True; an explicit
    False survives a JSON roundtrip."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.scenes[0].use_env_plate is True
    data = make_manifest()
    data["scenes"][0]["use_env_plate"] = False
    pinned = ProjectManifest.model_validate(data)
    assert pinned.scenes[0].use_env_plate is False
    roundtripped = ProjectManifest.model_validate(
        json.loads(pinned.model_dump_json())
    )
    assert roundtripped.scenes[0].use_env_plate is False


def test_render_clips_ref2va_env_plate_only_no_continuity_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ghost-cut fix: even when the previous shot's frame IS resolvable and
    an env plate exists, Ref2VA uploads ONLY the env plate as the extra
    slot — the previous shot's frame never rides as a <Picture N> slot
    (it re-staged the previous composition)."""
    project, _ = _ref2va_project(
        tmp_path,
        name="r2va_cont",
        continue_from_scene=1,
    )
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    (project / "02_clips").mkdir(exist_ok=True)
    (project / "02_clips" / "scene_01.mp4").write_bytes(b"fake-mp4")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)

    def fake_extract(clip_path: Path, dest: Path) -> Path | None:
        dest.write_bytes(png_bytes())
        return dest

    monkeypatch.setattr(comfy, "_extract_last_frame", fake_extract)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 3  # two portraits + the env plate ONLY
    sent = json.dumps(state["workflows"][0])
    assert "<Picture 3>" in sent
    assert "empty environment anchor plate" in sent
    # The previous shot's frame never rides the prompt anymore.
    assert "previous shot reference" not in sent


def test_render_clips_ref2va_env_plate_rides_with_three_portraits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 9-reference Ref2VA budget (was 3): even the maximum schema cast of
    three portraits leaves room for the environment anchor plate, so it rides
    the LAST <Picture N> slot instead of being dropped."""
    project, _ = _ref2va_project(
        tmp_path,
        refs=("levi", "beast", "zeus"),
        name="r2va_cap",
    )
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["locations"] = {"dojo_hall": "abandoned wooden dojo"}
    data["scenes"][1]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 4  # three portraits + the env plate
    sent = json.dumps(state["workflows"][0])
    assert "<Picture 4>" in sent
    assert "empty environment anchor plate" in sent


def test_render_clips_ref2va_without_continuity_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backward compatibility: no locations, no continuity -> two uploads and
    zero new prompt clauses (the historical Ref2VA behavior)."""
    project, manifest = _ref2va_project(tmp_path, name="r2va_plain")
    monkeypatch.setattr(comfy.subprocess, "run", fake_ffmpeg_success)
    client, state = make_comfy_mock(view_content=b"mp4-bytes", save_node="92")

    results = comfy.render_clips(
        project,
        manifest,
        settings=make_settings(),
        client=client,
        scene=2,
        video_backend="minimax_h3_ref2va",
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2
    sent = json.dumps(state["workflows"][0])
    for marker in (
        "Continuity damage state",
        "Screen direction axis",
        "previous shot reference",
        "empty environment anchor plate",
    ):
        assert marker not in sent


# ---------------------------------------------------------------------------
# 6. comfy: Qwen Edit keyframe wiring (single-character + no-character)
# ---------------------------------------------------------------------------


def test_render_images_single_char_ignores_continuity_frame(
    tmp_path: Path,
) -> None:
    """adult_gon_vs_meruem v3 fix: the previous shot's frame NEVER rides as a
    keyframe reference any more — re-staging the previous composition produced
    the double-collage / frozen-pose keyframes. Even with ``continue_from_scene``
    and the previous keyframe on disk, ONLY the cast portrait is uploaded; the
    cumulative damage state still rides in the prompt text."""
    project = tmp_path / "img_cont"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(characters=["Levi"])
    data["scenes"][0]["character_refs"] = ["levi"]
    data["scenes"][0]["image_path"] = "01_images/scene_01.png"
    data["scenes"][1].update(
        {
            "character_refs": ["levi"],
            "continue_from_scene": 1,
            "damage_state": "blood streak on the jaw",
        }
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 1  # portrait ONLY — the previous keyframe is ignored
    prompt = json.dumps(state["workflows"][0])
    assert "Preserve exact lighting" not in prompt
    assert "Visible damage/blood state: blood streak on the jaw." in prompt


def test_render_images_env_plate_wins_over_continuity_frame(
    tmp_path: Path,
) -> None:
    """v3 fix: with ``continue_from_scene`` AND an environment plate on disk,
    the plate is the extra slot — the previous keyframe still never rides."""
    project = tmp_path / "img_cont_env"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    data = make_manifest(characters=["Levi"], locations={"Dojo Hall": "dojo"})
    data["scenes"][0]["character_refs"] = ["levi"]
    data["scenes"][0]["image_path"] = "01_images/scene_01.png"
    data["scenes"][1].update(
        {
            "character_refs": ["levi"],
            "continue_from_scene": 1,
            "location_id": "dojo_hall",
        }
    )
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # portrait + environment plate
    prompt = json.dumps(state["workflows"][0])
    assert (
        "Place the subject inside the exact location, sky, lighting and "
        "color palette shown in picture 2." in prompt
    )
    assert "Preserve exact lighting" not in prompt


def test_render_images_single_char_uploads_env_plate(
    tmp_path: Path,
) -> None:
    """1-character scene with a location plate (no continuity): the plate
    rides as picture 2 with the location clause."""
    project = tmp_path / "img_env"
    (project / "00_refs").mkdir(parents=True)
    (project / "01_images").mkdir()
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    data = make_manifest(characters=["Levi"], locations={"Dojo Hall": "dojo"})
    data["scenes"][0]["character_refs"] = ["levi"]
    data["scenes"][1].update({"character_refs": ["levi"], "location_id": "dojo_hall"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=2
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 2  # portrait + environment plate
    prompt = json.dumps(state["workflows"][0])
    assert (
        "Place the subject inside the exact location, sky, lighting and "
        "color palette shown in picture 2." in prompt
    )


def test_render_images_no_char_with_plate_uses_qwen_edit(
    tmp_path: Path,
) -> None:
    """Environment-only scene with a plate on disk grounds the shot through
    Qwen Edit (plate as picture 1) instead of pure Z-Image T2I."""
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "dojo"}),
        name="img_env_only",
    )
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    data["scenes"][0]["location_id"] = "dojo_hall"
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    manifest = ProjectManifest.model_validate(data)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=1
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 1  # the plate, as picture 1
    sent = state["workflows"][0]
    # adult_gon_vs_meruem v2 fix 1: BOTH Qwen Edit branches now pin the
    # output latent to the reel geometry (this 9:16 manifest -> 720x1280),
    # replacing the historical VAEEncode-follows-the-plate path.
    latent_ids = comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")
    assert len(latent_ids) == 1
    assert sent[latent_ids[0]]["inputs"]["width"] == 720
    assert sent[latent_ids[0]]["inputs"]["height"] == 1280
    positive, _negative = comfy.qwen_text_encode_nodes(sent)
    assert positive  # Qwen Edit text encoder present


def test_render_images_no_char_without_plate_keeps_z_image(
    tmp_path: Path,
) -> None:
    """Backward compatibility: no plate on disk -> the historical Z-Image
    T2I route with zero uploads."""
    project = _write_project(tmp_path, make_manifest(), name="img_zimage")
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    results = comfy.render_images(
        project, manifest, settings=make_settings(), client=client, scene=1
    )

    assert results[0].status == "rendered"
    assert state["uploads"] == 0
    sent = state["workflows"][0]
    assert len(comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")) == 1


# ---------------------------------------------------------------------------
# 7. gemini_director: plan schema, system prompt and manifest stamping
# ---------------------------------------------------------------------------


def _gemini_scene_payload(index: int, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "start_sec": 60.0 + (index - 1) * 3.0,
        "end_sec": 60.0 + index * 3.0,
        "best_frame_sec": 60.0 + (index - 1) * 3.0 + 1.5,
        "character_refs": ["Levi"] if index == 1 else [],
        "visual_hint": "",
        "narration_text": "",
        "subtitle_text": None,
        "voice_instruct": None,
        "image_prompt": "Photorealistic 35mm live-action frame of the ruins",
        "motion_prompt": "slow push-in over the source composition",
        "camera_movement": "push_in",
        "sfx_cue": "wind",
    }
    payload.update(overrides)
    return payload


def _gemini_plan_dict(**overrides: Any) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "anime_series": "Attack on Titan",
        "section_start": "01:00",
        "section_end": "02:20",
        "project_id": "cont_vs_titan",
        "title": "Continuity vs Titan",
        "hook_text_overlay": "The walls fall",
        "caption": "Continuity-engine Gemini test reel.",
        "hashtags": ["aot", "titan", "anime"],
        "music_mood": "dark orchestral",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "Would you join the scouts?",
        "voice_instruct": "deep narrator",
        "characters": ["Levi"],
        "character_profiles": [
            {
                "name": "Levi",
                "gender": "male",
                "age_appearance": "man in his thirties",
                "profile": "black undercut hair, dead flat eyes, survey corps cloak",
            }
        ],
        "scenes": [_gemini_scene_payload(index) for index in range(1, 9)],
    }
    plan.update(overrides)
    return plan


def _planned_segments(plan: GeminiVideoPlan, duration: float = 3.0) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index in range(1, len(plan.scenes) + 1):
        segments.append(
            {
                "index": index,
                "duration_sec": duration,
                "source_clip_path": f"00_source/seg_{index:02d}.mp4",
                "source_frame_path": f"00_source/frame_{index:02d}.png",
                "transcript_hint": "",
            }
        )
    return segments


def test_gemini_location_model_requires_both_fields() -> None:
    location = gemini_director.GeminiLocation(
        location_id="Dojo Hall", description="abandoned dojo"
    )
    assert location.location_id == "Dojo Hall"
    assert location.description == "abandoned dojo"
    with pytest.raises(ValidationError):
        gemini_director.GeminiLocation(location_id="Dojo Hall")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        gemini_director.GeminiLocation(description="orphan")  # type: ignore[call-arg]


def test_gemini_plan_locations_default_empty_and_parse() -> None:
    plan = GeminiVideoPlan.model_validate(_gemini_plan_dict())
    assert plan.locations == []
    plan_with = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            locations=[
                {"location_id": "Dojo Hall", "description": "abandoned wooden dojo"}
            ]
        )
    )
    assert len(plan_with.locations) == 1
    assert plan_with.locations[0].location_id == "Dojo Hall"


def test_gemini_planned_scene_accepts_continuity_fields() -> None:
    plan = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            scenes=[
                _gemini_scene_payload(1),
                _gemini_scene_payload(
                    2,
                    location_id="Dojo Hall",
                    screen_direction="left_to_right",
                    damage_state="blood on left cheek",
                    continue_from_scene=1,
                ),
                *[_gemini_scene_payload(index) for index in range(3, 9)],
            ]
        )
    )
    scene = plan.scenes[1]
    assert scene.location_id == "Dojo Hall"
    assert scene.screen_direction == "left_to_right"
    assert scene.damage_state == "blood on left cheek"
    assert scene.continue_from_scene == 1


def test_plan_json_schema_is_free_of_additional_properties() -> None:
    schema = gemini_director._plan_json_schema()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            assert "additionalProperties" not in node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert "locations" in schema["properties"]


def test_gemini_system_prompt_documents_the_continuity_engine() -> None:
    assert "CONTINUITY ENGINE" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "continue_from_scene" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "location_id" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "damage_state" in gemini_director.GEMINI_SYSTEM_PROMPT
    assert "screen_direction" in gemini_director.GEMINI_SYSTEM_PROMPT


def test_plan_to_manifest_stamps_locations_and_scene_continuity() -> None:
    plan = GeminiVideoPlan.model_validate(
        _gemini_plan_dict(
            locations=[
                {"location_id": "Dojo Hall", "description": "abandoned wooden dojo"}
            ],
            scenes=[
                _gemini_scene_payload(1),
                _gemini_scene_payload(
                    2,
                    location_id="Dojo Hall",
                    screen_direction="left_to_right",
                    damage_state="blood on left cheek",
                    continue_from_scene=1,
                ),
                # Self-reference: sanitized to None.
                _gemini_scene_payload(3, continue_from_scene=3),
                # Below one: sanitized to None.
                _gemini_scene_payload(4, continue_from_scene=0),
                # Valid backward reference: kept.
                _gemini_scene_payload(5, continue_from_scene=2),
                *[_gemini_scene_payload(index) for index in range(6, 9)],
            ],
        )
    )
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="cont_vs_titan",
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert manifest.locations == {"dojo_hall": "abandoned wooden dojo"}
    assert manifest.scenes[1].location_id == "dojo_hall"
    assert manifest.scenes[1].screen_direction == "left_to_right"
    assert manifest.scenes[1].damage_state == "blood on left cheek"
    assert manifest.scenes[1].continue_from_scene == 1
    assert manifest.scenes[2].continue_from_scene is None
    assert manifest.scenes[3].continue_from_scene is None
    assert manifest.scenes[4].continue_from_scene == 2
    # Scenes without continuity data stay at the schema defaults.
    assert manifest.scenes[0].location_id is None
    assert manifest.scenes[0].damage_state == ""


def test_plan_to_manifest_without_locations_stamps_empty_registry() -> None:
    plan = GeminiVideoPlan.model_validate(_gemini_plan_dict())
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="cont_plain",
        language="en",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert manifest.locations == {}
    assert all(scene.continue_from_scene is None for scene in manifest.scenes)


# ---------------------------------------------------------------------------
# 8. prompts: studio new documents the optional continuity fields
# ---------------------------------------------------------------------------


def test_director_prompt_documents_continuity_fields() -> None:
    for field in (
        "location_id",
        "screen_direction",
        "damage_state",
        "continue_from_scene",
    ):
        assert field in prompts.DIRECTOR_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 9. CLI / MCP preflight: environment plates before images, top-up on clips
# ---------------------------------------------------------------------------


def _patch_render_mocks(
    monkeypatch: pytest.MonkeyPatch, calls: list[tuple]
) -> None:
    """CLI render mocks recording environments/images/clips order."""
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings())
    monkeypatch.setattr(cli, "_comfy_preflight", lambda settings: None)
    monkeypatch.setattr(cli.vram, "unload_strata", lambda **kw: None)
    monkeypatch.setattr(cli.vram, "free_comfyui", lambda **kw: None)
    monkeypatch.setattr(
        comfy, "default_client", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        cli,
        "ensure_character_refs",
        lambda chars, *a, **kw: calls.append(("ensure",)) or [],
    )
    monkeypatch.setattr(
        vision,
        "reconcile_character_profiles",
        lambda *a, **kw: calls.append(("reconcile",)) or {},
    )
    monkeypatch.setattr(comfy, "cast_characters", lambda *a, **kw: calls.append(("cast",)) or [])
    monkeypatch.setattr(
        comfy,
        "render_environments",
        lambda *a, **kw: calls.append(("environments",)) or [],
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **k: calls.append(("images",)) or []
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append(("clips",)) or []
    )


def test_cli_render_images_stage_renders_environments_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="cli_env",
    )
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) in calls
    assert calls.index(("environments",)) < calls.index(("images",))


def test_cli_render_clips_stage_tops_up_missing_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stage=clips renders the plates ONLY when some env plate is missing,
    always without force (existing plates are never re-rendered)."""
    project = _write_project(
        tmp_path,
        make_manifest(locations={"Dojo Hall": "abandoned wooden dojo"}),
        name="cli_env_clips",
    )
    calls: list[tuple] = []
    captured: dict[str, Any] = {}

    def fake_render_environments(*args: Any, **kwargs: Any) -> list:
        calls.append(("environments",))
        captured.update(kwargs)
        return []

    _patch_render_mocks(monkeypatch, calls)
    monkeypatch.setattr(comfy, "render_environments", fake_render_environments)

    # Missing plate -> called with force=False.
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) in calls
    assert captured.get("force") is False

    # Plate present -> no environment pass at all.
    calls.clear()
    captured.clear()
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "clips", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) not in calls


def test_cli_render_without_locations_skips_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _write_project(tmp_path, make_manifest(), name="cli_noenv")
    calls: list[tuple] = []
    _patch_render_mocks(monkeypatch, calls)
    result = CliRunner().invoke(
        cli.app,
        ["render", str(project), "--stage", "images", "--no-unload", "--no-web-refs"],
    )
    assert result.exit_code == 0, result.output
    assert ("environments",) not in calls
    assert ("images",) in calls


def _patch_mcp_mocks(
    monkeypatch: pytest.MonkeyPatch, projects: Path, calls: list[tuple]
) -> None:
    """MCP render_episode mocks (mirrors the CLI harness)."""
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
        comfy,
        "render_environments",
        lambda *a, **kw: calls.append(("environments",)) or [],
    )
    monkeypatch.setattr(
        comfy, "render_images", lambda *a, **k: calls.append(("images",)) or []
    )
    monkeypatch.setattr(
        comfy, "render_clips", lambda *a, **k: calls.append(("clips",)) or []
    )


def test_mcp_render_episode_images_stage_renders_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "00_refs").mkdir(parents=True)
    data = make_manifest(project_id="ep1", locations={"Dojo Hall": "dojo"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls: list[tuple] = []
    _patch_mcp_mocks(monkeypatch, projects, calls)

    mcp_server.render_episode("ep1", stage="images", no_unload=True, auto_qa=False)

    assert ("environments",) in calls
    assert calls.index(("environments",)) < calls.index(("images",))


def test_mcp_render_episode_clips_stage_tops_up_missing_plates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "00_refs").mkdir(parents=True)
    data = make_manifest(project_id="ep1", locations={"Dojo Hall": "dojo"})
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    calls: list[tuple] = []
    _patch_mcp_mocks(monkeypatch, projects, calls)

    # Missing plate -> environment pass runs.
    mcp_server.render_episode("ep1", stage="clips", no_unload=True, auto_qa=False)
    assert ("environments",) in calls

    # Plate present -> no environment pass.
    calls.clear()
    (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
    mcp_server.render_episode("ep1", stage="clips", no_unload=True, auto_qa=False)
    assert ("environments",) not in calls


# ---------------------------------------------------------------------------
# 10. FASE B: env-plate prompt anchor, depth-ControlNet keyframes, CLI --previs
# ---------------------------------------------------------------------------

#: The SHIPPED depth-ControlNet workflow (Z-Image-Turbo + ImageScale +
#: ModelPatchLoader + QwenImageDiffsynthControlnet), loaded from the repo so
#: the patcher is tested against the real graph, not only a synthetic one.
REAL_DEPTH_WORKFLOW = (
    Path(__file__).resolve().parents[1] / "workflows" / "depth_control_api.json"
)


def _depth_control_workflow() -> dict[str, Any]:
    """Synthetic ControlNet Depth workflow (API format, structural only).

    Mirrors the shape every real depth workflow shares: a depth ``LoadImage``
    (identified by its ``_meta.title``), ``ControlNetApplyAdvanced`` between
    the CLIP text encoders and the ``KSampler``, an ``EmptySD3LatentImage``
    and a save node — zero hard-coded ids the patcher may rely on.
    """
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "sd21-unet.safetensors"}},
        "2": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "positive"},
            "inputs": {"text": "", "clip": ["9", 0]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "_meta": {"title": "negative"},
            "inputs": {"text": "", "clip": ["9", 0]},
        },
        "4": {
            "class_type": "LoadImage",
            "_meta": {"title": "Depth Map"},
            "inputs": {"image": "old_depth.png"},
        },
        "5": {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": "control-net.safetensors"},
        },
        "6": {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "positive": ["2", 0],
                "negative": ["3", 0],
                "control_net": ["5", 0],
                "image": ["4", 0],
                "strength": 0.4,
            },
        },
        "7": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {"width": 512, "height": 512, "batch_size": 1},
        },
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["7", 0],
                "seed": 11,
                "steps": 20,
                "cfg": 6.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
            },
        },
        "9": {"class_type": "CLIPLoader", "inputs": {"clip_name": "clip.safetensors"}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["11", 0]}},
        "11": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
        "12": {"class_type": "SaveImage", "inputs": {"filename_prefix": "previs", "images": ["10", 0]}},
    }


def _stage_depth_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workflow: dict[str, Any]
) -> Path:
    """Stage a synthetic depth workflow JSON and point ``depth_control_workflow_path`` at it."""
    wf_path = tmp_path / "depth_control_api.json"
    wf_path.write_text(json.dumps(workflow), encoding="utf-8")
    monkeypatch.setattr(comfy, "depth_control_workflow_path", lambda: wf_path)
    return wf_path


class TestDepthControlWorkflowPatcher:
    """``patch_depth_control_workflow`` is structural: title-traced depth
    LoadImage, polarity-traced CLIP encoders, latent resize, seed, optional
    strength — and NEVER mutates the workflow it receives."""

    def test_patches_without_mutating_original(self) -> None:
        original = _depth_control_workflow()
        frozen = copy.deepcopy(original)
        patched = comfy.patch_depth_control_workflow(
            original,
            depth_image="upload_7.png",
            prompt="a rainy dojo at dawn",
            negative_prompt="blurry, low quality",
            width=720,
            height=1280,
            seed=4242,
            strength=0.75,
        )
        assert original == frozen  # deepcopy discipline: the input is untouched
        assert patched is not original
        # depth LoadImage located by title, fed the uploaded depth map
        depth_id = comfy.find_nodes_by_title(patched, "Depth Map")[0]
        assert patched[depth_id]["inputs"]["image"] == "upload_7.png"
        # CLIP encoders patched through ControlNetApplyAdvanced
        assert patched["2"]["inputs"]["text"] == "a rainy dojo at dawn"
        assert patched["3"]["inputs"]["text"] == "blurry, low quality"
        # latent resized to the reel geometry
        assert patched["7"]["inputs"]["width"] == 720
        assert patched["7"]["inputs"]["height"] == 1280
        # seed + strength
        assert patched["8"]["inputs"]["seed"] == 4242
        assert patched["6"]["inputs"]["strength"] == 0.75

    def test_strength_none_keeps_workflow_strength(self) -> None:
        patched = comfy.patch_depth_control_workflow(
            _depth_control_workflow(),
            depth_image="d.png",
            prompt="p",
            negative_prompt="n",
            width=512,
            height=512,
            seed=1,
        )
        assert patched["6"]["inputs"]["strength"] == 0.4

    def test_depth_node_falls_back_to_single_load_image(self) -> None:
        """No title match -> the unique LoadImage node is the depth input."""
        workflow = _depth_control_workflow()
        workflow["4"]["_meta"] = {"title": "reference plate"}
        patched = comfy.patch_depth_control_workflow(
            workflow,
            depth_image="d.png",
            prompt="p",
            negative_prompt="n",
            width=64,
            height=64,
            seed=2,
        )
        assert patched["4"]["inputs"]["image"] == "d.png"

    def test_plain_control_net_apply_traces_conditioning(self) -> None:
        """The simpler ControlNetApply (single 'conditioning' input) also
        traces to the CLIP encoders without error."""
        workflow = _depth_control_workflow()
        workflow["6"] = {
            "class_type": "ControlNetApply",
            "inputs": {
                "conditioning": ["2", 0],
                "control_net": ["5", 0],
                "image": ["4", 0],
                "strength": 0.5,
            },
        }
        workflow["8"]["inputs"]["positive"] = ["6", 0]
        workflow["8"]["inputs"]["negative"] = ["6", 0]
        patched = comfy.patch_depth_control_workflow(
            workflow,
            depth_image="d.png",
            prompt="pos",
            negative_prompt="neg",
            width=64,
            height=64,
            seed=3,
            strength=0.6,
        )
        assert patched["6"]["inputs"]["strength"] == 0.6
        assert patched["2"]["inputs"]["text"] in ("pos", "neg")


class TestRealDepthControlWorkflow:
    """The SHIPPED ``workflows/depth_control_api.json`` (Z-Image-Turbo +
    ImageScale + ModelPatchLoader + QwenImageDiffsynthControlnet, CLIP
    encoders wired straight into the KSampler) patches correctly at 16:9
    with the full model patch and strength 0.65 — the input is never
    mutated."""

    def test_real_workflow_patches_at_16_9(self) -> None:
        original = json.loads(REAL_DEPTH_WORKFLOW.read_text(encoding="utf-8"))
        frozen = copy.deepcopy(original)
        patched = comfy.patch_depth_control_workflow(
            original,
            depth_image="upload_depth.png",
            prompt="a rainy Shibuya alley at night, neon reflections",
            negative_prompt="cartoon, anime, illustration",
            width=1280,
            height=720,
            seed=99,
            strength=0.65,
            model_patch=comfy.DEPTH_MODEL_PATCHES["full"],
        )
        assert original == frozen  # deepcopy discipline: the input is untouched
        assert patched is not original
        # depth LoadImage (title "Depth Map") fed the uploaded depth map
        depth_id = comfy.find_nodes_by_title(patched, "Depth Map")[0]
        assert patched[depth_id]["inputs"]["image"] == "upload_depth.png"
        # the ImageScale fed by the depth LoadImage resized to the 16:9 reel
        # geometry (the raw depth sheet must match the latent, not stay 216x384)
        scale_ids = comfy.find_nodes_by_class(patched, "ImageScale")
        assert len(scale_ids) == 1
        assert comfy._link_target(patched[scale_ids[0]]["inputs"]["image"]) == depth_id
        assert patched[scale_ids[0]]["inputs"]["width"] == 1280
        assert patched[scale_ids[0]]["inputs"]["height"] == 720
        # latent resized to the same 16:9 geometry
        latent_ids = comfy.find_nodes_by_class(patched, "EmptySD3LatentImage")
        assert len(latent_ids) == 1
        assert patched[latent_ids[0]]["inputs"]["width"] == 1280
        assert patched[latent_ids[0]]["inputs"]["height"] == 720
        # ModelPatchLoader switched to the full-quality sheet
        loader_ids = comfy.find_nodes_by_class(patched, "ModelPatchLoader")
        assert len(loader_ids) == 1
        assert patched[loader_ids[0]]["inputs"]["name"] == comfy.DEPTH_MODEL_PATCHES["full"]
        # strength landed on the QwenImageDiffsynthControlnet node
        cn_ids = comfy.find_nodes_by_class(patched, "QwenImageDiffsynthControlnet")
        assert len(cn_ids) == 1
        assert patched[cn_ids[0]]["inputs"]["strength"] == 0.65
        # both CLIP encoders patched (KSampler -> encoders, direct wiring)
        positive, negative = comfy.depth_control_text_encode_nodes(patched)
        assert (
            patched[positive]["inputs"]["text"]
            == "a rainy Shibuya alley at night, neon reflections"
        )
        assert patched[negative]["inputs"]["text"] == "cartoon, anime, illustration"
        # seed landed on the KSampler
        ksampler_id = comfy.find_nodes_by_class(patched, "KSampler")[0]
        assert patched[ksampler_id]["inputs"]["seed"] == 99


class TestRenderOneImageDepthRoute:
    """Environment depth ControlNet activates for non-v2v, character-less
    scenes with the workflow JSON installed, a depth map on disk and
    ``use_depth``; every missing piece degrades cleanly to env-plate Qwen
    Edit / Z-Image. The CHARACTER 2-step depth route is OPT-IN
    (``depth_for_characters``, default OFF — adult_gon_vs_meruem v3: the
    rigid previs cylinders deform dynamic character poses): character
    scenes go directly to the classic Qwen Edit portrait workflow unless
    the caller opts in."""

    def _scene_with_depth_map(self, tmp_path: Path, *, name: str) -> tuple[Path, ProjectManifest]:
        project = _write_project(tmp_path, make_manifest(), name=name)
        manifest = _load_manifest(project)
        scene = manifest.scenes[0]
        scene.previs_depth_path = "00_previs/scene_01_depth.png"
        depth_file = project / "00_previs" / "scene_01_depth.png"
        depth_file.parent.mkdir(parents=True, exist_ok=True)
        depth_file.write_bytes(png_bytes())
        return project, manifest

    def test_depth_route_uploads_map_and_runs_controlnet(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = self._scene_with_depth_map(tmp_path, name="depth_on")
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        path, _ = comfy._render_one_image(project, manifest.scenes[0], make_settings(), client)

        assert path.is_file()
        assert state["uploads"] == 1  # the depth map is the only upload
        sent = state["workflows"][0]
        assert len(comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced")) == 1
        depth_id = comfy.find_nodes_by_title(sent, "Depth Map")[0]
        assert sent[depth_id]["inputs"]["image"] == "upload_1.png"
        assert len(comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")) == 1

    def test_missing_workflow_json_degrades_to_z_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = self._scene_with_depth_map(tmp_path, name="depth_nowf")
        monkeypatch.setattr(comfy, "depth_control_workflow_path", lambda: None)
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        comfy._render_one_image(project, manifest.scenes[0], make_settings(), client)

        assert state["uploads"] == 0
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []
        assert len(comfy.find_nodes_by_class(sent, "EmptySD3LatentImage")) == 1

    def test_missing_depth_file_degrades_to_z_image(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = self._scene_with_depth_map(tmp_path, name="depth_nofile")
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        (project / "00_previs" / "scene_01_depth.png").unlink()  # manifest points nowhere
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        comfy._render_one_image(project, manifest.scenes[0], make_settings(), client)

        assert state["uploads"] == 0
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []

    def test_character_scene_takes_depth_two_step_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OPT-IN route: with ``depth_for_characters=True`` a character
        scene with a depth map takes the 2-step route: step 1 renders the
        depth-locked composition (depth map upload), step 2 re-injects
        identity (base frame as picture 1 + cast portrait as picture 2).
        The final workflow is still Qwen Edit."""
        project = _write_project(
            tmp_path,
            make_manifest(characters=["Levi"]),
            name="depth_chars",
        )
        (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
        data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        data["scenes"][0]["character_refs"] = ["levi"]
        data["scenes"][0]["previs_depth_path"] = "00_previs/scene_01_depth.png"
        (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        depth_file = project / "00_previs" / "scene_01_depth.png"
        depth_file.parent.mkdir(parents=True, exist_ok=True)
        depth_file.write_bytes(png_bytes())
        manifest = ProjectManifest.model_validate(data)
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            manifest=manifest,
            depth_for_characters=True,
        )

        # Step 1 uploads the depth map; step 2 uploads the base frame + the
        # cast portrait.
        assert state["uploads"] == 3
        assert state["prompts"] == 2
        # Step 1: depth ControlNet composition pass.
        step1 = state["workflows"][0]
        assert comfy.find_nodes_by_class(step1, "ControlNetApplyAdvanced")
        # Step 2: Qwen Edit identity pass with base frame + portrait.
        step2 = state["workflows"][1]
        assert comfy.find_nodes_by_class(step2, "TextEncodeQwenImageEditPlus")
        assert len(comfy.find_nodes_by_class(step2, "LoadImage")) == 2
        sent = json.dumps(step2)
        # The offset fidelity anchor names picture 2 (the portrait slot);
        # picture 1 is the depth-locked base frame.
        assert "picture 2's exact face" in sent
        assert "picture 1's exact framing" in sent

    def test_character_scene_default_flag_takes_direct_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """adult_gon_vs_meruem v3 armor: WITHOUT ``depth_for_characters``
        (the default) a character scene with a staged depth map NEVER runs
        the 2-step depth route — the rigid previs cylinders deform dynamic
        character poses, so the scene goes directly to the classic Qwen
        Edit portrait workflow (one upload, one prompt, no ControlNet)."""
        project = _write_project(
            tmp_path,
            make_manifest(characters=["Levi"]),
            name="depth_chars_default_off",
        )
        (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
        data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        data["scenes"][0]["character_refs"] = ["levi"]
        data["scenes"][0]["previs_depth_path"] = "00_previs/scene_01_depth.png"
        (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        depth_file = project / "00_previs" / "scene_01_depth.png"
        depth_file.parent.mkdir(parents=True, exist_ok=True)
        depth_file.write_bytes(png_bytes())
        manifest = ProjectManifest.model_validate(data)
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project, manifest.scenes[0], make_settings(), client, manifest=manifest
        )

        # Classic direct-portrait route: the cast portrait is the only
        # upload, one Qwen Edit prompt, and the depth map never rides.
        assert state["uploads"] == 1
        assert state["prompts"] == 1
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []
        assert comfy.find_nodes_by_class(sent, "TextEncodeQwenImageEditPlus")

    def test_three_character_scene_skips_depth_two_step_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Slot budget: base frame + 3 portraits would overflow
        _MAX_REF_IMAGES, so three-character scenes fall through to the
        classic direct-portrait route (Qwen Edit, no depth pass)."""
        project = _write_project(
            tmp_path,
            make_manifest(characters=["Levi", "Beast", "Zeus"]),
            name="depth_chars3",
        )
        for slug in ("levi", "beast", "zeus"):
            (project / "00_refs" / f"{slug}_real.png").write_bytes(png_bytes())
        data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        data["scenes"][0]["character_refs"] = ["levi", "beast", "zeus"]
        data["scenes"][0]["previs_depth_path"] = "00_previs/scene_01_depth.png"
        (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        depth_file = project / "00_previs" / "scene_01_depth.png"
        depth_file.parent.mkdir(parents=True, exist_ok=True)
        depth_file.write_bytes(png_bytes())
        manifest = ProjectManifest.model_validate(data)
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            manifest=manifest,
            depth_for_characters=True,
        )

        assert state["uploads"] == 3  # the three cast portraits, direct route
        assert state["prompts"] == 1
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []
        assert comfy.find_nodes_by_class(sent, "TextEncodeQwenImageEditPlus")

    def test_use_depth_false_skips_the_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = self._scene_with_depth_map(tmp_path, name="depth_off")
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        comfy._render_one_image(
            project, manifest.scenes[0], make_settings(), client, use_depth=False
        )

        assert state["uploads"] == 0
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []

    def _character_scene_with_depth_map(
        self, tmp_path: Path, *, name: str, scene_overrides: dict[str, Any]
    ) -> tuple[Path, ProjectManifest]:
        """Character scene (cast portrait on disk) with a staged depth map;
        ``scene_overrides`` patches the scene before validation."""
        project = _write_project(
            tmp_path, make_manifest(characters=["Levi"]), name=name
        )
        (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
        data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        data["scenes"][0]["character_refs"] = ["levi"]
        data["scenes"][0]["previs_depth_path"] = "00_previs/scene_01_depth.png"
        data["scenes"][0].update(scene_overrides)
        (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        depth_file = project / "00_previs" / "scene_01_depth.png"
        depth_file.parent.mkdir(parents=True, exist_ok=True)
        depth_file.write_bytes(png_bytes())
        return project, ProjectManifest.model_validate(data)

    def test_face_portrait_shot_type_skips_depth_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Close-up exemptions: face_portrait / macro_detail shots are
        identity frames — the depth pass would fight the face framing, so
        they take the direct portrait route even opted in
        (``depth_for_characters=True``) with a depth map staged."""
        project, manifest = self._character_scene_with_depth_map(
            tmp_path,
            name="depth_exempt_face",
            scene_overrides={"shot_type": "face_portrait"},
        )
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            manifest=manifest,
            depth_for_characters=True,
        )

        assert state["uploads"] == 1  # the cast portrait only, direct route
        assert state["prompts"] == 1
        assert comfy.find_nodes_by_class(state["workflows"][0], "ControlNetApplyAdvanced") == []

    def test_macro_detail_shot_type_skips_depth_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = self._character_scene_with_depth_map(
            tmp_path,
            name="depth_exempt_macro",
            scene_overrides={"shot_type": "macro_detail"},
        )
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            manifest=manifest,
            depth_for_characters=True,
        )

        assert state["uploads"] == 1
        assert state["prompts"] == 1
        assert comfy.find_nodes_by_class(state["workflows"][0], "ControlNetApplyAdvanced") == []

    def test_close_up_image_prompt_skips_depth_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exemption also reads the prompt: 'extreme close-up' / 'close-up'
        anywhere in image_prompt (case-insensitive) keeps the shot off the
        depth route."""
        project, manifest = self._character_scene_with_depth_map(
            tmp_path,
            name="depth_exempt_closeup",
            scene_overrides={
                "image_prompt": "Extreme Close-Up of Levi's determined eyes"
            },
        )
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            manifest=manifest,
            depth_for_characters=True,
        )

        assert state["uploads"] == 1
        assert state["prompts"] == 1
        assert comfy.find_nodes_by_class(state["workflows"][0], "ControlNetApplyAdvanced") == []


class TestDepthModeSelection:
    """``depth_mode`` picks the depth-ControlNet model patch end to end and
    rejects unknown modes with a clear ValueError BEFORE any GPU upload;
    the depth route never activates inside ``v2v_mode``."""

    def test_invalid_depth_mode_raises_before_upload(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project, manifest = TestRenderOneImageDepthRoute()._scene_with_depth_map(
            tmp_path, name="depth_bogus"
        )
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        with pytest.raises(ValueError, match="depth_mode"):
            comfy._render_one_image(
                project, manifest.scenes[0], make_settings(), client, depth_mode="ultra"
            )

        assert state["uploads"] == 0  # failed before touching the GPU

    def test_render_images_invalid_depth_mode_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fail-fast at the public boundary: the ValueError escapes
        render_images instead of being swallowed as a per-scene failure."""
        project, manifest = TestRenderOneImageDepthRoute()._scene_with_depth_map(
            tmp_path, name="depth_bogus2"
        )
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        with pytest.raises(ValueError, match="depth_mode"):
            comfy.render_images(
                project,
                manifest,
                settings=make_settings(),
                client=client,
                depth_mode="ultra",
            )

        assert state["uploads"] == 0

    def test_depth_mode_full_sends_full_model_patch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End-to-end: depth_mode='full' reaches the shipped workflow's
        ModelPatchLoader through _render_one_image -> patcher, and the
        ImageScale rides the 9:16 Z-Image geometry."""
        project, manifest = TestRenderOneImageDepthRoute()._scene_with_depth_map(
            tmp_path, name="depth_full"
        )
        real = json.loads(REAL_DEPTH_WORKFLOW.read_text(encoding="utf-8"))
        _stage_depth_workflow(tmp_path, monkeypatch, real)
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        comfy._render_one_image(
            project, manifest.scenes[0], make_settings(), client, depth_mode="full"
        )

        sent = state["workflows"][0]
        assert state["uploads"] == 1  # the depth map is the only upload
        loader_ids = comfy.find_nodes_by_class(sent, "ModelPatchLoader")
        assert len(loader_ids) == 1
        assert sent[loader_ids[0]]["inputs"]["name"] == comfy.DEPTH_MODEL_PATCHES["full"]
        scale_ids = comfy.find_nodes_by_class(sent, "ImageScale")
        assert len(scale_ids) == 1
        assert sent[scale_ids[0]]["inputs"]["width"] == comfy.Z_IMAGE_WIDTH
        assert sent[scale_ids[0]]["inputs"]["height"] == comfy.Z_IMAGE_HEIGHT

    def test_v2v_mode_never_takes_the_depth_route(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Docstring contract: the depth route activates ONLY outside
        v2v_mode — a v2v scene with a depth map on disk falls through to
        the environment routes without uploading the map."""
        project, manifest = TestRenderOneImageDepthRoute()._scene_with_depth_map(
            tmp_path, name="depth_v2v"
        )
        manifest.v2v_mode = True
        _stage_depth_workflow(tmp_path, monkeypatch, _depth_control_workflow())
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

        comfy._render_one_image(
            project, manifest.scenes[0], make_settings(), client, v2v_mode=True
        )

        assert state["uploads"] == 0  # no depth upload: Z-Image T2I route
        sent = state["workflows"][0]
        assert comfy.find_nodes_by_class(sent, "ControlNetApplyAdvanced") == []


class TestEnvPlatePromptAnchor:
    """The environment-only Qwen Edit branch anchors the plate as picture 1
    with an explicit continuity clause (and appends the QA retry note)."""

    ANCHOR = (
        "Keep the exact location, sky, lighting and color palette shown in picture 1."
    )

    def _env_project(self, tmp_path: Path, *, name: str, image_prompt: str | None = None) -> Path:
        project = _write_project(
            tmp_path, make_manifest(locations={"Dojo Hall": "dojo"}), name=name
        )
        (project / "00_refs" / "env_dojo_hall.png").write_bytes(png_bytes())
        data = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
        data["scenes"][0]["location_id"] = "dojo_hall"
        if image_prompt is not None:
            data["scenes"][0]["image_prompt"] = image_prompt
        (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
        return project

    def test_prompt_anchors_picture_1(self, tmp_path: Path) -> None:
        project = self._env_project(tmp_path, name="env_anchor")
        manifest = _load_manifest(project)
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        results = comfy.render_images(
            project, manifest, settings=make_settings(), client=client, scene=1
        )

        assert results[0].status == "rendered"
        prompt = json.dumps(state["workflows"][0])
        assert self.ANCHOR in prompt

    def test_duplicate_picture_1_clause_is_not_stamped_twice(self, tmp_path: Path) -> None:
        project = self._env_project(
            tmp_path,
            name="env_dedup",
            image_prompt=(
                "Empty hallway at dawn. Keep the exact location, sky, lighting "
                "and color palette shown in picture 1."
            ),
        )
        manifest = _load_manifest(project)
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy.render_images(project, manifest, settings=make_settings(), client=client, scene=1)

        prompt = json.dumps(state["workflows"][0])
        assert prompt.count(self.ANCHOR) == 1

    def test_qa_note_is_appended(self, tmp_path: Path) -> None:
        project = self._env_project(tmp_path, name="env_qa")
        manifest = _load_manifest(project)
        client, state = make_comfy_mock(view_content=png_bytes(), save_node="195")

        comfy._render_one_image(
            project,
            manifest.scenes[0],
            make_settings(),
            client,
            qa_note=", exactly one figure, no extra people",
        )

        prompt = json.dumps(state["workflows"][0])
        assert "exactly one figure, no extra people" in prompt


def test_z_image_prompt_appends_qa_note(tmp_path: Path) -> None:
    """The Z-Image T2I fallback also carries the QA retry note (it used to
    drop it entirely on the environment-only routes)."""
    project = _write_project(tmp_path, make_manifest(), name="zqa_note")
    manifest = _load_manifest(project)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")

    comfy._render_one_image(
        project,
        manifest.scenes[0],
        make_settings(),
        client,
        qa_note=", no text overlays",
    )

    prompt = json.dumps(state["workflows"][0])
    assert "no text overlays" in prompt


class TestCliBuildPrevisFlag:
    """``studio build --previs`` runs the FASE B 3D pre-vis right before the
    images stage; the default (and ``--no-previs``) never touches it."""

    def test_previs_flag_runs_before_images(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _write_project(tmp_path, make_manifest(), name="cli_previs")
        calls: list[tuple] = []
        monkeypatch.setattr(
            cli, "render", lambda project_dir, **kw: calls.append(("render", kw))
        )
        monkeypatch.setattr(
            cli, "build_previs", lambda project_dir, **kw: calls.append(("previs", project_dir))
        )
        result = CliRunner().invoke(
            cli.app,
            ["build", str(project), "--previs", "--stop-after-images", "--no-unload"],
        )
        assert result.exit_code == 0, result.output
        assert [name for name, _ in calls] == ["previs", "render"]
        assert calls[1][1]["stage"] == "images"

    def test_default_skips_previs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = _write_project(tmp_path, make_manifest(), name="cli_noprevis")
        calls: list[tuple] = []
        monkeypatch.setattr(
            cli, "render", lambda project_dir, **kw: calls.append(("render", kw))
        )
        monkeypatch.setattr(
            cli, "build_previs", lambda project_dir, **kw: calls.append(("previs", project_dir))
        )
        result = CliRunner().invoke(
            cli.app,
            ["build", str(project), "--stop-after-images", "--no-unload"],
        )
        assert result.exit_code == 0, result.output
        assert [name for name, _ in calls] == ["render"]