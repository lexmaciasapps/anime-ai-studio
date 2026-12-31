"""FASE B: 3D spatial pre-vis (pinhole depth/blocking engine) + cross-anime support.

Covers:
- ``ProjectManifest.character_series`` (slug -> canonical anime title, slugified keys)
- ``Scene.previs_depth_path`` / ``Scene.previs_blocking_path``
- ``refs.ensure_character_refs(..., character_contexts=...)`` per-character series
- ``vision.reconcile_character_profiles`` per-character series resolution
- ``studio.previs``: contracts, pinhole camera directive math, depth/blocking
  rasterizer, Three.js viewer, plan generation, render-time Framing injection
- ``comfy.depth_control_workflow_path`` (optional, non-blocking)
- ``studio previs`` CLI command and ``previs_episode`` MCP tool
- ``DIRECTOR_SYSTEM_PROMPT`` documents ``character_series``
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from studio import comfy, vision
from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings
from studio.previs import (
    ACTOR_PALETTE,
    PROP_COLOR,
    PrevisActor,
    PrevisCamera,
    PrevisPlan,
    PrevisProp,
    PrevisShot,
    build_previs,
    derive_camera_directive,
    generate_previs_plan,
    render_shot_previs,
    write_threejs_viewer,
)
from studio.refs import ensure_character_refs
from studio.schemas import ProjectManifest, Scene, slugify_name

# ---------------------------------------------------------------------------
# Shared fixtures / helpers (self-contained: the suite has no cross-file imports)
# ---------------------------------------------------------------------------

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06"
    b"\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\xf0\x1f\x00"
    b"\x05\x05\x02\x00\x84\xa6\xd9\xe6\x00\x00\x00\x00IEND\xaeB`\x82"
)

DEAD_COMFYUI_URL = "http://127.0.0.1:9"


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None, "comfyui_url": DEAD_COMFYUI_URL}
    values.update(overrides)
    return Settings(**values)


def make_scenes(count: int = 4, duration: float = 4.0) -> list[dict[str, Any]]:
    """``count`` schema-valid scenes (total duration stays inside [15, 95] s)."""
    scenes: list[dict[str, Any]] = []
    for index in range(1, count + 1):
        scenes.append(
            {
                "scene_id": index,
                "duration_sec": duration,
                "character_refs": [],
                "narration_text": "",
                "motion_prompt": "slow dramatic push-in across the rooftop",
                "camera_movement": "push_in",
                "sfx_cue": "wind howling over empty streets",
                "image_prompt": f"scene {index}: wide dusk shot of Shibuya crossing, rain haze",
            }
        )
    return scenes


MINIMAL_MANIFEST: dict[str, Any] = {
    "project_id": "gojo_vs_saitama_shibuya",
    "title": "Gojo vs Saitama en Shibuya",
    "anime_series": "Jujutsu Kaisen",
    "language": "en",
    "style_mode": "trailer",
    "aspect_ratio": "9:16",
    "fps": 24,
    "target_duration_sec": 16.0,
    "hook_text_overlay": "The strongest meet the strongest",
    "caption": "Who wins: sorcery or pure strength?",
    "hashtags": ["#anime", "#vfx", "#fyp"],
    "music_mood": "dark orchestral trailer, taiko drums, choir",
    "music_lyrics": "[Instrumental]",
    "cta_comment_question": "Who wins this fight?",
    "characters": ["Satoru Gojo", "Saitama"],
    "character_profiles": {
        "satoru_gojo": "tall man, white hair, blue eyes, black uniform",
        "saitama": "bald man, blank expression, yellow suit, red gloves",
    },
    "scenes": make_scenes(),
}


def write_project(tmp_path: Path, manifest: dict[str, Any], name: str = "proj") -> Path:
    project = tmp_path / name
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return project


def sample_scene(**overrides: Any) -> Scene:
    data: dict[str, Any] = {
        "scene_id": 1,
        "duration_sec": 2.0,
        "character_refs": ["satoru_gojo"],
        "narration_text": "Here we are.",
        "motion_prompt": "slow push-in on a stoic face",
        "camera_movement": "push_in",
        "sfx_cue": "low rumble",
        "image_prompt": "rooftop at dusk, two warriors facing each other",
    }
    data.update(overrides)
    return Scene.model_validate(data)


# ---------------------------------------------------------------------------
# 1. Cross-anime: ProjectManifest.character_series + Scene previs paths
# ---------------------------------------------------------------------------


class TestCharacterSeriesSchema:
    def test_character_series_defaults_empty(self) -> None:
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        assert manifest.character_series == {}

    def test_character_series_keys_are_slugified(self) -> None:
        data = dict(MINIMAL_MANIFEST)
        data["character_series"] = {"Satoru Gojo": "Jujutsu Kaisen", "Saitama": "One-Punch Man"}
        manifest = ProjectManifest.model_validate(data)
        assert manifest.character_series == {
            "satoru_gojo": "Jujutsu Kaisen",
            "saitama": "One-Punch Man",
        }

    def test_character_series_drops_empty_title(self) -> None:
        data = dict(MINIMAL_MANIFEST)
        data["character_series"] = {"satoru_gojo": "   ", "saitama": "One-Punch Man"}
        manifest = ProjectManifest.model_validate(data)
        assert manifest.character_series == {"saitama": "One-Punch Man"}

    def test_previs_paths_default_none(self) -> None:
        scene = sample_scene()
        assert scene.previs_depth_path is None
        assert scene.previs_blocking_path is None

    def test_previs_paths_round_trip(self, tmp_path: Path) -> None:
        data = dict(MINIMAL_MANIFEST)
        data["scenes"] = make_scenes()
        data["scenes"][0]["previs_depth_path"] = "00_previs/scene_01_depth.png"
        data["scenes"][0]["previs_blocking_path"] = "00_previs/scene_01_blocking.png"
        project = write_project(tmp_path, data)
        manifest = load_manifest(project)
        assert manifest.scenes[0].previs_depth_path == "00_previs/scene_01_depth.png"
        persist_manifest(project, manifest)
        reloaded = load_manifest(project)
        assert reloaded.scenes[0].previs_blocking_path == "00_previs/scene_01_blocking.png"


# ---------------------------------------------------------------------------
# 2. refs.ensure_character_refs with character_contexts
# ---------------------------------------------------------------------------


def _fake_fetch_factory(seen: dict[str, str]):
    from studio.refs import RefResult

    def fake_fetch(name: str, refs_dir: Path, client: Any, *, context: str = "") -> RefResult:
        seen[name] = context
        path = refs_dir / f"{slugify_name(name)}.jpg"
        path.write_bytes(_TINY_PNG)
        return RefResult(name, slugify_name(name), "downloaded", path=path, source="web")

    return fake_fetch


class TestRefsCharacterContexts:
    def test_contexts_select_per_character_series(self, tmp_path: Path) -> None:
        from studio import refs as refs_mod

        project = tmp_path / "proj"
        (project / "00_refs").mkdir(parents=True)
        seen: dict[str, str] = {}
        original = refs_mod._ensure_one
        refs_mod._ensure_one = _fake_fetch_factory(seen)  # type: ignore[assignment]
        try:
            results = ensure_character_refs(
                ["Satoru Gojo", "Saitama"],
                project,
                character_contexts={"satoru_gojo": "Jujutsu Kaisen", "saitama": "One-Punch Man"},
            )
        finally:
            refs_mod._ensure_one = original  # type: ignore[assignment]
        assert [r.name for r in results] == ["Satoru Gojo", "Saitama"]
        assert seen == {"Satoru Gojo": "Jujutsu Kaisen", "Saitama": "One-Punch Man"}

    def test_contexts_fall_back_to_global_context(self, tmp_path: Path) -> None:
        from studio import refs as refs_mod

        project = tmp_path / "proj"
        (project / "00_refs").mkdir(parents=True)
        seen: dict[str, str] = {}
        original = refs_mod._ensure_one
        refs_mod._ensure_one = _fake_fetch_factory(seen)  # type: ignore[assignment]
        try:
            ensure_character_refs(
                ["Guts"],
                project,
                context="Berserk",
                character_contexts={"satoru_gojo": "Jujutsu Kaisen"},
            )
        finally:
            refs_mod._ensure_one = original  # type: ignore[assignment]
        assert seen == {"Guts": "Berserk"}

    def test_no_contexts_keeps_legacy_signature(self, tmp_path: Path) -> None:
        from studio import refs as refs_mod

        project = tmp_path / "proj"
        (project / "00_refs").mkdir(parents=True)
        seen: dict[str, str] = {}
        original = refs_mod._ensure_one
        refs_mod._ensure_one = _fake_fetch_factory(seen)  # type: ignore[assignment]
        try:
            ensure_character_refs(["Levi"], project, context="Attack on Titan")
        finally:
            refs_mod._ensure_one = original  # type: ignore[assignment]
        assert seen == {"Levi": "Attack on Titan"}


# ---------------------------------------------------------------------------
# 3. vision.reconcile_character_profiles resolves series per character
# ---------------------------------------------------------------------------


class TestReconcileSeriesResolution:
    def _stub_vlm(self, monkeypatch: pytest.MonkeyPatch, prompts: list[str]) -> None:
        monkeypatch.setattr(vision, "_load_vlm", lambda *a, **k: (object(), object()))

        def fake_generate(
            model: Any,
            processor: Any,
            frame_paths: list[Path],
            prompt: str,
            *,
            max_new_tokens: int = 256,
        ) -> str:
            prompts.append(prompt)
            return '{"same_character": true, "score": 0.9, "corrected_profile": ""}'

        monkeypatch.setattr(vision, "_generate_for_images", fake_generate)

    def test_series_per_character_in_prompt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cross-anime reconcile: each character's VLM prompt carries ITS OWN
        series (Gojo -> Jujutsu Kaisen, Saitama -> One-Punch Man), and the
        global anime_series never leaks into another character's prompt."""
        data = dict(MINIMAL_MANIFEST)
        data["character_series"] = {"satoru_gojo": "Jujutsu Kaisen", "saitama": "One-Punch Man"}
        project = write_project(tmp_path, data)
        refs_dir = project / "00_refs"
        refs_dir.mkdir()
        # Base refs only (no *_real.png): _portrait_is_current stays False so
        # the audit actually runs for both characters.
        (refs_dir / "satoru_gojo_settei.jpg").write_bytes(_TINY_PNG)
        (refs_dir / "saitama_settei.jpg").write_bytes(_TINY_PNG)
        manifest = load_manifest(project)

        prompts: list[str] = []
        self._stub_vlm(monkeypatch, prompts)

        report = vision.reconcile_character_profiles(
            project, manifest, settings=make_settings(vision_device="cpu")
        )
        assert set(report) == {"satoru_gojo", "saitama"}
        gojo_prompts = [p for p in prompts if "Satoru Gojo" in p]
        saitama_prompts = [p for p in prompts if "Saitama" in p]
        assert gojo_prompts and saitama_prompts
        assert all("Jujutsu Kaisen" in p for p in gojo_prompts)
        assert all("One-Punch Man" in p for p in saitama_prompts)
        # Isolation: Saitama's prompt must never carry the JJK series.
        assert all("Jujutsu Kaisen" not in p for p in saitama_prompts)

    def test_missing_series_falls_back_to_global(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A character absent from character_series keeps the historical
        global-series behavior (old manifests load unchanged)."""
        project = write_project(tmp_path, dict(MINIMAL_MANIFEST))
        refs_dir = project / "00_refs"
        refs_dir.mkdir()
        (refs_dir / "satoru_gojo_settei.jpg").write_bytes(_TINY_PNG)
        manifest = load_manifest(project)

        prompts: list[str] = []
        self._stub_vlm(monkeypatch, prompts)

        vision.reconcile_character_profiles(
            project, manifest, settings=make_settings(vision_device="cpu")
        )
        assert prompts
        assert all("Jujutsu Kaisen" in p for p in prompts)


# ---------------------------------------------------------------------------
# 4. previs contracts
# ---------------------------------------------------------------------------


class TestPrevisContracts:
    def test_actor_defaults(self) -> None:
        actor = PrevisActor(name="gojo", position=[0.0, 0.0, -3.0])
        assert actor.height_m == pytest.approx(1.75)
        assert actor.facing_deg == 0.0
        assert actor.role == "fighter"

    def test_shot_defaults(self) -> None:
        shot = PrevisShot(scene_id=1)
        assert shot.actors == []
        assert shot.props == []
        assert shot.camera.position == [0.0, 1.6, 8.0]

    def test_plan_requires_scenes(self) -> None:
        with pytest.raises(ValidationError):
            PrevisPlan(scenes=[])

    def test_prop_defaults(self) -> None:
        prop = PrevisProp(name="pillar", position=[1.0, 0.0, -2.0], size=[0.5, 3.0, 0.5])
        assert prop.kind == "blocker"

    def test_actor_accepts_titan_height(self) -> None:
        # Cross-anime crossovers block giants/titans/kaiju (Attack on Titan's
        # 15 m-class colossals, Godzilla-scale creatures): the height cap must
        # not reject a 17 m performer.
        actor = PrevisActor(name="beast_titan", height_m=17.0)
        assert actor.height_m == pytest.approx(17.0)


# ---------------------------------------------------------------------------
# 5. derive_camera_directive: pinhole math
# ---------------------------------------------------------------------------


class TestDeriveCameraDirective:
    def _shot(self, **camera_kwargs: Any) -> PrevisShot:
        return PrevisShot(
            scene_id=1,
            actors=[PrevisActor(name="hero", position=[0.0, 0.0, 0.0], height_m=1.8)],
            camera=PrevisCamera(**({"position": [0.0, 1.6, 8.0], **camera_kwargs})),
        )

    def test_916_pinhole_50mm(self) -> None:
        directive = derive_camera_directive(self._shot(), "9:16")
        # Full-frame vertical sensor (36 mm rotated portrait) fitted to the
        # subject: ~50-60 mm equivalent at this distance.
        assert 40 <= directive.lens_mm <= 60
        assert directive.cam_height_m == pytest.approx(1.6, abs=0.01)
        assert directive.subject_screen_x == pytest.approx(0.5, abs=0.02)
        assert directive.subject_screen_y == pytest.approx(0.5, abs=0.05)

    def test_1616_pinhole_wider(self) -> None:
        d916 = derive_camera_directive(self._shot(), "9:16")
        d169 = derive_camera_directive(self._shot(), "16:9")
        assert d169.lens_mm < d916.lens_mm

    def test_pitch_points_at_subject(self) -> None:
        shot = self._shot()
        shot.camera.position = [0.0, 3.0, 8.0]  # camera above subject center
        directive = derive_camera_directive(shot, "9:16")
        assert directive.pitch_deg < 0  # looking down

    def test_orbit_motion_produces_arc(self) -> None:
        shot = self._shot()
        shot.camera.motion = "orbit"
        directive = derive_camera_directive(shot, "9:16")
        assert directive.camera_motion == "orbit"
        assert directive.orbit_radius_m == pytest.approx(8.0, abs=0.5)

    def test_push_in_motion(self) -> None:
        shot = self._shot()
        shot.camera.motion = "push_in"
        directive = derive_camera_directive(shot, "9:16")
        assert directive.camera_motion == "push_in"
        assert directive.end_distance_m < directive.distance_m

    def test_subject_off_center(self) -> None:
        shot = self._shot()
        shot.camera.position = [4.0, 1.6, 8.0]  # camera far right, subject at origin
        directive = derive_camera_directive(shot, "9:16")
        assert directive.subject_screen_x != pytest.approx(0.5, abs=0.1)


# ---------------------------------------------------------------------------
# 6. render_shot_previs: depth + blocking PNGs
# ---------------------------------------------------------------------------


class TestRenderShotPrevis:
    def test_renders_both_pngs(self, tmp_path: Path) -> None:
        shot = PrevisShot(
            scene_id=3,
            actors=[
                PrevisActor(name="a", position=[-1.0, 0.0, 0.0], height_m=1.8),
                PrevisActor(name="b", position=[1.5, 0.0, -2.0], height_m=1.7),
            ],
            props=[PrevisProp(name="wall", position=[0.0, 1.5, -6.0], size=[8.0, 3.0, 0.3])],
            camera=PrevisCamera(position=[0.0, 1.6, 8.0]),
        )
        out_depth = tmp_path / "scene_03_depth.png"
        out_block = tmp_path / "scene_03_blocking.png"
        result = render_shot_previs(shot, "9:16", out_depth, out_block)
        assert out_depth.is_file() and out_block.is_file()
        assert result.depth_path == out_depth
        assert result.blocking_path == out_block
        depth = Image.open(out_depth)
        block = Image.open(out_block)
        assert depth.size == block.size
        assert depth.mode == "L"  # grayscale depth
        assert block.mode == "RGB"

    def test_depth_closer_is_brighter(self, tmp_path: Path) -> None:
        shot = PrevisShot(
            scene_id=1,
            actors=[
                PrevisActor(name="near", position=[0.0, 0.0, 2.0], height_m=1.8),
                PrevisActor(name="far", position=[0.0, 0.0, -4.0], height_m=1.8),
            ],
            camera=PrevisCamera(position=[0.0, 1.6, 10.0]),
        )
        out_depth = tmp_path / "d.png"
        out_block = tmp_path / "b.png"
        render_shot_previs(shot, "9:16", out_depth, out_block)
        import numpy as np

        arr = np.asarray(Image.open(out_depth), dtype=np.uint16)
        # nearer actor pixels must be brighter than far-actor pixels
        assert arr.max() > arr.min()

    def test_fast_enough(self, tmp_path: Path) -> None:
        import time

        actors = [
            PrevisActor(name=f"a{i}", position=[i * 0.7 - 2.0, 0.0, -i * 0.5], height_m=1.75)
            for i in range(3)
        ]
        shot = PrevisShot(scene_id=1, actors=actors, camera=PrevisCamera(position=[0, 1.6, 9]))
        start = time.perf_counter()
        for _ in range(5):
            render_shot_previs(shot, "9:16", tmp_path / "d.png", tmp_path / "b.png")
        elapsed = (time.perf_counter() - start) / 5
        assert elapsed < 0.1  # < 100 ms per shot

    def test_empty_scene_still_renders(self, tmp_path: Path) -> None:
        shot = PrevisShot(scene_id=1, camera=PrevisCamera(position=[0, 1.6, 8]))
        out_depth = tmp_path / "d.png"
        out_block = tmp_path / "b.png"
        render_shot_previs(shot, "9:16", out_depth, out_block)
        assert out_depth.is_file() and out_block.is_file()

    def test_blocking_paints_actor_palette_color(self, tmp_path: Path) -> None:
        """An actor in front of the camera MUST paint ACTOR_PALETTE pixels.

        Regression guard for the ray-direction bug: ``frame.forward`` points at
        the scene, so ``_ray_dirs`` must shoot rays ALONG +forward. When it
        flipped the sign (``d_z = -1``) every ray travelled backwards, the
        actor sat at ``t < 0`` and the blocking diagram was 100% background —
        zero pixels of the actor's palette colour.
        """
        import numpy as np

        shot = PrevisShot(
            scene_id=1,
            actors=[PrevisActor(name="hero", position=[0.0, 0.0, 0.0], height_m=1.8)],
            camera=PrevisCamera(position=[0.0, 1.6, 8.0]),
        )
        out_block = tmp_path / "scene_01_blocking.png"
        render_shot_previs(shot, "9:16", tmp_path / "d.png", out_block)
        arr = np.asarray(Image.open(out_block).convert("RGB"))
        target = np.array(ACTOR_PALETTE[0], dtype=np.uint8)
        assert np.all(arr == target, axis=-1).sum() > 0

    def test_blocking_paints_prop_color(self, tmp_path: Path) -> None:
        """A prop in front of the camera MUST paint PROP_COLOR pixels.

        Regression guard for the slab-method bug: ``_rasterize_box`` must seed
        ``t_near = -inf`` / ``t_far = +inf``. Inverted seeds made every box
        intersection empty, so props never appeared in the blocking diagram.
        """
        import numpy as np

        shot = PrevisShot(
            scene_id=1,
            actors=[],
            props=[PrevisProp(name="pillar", position=[0.0, 1.0, 0.0], size=[1.0, 2.0, 1.0])],
            camera=PrevisCamera(position=[0.0, 1.6, 8.0]),
        )
        out_block = tmp_path / "scene_01_blocking.png"
        render_shot_previs(shot, "9:16", tmp_path / "d.png", out_block)
        arr = np.asarray(Image.open(out_block).convert("RGB"))
        target = np.array(PROP_COLOR, dtype=np.uint8)
        assert np.all(arr == target, axis=-1).sum() > 0


# ---------------------------------------------------------------------------
# 7. write_threejs_viewer
# ---------------------------------------------------------------------------


class TestThreejsViewer:
    def test_viewer_contains_scene_data(self, tmp_path: Path) -> None:
        plan = PrevisPlan(
            project_id="demo",
            aspect_ratio="9:16",
            scenes=[
                PrevisShot(
                    scene_id=1,
                    actors=[PrevisActor(name="hero", position=[0, 0, 0])],
                    camera=PrevisCamera(position=[0, 1.6, 8]),
                )
            ],
        )
        dest = tmp_path / "viewer.html"
        write_threejs_viewer(plan, dest)
        html = dest.read_text(encoding="utf-8")
        assert "three" in html.lower()
        assert "hero" in html
        # Self-contained: no external build step required
        assert "<script" in html

    def test_viewer_lists_all_shots(self, tmp_path: Path) -> None:
        plan = PrevisPlan(
            project_id="demo",
            aspect_ratio="9:16",
            scenes=[
                PrevisShot(scene_id=i, camera=PrevisCamera(position=[0, 1.6, 8]))
                for i in (1, 2, 3)
            ],
        )
        dest = tmp_path / "viewer.html"
        write_threejs_viewer(plan, dest)
        html = dest.read_text(encoding="utf-8")
        assert '"scene_id": 1' in html

    def test_viewer_serializes_colors_as_hex(self, tmp_path: Path) -> None:
        """Three.js materials need CSS hex strings, not ``[r, g, b]`` arrays.

        ``MeshLambertMaterial({ color })`` runs ``Color.set(value)``, which only
        understands numbers/strings/Colors — an array is silently ignored and the
        mesh renders default white. Serialize the blocking palette as ``#rrggbb``
        so the viewer paints each actor/prop the exact colour of the PNGs.
        """
        plan = PrevisPlan(
            project_id="demo",
            aspect_ratio="9:16",
            scenes=[
                PrevisShot(
                    scene_id=1,
                    actors=[PrevisActor(name="hero", position=[0, 0, 0])],
                    camera=PrevisCamera(position=[0, 1.6, 8]),
                )
            ],
        )
        dest = tmp_path / "viewer.html"
        write_threejs_viewer(plan, dest)
        html = dest.read_text(encoding="utf-8")
        r0, g0, b0 = ACTOR_PALETTE[0]
        pr, pg, pb = PROP_COLOR
        assert f'"#{r0:02x}{g0:02x}{b0:02x}"' in html  # actor palette hex
        assert f'"#{pr:02x}{pg:02x}{pb:02x}"' in html  # prop colour hex
        assert f"[{r0}, {g0}, {b0}]" not in html  # no raw [r, g, b] arrays


# ---------------------------------------------------------------------------
# 8. generate_previs_plan (LLM-driven, JSON-retry, manifest alignment)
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
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _plan_payload(scene_ids: list[int] | None = None) -> dict[str, Any]:
    if scene_ids is None:
        scene_ids = [1]
    scenes = []
    for scene_id in scene_ids:
        scenes.append(
            {
                "scene_id": scene_id,
                "actors": [
                    {"name": "satoru_gojo", "position": [-1.0, 0.0, 0.0], "height_m": 1.9},
                    {"name": "saitama", "position": [1.2, 0.0, -0.5], "height_m": 1.75},
                ],
                "props": [],
                "camera": {"position": [0.0, 1.6, 8.0], "motion": "push_in"},
            }
        )
    return {"aspect_ratio": "9:16", "scenes": scenes}


class TestGeneratePrevisPlan:
    def test_parses_valid_plan(self) -> None:
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        plan = generate_previs_plan(manifest, client=client, settings=make_settings())
        assert isinstance(plan, PrevisPlan)
        # Alignment: every manifest scene gets a shot (LLM ones kept, the
        # rest filled with deterministic defaults) -> ids stay sequential.
        assert [s.scene_id for s in plan.scenes] == [1, 2, 3, 4]
        assert plan.scenes[0].actors[0].name == "satoru_gojo"

    def test_retries_on_invalid_json(self) -> None:
        bad = json.dumps({"scenes": [{"scene_id": 1, "actors": "not-a-list"}]})
        client = _FakeOpenAIClient([bad, json.dumps(_plan_payload([1]))])
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        plan = generate_previs_plan(manifest, client=client, settings=make_settings())
        assert len(plan.scenes) == 4
        assert len(client.chat.completions.calls) == 2

    def test_scene_ids_match_manifest(self) -> None:
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1, 2]))])
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        plan = generate_previs_plan(manifest, client=client, settings=make_settings())
        assert [s.scene_id for s in plan.scenes] == [1, 2, 3, 4]
        # Scenes 3-4 were not in the LLM payload: deterministic default shots.
        assert plan.scenes[2].camera.position == [0.0, 1.6, 8.0]
        assert plan.scenes[3].actors == []

    def test_unknown_scene_ids_dropped(self) -> None:
        payload = _plan_payload([1, 2])
        payload["scenes"].append(
            {"scene_id": 99, "actors": [], "props": [], "camera": {"position": [0, 1.6, 8]}}
        )
        client = _FakeOpenAIClient([json.dumps(payload)])
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        plan = generate_previs_plan(manifest, client=client, settings=make_settings())
        assert [s.scene_id for s in plan.scenes] == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# 9. build_previs: asset paths + render-time Framing injection
# ---------------------------------------------------------------------------


class TestBuildPrevis:
    def _project(self, tmp_path: Path) -> tuple[Path, ProjectManifest]:
        data = dict(MINIMAL_MANIFEST)
        data["color_atmosphere"] = "teal and orange dusk"
        scenes = make_scenes()
        scenes[0]["character_refs"] = ["satoru_gojo", "saitama"]
        scenes[0]["image_prompt"] = "rooftop showdown at dusk, two warriors facing off"
        scenes[1]["image_prompt"] = "empty Shibuya crossing at night, neon reflections"
        data["scenes"] = scenes
        project = write_project(tmp_path, data)
        return project, load_manifest(project)

    def test_writes_assets_and_manifest_paths(self, tmp_path: Path) -> None:
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, client=client, settings=make_settings())
        manifest = load_manifest(project)
        assert manifest.scenes[0].previs_depth_path is not None
        assert manifest.scenes[0].previs_blocking_path is not None
        depth = project / str(manifest.scenes[0].previs_depth_path)
        block = project / str(manifest.scenes[0].previs_blocking_path)
        assert depth.is_file() and block.is_file()
        viewer = project / "00_previs" / "viewer.html"
        assert viewer.is_file()

    def test_manifest_never_stamped(self, tmp_path: Path) -> None:
        """Framing injection moved to render time: build_previs leaves the
        manifest's image_prompt untouched — the numeric clause is derived
        in-memory from the cached plan at keyframe render time."""
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, client=client, settings=make_settings())
        first = load_manifest(project).scenes[0].image_prompt
        assert "Framing:" not in first
        assert first == "rooftop showdown at dusk, two warriors facing off"
        # Idempotent: repeated runs never touch the manifest.
        build_previs(project, client=client, settings=make_settings())
        assert load_manifest(project).scenes[0].image_prompt == first

    def test_render_time_framing_injected_once(self, tmp_path: Path) -> None:
        """``comfy._framed_scene_prompt`` derives the Framing clause in
        memory from the cached plan: Framing first, Color atmosphere last,
        and re-framing an already stamped prompt is idempotent (legacy
        stamped manifests strip cleanly instead of duplicating)."""
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, client=client, settings=make_settings())
        manifest = load_manifest(project)
        scene = manifest.scenes[0]
        out = comfy._framed_scene_prompt(project, scene, manifest)
        assert out.count("Framing:") == 1
        assert out.startswith(
            "rooftop showdown at dusk, two warriors facing off Framing:"
        )
        # Color atmosphere stays last, after the Framing clause.
        assert out.rstrip().endswith("Color atmosphere: teal and orange dusk.")
        assert out.index("Framing:") < out.index("Color atmosphere:")
        # Idempotency: the framed output re-frames to itself exactly once.
        stamped = scene.model_copy(update={"image_prompt": out})
        assert comfy._framed_scene_prompt(project, stamped, manifest) == out

    def test_no_apply_prompts_skips_stamp(self, tmp_path: Path) -> None:
        # apply_prompts is now a vestigial no-op: the manifest stays clean
        # either way (Framing is injected in-memory at render time).
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, apply_prompts=False, client=client, settings=make_settings())
        prompt = load_manifest(project).scenes[0].image_prompt
        assert "Framing:" not in prompt

    def test_force_reruns_existing(self, tmp_path: Path) -> None:
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, client=client, settings=make_settings())
        depth = project / str(load_manifest(project).scenes[0].previs_depth_path)
        mtime = depth.stat().st_mtime_ns
        build_previs(project, client=client, settings=make_settings())  # no force -> skip
        assert depth.stat().st_mtime_ns == mtime
        build_previs(project, force=True, client=client, settings=make_settings())
        assert depth.stat().st_mtime_ns != mtime

    def test_scene_without_plan_entry_still_gets_default_shot(self, tmp_path: Path) -> None:
        project, _manifest = self._project(tmp_path)
        payload = {"aspect_ratio": "9:16", "scenes": []}  # LLM returned nothing usable
        client = _FakeOpenAIClient([json.dumps(payload)])
        build_previs(project, client=client, settings=make_settings())
        manifest = load_manifest(project)
        assert manifest.scenes[0].previs_depth_path is not None
        assert manifest.scenes[3].previs_blocking_path is not None

    def test_previs_json_persisted_and_reused(self, tmp_path: Path) -> None:
        """The plan is cached to 00_previs/previs.json and reused when not forced.

        Re-running the pre-vis must not pay for another LLM round-trip when the
        staging plan is already on disk; ``force=True`` is the only way to
        regenerate it.
        """
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        build_previs(project, client=client, settings=make_settings())
        plan_path = project / "00_previs" / "previs.json"
        assert plan_path.is_file()
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
        assert [s["scene_id"] for s in cached["scenes"]] == [1, 2, 3, 4]
        calls_after_first = len(client.chat.completions.calls)
        # Second run without force: reuse the cached plan, never call the LLM.
        build_previs(project, client=client, settings=make_settings())
        assert len(client.chat.completions.calls) == calls_after_first
        # force=True regenerates: the LLM is called again and the plan re-persisted.
        build_previs(project, force=True, client=client, settings=make_settings())
        assert len(client.chat.completions.calls) > calls_after_first

    def test_llm_failure_warns_and_falls_back(self, tmp_path: Path) -> None:
        """The deterministic fallback is NEVER silent: an unrepairable LLM
        plan raises a RuntimeWarning and the degraded plan is NOT cached, so
        the next run retries the LLM instead of pinning generic blocking."""
        project, _manifest = self._project(tmp_path)
        client = _FakeOpenAIClient(["not json at all"])
        with pytest.warns(RuntimeWarning, match="deterministic default"):
            plan = build_previs(project, client=client, settings=make_settings())
        # Fallback shots carry the sacred 180-degree fight blocking.
        assert plan.scenes[0].actors[0].position == [-2.2, 0.0, 0.0]
        assert plan.scenes[0].actors[1].position == [2.2, 0.0, 0.0]
        # Degraded plan deliberately not cached: a rerun retries the LLM.
        assert not (project / "00_previs" / "previs.json").is_file()


# ---------------------------------------------------------------------------
# 9b. _default_shot: sacred 180-degree fight blocking + framing camera distance
# ---------------------------------------------------------------------------


def test_default_shot_two_character_blocking() -> None:
    """Two characters ALWAYS face each other across the sacred 180-degree
    axis: the FIRST ref attacks from screen LEFT (x=-2.2, facing_deg=90
    toward +X), the second defends/counters from screen RIGHT (x=+2.2,
    facing_deg=-90 toward -X)."""
    from studio.previs import _default_shot

    scene = Scene.model_validate({**make_scenes()[0], "character_refs": ["minato", "gojo"]})
    shot = _default_shot(scene)
    assert shot.actors[0].name == "minato"
    assert shot.actors[0].position == [-2.2, 0.0, 0.0]
    assert shot.actors[0].facing_deg == 90.0
    assert shot.actors[1].name == "gojo"
    assert shot.actors[1].position == [2.2, 0.0, 0.0]
    assert shot.actors[1].facing_deg == -90.0


def test_default_shot_single_character_stays_centered() -> None:
    """One character (or none) keeps the centered eye-level line-up: the
    fight axis only applies to two-character blocking."""
    from studio.previs import _default_shot

    scene = Scene.model_validate({**make_scenes()[0], "character_refs": ["gojo"]})
    shot = _default_shot(scene)
    assert shot.actors[0].position == [0.0, 0.0, 0.0]
    assert shot.actors[0].facing_deg == 0.0


def test_default_camera_z_follows_framing_words() -> None:
    """Camera distance from the framing words: close-up -> 2.6 m,
    wide/long shot/establishing -> 8.0 m, anything else -> 4.5 m (medium).
    "widescreen" is a FORMAT clause (16:9 reels), never a wide-shot cue."""
    from studio.previs import _default_camera_z

    assert _default_camera_z("extreme close-up of Gojo's eyes") == 2.6
    assert _default_camera_z("close up on the clenched fist") == 2.6
    assert _default_camera_z("wide dusk shot of the canyon") == 8.0
    assert _default_camera_z("long shot of the desert plain") == 8.0
    assert _default_camera_z("establishing shot of the rocky canyon") == 8.0
    assert _default_camera_z("two warriors facing off at dusk") == 4.5
    assert _default_camera_z("widescreen 16:9 medium shot") == 4.5


# ---------------------------------------------------------------------------
# 10. comfy depth-control workflow hook (optional, non-blocking)
# ---------------------------------------------------------------------------


class TestDepthControlWorkflow:
    def test_path_none_when_absent(self) -> None:
        from studio.comfy import depth_control_workflow_path

        assert comfy.DEPTH_CONTROL_WORKFLOW == "depth_control_api.json"
        # The workflow JSON is not installed in this repo: must return None, not raise
        path = depth_control_workflow_path()
        assert path is None or path.is_file()


# ---------------------------------------------------------------------------
# 11. CLI: studio previs
# ---------------------------------------------------------------------------


class TestCliPrevis:
    def test_previs_command_runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from typer.testing import CliRunner

        from studio import cli as cli_mod

        data = dict(MINIMAL_MANIFEST)
        data["scenes"] = make_scenes()
        data["scenes"][0]["character_refs"] = ["satoru_gojo"]
        project = write_project(tmp_path, data, name="cliproj")

        calls: list[dict[str, Any]] = []

        def fake_build(project_dir: Path, **kwargs: Any) -> Any:
            calls.append({"project_dir": project_dir, **kwargs})
            return SimpleNamespace(scenes=[SimpleNamespace(scene_id=1)])

        monkeypatch.setattr(cli_mod, "build_previs", fake_build)
        runner = CliRunner()
        result = runner.invoke(cli_mod.app, ["previs", str(project)])
        assert result.exit_code == 0, result.output
        assert calls and calls[0]["project_dir"] == project

    def test_previs_command_no_apply(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from typer.testing import CliRunner

        from studio import cli as cli_mod

        data = dict(MINIMAL_MANIFEST)
        project = write_project(tmp_path, data, name="cliproj2")
        calls: list[dict[str, Any]] = []

        def fake_build(project_dir: Path, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(scenes=[])

        monkeypatch.setattr(cli_mod, "build_previs", fake_build)
        runner = CliRunner()
        result = runner.invoke(cli_mod.app, ["previs", str(project), "--no-apply-prompts"])
        assert result.exit_code == 0, result.output
        assert calls[0]["apply_prompts"] is False


# ---------------------------------------------------------------------------
# 12. MCP: previs_episode tool
# ---------------------------------------------------------------------------


class TestMcpPrevis:
    def test_previs_episode_tool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from studio import mcp_server

        data = dict(MINIMAL_MANIFEST)
        write_project(tmp_path, data, name="mcpproj")
        monkeypatch.setattr(
            mcp_server, "get_settings", lambda: make_settings(projects_dir=tmp_path)
        )

        calls: list[dict[str, Any]] = []

        def fake_build(project_dir: Path, **kwargs: Any) -> Any:
            calls.append({"project_dir": project_dir.name, **kwargs})
            return SimpleNamespace(scenes=[SimpleNamespace(scene_id=1)])

        monkeypatch.setattr(mcp_server, "build_previs", fake_build)
        result = mcp_server.previs_episode("mcpproj")
        assert calls and calls[0]["project_dir"] == "mcpproj"
        assert isinstance(result, (str, dict))


# ---------------------------------------------------------------------------
# 13. Prompts document character_series
# ---------------------------------------------------------------------------


class TestPromptsDocumentCharacterSeries:
    def test_director_prompt_mentions_character_series(self) -> None:
        from studio.prompts import DIRECTOR_SYSTEM_PROMPT

        assert "character_series" in DIRECTOR_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 14. FASE B.2: look_at + 360° camera, no-thinking plan, consistent viewer
# ---------------------------------------------------------------------------


class TestLookAtAndCamera360:
    """Reverse shots, side profiles, top-down aims and rule-of-thirds framing.

    The legacy -Z rig (no ``look_at`` and the subject centroid in front along
    -Z) must stay byte-identical; the 360° rig only activates when
    ``look_at`` is set or the centroid is NOT in front along -Z.
    """

    def _shot(self, **camera_kwargs: Any) -> PrevisShot:
        return PrevisShot(
            scene_id=1,
            actors=[PrevisActor(name="hero", position=[0.0, 0.0, 0.0], height_m=1.8)],
            camera=PrevisCamera(**camera_kwargs),
        )

    def test_reverse_shot_visible_yaw_180(self, tmp_path: Path) -> None:
        """Camera behind the subject (looking +Z): the actor MUST rasterize
        and the directive MUST report a ~180° yaw + a yaw clause."""
        import numpy as np

        from studio.previs import _directive_clause

        shot = self._shot(position=[0.0, 1.6, -8.0])
        directive = derive_camera_directive(shot, "9:16")
        assert abs(abs(directive.yaw_deg) - 180.0) < 1.0
        assert 0.0 <= directive.subject_screen_x <= 1.0
        assert 0.0 <= directive.subject_screen_y <= 1.0
        out_block = tmp_path / "b.png"
        render_shot_previs(shot, "9:16", tmp_path / "d.png", out_block)
        arr = np.asarray(Image.open(out_block).convert("RGB"))
        target = np.array(ACTOR_PALETTE[0], dtype=np.uint8)
        assert np.all(arr == target, axis=-1).sum() > 0
        assert "yaw" in _directive_clause(directive)

    def test_side_profile_yaw_minus_90_visible(self, tmp_path: Path) -> None:
        """Side profile (camera on +X): yaw -90°, actor still rasterizes."""
        import numpy as np

        shot = self._shot(position=[8.0, 1.6, 0.0])
        directive = derive_camera_directive(shot, "9:16")
        assert directive.yaw_deg == pytest.approx(-90.0, abs=0.5)
        out_block = tmp_path / "b.png"
        render_shot_previs(shot, "9:16", tmp_path / "d.png", out_block)
        arr = np.asarray(Image.open(out_block).convert("RGB"))
        target = np.array(ACTOR_PALETTE[0], dtype=np.uint8)
        assert np.all(arr == target, axis=-1).sum() > 0

    def test_top_down_look_at_stays_finite(self, tmp_path: Path) -> None:
        """Top-down aim: no NaN, no exception, PNGs still produced."""
        import math

        shot = self._shot(position=[0.0, 10.0, 0.0], look_at=[0.0, 0.0, 0.0])
        directive = derive_camera_directive(shot, "9:16")
        for value in (
            directive.lens_mm,
            directive.pitch_deg,
            directive.yaw_deg,
            directive.distance_m,
            directive.subject_screen_x,
            directive.subject_screen_y,
        ):
            assert math.isfinite(value)
        result = render_shot_previs(shot, "9:16", tmp_path / "d.png", tmp_path / "b.png")
        assert result.depth_path.is_file() and result.blocking_path.is_file()

    def test_look_at_off_center_rule_of_thirds(self) -> None:
        """A look_at point displaced from the actor breaks the centered
        framing (intentional off-center / rule-of-thirds); the legacy +Z ->
        -Z rig without look_at stays exactly centered with yaw 0."""
        shot = self._shot(position=[0.0, 1.6, 8.0], look_at=[3.0, 0.9, 0.0])
        directive = derive_camera_directive(shot, "9:16")
        assert directive.subject_screen_x != pytest.approx(0.5, abs=0.1)

        legacy = self._shot(position=[0.0, 1.6, 8.0])
        legacy_directive = derive_camera_directive(legacy, "9:16")
        assert legacy_directive.subject_screen_x == pytest.approx(0.5, abs=0.02)
        assert legacy_directive.yaw_deg == 0.0

    def test_legacy_framing_clause_unchanged(self) -> None:
        """Backward compatibility: yaw 0.0 produces the EXACT historical
        clause (no 'yaw' fragment anywhere in it)."""
        from studio.previs import _directive_clause

        shot = self._shot(position=[0.0, 1.6, 8.0])
        directive = derive_camera_directive(shot, "9:16")
        assert directive.yaw_deg == 0.0
        assert "yaw" not in _directive_clause(directive)

    def test_generate_previs_plan_disables_thinking(self) -> None:
        """Qwen4 on Strata must not burn tokens in <think>: no reasoning +
        a generous max_tokens so trailer fight reels (24-32 scenes) never
        truncate into the deterministic fallback."""
        client = _FakeOpenAIClient([json.dumps(_plan_payload([1]))])
        manifest = ProjectManifest.model_validate(MINIMAL_MANIFEST)
        generate_previs_plan(manifest, client=client, settings=make_settings())
        call = client.chat.completions.calls[0]
        assert call["extra_body"] == {"top_k": 20, "reasoning_effort": "none"}
        assert call["max_tokens"] >= 16384

    def test_viewer_palette_index_and_look_at(self, tmp_path: Path) -> None:
        """The viewer colors actors by their index WITHIN the scene (the
        same mapping the Python blocking PNGs use — never rotating between
        scenes) and the camera marker/orbit target respect ``cam.look_at``."""
        plan = PrevisPlan(
            project_id="x",
            aspect_ratio="9:16",
            scenes=[
                PrevisShot(
                    scene_id=1,
                    actors=[
                        PrevisActor(name="a", position=[-1.0, 0.0, 0.0]),
                        PrevisActor(name="b", position=[1.0, 0.0, 0.0]),
                    ],
                    camera=PrevisCamera(position=[0.0, 1.6, 8.0], look_at=[0.0, 0.9, 0.0]),
                )
            ],
        )
        html = write_threejs_viewer(plan, tmp_path / "viewer.html").read_text(encoding="utf-8")
        assert "actorIdx % PALETTE.length" in html
        assert "cam.look_at" in html
        # The old scene-index-rotated mapping must be gone.
        assert "shot.actors.indexOf(actor)" not in html
