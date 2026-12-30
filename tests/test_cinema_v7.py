"""Cinema v7 — the production fixes found in the real adult_gon_vs_meruem run.

One test per fix area (plus retrocompat pins):

1. Non-destructive casting: CASTING_PROMPT must never invent human hair or
   fabric clothing on creatures/bald/helmeted characters, and reference
   normalization flattens RGBA/LA art onto an opaque dark background.
2. Continuity engine: a hard cast swap between chained scenes must NOT carry
   the previous scene's frame across disjoint ``character_refs``.
3. auto-QA: ``scene_is_colossal`` must not fire on environment plates (empty
   ``character_refs``), and the bare ``towering`` marker is gone.
4. Previs: the stamped framing clause carries ZERO physical-camera words and
   a ``Framing:`` marker replaces the legacy ``Camera rig:`` stamp
   (idempotently, old stamps included); multi-actor 9:16 shots get a
   width-aware WIDE lens.
5. Director prompt: ``character_series`` is MANDATORY for every character.
6. ``tiktok_frame``: native 16:9 pipeline + 1080x608 content padded into a
   1080x1920 portrait canvas (zero crop, zero distortion), portrait ASS
   canvas, cinema captions inside the lower bar, CLI + MCP plumbing.
7. Negatives: physical-camera artifacts join the v2v/classic negatives.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from typer.testing import CliRunner

from studio import (
    assemble,
    cli,
    comfy,
    director,
    mcp_server,
    previs,
    prompts,
    schemas,
    subtitles,
    vision,
)
from studio.config import Settings
from studio.previs import PrevisActor, PrevisCamera, PrevisShot, derive_camera_directive
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Self-contained fixtures (no cross-test imports)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def make_scene(**overrides: Any) -> dict:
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
    manifest: dict = {
        "project_id": "test_reel",
        "title": "Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Rain never stopped",
        "caption": "Dark fantasy short shot in 1989 Shibuya.",
        "hashtags": ["darkfantasy", "liveaction", "aigc"],
        "music_mood": "slow dark orchestral, royalty-free",
        "cta_comment_question": "Would you walk past him?",
        "characters": ["Ryomen Sukuna"],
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
# 1a. Casting: trap-neutral surface clause
# ---------------------------------------------------------------------------

_V7_TEXTURE_CLAUSE = (
    "realistic live-action surface textures matching picture 1 verbatim "
    "(preserve the exact head silhouette, hairstyle, skin color, eye "
    "covering, and clothing collar shown in picture 1 without adding any "
    "unshown elements)"
)


def test_casting_prompt_surface_clause_is_trap_neutral() -> None:
    """Gojo/Itachi: the v7 creature/armor surface clause (chitin, fur, armor,
    helmets, head carapaces, crowns, horns) made Qwen Edit paint horns and
    armor pauldrons onto HUMAN characters. The clause is now 100% neutral —
    it preserves whatever head silhouette picture 1 shows and forbids adding
    any unshown element, so humans and creatures alike keep their drawn head
    without any object being injected."""
    assert _V7_TEXTURE_CLAUSE in comfy.CASTING_PROMPT
    lowered = comfy.CASTING_PROMPT.lower()
    for trap in ("chitin", "fur", "armor", "helmets", "carapaces", "crowns", "horns"):
        assert trap not in lowered, f"casting prompt must not contain {trap!r}"
    assert (
        "with the full head and canonical headgear or hairstyle clearly visible"
        in comfy.CASTING_PROMPT
    )
    for trap in ("pink", "white", "pale", "tattoo", "ink marking", "glasses"):
        assert trap not in lowered, f"casting prompt must not contain {trap!r}"


# ---------------------------------------------------------------------------
# 1b. RGBA reference flattening
# ---------------------------------------------------------------------------


def test_normalize_ref_aspect_flattens_rgba_onto_dark_background(
    tmp_path: Path,
) -> None:
    """adult_gon_vs_meruem: an RGBA settei sheet uploaded with transparency
    bled unpredictable noise into Qwen Edit. Transparent references must be
    composited onto the opaque (28, 28, 32) studio background BEFORE any
    aspect logic, and the original file must never be mutated."""
    src = tmp_path / "gon_settei.png"
    Image.new("RGBA", (96, 128), (255, 0, 0, 0)).save(src)  # portrait, transparent
    dest = tmp_path / "dest"
    out = comfy._normalize_ref_aspect(src, landscape=False, dest_dir=dest)
    assert out != src
    with Image.open(out) as flat:
        assert flat.mode == "RGB"
        assert flat.size == (96, 128)
        assert flat.getpixel((10, 10)) == (28, 28, 32)
    with Image.open(src) as original:
        assert original.mode == "RGBA"


def test_normalize_ref_aspect_flattens_landscape_and_partial_alpha(
    tmp_path: Path,
) -> None:
    """Landscape RGBA references flatten AND crop (Cinema v7 fix: the early
    ``_flat.png`` return used to skip the 3:4 crop in 9:16 projects),
    semi-transparent pixels blend over the background instead of punching
    holes, and LA mode (square, nothing to crop) flattens as well."""
    src = tmp_path / "wide.png"
    img = Image.new("RGBA", (128, 96), (255, 0, 0, 0))
    # Semi-transparent pixel INSIDE the center-crop window (left = 28,
    # columns 28..99) so the blend survives the crop.
    img.putpixel((60, 30), (0, 255, 0, 128))
    img.save(src)
    dest = tmp_path / "dest"
    out = comfy._normalize_ref_aspect(src, landscape=False, dest_dir=dest)
    assert out.name == "wide_vertical.png"
    with Image.open(out) as cropped:
        assert cropped.mode == "RGB"
        assert cropped.size == (72, 96)  # max(64, round(96 * 0.75)) = 72
        assert cropped.getpixel((60 - 28, 60)) == (28, 28, 32)  # -> bg
        blended = cropped.getpixel((60 - 28, 30))
        # ~50% green over (28,28,32): the green channel must lift clearly.
        assert blended[1] - blended[0] > 20

    la = tmp_path / "gray.png"
    Image.new("LA", (64, 64), (128, 0)).save(la)
    out_la = comfy._normalize_ref_aspect(la, landscape=False, dest_dir=dest)
    assert out_la.name == "gray_flat.png"
    with Image.open(out_la) as flat_la:
        assert flat_la.mode == "RGB"
        assert flat_la.getpixel((32, 32)) == (28, 28, 32)


# ---------------------------------------------------------------------------
# 2. Continuity engine: cross-character guard
# ---------------------------------------------------------------------------


def _continuity_pair(tmp_path: Path, **scene2_overrides: Any):
    """A project with the prev scene keyframe on disk + a chained scene."""
    project = tmp_path / "proj"
    images = project / "01_images"
    images.mkdir(parents=True)
    prev_png = images / "scene_01.png"
    Image.new("RGB", (8, 8), (40, 40, 40)).save(prev_png)
    manifest = ProjectManifest.model_validate(
        make_manifest(
            scenes=[
                make_scene(
                    scene_id=1,
                    duration_sec=4.0,
                    character_refs=["gon"],
                    image_path="01_images/scene_01.png",
                ),
                make_scene(
                    scene_id=2,
                    duration_sec=4.0,
                    continue_from_scene=1,
                    **scene2_overrides,
                ),
                make_scene(scene_id=3, duration_sec=4.0),
                make_scene(scene_id=4, duration_sec=3.0),
            ]
        )
    )
    return project, manifest, prev_png


def test_continuity_guard_blocks_disjoint_cast_frames(tmp_path: Path) -> None:
    """adult_gon_vs_meruem: Meruem's keyframe chained onto Gon's shots and
    the previous frame dragged the wrong actor across the cut. Two NON-EMPTY,
    disjoint ``character_refs`` lists hard-break the chain."""
    project, manifest, _prev_png = _continuity_pair(
        tmp_path, character_refs=["meruem"]
    )
    frame = comfy._resolve_continuity_frame(
        project, manifest, manifest.scenes[1], temp_dir=tmp_path / "tmp"
    )
    assert frame is None


def test_continuity_guard_keeps_shared_cast_frames(tmp_path: Path) -> None:
    """Overlapping casts keep the historical chain (regression pin)."""
    project, manifest, prev_png = _continuity_pair(
        tmp_path, character_refs=["gon", "meruem"]
    )
    frame = comfy._resolve_continuity_frame(
        project, manifest, manifest.scenes[1], temp_dir=tmp_path / "tmp"
    )
    assert frame == prev_png


def test_continuity_guard_keeps_frames_when_cast_lists_are_empty(
    tmp_path: Path,
) -> None:
    """Retrocompat: environment plates and untagged scenes (no character_refs
    anywhere) keep the historical continuity chain — the guard only fires on
    two NON-EMPTY, disjoint lists."""
    project, manifest, prev_png = _continuity_pair(
        tmp_path, character_refs=["meruem"]
    )
    manifest.scenes[0].character_refs = []
    frame = comfy._resolve_continuity_frame(
        project, manifest, manifest.scenes[1], temp_dir=tmp_path / "tmp"
    )
    assert frame == prev_png


# ---------------------------------------------------------------------------
# 3. auto-QA colossal scale
# ---------------------------------------------------------------------------


def _scene_from_overrides(**overrides: Any):
    scenes = [make_scene(scene_id=1, duration_sec=4.0, **overrides)]
    scenes += [
        make_scene(scene_id=2, duration_sec=4.0),
        make_scene(scene_id=3, duration_sec=4.0),
        make_scene(scene_id=4, duration_sec=3.0),
    ]
    return ProjectManifest.model_validate(make_manifest(scenes=scenes)).scenes[0]


def test_colossal_towering_alone_is_no_longer_a_marker() -> None:
    """adult_gon_vs_meruem: 'towering over the canyon' described ENVIRONMENT
    scale, not a giant cast member — it fired broken_scale on human shots.
    The bare marker is gone (prompt-only fallback path, uncatalogued refs)."""
    scene = _scene_from_overrides(
        character_refs=["gon"],
        image_prompt="Photorealistic wide shot of Gon towering over the ruined canyon",
    )
    assert vision.scene_is_colossal(scene) is False


def test_colossal_environment_plate_never_fires() -> None:
    """An empty-cast environment shot with '17-meter titan statue' scenery
    words must not trigger the colossal scale audit: the signal is about the
    CAST, never the scenery."""
    scene = _scene_from_overrides(
        character_refs=[],
        image_prompt="Empty plaza with a 17-meter titan statue in the mist, wide shot",
    )
    assert vision.scene_is_colossal(scene) is False


def test_colossal_real_markers_still_fire() -> None:
    """Regression pin: profile-first detection and the uncatalogued prompt
    fallback still fire on real colossal wording."""
    profile_scene = _scene_from_overrides(
        character_refs=["beast_titan"],
        image_prompt="Photorealistic 35mm wide shot in the mist",
    )
    assert (
        vision.scene_is_colossal(
            profile_scene, {"beast_titan": "a 17-meter monstrous giant titan"}
        )
        is True
    )
    fallback_scene = _scene_from_overrides(
        character_refs=["unknown_slug"],
        image_prompt="Photorealistic wide shot of a colossal kaiju in the ruins",
    )
    assert vision.scene_is_colossal(fallback_scene) is True


# ---------------------------------------------------------------------------
# 4. Previs: zero camera words + Framing marker + wide multi-actor lens
# ---------------------------------------------------------------------------


def _single_actor_shot() -> PrevisShot:
    return PrevisShot(
        scene_id=1,
        actors=[PrevisActor(name="gon", position=[0.0, 0.0, 0.0], height_m=1.8)],
        camera=PrevisCamera(position=[0.0, 1.6, 8.0]),
    )


def test_framing_clause_has_zero_physical_camera_words() -> None:
    """adult_gon_vs_meruem: the stamped 'Camera rig:' clause said 'camera
    height' and 'camera move' — generative models rendered a physical camera
    and crew into the keyframes. The v7 clause describes frame geometry
    ONLY, with zero physical-camera vocabulary."""
    directive = derive_camera_directive(_single_actor_shot(), "9:16")
    clause = previs._directive_clause(directive)
    lowered = clause.lower()
    for word in ("camera", "tripod", "crew", "rig", "film", "dslr"):
        assert word not in lowered, f"framing clause must not contain {word!r}"
    # The geometry contract survives: lens, elevation, pitch, subject, move.
    assert "mm full-frame lens from" in clause
    assert "m elevation" in clause
    assert "pitch" in clause
    assert "subject at screen" in clause
    assert "m distance" in clause
    assert "movement" in clause


def test_stamp_uses_framing_marker_and_replaces_legacy_camera_rig() -> None:
    """The stamp is now 'Framing:' and idempotently strips BOTH the new and
    the legacy 'Camera rig:' marker (previously-stamped projects re-stamp
    cleanly), with 'Color atmosphere:' staying last."""
    directive = derive_camera_directive(_single_actor_shot(), "9:16")
    legacy = (
        "Base prompt text. Camera rig: 56mm full-frame lens at 1.60m camera "
        "height, pitch +0.0deg, subject at screen (0.50, 0.50), 8.0m from the "
        "cast, static camera move. Color atmosphere: teal dusk."
    )
    out = previs._stamp_camera_rig(legacy, directive, "")
    assert "Camera rig:" not in out
    assert "Framing:" in out
    assert out.count("Framing:") == 1
    assert out.startswith("Base prompt text. Framing:")
    # Re-stamping with an atmosphere keeps exactly one Framing block, last.
    out2 = previs._stamp_camera_rig(out, directive, "teal dusk")
    assert out2.count("Framing:") == 1
    assert out2.rstrip().endswith("Color atmosphere: teal dusk.")
    assert out2.index("Framing:") < out2.index("Color atmosphere:")


def test_multi_actor_916_lens_goes_wide_to_fit_the_cast() -> None:
    """9:16 single actor keeps the historical height fit (~56mm); a second
    actor 6 m away must pull the lens WIDE enough to fit both on screen."""
    single = derive_camera_directive(_single_actor_shot(), "9:16")
    assert 40 <= single.lens_mm <= 60  # historical fit untouched
    duo = PrevisShot(
        scene_id=1,
        actors=[
            PrevisActor(name="gon", position=[-3.0, 0.0, 0.0], height_m=1.8),
            PrevisActor(name="meruem", position=[3.0, 0.0, 0.0], height_m=1.2),
        ],
        camera=PrevisCamera(position=[0.0, 1.6, 8.0]),
    )
    d_duo = derive_camera_directive(duo, "9:16")
    assert d_duo.lens_mm < single.lens_mm
    assert d_duo.lens_mm >= 12.0


# ---------------------------------------------------------------------------
# 5. character_series always mandatory
# ---------------------------------------------------------------------------


def test_director_prompt_mandates_character_series_for_every_character() -> None:
    """Every character slug gets its canonical series — single-series reels
    repeat the same series; 'omit entirely for single-series reels' is gone
    (the refs/casting chain queries character_series for EVERY character)."""
    text = prompts.DIRECTOR_SYSTEM_PROMPT
    assert "character_series" in text
    assert "MANDATORY for EVERY character slug" in text
    assert "never omit a character" in text
    assert "omit entirely for single-series reels" not in text


# ---------------------------------------------------------------------------
# 6. tiktok_frame: widescreen-in-vertical format
# ---------------------------------------------------------------------------


def _tiktok_manifest(**overrides: Any) -> ProjectManifest:
    return ProjectManifest.model_validate(make_manifest(tiktok_frame=True, **overrides))


def test_tiktok_frame_defaults_false_and_schema_retrocompatible() -> None:
    """Old manifests (no tiktok_frame key) validate and default to False."""
    manifest = ProjectManifest.model_validate(make_manifest())
    assert manifest.tiktok_frame is False
    assert _tiktok_manifest().tiktok_frame is True


def test_tiktok_frame_video_size_is_padded_portrait() -> None:
    """The output canvas is ALWAYS 1080x1920 portrait, even though the reel
    is produced at native 16:9 (aspect_ratio 16:9)."""
    manifest = _tiktok_manifest(aspect_ratio="16:9")
    assert assemble._video_size(manifest) == (1080, 1920)
    # Non-tiktok 16:9 keeps the historical landscape canvas.
    plain = ProjectManifest.model_validate(make_manifest(aspect_ratio="16:9"))
    assert assemble._video_size(plain) == (1920, 1080)


def _fake_plan(project: Path) -> list[assemble._ScenePlan]:
    return [
        assemble._ScenePlan(
            clip=project / "scene_01.mp4",
            audio=None,
            clip_dur=4.0,
            eff_dur=4.0,
        )
    ]


def test_tiktok_frame_graph_scales_content_then_pads_without_crop(
    tmp_path: Path,
) -> None:
    """Exact format contract: content fits the 1080x608 box WITHOUT crop and
    WITHOUT distortion (force_original_aspect_ratio=decrease + inner pad —
    adult_gon_vs_meruem v2 fix 5: a non-16:9 clip used to be STRETCHED to
    fill the box) and lands centered on a 1080x1920 black canvas AFTER the
    grade, so the bars stay pure black."""
    plan = _fake_plan(tmp_path)
    settings = make_settings()
    # Without a grade: scale -> pad straight onto the concat output.
    _inputs, graph, video_out = assemble._build_graph(
        plan,
        4.0,
        tmp_path,
        None,
        settings,
        width=1080,
        height=1920,
        cinema_grade=False,
        tiktok_frame=True,
        burn_subtitles=False,
    )
    assert "scale=1080:608" in graph
    # Lanczos downscale (Kling-grade sharpness) inside the content box, then
    # the inner pad — still fit-within, still no crop, still no distortion.
    assert (
        "scale=1080:608:force_original_aspect_ratio=decrease:flags=lanczos,"
        "pad=1080:608:(ow-iw)/2:(oh-ih)/2:black" in graph
    )
    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black" in graph
    assert "crop=" not in graph
    assert graph.index("scale=1080:608") < graph.index("pad=1080:1920")
    assert video_out == "[vtik]"
    # With the 35mm grade: the pad sits AFTER the grade filters.
    _inputs2, graph2, _video_out2 = assemble._build_graph(
        plan,
        4.0,
        tmp_path,
        None,
        settings,
        width=1080,
        height=1920,
        cinema_grade=True,
        tiktok_frame=True,
        burn_subtitles=False,
    )
    assert "[cgrade]" in graph2
    assert graph2.index("pad=1080:1920") > graph2.index("[cgrade]")


def test_tiktok_frame_suppresses_letterbox_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """letterbox + tiktok_frame together: tiktok_frame owns the geometry and
    the portrait letterbox warning must NOT fire — the bars ARE the format."""
    project = tmp_path / "proj"
    project.mkdir()
    manifest = _tiktok_manifest(aspect_ratio="16:9", letterbox=True)
    monkeypatch.setattr(assemble, "load_manifest", lambda _p: manifest)
    monkeypatch.setattr(
        assemble, "plan_scenes", lambda _m, _p: _fake_plan(project)
    )
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda _p, _m: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assemble.render_final(project, settings=make_settings())
    letterbox_warnings = [
        w for w in caught if "letterbox" in str(w.message).lower()
    ]
    assert letterbox_warnings == []


def test_tiktok_frame_render_final_override_beats_manifest_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``studio assemble --tiktok-frame`` over a 16:9 manifest whose stored
    ``tiktok_frame`` is False: the CLI/MCP override must win — the canvas is
    the padded 1080x1920 portrait, not the historical 1920x1080 landscape."""
    project = tmp_path / "proj"
    project.mkdir()
    manifest = ProjectManifest.model_validate(make_manifest(aspect_ratio="16:9"))
    assert manifest.tiktok_frame is False
    monkeypatch.setattr(assemble, "load_manifest", lambda _p: manifest)
    monkeypatch.setattr(
        assemble, "plan_scenes", lambda _m, _p: _fake_plan(project)
    )
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda _p, _m: None)
    seen: dict[str, Any] = {}

    def spy_build_graph(_plan, _total, _project, _music, _settings, **kwargs):
        seen.update(kwargs)
        return [], "", "[vtik]"

    monkeypatch.setattr(assemble, "_build_graph", spy_build_graph)
    assemble.render_final(project, settings=make_settings(), tiktok_frame=True)
    assert (seen["width"], seen["height"]) == (1080, 1920)
    assert seen["tiktok_frame"] is True
    # Mirror case: no override keeps the manifest's landscape canvas.
    seen.clear()
    assemble.render_final(project, settings=make_settings())
    assert (seen["width"], seen["height"]) == (1920, 1080)
    assert seen["tiktok_frame"] is False


def test_tiktok_frame_ass_layout_is_portrait_and_cinema_caption_in_lower_bar() -> (
    None
):
    """The ASS canvas is ALWAYS portrait 1080x1920 (the padded output), and
    cinema captions sit inside the lower black bar (size 40, MarginV 520)."""
    manifest = _tiktok_manifest(aspect_ratio="16:9")
    layout = subtitles._ass_layout(manifest)
    assert (layout.play_res_x, layout.play_res_y) == (1080, 1920)
    ass = subtitles._render_ass(
        manifest, "DejaVu Sans", [], show_hook=False, cinema_style=True
    )
    assert "PlayResX: 1080" in ass
    assert "PlayResY: 1920" in ass
    assert "Style: Captions,DejaVu Sans,40," in ass
    assert "60,60,520,1" in ass


def test_stamp_cinematic_look_stamps_tiktok_frame_and_forces_169() -> None:
    """The stamp layer owns the format invariant: tiktok_frame=True forces
    the manifest to native 16:9; defaults stay untouched (retrocompat)."""
    manifest = ProjectManifest.model_validate(make_manifest())
    director._stamp_cinematic_look(manifest, tiktok_frame=True)
    assert manifest.tiktok_frame is True
    assert manifest.aspect_ratio == "16:9"
    plain = ProjectManifest.model_validate(make_manifest())
    director._stamp_cinematic_look(plain)
    assert plain.tiktok_frame is False
    assert plain.aspect_ratio == "9:16"


def test_cli_exposes_tiktok_frame_options() -> None:
    runner = CliRunner()
    for command in ("new", "from-video", "assemble"):
        result = runner.invoke(cli.app, [command, "--help"])
        assert result.exit_code == 0, command
        assert "--tiktok-frame" in result.output, command


def test_mcp_tools_accept_tiktok_frame() -> None:
    for tool in (
        mcp_server.create_episode,
        mcp_server.create_from_video,
        mcp_server.assemble_episode,
    ):
        params = inspect.signature(tool).parameters
        assert "tiktok_frame" in params, tool.__name__


# ---------------------------------------------------------------------------
# 7. Negatives: physical-camera artifacts
# ---------------------------------------------------------------------------


def test_negatives_block_physical_camera_words() -> None:
    """The previs leak taught the model to render film crews into frames:
    the v2v negative (and the classic default) now name the physical-camera
    artifacts; ENV_SAFE_NEGATIVE inherits them via derivation."""
    tail = "camera, cinema camera, tripod, film crew, production equipment"
    assert comfy.V2V_SAFE_NEGATIVE.endswith(tail)
    assert comfy.ENV_SAFE_NEGATIVE.startswith(comfy.V2V_SAFE_NEGATIVE)
    assert schemas.DEFAULT_NEGATIVE_PROMPT.endswith(tail)