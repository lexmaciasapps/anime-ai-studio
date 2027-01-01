"""Root-cause fixes from the ``projects/levi_vs_beast_v3 --stop-after-images`` audit.

The first run that downloaded the three correct official references still
shipped five concrete defects; these tests pin their root-cause fixes:

1. ``comfy.CASTING_PROMPT`` no longer says ``"pose,"`` (it contradicted the
   clean studio framing clause) and ``cast_characters`` NEVER injects the
   Director's text profile as a ``Character fidelity anchor`` over an
   official reference photo ("East Asian + undercut" re-cast Levi as a
   shaved military soldier over ``levi_ackerman.jpg``).
2. ``comfy._normalize_ref_aspect`` center-crops horizontal web references to
   a 3:4 vertical frame for 9:16 projects (the 16:9 ``beast_titan.jpg``
   dragged scenes 02/05/08/11 landscape through ``FluxKontextImageScale``).
3. ``gemini_director.GEMINI_SYSTEM_PROMPT`` pins combat continuity (no
   mid-fight flashbacks), single-subject isolation (no face merges),
   humanoid giant anatomy (no "gorilla" zoo animals) and the no-literal-gore
   trap ("chunks of meat" drew raw butcher-shop steaks).
4. ``vision.RECONCILE_PROMPT`` scores close face portraits over distant
   action captures (the chosen web photo was a far-away shot with a tiny
   face; quality_score 1-2 now means tiny/occluded/blurry face).
5. ``refs._WEB_REF_HEADERS`` carries ``Referer`` + ``Accept`` alongside the
   User-Agent (``static.wikia.nocookie.net`` answered 403 Forbidden without
   a fandom Referer).

Everything is mocked (httpx MockTransport, stubbed ComfyUI side effects): no
GPU, no real network and no workflow files on disk are touched.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage
from PIL import ImageDraw

from studio import comfy, refs, vision
from studio.config import Settings
from studio.gemini_director import GEMINI_SYSTEM_PROMPT

SLUG = "levi_ackerman"
NAME = "Levi Ackerman"


def _jpeg_bytes(width: int = 8, height: int = 8) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), (40, 30, 20)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _client() -> httpx.Client:
    """A client that never touches the network (every side effect is stubbed)."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    )


def _settings() -> Settings:
    return Settings(_env_file=None, comfyui_url="http://127.0.0.1:8188")


def _qwen_workflow() -> dict[str, Any]:
    """Minimal Qwen Edit API workflow: one LoadImage, positive + negative
    ``TextEncodeQwenImageEditPlus`` reachable from the KSampler — exactly the
    shapes ``qwen_text_encode_nodes`` traces in the real export."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": "base.png"}},
        "2": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"prompt": "", "image1": ["1", 0]},
        },
        "3": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"prompt": "", "image1": ["1", 0]},
        },
        "4": {
            "class_type": "KSampler",
            "inputs": {"positive": ["2", 0], "negative": ["3", 0], "seed": 7},
        },
    }


def _stub_comfy_side_effects(
    monkeypatch: pytest.MonkeyPatch,
    captured: dict[str, Any],
    *,
    uploads: list[str] | None = None,
) -> None:
    """Stub every ComfyUI side effect and capture the patched workflow."""

    def fake_upload(client, base_url, path: Path) -> str:
        if uploads is not None:
            uploads.append(Path(path).name)
        return f"up_{Path(path).name}"

    monkeypatch.setattr(comfy, "upload_image", fake_upload)
    monkeypatch.setattr(comfy, "load_workflow", lambda wf_name: _qwen_workflow())

    def fake_queue(client, base_url, workflow, client_id):
        captured["workflow"] = workflow
        return "pid-1"

    monkeypatch.setattr(comfy, "queue_prompt", fake_queue)
    monkeypatch.setattr(
        comfy,
        "wait_for_completion",
        lambda client, base_url, prompt_id, client_id=None: {"outputs": {}},
    )
    monkeypatch.setattr(
        comfy, "extract_output_items", lambda entry: [{"filename": "result.png"}]
    )

    def fake_download(client, base_url, item, dest: Path) -> Path:
        dest.write_bytes(b"new portrait")
        return dest

    monkeypatch.setattr(comfy, "download_view", fake_download)


# ---------------------------------------------------------------------------
# 1. Casting: the official photo is the ONLY source of truth
# ---------------------------------------------------------------------------


def test_casting_prompt_drops_contradictory_pose_token() -> None:
    """``"pose,"`` inside the fidelity list contradicted the clean studio
    framing clause ("no hands blocking the face", "no weapons ... in front of
    the face"): a pose cannot be preserved while the framing is reset. The
    levi_vs_beast_v3 audit removes the token; expression/accessories/clothing
    fidelity stays."""
    assert "pose," not in comfy.CASTING_PROMPT
    assert "exact facial expression, accessories, clothing" in comfy.CASTING_PROMPT


def test_cast_characters_never_anchors_profile_over_official_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """levi_vs_beast_v3: ``character_profiles[slug]`` ("East Asian + undercut")
    was appended as a ``Character fidelity anchor`` over the OFFICIAL
    ``levi_ackerman.jpg``, and Qwen Edit re-cast Levi as a shaved military
    soldier. With references on disk the photo IS the source of truth: the
    Director sheet must never join the Qwen Edit prompt (it survives only for
    the Z-Image no-photo fallback and the VLM reconciliation gate)."""
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    # Vertical real JPEG: aspect normalization is a no-op, the upload name is
    # stable and the test focuses purely on the prompt contract.
    (refs_dir / f"{SLUG}.jpg").write_bytes(_jpeg_bytes(width=900, height=1600))

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path,
        [NAME],
        settings=_settings(),
        client=_client(),
        character_profiles={
            SLUG: "East Asian man, black hair with undercut sides, stern eyes"
        },
    )

    assert results[0].status == "cast"
    prompt = captured["workflow"]["2"]["inputs"]["prompt"]
    # Single plain photo -> the plain universal prompt, VERBATIM: no prefix,
    # no fidelity anchor, no profile fragment.
    assert prompt == comfy.CASTING_PROMPT
    assert "Character fidelity anchor" not in prompt
    assert "undercut" not in prompt.lower()


# ---------------------------------------------------------------------------
# 2. Aspect normalization: horizontal refs never drag a 9:16 project landscape
# ---------------------------------------------------------------------------


def test_normalize_ref_aspect_crops_landscape_to_vertical_center(
    tmp_path: Path,
) -> None:
    """A 1600x900 web reference in a 9:16 project is center-cropped to a 3:4
    vertical window (new_w = max(64, round(height * 0.75)) = 675, full height
    kept) and saved as a temp PNG; the original file is NEVER mutated."""
    src = tmp_path / "beast_titan.jpg"
    img = PILImage.new("RGB", (1600, 900), (0, 0, 0))
    # Paint ONLY the exact center-crop window white so the crop is verifiable:
    # left = (1600 - 675) // 2 = 462, window = columns 462..1136.
    ImageDraw.Draw(img).rectangle([462, 0, 1136, 899], fill=(255, 255, 255))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    src.write_bytes(buffer.getvalue())

    dest_dir = tmp_path / "norm"
    out = comfy._normalize_ref_aspect(src, landscape=False, dest_dir=dest_dir)

    assert out != src
    assert out.parent == dest_dir
    with PILImage.open(out) as cropped:
        width, height = cropped.size
        assert width < height  # vertical
        assert height == 900  # full height kept
        assert width == max(64, round(900 * 0.75))  # 675
        # The crop is the center window (all-white painted region; JPEG
        # ringing may shave 1 level off the very edge pixels).
        assert all(lo >= 250 for lo, _hi in cropped.getextrema())
    # 00_refs-style originals are never mutated.
    with PILImage.open(src) as original:
        assert original.size == (1600, 900)
        assert original.getextrema()[0][0] == 0  # black margin still present


def test_normalize_ref_aspect_keeps_vertical_ref_intact(tmp_path: Path) -> None:
    """600x900 is already vertical: returned untouched (no crop, no copy)."""
    src = tmp_path / f"{SLUG}.jpg"
    src.write_bytes(_jpeg_bytes(width=600, height=900))

    out = comfy._normalize_ref_aspect(
        src, landscape=False, dest_dir=tmp_path / "norm"
    )

    assert out == src


def test_normalize_ref_aspect_landscape_project_keeps_horizontal_ref(
    tmp_path: Path,
) -> None:
    """16:9 projects keep horizontal references untouched (no crop)."""
    src = tmp_path / "beast_titan.jpg"
    src.write_bytes(_jpeg_bytes(width=1600, height=900))

    out = comfy._normalize_ref_aspect(
        src, landscape=True, dest_dir=tmp_path / "norm"
    )

    assert out == src


def test_normalize_ref_aspect_unreadable_file_fails_safe(tmp_path: Path) -> None:
    """Corrupt/non-image references fail safe to the original path (fake-byte
    fixtures in the suite must keep uploading under their original names)."""
    src = tmp_path / "corrupt.jpg"
    src.write_bytes(b"not an image at all")

    out = comfy._normalize_ref_aspect(
        src, landscape=False, dest_dir=tmp_path / "norm"
    )

    assert out == src


def test_cast_characters_uploads_vertical_crop_for_916_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end wiring: a 9:16 project (manifest aspect_ratio 9:16) with a
    horizontal web reference uploads the center-cropped vertical PNG instead
    of the 16:9 original, and ``00_refs/`` is never mutated."""
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / "beast_titan.jpg").write_bytes(_jpeg_bytes(width=1600, height=900))

    # Fail-safe manifest read: SimpleNamespace stands in for ProjectManifest.
    monkeypatch.setattr(
        comfy,
        "load_manifest",
        lambda project_dir: SimpleNamespace(aspect_ratio="9:16", v2v_mode=False),
    )
    uploads: list[str] = []
    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured, uploads=uploads)

    results = comfy.cast_characters(
        tmp_path, ["Beast Titan"], settings=_settings(), client=_client()
    )

    assert results[0].status == "cast"
    # The uploaded reference is the normalized vertical crop, not the 16:9
    # original: FluxKontextImageScale can no longer drag the keyframe sideways.
    assert uploads == ["beast_titan_vertical.png"]
    with PILImage.open(refs_dir / "beast_titan.jpg") as original:
        assert original.size == (1600, 900)  # 00_refs/ untouched


# ---------------------------------------------------------------------------
# 3. Director prompt: combat continuity, subject isolation, monster anatomy,
#    no literal gore
# ---------------------------------------------------------------------------


def _prompt_normalized() -> str:
    """Whitespace-normalized system prompt: pins survive reflowing."""
    return " ".join(GEMINI_SYSTEM_PROMPT.split())


def test_system_prompt_pins_combat_continuity_no_flashbacks() -> None:
    """levi_vs_beast_v3: Gemini inserted a flashback of 3 soldiers talking in
    the middle of the fight, breaking the combat sequence. The prompt must
    forbid mid-fight flashbacks and demand chronological blow-by-blow
    escalation with cause-and-effect between shot pairs."""
    prompt = _prompt_normalized()
    assert "COMBAT CONTINUITY (NO MID-FIGHT FLASHBACKS)" in prompt
    assert "OMIT flashback exposition" in prompt
    assert "calm talking-head shots in the middle of the fight" in prompt
    assert "blow by blow" in prompt


def test_system_prompt_pins_single_subject_isolation() -> None:
    """levi_vs_beast_v3: single-character scenes described another creature's
    face and Qwen Edit fused Levi's face onto the werewolf/bear or shoved the
    blades into his own mouth. One picture-1 scene must describe ONLY picture
    1, resolved with clean shot/counter-shot sequencing."""
    prompt = _prompt_normalized()
    assert "SINGLE-SUBJECT ISOLATION (ZERO FACE MERGE)" in prompt
    assert "EXCLUSIVELY picture 1" in prompt
    assert "shot/counter-shot" in prompt


def test_system_prompt_pins_humanoid_giant_anatomy() -> None:
    """levi_vs_beast_v3: "ape-human hybrid" made Qwen Edit draw a common zoo
    gorilla. Furred humanoid titans need the explicit humanoid facial
    anatomy, and the zoo-animal words are forbidden near the face."""
    prompt = _prompt_normalized()
    assert "HUMANOID GIANT / MONSTER ANATOMY (NO ZOO ANIMALS)" in prompt
    assert "gaunt pale human-like face" in prompt
    assert "pointed elf-like ears" in prompt
    assert '"ape", "gorilla", "monkey" or "chimp"' in prompt


def test_system_prompt_pins_no_literal_gore_traps() -> None:
    """levi_vs_beast_v3: "chunks of meat" drew raw butcher-shop steaks. The
    trap words are forbidden and the atmospheric replacement is mandated."""
    prompt = _prompt_normalized()
    assert "NO LITERAL GORE TRAPS" in prompt
    assert '"chunks of meat"' in prompt
    assert '"pieces of meat"' in prompt
    assert (
        "dark crimson blood mist, billowing white steam, flying sparks, "
        "shockwave dust" in prompt
    )


# ---------------------------------------------------------------------------
# 4. Web reference downloads: full browser headers
# ---------------------------------------------------------------------------


def test_web_ref_headers_carry_referer_and_accept() -> None:
    """static.wikia.nocookie.net answered 403 Forbidden to the UA-only header
    set: every reference download now carries a fandom Referer and an image
    Accept header alongside the browser User-Agent."""
    headers = refs._WEB_REF_HEADERS
    assert "User-Agent" in headers
    assert headers["Referer"] == "https://www.fandom.com/"
    assert "image/webp" in headers["Accept"]


# ---------------------------------------------------------------------------
# 5. Reconcile prompt: close face portraits outrank distant action captures
# ---------------------------------------------------------------------------


def test_reconcile_prompt_penalizes_tiny_distant_faces() -> None:
    """levi_vs_beast_v3: the chosen web photo was a far-away action capture
    with a tiny face. The quality_score scale must reward clean close-ups/
    busts (5) and penalize full-body long shots with tiny/occluded/blurry
    faces (1-2) so the candidate selector always prefers a face portrait."""
    prompt = " ".join(vision.RECONCILE_PROMPT.split()).lower()
    assert "quality_score" in prompt
    assert "close-up" in prompt or "close up" in prompt
    assert "bust" in prompt
    assert "tiny" in prompt
    assert "long shot" in prompt
    assert "blurry" in prompt


# ---------------------------------------------------------------------------
# 6. mahoraga_casting fix: the non-human creature casting route
# ---------------------------------------------------------------------------


def test_is_creature_profile_marks_only_non_human_sheets() -> None:
    """mahoraga_casting fix: the casting route swaps its prompt BASE for
    the non-human anatomy route when the Director's sheet declares a
    creature. Token set (word-boundary, case-insensitive):
    non-human/non_human/monster/shikigami/creature/kaiju/titan/eyeless —
    deliberately wider than vision._CREATURE_PROFILE_RE (which only guards
    the reconcile mutations)."""
    for sheet in (
        "faceless shikigami, white wheel-shaped halo",
        "NON-HUMAN colossus, 60 m tall",
        "non_human titan",
        "monster, six arms, dark fur",
        "ancient kaiju silhouette",
        "eyeless specter of the pit",
        "dark creature of the void",
        "Shikigami of the abyss",
    ):
        assert comfy._is_creature_profile(sheet), sheet
    for sheet in (
        "pale slim man, black undercut",
        # No word boundary after "titan" inside "titanium".
        "titanium frame glasses",
        "",
    ):
        assert not comfy._is_creature_profile(sheet), sheet


def test_casting_prompt_creature_flag_swaps_the_base_prompt() -> None:
    """creature=True swaps CASTING_PROMPT for CREATURE_CASTING_PROMPT (the
    full-silhouette non-human anatomy route — the human head-and-shoulders
    framing drew a young man's face on Mahoraga's shikigami body). The
    profile sheet still NEVER re-enters as a fidelity anchor: the flag is
    what carries the creature intent."""
    ref = Path(f"{SLUG}.jpg")
    # Single plain photo -> the plain universal prompt, VERBATIM.
    assert comfy._casting_prompt([ref]) == comfy.CASTING_PROMPT
    # ...and with creature=True the creature base takes its place.
    assert (
        comfy._casting_prompt([ref], creature=True)
        == comfy.CREATURE_CASTING_PROMPT
    )
    # The creature base composes with the fidelity anchor like any base
    # (a non-empty profile still anchors — the flag never re-enables it by
    # itself, and the anchor never overrides the non-human contract).
    prompt = comfy._casting_prompt([ref], "some sheet", creature=True)
    assert prompt.startswith(comfy.CREATURE_CASTING_PROMPT)
    assert "Character fidelity anchor" in prompt


def test_cast_characters_z_image_creature_route_uses_the_creature_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mahoraga_casting fix: the Z-Image-Turbo text-only route (no anime
    reference on disk) selects PROFILE_CREATURE_CASTING_PROMPT for a
    creature sheet — the human head-and-shoulders framing would draw a
    human face on the creature — while a human sheet keeps the classic
    PROFILE_CASTING_PROMPT. The sheet rides verbatim inside the template."""
    (tmp_path / "00_refs").mkdir(parents=True)  # empty: no refs on disk
    prompts: list[str] = []

    def fake_patch(workflow: dict, *, prompt: str, **kwargs: Any) -> dict:
        prompts.append(prompt)
        return workflow

    monkeypatch.setattr(comfy, "load_workflow", lambda wf_name: {})
    monkeypatch.setattr(comfy, "patch_z_image_workflow", fake_patch)
    monkeypatch.setattr(comfy, "queue_prompt", lambda c, b, w, cid: "pid-1")
    monkeypatch.setattr(
        comfy, "wait_for_completion", lambda c, b, pid, client_id=None: {"outputs": {}}
    )
    monkeypatch.setattr(
        comfy, "extract_output_items", lambda entry: [{"filename": "result.png"}]
    )

    def fake_download(client, base_url, item, dest: Path) -> Path:
        dest.write_bytes(b"portrait")
        return dest

    monkeypatch.setattr(comfy, "download_view", fake_download)

    creature_sheet = (
        "faceless shikigami, white wheel-shaped halo, six arms, "
        "no human facial features"
    )
    human_sheet = "pale slim man, black undercut"
    results = comfy.cast_characters(
        tmp_path,
        ["Mahoraga", "Levi Ackerman"],
        settings=_settings(),
        client=_client(),
        character_profiles={"mahoraga": creature_sheet, "levi_ackerman": human_sheet},
    )

    assert [r.status for r in results] == ["cast", "cast"]
    assert len(prompts) == 2
    # Creature sheet -> the non-human anatomy template, sheet verbatim.
    assert prompts[0] == comfy.PROFILE_CREATURE_CASTING_PROMPT.format(
        profile=creature_sheet
    )
    assert "NON-HUMAN creature" in prompts[0]
    # Human sheet -> the classic head-and-shoulders template, untouched.
    assert prompts[1] == comfy.PROFILE_CASTING_PROMPT.format(profile=human_sheet)