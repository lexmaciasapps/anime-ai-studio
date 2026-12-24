"""Settei & multi-angle casting tests.

Covers: ``find_character_refs`` priority/discovery (settei sheet first, numbered
multi-angle photos in numeric order, plain portrait last, cast-portrait
exclusion), the settei and multi-angle casting prompts, ``LoadImage`` cloning
for ``image2`` in ``cast_characters``, stale-portrait detection for ANY
reference kind, and the Safebooru / Jikan-pictures download chain.

Everything is mocked (httpx MockTransport, stubbed ComfyUI side effects): no
GPU, no real network and no workflow files on disk are touched.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage

from studio import comfy, refs
from studio.config import Settings

SLUG = "itachi_uchiha"
NAME = "Itachi Uchiha"


def _jpeg_bytes(width: int = 8, height: int = 8) -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), (40, 20, 20)).save(buffer, format="JPEG")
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
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]
) -> None:
    """Stub every ComfyUI side effect and capture the patched workflow."""
    monkeypatch.setattr(
        comfy, "upload_image", lambda client, base_url, path: f"up_{path.name}"
    )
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


def _loadimage_clones(workflow: dict[str, Any]) -> list[str]:
    """Ids of the cloned LoadImage nodes (everything except the original "1")."""
    return [
        node_id
        for node_id, node in workflow.items()
        if node["class_type"] == "LoadImage" and node_id != "1"
    ]


# ---------------------------------------------------------------------------
# find_character_refs: priority and discovery
# ---------------------------------------------------------------------------


def test_find_character_refs_settei_first_then_numbered_capped_at_3(
    tmp_path: Path,
) -> None:
    (tmp_path / f"{SLUG}_settei.jpg").write_bytes(b"s")
    for index in (1, 2, 3):
        (tmp_path / f"{SLUG}_{index}.jpg").write_bytes(b"s")
    (tmp_path / f"{SLUG}.jpg").write_bytes(b"s")

    found = refs.find_character_refs(tmp_path, SLUG)

    assert [path.name for path in found] == [
        f"{SLUG}_settei.jpg",
        f"{SLUG}_1.jpg",
        f"{SLUG}_2.jpg",
    ]


def test_find_character_refs_numbered_photos_keep_numeric_order(
    tmp_path: Path,
) -> None:
    # Creation order differs from numeric order: discovery must still be 1, 2, 3.
    for index in (3, 1, 2):
        (tmp_path / f"{SLUG}_{index}.jpg").write_bytes(b"s")

    found = refs.find_character_refs(tmp_path, SLUG)

    assert [path.name for path in found] == [
        f"{SLUG}_1.jpg",
        f"{SLUG}_2.jpg",
        f"{SLUG}_3.jpg",
    ]


def test_find_character_refs_plain_photo_fallback_and_real_excluded(
    tmp_path: Path,
) -> None:
    (tmp_path / f"{SLUG}.jpg").write_bytes(b"s")
    (tmp_path / f"{SLUG}.png").write_bytes(b"s")
    (tmp_path / f"{SLUG}_real.png").write_bytes(b"s")

    found = refs.find_character_refs(tmp_path, SLUG)

    assert [path.name for path in found] == [f"{SLUG}.jpg", f"{SLUG}.png"]

    # A lone cast portrait is never a character reference.
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    (lonely / f"{SLUG}_real.png").write_bytes(b"s")
    assert refs.find_character_refs(lonely, SLUG) == []


def test_find_character_refs_empty_dir_returns_empty(tmp_path: Path) -> None:
    assert refs.find_character_refs(tmp_path, SLUG) == []


# ---------------------------------------------------------------------------
# Casting prompts: settei turnaround, multi-angle triangulation, anchor
# ---------------------------------------------------------------------------


def test_settei_prefix_verbatim_wording() -> None:
    assert comfy.SETTEI_CASTING_PREFIX == (
        "Picture 1 is an official anime studio turnaround model sheet (settei) "
        "showing this exact character from front, profile, and three-quarter "
        "angles. Cross-reference all facial angles, hair flow, nose bridge, "
        "jawline, markings, and costume details on the turnaround sheet to "
        "synthesize one single ultra-photorealistic live-action portrait "
        "facing forward. "
    )


def test_multi_angle_prefix_verbatim_wording() -> None:
    assert comfy.MULTI_ANGLE_CASTING_PREFIX == (
        "Picture 1 and picture 2 show the exact same character from different "
        "camera angles. Cross-reference all reference pictures to capture "
        "their true 3D facial bone structure, eyes, nose bridge, and "
        "hairstyle without hallucinating. Keep the skin perfectly faithful to "
        "the references: an even, flawless clear complexion - never add moles, "
        "freckles, spots, blemishes, or birthmarks; only natural anatomical "
        "shading such as the deep tear-trough creases under the eyes. "
    )


def test_casting_prompt_settei_uses_turnaround_prefix() -> None:
    prompt = comfy._casting_prompt([Path(f"{SLUG}_settei.jpg")])
    assert prompt.startswith(comfy.SETTEI_CASTING_PREFIX)
    assert comfy.CASTING_PROMPT in prompt


def test_casting_prompt_multi_angle_uses_triangulation_prefix() -> None:
    photo_refs = [Path(f"{SLUG}_1.jpg"), Path(f"{SLUG}_2.jpg")]
    prompt = comfy._casting_prompt(photo_refs)
    assert prompt.startswith(comfy.MULTI_ANGLE_CASTING_PREFIX)
    assert comfy.CASTING_PROMPT in prompt


def test_casting_prompt_single_photo_is_the_plain_casting_prompt() -> None:
    assert comfy._casting_prompt([Path(f"{SLUG}.jpg")]) == comfy.CASTING_PROMPT


def test_casting_prompt_appends_fidelity_anchor() -> None:
    prompt = comfy._casting_prompt([Path(f"{SLUG}.jpg")], "Raven hair, sharingan eyes")
    assert prompt == (
        f"{comfy.CASTING_PROMPT} Character fidelity anchor: "
        "Raven hair, sharingan eyes."
    )


# ---------------------------------------------------------------------------
# cast_characters: settei picture 1, multi-photo LoadImage cloning
# ---------------------------------------------------------------------------


def test_cast_characters_settei_uses_turnaround_prompt_and_sheet_as_picture_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / f"{SLUG}_settei.jpg").write_bytes(b"official turnaround sheet")
    (refs_dir / f"{SLUG}.jpg").write_bytes(b"face close-up")

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path,
        [NAME],
        settings=_settings(),
        client=_client(),
        character_profiles={SLUG: "Raven hair, sharingan eyes"},
    )

    assert results[0].status == "cast"
    workflow = captured["workflow"]
    # Settei is picture 1; the plain close-up joins as picture 2 (a clone).
    assert workflow["1"]["inputs"]["image"] == f"up_{SLUG}_settei.jpg"
    clone_ids = _loadimage_clones(workflow)
    assert len(clone_ids) == 1
    assert workflow[clone_ids[0]]["inputs"]["image"] == f"up_{SLUG}.jpg"
    prompt = workflow["2"]["inputs"]["prompt"]
    assert prompt.startswith(comfy.SETTEI_CASTING_PREFIX)
    # levi_vs_beast_v3: the reference photo is the fidelity anchor — the
    # Director's profile never joins the prompt while refs exist.
    assert prompt == comfy.SETTEI_CASTING_PREFIX + comfy.CASTING_PROMPT
    assert "Character fidelity anchor" not in prompt


def test_cast_characters_two_numbered_photos_clone_loadimage_for_image2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    (refs_dir / f"{SLUG}_1.jpg").write_bytes(b"angle one")
    (refs_dir / f"{SLUG}_2.jpg").write_bytes(b"angle two")

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path, [NAME], settings=_settings(), client=_client()
    )

    assert results[0].status == "cast"
    workflow = captured["workflow"]
    # Picture 1 keeps the original LoadImage node; picture 2 is a clone.
    assert workflow["1"]["inputs"]["image"] == f"up_{SLUG}_1.jpg"
    clone_ids = _loadimage_clones(workflow)
    assert len(clone_ids) == 1
    assert workflow[clone_ids[0]]["inputs"]["image"] == f"up_{SLUG}_2.jpg"
    # The clone is wired into image2 of BOTH text encoders.
    for encoder_id in ("2", "3"):
        assert workflow[encoder_id]["inputs"]["image2"] == [clone_ids[0], 0]
    assert workflow["2"]["inputs"]["prompt"].startswith(
        comfy.MULTI_ANGLE_CASTING_PREFIX
    )
    # The negative prompt stays empty (never push Qwen Edit to "normalize").
    assert workflow["3"]["inputs"]["prompt"] == ""


# ---------------------------------------------------------------------------
# Stale detection: ANY reference newer than the portrait re-casts
# ---------------------------------------------------------------------------


def test_cast_characters_recasts_when_settei_is_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    real_path = refs_dir / f"{SLUG}_real.png"
    settei_path = refs_dir / f"{SLUG}_settei.jpg"
    real_path.write_bytes(b"old portrait")
    settei_path.write_bytes(b"new settei sheet")
    os.utime(real_path, (1000, 1000))
    os.utime(settei_path, (2000, 2000))

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path, [NAME], settings=_settings(), client=_client()
    )

    assert results[0].status == "cast"
    assert real_path.read_bytes() == b"new portrait"


def test_cast_characters_recasts_when_any_numbered_ref_is_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stale numbered photo among fresh ones still invalidates the portrait."""
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    real_path = refs_dir / f"{SLUG}_real.png"
    real_path.write_bytes(b"old portrait")
    for index, mtime in ((1, 1000), (2, 2000), (3, 1000)):
        path = refs_dir / f"{SLUG}_{index}.jpg"
        path.write_bytes(b"angle")
        os.utime(path, (mtime, mtime))
    os.utime(real_path, (1500, 1500))

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path, [NAME], settings=_settings(), client=_client()
    )

    assert results[0].status == "cast"


def test_cast_characters_skips_when_portrait_is_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs_dir = tmp_path / "00_refs"
    refs_dir.mkdir(parents=True)
    real_path = refs_dir / f"{SLUG}_real.png"
    real_path.write_bytes(b"fresh portrait")
    settei_path = refs_dir / f"{SLUG}_settei.jpg"
    settei_path.write_bytes(b"sheet")
    os.utime(settei_path, (1000, 1000))
    os.utime(real_path, (2000, 2000))

    captured: dict[str, Any] = {}
    _stub_comfy_side_effects(monkeypatch, captured)

    results = comfy.cast_characters(
        tmp_path, [NAME], settings=_settings(), client=_client()
    )

    assert results[0].status == "skipped"
    assert "workflow" not in captured
    assert real_path.read_bytes() == b"fresh portrait"


# ---------------------------------------------------------------------------
# Download chain: Safebooru settei, Jikan pictures, never overwrite
# ---------------------------------------------------------------------------


def test_safebooru_settei_downloads_highest_resolution_original(
    tmp_path: Path,
) -> None:
    project = tmp_path / "proj"
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path == "/index.php":
            assert "model_sheet" in str(request.url)
            return httpx.Response(
                200,
                json=[
                    {
                        "file_url": "https://safebooru.org/data/small.jpg",
                        "width": 400,
                        "height": 400,
                    },
                    {
                        "file_url": "https://safebooru.org/data/huge.jpg",
                        "width": 1600,
                        "height": 2400,
                    },
                ],
            )
        return httpx.Response(200, content=_jpeg_bytes(64, 96))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs([NAME], project, client=client)

    assert results[0].status == "downloaded"
    assert results[0].source == "safebooru"
    dest = project / "00_refs" / f"{SLUG}_settei.jpg"
    assert dest.is_file()
    with PILImage.open(dest) as image:
        image.verify()
    # The highest-resolution original is the one downloaded, not the first post.
    assert any("huge.jpg" in call for call in calls)


def test_manual_settei_is_never_overwritten(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    refs_dir = project / "00_refs"
    refs_dir.mkdir(parents=True)
    manual = refs_dir / f"{SLUG}_settei.jpg"
    manual.write_bytes(b"manual sheet")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            f"network call made despite a manual reference: {request.url}"
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs([NAME], project, client=client)

    assert results[0].status == "kept"
    assert manual.read_bytes() == b"manual sheet"


def test_jikan_pictures_download_up_to_three_numbered_angles(
    tmp_path: Path,
) -> None:
    project = tmp_path / "proj"

    def handler(request: httpx.Request) -> httpx.Response:
        url = request.url
        if url.host == "safebooru.org":
            return httpx.Response(200, json=[])  # no model sheet exists
        if url.path == "/v4/characters":
            return httpx.Response(200, json={"data": [{"mal_id": 431}]})
        if url.path == "/v4/characters/431/pictures":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"jpg": {"url": "https://cdn.myanimelist.net/p/1.jpg"}},
                        {"jpg": {"url": "https://cdn.myanimelist.net/p/2.jpg"}},
                        {"jpg": {"url": "https://cdn.myanimelist.net/p/3.jpg"}},
                        {"jpg": {"url": "https://cdn.myanimelist.net/p/4.jpg"}},
                    ]
                },
            )
        return httpx.Response(200, content=_jpeg_bytes(32, 32))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs([NAME], project, client=client)

    refs_dir = project / "00_refs"
    assert results[0].status == "downloaded"
    assert results[0].source == "jikan-pictures"
    assert (refs_dir / f"{SLUG}_1.jpg").is_file()
    assert (refs_dir / f"{SLUG}_2.jpg").is_file()
    assert (refs_dir / f"{SLUG}_3.jpg").is_file()
    # Only 3 distinct angles; the 4th picture and the plain portrait are not made.
    assert not (refs_dir / f"{SLUG}_4.jpg").exists()
    assert not (refs_dir / f"{SLUG}.jpg").exists()