"""Unit tests for Bloque 2 (mocked httpx only: no GPU, no real network).

Covers: Bloque 1 manifest backward compatibility, Qwen4 thinking sampling params,
VRAM handshake (vram), anime reference fetching (refs), dynamic patching of the
three real ComfyUI workflows, incremental render selection, and end-to-end
render flows against httpx.MockTransport.
"""

from __future__ import annotations

import html
import io
import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image as PILImage
from pydantic import ValidationError

from studio import comfy, director, prompts, refs, vram
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

REPO_ROOT = Path(__file__).resolve().parents[1]

# Port 9 (discard) never listens: WebSocket attempts fail fast and the polling
# fallback is exercised through MockTransport instead of a real ComfyUI.
DEAD_COMFYUI_URL = "http://127.0.0.1:9"


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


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
    """Return a valid Bloque 2 manifest dict (4 scenes summing to 15.0s)."""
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


def bloquel_one_manifest_dict() -> dict:
    """A manifest dict shaped exactly like a Bloque 1 file: no ``characters``,
    no ``character_refs``, no ``seed`` anywhere."""
    data = make_manifest()
    data.pop("characters", None)
    for scene in data["scenes"]:
        scene.pop("character_refs", None)
        scene.pop("seed", None)
    return data


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (140, 20, 20)).save(buffer, format="PNG")
    return buffer.getvalue()


def jpg_bytes() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 8), (20, 140, 20)).save(buffer, format="JPEG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Backward compatibility (Bloque 1 manifests)
# ---------------------------------------------------------------------------


def test_bloquel_one_manifest_loads_with_new_field_defaults() -> None:
    manifest = ProjectManifest.model_validate(bloquel_one_manifest_dict())
    assert manifest.characters == []
    assert manifest.character_profiles == {}
    assert all(scene.character_refs == [] for scene in manifest.scenes)
    assert all(scene.seed is None for scene in manifest.scenes)


def test_character_profiles_load_when_present() -> None:
    profiles = {
        "ryomen_sukuna": (
            "Young Japanese man, short spiky matte pink-salmon hair with dark "
            "shaved undercut sides, crimson red human eyes, symmetrical black "
            "facial tattoos across forehead, nose bridge, cheeks and chin, white "
            "kimono with black collar and dark scarf."
        ),
        "satoru_gojo": (
            "Tall Japanese man, white spiky hair, natural vivid crystal sky-blue "
            "human eyes with subtle white eyelashes, black uniform with high collar."
        ),
    }
    manifest = ProjectManifest.model_validate(make_manifest(character_profiles=profiles))
    assert manifest.character_profiles == profiles


# ---------------------------------------------------------------------------
# Director prompt: fixed character sheet + anti-artifact rules
# ---------------------------------------------------------------------------


def test_director_prompt_pins_character_profiles_and_anti_artifact_rules() -> None:
    text = " ".join(prompts.DIRECTOR_SYSTEM_PROMPT.split())
    # The fixed visual sheet is part of the output contract, generated before scenes
    assert '"character_profiles"' in text
    assert "character_profiles" in text
    # Canonical-fidelity example (Sukuna Shibuya form) is pinned in the rules
    assert "pink-salmon" in text
    # Identity fidelity lives in the reference photos, NEVER in traits
    # repeated per scene (adult_gon_vs_meruem v2 — pinned in the dedicated
    # REFERENCE PHOTOS test below).
    assert "REFERENCE PHOTOS ARE THE ONLY IDENTITY TRUTH" in text
    # Anti-mask rule: half-removed garments over the face are explicitly banned
    assert "blindfold halfway down the nose" in text
    assert "pulling blindfold across nose bridge" in text
    # No "or" alternatives inside character_profiles (the model draws both at once)
    assert "blindfold or sunglasses" in text
    # Natural human eyes rule: LED/glowing artifacts are explicitly banned
    for banned in ("blindingly bright", "glowing eyes", "laser", "luminous"):
        assert banned in text, f"prompt must forbid {banned!r} for eyes"
    assert "natural vivid crystal sky-blue human eyes with subtle white eyelashes" in text


def test_director_prompt_makes_reference_photos_the_only_identity_truth() -> None:
    """adult_gon_vs_meruem v2: the Director repeated GUESSED traits (a lion
    mane, invented wardrobe) in EVERY image_prompt and overrode the cast
    photos with them. The repeat-traits rule is GONE: scenes with
    character_refs describe ONLY pose/action/expression/framing/lens/lighting/
    energy effects/environment; identity and wardrobe live in the reference
    photos (picture 1/2/3); cumulative wounds ride damage_state.
    character_profiles survives as the INITIAL reference sheet only — audited
    and reconciled against 00_refs/ before casting, used only when no photo
    exists."""
    text = " ".join(prompts.DIRECTOR_SYSTEM_PROMPT.split())
    # The old per-scene repetition requirement is gone (all three places).
    assert (
        "image_prompt must repeat the exact traits from character_profiles"
        not in text
    )
    assert "every scene image_prompt repeats those traits" not in text
    assert "in every scene image_prompt where the character appears" not in text
    # The new rule: the photos are the ONLY identity truth ...
    assert "REFERENCE PHOTOS ARE THE ONLY IDENTITY TRUTH" in text
    assert (
        "ONLY pose, action, expression, framing, lens, lighting, energy "
        "effects and environment" in text
    )
    assert 'Cumulative wounds travel in "damage_state", never inside the image_prompt' in text
    # ... and character_profiles is demoted to the initial sheet.
    assert "character_profiles is ONLY the initial reference sheet" in text
    assert "reconciled against the official references in 00_refs/ before casting" in text


def test_character_refs_are_normalized_and_capped() -> None:
    scene = Scene.model_validate(make_scene(character_refs=["Ryomen Sukuna", "Satoru Gojo"]))
    assert scene.character_refs == ["ryomen_sukuna", "satoru_gojo"]
    with pytest.raises(ValidationError):
        Scene.model_validate(make_scene(character_refs=["a", "b", "c", "d"]))


# ---------------------------------------------------------------------------
# Director: official Qwen4-35B-A3B sampling parameters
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
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeOpenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def test_thinking_true_sends_official_qwen4_params() -> None:
    client = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest(
        "idea", settings=make_settings(), client=client, thinking=True
    )
    call = client.chat.completions.calls[0]
    assert call["temperature"] == 1.0
    assert call["top_p"] == 0.95
    assert call["presence_penalty"] == 0.0
    assert call["extra_body"] == {"top_k": 20}


def test_thinking_false_sends_official_qwen4_params() -> None:
    client = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest(
        "idea", settings=make_settings(), client=client, thinking=False
    )
    call = client.chat.completions.calls[0]
    assert call["temperature"] == 0.7
    assert call["top_p"] == 0.80
    assert call["presence_penalty"] == 1.5
    assert call["extra_body"] == {"top_k": 20, "reasoning_effort": "none"}


def test_json_correction_retry_forces_no_thinking() -> None:
    broken = json.dumps(make_manifest(project_id="INVALID SLUG"))
    fixed = json.dumps(make_manifest())
    client = _FakeOpenAIClient([broken, fixed])
    manifest = director.generate_manifest(
        "idea", settings=make_settings(), client=client, thinking=True
    )
    assert manifest.project_id == "test_reel"
    calls = client.chat.completions.calls
    assert len(calls) == 2
    assert calls[0]["temperature"] == 1.0
    assert calls[1]["temperature"] == 0.7
    assert calls[1]["extra_body"] == {"top_k": 20, "reasoning_effort": "none"}


def test_thinking_defaults_to_settings_llm_thinking() -> None:
    client = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest("idea", settings=make_settings(), client=client)
    assert client.chat.completions.calls[0]["temperature"] == 1.0

    client_off = _FakeOpenAIClient([json.dumps(make_manifest())])
    director.generate_manifest(
        "idea", settings=make_settings(llm_thinking=False), client=client_off
    )
    assert client_off.chat.completions.calls[0]["temperature"] == 0.7


# ---------------------------------------------------------------------------
# vram: Strata <-> ComfyUI handshake
# ---------------------------------------------------------------------------


def test_unload_strata_posts_expected_request() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["authorization"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings(
        llm_base_url="http://127.0.0.1:8080/v1", llm_api_key="test-key"
    )
    assert vram.unload_strata(settings=settings, client=client, settle_sec=0.0) is True
    # The load/unload control plane lives at the SERVER ROOT even though
    # LLM_BASE_URL points at the OpenAI-compatible /v1 API: the Strata web UI
    # itself calls root-relative "unload". POSTing under /v1 hits a 404 and
    # leaves ~30 GB of weights resident, OOMing ComfyUI on the next GPU run.
    assert seen["url"] == "http://127.0.0.1:8080/unload"
    assert seen["method"] == "POST"
    assert seen["authorization"] == "Bearer test-key"
    assert seen["body"] == {}


def test_unload_strata_retries_on_409_busy_until_idle() -> None:
    """The engine answers 409 {"status": "busy"} while an inference request is
    in flight (OpenCode fires overlapping completions at tool-result
    boundaries). The unload must retry until the engine drains instead of
    giving up and leaving ComfyUI to OOM."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(409, json={"status": "busy"})
        return httpx.Response(200, json={"status": "unloaded"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings()
    assert (
        vram.unload_strata(
            settings=settings,
            client=client,
            settle_sec=0.0,
            busy_retry_sec=0.0,
            busy_timeout_sec=30.0,
        )
        is True
    )
    assert calls["n"] == 3


def test_unload_strata_gives_up_when_busy_never_clears() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(409, json={"status": "busy"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings()
    with pytest.warns(UserWarning):
        assert (
            vram.unload_strata(
                settings=settings,
                client=client,
                settle_sec=0.0,
                busy_retry_sec=0.0,
                busy_timeout_sec=0.0,
            )
            is False
        )
    assert calls["n"] == 1


def test_unload_strata_is_silent_failure_when_strata_is_off() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    settings = make_settings()
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.warns(UserWarning):
        assert vram.unload_strata(settings=settings, client=client) is False
    assert settings.llm_base_url  # settings used, just unreachable


def test_unload_strata_handles_base_url_without_v1_suffix() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings(llm_base_url="http://127.0.0.1:8080")
    assert vram.unload_strata(settings=settings, client=client, settle_sec=0.0) is True
    assert seen["url"] == "http://127.0.0.1:8080/unload"


def test_free_comfyui_posts_unload_payload() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"status": "success"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings(comfyui_url="http://127.0.0.1:8188")
    assert vram.free_comfyui(settings=settings, client=client) is True
    assert seen["url"] == "http://127.0.0.1:8188/free"
    assert seen["body"] == {"unload_models": True, "free_memory": True}


def test_check_comfyui_health_ok() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/system_stats"
        return httpx.Response(200, json={"system": {}, "devices": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert vram.check_comfyui_health(settings=make_settings(), client=client) is None


def test_check_comfyui_health_raises_clear_runtime_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = make_settings(comfyui_url="http://127.0.0.1:8188")
    with pytest.raises(RuntimeError, match="8188"):
        vram.check_comfyui_health(settings=settings, client=client)


# ---------------------------------------------------------------------------
# refs: automatic anime reference fetching
# ---------------------------------------------------------------------------


def test_slugify_name() -> None:
    assert refs.slugify_name("Ryomen Sukuna") == "ryomen_sukuna"
    assert refs.slugify_name("Satoru Gojo") == "satoru_gojo"
    assert refs.slugify_name("  Megumi  Fushiguro! ") == "megumi_fushiguro"
    assert refs.slugify_name("Tiger & Bunny") == "tiger_bunny"


def _make_project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    return project


def test_existing_ref_is_never_overwritten(tmp_path) -> None:
    project = _make_project(tmp_path)
    existing = project / "00_refs" / "ryomen_sukuna.jpg"
    existing.write_bytes(b"manual-user-image")
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(str(request.url))
        return httpx.Response(200, json={"data": None})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert attempts == []
    assert existing.read_bytes() == b"manual-user-image"
    assert results[0].status == "kept"
    assert results[0].path == existing


def test_anilist_is_preferred_source(tmp_path) -> None:
    project = _make_project(tmp_path)
    data = jpg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            body = json.loads(request.content)
            assert body["variables"] == {"name": "Ryomen Sukuna"}
            # The resilient Page query must be used (never Character(search:),
            # which can answer HTTP 404 when there is no exact match).
            query = " ".join(body["query"].split())
            assert "Page(page: 1, perPage: 5)" in query
            assert "characters(search: $name)" in query
            assert "Character(search:" not in query
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {
                                        "full": "Ryomen Sukuna",
                                        "native": "両面 宿儺",
                                    },
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/1/large.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert results[0].status == "downloaded"
    assert results[0].source == "anilist"
    dest = project / "00_refs" / "ryomen_sukuna.jpg"
    assert dest.is_file()
    with PILImage.open(dest) as img:
        img.verify()


def test_anilist_retries_full_name_then_given_name(tmp_path) -> None:
    """Empty result for 'Ryomen Sukuna' -> automatic retry with the GIVEN
    name 'Ryomen'. The ladder never retries a bare surname: a surname-only
    search is exactly what returns the wrong character."""
    project = _make_project(tmp_path)
    data = jpg_bytes()
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            body = json.loads(request.content)
            term = body["variables"]["name"]
            queries.append(term)
            if term == "Ryomen Sukuna":
                return httpx.Response(200, json={"data": {"Page": {"characters": []}}})
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {
                                        "full": "Ryomen Sukuna",
                                        "native": "",
                                    },
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/2/large.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert queries == ["Ryomen Sukuna", "Ryomen"]
    assert results[0].status == "downloaded"
    assert results[0].source == "anilist"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_anilist_rejects_wrong_character_with_same_surname(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """levi_vs_beast_v2 root cause: a same-series but DIFFERENT character
    ('Mikasa Ackerman' for 'Levi Ackerman') was accepted on the shared
    surname. The name gate rejects it and the ladder moves on."""
    project = _make_project(tmp_path)
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)
    anilist_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            body = json.loads(request.content)
            anilist_queries.append(body["variables"]["name"])
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {"full": "Mikasa Ackerman", "native": ""},
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/wrong.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=b"not-an-image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Levi Ackerman"], project, client=client)
    # Both ladder terms were queried; the wrong character was never used.
    assert anilist_queries == ["Levi Ackerman", "Levi"]
    assert results[0].status == "failed"
    assert not (project / "00_refs" / "levi_ackerman.jpg").exists()


def test_anilist_accepts_spelling_variant_surname(tmp_path) -> None:
    """'Zeke Jaeger' satisfies the 'Zeke Yeager' target: the surname gate is
    fuzzy (0.667 >= 0.6) so real spelling variants still resolve."""
    project = _make_project(tmp_path)
    data = jpg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {"full": "Zeke Jaeger", "native": ""},
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/zeke.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Zeke Yeager"], project, client=client)
    assert results[0].status == "downloaded"
    assert results[0].source == "anilist"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_anilist_rejects_entry_from_a_different_series(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name matches but the media titles do not overlap the series
    context: a same-name character from another franchise is rejected."""
    project = _make_project(tmp_path)
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {"full": "Levi Ackerman", "native": ""},
                                    "media": [{"romaji": "Naruto", "english": ""}],
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/wrong.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=b"not-an-image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(
        ["Levi Ackerman"], project, client=client, context="Attack on Titan"
    )
    assert results[0].status == "failed"
    assert not (project / "00_refs" / "levi_ackerman.jpg").exists()


def test_anilist_accepts_entry_when_series_context_matches(tmp_path) -> None:
    """Same series context -> the media check passes and the image is used."""
    project = _make_project(tmp_path)
    data = jpg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {"full": "Levi Ackerman", "native": ""},
                                    "media": [
                                        {"romaji": "Attack on Titan", "english": ""}
                                    ],
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/levi.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(
        ["Levi Ackerman"], project, client=client, context="Attack on Titan"
    )
    assert results[0].status == "downloaded"
    assert results[0].source == "anilist"


def test_anilist_matches_alternative_names(tmp_path) -> None:
    """The name gate also checks the 'alternative' spelling list (AniList
    stores alternate spellings there)."""
    project = _make_project(tmp_path)
    data = jpg_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "Page": {
                            "characters": [
                                {
                                    "name": {
                                        "full": "",
                                        "native": "",
                                        "alternative": ["Ryomen Sukuna"],
                                    },
                                    "image": {
                                        "large": "https://s4.anilist.co/file/char/alt.jpg"
                                    },
                                }
                            ]
                        }
                    }
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert results[0].status == "downloaded"
    assert results[0].source == "anilist"


def test_jikan_fallback_when_anilist_has_no_character(tmp_path) -> None:
    project = _make_project(tmp_path)
    data = jpg_bytes()
    anilist_queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            body = json.loads(request.content)
            anilist_queries.append(body["variables"]["name"])
            return httpx.Response(200, json={"data": {"Page": {"characters": []}}})
        if request.url.host == "api.jikan.moe":
            assert request.url.params.get("q") == "Ryomen Sukuna"
            # Jikan carries an explicit 20.0s timeout (never the 10s default).
            raw_timeout = request.extensions.get("timeout")
            assert raw_timeout is not None, "Jikan request must set an explicit timeout"
            read = (
                raw_timeout.read
                if isinstance(raw_timeout, httpx.Timeout)
                else raw_timeout["read"]
            )
            assert read == 20.0
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "images": {
                                "jpg": {
                                    "large_image_url": (
                                        "https://cdn.myanimelist.net/images/characters/1/2.jpg"
                                    )
                                }
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    # full name + given-name fallbacks all came back empty
    assert anilist_queries == ["Ryomen Sukuna", "Ryomen"]
    assert results[0].status == "downloaded"
    assert results[0].source == "jikan"
    assert (project / "00_refs" / "ryomen_sukuna.jpg").is_file()


def test_jikan_entry_matches_name_gate_and_fail_open() -> None:
    """Jikan search can return a same-series but different character; the
    name gate rejects it. Missing names fail OPEN (legacy mocks and sparse
    payloads must not regress)."""
    # fail-open: no name at all
    assert refs._jikan_entry_matches("Levi Ackerman", {}) is True
    assert refs._jikan_entry_matches("Levi Ackerman", {"name": ""}) is True
    # exact / truncated / spelling-variant
    assert refs._jikan_entry_matches("Levi Ackerman", {"name": "Levi Ackerman"}) is True
    assert refs._jikan_entry_matches("Levi Ackerman", {"name": "Levi"}) is True
    assert refs._jikan_entry_matches("Zeke Yeager", {"name": "Zeke Jaeger"}) is True
    # wrong character
    assert (
        refs._jikan_entry_matches("Levi Ackerman", {"name": "Mikasa Ackerman"}) is False
    )
    # "Family, Given" inverted order is normalized
    assert refs._jikan_entry_matches("Eren Yeager", {"name": "Yeager, Eren"}) is True
    # parenthetical nicknames are stripped before matching
    assert (
        refs._jikan_entry_matches("Levi Ackerman", {"name": "Levi (Scouts) Ackerman"})
        is True
    )
    assert (
        refs._jikan_entry_matches("Levi Ackerman", {"name": "Mikasa (Young) Ackerman"})
        is False
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_provider_network_failures_degrade_cleanly_without_abort(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AniList/Jikan network or timeout failures warn and continue; a character
    only ends as 'failed' when no provider produced a valid image."""
    project = _make_project(tmp_path)
    # The web-image ladder step is blocked here: this test is about the
    # curated providers failing cleanly, and the real ddgs client would hit
    # the network (unit tests must stay 100% offline).
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "graphql.anilist.co":
            raise httpx.ConnectError("anilist unreachable", request=request)
        if request.url.host == "api.jikan.moe":
            raise httpx.ReadTimeout("jikan timed out", request=request)
        return httpx.Response(200, content=jpg_bytes())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert results[0].status == "failed"
    assert not (project / "00_refs" / "ryomen_sukuna.jpg").exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_corrupt_download_is_rejected_and_reported(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    # Block the web-image ladder step: real ddgs would leave the mock.
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"this-is-not-an-image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert results[0].status == "failed"
    assert results[0].path is None
    assert not (project / "00_refs" / "ryomen_sukuna.jpg").exists()


# ---------------------------------------------------------------------------
# refs: web-image search ladder step + quality filter (ddgs fully mocked)
# ---------------------------------------------------------------------------


def _ref_image_bytes(width: int, height: int, color: tuple[int, int, int] = (120, 120, 120)) -> bytes:
    """A Pillow-verifiable PNG of the requested size (quality-filter tests)."""
    buffer = io.BytesIO()
    PILImage.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeDDGS:
    """Stand-in for ``ddgs.DDGS``: records queries, replays canned results.

    ``responses`` maps an exact query to its result list (per-query replies);
    without it every query replays ``results``. ``call_kwargs`` records the
    keyword arguments of every ``images()`` call (the search-call contract:
    ``headers=`` must never appear -- ddgs drops it silently).
    """

    def __init__(
        self,
        results: list[dict[str, Any]],
        error: Exception | None = None,
        responses: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self._results = results
        self._error = error
        self._responses = responses
        self.queries: list[str] = []
        self.call_kwargs: list[dict[str, Any]] = []

    def images(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        self.call_kwargs.append(kwargs)
        if self._error is not None:
            raise self._error
        if self._responses is not None:
            return list(self._responses.get(query, []))
        return list(self._results)


def test_web_search_query_is_context_aware() -> None:
    # The series context disambiguates names like "Kite" when it is known.
    assert (
        refs._web_search_query("Kite", "Hunter x Hunter")
        == "Kite Hunter x Hunter anime official character"
    )
    assert refs._web_search_query("Gon", "") == "Gon anime official character"
    # Only the first 4 context words survive: a long title must not drown the name.
    query = refs._web_search_query("Kite", "Hunter x Hunter 2011 anime series wiki")
    assert query == "Kite Hunter x Hunter 2011 anime official character"


def test_quality_filter_rejects_small_extreme_and_degraded_images() -> None:
    # A normal 3:4 portrait passes every gate.
    assert refs._passes_ref_quality_filter(_ref_image_bytes(300, 400)) is True
    # Thumbnails: min side below 256 px.
    assert refs._passes_ref_quality_filter(_ref_image_bytes(128, 300)) is False
    # Extreme aspects: panorama (5.0 > 2.5) and sliver (0.2 < 0.35).
    assert refs._passes_ref_quality_filter(_ref_image_bytes(1000, 200)) is False
    assert refs._passes_ref_quality_filter(_ref_image_bytes(200, 1000)) is False
    # Near-black and near-white frames.
    assert refs._passes_ref_quality_filter(_ref_image_bytes(300, 300, (0, 0, 0))) is False
    assert refs._passes_ref_quality_filter(_ref_image_bytes(300, 300, (255, 255, 255))) is False
    # Corrupt bytes fail closed.
    assert refs._passes_ref_quality_filter(b"not-an-image") is False


def test_web_image_search_downloads_first_result_passing_quality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    good = _ref_image_bytes(300, 400)
    fake = _FakeDDGS(
        [
            {"image": "https://img.example/broken.jpg"},  # corrupt -> verify fails
            {"image": "https://img.example/thumb.jpg"},  # 64px -> quality fails
            {"url": "https://img.example/good.jpg"},  # passes ("url" fallback key)
        ]
    )
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/broken.jpg":
            return httpx.Response(200, content=b"not-an-image")
        if request.url.path == "/thumb.jpg":
            return httpx.Response(200, content=_ref_image_bytes(64, 64))
        if request.url.path == "/good.jpg":
            return httpx.Response(200, content=good)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = refs._try_web_image_search(
        "Kite", "Hunter x Hunter", "kite", project / "00_refs", client
    )
    assert result is not None
    assert result.status == "downloaded"
    assert result.source == "web"
    dest = project / "00_refs" / "kite.jpg"
    assert dest.read_bytes() == good
    # Two searches run: the fandom-targeted query first, then the generic
    # ladder query; both replays merge deduped (fandom-first) before download.
    assert fake.queries == [
        "Kite Hunter x Hunter wiki fandom anime",
        "Kite Hunter x Hunter anime official character",
    ]


def test_web_image_search_returns_none_when_no_result_is_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    fake = _FakeDDGS(
        [
            {"image": "https://img.example/broken.jpg"},  # corrupt bytes
            {"image": "https://img.example/thumb.jpg"},  # fails quality filter
            {"image": "https://img.example/error.jpg"},  # HTTP 500
        ]
    )
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/error.jpg":
            return httpx.Response(500)
        if request.url.path == "/thumb.jpg":
            return httpx.Response(200, content=_ref_image_bytes(64, 64))
        return httpx.Response(200, content=b"not-an-image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = refs._try_web_image_search("Kite", "", "kite", project / "00_refs", client)
    assert result is None
    assert not (project / "00_refs" / "kite.jpg").exists()
    # Empty context: the fandom query stays clean (no double space) and the
    # generic ladder query keeps its shape.
    assert fake.queries == ["Kite wiki fandom anime", "Kite anime official character"]


def test_web_image_search_only_tries_first_six_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    # The only usable image sits at index 6 (the 7th result): never reached.
    results = [{"image": f"https://img.example/r{i}.jpg"} for i in range(8)]
    fake = _FakeDDGS(results)
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url.path)
        if request.url.path == "/r6.jpg":
            return httpx.Response(200, content=_ref_image_bytes(300, 400))
        return httpx.Response(200, content=b"not-an-image")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = refs._try_web_image_search("Kite", "", "kite", project / "00_refs", client)
    assert result is None
    assert "/r6.jpg" not in fetched
    assert len(fetched) == refs._WEB_SEARCH_MAX_RESULTS


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_web_image_search_swallows_ddgs_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    fake = _FakeDDGS([], error=RuntimeError("rate limited"))
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    result = refs._try_web_image_search("Kite", "", "kite", project / "00_refs", client)
    assert result is None
    assert not (project / "00_refs" / "kite.jpg").exists()


def test_ensure_character_refs_ladder_ends_in_web_search_with_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every curated API source empty -> the web step runs with the context."""
    project = _make_project(tmp_path)
    good = _ref_image_bytes(300, 400)
    fake = _FakeDDGS([{"image": "https://img.example/good.jpg"}])
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host == "safebooru.org":
            return httpx.Response(200, json=[])  # no model sheet exists
        if host == "api.jikan.moe":
            return httpx.Response(200, json={"data": []})  # character not found
        if host == "graphql.anilist.co":
            return httpx.Response(
                200, json={"data": {"Page": {"characters": []}}}
            )
        if request.url.path == "/good.jpg":
            return httpx.Response(200, content=good)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(
        ["Kite"], project, client=client, context="Hunter x Hunter"
    )
    assert results[0].status == "downloaded"
    assert results[0].source == "web"
    assert (project / "00_refs" / "kite.jpg").read_bytes() == good
    # The ambiguous name never searched alone: the series context joined it
    # in BOTH queries (fandom-targeted first, then the generic ladder).
    assert fake.queries == [
        "Kite Hunter x Hunter wiki fandom anime",
        "Kite Hunter x Hunter anime official character",
    ]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_ensure_character_refs_failure_detail_lists_web_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_project(tmp_path)
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"Page": {"characters": []}}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert results[0].status == "failed"
    assert "web search" in results[0].detail


def test_safebooru_empty_body_is_a_silent_skip(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 200 with an EMPTY body (rate limit, empty tag) must not warn or
    crash: the ladder simply moves to the next source. Previously
    ``response.json()`` raised JSONDecodeError and warned loudly."""
    project = _make_project(tmp_path)
    monkeypatch.setattr(refs, "_try_web_image_search", lambda *a, **kw: None)
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "safebooru.org":
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"data": {"Page": {"characters": []}}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = refs.ensure_character_refs(["Ryomen Sukuna"], project, client=client)
    assert "safebooru.org" in seen_hosts
    assert results[0].status == "failed"
    assert not [w for w in caught if "safebooru" in str(w.message).lower()]


@pytest.mark.parametrize(
    ("target", "candidate", "expected"),
    [
        ("Levi Ackerman", "Levi Ackerman", True),
        ("Ryomen Sukuna", "Ryomen Sukuna", True),
        # the levi_vs_beast_v2 defect: shared surname is NOT identity
        ("Levi Ackerman", "Mikasa Ackerman", False),
        # truncated single-token candidate = same given name
        ("Levi Ackerman", "Levi", True),
        # fuzzy surname covers real spelling variants (yeager/jaeger 0.667)
        ("Zeke Yeager", "Zeke Jaeger", True),
        # different given name fails even with a variant surname
        ("Eren Jaeger", "Zeke Yeager", False),
        # a titan alias is not a character name
        ("Beast Titan", "Zeke Jaeger", False),
        # single-word targets are ambiguous: exact only
        ("Levi", "Levi", True),
        ("Levi", "Levi Ackerman", False),
        # fuzzy surname typo tolerance
        ("Hisoka Morrow", "Hisoka Morow", True),
        # missing names fail closed on AniList
        ("", "Levi Ackerman", False),
        ("Levi Ackerman", "", False),
    ],
)
def test_anilist_name_matches_strict_identity(
    target: str, candidate: str, expected: bool
) -> None:
    assert refs._anilist_name_matches(target, candidate) is expected


@pytest.mark.parametrize(
    ("context", "titles", "expected"),
    [
        # empty context fails open (unknown series, legacy callers)
        ("", ["Attack on Titan"], True),
        ("Attack on Titan", ["Attack on Titan"], True),
        # punctuation-insensitive token overlap
        ("Hunter x Hunter", ["HUNTER×HUNTER (Anime)"], True),
        # unrelated series rejected
        ("Fidelity Episode", ["Attack on Titan"], False),
        # pure-digit and single-letter tokens never count as title signal
        ("Hunter x Hunter 2011", ["Hunter x Hunter"], True),
        ("Attack on Titan 2013", ["Naruto"], False),
    ],
)
def test_media_matches_context_title_overlap(
    context: str, titles: list[str], expected: bool
) -> None:
    entry = {"media": [{"romaji": t, "english": ""} for t in titles]}
    assert refs._media_matches_context(entry, context) is expected


def test_media_matches_context_fails_open_without_media() -> None:
    # legacy mocks / unknown entry shapes keep the pre-strict behavior
    assert refs._media_matches_context({}, "Attack on Titan") is True


def test_anilist_query_selects_media_connection_nodes() -> None:
    """Live AniList introspection: Character.media is a MediaConnection, so
    selecting fields directly on it (``media { title {...} }``) is a schema
    error answered with HTTP 400. The connection must be queried through its
    ``nodes`` (capped with perPage, like the rest of the query)."""
    query = refs._ANILIST_CHARACTERS_QUERY
    assert "nodes" in query
    assert "media(perPage: 5)" in query
    assert "media {" not in query  # the old direct-connection selection is gone


def test_media_matches_context_reads_media_connection_nodes() -> None:
    """The real AniList answer nests titles under the connection's nodes."""
    entry = {"media": {"nodes": [{"title": {"english": "Attack on Titan"}}]}}
    assert refs._media_matches_context(entry, "Attack on Titan") is True
    # a same-shape entry from another franchise must be REJECTED: the old
    # dict shape fell through to the fail-open branch and accepted everything
    other = {"media": {"nodes": [{"title": {"english": "Naruto"}}]}}
    assert refs._media_matches_context(other, "Attack on Titan") is False


def test_search_web_ref_candidates_prefers_fandom_and_dedupes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two queries run (fandom-targeted first, then the generic ladder
    query); results merge deduped with fandom URLs first; usable hits are
    saved as cand_0..cand_N and returned as paths."""
    q1 = "Kite Hunter x Hunter wiki fandom anime"
    q2 = "Kite Hunter x Hunter anime official character"
    fake = _FakeDDGS(
        [],
        responses={
            q1: [
                {"image": "https://img.example/generic_b.jpg"},
                {"image": "https://static.wikia.nocookie.net/fandom_a.jpg"},
            ],
            q2: [
                {"image": "https://img.example/generic_d.jpg"},
                {"image": "https://static.wikia.nocookie.net/fandom_a.jpg"},
                {"image": "https://img.example/generic_b.jpg"},
            ],
        },
    )
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    contents = {
        "fandom_a": _ref_image_bytes(300, 400, (100, 100, 100)),
        "generic_b": _ref_image_bytes(300, 400, (140, 140, 140)),
        "generic_d": _ref_image_bytes(300, 400, (160, 160, 160)),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        for key, content in contents.items():
            if key in request.url.path:
                return httpx.Response(200, content=content)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "cands"
    dest.mkdir()
    paths = refs.search_web_ref_candidates(
        "Kite", context="Hunter x Hunter", client=client, dest_dir=dest
    )
    assert fake.queries == [q1, q2]
    assert [p.name for p in paths] == ["cand_0.jpg", "cand_1.jpg", "cand_2.jpg"]
    assert all(p.parent == dest for p in paths)
    # fandom first (stable), then query order preserved, duplicates dropped
    assert paths[0].read_bytes() == contents["fandom_a"]
    assert paths[1].read_bytes() == contents["generic_b"]
    assert paths[2].read_bytes() == contents["generic_d"]


def test_search_web_ref_candidates_caps_at_max_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = _ref_image_bytes(300, 400)
    fake = _FakeDDGS([{"image": f"https://img.example/r{i}.jpg"} for i in range(5)])
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=good))
    )
    dest = tmp_path / "cands"
    dest.mkdir()
    paths = refs.search_web_ref_candidates(
        "Kite", client=client, dest_dir=dest, max_candidates=2
    )
    assert [p.name for p in paths] == ["cand_0.jpg", "cand_1.jpg"]


def test_search_web_ref_candidates_walks_past_failures_until_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 403 or a rejected thumbnail must not shrink the candidate total:
    the loop walks the merged URLs (capped at _WEB_SEARCH_MAX_RESULTS) and
    stops only when max_candidates are saved -- an early slice would hand
    the VLM fewer candidates than asked for because of one dead link."""
    good = _ref_image_bytes(300, 400)
    fake = _FakeDDGS(
        [
            {"image": "https://img.example/blocked.jpg"},  # 403 on download
            {"image": "https://img.example/broken.jpg"},  # 200, not an image
            {"image": "https://img.example/ok_1.jpg"},
            {"image": "https://img.example/ok_2.jpg"},
            {"image": "https://img.example/ok_3.jpg"},
        ]
    )
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    attempted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempted.append(request.url.path)
        if "blocked" in request.url.path:
            return httpx.Response(403)
        if "broken" in request.url.path:
            return httpx.Response(200, content=b"not-an-image")
        return httpx.Response(200, content=good)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "cands"
    dest.mkdir()
    paths = refs.search_web_ref_candidates(
        "Kite", client=client, dest_dir=dest, max_candidates=2
    )
    assert [p.name for p in paths] == ["cand_0.jpg", "cand_1.jpg"]
    assert [p.read_bytes() for p in paths] == [good, good]
    # walked past BOTH failure modes and stopped as soon as the quota filled
    assert attempted == ["/blocked.jpg", "/broken.jpg", "/ok_1.jpg", "/ok_2.jpg"]


def test_search_web_ref_candidates_returns_empty_when_nothing_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeDDGS([{"image": "https://img.example/broken.jpg"}])
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"not-an-image")
        )
    )
    dest = tmp_path / "cands"
    dest.mkdir()
    assert refs.search_web_ref_candidates("Kite", client=client, dest_dir=dest) == []


def test_ddgs_images_calls_omit_headers_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ddgs.DDGS.images() has no headers= parameter: extra kwargs are absorbed
    by **kwargs and dropped before the HTTP layer (verified against ddgs
    9.16.1), so the browser UA belongs on the DOWNLOAD requests, not here."""
    fake = _FakeDDGS([{"image": "https://img.example/r0.jpg"}])
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=_ref_image_bytes(300, 400))
        )
    )
    dest = tmp_path / "cands"
    dest.mkdir()
    refs.search_web_ref_candidates("Kite", client=client, dest_dir=dest)
    assert fake.queries  # at least one query ran
    assert len(fake.call_kwargs) == len(fake.queries)
    for kwargs in fake.call_kwargs:
        assert "headers" not in kwargs, f"images() got headers=: {kwargs!r}"


def test_web_downloads_carry_browser_user_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fandom/wikia CDNs 403 bot UAs: every reference download -- both the
    candidate search and the last-resort single-image search -- carries the
    real browser User-Agent."""
    seen_ua: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_ua.append(request.headers.get("user-agent", ""))
        return httpx.Response(200, content=_ref_image_bytes(300, 400))

    fake = _FakeDDGS([{"image": "https://img.example/r0.jpg"}])
    monkeypatch.setattr("ddgs.DDGS", lambda: fake)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "cands"
    dest.mkdir()
    refs.search_web_ref_candidates("Kite", client=client, dest_dir=dest)
    assert seen_ua, "no download attempted"
    for ua in seen_ua:
        assert "Mozilla" in ua, f"missing browser User-Agent on download: {ua!r}"
    # the last-resort single-image search carries it too
    seen_ua.clear()
    project = _make_project(tmp_path)
    result = refs._try_web_image_search("Kite", "", "kite", project / "00_refs", client)
    assert result is not None and result.status == "downloaded"
    assert seen_ua and all("Mozilla" in ua for ua in seen_ua)


# ---------------------------------------------------------------------------
# comfy: dynamic patching of the three REAL workflow exports
# ---------------------------------------------------------------------------


def test_load_workflow_reads_real_files() -> None:
    for name in (
        "qwen_edit_api.json",
        "wan22_i2v_api.json",
        "z_image_turbo_api.json",
    ):
        workflow = comfy.load_workflow(name)
        assert workflow
        assert all("class_type" in node for node in workflow.values())


def test_qwen_patch_single_character_uses_existing_load_image() -> None:
    workflow = comfy.load_workflow("qwen_edit_api.json")
    patched = comfy.patch_qwen_edit_workflow(
        workflow,
        uploaded_images=["sukuna_real.png"],
        prompt=comfy.CASTING_PROMPT,
        negative_prompt="",
        seed=123,
    )
    assert comfy.find_nodes_by_class(patched, "LoadImage") == ["41"]
    assert patched["41"]["inputs"]["image"] == "sukuna_real.png"
    positive, negative = comfy.qwen_text_encode_nodes(patched)
    assert (positive, negative) == ("170:151", "170:151" [0:0] + "170:149")
    assert patched[positive]["inputs"]["prompt"] == comfy.CASTING_PROMPT
    assert patched[negative]["inputs"]["prompt"] == ""
    assert "image2" not in patched[positive]["inputs"]
    assert "image3" not in patched[negative]["inputs"]
    assert patched["170:169"]["inputs"]["seed"] == 123
    # the on-disk dict is never mutated
    assert workflow == comfy.load_workflow("qwen_edit_api.json")


def test_qwen_patch_two_characters_clones_load_image_and_wires_image2() -> None:
    workflow = comfy.load_workflow("qwen_edit_api.json")
    patched = comfy.patch_qwen_edit_workflow(
        workflow,
        uploaded_images=["a.png", "b.png"],
        prompt="P",
        negative_prompt="N",
        seed=7,
    )
    load_ids = comfy.find_nodes_by_class(patched, "LoadImage")
    assert len(load_ids) == 2
    clones = [node_id for node_id in load_ids if node_id != "41"]
    assert len(clones) == 1
    clone_id = clones[0]
    assert patched[clone_id]["class_type"] == "LoadImage"
    assert patched[clone_id]["inputs"]["image"] == "b.png"
    positive, negative = comfy.qwen_text_encode_nodes(patched)
    assert patched[positive]["inputs"]["image2"] == [clone_id, 0]
    assert patched[negative]["inputs"]["image2"] == [clone_id, 0]
    assert patched[positive]["inputs"]["prompt"] == "P"
    assert patched[negative]["inputs"]["prompt"] == "N"


def test_qwen_patch_three_characters_wires_image2_and_image3() -> None:
    patched = comfy.patch_qwen_edit_workflow(
        comfy.load_workflow("qwen_edit_api.json"),
        uploaded_images=["a.png", "b.png", "c.png"],
        prompt="P",
    )
    load_ids = comfy.find_nodes_by_class(patched, "LoadImage")
    assert len(load_ids) == 3
    positive, negative = comfy.qwen_text_encode_nodes(patched)
    assert patched[positive]["inputs"]["image2"][0] != patched[positive]["inputs"]["image3"][0]
    for key in ("image2", "image3"):
        assert patched[negative]["inputs"][key][0] == patched[positive]["inputs"][key][0]


def test_qwen_patch_rejects_more_than_three_images() -> None:
    with pytest.raises(ValueError):
        comfy.patch_qwen_edit_workflow(
            comfy.load_workflow("qwen_edit_api.json"),
            uploaded_images=["a.png", "b.png", "c.png", "d.png"],
            prompt="P",
        )


def test_qwen_patch_width_height_injects_latent_and_rewires_ksampler() -> None:
    """adult_gon_vs_meruem v2 fix 1: a 16:9 reel must NEVER leak vertical
    geometry through the Qwen Edit route — with BOTH width and height given,
    an EmptySD3LatentImage node with a fresh id is injected and EVERY
    KSampler is rewired to it, so the output latent takes the reel geometry
    instead of following the reference frame's dimensions."""
    patched = comfy.patch_qwen_edit_workflow(
        comfy.load_workflow("qwen_edit_api.json"),
        uploaded_images=["meruem_real.png"],
        prompt="P",
        width=1280,
        height=720,
    )
    latent_ids = comfy.find_nodes_by_class(patched, "EmptySD3LatentImage")
    assert len(latent_ids) == 1
    assert patched[latent_ids[0]]["inputs"] == {
        "width": 1280,
        "height": 720,
        "batch_size": 1,
    }
    ksamplers = comfy.find_nodes_by_class(patched, "KSampler")
    assert ksamplers
    for ks in ksamplers:
        assert patched[ks]["inputs"]["latent_image"] == [latent_ids[0], 0]
    # The on-disk dict is never mutated.
    assert comfy.find_nodes_by_class(
        comfy.load_workflow("qwen_edit_api.json"), "EmptySD3LatentImage"
    ) == []


def test_qwen_patch_without_size_keeps_vaencode_latent() -> None:
    """100% backward compatibility: width/height default to None and the
    workflow's VAEEncode latent path stays untouched — a one-sided size also
    keeps the historical path (the v2v/end-frame callers never pass sizes)."""
    patched = comfy.patch_qwen_edit_workflow(
        comfy.load_workflow("qwen_edit_api.json"),
        uploaded_images=["meruem_real.png"],
        prompt="P",
    )
    assert comfy.find_nodes_by_class(patched, "EmptySD3LatentImage") == []
    assert patched["170:169"]["inputs"]["latent_image"] == ["170:156", 0]
    half = comfy.patch_qwen_edit_workflow(
        comfy.load_workflow("qwen_edit_api.json"),
        uploaded_images=["meruem_real.png"],
        prompt="P",
        width=1280,
    )
    assert comfy.find_nodes_by_class(half, "EmptySD3LatentImage") == []
    assert half["170:169"]["inputs"]["latent_image"] == ["170:156", 0]


def test_z_image_patch_sets_prompts_size_and_seed() -> None:
    workflow = comfy.load_workflow("z_image_turbo_api.json")
    patched = comfy.patch_z_image_workflow(
        workflow, prompt="P", negative_prompt="N", width=720, height=1280, seed=42
    )
    latent_ids = comfy.find_nodes_by_class(patched, "EmptySD3LatentImage")
    assert len(latent_ids) == 1
    assert patched[latent_ids[0]]["inputs"]["width"] == 720
    assert patched[latent_ids[0]]["inputs"]["height"] == 1280
    positive, negative = comfy.z_image_text_encode_nodes(patched)
    assert (positive, negative) == ("67", "71")
    assert patched[positive]["inputs"]["text"] == "P"
    assert patched[negative]["inputs"]["text"] == "N"
    assert patched["70"]["inputs"]["seed"] == 42
    assert workflow == comfy.load_workflow("z_image_turbo_api.json")


def test_wan_patch_sets_image_prompt_size_duration_and_seed() -> None:
    workflow = comfy.load_workflow("wan22_i2v_api.json")
    patched = comfy.patch_wan_i2v_workflow(
        workflow,
        image="scene_01.png",
        motion_prompt="Slow push-in through the rain",
        width=576,
        height=1024,
        duration_sec=2.5,
        seed=99,
    )
    assert comfy.find_nodes_by_class(patched, "LoadImage") == ["97"]
    assert patched["97"]["inputs"]["image"] == "scene_01.png"
    positive, negative = comfy.wan_prompt_nodes(patched)
    assert (positive, negative) == ("129:93", "129:89")
    assert patched[positive]["inputs"]["text"] == "Slow push-in through the rain"
    # the workflow default (Chinese) negative guard is preserved untouched
    assert "\u8272\u8c03\u8273\u4e3d" in patched[negative]["inputs"]["text"]
    i2v_ids = comfy.find_nodes_by_class(patched, "WanImageToVideo")
    assert len(i2v_ids) == 1
    assert patched[i2v_ids[0]]["inputs"]["width"] == 576
    assert patched[i2v_ids[0]]["inputs"]["height"] == 1024
    duration_ids = comfy.find_nodes_by_title(patched, "Float (Duration)")
    assert len(duration_ids) == 1
    assert patched[duration_ids[0]]["inputs"]["value"] == 2.5
    ks_advanced = comfy.find_nodes_by_class(patched, "KSamplerAdvanced")
    active = [
        node_id
        for node_id in ks_advanced
        if patched[node_id]["inputs"].get("add_noise") == "enable"
    ]
    assert len(active) == 1
    assert patched[active[0]]["inputs"]["noise_seed"] == 99
    assert workflow == comfy.load_workflow("wan22_i2v_api.json")


# ---------------------------------------------------------------------------
# comfy: incremental render selection
# ---------------------------------------------------------------------------


def _manifest_with_image_statuses() -> ProjectManifest:
    scenes = make_manifest()["scenes"]
    scenes[0]["image_status"] = "rendered"
    scenes[1]["image_status"] = "approved"
    scenes[2]["image_status"] = "needs_redo"
    return ProjectManifest.model_validate(make_manifest(scenes=scenes))


def test_incremental_render_skips_finished_scenes() -> None:
    manifest = _manifest_with_image_statuses()
    selected = comfy.select_scenes(manifest, status_field="image_status")
    assert [scene.scene_id for scene in selected] == [3, 4]


def test_scene_override_processes_even_rendered_scenes() -> None:
    manifest = _manifest_with_image_statuses()
    selected = comfy.select_scenes(manifest, status_field="image_status", scene=1)
    assert [scene.scene_id for scene in selected] == [1]


def test_force_processes_every_scene() -> None:
    manifest = _manifest_with_image_statuses()
    selected = comfy.select_scenes(manifest, status_field="image_status", force=True)
    assert [scene.scene_id for scene in selected] == [1, 2, 3, 4]


def test_unknown_scene_number_raises() -> None:
    manifest = _manifest_with_image_statuses()
    with pytest.raises(ValueError, match="99"):
        comfy.select_scenes(manifest, status_field="image_status", scene=99)


def test_clip_selection_requires_existing_keyframe(tmp_path) -> None:
    scenes = make_manifest()["scenes"]
    scenes[0]["clip_status"] = "pending"
    scenes[1]["clip_status"] = "needs_redo"
    scenes[2]["clip_status"] = "rendered"
    scenes[3]["clip_status"] = "pending"
    manifest = ProjectManifest.model_validate(make_manifest(scenes=scenes))
    images = tmp_path / "proj" / "01_images"
    images.mkdir(parents=True)
    (images / "scene_02.png").write_bytes(png_bytes())
    manifest.scenes[1].image_path = "01_images/scene_02.png"
    manifest.scenes[0].image_path = "01_images/missing.png"

    project = tmp_path / "proj"
    selected = comfy.select_scenes(
        manifest,
        status_field="clip_status",
        project_dir=project,
        path_attr="image_path",
    )
    assert [scene.scene_id for scene in selected] == [2]


def test_scene_asset_filename_zero_pads() -> None:
    assert comfy.scene_asset_filename(7, "png") == "scene_07.png"
    assert comfy.scene_asset_filename(12, "mp4") == "scene_12.mp4"


# ---------------------------------------------------------------------------
# comfy: REST helpers (mocked)
# ---------------------------------------------------------------------------


def test_upload_image_returns_server_name(tmp_path) -> None:
    source = tmp_path / "ref.png"
    source.write_bytes(png_bytes())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/upload/image"
        assert request.headers["content-type"].startswith("multipart/form-data")
        return httpx.Response(
            200, json={"name": "stored_1.png", "subfolder": "", "type": "input"}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    name = comfy.upload_image(client, DEAD_COMFYUI_URL, source)
    assert name == "stored_1.png"


def test_queue_prompt_returns_prompt_id_and_surfaces_rejections() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/prompt"
        body = json.loads(request.content)
        assert body["client_id"] == "cid"
        assert "41" in body["prompt"]
        return httpx.Response(200, json={"prompt_id": "pid-42"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    prompt_id = comfy.queue_prompt(
        client, DEAD_COMFYUI_URL, comfy.load_workflow("qwen_edit_api.json"), "cid"
    )
    assert prompt_id == "pid-42"

    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "invalid node"}})

    rejecting = httpx.Client(transport=httpx.MockTransport(reject))
    with pytest.raises(RuntimeError, match="invalid node"):
        comfy.queue_prompt(rejecting, DEAD_COMFYUI_URL, {"1": {}}, "cid")


def test_extract_output_items_is_key_agnostic() -> None:
    entry = {
        "outputs": {
            "195": {
                "images": [
                    {"filename": "a.png", "subfolder": "sub", "type": "output"}
                ]
            },
            "108": {"videos": [{"filename": "b.mp4", "type": "output"}]},
        }
    }
    items = comfy.extract_output_items(entry)
    assert {"filename": "a.png", "subfolder": "sub", "type": "output"} in items
    assert {"filename": "b.mp4", "type": "output"} in items


def _history_entry_with_graph(node_graph: dict, outputs: dict) -> dict:
    """A /history entry shaped like ComfyUI's real payload.

    ComfyUI embeds the submitted workflow at ``prompt[2]`` (node_id ->
    {class_type, ...}); the outputs dict mixes save nodes, loader echoes and
    previews in execution order.
    """
    return {"prompt": [1, "prompt-id", node_graph, {}], "outputs": outputs}


def test_extract_output_items_prefers_save_nodes_over_loader_inputs() -> None:
    # VACE shape: LoadVideo (#145, type "input") is listed BEFORE SaveVideo
    # (#114, type "output") in /history. Taking items[0] blindly downloaded
    # the source segment instead of the generated clip (36 byte-identical
    # "clips" in gon_vs_pitou).
    entry = _history_entry_with_graph(
        {"145": {"class_type": "LoadVideo"}, "114": {"class_type": "SaveVideo"}},
        {
            "145": {"images": [{"filename": "seg_01.mp4", "type": "input"}]},
            "114": {"images": [{"filename": "ComfyUI_00003_.mp4", "type": "output"}]},
        },
    )
    items = comfy.extract_output_items(entry)
    assert items == [{"filename": "ComfyUI_00003_.mp4", "type": "output"}]


def test_extract_output_items_skips_previews_and_video_combines() -> None:
    # MMAudio foley shape: PreviewAudio (#98, temp) and VHS_VideoCombine
    # (#97, temp) come before SaveAudioAdvanced (#107, output).
    entry = _history_entry_with_graph(
        {
            "97": {"class_type": "VHS_VideoCombine"},
            "98": {"class_type": "PreviewAudio"},
            "107": {"class_type": "SaveAudioAdvanced"},
        },
        {
            "98": {"audio": [{"filename": "ComfyUI_temp_x.flac", "type": "temp"}]},
            "97": {"gifs": [{"filename": "MMaudio_00001-audio.mp4", "type": "temp"}]},
            "107": {"audio": [{"filename": "ComfyUI_00046.mp3", "type": "output"}]},
        },
    )
    items = comfy.extract_output_items(entry)
    assert items == [{"filename": "ComfyUI_00046.mp3", "type": "output"}]


def test_extract_output_items_filters_by_type_without_graph() -> None:
    # No embedded workflow graph: the item-level type marker decides; input
    # and temp items are still excluded.
    entry = {
        "outputs": {
            "145": {"images": [{"filename": "seg_01.mp4", "type": "input"}]},
            "98": {"audio": [{"filename": "temp.flac", "type": "temp"}]},
            "114": {"images": [{"filename": "clip.mp4", "type": "output"}]},
        }
    }
    items = comfy.extract_output_items(entry)
    assert items == [{"filename": "clip.mp4", "type": "output"}]


def test_extract_output_items_unknown_save_node_falls_back_to_output_type() -> None:
    # Graph present but the save node is not in the known set (a future
    # custom node): type=="output" still identifies the real deliverable.
    entry = _history_entry_with_graph(
        {"5": {"class_type": "MyCustomSave"}, "145": {"class_type": "LoadVideo"}},
        {
            "145": {"images": [{"filename": "seg.mp4", "type": "input"}]},
            "5": {"images": [{"filename": "custom.png", "type": "output"}]},
        },
    )
    items = comfy.extract_output_items(entry)
    assert items == [{"filename": "custom.png", "type": "output"}]


def test_ws_url_for_maps_http_schemes() -> None:
    assert comfy.ws_url_for("http://127.0.0.1:8188") == "ws://127.0.0.1:8188"
    assert comfy.ws_url_for("https://example.com") == "wss://example.com"


def test_download_view_writes_bytes(tmp_path) -> None:
    data = png_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/view"
        assert request.url.params["filename"] == "out.png"
        return httpx.Response(200, content=data)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "01_images" / "scene_01.png"
    result = comfy.download_view(
        client,
        DEAD_COMFYUI_URL,
        {"filename": "out.png", "subfolder": "", "type": "output"},
        dest,
    )
    assert result == dest
    assert dest.read_bytes() == data


# ---------------------------------------------------------------------------
# comfy: end-to-end stage flows (mocked ComfyUI, polling fallback)
# ---------------------------------------------------------------------------


def make_comfy_mock(
    *, view_content: bytes, save_key: str = "images", save_node: str = "195"
) -> tuple[httpx.Client, dict[str, int]]:
    """MockTransport simulating upload/prompt/history/view; records call counts
    and every workflow submitted to /prompt (for step/negative-prompt assertions)."""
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


def test_cast_characters_end_to_end_with_mocks(tmp_path) -> None:
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "ryomen_sukuna.jpg").write_bytes(jpg_bytes())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client
    )
    assert state["uploads"] == 1
    assert state["prompts"] == 1
    assert results[0].status == "cast"
    dest = project / "00_refs" / "ryomen_sukuna_real.png"
    assert dest.is_file()

    # a second run skips the existing *_real.png without --force
    client2, state2 = make_comfy_mock(view_content=png_bytes())
    results2 = comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client2
    )
    assert state2["prompts"] == 0
    assert results2[0].status == "skipped"

    # a character without an anime reference fails cleanly without network calls
    client3, state3 = make_comfy_mock(view_content=png_bytes())
    results3 = comfy.cast_characters(
        project, ["Nobody Here"], settings=settings, client=client3
    )
    assert state3["prompts"] == 0
    assert results3[0].status == "failed"


def test_cast_characters_with_body_sheets(tmp_path) -> None:
    """with_body_sheets=True renders the headless costume sheet right after
    each portrait: 2 prompts (portrait + body sheet), both files on disk and
    the detail notes the sheet. A second run keeps both (skipped, no sheet
    note because nothing new rendered)."""
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "ryomen_sukuna.jpg").write_bytes(jpg_bytes())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client,
        with_body_sheets=True,
    )
    assert state["uploads"] == 2  # anime reference + the portrait for the sheet
    assert state["prompts"] == 2  # portrait + body sheet
    assert results[0].status == "cast"
    assert (project / "00_refs" / "ryomen_sukuna_real.png").is_file()
    assert (project / "00_refs" / "ryomen_sukuna_body.png").is_file()
    assert "headless body sheet" in results[0].detail
    # The body sheet prompt is the headless costume contract.
    sheet_prompt = json.dumps(state["workflows"][1])
    assert "HEADLESS full-body costume reference sheet" in sheet_prompt

    # Second run: portrait AND body sheet already exist -> both skipped,
    # zero prompts, no new-sheet note.
    client2, state2 = make_comfy_mock(view_content=png_bytes())
    results2 = comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client2,
        with_body_sheets=True,
    )
    assert state2["prompts"] == 0
    assert results2[0].status == "skipped"
    assert "body sheet" not in results2[0].detail

    # force=True re-casts the portrait AND re-renders the sheet.
    client3, state3 = make_comfy_mock(view_content=png_bytes())
    results3 = comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client3,
        force=True, with_body_sheets=True,
    )
    assert state3["prompts"] == 2
    assert "headless body sheet" in results3[0].detail


def test_render_body_sheet_gating_and_failure_tolerance(tmp_path, monkeypatch) -> None:
    """_render_body_sheet: no portrait -> None (no uploads); existing sheet
    without force -> kept (no uploads); a render failure warns and returns
    None instead of failing the cast."""
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)

    # No portrait on disk -> skipped, nothing uploaded.
    client, state = make_comfy_mock(view_content=png_bytes())
    assert (
        comfy._render_body_sheet(
            project, "levi", client, DEAD_COMFYUI_URL, "cid", force=False
        )
        is None
    )
    assert state["uploads"] == 0

    # Portrait exists, sheet exists, no force -> kept.
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())
    (project / "00_refs" / "levi_body.png").write_bytes(png_bytes())
    client2, state2 = make_comfy_mock(view_content=png_bytes())
    assert (
        comfy._render_body_sheet(
            project, "levi", client2, DEAD_COMFYUI_URL, "cid", force=False
        )
        is None
    )
    assert state2["uploads"] == 0

    # Happy path: portrait on disk, no sheet yet -> sheet rendered.
    (project / "00_refs" / "levi_body.png").unlink()
    client3, _state3 = make_comfy_mock(view_content=png_bytes())
    out = comfy._render_body_sheet(
        project, "levi", client3, DEAD_COMFYUI_URL, "cid", force=False
    )
    assert out == project / "00_refs" / "levi_body.png"
    assert out.is_file()

    # Failure tolerance: upload blows up -> warning + None, cast continues.
    (project / "00_refs" / "levi_body.png").unlink()

    def exploding_upload(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("comfyui exploded")

    monkeypatch.setattr(comfy, "upload_image", exploding_upload)
    client4, _ = make_comfy_mock(view_content=png_bytes())
    with pytest.warns(UserWarning, match="body sheet for 'levi' failed"):
        assert (
            comfy._render_body_sheet(
                project, "levi", client4, DEAD_COMFYUI_URL, "cid", force=False
            )
            is None
        )


def test_body_sheet_prompt_has_no_armor_trap() -> None:
    """Itachi rendered in samurai armor / Gojo with spiked pauldrons because
    BODY_SHEET_PROMPT named 'armor' in the wardrobe list. The headless sheet
    must describe the wardrobe neutrally: it copies whatever the Director
    profile says (now fed via the profile clause), never a default armor token
    Qwen Edit could dress a human body in."""
    assert "armor" not in comfy.BODY_SHEET_PROMPT.lower()


def test_render_body_sheet_appends_profile_costume(tmp_path) -> None:
    """_render_body_sheet(profile=...) tells Qwen Edit the canonical costume
    (Akatsuki cloak, Jujutsu uniform, ...) instead of inventing clothing from
    a headshot. The clause rides at the end of the sheet prompt; an empty or
    missing profile keeps the plain headless contract (backward compatible)."""
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "levi_real.png").write_bytes(png_bytes())

    # With a profile: the canonical-costume clause rides at the end.
    client, state = make_comfy_mock(view_content=png_bytes())
    out = comfy._render_body_sheet(
        project, "levi", client, DEAD_COMFYUI_URL, "cid", force=False,
        profile="black jujutsu uniform with a high collar",
    )
    assert out is not None
    sheet_prompt = json.dumps(state["workflows"][0])
    assert (
        "Canonical costume to depict accurately: "
        "black jujutsu uniform with a high collar." in sheet_prompt
    )
    assert "HEADLESS full-body costume reference sheet" in sheet_prompt

    # Backward compat: no profile -> the plain headless contract, no clause.
    (project / "00_refs" / "levi_body.png").unlink()
    client2, state2 = make_comfy_mock(view_content=png_bytes())
    comfy._render_body_sheet(
        project, "levi", client2, DEAD_COMFYUI_URL, "cid", force=False,
    )
    plain_prompt = json.dumps(state2["workflows"][0])
    assert "Canonical costume to depict accurately" not in plain_prompt
    assert "HEADLESS full-body costume reference sheet" in plain_prompt


def test_casting_prompt_is_fully_neutral() -> None:
    """The universal casting prompt is 100% neutral (verbatim contract): no trap
    words the model could paint onto characters that lack them (hair colors,
    skin tones, tattoos, glasses) — flexible ethnicity means the portrait's own
    skin tone is preserved 'exactly as drawn', never forced pale/fair. The
    framing clause (head-and-shoulders, no hands/weapons over the face) came
    from the levi_vs_beast run where blades blocked the face; it constrains
    composition, never appearance. The levi_vs_beast_v3 audit also dropped the
    "pose," token: it contradicted that clean studio framing (a pose cannot be
    "kept" while the framing is reset); expression/accessories/clothing
    fidelity stays. Cinema v7 added a surface/headgear clause and v7.1 the
    age/skin-color preservation clauses (a youthful cast aged into wrinkles;
    green alien skin shifted to peach human skin). The Gojo/Itachi audit then
    replaced the v7 creature/armor surface wording (chitin, fur, armor,
    helmets, head carapaces, crowns, horns — it painted horns and armor
    pauldrons onto human heads) with a 100% neutral clause: it preserves the
    exact head silhouette, hairstyle, skin color, eye covering and clothing
    collar shown in picture 1 and forbids adding any unshown element, working
    for humans and creatures alike without naming a single object."""
    assert comfy.CASTING_PROMPT == (
        "Convert the 2D anime illustration in picture 1 into an ultra-photorealistic "
        "live-action film photograph. Strictly preserve every exact visual detail "
        "shown in picture 1 without adding, altering, or erasing anything: keep the "
        "exact hairstyle and hair color, exact eye color, exact skin tone, "
        "exact facial expression, accessories, clothing, any original facial marks, "
        "exact apparent age (keep youthful faces young without adding wrinkles or "
        "aging), and exact non-human or human skin color uniformly across face, "
        "neck, and body (never shift colored skin to peach human skin) exactly as "
        "drawn in picture 1. Only replace the 2D flat "
        "cel-shaded drawing style with realistic live-action surface textures "
        "matching picture 1 verbatim (preserve the exact head silhouette, "
        "hairstyle, skin color, eye covering, and clothing collar shown in "
        "picture 1 without adding any unshown elements), shot on 85mm cinema "
        "lens with crisp neutral lighting. "
        "Frame as a clean forward-facing head-and-shoulders casting portrait "
        "with the full head and canonical headgear or hairstyle clearly visible, "
        "no hands blocking the face, and no weapons or blades held in front of "
        "the face or neck."
    )
    lowered = comfy.CASTING_PROMPT.lower()
    for trap in ("pink", "white", "pale", "tattoo", "ink marking", "glasses"):
        assert trap not in lowered, f"casting prompt must not contain {trap!r}"


def test_casting_prompt_erase_overlays_appends_clause_after_base() -> None:
    """v2v casting references are frames of the SOURCE VIDEO: they carry the
    episode's burned-in subtitles (gon_vs_pitou_v4: "Tenía razón..." landed
    on Neferpitou's chest portrait because the neutral prompt forbids
    erasing anything and never asked for the subtitles to go). The erase
    clause is scoped to v2v through ``_casting_prompt(erase_overlays=True)``
    — CASTING_PROMPT itself stays verbatim-neutral for web references,
    settei sheets and manual photos."""
    ref = Path("gon_freecss.png")
    # Default (non-v2v references): the plain neutral prompt, unchanged.
    assert comfy._casting_prompt([ref]) == comfy.CASTING_PROMPT
    # v2v: the clause is appended right after the base prompt.
    assert comfy._casting_prompt([ref], erase_overlays=True) == (
        comfy.CASTING_PROMPT + comfy._OVERLAY_ERASE_CLAUSE
    )
    # The clause sits between the base prompt and the fidelity anchor.
    anchored = comfy._casting_prompt(
        [ref], "Spiky black hair, amber eyes", erase_overlays=True
    )
    assert anchored == (
        f"{comfy.CASTING_PROMPT}{comfy._OVERLAY_ERASE_CLAUSE} "
        "Character fidelity anchor: Spiky black hair, amber eyes."
    )
    # Reference-count prefixes (settei/multi-angle) still wrap the erased
    # base prompt; the clause rides along after it.
    multi = comfy._casting_prompt(
        [Path("gon_1.jpg"), Path("gon_2.jpg")], erase_overlays=True
    )
    assert multi.startswith(comfy.MULTI_ANGLE_CASTING_PREFIX)
    assert comfy._OVERLAY_ERASE_CLAUSE in multi
    # Exact wording (Qwen Edit instruction contract).
    assert comfy._OVERLAY_ERASE_CLAUSE == (
        " Remove and cleanly erase any burned-in subtitle text, captions, "
        "or watermarks at the bottom."
    )


def test_cast_fidelity_anchor_wording() -> None:
    """adult_gon_vs_meruem v2 fix 2: the keyframe character route LEADS with
    a fidelity anchor naming the uploaded cast pictures as the only identity
    truth (the Director's image_prompt may still guess traits). One ref ->
    "picture 1's exact face"; 2-3 refs -> the generalized plural wording."""
    one = comfy._cast_fidelity_anchor(1)
    assert one.startswith(
        "Use picture 1's exact face, apparent age, skin color, head structure, "
        "hairstyle/headgear, and canonical wardrobe verbatim"
    )
    assert (
        "never alter species, invent manes/fur/hair, or replace clothing." in one
    )
    two = comfy._cast_fidelity_anchor(2)
    assert two.startswith("Use picture 1 and picture 2's exact faces, ")
    three = comfy._cast_fidelity_anchor(3)
    assert three.startswith(
        "Use picture 1, picture 2 and picture 3's exact faces, apparent age, "
        "skin color, head structure, hairstyles/headgear, and canonical "
        "wardrobe verbatim"
    )
    # Every variant ends with the same species/manes/clothing guard.
    for anchor in (one, two, three):
        assert (
            "never alter species, invent manes/fur/hair, or replace clothing."
            in anchor
        )


def test_casting_prompt_note_appends_last() -> None:
    """adult_gon_vs_meruem v2 bonus (--note): a puntual casting note
    ('youthful 19yo face, zero wrinkles', 'completely bald, uniform
    sage-green alien skin, zero hair') rides LAST in the casting prompt —
    after the fidelity anchor (strongest recency) — and empty or
    whitespace-only notes leave the prompt untouched."""
    ref = Path("gon_real.png")
    plain = comfy._casting_prompt(
        [ref], note="youthful 19yo face, zero wrinkles"
    )
    assert plain == (
        f"{comfy.CASTING_PROMPT} "
        "Operator casting note: youthful 19yo face, zero wrinkles."
    )
    # After the fidelity anchor when one exists (strongest recency).
    anchored = comfy._casting_prompt(
        [ref], "Spiky black hair", note="completely bald, zero hair"
    )
    assert anchored.endswith(
        "Character fidelity anchor: Spiky black hair. "
        "Operator casting note: completely bald, zero hair."
    )
    # None / empty / whitespace notes never touch the prompt.
    assert comfy._casting_prompt([ref]) == comfy.CASTING_PROMPT
    assert comfy._casting_prompt([ref], note=None) == comfy.CASTING_PROMPT
    assert comfy._casting_prompt([ref], note="") == comfy.CASTING_PROMPT
    assert comfy._casting_prompt([ref], note="   ") == comfy.CASTING_PROMPT


def test_cast_characters_note_rides_the_qwen_edit_prompt(tmp_path) -> None:
    """Bonus --note end-to-end: cast_characters(note=...) appends the
    operator note to the Qwen Edit casting prompt (the CLI narrows the call
    to one character with --character)."""
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "meruem.jpg").write_bytes(jpg_bytes())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        project,
        ["Meruem"],
        settings=settings,
        client=client,
        note="golden skin, black carapace crown, zero human hair",
    )
    assert [r.status for r in results] == ["cast"]
    sent = state["workflows"][0]
    positive, _negative = comfy.qwen_text_encode_nodes(sent)
    assert sent[positive]["inputs"]["prompt"].endswith(
        " Operator casting note: golden skin, black carapace crown, "
        "zero human hair."
    )


def test_cast_characters_note_rides_the_z_image_profile_fallback(tmp_path) -> None:
    """Bonus --note on the text-only fallback: with no photo on disk the
    profile sheet casts through Z-Image-Turbo — the note still rides there
    (last, after the profile)."""
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)  # NO reference on disk -> profile fallback
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    client, state = make_comfy_mock(view_content=png_bytes(), save_node="9")
    results = comfy.cast_characters(
        project,
        ["Meruem"],
        settings=settings,
        client=client,
        character_profiles={"meruem": "golden-skinned chimera ant king"},
        note="zero wrinkles, youthful",
    )
    assert [r.status for r in results] == ["cast"]
    sent = state["workflows"][0]
    positive, _negative = comfy.z_image_text_encode_nodes(sent)
    assert sent[positive]["inputs"]["text"].endswith(
        " Operator casting note: zero wrinkles, youthful."
    )


def test_cast_never_anchors_profile_over_ref_and_preserves_25_steps(tmp_path) -> None:
    project = tmp_path / "proj"
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "ryomen_sukuna.jpg").write_bytes(jpg_bytes())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)
    profile = (
        "Young Japanese man, short spiky matte pink-salmon hair with dark shaved "
        "undercut sides, crimson red human eyes, symmetrical black facial tattoos"
    )

    # Without profiles: the plain reinforced CASTING_PROMPT is used verbatim.
    client_plain, state_plain = make_comfy_mock(view_content=png_bytes())
    comfy.cast_characters(
        project, ["Ryomen Sukuna"], settings=settings, client=client_plain
    )
    sent_plain = state_plain["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(sent_plain)
    assert sent_plain[positive]["inputs"]["prompt"] == comfy.CASTING_PROMPT
    assert sent_plain[negative]["inputs"]["prompt"] == ""

    # With a character profile (levi_vs_beast_v3 root-cause fix): the reference
    # photo IS the fidelity anchor. The Director's text sheet NEVER joins the
    # Qwen Edit prompt while refs exist — "East Asian + undercut" re-cast Levi
    # as a shaved military soldier over his official photo.
    anchor_project = tmp_path / "proj_anchor"
    refs.ensure_refs_dir(anchor_project)
    (anchor_project / "00_refs" / "ryomen_sukuna.jpg").write_bytes(jpg_bytes())
    client_anchor, state_anchor = make_comfy_mock(view_content=png_bytes())
    results = comfy.cast_characters(
        anchor_project,
        ["Ryomen Sukuna"],
        settings=settings,
        client=client_anchor,
        character_profiles={"ryomen_sukuna": profile},
    )
    assert results[0].status == "cast"
    sent = state_anchor["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(sent)
    assert sent[positive]["inputs"]["prompt"] == comfy.CASTING_PROMPT
    assert "Character fidelity anchor" not in sent[positive]["inputs"]["prompt"]
    assert "undercut" not in sent[positive]["inputs"]["prompt"].lower()
    # Negative prompt stays empty so nothing pushes the model to erase tattoos
    # or dye anime hair back to natural colors.
    assert sent[negative]["inputs"]["prompt"] == ""

    # The 25-step non-turbo path is preserved: steps primitives untouched and
    # the KSampler still receives steps through the workflow's switch node.
    steps_values = sorted(
        node["inputs"]["value"]
        for node in sent.values()
        if node.get("class_type") == "PrimitiveInt"
        and (node.get("_meta") or {}).get("title") == "Steps"
    )
    assert steps_values == [4, 25]
    ksamplers = [n for n in sent.values() if n.get("class_type") == "KSampler"]
    assert len(ksamplers) == 1
    assert isinstance(ksamplers[0]["inputs"]["steps"], list)


def test_render_images_with_character_refs_end_to_end(tmp_path) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    refs.ensure_refs_dir(project)
    (project / "00_refs" / "ryomen_sukuna_real.png").write_bytes(png_bytes())
    data = make_manifest()
    data["scenes"][0]["character_refs"] = ["ryomen_sukuna"]
    manifest = ProjectManifest.model_validate(data)
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, state = make_comfy_mock(view_content=png_bytes())
    results = comfy.render_images(
        project, manifest, settings=settings, client=client, scene=1
    )
    assert results[0].status == "rendered"
    assert state["prompts"] == 1
    assert (project / "01_images" / "scene_01.png").is_file()
    assert manifest.scenes[0].image_status == "rendered"
    # Live-Action Actor-First default: the classic Qwen Edit character route
    # shares the v2v safe negative — keyframes must come out photorealistic
    # 35mm, never 2D/anime/lineart (the old empty negative let 2D faces leak
    # through onto the live-action cast).
    sent = state["workflows"][0]
    positive, negative = comfy.qwen_text_encode_nodes(sent)
    assert sent[negative]["inputs"]["prompt"] == comfy.V2V_SAFE_NEGATIVE
    # adult_gon_vs_meruem v2 fix 2: the fidelity anchor LEADS the scene
    # prompt (the cast photos are the only identity truth); the scene prompt
    # itself is never mutated and still rides at the end.
    sent_prompt = sent[positive]["inputs"]["prompt"]
    assert sent_prompt.startswith("Use picture 1's exact face, apparent age")
    assert sent_prompt.endswith(manifest.scenes[0].image_prompt)
    assert manifest.scenes[0].image_path == "01_images/scene_01.png"
    assert isinstance(manifest.scenes[0].seed, int)
    # manifest.json persisted immediately after the scene
    on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["scenes"][0]["image_status"] == "rendered"
    assert on_disk["scenes"][0]["seed"] is not None


def test_render_images_without_refs_uses_z_image_end_to_end(tmp_path) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = ProjectManifest.model_validate(make_manifest())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, state = make_comfy_mock(
        view_content=png_bytes(), save_node="9", save_key="images"
    )
    results = comfy.render_images(
        project, manifest, settings=settings, client=client, scene=2
    )
    assert results[0].status == "rendered"
    assert state["prompts"] == 1
    assert (project / "01_images" / "scene_02.png").is_file()
    assert manifest.scenes[1].image_status == "rendered"
    # Z-Image-Turbo (pure environment shot) KEEPS the scene negative prompt.
    sent = state["workflows"][0]
    _positive, negative = comfy.z_image_text_encode_nodes(sent)
    assert sent[negative]["inputs"]["text"] == manifest.scenes[1].negative_prompt
    assert sent[negative]["inputs"]["text"] != ""


def test_render_images_writes_storyboard_review_gallery(tmp_path) -> None:
    """adult_gon_vs_meruem v3 armor: render_images refreshes
    01_images/review.html — the self-contained dark gallery the operator
    approves with a single xdg-open BEFORE any clip spends GPU time."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    manifest = ProjectManifest.model_validate(make_manifest())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, _state = make_comfy_mock(
        view_content=png_bytes(), save_node="9", save_key="images"
    )
    comfy.render_images(project, manifest, settings=settings, client=client, scene=2)

    review = project / "01_images" / "review.html"
    assert review.is_file()
    page = review.read_text(encoding="utf-8")
    # One card per scene; the rendered keyframe rides by relative name (the
    # HTML lives next to the keyframes — no server, no absolute paths).
    assert page.count('class="card"') == len(manifest.scenes)
    assert 'src="scene_02.png"' in page
    # Unrendered scenes show the placeholder instead of a broken image.
    assert page.count("keyframe not rendered yet") == len(manifest.scenes) - 1
    # Per-scene metadata and both prompt surfaces are present.
    assert html.escape(manifest.scenes[0].image_prompt) in page
    assert html.escape(manifest.scenes[0].motion_prompt) in page
    assert "Storyboard review" in page
    assert "Test Reel" in page


def test_write_storyboard_review_escapes_prompt_html(tmp_path) -> None:
    """LLM/user prompt text never breaks out of the gallery markup: every
    interpolated string is html.escape'd."""
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    data = make_manifest()
    data["scenes"][0]["image_prompt"] = "<script>alert('xss')</script> & rain"
    manifest = ProjectManifest.model_validate(data)

    path = comfy.write_storyboard_review(project, manifest)

    assert path == project / "01_images" / "review.html"
    page = path.read_text(encoding="utf-8")
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page
    assert "&amp;" in page


def test_render_clips_end_to_end_with_mocks(tmp_path) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "02_clips").mkdir(parents=True)
    (project / "01_images" / "scene_01.png").write_bytes(png_bytes())
    manifest = ProjectManifest.model_validate(make_manifest())
    manifest.scenes[0].image_status = "rendered"
    manifest.scenes[0].image_path = "01_images/scene_01.png"
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, _state = make_comfy_mock(
        view_content=b"fake-mp4", save_node="108", save_key="videos"
    )
    results = comfy.render_clips(
        project,
        manifest,
        settings=settings,
        client=client,
        scene=1,
        width=576,
        height=1024,
        video_backend="wan",
    )
    assert results[0].status == "rendered"
    dest = project / "02_clips" / "scene_01.mp4"
    assert dest.is_file()
    assert dest.read_bytes() == b"fake-mp4"
    assert manifest.scenes[0].clip_status == "rendered"
    on_disk = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["scenes"][0]["clip_status"] == "rendered"


def test_render_clips_batch_skips_scenes_without_keyframe(tmp_path) -> None:
    project = tmp_path / "proj"
    (project / "01_images").mkdir(parents=True)
    (project / "02_clips").mkdir(parents=True)
    manifest = ProjectManifest.model_validate(make_manifest())
    settings = make_settings(comfyui_url=DEAD_COMFYUI_URL)

    client, state = make_comfy_mock(view_content=b"fake-mp4", save_node="108")
    results = comfy.render_clips(
        project, manifest, settings=settings, client=client
    )
    assert state["prompts"] == 0
    assert [result.status for result in results] == ["skipped"] * 4
    assert all("no keyframe" in result.detail for result in results)