"""Unit tests for the optional multimodal Gemini director (mocked only).

No network, no GPU, no real google-genai calls: every test drives
``plan_from_video_gemini`` / ``plan_to_manifest`` / ``extract_planned_segments``
/ the CLI ``from-video`` Gemini route / the MCP ``create_from_video`` Gemini
route through fake clients and monkeypatched pipeline functions.

Covers: plan contract validation (window cap, scene floor, timestamp parsing),
the YouTube ``Part.from_uri`` route, the local Files API route
(upload -> poll ACTIVE -> generate -> delete, in that order), transient
400/503/504 retries vs fail-fast on auth errors, mechanical stamping,
clip-relative/absolute timestamp conversion, duration clamping and the
95 s total cap, and the clean fallback to the local pipeline when
``GEMINI_API_KEY`` is absent or ``--local-director`` is passed.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from studio import cli, comfy, gemini_director, mcp_server, v2v
from studio.config import Settings
from studio.gemini_director import (
    GEMINI_SYSTEM_PROMPT,
    GeminiDirectorError,
    GeminiPlannedScene,
    GeminiVideoPlan,
    _build_user_prompt,
    _plan_json_schema,
    build_manual_plan_prompt,
    is_gemini_quota_or_capacity_error,
    load_plan_from_json,
    plan_from_video_gemini,
    plan_to_manifest,
    save_fallback_plan_prompt,
    timestamp_to_sec,
)
from studio.schemas import ProjectManifest

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------


def test_default_gemini_model_is_the_stable_video_model() -> None:
    """User-directed default: gemini-3.8-flash (the 3.7 default predated the
    3.8 video-path GA; the model is an env-overridable default either way)."""
    assert make_settings().gemini_model == "gemini-3.8-flash"


def test_env_example_ships_the_stable_default_model() -> None:
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    assert 'GEMINI_MODEL="gemini-3.7-flash"' in env_example.read_text(encoding="utf-8")


def _scene_payload(index: int) -> dict[str, Any]:
    return {
        "start_sec": 60.0 + (index - 1) * 3.0,
        "end_sec": 60.0 + index * 3.0,
        "best_frame_sec": 60.0 + (index - 1) * 3.0 + 1.5,
        "character_refs": ["Gon Freecss"] if index == 1 else [],
        "visual_hint": "1 person visible: young man with spiky blond hair"
        if index == 1
        else "",
        "narration_text": f"line {index}" if index <= 2 else "",
        "subtitle_text": f"línea {index}" if index <= 2 else None,
        "voice_instruct": "deep raspy narrator" if index == 1 else None,
        "image_prompt": (
            "Photorealistic 35mm live-action frame of the young man with spiky "
            "blond hair standing in the ruins, gritty chiaroscuro lighting"
        ),
        "motion_prompt": "slow push-in over the source composition, floating dust",
        "camera_movement": "push_in",
        "sfx_cue": "wind, distant crumbling debris",
    }


def _plan_dict(scene_count: int = 8, **overrides: Any) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "anime_series": "Hunter x Hunter 2011",
        "section_start": "01:00",
        "section_end": "02:20",
        "project_id": "gon_vs_pitou",
        "title": "Adult Gon vs Pitou — The En Voice",
        "hook_text_overlay": "The king returns",
        "caption": "The most iconic Hunter x Hunter clash, reborn live-action.",
        "hashtags": ["hxh", "gon", "anime"],
        "music_mood": "dark orchestral, taiko drums, 90 bpm",
        "music_lyrics": "[Instrumental]",
        "cta_comment_question": "Would you press the En button?",
        "voice_instruct": "deep raspy narrator voice",
        "characters": ["Gon Freecss", "Pitou"],
        "character_profiles": [
            {
                "name": "Gon Freecss",
                "gender": "male",
                "age_appearance": "young man in his late teens",
                "profile": (
                    "spiky blond hair, bright brown eyes, tan skin, green "
                    "hunter vest with yellow trim"
                ),
            },
            {
                "name": "Pitou",
                "gender": "androgynous",
                "age_appearance": "pale humanoid child",
                "profile": (
                    "long white hair, red eyes, royal-guard carapace armor, "
                    "four arms, inhuman grace"
                ),
            },
        ],
        "scenes": [_scene_payload(index) for index in range(1, scene_count + 1)],
    }
    plan.update(overrides)
    return plan


def _plan(scene_count: int = 8, **overrides: Any) -> GeminiVideoPlan:
    return GeminiVideoPlan.model_validate(_plan_dict(scene_count, **overrides))


def _planned_segments(plan: GeminiVideoPlan, duration: float = 3.0) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for index, scene in enumerate(plan.scenes, start=1):
        segment: dict[str, Any] = {
            "index": index,
            "duration_sec": duration,
            "source_clip_path": f"00_source/seg_{index:02d}.mp4",
            "source_frame_path": f"00_source/frame_{index:02d}.png",
            "transcript_hint": "",
        }
        if scene.visual_hint:
            segment["visual_hint"] = scene.visual_hint
        segments.append(segment)
    return segments


def _manifest_stub(**overrides: Any) -> ProjectManifest:
    data: dict[str, Any] = {
        "project_id": "llm_suggested_slug",
        "title": "Pain Returns",
        "language": "ja",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Pain returns",
        "caption": "The pain returns to Konoha.",
        "hashtags": ["naruto", "pain", "shinra_tensei"],
        "music_mood": "dark orchestral",
        "cta_comment_question": "Who would win?",
        "voice_instruct": "raspy voice",
        "characters": ["Pain"],
        "v2v_mode": True,
        "source_video_path": "00_source/source.mp4",
        "scenes": [
            {
                "scene_id": index,
                "duration_sec": 3.75,
                "narration_text": "",
                "image_prompt": (
                    "Photorealistic 35mm frame of the scarred man hovering over "
                    "the village, gritty chiaroscuro lighting"
                ),
                "motion_prompt": "slow push-in over the source composition",
                "camera_movement": "push_in",
                "sfx_cue": "wind, distant debris",
            }
            for index in range(1, 5)
        ],
    }
    data.update(overrides)
    return ProjectManifest.model_validate(data)


# ---------------------------------------------------------------------------
# Fake google-genai client (no network, ever)
# ---------------------------------------------------------------------------


class _FakeAPIError(Exception):
    """Mimics google-genai errors.APIError shape (``.code`` int)."""

    def __init__(self, code: int, message: str = "boom") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class _FakeFiles:
    def __init__(self, states: list[str], events: list[str]) -> None:
        self._states = list(states)
        self._events = events
        self.uploaded: list[str] = []
        self.deleted: list[str] = []
        self.fail_delete = False

    def upload(self, *, file: str) -> SimpleNamespace:
        self._events.append("upload")
        self.uploaded.append(file)
        return SimpleNamespace(name="files/test-upload")

    def get(self, *, name: str) -> SimpleNamespace:
        self._events.append("poll")
        state = self._states.pop(0) if len(self._states) > 1 else self._states[0]
        return SimpleNamespace(state=SimpleNamespace(name=state))

    def delete(self, *, name: str) -> SimpleNamespace:
        self._events.append("delete")
        self.deleted.append(name)
        if self.fail_delete:
            raise RuntimeError("delete exploded")
        return SimpleNamespace()


class _FakeModels:
    def __init__(self, responses: list[Any], events: list[str]) -> None:
        self._responses = list(responses)
        self._events = events
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self._events.append("generate")
        self.calls.append({"model": model, "contents": contents, "config": config})
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class _FakeClient:
    def __init__(self, responses: list[Any], *, states: list[str] | None = None) -> None:
        self.events: list[str] = []
        self.files = _FakeFiles(states or ["ACTIVE"], self.events)
        self.models = _FakeModels(responses, self.events)


def _response_for(plan: GeminiVideoPlan) -> SimpleNamespace:
    return SimpleNamespace(text=plan.model_dump_json())


# ---------------------------------------------------------------------------
# timestamp_to_sec
# ---------------------------------------------------------------------------


def test_timestamp_to_sec_parses_all_formats() -> None:
    assert timestamp_to_sec("90") == 90.0
    assert timestamp_to_sec("01:30") == 90.0
    assert timestamp_to_sec("00:01:30") == 90.0
    assert timestamp_to_sec(75) == 75.0
    assert timestamp_to_sec(12.5) == 12.5


@pytest.mark.parametrize("bad", ["", "a:b", "-5", "01:99", "1:99:00", "1:2:3:4"])
def test_timestamp_to_sec_rejects_bad_input(bad: str) -> None:
    with pytest.raises(GeminiDirectorError):
        timestamp_to_sec(bad)


# ---------------------------------------------------------------------------
# Plan contract validation
# ---------------------------------------------------------------------------


def test_plan_rejects_window_over_90s() -> None:
    with pytest.raises(ValidationError, match="hard cap is 90s"):
        _plan(section_start="00:00", section_end="01:31")


def test_plan_rejects_fewer_than_8_scenes() -> None:
    with pytest.raises(ValidationError, match="at least 8 scenes"):
        _plan(scene_count=7)


def test_plan_rejects_inverted_window() -> None:
    with pytest.raises(ValidationError, match="section_end must be after"):
        _plan(section_start="02:20", section_end="01:00")


def test_scene_rejects_inverted_window() -> None:
    with pytest.raises(ValidationError):
        GeminiPlannedScene.model_validate(
            {**_scene_payload(1), "start_sec": 10.0, "end_sec": 5.0}
        )


def test_color_atmosphere_accepts_full_trailer_sentence() -> None:
    """``--style trailer`` asks for a complete lighting/palette sentence in
    ``TRAILER_STYLE_RULES`` and Gemini easily produces 130-220 characters,
    so the plan field must not cap at 120: ``ProjectManifest
    .color_atmosphere`` has no limit and the plan must align with it."""
    atmosphere = (
        "Warm amber dusk light rakes across the ruined rooftops while deep "
        "teal shadows pool in the streets below, heavy grain and halation "
        "on every frame."
    )
    assert 120 < len(atmosphere) <= 220
    plan = _plan(color_atmosphere=atmosphere)
    assert plan.color_atmosphere == atmosphere
    # The Developer-API response schema must not cap it either, or Gemini
    # would truncate the sentence before it ever reaches validation.
    schema = _plan_json_schema()
    assert "maxLength" not in json.dumps(schema["properties"]["color_atmosphere"])


def test_system_prompt_pins_hard_rules_and_section_selection() -> None:
    for needle in (
        "65-88 seconds",
        "ANTI-WORD-TRAP",
        "completely motionless dead body, zero body movement",
        "NO LASER HUMAN EYES",
        "EXACT HEADCOUNT",
        "write NATURAL Japanese (kanji + kana)",
        "SCRIPT LOCK",
        "Never invent characters that do not appear in the source",
        "camera tracks the subject keeping them centered in frame",
    ):
        assert needle in GEMINI_SYSTEM_PROMPT, needle


def test_system_prompt_pins_monetization_scene_rules() -> None:
    """TikTok only monetizes reels > 60 s: the no-window route must pick a
    65-88 s section and plan enough shots to clear the 62 s floor."""
    assert "longer than 65 seconds" in GEMINI_SYSTEM_PROMPT
    assert "65 seconds or shorter" in GEMINI_SYSTEM_PROMPT
    assert "between 14 and max_scenes shots" in GEMINI_SYSTEM_PROMPT
    assert "62 seconds" in GEMINI_SYSTEM_PROMPT


def test_system_prompt_pins_fast_fight_rhythm_rules() -> None:
    """60-75 s fight reels ("Minato vs Gojo" viral pacing): 24-32 SHORT shots
    of ONE continuous action each, zero filler, sacred 180-degree axis,
    ability canon and locked wardrobe. The old timed-beats mandate
    ("Fluid combat shots run 4.0-5.5 s ... timed internal beats") is GONE."""
    prompt = " ".join(GEMINI_SYSTEM_PROMPT.split())

    # Fast rhythm: shot bands and the >= 62 s fight-reel floor.
    assert "TRAILER FIGHT OVERRIDE" in prompt
    assert "24-32 SHORT shots of 1.0-2.8 s" in prompt
    assert "eye reactions 0.8-1.2 s" in prompt
    assert "summing to at least 62 s" in prompt

    # ONE action per shot; the multi-beat-in-one-clip pattern is forbidden.
    assert "ONE shot = ONE single continuous physical action" in prompt
    assert "Timed beats: 0.0-1.2s ... 1.2-2.6s ..." in prompt
    assert "motion_prompt 15-35 words" in prompt
    assert "Fluid combat shots run 4.0-5.5 s" not in GEMINI_SYSTEM_PROMPT

    # Causal chain, zero filler, dry cuts on the hit rhythm.
    assert "FIGHT RHYTHM — ZERO FILLER" in prompt
    assert (
        "attack/preparation -> quick reaction 0.8-1.2 s -> impact/block"
        " -> physical consequence" in prompt
    )
    assert "black_lead_sec stays 0 mid-action" in prompt

    # Sacred 180-degree axis + ONE master location for fight reels.
    assert "FIGHT AXIS" in prompt
    assert "attacks from screen LEFT" in prompt
    assert "counters from screen RIGHT" in prompt
    assert "ONE well-lit master location" in prompt

    # Ability canon + locked wardrobe + forbidden motion tokens.
    assert "canonical techniques ALLOWED and the attacks FORBIDDEN" in prompt
    assert "eyes flick" in prompt
    assert "lightning crosses eyes" in prompt
    assert '"spits" together with "mouth closed"' in prompt


def test_system_prompt_pins_narrative_architecture() -> None:
    """adult_gon_vs_meruem v3 audit: the Gemini system prompt carries an
    explicit compact three-act + 80/20 section (on top of the TRAILER_STYLE_RULES
    the user prompt appends): act budget shares, signature attack saved for
    Act 3, v2v chronology respected, canonical two-character order, shot_type
    always filled and the tightened rhythm bands."""
    prompt = " ".join(GEMINI_SYSTEM_PROMPT.split())

    assert "NARRATIVE ARCHITECTURE" in prompt
    assert "Structure the reel in THREE acts" in prompt
    assert "ACT 1 the villain's domain (25-30% of the scenes" in prompt
    assert "ACT 2 the turn + escalation (40-45%" in prompt
    assert "ACT 3 the SINGLE climax (25-30%" in prompt
    assert "signature/ultimate attack is ALWAYS saved for Act 3" in prompt
    assert "never reorder shots" in prompt

    assert "80/20 SHOT RULE: 75-85% of the scenes are single-character or empty" in prompt
    assert "at most 3-5 two-character scenes, cleanly separated" in prompt
    assert "[fighter_1, fighter_2] in manifest order" in prompt
    assert "picture 1 framed LEFT, picture 2 RIGHT" in prompt
    assert "Fill shot_type on EVERY scene" in prompt

    assert "impacts 1.5-2.1 s, dialogue 2.2-2.8 s" in prompt
    assert "never the same duration_sec more than 3 consecutive scenes" in prompt


def test_system_prompt_pins_v6_production_rules() -> None:
    """Lessons from producing gon_vs_pitou_v6 (66.3 s reel): explicit voice
    gender per scene, silhouette casting rules, stricter motion locks."""
    # Normalize whitespace: the prompt wraps long phrases across lines, and
    # the pins must survive reflowing.
    prompt = " ".join(GEMINI_SYSTEM_PROMPT.split())

    # Rule 1: every scene voice_instruct states its gender explicitly and
    # keeps one register/age per character (Qwen3-TTS gender-drift fix).
    assert '"male" or "female"' in prompt
    assert "SAME register and age" in prompt

    # Rule 2: silhouette characters never ride character_refs; their anatomy
    # is always clothed (TikTok NSFW safety) and RPG-monster vocabulary is
    # forbidden in Z-Image-Turbo prompts.
    assert "character_refs: []" in prompt
    assert "wearing dark shorts" in prompt
    assert "wearing dark pants" in prompt
    for forbidden in ("obsidian", "dark-fantasy", "jagged", "razor-sharp", "spiky", "crimson"):
        assert forbidden in prompt, forbidden

    # Rule 3: stricter motion locks.
    assert "mouth strictly closed, lips sealed" in prompt
    assert "eyes wide open staring straight ahead without blinking" in prompt
    assert "standing completely rigid and upright" in prompt
    # The old frozen-dread mandate ("...mouth closed or barely parted") is
    # gone; "barely parted" survives ONLY inside the NEVER prohibition.
    assert "trembling eyes, subtle breathing only" not in prompt
    assert "mouth closed or barely parted" not in prompt


def test_user_prompt_no_window_branch_matches_monetization_rule() -> None:
    """The per-run prompt mirrors the system prompt: 65 s threshold, 65-88 s
    section, >62 s total for the TikTok monetization window."""
    prompt = _build_user_prompt(
        idea="x",
        language="ja",
        subtitle_language="es",
        style_mode="trailer",
        aspect_ratio="9:16",
        max_scenes=18,
        start=None,
        end=None,
        script=None,
        is_url=True,
    )
    assert "longer than 65 seconds" in prompt
    assert "65-88 second section" in prompt
    assert "62 seconds" in prompt
    assert "65 seconds or shorter" in prompt


def test_user_prompt_trailer_fight_rhythm_scene_count() -> None:
    """Trailer mode asks for the fast fight rhythm: 24-32 scenes of 1.0-2.8 s
    summing >= 62 s with ONE continuous physical action per scene — the
    rhythm outranks the default max_scenes=18 ceiling. Story mode keeps the
    historical 8..max_scenes x 2.5-5.0 s band."""
    trailer = _build_user_prompt(
        idea="x",
        language="ja",
        subtitle_language="es",
        style_mode="trailer",
        aspect_ratio="9:16",
        max_scenes=18,
        start=None,
        end=None,
        script=None,
        is_url=True,
    )
    assert "between 24 and 32 scenes" in trailer
    assert "each 1.0-2.8 seconds" in trailer
    assert "totaling at least 62 seconds" in trailer
    assert "ONE single continuous physical action per scene" in trailer

    story = _build_user_prompt(
        idea="x",
        language="ja",
        subtitle_language="es",
        style_mode="story",
        aspect_ratio="9:16",
        max_scenes=18,
        start=None,
        end=None,
        script=None,
        is_url=True,
    )
    assert "between 8 and 18 scenes, each 2.5-5.0 seconds" in story


# ---------------------------------------------------------------------------
# Gemini quota/capacity fallback: classifier + pending prompt + defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [429, 503])
def test_quota_classifier_detects_status_codes(code: int) -> None:
    assert is_gemini_quota_or_capacity_error(_FakeAPIError(code, "whatever"))


@pytest.mark.parametrize(
    "message",
    [
        "429 RESOURCE_EXHAUSTED: quota exceeded",
        "You exceeded your current quota, please check your plan",
        "503 UNAVAILABLE: the model is overloaded",
        "The model is under HIGH DEMAND right now",
    ],
)
def test_quota_classifier_detects_text_markers(message: str) -> None:
    assert is_gemini_quota_or_capacity_error(GeminiDirectorError(message))


def test_quota_classifier_detects_wrapped_cause() -> None:
    """_generate_plan re-raises as GeminiDirectorError(...) from exc: the
    original .code lives on the __cause__ and must still be seen."""
    try:
        try:
            raise _FakeAPIError(503, "overloaded")
        except Exception as inner:  # mirrors _generate_plan
            raise GeminiDirectorError(
                "Gemini video analysis failed: overloaded"
            ) from inner
    except GeminiDirectorError as exc:
        assert is_gemini_quota_or_capacity_error(exc)


@pytest.mark.parametrize(
    "exc",
    [
        _FakeAPIError(401, "API key not valid"),
        _FakeAPIError(400, "INVALID_ARGUMENT"),
        FileNotFoundError("source video not found: /videos/x.mp4"),
        GeminiDirectorError("Gemini plan failed validation: 3 errors"),
        GeminiDirectorError("GEMINI_API_KEY is not set"),
    ],
)
def test_quota_classifier_rejects_non_quota_errors(exc: BaseException) -> None:
    assert not is_gemini_quota_or_capacity_error(exc)


def test_save_fallback_plan_prompt_writes_the_pending_prompt(tmp_path: Path) -> None:
    projects = tmp_path / "projects"  # does not exist yet: mkdir parents
    path = save_fallback_plan_prompt(
        projects,
        "mi_ep",
        idea="Gon vs Pitou",
        language="ja",
        subtitle_language="es",
        style_mode="trailer",
        aspect_ratio="9:16",
        max_scenes=18,
        start=None,
        end=None,
        script=None,
        is_url=True,
    )
    assert path == projects / "_pending_prompts" / "mi_ep_prompt.txt"
    assert path.is_file()
    content = path.read_text(encoding="utf-8")
    assert GEMINI_SYSTEM_PROMPT in content
    assert "# STRICT OUTPUT JSON SCHEMA" in content
    assert "Creative brief from the user: Gon vs Pitou" in content


def test_max_scenes_defaults_are_18_everywhere() -> None:
    """TikTok monetization needs >60 s reels: every plan entry point plans
    up to 18 scenes by default (was 12/14)."""
    assert (
        inspect.signature(plan_from_video_gemini).parameters["max_scenes"].default
        == 18
    )
    assert (
        inspect.signature(build_manual_plan_prompt).parameters["max_scenes"].default
        == 18
    )
    assert inspect.signature(cli.from_video).parameters["max_scenes"].default == 18
    assert inspect.signature(cli.plan_prompt).parameters["max_scenes"].default == 18
    assert (
        inspect.signature(mcp_server.create_from_video).parameters["max_scenes"].default
        == 18
    )


def test_system_prompt_pins_audience_metadata_language_rule() -> None:
    """The live ja/es run wrote English audience metadata; the static rule
    must forbid defaulting it to English when a subtitle language is set."""
    assert "AUDIENCE METADATA LANGUAGE" in GEMINI_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# plan_from_video_gemini: guards
# ---------------------------------------------------------------------------


def test_plan_requires_api_key() -> None:
    with pytest.raises(GeminiDirectorError, match="GEMINI_API_KEY is not set"):
        plan_from_video_gemini(
            "https://youtu.be/x", settings=make_settings(gemini_api_key="")
        )


def test_plan_rejects_max_scenes_below_floor() -> None:
    with pytest.raises(GeminiDirectorError, match="max_scenes must be >= 8"):
        plan_from_video_gemini(
            "https://youtu.be/x",
            max_scenes=7,
            settings=make_settings(gemini_api_key="k"),
            client=_FakeClient([]),
        )


def test_plan_rejects_more_scenes_than_max() -> None:
    plan = _plan(scene_count=10)
    client = _FakeClient([_response_for(plan)])
    with pytest.raises(GeminiDirectorError, match="planned 10 scenes but max_scenes=9"):
        plan_from_video_gemini(
            "https://youtu.be/x",
            style_mode="story",
            max_scenes=9,
            settings=make_settings(gemini_api_key="k"),
            client=client,
        )


def test_trailer_fight_rhythm_outranks_default_scene_ceiling() -> None:
    """Trailer fight reels plan 24-32 SHORT shots: the fast fight rhythm
    outranks the default max_scenes=18 ceiling (a 10-scene trailer plan with
    max_scenes=9 is accepted), but a plan beyond the 32-shot rhythm ceiling
    is still rejected with the EFFECTIVE cap in the message."""
    plan = _plan(scene_count=10)
    client = _FakeClient([_response_for(plan)])
    result = plan_from_video_gemini(
        "https://youtu.be/x",
        max_scenes=9,  # default trailer mode: effective cap = max(9, 32) = 32
        settings=make_settings(gemini_api_key="k"),
        client=client,
    )
    assert len(result.scenes) == 10

    too_many = _plan(scene_count=33)
    client2 = _FakeClient([_response_for(too_many)])
    with pytest.raises(GeminiDirectorError, match="planned 33 scenes but max_scenes=32"):
        plan_from_video_gemini(
            "https://youtu.be/x",
            max_scenes=18,
            settings=make_settings(gemini_api_key="k"),
            client=client2,
        )


# ---------------------------------------------------------------------------
# plan_from_video_gemini: YouTube route
# ---------------------------------------------------------------------------


def test_plan_youtube_uses_file_uri_and_json_config() -> None:
    plan = _plan()
    client = _FakeClient([_response_for(plan)])
    result = plan_from_video_gemini(
        "https://www.youtube.com/watch?v=abc",
        settings=make_settings(gemini_api_key="k", gemini_model="gemini-test"),
        client=client,
    )
    assert result == plan
    assert len(client.models.calls) == 1
    call = client.models.calls[0]
    assert call["model"] == "gemini-test"
    # The video rides as a Part.from_uri file_data part; the prompt as text.
    contents = call["contents"]
    assert contents[0].file_data.file_uri == "https://www.youtube.com/watch?v=abc"
    assert contents[0].file_data.mime_type == "video/mp4"
    assert "Analyze the source video" in contents[1].text
    config = call["config"]
    assert config.response_mime_type == "application/json"
    assert config.temperature == 1.0
    assert config.response_schema is not None
    # No Files API calls on the URL route.
    assert client.events == ["generate"]


def test_plan_youtube_user_prompt_pins_window_and_script_lock() -> None:
    plan = _plan()
    client = _FakeClient([_response_for(plan)])
    plan_from_video_gemini(
        "https://youtu.be/x",
        start="01:00",
        end="02:20",
        script="line one\nline two",
        settings=make_settings(gemini_api_key="k"),
        client=client,
    )
    prompt = client.models.calls[0]["contents"][1].text
    assert "Cover EXACTLY this window" in prompt
    assert "SCRIPT LOCK" in prompt
    assert "1. line one" in prompt
    assert "ABSOLUTE video time" in prompt


def test_user_prompt_pins_audience_metadata_language_for_subtitled_ja() -> None:
    """The per-run prompt must name the audience metadata language explicitly
    (ja + es -> Spanish, ja + en -> English), not leave it to the model."""
    base: dict[str, Any] = {
        "idea": "",
        "language": "ja",
        "style_mode": "trailer",
        "aspect_ratio": "9:16",
        "max_scenes": 12,
        "start": None,
        "end": None,
        "script": None,
        "is_url": True,
    }
    es_prompt = _build_user_prompt(subtitle_language="es", **base)
    assert "Audience metadata language" in es_prompt
    assert "natural Spanish" in es_prompt
    assert "title, hook_text_overlay, caption, hashtags, cta_comment_question" in es_prompt

    en_prompt = _build_user_prompt(subtitle_language="en", **base)
    assert "natural English" in en_prompt


def test_plan_retries_transient_400_and_503(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan()
    client = _FakeClient(
        [
            _FakeAPIError(400, "INVALID_ARGUMENT"),
            _FakeAPIError(503, "overloaded"),
            _response_for(plan),
        ]
    )
    slept: list[float] = []
    monkeypatch.setattr(gemini_director.time, "sleep", lambda sec: slept.append(sec))
    result = plan_from_video_gemini(
        "https://youtu.be/x",
        settings=make_settings(gemini_api_key="k"),
        client=client,
    )
    assert result == plan
    assert len(client.models.calls) == 3
    assert slept == [1.0, 2.0]


def test_plan_fails_fast_on_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient([_FakeAPIError(401, "API key not valid")])
    slept: list[float] = []
    monkeypatch.setattr(gemini_director.time, "sleep", lambda sec: slept.append(sec))
    with pytest.raises(GeminiDirectorError, match="Gemini video analysis failed"):
        plan_from_video_gemini(
            "https://youtu.be/x",
            settings=make_settings(gemini_api_key="k"),
            client=client,
        )
    assert len(client.models.calls) == 1
    assert slept == []


def test_plan_rejects_empty_response() -> None:
    client = _FakeClient([SimpleNamespace(text="   ")])
    with pytest.raises(GeminiDirectorError, match="empty response"):
        plan_from_video_gemini(
            "https://youtu.be/x",
            settings=make_settings(gemini_api_key="k"),
            client=client,
        )


def test_plan_rejects_invalid_json_schema(tmp_path: Path) -> None:
    client = _FakeClient([SimpleNamespace(text='{"not": "a plan"}')])
    with pytest.raises(GeminiDirectorError, match="failed validation") as excinfo:
        plan_from_video_gemini(
            "https://youtu.be/x",
            settings=make_settings(gemini_api_key="k", projects_dir=tmp_path),
            client=client,
        )
    # The failed reply is dumped for --plan-json recovery, and the error
    # names the path (projects_dir comes from settings, not the repo CWD).
    saved = tmp_path / "_pending_prompts" / "last_failed_plan.json"
    assert saved.is_file()
    assert saved.read_text(encoding="utf-8") == '{"not": "a plan"}'
    assert str(saved) in str(excinfo.value)


def test_parse_plan_response_dumps_failed_plan_and_mentions_path(
    tmp_path: Path,
) -> None:
    """A validation failure must not throw a ~9-minute Gemini call away: the
    raw reply is dumped to ``<projects_dir>/_pending_prompts/
    last_failed_plan.json`` (folder created on demand) and the error names
    the path so the user can fix it and reload with ``--plan-json`` /
    ``plan_json`` instead of repeating the call."""
    bad = '{"not": "a plan", "color_atmosphere": "' + "x" * 200 + '"}'
    with pytest.raises(GeminiDirectorError) as excinfo:
        gemini_director._parse_plan_response(
            SimpleNamespace(text=bad), projects_dir=tmp_path
        )
    saved = tmp_path / "_pending_prompts" / "last_failed_plan.json"
    assert saved.is_file()
    assert saved.read_text(encoding="utf-8") == bad
    assert str(saved) in str(excinfo.value)


def test_parse_plan_response_survives_unwritable_dump_target(
    tmp_path: Path,
) -> None:
    """The dump is best-effort: when it cannot be written (here the target
    is a FILE, so mkdir fails) the original validation error still surfaces
    unmasked, without a path mention."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(GeminiDirectorError, match="failed validation") as excinfo:
        gemini_director._parse_plan_response(
            SimpleNamespace(text='{"not": "a plan"}'), projects_dir=blocker
        )
    assert "_pending_prompts" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# plan_from_video_gemini: local Files API route
# ---------------------------------------------------------------------------


def test_plan_local_uploads_polls_generates_then_deletes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fake-mp4")
    plan = _plan()
    client = _FakeClient([_response_for(plan)], states=["PENDING", "ACTIVE"])
    slept: list[float] = []
    monkeypatch.setattr(gemini_director.time, "sleep", lambda sec: slept.append(sec))
    result = plan_from_video_gemini(
        str(video),
        settings=make_settings(gemini_api_key="k"),
        client=client,
    )
    assert result == plan
    assert client.files.uploaded == [str(video)]
    assert client.files.deleted == ["files/test-upload"]
    # Order is load-bearing: the remote file must exist during generation.
    assert client.events == ["upload", "poll", "poll", "generate", "delete"]
    assert slept == [gemini_director._UPLOAD_POLL_SEC]
    # The uploaded File object rides in contents, not a URI part.
    contents = client.models.calls[0]["contents"]
    assert contents[0].name == "files/test-upload"


def test_plan_local_delete_failure_never_masks_result(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fake-mp4")
    plan = _plan()
    client = _FakeClient([_response_for(plan)])
    client.files.fail_delete = True
    result = plan_from_video_gemini(
        str(video),
        settings=make_settings(gemini_api_key="k"),
        client=client,
    )
    assert result == plan


def test_plan_local_failed_state_raises_and_cleans_up(
    tmp_path: Path,
) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"fake-mp4")
    client = _FakeClient([], states=["FAILED"])
    with pytest.raises(GeminiDirectorError, match="processing failed"):
        plan_from_video_gemini(
            str(video),
            settings=make_settings(gemini_api_key="k"),
            client=client,
        )
    assert client.files.deleted == ["files/test-upload"]


def test_plan_local_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        plan_from_video_gemini(
            "/nonexistent/source.mp4",
            settings=make_settings(gemini_api_key="k"),
            client=_FakeClient([]),
        )


# ---------------------------------------------------------------------------
# plan_to_manifest
# ---------------------------------------------------------------------------


def test_plan_to_manifest_stamps_mechanical_fields() -> None:
    plan = _plan()
    segments = _planned_segments(plan)
    manifest = plan_to_manifest(
        plan,
        segments,
        project_slug="gon_vs_pitou_final",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.project_id == "gon_vs_pitou_final"
    assert manifest.anime_series == "Hunter x Hunter 2011"
    assert manifest.title == plan.title
    # Live-Action Actor-First default: the Gemini from-video route stamps
    # v2v_mode=False unless --strict-v2v opts into the frame-first chain.
    assert manifest.v2v_mode is False
    assert manifest.language == "ja"
    assert manifest.subtitle_language == "es"
    assert manifest.style_mode == "trailer"
    assert manifest.source_video_path == "00_source/source.mp4"
    assert len(manifest.scenes) == 8
    assert manifest.target_duration_sec == 24.0
    for index, (scene, segment) in enumerate(zip(manifest.scenes, segments), start=1):
        assert scene.scene_id == index
        assert scene.duration_sec == segment["duration_sec"]
        assert scene.source_clip_path == segment["source_clip_path"]
        assert scene.source_frame_path == segment["source_frame_path"]
    # visual_hint is stamped from the segment (observed ground truth).
    assert manifest.scenes[0].visual_hint is not None
    assert "blond hair" in manifest.scenes[0].visual_hint
    assert manifest.scenes[2].visual_hint is None
    # Creative fields pass through, character names slugified by the schema.
    assert manifest.scenes[0].character_refs == ["gon_freecss"]
    assert manifest.scenes[1].character_refs == []
    assert manifest.scenes[0].subtitle_text == "línea 1"
    assert manifest.scenes[0].voice_instruct == "deep raspy narrator"
    assert manifest.scenes[2].voice_instruct is None
    assert manifest.characters == ["Gon Freecss", "Pitou"]
    # The schema normalizes hashtags (adds '#' when missing) on stamping.
    assert manifest.hashtags == ["#hxh", "#gon", "#anime"]


def test_plan_to_manifest_stamps_combat_rules() -> None:
    """Ability canon rides the plan: combat_rules (allowed/forbidden techniques
    per character) is stamped onto the manifest; a plan without it keeps the
    historical empty-string default (non-action reels)."""
    rules = (
        "gojo: allowed Limitless/Blue/Red/Hollow Purple; "
        "FORBIDDEN any lightning or fire attack"
    )
    plan = _plan(combat_rules=rules)
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gojo_vs_minato",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.combat_rules == rules
    # Default plan (no combat_rules key): empty string, historical behavior.
    assert _plan().combat_rules == ""


def test_plan_to_manifest_v2v_mode_defaults_off_and_strict_opt_in() -> None:
    """--strict-v2v pins the Bloque 7 frame-first chain; the default is the
    Live-Action Actor-First route (v2v_mode=False: keyframes go through the
    classic Qwen Edit character path with the cast *_real.png portraits as
    picture 1/2/3, while the source segments stay stamped for traceability)."""
    plan = _plan()
    segments = _planned_segments(plan)
    kwargs: dict[str, Any] = {
        "project_slug": "gon_vs_pitou_final",
        "language": "ja",
        "aspect_ratio": "9:16",
        "style_mode": "trailer",
        "subtitle_language": "es",
        "source_video_path": "00_source/source.mp4",
    }
    default = plan_to_manifest(plan, segments, **kwargs)
    assert default.v2v_mode is False
    strict = plan_to_manifest(plan, segments, v2v_mode=True, **kwargs)
    assert strict.v2v_mode is True


def test_gemini_system_prompt_enforces_actor_first_casting() -> None:
    """The Director prompt must produce ACTOR-First casting sheets: profiles
    describe the live-action actor (face, apparent gender, apparent age,
    hair, eyes and the UPPER-BODY garment only), feminine characters are
    never blurred into "androgynous" (the gon_vs_pitou_v5 Pitou-as-a-man
    sabotage), and scenes with character_refs address the cast portraits in
    order as picture 1/2/3 of the exact 35mm shot."""
    prompt = GEMINI_SYSTEM_PROMPT
    lowered = prompt.lower()
    # Profile = upper-body-only casting sheet (head-and-shoulders portrait:
    # legwear would leak into the face).
    assert "upper-body garment" in lowered
    assert "never shorts" in lowered
    assert "apparent gender" in lowered
    # Gender steering: "androgynous" must not blur feminine designs.
    assert "feminine" in lowered
    # Scenes with characters address the cast portraits in order.
    assert "picture 1" in prompt
    assert "picture 2" in prompt
    assert "picture 3" in prompt
    assert "35mm shot" in lowered


def test_plan_to_manifest_persists_source_section_window() -> None:
    """The Gemini plan is ephemeral: the exact source window it selected must
    stay observable in the manifest (source_section_start/end)."""
    plan = _plan()
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_vs_pitou_final",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.source_section_start == "01:00"
    assert manifest.source_section_end == "02:20"


def test_plan_json_schema_is_developer_api_safe() -> None:
    """The first real run died with "additionalProperties is only supported in
    Gemini Enterprise Agent Platform mode": google-genai's ``t_schema`` rejects
    Pydantic v2 extras (``additionalProperties``, ``exclusiveMinimum``, ...)
    client-side outside Vertex mode. Pin the wire schema against that failure
    and against losing client-side enforcement."""
    from google.genai import _transformers

    class _DeveloperApiClient:
        vertexai = False

    schema = _plan_json_schema()
    raw = json.dumps(schema)
    for unsupported in ("additionalProperties", "exclusiveMinimum", "exclusiveMaximum"):
        assert unsupported not in raw
    # The SDK must accept the sanitized schema in Developer API mode.
    assert _transformers.t_schema(_DeveloperApiClient(), schema) is not None
    # The Pydantic models stay the source of truth: bounds stripped from the
    # wire schema are still enforced client-side on the returned plan.
    with pytest.raises(ValidationError):
        GeminiVideoPlan.model_validate({**_plan_dict(8), "title": "x"})


def test_plan_to_manifest_slugifies_character_profile_keys() -> None:
    """comfy.cast_characters looks profiles up BY SLUG: 'Adult Gon' must land
    as 'adult_gon' even when Gemini returns display names with spaces/case."""
    plan = _plan(
        character_profiles=[
            {
                "name": "Adult Gon",
                "gender": "male",
                "age_appearance": "mature man",
                "profile": "long blond hair tied back, weathered skin, green cloak",
            }
        ]
    )
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="x",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert "adult_gon" in manifest.character_profiles
    assert "Adult Gon" not in manifest.character_profiles
    # The manifest contract stays a flat dict[str, str]: the structured plan
    # is stamped into one rich string per character.
    assert manifest.character_profiles["adult_gon"] == (
        "mature man (male). long blond hair tied back, weathered skin, green cloak"
    )


def test_gemini_character_profile_enforces_richness() -> None:
    """The empty {} cast was the gon_vs_pitou failure: a one-line profile is
    not a casting sheet. Pin the per-profile contract."""
    from studio.gemini_director import GeminiCharacterProfile

    profile = GeminiCharacterProfile.model_validate(
        {
            "name": "Gon Freecss",
            "gender": "male",
            "age_appearance": "young man in his late teens",
            "profile": "spiky blond hair, bright brown eyes, green hunter vest",
        }
    )
    assert profile.name == "Gon Freecss"
    # Too-short profile text is rejected.
    with pytest.raises(ValidationError, match="profile"):
        GeminiCharacterProfile.model_validate(
            {
                "name": "Gon Freecss",
                "gender": "male",
                "age_appearance": "young man",
                "profile": "blond hair",
            }
        )
    # Unknown gender values are rejected.
    with pytest.raises(ValidationError, match="gender"):
        GeminiCharacterProfile.model_validate(
            {
                "name": "Pitou",
                "gender": "sparkle_fairy",
                "age_appearance": "pale child",
                "profile": "long white hair, red eyes, carapace armor plating",
            }
        )


def test_plan_rejects_characters_without_profiles() -> None:
    """A plan listing characters MUST ship a structured profile per name:
    an empty profile list alongside a non-empty cast is the exact failure
    that produced {} in the manifest and headless-torso casting."""
    with pytest.raises(ValidationError, match="one structured profile per character"):
        _plan(character_profiles=[])


def test_plan_allows_environment_only_cast() -> None:
    """No characters at all (pure environment reel): empty cast AND empty
    profiles validate — the guard only fires on a mismatch."""
    plan = _plan(characters=[], character_profiles=[])
    assert plan.character_profiles == []


def test_plan_json_schema_keeps_structured_profiles() -> None:
    """``character_profiles`` must stay a LIST OF OBJECTS on the wire: the
    old ``dict[str, str]`` lost additionalProperties in _sanitize_schema and
    Gemini Structured Outputs answered ``{}``."""
    schema = _plan_json_schema()
    profiles = schema["properties"]["character_profiles"]
    assert profiles["type"] == "array"
    items = profiles["items"]
    if "$ref" in items:  # nested models land in $defs on the wire
        items = schema["$defs"][items["$ref"].split("/")[-1]]
    assert items["type"] == "object"
    assert set(items["properties"]) >= {"name", "gender", "age_appearance", "profile"}
    assert set(items.get("required", [])) >= {"name", "gender", "age_appearance", "profile"}


def test_plan_scene_camera_metadata_stamps_scenes() -> None:
    """shot_type / has_clear_face / crop_anchor ride the plan into the
    manifest so casting, cropping and QA can use them downstream."""
    scenes = [_scene_payload(index) for index in range(1, 9)]
    scenes[0]["shot_type"] = "face_portrait"
    scenes[0]["has_clear_face"] = True
    scenes[1]["shot_type"] = "silhouette"
    scenes[1]["has_clear_face"] = False
    scenes[2]["crop_anchor"] = "left"
    plan = _plan(scenes=scenes)
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="x",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert manifest.scenes[0].shot_type == "face_portrait"
    assert manifest.scenes[0].has_clear_face is True
    assert manifest.scenes[1].shot_type == "silhouette"
    assert manifest.scenes[1].has_clear_face is False
    assert manifest.scenes[2].crop_anchor == "left"
    # Scenes without metadata keep the schema defaults.
    assert manifest.scenes[3].shot_type is None
    assert manifest.scenes[3].has_clear_face is None
    assert manifest.scenes[3].crop_anchor == "center"


def test_plan_to_manifest_rejects_scene_count_mismatch() -> None:
    plan = _plan()
    with pytest.raises(ValueError, match="one scene per segment"):
        plan_to_manifest(
            plan,
            _planned_segments(plan)[:7],
            project_slug="x",
            language="ja",
            aspect_ratio="9:16",
            style_mode="story",
            subtitle_language=None,
            source_video_path="00_source/source.mp4",
        )


def test_plan_to_manifest_absorbs_total_below_floor() -> None:
    plan = _plan()
    segments = _planned_segments(plan, duration=1.5)  # 12 s total < 15 s floor
    manifest = plan_to_manifest(
        plan,
        segments,
        project_slug="x",
        language="ja",
        aspect_ratio="9:16",
        style_mode="story",
        subtitle_language=None,
        source_video_path="00_source/source.mp4",
    )
    assert 15.0 <= sum(s.duration_sec for s in manifest.scenes) <= 95.0
    # The last scene absorbed the drift (nudged 1 ms past the boundary).
    assert manifest.scenes[-1].duration_sec > 1.5


# ---------------------------------------------------------------------------
# extract_planned_segments (ffmpeg fully mocked)
# ---------------------------------------------------------------------------


def _wire_extract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    duration: float,
) -> dict[str, Any]:
    """Point extract_planned_segments at a fake project; capture ffmpeg calls."""
    project_dir = tmp_path / "project"
    (project_dir / "00_source").mkdir(parents=True)
    (project_dir / "00_source" / "source.mp4").write_bytes(b"fake")
    calls: dict[str, Any] = {"segments": [], "frames": [], "anchors": []}
    monkeypatch.setattr(v2v, "_probe_duration", lambda source: duration)

    def fake_export(source: Path, dest: Path, start: float, length: float, **kwargs: Any) -> None:
        calls["segments"].append((start, length, kwargs.get("aspect_ratio")))
        calls["anchors"].append(kwargs.get("crop_anchor"))
        dest.write_bytes(b"seg")

    def fake_frame(video: Path, dest: Path, offsets: list[float]) -> None:
        calls["frames"].append(offsets)
        dest.write_bytes(b"png")

    monkeypatch.setattr(v2v, "_export_segment", fake_export)
    monkeypatch.setattr(v2v, "_export_frame_at_offsets", fake_frame)
    return {"project_dir": project_dir, "calls": calls}


def _extract_scenes(windows: list[tuple[float, float]]) -> list[GeminiPlannedScene]:
    scenes: list[GeminiPlannedScene] = []
    for index, (start, end) in enumerate(windows):
        scenes.append(
            GeminiPlannedScene.model_validate(
                {
                    **_scene_payload(index + 1),
                    "start_sec": start,
                    "end_sec": end,
                    "best_frame_sec": (start + end) / 2,
                    "visual_hint": "",
                }
            )
        )
    return scenes


def test_extract_relative_timestamps_pass_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)])
    segments = v2v.extract_planned_segments(
        wired["project_dir"], scenes, section_start_sec=0.0
    )
    # (start, length) per exported segment: three 3 s windows.
    assert wired["calls"]["segments"] == [
        (0.0, 3.0, "9:16"),
        (3.0, 3.0, "9:16"),
        (6.0, 3.0, "9:16"),
    ]
    assert [s["duration_sec"] for s in segments] == [3.0, 3.0, 3.0]
    assert segments[0]["source_clip_path"] == "00_source/seg_01.mp4"
    assert segments[0]["source_frame_path"] == "00_source/frame_01.png"
    assert segments[0]["transcript_hint"] == ""
    assert "visual_hint" not in segments[0]


def test_extract_absolute_timestamps_shift_by_section_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # yt-dlp downloaded ONLY the 60-90 s section: the file is 30 s long but
    # Gemini (streaming the full video) planned in absolute video time.
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(60.0, 65.0), (65.0, 70.0), (70.0, 75.0)])
    v2v.extract_planned_segments(
        wired["project_dir"], scenes, section_start_sec=60.0
    )
    # Absolute 60-75 s window shifted to clip-relative 0-15 s: three 5 s cuts.
    assert wired["calls"]["segments"] == [
        (0.0, 5.0, "9:16"),
        (5.0, 5.0, "9:16"),
        (10.0, 5.0, "9:16"),
    ]


def test_extract_already_relative_plan_ignores_section_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(0.0, 5.0), (5.0, 10.0), (10.0, 15.0)])
    v2v.extract_planned_segments(
        wired["project_dir"], scenes, section_start_sec=60.0
    )
    assert wired["calls"]["segments"][0][0] == 0.0


def test_extract_clamps_durations_into_valid_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=60.0)
    scenes = _extract_scenes(
        [
            (10.0, 10.5),  # 0.5 s -> grows to the 1.2 s floor
            (20.0, 28.0),  # 8 s -> shrinks to the 5.0 s cap
            (59.5, 60.5),  # past the end -> pinned to the clip tail
        ]
    )
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    windows = [(start, length) for start, length, _ in wired["calls"]["segments"]]
    assert windows[0][1] == pytest.approx(1.2)
    assert windows[1] == (20.0, 5.0)
    assert windows[2][1] == pytest.approx(1.2)
    assert windows[2][0] + windows[2][1] <= 60.0 + 1e-9


def test_extract_caps_total_at_95s(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=150.0)
    windows = [(i * 6.0, i * 6.0 + 5.0) for i in range(25)]  # 125 s total
    scenes = _extract_scenes(windows)
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    lengths = [length for _, length, _ in wired["calls"]["segments"]]
    assert sum(lengths) <= 95.0 + 1e-6
    assert all(length >= 1.2 - 1e-9 for length in lengths)
    assert len(lengths) == 25


def test_extract_frame_offsets_center_on_best_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(10.0, 14.0)])
    scenes[0] = scenes[0].model_copy(update={"best_frame_sec": 12.0})
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    # best_rel = 2.0 inside the segment -> ±0.25 s candidates.
    assert wired["calls"]["frames"] == [[1.75, 2.0, 2.25]]


def test_extract_frame_offsets_clamp_and_dedupe_at_edges(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(10.0, 11.2)])
    scenes[0] = scenes[0].model_copy(update={"best_frame_sec": 10.0})
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    # best_rel = 0.0: the -0.25 candidate clamps to 0.0 and dedupes away.
    assert wired["calls"]["frames"] == [[0.0, 0.25]]


def test_extract_carries_visual_hint_and_requires_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(0.0, 3.0), (3.0, 6.0)])
    scenes[0] = scenes[0].model_copy(update={"visual_hint": "2 people visible"})
    segments = v2v.extract_planned_segments(wired["project_dir"], scenes)
    assert segments[0]["visual_hint"] == "2 people visible"
    assert "visual_hint" not in segments[1]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="run fetch_source_video first"):
        v2v.extract_planned_segments(empty_dir, scenes)


def test_extract_propagates_scene_crop_anchor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Each planned scene's crop_anchor steers its segment export: the
    center-crop of _crop_filter keeps the subject Gemini described instead
    of blindly centering every cut."""
    wired = _wire_extract(monkeypatch, tmp_path, duration=30.0)
    scenes = _extract_scenes([(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)])
    scenes[0] = scenes[0].model_copy(update={"crop_anchor": "left"})
    scenes[2] = scenes[2].model_copy(update={"crop_anchor": "right"})
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    assert wired["calls"]["anchors"] == ["left", "center", "right"]


# ---------------------------------------------------------------------------
# CLI from-video: Gemini route + fallback
# ---------------------------------------------------------------------------


def _wire_cli_gemini(
    monkeypatch: pytest.MonkeyPatch,
    projects: Path,
    plan: GeminiVideoPlan,
    *,
    segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Wire cli.from-video so the Gemini route never touches the network."""
    captured: dict[str, Any] = {"plan_calls": [], "fetch": [], "extract": []}
    segments = segments if segments is not None else _planned_segments(plan)
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(
            projects_dir=projects, gemini_api_key="k", gemini_model="gemini-test"
        ),
    )

    def fake_plan(source: str, **kwargs: Any) -> GeminiVideoPlan:
        captured["plan_calls"].append((source, kwargs))
        return plan

    def fake_fetch(project_dir: Path, source: str, *, start=None, end=None) -> Path:
        captured["fetch"].append((project_dir, source, start, end))
        return project_dir / "00_source" / "source.mp4"

    def fake_extract(project_dir: Path, scenes: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured["extract"].append((project_dir, len(scenes), kwargs))
        return segments

    monkeypatch.setattr(cli, "plan_from_video_gemini", fake_plan)
    monkeypatch.setattr(cli, "fetch_source_video", fake_fetch)
    monkeypatch.setattr(cli, "extract_planned_segments", fake_extract)
    return captured


def test_cli_from_video_gemini_youtube_downloads_only_planned_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(
        cli.app,
        [
            "from-video",
            "https://youtu.be/abc",
            "--slug",
            "gon_ep",
            "--lang",
            "ja",
            "--subtitle-lang",
            "es",
        ],
    )
    assert result.exit_code == 0, result.output
    # The plan ran on the FULL video URL; only the planned section is fetched.
    source_arg, plan_kwargs = captured["plan_calls"][0]
    assert source_arg == "https://youtu.be/abc"
    assert plan_kwargs["language"] == "ja"
    assert plan_kwargs["subtitle_language"] == "es"
    assert captured["fetch"] == [
        (projects / "gon_ep", "https://youtu.be/abc", "01:00", "02:20")
    ]
    assert captured["extract"][0][2]["section_start_sec"] == 60.0
    assert captured["extract"][0][2]["aspect_ratio"] == "9:16"
    manifest = json.loads(
        (projects / "gon_ep" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["project_id"] == "gon_ep"
    # Actor-First default: no --strict-v2v -> v2v_mode=False.
    assert manifest["v2v_mode"] is False
    assert manifest["anime_series"] == "Hunter x Hunter 2011"
    assert len(manifest["scenes"]) == 8
    assert manifest["scenes"][0]["duration_sec"] == 3.0


def test_cli_from_video_strict_v2v_pins_frame_first_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--strict-v2v keeps the Bloque 7 frame-first behavior: the manifest
    stamps v2v_mode=True so keyframes route through the v2v source-frame
    chain instead of the actor-first classic path."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "https://youtu.be/abc", "--strict-v2v"],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["v2v_mode"] is True


def test_cli_from_video_gemini_without_idea_uses_plan_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(cli.app, ["from-video", "https://youtu.be/abc"])
    assert result.exit_code == 0, result.output
    assert (projects / "gon_vs_pitou" / "manifest.json").is_file()


def test_cli_from_video_gemini_local_file_copies_whole_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(
        cli.app, ["from-video", str(tmp_path / "gon_pitou_full.mp4"), "--slug", "local_ep"]
    )
    assert result.exit_code == 0, result.output
    # Local file: no section bounds, timestamps already clip-relative.
    assert captured["fetch"] == [
        (projects / "local_ep", str(tmp_path / "gon_pitou_full.mp4"), None, None)
    ]
    assert captured["extract"][0][2]["section_start_sec"] == 0.0


def test_cli_from_video_local_director_flag_forces_local_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: pytest.fail("Gemini must not run with --local-director"),
    )
    monkeypatch.setattr(
        cli,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: project_dir
        / "00_source"
        / "source.mp4",
    )
    monkeypatch.setattr(
        cli, "segment_source_video", lambda project_dir, **kwargs: _planned_segments(_plan())[:4]
    )
    monkeypatch.setattr(
        cli, "generate_v2v_manifest", lambda *args, **kwargs: _manifest_stub()
    )
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "/videos/source.mp4", "--idea", "Pain returns", "--local-director"],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads(
        (projects / "pain_returns" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["v2v_mode"] is True


def test_cli_from_video_without_key_requires_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(cli, "get_settings", lambda: make_settings(projects_dir=projects))
    result = CliRunner().invoke(cli.app, ["from-video", "/videos/source.mp4"])
    assert result.exit_code == 1
    assert "--idea is required" in result.output


def test_cli_from_video_gemini_error_exits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )

    def broken_plan(*args: Any, **kwargs: Any) -> GeminiVideoPlan:
        # A NON-quota failure (auth): the clean exit-1 path, not the BYOP
        # fallback (that one is quota-specific and tested below).
        msg = "Gemini video analysis failed: 401 API key not valid"
        raise GeminiDirectorError(msg)

    monkeypatch.setattr(cli, "plan_from_video_gemini", broken_plan)
    result = CliRunner().invoke(
        cli.app, ["from-video", "https://youtu.be/abc", "--idea", "Gon vs Pitou"]
    )
    assert result.exit_code == 1
    assert "Gemini director failed" in result.output
    # No pending prompt was written on a non-quota failure.
    assert not (projects / "_pending_prompts").exists()


def _quota_director_error() -> GeminiDirectorError:
    """A GeminiDirectorError wrapping a 429, exactly like _generate_plan
    raises it after a failed (non-transient) call."""
    try:
        try:
            raise _FakeAPIError(429, "RESOURCE_EXHAUSTED: quota exceeded")
        except Exception as inner:  # mirrors _generate_plan
            raise GeminiDirectorError(
                "Gemini video analysis failed: 429 RESOURCE_EXHAUSTED"
            ) from inner
    except GeminiDirectorError as exc:
        return exc


def test_cli_from_video_gemini_quota_falls_back_to_manual_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """429/quota: NO project folder is created, a BYOP prompt lands in
    projects/_pending_prompts/<slug>_prompt.txt and the CLI exits 2 with the
    AI Studio link + the exact --plan-json command."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(_quota_director_error()),
    )
    result = CliRunner().invoke(
        cli.app, ["from-video", "https://youtu.be/abc", "--slug", "mi_ep"]
    )
    assert result.exit_code == 2, result.output
    prompt = projects / "_pending_prompts" / "mi_ep_prompt.txt"
    assert prompt.is_file()
    assert GEMINI_SYSTEM_PROMPT in prompt.read_text(encoding="utf-8")
    # The quota route must NOT leave a half-created project behind.
    assert not (projects / "mi_ep").exists()
    assert "aistudio.google.com" in result.output
    assert "prompts/new_chat" in result.output
    assert "--plan-json" in result.output
    assert "mi_ep_prompt.txt" in result.output


def test_cli_from_video_quota_fallback_slug_from_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(_quota_director_error()),
    )
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "https://youtu.be/abc", "--idea", "Pain destroys Konoha again"],
    )
    assert result.exit_code == 2, result.output
    assert (projects / "_pending_prompts" / "pain_destroys_konoha_again_prompt.txt").is_file()
    assert not (projects / "pain_destroys_konoha_again").exists()


def test_cli_from_video_quota_fallback_manual_plan_default_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No --slug and no --idea: the pending prompt falls back to the
    'manual_plan' slug (Gemini inferred everything, so nothing is known)."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(_quota_director_error()),
    )
    result = CliRunner().invoke(cli.app, ["from-video", "/videos/source.mp4"])
    assert result.exit_code == 2, result.output
    assert (projects / "_pending_prompts" / "manual_plan_prompt.txt").is_file()


def test_cli_from_video_gemini_rejects_existing_project_before_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    existing = projects / "gon_ep"
    existing.mkdir(parents=True)
    (existing / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: pytest.fail("planning must not run on an existing project"),
    )
    result = CliRunner().invoke(
        cli.app, ["from-video", "https://youtu.be/abc", "--slug", "gon_ep", "--idea", "x"]
    )
    assert result.exit_code == 1
    assert "already exists" in result.output


# ---------------------------------------------------------------------------
# MCP create_from_video: Gemini route + fallback
# ---------------------------------------------------------------------------


def _wire_mcp_gemini(
    monkeypatch: pytest.MonkeyPatch, projects: Path, plan: GeminiVideoPlan
) -> dict[str, Any]:
    captured: dict[str, Any] = {"plan_calls": [], "fetch": [], "extract": []}
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )

    def fake_plan(source: str, **kwargs: Any) -> GeminiVideoPlan:
        captured["plan_calls"].append((source, kwargs))
        return plan

    def fake_fetch(project_dir: Path, source: str, *, start=None, end=None) -> Path:
        captured["fetch"].append((project_dir, source, start, end))
        return project_dir / "00_source" / "source.mp4"

    def fake_extract(project_dir: Path, scenes: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured["extract"].append((project_dir, len(scenes), kwargs))
        return _planned_segments(plan)

    monkeypatch.setattr(mcp_server, "plan_from_video_gemini", fake_plan)
    monkeypatch.setattr(mcp_server, "fetch_source_video", fake_fetch)
    monkeypatch.setattr(mcp_server, "extract_planned_segments", fake_extract)
    return captured


def test_mcp_create_from_video_auto_gemini_when_key_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_mcp_gemini(monkeypatch, projects, plan)
    result = mcp_server.create_from_video("https://youtu.be/abc")
    assert result["director"] == "gemini"
    assert result["project_id"] == "gon_vs_pitou"
    # Actor-First default: no strict_v2v -> v2v_mode=False.
    assert result["v2v_mode"] is False
    assert result["segment_count"] == 8
    assert result["scene_count"] == 8
    # No idea given: Gemini inferred everything; the plan proposed the slug.
    assert captured["plan_calls"][0][1]["idea"] == ""
    assert captured["fetch"][0][2:] == ("01:00", "02:20")
    assert captured["extract"][0][2]["section_start_sec"] == 60.0
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["anime_series"] == "Hunter x Hunter 2011"


def test_mcp_create_from_video_strict_v2v_pins_frame_first_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity with --strict-v2v: strict_v2v=True stamps v2v_mode=True."""
    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    _wire_mcp_gemini(monkeypatch, projects, plan)
    result = mcp_server.create_from_video("https://youtu.be/abc", strict_v2v=True)
    assert result["director"] == "gemini"
    assert result["v2v_mode"] is True


def test_mcp_create_from_video_use_gemini_false_forces_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        mcp_server,
        "plan_from_video_gemini",
        lambda *args, **kwargs: pytest.fail("Gemini must not run with use_gemini=False"),
    )
    monkeypatch.setattr(
        mcp_server,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: project_dir
        / "00_source"
        / "source.mp4",
    )
    monkeypatch.setattr(
        mcp_server,
        "segment_source_video",
        lambda project_dir, **kwargs: _planned_segments(_plan())[:4],
    )
    monkeypatch.setattr(
        mcp_server, "generate_v2v_manifest", lambda *args, **kwargs: _manifest_stub()
    )
    result = mcp_server.create_from_video(
        "/videos/source.mp4", "Pain returns", use_gemini=False
    )
    assert result["director"] == "local"
    assert result["project_id"] == "pain_returns"


def test_mcp_create_from_video_without_key_requires_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(mcp_server, "get_settings", lambda: make_settings(projects_dir=projects))
    with pytest.raises(ValueError, match="idea is required"):
        mcp_server.create_from_video("/videos/source.mp4")


def test_mcp_create_from_video_use_gemini_true_without_key_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(mcp_server, "get_settings", lambda: make_settings(projects_dir=projects))
    monkeypatch.setattr(
        mcp_server,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            GeminiDirectorError("GEMINI_API_KEY is not set")
        ),
    )
    with pytest.raises(GeminiDirectorError):
        mcp_server.create_from_video("/videos/source.mp4", "idea", use_gemini=True)


def test_mcp_create_from_video_quota_returns_needs_manual_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """429/quota on the MCP route: a STRUCTURED needs_manual_plan dict (no
    exception), the BYOP prompt on disk, and NO partial project folder."""
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        mcp_server,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(_quota_director_error()),
    )
    result = mcp_server.create_from_video("https://youtu.be/abc", use_gemini=True)
    assert result["status"] == "needs_manual_plan"
    assert result["reason"] == "gemini_quota_or_capacity"
    assert "429" in result["error"]
    assert result["suggested_slug"] == "manual_plan"
    prompt_file = Path(result["prompt_file"])
    assert prompt_file == projects / "_pending_prompts" / "manual_plan_prompt.txt"
    assert prompt_file.is_file()
    assert result["ai_studio_url"] == "https://aistudio.google.com/prompts/new_chat"
    assert len(result["next_steps"]) == 3
    assert "https://youtu.be/abc" in result["next_steps"][0]
    assert str(prompt_file) in result["next_steps"][1]
    assert "plan_json" in result["next_steps"][2]
    # No partial project: only the pending-prompt folder was created.
    assert not (projects / "manual_plan").exists()
    assert [p.name for p in projects.iterdir()] == ["_pending_prompts"]


def test_mcp_create_from_video_quota_fallback_uses_slug_or_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        mcp_server,
        "plan_from_video_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(_quota_director_error()),
    )
    result = mcp_server.create_from_video(
        "/videos/source.mp4", "Pain returns to Konoha", use_gemini=True
    )
    assert result["suggested_slug"] == "pain_returns_to_konoha"
    assert Path(result["prompt_file"]).name == "pain_returns_to_konoha_prompt.txt"
    assert Path(result["prompt_file"]).is_file()


# ---------------------------------------------------------------------------
# Bring-Your-Own-Plan: load_plan_from_json
# ---------------------------------------------------------------------------


def test_load_plan_from_json_reads_a_file(tmp_path: Path) -> None:
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan_dict()), encoding="utf-8")
    plan = load_plan_from_json(plan_file)
    assert isinstance(plan, GeminiVideoPlan)
    assert plan.project_id == "gon_vs_pitou"
    assert len(plan.scenes) == 8


def test_load_plan_from_json_accepts_a_file_path_string(tmp_path: Path) -> None:
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan_dict()), encoding="utf-8")
    plan = load_plan_from_json(str(plan_file))
    assert plan.project_id == "gon_vs_pitou"


def test_load_plan_from_json_accepts_raw_json_string() -> None:
    plan = load_plan_from_json(json.dumps(_plan_dict()))
    assert isinstance(plan, GeminiVideoPlan)
    assert plan.title == "Adult Gon vs Pitou — The En Voice"


def test_load_plan_from_json_strips_markdown_fences() -> None:
    raw = "```json\n" + json.dumps(_plan_dict()) + "\n```"
    plan = load_plan_from_json(raw)
    assert plan.project_id == "gon_vs_pitou"


def test_load_plan_from_json_strips_think_blocks_and_commentary() -> None:
    raw = (
        "<think>Let me analyze the video...</think>\n"
        "Here is the production plan you asked for:\n"
        + json.dumps(_plan_dict())
        + "\nLet me know if you want changes!"
    )
    plan = load_plan_from_json(raw)
    assert plan.project_id == "gon_vs_pitou"


def test_load_plan_from_json_rejects_malformed_json() -> None:
    with pytest.raises(GeminiDirectorError):
        load_plan_from_json("{ this is not valid json ")


def test_load_plan_from_json_rejects_schema_violation() -> None:
    bad = _plan_dict()
    bad["title"] = "x"  # violates min_length=3
    with pytest.raises(GeminiDirectorError):
        load_plan_from_json(json.dumps(bad))


def test_load_plan_from_json_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(GeminiDirectorError):
        load_plan_from_json(tmp_path / "no_such_plan.json")


# ---------------------------------------------------------------------------
# Bring-Your-Own-Plan: build_manual_plan_prompt
# ---------------------------------------------------------------------------


def test_build_manual_plan_prompt_bundles_system_prompt_schema_and_directive() -> None:
    prompt = build_manual_plan_prompt()
    assert GEMINI_SYSTEM_PROMPT in prompt
    assert "# STRICT OUTPUT JSON SCHEMA" in prompt
    assert json.dumps(_plan_json_schema(), indent=2) in prompt
    assert (
        "Return ONLY one valid JSON object matching the schema above, "
        "no markdown commentary." in prompt
    )


def test_build_manual_plan_prompt_pins_brief_language_and_scene_count() -> None:
    prompt = build_manual_plan_prompt(
        idea="my creative brief",
        language="en",
        subtitle_language=None,
        style_mode="story",
        aspect_ratio="16:9",
        max_scenes=10,
    )
    assert "Creative brief from the user: my creative brief" in prompt
    assert "Narration language: en." in prompt
    assert "Aspect ratio: 16:9" in prompt
    assert "between 8 and 10 scenes" in prompt


# ---------------------------------------------------------------------------
# CLI: plan-prompt command
# ---------------------------------------------------------------------------


def test_cli_plan_prompt_prints_plain_prompt_by_default() -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(
        cli.app, ["plan-prompt", "--lang", "en", "--style", "story", "--aspect", "16:9"]
    )
    assert result.exit_code == 0, result.output
    assert "# STRICT OUTPUT JSON SCHEMA" in result.output
    assert "Return ONLY one valid JSON object" in result.output


def test_cli_plan_prompt_saves_to_out_file(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    out = tmp_path / "prompt.txt"
    result = CliRunner().invoke(cli.app, ["plan-prompt", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "# STRICT OUTPUT JSON SCHEMA" in content
    assert GEMINI_SYSTEM_PROMPT in content


# ---------------------------------------------------------------------------
# CLI: from-video --plan-json (BYO route, no Gemini key, no idea)
# ---------------------------------------------------------------------------


def _wire_cli_plan_json(
    monkeypatch: pytest.MonkeyPatch,
    projects: Path,
    plan: GeminiVideoPlan,
) -> dict[str, Any]:
    """Wire cli.from-video for the BYO route: NO Gemini key, plan loaded from file."""
    captured: dict[str, Any] = {"plan_calls": [], "fetch": [], "extract": []}
    segments = _planned_segments(plan)
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key=""),
    )

    def fake_plan(source: str, **kwargs: Any) -> GeminiVideoPlan:
        captured["plan_calls"].append((source, kwargs))
        return plan

    def fake_fetch(project_dir: Path, source: str, *, start=None, end=None) -> Path:
        captured["fetch"].append((project_dir, source, start, end))
        return project_dir / "00_source" / "source.mp4"

    def fake_extract(project_dir: Path, scenes: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured["extract"].append((project_dir, len(scenes), kwargs))
        return segments

    monkeypatch.setattr(cli, "plan_from_video_gemini", fake_plan)
    monkeypatch.setattr(cli, "fetch_source_video", fake_fetch)
    monkeypatch.setattr(cli, "extract_planned_segments", fake_extract)
    return captured


def test_cli_from_video_plan_json_skips_gemini_and_idea(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan_dict()), encoding="utf-8")
    captured = _wire_cli_plan_json(monkeypatch, projects, plan)
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "https://youtu.be/abc", "--plan-json", str(plan_file)],
    )
    assert result.exit_code == 0, result.output
    # No GEMINI_API_KEY and no --idea, yet the plan loaded from the file.
    assert captured["plan_calls"] == []  # plan_from_video_gemini never ran
    assert captured["fetch"], "the planned section must still be fetched"
    assert captured["extract"], "the planned segments must still be cut"
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["project_id"] == "gon_vs_pitou"
    # Actor-First default: the plan-json route stamps v2v_mode=False too.
    assert manifest["v2v_mode"] is False


def test_cli_from_video_plan_json_invalid_file_exits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{ not json", encoding="utf-8")
    _wire_cli_plan_json(monkeypatch, projects, _plan())
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "https://youtu.be/abc", "--plan-json", str(bad_file)],
    )
    assert result.exit_code == 1
    assert "--plan-json failed" in result.output


# ---------------------------------------------------------------------------
# MCP: create_from_video(plan_json=...) (BYO route)
# ---------------------------------------------------------------------------


def _wire_mcp_plan_json(
    monkeypatch: pytest.MonkeyPatch,
    projects: Path,
    plan: GeminiVideoPlan,
) -> dict[str, Any]:
    """Wire mcp_server.create_from_video for the BYO route: NO Gemini key."""
    captured: dict[str, Any] = {"plan_calls": [], "fetch": [], "extract": []}
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key=""),
    )

    def fake_plan(source: str, **kwargs: Any) -> GeminiVideoPlan:
        captured["plan_calls"].append((source, kwargs))
        return plan

    def fake_fetch(project_dir: Path, source: str, *, start=None, end=None) -> Path:
        captured["fetch"].append((project_dir, source, start, end))
        return project_dir / "00_source" / "source.mp4"

    def fake_extract(project_dir: Path, scenes: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured["extract"].append((project_dir, len(scenes), kwargs))
        return _planned_segments(plan)

    monkeypatch.setattr(mcp_server, "plan_from_video_gemini", fake_plan)
    monkeypatch.setattr(mcp_server, "fetch_source_video", fake_fetch)
    monkeypatch.setattr(mcp_server, "extract_planned_segments", fake_extract)
    return captured


def test_mcp_create_from_video_plan_json_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_mcp_plan_json(monkeypatch, projects, plan)
    result = mcp_server.create_from_video(
        "https://youtu.be/abc",
        plan_json=json.dumps(_plan_dict()),
    )
    assert result["director"] == "plan_json"
    assert result["project_id"] == "gon_vs_pitou"
    # Actor-First default: the plan-json route stamps v2v_mode=False too.
    assert result["v2v_mode"] is False
    assert result["scene_count"] == 8
    assert captured["plan_calls"] == []  # Gemini never ran
    assert captured["fetch"]
    assert captured["extract"]


def test_mcp_create_from_video_plan_json_from_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_mcp_plan_json(monkeypatch, projects, plan)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(_plan_dict()), encoding="utf-8")
    result = mcp_server.create_from_video(
        "https://youtu.be/abc",
        plan_json=str(plan_file),
    )
    assert result["director"] == "plan_json"
    assert result["project_id"] == "gon_vs_pitou"
    assert captured["plan_calls"] == []


# ---------------------------------------------------------------------------
# Blockbuster sync: new plan fields, manifest stamping, Developer-API schema
# ---------------------------------------------------------------------------


def _blockbuster_scene_payload(index: int) -> dict[str, Any]:
    """A scene payload carrying EVERY new blockbuster field."""
    payload = _scene_payload(index)
    payload["clip_route"] = "ref2va"
    payload["chain_last_frame"] = True
    if index > 1:
        payload["continue_from_scene"] = 1  # valid backward ref
    payload["trim_start_sec"] = 0.25
    payload["trim_end_sec"] = 0.5
    payload["impact_timestamps_sec"] = [1.2, 2.4]
    payload["music_volume"] = 1.5
    return payload


def test_legacy_plan_blockbuster_fields_default_safely() -> None:
    """100% backward compatibility: a plan JSON written BEFORE the blockbuster
    sync (zero new keys, old `_plan_dict` shape) still validates, and every
    new field lands on its safe historical default — both on the plan contract
    and on the stamped manifest."""
    plan = _plan()  # _plan_dict carries NONE of the new fields
    # Plan-level defaults.
    assert plan.grade_preset == "none"
    assert plan.music_start_sec == 0.0
    assert plan.character_states == []
    assert plan.location_phases == []
    # Scene-level defaults.
    for scene in plan.scenes:
        assert scene.clip_route == "auto"
        assert scene.chain_last_frame is False
        assert scene.trim_start_sec == 0.0
        assert scene.trim_end_sec == 0.0
        assert scene.impact_timestamps_sec == []
        assert scene.music_volume is None
    # The stamped manifest keeps the historical behavior bit-identical.
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_vs_pitou_final",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.grade_preset == "none"
    assert manifest.music_start_sec == 0.0
    assert manifest.character_states == {}
    assert manifest.location_phases == {}
    for scene in manifest.scenes:
        assert scene.clip_route == "auto"
        assert scene.chain_last_frame is False
        assert scene.trim_start_sec == 0.0
        assert scene.trim_end_sec == 0.0
        assert scene.impact_timestamps_sec == []
        assert scene.music_volume is None


def test_blockbuster_plan_stamps_all_new_fields() -> None:
    """A plan WITH the new fields stamps every one of them onto the manifest:
    grade_preset (caller default "none" defers to the plan), music_start_sec,
    slugified character_states/location_phases dicts, and the per-scene
    clip_route / chain_last_frame / trims / impact FX / music_volume."""
    plan = _plan(
        grade_preset="blockbuster_vfx",
        music_start_sec=12.5,
        character_states=[
            {
                "state_id": "Gon Battle Damaged",
                "base_character": "Gon Freecss",
                "prompt": (
                    "battle damage: blood streak on the left cheek, torn "
                    "green vest, exhausted intense eyes"
                ),
            }
        ],
        location_phases=[
            {
                "phase_id": "Ruined Street Night Rain",
                "base_location_id": "ruined_street",
                "prompt": "night, heavy rain, lightning flashes, wet reflective asphalt",
            }
        ],
        scenes=[_blockbuster_scene_payload(i) for i in range(1, 9)],
    )
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_blockbuster",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    # Plan-level fields.
    assert manifest.grade_preset == "blockbuster_vfx"
    assert manifest.music_start_sec == 12.5
    assert manifest.character_states["gon_battle_damaged"].base == "gon_freecss"
    assert manifest.character_states["gon_battle_damaged"].prompt.startswith(
        "battle damage:"
    )
    assert manifest.location_phases["ruined_street_night_rain"].base == "ruined_street"
    assert manifest.location_phases["ruined_street_night_rain"].prompt.startswith(
        "night, heavy rain"
    )
    # Per-scene fields: scene 1 has NO backward ref -> chain_last_frame False;
    # scenes 2+ carry continue_from_scene=1 -> chain stays True.
    first, second = manifest.scenes[0], manifest.scenes[1]
    assert first.chain_last_frame is False
    assert first.continue_from_scene is None
    assert second.chain_last_frame is True
    assert second.continue_from_scene == 1
    for scene in manifest.scenes:
        assert scene.clip_route == "ref2va"
        assert scene.trim_start_sec == 0.25
        assert scene.trim_end_sec == 0.5
        assert scene.impact_timestamps_sec == [1.2, 2.4]
        assert scene.music_volume == 1.5


def test_chain_last_frame_sanitized_without_backward_continue() -> None:
    """chain_last_frame is only meaningful WITH a backward continuation ref:
    missing / explicit-None / self / forward references all sanitize to False,
    a valid backward ref keeps it True."""
    scenes: list[dict[str, Any]] = []
    for index in range(1, 9):
        payload = _scene_payload(index)
        payload["chain_last_frame"] = True
        if index == 2:
            payload["continue_from_scene"] = None  # explicit None
        elif index == 3:
            payload["continue_from_scene"] = 3  # self reference
        elif index == 4:
            payload["continue_from_scene"] = 5  # forward reference
        elif index == 5:
            payload["continue_from_scene"] = 4  # valid backward ref
        scenes.append(payload)
    plan = _plan(scenes=scenes)
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="chain_sanitize",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.scenes[0].chain_last_frame is False  # no ref at all
    assert manifest.scenes[1].chain_last_frame is False  # explicit None
    assert manifest.scenes[2].chain_last_frame is False  # self
    assert manifest.scenes[3].chain_last_frame is False  # forward
    assert manifest.scenes[4].chain_last_frame is True  # valid backward


def test_plan_json_schema_exposes_new_models_and_fields() -> None:
    """The Developer-API wire schema grows the new models as STRUCTURED
    OBJECTS (never open dicts — Structured Outputs rejects additionalProperties
    on free-form maps) and keeps every sanitizer guarantee intact."""
    schema = _plan_json_schema()
    raw = json.dumps(schema)
    for unsupported in ("additionalProperties", "exclusiveMinimum", "exclusiveMaximum"):
        assert unsupported not in raw
    defs = schema["$defs"]
    assert sorted(defs["GeminiCharacterState"]["properties"]) == [
        "base_character",
        "prompt",
        "state_id",
    ]
    assert sorted(defs["GeminiLocationPhase"]["properties"]) == [
        "base_location_id",
        "phase_id",
        "prompt",
    ]
    assert defs["GeminiCharacterState"]["type"] == "object"
    assert defs["GeminiLocationPhase"]["type"] == "object"
    plan_props = schema["properties"]
    assert {"music_start_sec", "character_states", "location_phases"} <= set(plan_props)
    assert "blockbuster_vfx" in plan_props["grade_preset"]["enum"]
    # character_states / location_phases are arrays of $ref'd objects.
    for field, def_name in (
        ("character_states", "GeminiCharacterState"),
        ("location_phases", "GeminiLocationPhase"),
    ):
        assert plan_props[field]["type"] == "array"
        assert def_name in plan_props[field]["items"]["$ref"]
    scene_props = defs["GeminiPlannedScene"]["properties"]
    assert {
        "clip_route",
        "chain_last_frame",
        "trim_start_sec",
        "trim_end_sec",
        "impact_timestamps_sec",
        "music_volume",
    } <= set(scene_props)
    # The SDK must still accept the enriched schema in Developer API mode.
    from google.genai import _transformers

    class _DeveloperApiClient:
        vertexai = False

    assert _transformers.t_schema(_DeveloperApiClient(), schema) is not None


def test_system_prompt_and_manual_prompt_document_blockbuster_fields() -> None:
    """The system prompt (and the AI Studio manual-plan prompt built from it)
    documents the new fields so Gemini/plan-prompt actually fills them: the
    blockbuster_vfx grade, the canonical power-up eye exception, multi-state
    casting, evolving locations, the beat-drop and the impact FX."""
    for token in (
        "blockbuster_vfx",
        "CANONICAL POWER-UP EXCEPTION",
        "character_states",
        "location_phases",
        "music_start_sec",
        "impact_timestamps_sec",
        "chain_last_frame",
    ):
        assert token in GEMINI_SYSTEM_PROMPT, token
    manual = build_manual_plan_prompt(idea="gon vs pitou final clash")
    for token in ("blockbuster_vfx", "character_states", "location_phases"):
        assert token in manual, token


# ---------------------------------------------------------------------------
# S1 — dialogue_engine="h3_native" on the Gemini plan route
# ---------------------------------------------------------------------------


def test_extract_planned_segments_h3_native_max_seg_sec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """dialogue_engine='h3_native' raises the planned-window trim to the H3
    native 15 s block ceiling: an 8 s planned window survives untouched,
    while the default Wan VACE route still trims it to the 5 s cap."""
    wired = _wire_extract(monkeypatch, tmp_path, duration=60.0)
    scenes = _extract_scenes([(20.0, 28.0)])
    # Default (Wan VACE): the 8 s window trims to the 5 s cap.
    v2v.extract_planned_segments(wired["project_dir"], scenes)
    assert wired["calls"]["segments"] == [(20.0, 5.0, "9:16")]
    wired["calls"]["segments"].clear()
    # h3_native: the same window survives under the 15 s H3 ceiling.
    v2v.extract_planned_segments(
        wired["project_dir"], scenes, max_seg_sec=comfy.H3_MAX_CLIP_SEC
    )
    assert wired["calls"]["segments"] == [(20.0, 8.0, "9:16")]


def test_plan_to_manifest_h3_native_route_stamps_manifest() -> None:
    """The h3_native plan route stamps the manifest-level engine, drops each
    scene's Wan VACE source clip (the H3 native pass synthesizes audio in
    video), keeps the frame references and defaults character scenes on the
    auto route to ref2va (direct portrait animation)."""
    plan = _plan()
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_vs_pitou",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
        dialogue_engine="h3_native",
    )
    assert manifest.dialogue_engine == "h3_native"
    # Scene 1 carries character_refs on the plan's auto route -> ref2va.
    assert manifest.scenes[0].clip_route == "ref2va"
    # Scene 2 has no character refs -> the auto route is untouched.
    assert manifest.scenes[1].clip_route == "auto"
    for scene in manifest.scenes:
        assert scene.source_clip_path is None
        assert scene.source_frame_path is not None


def test_plan_to_manifest_h3_native_carries_h3_script() -> None:
    """The plan's per-scene H3-Context-IR script rides through verbatim;
    scenes without one keep the empty Scene default (automatic prompt)."""
    plan_dict = _plan_dict()
    script = "subject_definitions: ...\n<d>[00:01] The king returns.</d>"
    plan_dict["scenes"][0]["h3_script"] = script
    plan = GeminiVideoPlan.model_validate(plan_dict)
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_vs_pitou",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
        dialogue_engine="h3_native",
    )
    assert manifest.scenes[0].h3_script == script
    assert manifest.scenes[1].h3_script == ""


def test_plan_to_manifest_tts_route_keeps_vace_clips() -> None:
    """The historical tts route is untouched: source clips survive and the
    auto clip_route stays auto even with character refs."""
    plan = _plan()
    manifest = plan_to_manifest(
        plan,
        _planned_segments(plan),
        project_slug="gon_vs_pitou",
        language="ja",
        aspect_ratio="9:16",
        style_mode="trailer",
        subtitle_language="es",
        source_video_path="00_source/source.mp4",
    )
    assert manifest.dialogue_engine == "tts"
    assert manifest.scenes[0].source_clip_path == "00_source/seg_01.mp4"
    assert manifest.scenes[0].clip_route == "auto"


def test_cli_from_video_dialogue_engine_h3_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI parity: --dialogue-engine h3_native widens the planned segments to
    the H3 ceiling and the stamped manifest carries the native engine."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(
        cli.app,
        ["from-video", "https://youtu.be/abc", "--dialogue-engine", "h3_native"],
    )
    assert result.exit_code == 0, result.output
    assert captured["extract"][0][2]["max_seg_sec"] == comfy.H3_MAX_CLIP_SEC
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["dialogue_engine"] == "h3_native"
    assert manifest["scenes"][0]["clip_route"] == "ref2va"
    assert manifest["scenes"][0]["source_clip_path"] is None
    assert manifest["scenes"][0]["source_frame_path"] is not None


def test_cli_from_video_default_dialogue_engine_keeps_wan_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default tts route never passes max_seg_sec: the Wan VACE 5 s
    planned-window trim stays bit-identical."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_cli_gemini(monkeypatch, projects, plan)
    result = CliRunner().invoke(cli.app, ["from-video", "https://youtu.be/abc"])
    assert result.exit_code == 0, result.output
    assert "max_seg_sec" not in captured["extract"][0][2]
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["dialogue_engine"] == "tts"
    assert manifest["scenes"][0]["source_clip_path"] == "00_source/seg_01.mp4"


def test_cli_from_video_h3_native_local_route_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local Director route cannot do h3_native: the CLI warns and keeps
    rendering with the tts engine instead of failing silently."""
    from typer.testing import CliRunner

    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        cli,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        cli,
        "plan_from_video_gemini",
        lambda *args, **kwargs: pytest.fail("Gemini must not run with --local-director"),
    )
    monkeypatch.setattr(
        cli,
        "fetch_source_video",
        lambda project_dir, source, *, start=None, end=None: project_dir
        / "00_source"
        / "source.mp4",
    )
    monkeypatch.setattr(
        cli, "segment_source_video", lambda project_dir, **kwargs: _planned_segments(_plan())[:4]
    )
    monkeypatch.setattr(
        cli, "generate_v2v_manifest", lambda *args, **kwargs: _manifest_stub()
    )
    result = CliRunner().invoke(
        cli.app,
        [
            "from-video",
            "/videos/source.mp4",
            "--idea",
            "Pain returns",
            "--local-director",
            "--dialogue-engine",
            "h3_native",
        ],
    )
    assert result.exit_code == 0, result.output
    # Rich wraps console output: assert on single-line fragments only.
    assert "h3_native needs the Gemini plan" in result.output
    assert "'tts' engine" in result.output


def test_mcp_create_from_video_dialogue_engine_h3_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MCP parity with the CLI: dialogue_engine='h3_native' widens the
    planned segments and stamps the native engine on the manifest."""
    projects = tmp_path / "projects"
    projects.mkdir()
    plan = _plan()
    captured = _wire_mcp_gemini(monkeypatch, projects, plan)
    result = mcp_server.create_from_video(
        "https://youtu.be/abc", dialogue_engine="h3_native"
    )
    assert result["director"] == "gemini"
    assert captured["extract"][0][2]["max_seg_sec"] == comfy.H3_MAX_CLIP_SEC
    manifest = json.loads(
        (projects / "gon_vs_pitou" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["dialogue_engine"] == "h3_native"
    assert manifest["scenes"][0]["clip_route"] == "ref2va"
    assert manifest["scenes"][0]["source_clip_path"] is None


def test_mcp_create_from_video_h3_native_local_route_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local Director route has no h3_native path: it raises instead of
    silently dropping the engine (unlike the CLI, which only warns)."""
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    monkeypatch.setattr(
        mcp_server,
        "plan_from_video_gemini",
        lambda *args, **kwargs: pytest.fail("Gemini must not run with use_gemini=False"),
    )
    with pytest.raises(ValueError, match="h3_native"):
        mcp_server.create_from_video(
            "/videos/source.mp4", "Pain returns", use_gemini=False, dialogue_engine="h3_native"
        )


def test_mcp_create_from_video_invalid_dialogue_engine_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    projects.mkdir()
    monkeypatch.setattr(
        mcp_server,
        "get_settings",
        lambda: make_settings(projects_dir=projects, gemini_api_key="k"),
    )
    with pytest.raises(ValueError, match="dialogue_engine must be one of"):
        mcp_server.create_from_video("https://youtu.be/abc", dialogue_engine="bogus")