"""Director agent: turns a raw idea into a validated ProjectManifest via a local LLM."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from openai import OpenAI
from pydantic import ValidationError

from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings, get_settings
from studio.linter import lint_manifest
from studio.prompts import (
    DIRECTOR_SYSTEM_PROMPT,
    H3_MULTISHOT_RULES,
    H3_TRAILER_AESTHETIC_NOTE,
    TRAILER_STYLE_RULES,
    V2V_AURA_EYE_RULES,
)
from studio.schemas import ProjectManifest, Scene
from studio.styles import load_style_bible, style_bible_prompt_block

#: Maximum LLM attempts: the first generation plus up to 2 self-correction retries.
MAX_ATTEMPTS = 3


def _format_lint_errors(manifest: ProjectManifest) -> str:
    """Anti-hallucination lint errors as one correction message.

    Returns the ``error``-severity findings joined as a bullet list, or an
    empty string when the manifest is lint-clean. The Director correction
    loops feed this back to the LLM exactly like a Pydantic
    ``ValidationError``: a manifest with a profile contradiction, an I2V
    poison or an off-canon attack is never persisted. Warnings do not block
    (they are pacing/stylistic guidance, not guaranteed visual defects).
    """
    errors = [
        issue.message
        for issue in lint_manifest(manifest)
        if issue.severity == "error"
    ]
    return "\n".join(f"- {message}" for message in errors)


#: ``picture 2``/``picture 3`` mentions inside single-reference scenes
#: (adult_gon_vs_meruem v3 audit): the classic Qwen Edit route uploads
#: exactly ONE portrait (picture 1 = character_refs[0]), so a higher slot
#: reference points at nothing. Remapped deterministically instead of
#: burning a self-correction round on it.
_LOCAL_PICTURE_REMAP_RE = re.compile(r"\bpicture\s+[23]\b", re.IGNORECASE)

#: The three prompt surfaces a local picture reference can live in.
_LOCAL_PICTURE_FIELDS = ("image_prompt", "motion_prompt", "end_image_prompt")


def _normalize_local_picture_refs(manifest: ProjectManifest) -> None:
    """Deterministic pre-lint repair of out-of-range local picture refs.

    A single-reference scene that writes ``picture 2``/``picture 3`` (the
    audit trailer did it in every two-character prompt) is remapped to
    ``picture 1`` IN PLACE before the anti-hallucination contract judges the
    text — the LLM self-correction loop then only has to catch what text
    repair cannot fix. v2v manifests are untouched: there the source frame
    occupies picture 1 and the cast portraits legitimately ride picture 2/3.
    """
    if manifest.v2v_mode:
        return
    for scene in manifest.scenes:
        if len(scene.character_refs) != 1:
            continue
        for field in _LOCAL_PICTURE_FIELDS:
            text = getattr(scene, field)
            repaired = _LOCAL_PICTURE_REMAP_RE.sub("picture 1", text)
            if repaired != text:
                setattr(scene, field, repaired)


_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?\s*>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)

PROJECT_SUBDIRECTORIES = (
    "00_music",
    "01_images",
    "02_clips",
    "03_audio",
    "04_subtitles",
    "05_output",
)


class DirectorError(RuntimeError):
    """Raised when the Director cannot produce a valid manifest."""


def _extract_json(raw: str) -> str:
    """Extract the JSON object from raw LLM output.

    Strips ``<think>``/``<thinking>`` reasoning blocks and markdown code fences,
    then falls back to the outermost ``{...}`` braces.
    """
    text = _THINK_BLOCK_RE.sub("", raw).strip()
    fenced = _FENCED_BLOCK_RE.findall(text)
    if fenced:
        text = fenced[-1].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return text.strip()


def _subtitle_language_line(language: str, subtitle_language: str | None) -> str | None:
    """Audience-language directive for 'ja' reels with an explicit subtitle language."""
    if language != "ja" or not subtitle_language:
        return None
    target = "SPANISH (neutral Latin-American reel register)" if subtitle_language == "es" else "ENGLISH"
    return (
        f"Subtitle language: {subtitle_language}. Every audience-facing field must be "
        f"written in natural {target} — never Japanese, never kanji: subtitle_text "
        "(the punchy translation of each Japanese narration line), hook_text_overlay, "
        f"caption, cta_comment_question and hashtags. Set \"subtitle_language\": "
        f"\"{subtitle_language}\" in the JSON. Japanese appears ONLY inside "
        "narration_text (natural Japanese; the pipeline phoneticizes it for "
        "TTS)."
    )


def _aspect_line(aspect_ratio: str) -> str | None:
    if aspect_ratio != "16:9":
        return None
    return (
        "Aspect ratio: 16:9 widescreen. Set \"aspect_ratio\": \"16:9\" in the JSON "
        "and every image_prompt must request \"widescreen 16:9 anamorphic cinema\" "
        "framing instead of vertical 9:16 framing."
    )


def _trailer_line(style_mode: str) -> str | None:
    if style_mode != "trailer":
        return None
    return (
        "Style mode: trailer. Set \"style_mode\": \"trailer\" in the JSON and follow "
        "the TRAILER STYLE MODE rules: gritty 35mm Seedance-style action trailer, "
        "50-70% pure-action scenes with empty narration_text and concrete MMAudio "
        "sfx_cue, only 2-5 iconic voice-over phrases."
    )


def _h3_native_line(duration: int) -> str:
    """Total pacing override for h3_native reels (the trailer contradiction fix).

    The trailer micro-shot rules (24-32 cuts of 1.0-2.8 s) and the native
    multi-shot blocks contradict each other; the Qwen4 trailer run saved 14
    micro-scenes because of it. In h3_native mode this line is the single
    pacing authority the Director obeys: a duration-scaled budget of 2-8
    native blocks (~11-12 s ideal each; targets >= 60 s must sum STRICTLY
    above 60 s), every scene carrying its own 6-section ``h3_script``, and
    the cast listed in the exact order the scene ``character_refs`` will
    use (the ``reversed_character_refs`` lint rule burned three attempts on
    that run).

    The BLOCKBUSTER NATIVE VFX tail unlocks the anime-blockbuster aesthetic
    the H3_MULTISHOT_RULES subsection defines: controlled energy eyes,
    diegetic combat vocalizations (no mouth-sealed demands on pure-action
    shots), interactive VFX lighting bounce, kinetic camera physics, and the
    multi-state casting / evolving-plate / chained-FL2VA optional fields.
    """
    # Dynamic block budget: an ideal native block runs ~11-12 s, clamped to
    # the linter's [2, _H3_NATIVE_MAX_SCENES] scene window. The old fixed
    # "3 blocks (2 to 4 maximum)" head shipped short reels for long targets
    # (a 65 s reel needs ~6 blocks); the beat band brackets the ideal so
    # the min..max block window can always realize the target total.
    target_blocks = max(2, min(8, math.ceil(duration / 12.0)))
    min_blocks = max(2, target_blocks - 1)
    max_blocks = min(8, target_blocks + 1)
    beat_lo = math.floor(duration / max_blocks)
    beat_hi = math.ceil(duration / min_blocks)
    pacing = (
        f"generate {target_blocks} native multi-shot blocks "
        f"({min_blocks} to {max_blocks}), each ONE continuous beat of "
        f"{beat_lo:.1f}-{beat_hi:.1f} s, summing to about {duration} seconds"
    )
    if duration >= 60:
        # TikTok only monetizes reels longer than 60 s (the same rule the
        # v2v director enforces): a >=60 s target must land strictly above.
        pacing += " (STRICTLY >= 61 s when Target duration >= 60 s)"
    return (
        "Dialogue engine: h3_native — TOTAL PACING OVERRIDE: "
        f"{pacing}; NEVER write 10-32 short tts-style micro-scenes "
        "of 1.5-2.8 s. Fill 'h3_script' in EVERY scene with the official "
        "6-section H3-Context-IR script: 'subject_definitions:', 'summary:', "
        "'retention_analysis:', 'detailed_description:' with 3-4 shots "
        "opening with '[Shot N] At MM:SS.mmm,' and any dialogue wrapped in "
        "'<d>[Language] ...</d>' tags, 'overall_soundscape:' and "
        "'non_diegetic_music: N/A'. List 'characters' in the EXACT "
        "[fighter_left, fighter_right] order you use in 'character_refs' "
        "(picture 1 = screen LEFT fighter, picture 2 = screen RIGHT) so no "
        "scene trips the reversed_character_refs order rule. HARD SHOT RULES "
        "(RTX-5090 validated): every [Shot] carrying a <d> tag needs >= 3.5 s "
        "(3.5-4.5 s ideal, close-up/static action only) or H3 hands the "
        "lip-sync to the WRONG character; a sprint run stays <= 1.8 s or ends "
        "at contact; rare kanji inside <d>[Japanese] must be written phonetic "
        "hiragana (下等な -> かとうな; proven kanji stay); locations and "
        "image_prompt carry ZERO negated nouns (describe only what exists); "
        "climax energy clashes preserve the ORIGINAL skin color; one master "
        "location_id per continuous fight. BLOCKBUSTER NATIVE VFX: power-up "
        "shots keep natural human-sized eyes with intense bioluminescent "
        "irises casting subtle light onto the eyelids and cheekbones (never "
        "doll eyes, never beams from the pupils); pure-action combat shots "
        "carry physical vocalizations (grunts, growls, pants, roars) written "
        "into 'detailed_description' and 'overall_soundscape' with NO 'mouth "
        "strictly closed' demand, and <d> tags stay reserved for 1-3 iconic "
        "short lines in clean close-ups of >= 3.5 s; every energy blast must "
        "light its environment (vivid purple rim light reflecting across wet "
        "stone and cheekbones); camera moves use kinetic physics (high-speed "
        "whip-pan, low-altitude FPV dive tracking, micro-recoil impact "
        "shake, orbital snap-zoom). You may also declare 'character_states' "
        "(battle-damaged/armor variants of a cast portrait) and "
        "'location_phases' (night/rain/post-battle plate variants), "
        "referencing their slugs in 'character_refs'/'location_id' exactly "
        "like base slugs; a no-cut continuation sets clip_route 'fl2va' + "
        "chain_last_frame true with continue_from_scene pointing at the "
        "previous scene."
    )


def _build_user_prompt(
    idea: str,
    language: str,
    duration: int,
    slug: str | None,
    style_mode: str = "story",
    aspect_ratio: str = "9:16",
    subtitle_language: str | None = None,
    style_bible: str | None = None,
    dialogue_engine: str = "tts",
    reference_hints: dict[str, str] | None = None,
) -> str:
    lines = [
        f"IDEA: {idea}",
        f"Reel language: {language} (narration, caption, hook and CTA in this language).",
        f"Target duration: about {duration} seconds (scene durations must sum to 15-95 seconds).",
    ]
    if dialogue_engine == "h3_native":
        # The trailer line asks for MMAudio foley and 50-70% mute scenes,
        # both foreign to the native A/V pipeline: the multi-shot override
        # replaces it entirely.
        pacing_line: str | None = _h3_native_line(duration)
    else:
        pacing_line = _trailer_line(style_mode)
    for extra in (_aspect_line(aspect_ratio), pacing_line, _subtitle_language_line(language, subtitle_language)):
        if extra:
            lines.append(extra)
    bible_block = style_bible_prompt_block(style_bible)
    if bible_block:
        lines.append(bible_block)
    # VLM-observed reference ground truth (studio new --refs-dir): the local
    # VLM described the actual casting reference images, so the Director never
    # casts from anime-wiki memory and contradicts the real traits.
    hint_lines = [
        f"- {key}: {hint.strip()}"
        for key, hint in (reference_hints or {}).items()
        if hint.strip()
    ]
    if hint_lines:
        lines.append(
            "CHARACTER VISUAL GROUND TRUTH (observed from actual reference "
            "images — NEVER contradict these traits from anime memory; the "
            "key before each colon is the reference image file name):"
        )
        lines.extend(hint_lines)
    if slug:
        lines.append(f"Suggested project_id slug: {slug}")
    lines.append(
        "Write the complete manifest JSON now. Remember: image_prompt and motion_prompt "
        "are always in English, and the reply must contain the JSON object only."
    )
    return "\n".join(lines)


def _sampling_params(thinking: bool) -> dict[str, Any]:
    """Official Qwen4-35B-A3B sampling table, keyed by thinking mode.

    ``thinking=True``: ``temperature=1.0``, ``top_p=0.95``, ``presence_penalty=0.0``,
    ``extra_body={"top_k": 20}``. ``thinking=False``: ``temperature=0.7``,
    ``top_p=0.80``, ``presence_penalty=1.5``, ``extra_body={"top_k": 20,
    "reasoning_effort": "none"}``.
    """
    if thinking:
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "presence_penalty": 0.0,
            "extra_body": {"top_k": 20},
        }
    return {
        "temperature": 0.7,
        "top_p": 0.80,
        "presence_penalty": 1.5,
        "extra_body": {"top_k": 20, "reasoning_effort": "none"},
    }


def _stamp_cinematic_look(
    manifest: ProjectManifest,
    *,
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
) -> ProjectManifest:
    """Apply the user's cinematic-look choices onto a generated manifest.

    ``color_atmosphere`` is ALSO stamped into every scene's ``image_prompt``
    at generation time (the render path never injects it), so the atmosphere
    clause rides the keyframe prompts exactly like the rest of the director's
    creative text. Every default matches the schema default: old callers and
    old manifests are untouched.

    Cinema v7: ``tiktok_frame=True`` forces the manifest to native 16:9 —
    the widescreen-in-vertical format is produced through the 16:9 render
    paths (keyframes 1280x720, clips in the 16:9 routes) and assembly scales
    each scene to 1080x608 onto a 1080x1920 black portrait canvas.
    """
    manifest.grade_preset = grade_preset
    manifest.subtitle_style = subtitle_style
    manifest.show_hook = show_hook
    manifest.letterbox = letterbox
    manifest.tiktok_frame = tiktok_frame
    if tiktok_frame:
        manifest.aspect_ratio = "16:9"
    atmosphere = color_atmosphere.strip()
    manifest.color_atmosphere = atmosphere
    if atmosphere:
        for scene in manifest.scenes:
            if scene.image_prompt.strip():
                scene.image_prompt = (
                    f"{scene.image_prompt.rstrip()} Color atmosphere: {atmosphere}."
                )
    return manifest


def generate_manifest(
    idea: str,
    language: str = "en",
    duration: int = 30,
    slug: str | None = None,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
    thinking: bool | None = None,
    style_mode: str = "story",
    aspect_ratio: str = "9:16",
    subtitle_language: str | None = None,
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
    style_bible: str | None = None,
    dialogue_engine: str = "tts",
    reference_hints: dict[str, str] | None = None,
) -> ProjectManifest:
    """Generate a validated :class:`ProjectManifest` from a raw idea.

    ``thinking`` selects the official Qwen4 sampling table; when ``None`` it is
    resolved from ``settings.llm_thinking``. JSON-correction retries always run
    with thinking disabled. On validation failure the exact Pydantic error is fed
    back to the model and generation is retried up to 2 times before giving up.

    ``style_mode`` ("story" or "trailer") and ``aspect_ratio`` ("9:16" or
    "16:9") steer the Director: trailer mode appends the Seedance-style action
    trailer rules to the system prompt and asks for a mostly-silent 35mm reel.

    ``subtitle_language`` (Bloque 7) selects the subtitle language for "ja"
    reels ("en" or "es"); the Director writes all audience-facing text in that
    language while narration stays natural Japanese (the pipeline
    phoneticizes it for the TTS).

    The cinematic-look kwargs (``grade_preset``, ``subtitle_style``,
    ``show_hook``, ``letterbox``, ``tiktok_frame``, ``color_atmosphere``) are
    stamped onto the validated manifest AFTER generation — the LLM never
    writes them — and a non-empty ``color_atmosphere`` is appended to every scene's
    ``image_prompt`` here (see :func:`_stamp_cinematic_look`).

    ``style_bible`` (Cinema v5) is a bundled bible name (``dark_anime_35mm``)
    or a markdown file path: its NUMERIC cinematography rules ride the user
    prompt and the bible that produced the reel is stamped onto the manifest.
    An unknown name fails fast with :class:`DirectorError` — never a silent
    fallback to no bible.

    ``dialogue_engine`` ("tts" or "h3_native") selects the audio pipeline:
    h3_native appends the MiniMax H3 multi-shot rules to the system prompt
    and stamps the engine onto the manifest BEFORE validation, so the
    engine-specific scene-count rule (2-3 native multi-shot beats, never
    tts-style 1.5-2.8 s cuts) fires inside the self-correction loop. In
    trailer mode h3_native replaces the full TRAILER_STYLE_RULES (whose
    24-32 micro-shot pacing contradicts the native blocks) with the short
    35mm aesthetic note, and the user prompt carries the multi-shot pacing
    override instead of the MMAudio/mute trailer line.
    """
    try:
        # Fail fast on an unknown bible name/path: the prompt builders load
        # the RAW value again internally, so the loaded content is not kept.
        load_style_bible(style_bible)
    except ValueError as exc:
        raise DirectorError(str(exc)) from exc
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    if thinking is None:
        thinking = settings.llm_thinking
    system_prompt = DIRECTOR_SYSTEM_PROMPT
    if style_mode == "trailer":
        if dialogue_engine == "h3_native":
            # The full TRAILER_STYLE_RULES demand 24-32 micro-shots of
            # 1.0-2.8 s, the 80/20 rule and MMAudio foley — every one of
            # them contradicts the native multi-shot blocks, so an h3_native
            # trailer only carries the short 35mm aesthetic note.
            system_prompt = system_prompt + "\n" + H3_TRAILER_AESTHETIC_NOTE
        else:
            system_prompt = system_prompt + "\n" + TRAILER_STYLE_RULES
    if dialogue_engine == "h3_native":
        system_prompt = system_prompt + "\n" + H3_MULTISHOT_RULES
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _build_user_prompt(
                idea,
                language,
                duration,
                slug,
                style_mode,
                aspect_ratio,
                subtitle_language,
                style_bible=style_bible,
                dialogue_engine=dialogue_engine,
                reference_hints=reference_hints,
            ),
        },
    ]

    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        params = _sampling_params(thinking if attempt == 0 else False)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            **params,
        )
        raw = response.choices[0].message.content or ""
        try:
            payload = json.loads(_extract_json(raw))
            if isinstance(payload, dict):
                # Mechanical stamps: dialogue_engine, style_mode and
                # aspect_ratio are pipeline settings, not something the LLM
                # writes (the model used to drop style_mode/aspect_ratio from
                # its JSON). Stamping them BEFORE validation lets the
                # engine-specific scene-count rule (2-3 native multi-shot
                # beats for h3_native, >= 4 for tts) fire inside the
                # self-correction loop instead of after it, and the
                # aspect_ratio-dependent render rules fire with the real
                # ratio (tiktok_frame forces native 16:9, matching
                # _stamp_cinematic_look post-validation).
                payload["dialogue_engine"] = dialogue_engine
                payload["style_mode"] = style_mode
                payload["aspect_ratio"] = "16:9" if tiktok_frame else aspect_ratio
            manifest = ProjectManifest.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed validation with this exact error:\n"
                        f"{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
            continue
        # Anti-hallucination contract: schema-valid JSON can still contradict
        # the cast profiles, the I2V motion rules or the reel's combat_rules.
        # Those errors feed the self-correction loop exactly like a Pydantic
        # ValidationError, so a hallucinating manifest is never persisted.
        # Deterministic text repair runs FIRST: single-reference scenes that
        # write "picture 2/3" get the mention remapped to picture 1 (the only
        # slot the classic route uploads) before the contract judges the text.
        _normalize_local_picture_refs(manifest)
        lint_errors = _format_lint_errors(manifest)
        if lint_errors:
            last_error = lint_errors
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON passed schema validation but violates the "
                        "anti-hallucination contract with these exact errors:\n"
                        f"{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
            continue
        _stamp_cinematic_look(
            manifest,
            grade_preset=grade_preset,
            subtitle_style=subtitle_style,
            show_hook=show_hook,
            letterbox=letterbox,
            tiktok_frame=tiktok_frame,
            color_atmosphere=color_atmosphere,
        )
        manifest.style_bible = style_bible
        return manifest

    raise DirectorError(
        f"The Director failed after {MAX_ATTEMPTS} attempts. Last error:\n{last_error}"
    )


# ---------------------------------------------------------------------------
# Bloque 7: video-to-video Director (source segments -> v2v_mode manifest)
# ---------------------------------------------------------------------------


def _build_v2v_user_prompt(
    idea: str,
    segments: list[dict[str, Any]],
    language: str,
    slug: str | None,
    style_mode: str,
    aspect_ratio: str,
    subtitle_language: str | None,
    script: str | None = None,
    style_bible: str | None = None,
) -> str:
    """Director prompt for the v2v route: one scene per source segment."""
    lines = [
        f"IDEA: {idea}",
        (
            "This episode is adapted from an existing source video. The video was "
            "cut into these segments (in order); each segment becomes exactly ONE "
            "scene of the reel:"
        ),
    ]
    for segment in segments:
        hint = segment.get("transcript_hint") or "(no speech detected)"
        lines.append(
            f"- segment {segment['index']}: {segment['duration_sec']:.2f}s — "
            f"original audio transcript: \"{hint}\""
        )
        visual_hint = (segment.get("visual_hint") or "").strip()
        if visual_hint:
            lines.append(f"  visual_hint (observed from the frame): \"{visual_hint}\"")
    if any((segment.get("visual_hint") or "").strip() for segment in segments):
        # Bloque 8: the VLM observations outrank any anime-wiki memory.
        lines.append(
            "The `visual_hint` is ground truth observed directly from the actual "
            "frame pixels. NEVER contradict it from anime wiki memory: if "
            "`visual_hint` says a character is a child, keep them a child; if it "
            "says feminine, keep them feminine; if it says a faceless pitch-black "
            "shadow silhouette with glowing white eyes and NO visible human face, "
            "write `image_prompt` as a faceless shadow specter with NO human "
            "facial features."
        )
        # Real glowing eyes, zero cartoon doll eyes, zero invented faces.
        lines.append(V2V_AURA_EYE_RULES)
    if script is not None:
        script_lines = [line.strip() for line in script.splitlines() if line.strip()]
        if script_lines:
            numbered = "; ".join(
                f'[{index}] "{line}"' for index, line in enumerate(script_lines, start=1)
            )
            lines.append(
                "SCRIPT LOCK — the user supplied the EXACT narration script "
                f"for this reel: {numbered}. Use EXCLUSIVELY these lines — "
                "never invent, replace, translate or extend the script, and "
                "NEVER take dialogue from the whisper transcript hints (they "
                "are reference context only). Distribute the lines IN "
                "CHRONOLOGICAL ORDER across the scenes where they land "
                'dramatically best: each line enters ONE scene verbatim, and '
                'scenes without a line get narration_text: "".'
            )
            if language == "ja":
                if subtitle_language:
                    lines.append(
                        "For language ja with a user-supplied script: copy "
                        "each user line VERBATIM into the scene's "
                        "subtitle_text, and write its dramatic equivalent "
                        "in NATURAL Japanese (kanji + kana) into "
                        "narration_text — the pipeline phoneticizes it for "
                        "the TTS."
                    )
                else:
                    lines.append(
                        "For language ja, write every script line in "
                        "NATURAL Japanese (kanji + kana), keeping the exact "
                        "wording, order and intent of each line — the "
                        "pipeline phoneticizes narration_text for the TTS."
                    )
    lines += [
        (
            f"You MUST write exactly {len(segments)} scenes, in the same order, with "
            "scene_id 1..N matching the segments one-to-one. The pipeline stamps every "
            "scene's duration_sec, source_clip_path, source_frame_path and "
            "visual_hint from the segments — do NOT write those fields."
        ),
        f"Reel language: {language} (narration in this language).",
        f"Style mode: {style_mode}. Aspect ratio: {aspect_ratio}.",
        (
            "Each scene covers one short source window (typically 2.5-5.0 s) and "
            "long sources are capped at 14 scenes: keep narration_text to "
            "7-10 words or empty it for pure-action scenes with a descriptive "
            "sfx_cue, and never truncate, merge or renumber the scene list."
        ),
        (
            "KEY-CHARACTER DETECTION (mandatory): identify and include in "
            "'characters' AND 'character_profiles' EVERY named/key character "
            "visible in any visual_hint, even when the idea only briefly "
            "mentions the title or one fight. Use the anime/series context "
            "from the idea to recognize each figure. Example: idea 'Hunter x "
            "Hunter Gon vs Pitou' + a visual_hint of a pale scarred man with "
            "long white hair lying on the ground -> that figure is KITE: "
            "include 'Kite' in 'characters' with his own character_profile "
            "and 'kite' in that scene's 'character_refs'. Missing a visible "
            "key character loses its casting reference for the whole reel."
        ),
        (
            "'characters' and 'character_profiles' are ONLY for named/key "
            "characters (main characters and recognizable secondary characters "
            "such as Kite). NEVER add anonymous extras - nameless guards, "
            "soldiers, civilians, spectators, crowds: give those scenes "
            "'character_refs': [] and describe the extras visually through "
            "the scene's own image_prompt (the visual_hint already states "
            "what is visible)."
        ),
    ]
    for extra in (_trailer_line(style_mode), _subtitle_language_line(language, subtitle_language)):
        if extra:
            lines.append(extra)
    bible_block = style_bible_prompt_block(style_bible)
    if bible_block:
        lines.append(bible_block)
    if slug:
        lines.append(f"Suggested project_id slug: {slug}")
    lines.append(
        "Write the complete manifest JSON now. Remember: image_prompt and motion_prompt "
        "are always in English, motion_prompt must describe how the live-action render "
        "moves over the source segment's exact composition and pose, and the reply must "
        "contain the JSON object only."
    )
    return "\n".join(lines)


def _finalize_v2v_manifest(
    payload: Any,
    segments: list[dict[str, Any]],
    *,
    language: str,
    aspect_ratio: str,
    style_mode: str,
    subtitle_language: str | None,
    source_video_path: str | None,
    style_bible: str | None = None,
) -> ProjectManifest:
    """Stamp the mechanical v2v fields onto the Director's JSON and validate.

    The LLM writes the creative fields; the durations, source paths, ``v2v_mode``
    and ``source_video_path`` are stamped here from the real segment data so the
    manifest can never drift from the cuts on disk.
    """
    if not isinstance(payload, dict):
        raise TypeError("the manifest must be a JSON object")
    scenes_raw = payload.get("scenes")
    if not isinstance(scenes_raw, list):
        raise TypeError("'scenes' must be a list of scene objects")
    if len(scenes_raw) != len(segments):
        raise ValueError(
            f"the source video produced {len(segments)} segments; the manifest must "
            f"have exactly {len(segments)} scenes (one per segment)"
        )
    stamped: list[dict[str, Any]] = []
    for index, (entry, segment) in enumerate(zip(scenes_raw, segments), start=1):
        if not isinstance(entry, dict):
            raise TypeError("each scene must be a JSON object")
        scene = dict(entry)
        scene["scene_id"] = index
        scene["duration_sec"] = float(segment["duration_sec"])
        scene["source_clip_path"] = segment["source_clip_path"]
        scene["source_frame_path"] = segment["source_frame_path"]
        # Bloque 8: visual_hint is mechanical ground truth from the VLM pass —
        # stamped from the segment, overriding anything the LLM may have
        # invented (None when vision was skipped or the hint is blank).
        scene["visual_hint"] = (segment.get("visual_hint") or "").strip() or None
        stamped.append(scene)
    # The schema enforces a 15-95 s total scene duration; per-segment rounding
    # drift is absorbed by the last scene (nudged 1 ms past the boundary so
    # float noise can never leave the total exactly on the failing side) so a
    # legitimate source always validates.
    for _ in range(3):
        total = sum(scene["duration_sec"] for scene in stamped)
        if 15.0 <= total <= 95.0:
            break
        delta = (15.0 - total) if total < 15.0 else (95.0 - total)
        nudge = 0.001 if delta > 0 else -0.001
        stamped[-1]["duration_sec"] = round(stamped[-1]["duration_sec"] + delta + nudge, 3)
    data = dict(payload)
    data["scenes"] = stamped
    data["language"] = language
    data["aspect_ratio"] = aspect_ratio
    data["style_mode"] = style_mode
    data["subtitle_language"] = subtitle_language
    data["style_bible"] = style_bible
    data["v2v_mode"] = True
    # The real cut total is a mechanical field: stamp it so the manifest can
    # never advertise a target the stamped scenes do not add up to.
    data["target_duration_sec"] = round(
        sum(scene["duration_sec"] for scene in stamped), 1
    )
    if source_video_path is not None:
        data["source_video_path"] = source_video_path
    return ProjectManifest.model_validate(data)


def generate_v2v_manifest(
    idea: str,
    segments: list[dict[str, Any]],
    language: str = "ja",
    *,
    slug: str | None = None,
    source_video_path: str | None = None,
    settings: Settings | None = None,
    client: OpenAI | None = None,
    thinking: bool | None = None,
    style_mode: str = "story",
    aspect_ratio: str = "9:16",
    subtitle_language: str | None = None,
    script: str | None = None,
    grade_preset: str = "none",
    subtitle_style: str = "karaoke",
    show_hook: bool = True,
    letterbox: bool = False,
    tiktok_frame: bool = False,
    color_atmosphere: str = "",
    style_bible: str | None = None,
) -> ProjectManifest:
    """Generate a v2v-mode :class:`ProjectManifest` from source-video segments.

    ``segments`` is the ordered list produced by
    :func:`studio.v2v.segment_source_video`; every segment becomes exactly one
    scene whose ``duration_sec``, ``source_clip_path``, ``source_frame_path``
    and ``visual_hint`` (Bloque 8: VLM ground truth observed from the frame)
    are stamped from the segment data (never from the LLM). The Director writes
    the creative fields: ``character_profiles``, per-character ``voice_instruct``,
    ``narration_text`` (natural ja by default; the pipeline phoneticizes it for
    the TTS), ``subtitle_text``,
    ``image_prompt`` and ``motion_prompt``. When ``script`` is given (one line
    per scene), the Director uses ONLY those exact lines for ``narration_text``
    — never inventing dialogue from the whisper transcript hints.
    """
    if not segments:
        raise DirectorError("v2v generation needs at least one source segment")
    total = sum(float(segment["duration_sec"]) for segment in segments)
    # Segment durations are rounded to 3 decimals; with up to 14 segments the
    # accumulated rounding drift (~0.02 s) must not reject a source that sits
    # exactly on the 15-95 s boundary (e.g. a full 95.0 s clip).
    if not 15.0 - 0.05 <= total <= 95.0 + 0.05:
        raise DirectorError(
            f"the source segments sum to {total:.1f}s; a manifest needs 15-95s of "
            "total scene duration — pick a longer source clip or a wider section"
        )
    try:
        load_style_bible(style_bible)
    except ValueError as exc:
        raise DirectorError(str(exc)) from exc
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    if thinking is None:
        thinking = settings.llm_thinking
    system_prompt = DIRECTOR_SYSTEM_PROMPT
    if style_mode == "trailer":
        system_prompt = system_prompt + "\n" + TRAILER_STYLE_RULES
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _build_v2v_user_prompt(
                idea,
                segments,
                language,
                slug,
                style_mode,
                aspect_ratio,
                subtitle_language,
                script,
                style_bible=style_bible,
            ),
        },
    ]

    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        params = _sampling_params(thinking if attempt == 0 else False)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            **params,
        )
        raw = response.choices[0].message.content or ""
        try:
            payload = json.loads(_extract_json(raw))
            manifest = _finalize_v2v_manifest(
                payload,
                segments,
                language=language,
                aspect_ratio=aspect_ratio,
                style_mode=style_mode,
                subtitle_language=subtitle_language,
                source_video_path=source_video_path,
                style_bible=style_bible,
            )
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed validation with this exact error:\n"
                        f"{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
        else:
            # Anti-hallucination contract (mirrors generate_manifest): the
            # v2v route used to return the stamped manifest immediately, so
            # a schema-valid but contract-violating plan (profile
            # contradictions, I2V poison, off-canon attacks) shipped without
            # ever entering the self-correction loop.
            lint_errors = _format_lint_errors(manifest)
            if lint_errors:
                last_error = lint_errors
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON passed schema validation but violates the "
                            "anti-hallucination contract with these exact errors:\n"
                            f"{last_error}\n\n"
                            "Fix every reported problem and reply again with the corrected "
                            "JSON object only."
                        ),
                    }
                )
                continue
            _stamp_cinematic_look(
                manifest,
                grade_preset=grade_preset,
                subtitle_style=subtitle_style,
                show_hook=show_hook,
                letterbox=letterbox,
                tiktok_frame=tiktok_frame,
                color_atmosphere=color_atmosphere,
            )
            return manifest

    raise DirectorError(
        f"The Director failed after {MAX_ATTEMPTS} attempts. Last error:\n{last_error}"
    )


_REVISE_SYSTEM_SUFFIX = """

# REVISION MODE (overrides the OUTPUT FORMAT section above)
You are applying human feedback to an existing episode. Reply with ONE JSON
object only, in this exact shape:
{"scenes": [{"scene_id": <int>, ...only the scene fields that must change...}],
 "character_profiles": {"<profile_key>": "<fully updated profile text>"}}
Revision rules:
- Only scene_id values that already exist in the current episode are valid.
- Include only the fields that change; never restate unchanged fields.
- Every image_prompt and motion_prompt stays in ENGLISH and must obey every
  rule above (anti-burial framing, consistent lighting and time of day,
  intense character and villain presence, accessory coherence).
- "character_profiles" is optional and global: use it only for appearance
  changes that affect a character across all scenes.
"""


def _build_revise_user_prompt(
    manifest: ProjectManifest, feedback: str, scene_ids: list[int] | None
) -> str:
    current = {
        "character_profiles": manifest.character_profiles,
        "scenes": [scene.model_dump(mode="json") for scene in manifest.scenes],
    }
    lines = [
        "CURRENT EPISODE (JSON):\n" + json.dumps(current, indent=2, ensure_ascii=False),
        f"FEEDBACK: {feedback}",
    ]
    # The episode's style bible (when it has one) must ride along: a revision
    # written without it drifts away from the quantitative look contract the
    # original prompts honored (focal lengths, light temperatures, grades).
    try:
        bible_block = style_bible_prompt_block(manifest.style_bible)
    except ValueError as exc:
        raise DirectorError(str(exc)) from exc
    if bible_block:
        lines.append(bible_block)
    if scene_ids is not None:
        lines.append(
            "The human only allowed changes to these scene_id values: "
            f"{scene_ids}. Any other scene_id is invalid."
        )
    lines.append("Reply with the revision JSON object only, per REVISION MODE.")
    return "\n\n".join(lines)


def _parse_revision(
    payload: Any,
    manifest: ProjectManifest,
    scene_ids: list[int] | None,
) -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """Validate the revision JSON into ``(scene patches, profile updates)``.

    Raises ``ValueError``/``TypeError`` for any structural problem so the
    attempt loop can feed the exact error back to the model.
    """
    if not isinstance(payload, dict):
        raise TypeError("the revision must be a JSON object")
    allowed = (
        set(scene_ids)
        if scene_ids is not None
        else {scene.scene_id for scene in manifest.scenes}
    )
    entries = payload.get("scenes")
    if not isinstance(entries, list) or not entries:
        raise ValueError("'scenes' must be a non-empty list of scene revisions")
    known_fields = set(Scene.model_fields) - {"scene_id"}
    patches: dict[int, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("each scene revision must be a JSON object")
        scene_id = entry.get("scene_id")
        if not isinstance(scene_id, int) or isinstance(scene_id, bool):
            raise TypeError("each scene revision needs an integer 'scene_id'")
        if scene_id not in allowed:
            raise ValueError(f"scene {scene_id} does not exist in this episode")
        fields = {key: value for key, value in entry.items() if key != "scene_id"}
        unknown = sorted(set(fields) - known_fields)
        if unknown:
            raise ValueError(f"unknown scene fields: {unknown}")
        if fields:
            patches[scene_id] = fields
    profiles_raw = payload.get("character_profiles", {})
    if not isinstance(profiles_raw, dict):
        raise TypeError("'character_profiles' must be a JSON object of key -> text")
    profiles: dict[str, str] = {}
    for key, value in profiles_raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("'character_profiles' entries must be strings")
        profiles[key] = value
    if not patches and not profiles:
        raise ValueError("the revision changed nothing")
    return patches, profiles


def _apply_revision(
    manifest: ProjectManifest,
    patches: dict[int, dict[str, Any]],
    profiles: dict[str, str],
) -> ProjectManifest:
    """Apply validated patches to a copy and re-validate the whole manifest.

    Modified scenes get ``image_status``/``clip_status`` ``needs_redo``;
    ``audio_status`` becomes ``needs_redo`` only when ``narration_text`` changed.
    """
    revised = manifest.model_copy(deep=True)
    by_id = {scene.scene_id: scene for scene in revised.scenes}
    for scene_id, fields in patches.items():
        scene = by_id[scene_id]
        narration_changed = (
            "narration_text" in fields and fields["narration_text"] != scene.narration_text
        )
        for key, value in fields.items():
            setattr(scene, key, value)
        scene.image_status = "needs_redo"
        scene.clip_status = "needs_redo"
        if narration_changed:
            scene.audio_status = "needs_redo"
    revised.character_profiles.update(profiles)
    return ProjectManifest.model_validate(revised.model_dump(mode="json"))


def revise_scenes(
    project_dir: Path,
    feedback: str,
    scene_ids: list[int] | None = None,
    thinking: bool = True,
    *,
    settings: Settings | None = None,
    client: OpenAI | None = None,
) -> ProjectManifest:
    """Apply human feedback to an existing episode's scenes and save the manifest.

    Loads ``<project_dir>/manifest.json``, asks the Director for a revision JSON
    containing only the fields that change, validates it strictly (the full
    manifest is re-validated through Pydantic), marks modified scenes
    ``needs_redo`` (``audio_status`` only when ``narration_text`` changed) and
    persists the result. JSON/validation failures are retried with thinking
    disabled, up to ``MAX_ATTEMPTS``.
    """
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    manifest = load_manifest(project_dir)
    # Engine-aware prompt assembly (mirrors generate_manifest): an h3_native
    # revision WITHOUT H3_MULTISHOT_RULES lets the model rewrite the native
    # multi-shot blocks as tts-style micro-cuts, and a trailer revision
    # without the trailer rules loses the 35mm aesthetic contract the
    # original episode was built on.
    system_prompt = DIRECTOR_SYSTEM_PROMPT
    if manifest.style_mode == "trailer":
        if manifest.dialogue_engine == "h3_native":
            system_prompt = system_prompt + "\n" + H3_TRAILER_AESTHETIC_NOTE
        else:
            system_prompt = system_prompt + "\n" + TRAILER_STYLE_RULES
    if manifest.dialogue_engine == "h3_native":
        system_prompt = system_prompt + "\n" + H3_MULTISHOT_RULES
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt + _REVISE_SYSTEM_SUFFIX},
        {
            "role": "user",
            "content": _build_revise_user_prompt(manifest, feedback, scene_ids),
        },
    ]
    last_error = ""
    for attempt in range(MAX_ATTEMPTS):
        params = _sampling_params(thinking if attempt == 0 else False)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            **params,
        )
        raw = response.choices[0].message.content or ""
        try:
            payload = json.loads(_extract_json(raw))
            patches, profiles = _parse_revision(payload, manifest, scene_ids)
            revised = _apply_revision(manifest, patches, profiles)
        except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous revision JSON failed validation with this exact "
                        f"error:\n{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
            continue
        # Anti-hallucination contract: a revision can reintroduce a profile
        # contradiction, an I2V poison or an off-canon attack. Those errors
        # feed the correction loop exactly like a validation failure. The
        # deterministic picture-ref repair runs first (single-reference
        # scenes writing "picture 2/3" get the mention remapped to picture 1).
        _normalize_local_picture_refs(revised)
        lint_errors = _format_lint_errors(revised)
        if lint_errors:
            last_error = lint_errors
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous revision passed schema validation but violates "
                        "the anti-hallucination contract with these exact errors:\n"
                        f"{last_error}\n\n"
                        "Fix every reported problem and reply again with the corrected "
                        "JSON object only."
                    ),
                }
            )
            continue
        persist_manifest(project_dir, revised)
        return revised
    raise DirectorError(
        f"The Director failed to revise the episode after {MAX_ATTEMPTS} attempts. "
        f"Last error:\n{last_error}"
    )


def scaffold_project_dir(projects_dir: Path, manifest: ProjectManifest) -> Path:
    """Create ``projects/<project_id>/`` with asset folders and a formatted manifest.

    Raises :class:`FileExistsError` when the project already exists, so human edits
    are never clobbered.
    """
    project_dir = projects_dir / manifest.project_id
    manifest_path = project_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Project already exists: {manifest_path}")
    for name in PROJECT_SUBDIRECTORIES:
        (project_dir / name).mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return project_dir
