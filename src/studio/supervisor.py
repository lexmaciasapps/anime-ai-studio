"""Hybrid Autonomous Visual Supervisor (second quality gate after auto-QA).

The auto-QA audit (:func:`studio.vision.audit_keyframes`) catches objective
defects on a single frame. The supervisor goes further: it verifies that every
generated keyframe still matches (1) the cast identity portraits
``00_refs/*_real.png``, (2) the source frame / ``visual_hint`` / ``image_prompt``
narrative ground truth and (3) objective sanity (no absurd artifacts, no
human-scale titans) — and AUTO-CORRECTS the failures by rewriting the scene's
``image_prompt`` and re-rendering exactly the flagged scenes.

Two interchangeable backends:

- **Route B (Gemini, default when ``GEMINI_API_KEY`` is set)**: labeled
  contact sheets (keyframes ``S01..``, cast ``REF: <slug>``, optional source
  frames) plus a manifest summary go to Gemini in ONE structured-JSON call.
- **Route A (local Qwen3-VL)**: the automatic fallback on 429/503/any API
  error or missing key — one VLM load compares ``[portrait_real,
  source_frame, keyframe]`` per scene through a single multi-image
  inference (:func:`studio.vision._generate_for_images`) and answers a strict
  JSON verdict, fail-open like the auto-QA parser.

Fixed scenes get their ``image_prompt`` rewritten (the manifest
``Color atmosphere:`` suffix is re-stamped), ``seed``/``end_image_path``
cleared, ``image_status = "needs_redo"`` and the manifest persisted, then are
re-rendered one by one through :func:`studio.comfy.render_images` so only
the flagged scenes spend GPU time.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from studio import comfy
from studio.config import Settings, get_settings
from studio.gemini_director import _sanitize_schema, is_gemini_quota_or_capacity_error
from studio.schemas import ProjectManifest, Scene
from studio.vision import _generate_for_images, _load_vlm
from studio.vram import free_comfyui, unload_strata

#: The six defects the supervisor can flag (Gemini schema enum + local parser
#: vocabulary). Anything outside this set FAILS OPEN: a supervisor hiccup must
#: never trigger a re-render loop over an unrecognizable verdict.
SupervisorDefect = Literal[
    "identity_mismatch",
    "story_mismatch",
    "absurd_artifact",
    "broken_scale",
    "extra_person",
    "burned_text",
]
SUPERVISOR_DEFECTS: tuple[str, ...] = (
    "identity_mismatch",
    "story_mismatch",
    "absurd_artifact",
    "broken_scale",
    "extra_person",
    "burned_text",
)

#: Label band height (px) drawn under every contact-sheet cell.
LABEL_BAND_PX = 24
#: Default contact-sheet cell size (9:16 portrait, matching the keyframes):
#: 480x854 keeps faces and anatomy readable at sheet scale — the old
#: 320x568 cells hid the absurd_artifact defects the supervisor exists to
#: catch (black holes in cheeks, blades stabbed into the own chin).
DEFAULT_THUMB_SIZE = (480, 854)

#: A single keyframe contact sheet carries at most this many cells: beyond
#: ~16 cells (24-32-scene trailer fight reels) Gemini stops reading the
#: faces at sheet scale. Long episodes split into ``keyframes_sheet_1.jpg``,
#: ``keyframes_sheet_2.jpg``, ... in scene order so every face stays sharp
#: and legible.
KEYFRAME_SHEET_MAX_CELLS = 16

#: Verbatim fallback warning shared by both CLI and MCP surfaces; the quota
#: variant and the generic variant differ only in their leading clause.
FALLBACK_WARNING_TAIL = "falling back to local Qwen3-VL supervisor..."


class SupervisorIssue(BaseModel):
    """One keyframe the supervisor flagged, with its corrected prompt."""

    scene_id: int = Field(ge=1)
    defect: SupervisorDefect
    reason: str = ""
    fixed_image_prompt: str = ""
    fixed_end_image_prompt: str = ""
    fixed_motion_prompt: str = ""


class SupervisorReport(BaseModel):
    """One backend pass over the episode's keyframes."""

    issues: list[SupervisorIssue] = Field(default_factory=list)
    summary: str = ""


# ---------------------------------------------------------------------------
# Prompt constants
# ---------------------------------------------------------------------------

SUPERVISOR_SYSTEM_PROMPT = """VISUAL SUPERVISOR — hybrid autonomous keyframe QA for anime-ai-studio.

You receive contact sheets plus a manifest summary for one episode of a
photorealistic 35mm dark-fantasy reel:
- Image 1 (or Images 1-N for long episodes): the KEYFRAME sheet(s) — every generated keyframe, labeled S01..Sn. Episodes with more than 16 keyframes ship several sheets of at most 16 cells each, in scene order.
- The next image: the CAST IDENTITY sheet — every cast portrait (00_refs/*_real.png), labeled REF: <slug>.
- Optional following image: the SOURCE FRAME sheet (v2v projects), labeled S01..Sn.
- The final text block: the MANIFEST SUMMARY (project, character_profiles, per-scene image_prompt and visual_hint ground truth).

Judge EVERY keyframe against three gates:
1. IDENTITY — the face, hair, eyes and build of every cast character in the
   keyframe must match its REF: <slug> portrait and its character_profiles
   entry. A wrong face, wrong hair color, or a character who looks like
   someone else is identity_mismatch.
2. STORY — the keyframe must follow the scene's image_prompt and visual_hint
   ground truth (Bloque 8): apparent age, gender appearance, faceless
   silhouettes and non-human traits come from the ACTUAL pixels described
   there and must never be contradicted. A contradiction is story_mismatch.
3. SANITY — no absurd_artifact (melted anatomy, duplicated limbs, warped
   faces, nonsense detail, a split collage duplicating a character, a
   floating disembodied head, or a fighter frozen mid-air in an impossible
   pose), no extra_person beyond the cast plus the
   manifest's anonymous extras, no burned_text overlay, and broken_scale ONLY
   when the scale is truly broken: a HUMAN cast character (profile without
   titan/giant/colossal markers) rendered 17 meters tall is broken_scale, and
   so is a colossal titan rendered at human height. A normal human shot is
   NEVER broken_scale.

PRIORITY RULE: The REF: <slug> cast identity portrait is the ABSOLUTE visual ground truth over Intended prompt whenever they contradict on face, age, skin color, species, headgear, or wardrobe. A keyframe showing a lion mane, different species, wrong skin color, or completely different jacket/outfit than its REF portrait MUST fail with identity_mismatch, even if Intended prompt mentions it.

For EVERY failing keyframe emit one issue:
- scene_id: the S-number as an integer (S03 -> 3).
- defect: identity_mismatch | story_mismatch | absurd_artifact | broken_scale | extra_person | burned_text.
- reason: one sentence naming the observed mismatch.
- fixed_image_prompt: a COMPLETE replacement image_prompt fixing ONLY the
  defect — keep composition, camera and lighting; for identity failures pin
  "exact face from the REF: <slug> portrait"; NEVER add giant/colossal/titan
  language for a human cast character; keep it a single paragraph.
- fixed_end_image_prompt: the same treatment for the scene's end-image prompt
  when it also fails; empty string when the end image is fine.
- fixed_motion_prompt: a COMPLETE replacement motion_prompt ONLY when the
  clip direction itself is defective (wrong screen direction, a ghost cut
  carried into the ending frame, or aggressive eye/mouth motion that will
  glitch the clip); empty string when the motion direction is fine.
Return an EMPTY issues list when every keyframe passes. Reply with JSON only."""

#: Strict local-verdict instructions appended to every per-scene brief.
SUPERVISOR_LOCAL_INSTRUCTIONS = """Judge the LAST image (the generated keyframe) against the references above.

Report ONE strict JSON object, no prose, no markdown:
{"pass": true|false, "defect": "<one of identity_mismatch, story_mismatch, absurd_artifact, broken_scale, extra_person, burned_text>", "reason": "<one short sentence>", "fixed_image_prompt": "<complete replacement prompt, empty when pass is true>", "fixed_motion_prompt": "<complete replacement motion_prompt when the motion direction is defective, empty otherwise>"}

Rules:
- pass=true when the keyframe matches the REF portraits and the ground truth; then defect/reason/fixed_image_prompt may be empty.
- identity_mismatch: the face/identity does not match the REF portraits. The fixed prompt must pin "exact face from the REF: <slug> portrait" for the affected characters.
PRIORITY RULE: The REF: <slug> cast identity portrait is the ABSOLUTE visual ground truth over Intended prompt whenever they contradict on face, age, skin color, species, headgear, or wardrobe. A keyframe showing a lion mane, different species, wrong skin color, or completely different jacket/outfit than its REF portrait MUST fail with identity_mismatch, even if Intended prompt mentions it.
- story_mismatch: the keyframe contradicts the source frame, visual_hint or intended prompt.
- absurd_artifact: melted anatomy, duplicated limbs, a split collage duplicating a character, a floating disembodied head, or a fighter frozen mid-air in an impossible pose; the fixed prompt keeps ONE body per fighter.
- broken_scale: ONLY a truly broken scale — a human cast character at giant height, or a colossal subject at human height. A normal human shot is NEVER broken_scale.
- fixed_image_prompt must keep the composition, camera and lighting and fix ONLY the defect; never add giant/colossal language for a human cast character.
- fixed_motion_prompt: fill it ONLY when the clip direction itself is defective (wrong screen direction, ghost cut into the ending frame, aggressive eye/mouth motion); keep it a single continuous action and never re-demand the motion that glitched."""


# ---------------------------------------------------------------------------
# Contact sheets (shared by the Gemini route)
# ---------------------------------------------------------------------------


def build_contact_sheet(
    labeled_images: list[tuple[str, Path]],
    dest: Path,
    *,
    cols: int = 4,
    thumb_size: tuple[int, int] = DEFAULT_THUMB_SIZE,
) -> Path:
    """Compose labeled thumbnails into one JPEG grid and write it to ``dest``.

    Each cell is a ``thumb_size`` thumbnail (letterboxed on a dark tile) with
    a black label band underneath carrying the entry's label (``S01``,
    ``REF: <slug>`` ...). Empty/unreadable entries still occupy a cell so the
    grid geometry stays deterministic; an empty input yields a single blank
    cell. Returns ``dest``.
    """
    from PIL import Image, ImageDraw, ImageFont

    thumb_w, thumb_h = thumb_size
    cells = list(labeled_images) or [("", None)]
    rows = max(1, -(-len(cells) // cols))
    sheet = Image.new(
        "RGB",
        (cols * thumb_w, rows * (thumb_h + LABEL_BAND_PX)),
        (12, 12, 12),
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font: Any = ImageFont.load_default()
    except Exception:  # noqa: BLE001 -- Pillow always ships load_default
        font = None
    for index, (label, path) in enumerate(cells):
        row, col = divmod(index, cols)
        x0 = col * thumb_w
        y0 = row * (thumb_h + LABEL_BAND_PX)
        if path is not None and Path(path).is_file():
            with Image.open(path) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail(thumb_size)
                sheet.paste(
                    thumb,
                    (x0 + (thumb_w - thumb.width) // 2, y0 + (thumb_h - thumb.height) // 2),
                )
        else:
            draw.rectangle(
                [x0, y0, x0 + thumb_w - 1, y0 + thumb_h - 1], fill=(30, 30, 30)
            )
        band_y = y0 + thumb_h
        draw.rectangle(
            [x0, band_y, x0 + thumb_w - 1, band_y + LABEL_BAND_PX - 1], fill=(0, 0, 0)
        )
        if label:
            draw.text((x0 + 6, band_y + 5), label, fill=(255, 255, 255), font=font)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, format="JPEG", quality=88)
    return dest


# ---------------------------------------------------------------------------
# Prompt rewriting helpers
# ---------------------------------------------------------------------------

_COLOR_ATMOSPHERE_RE = re.compile(r"\s*Color atmosphere:\s*.*\Z", re.DOTALL)


def _apply_color_atmosphere(prompt: str, atmosphere: str) -> str:
    """Re-stamp the manifest's ``Color atmosphere:`` suffix on a new prompt.

    The Director stamps every ``image_prompt`` with the episode atmosphere
    (``f"{image_prompt} Color atmosphere: {atmosphere}."``); a supervisor
    rewrite must never drop it. An already-stamped prompt is de-suffixed
    first, so the suffix appears exactly once.
    """
    base = _COLOR_ATMOSPHERE_RE.sub("", prompt).rstrip()
    if not atmosphere:
        return base
    return f"{base} Color atmosphere: {atmosphere}."


def _manifest_summary(manifest: ProjectManifest) -> str:
    """JSON ground-truth block the Gemini route sends next to the sheets."""
    payload = {
        "project_id": manifest.project_id,
        "title": manifest.title,
        "characters": manifest.characters,
        "character_profiles": manifest.character_profiles,
        "color_atmosphere": manifest.color_atmosphere,
        "scenes": [
            {
                "scene_id": scene.scene_id,
                "label": f"S{scene.scene_id:02d}",
                "character_refs": scene.character_refs,
                "image_prompt": scene.image_prompt,
                "motion_prompt": scene.motion_prompt,
                "visual_hint": scene.visual_hint,
                "duration_sec": scene.duration_sec,
            }
            for scene in manifest.scenes
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _end_keyframe_path(project_dir: Path, scene: Scene) -> Path | None:
    """The scene's declared Auto-FLF2V end keyframe when it is on disk."""
    if not scene.end_image_path:
        return None
    declared = Path(scene.end_image_path)
    candidate = declared if declared.is_absolute() else project_dir / declared
    return candidate if candidate.is_file() else None


def _collect_targets(project_dir: Path, manifest: ProjectManifest) -> list[tuple[Scene, Path]]:
    """Every scene with a keyframe on disk: ``(scene, keyframe_path)`` in order."""
    targets: list[tuple[Scene, Path]] = []
    for scene in manifest.scenes:
        path = (
            project_dir
            / "01_images"
            / comfy.scene_asset_filename(scene.scene_id, "png")
        )
        if scene.image_path:
            declared = Path(scene.image_path)
            candidate = declared if declared.is_absolute() else project_dir / declared
            if candidate.is_file():
                path = candidate
        if path.is_file():
            targets.append((scene, path))
    return targets


def _ref_portraits(project_dir: Path) -> list[tuple[str, Path]]:
    """``(slug, path)`` for every ``00_refs/<slug>_real.*`` cast portrait."""
    refs_dir = project_dir / "00_refs"
    entries: list[tuple[str, Path]] = []
    if refs_dir.is_dir():
        for portrait in sorted(refs_dir.glob("*_real.*")):
            slug = portrait.stem.removesuffix("_real")
            entries.append((slug, portrait))
    return entries


def _source_frames(
    project_dir: Path, manifest: ProjectManifest
) -> list[tuple[str, Path]]:
    """``(label, path)`` for every scene ``source_frame_path`` on disk."""
    entries: list[tuple[str, Path]] = []
    for scene in manifest.scenes:
        if not scene.source_frame_path:
            continue
        candidate = Path(scene.source_frame_path)
        if not candidate.is_absolute():
            candidate = project_dir / candidate
        if candidate.is_file():
            entries.append((f"S{scene.scene_id:02d}", candidate))
    return entries


# ---------------------------------------------------------------------------
# Route B: Gemini (contact sheets + structured JSON)
# ---------------------------------------------------------------------------


def _gemini_issue_schema() -> dict:
    """Developer-API-safe structured-output schema for the supervisor report."""
    schema = {
        "type": "object",
        "properties": {
            "issues": {
                "type": "array",
                "description": (
                    "One entry per failing keyframe; empty when every keyframe "
                    "matches the REF portraits and the script ground truth."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "scene_id": {
                            "type": "integer",
                            "description": "1-based scene id (S03 -> 3).",
                        },
                        "defect": {
                            "type": "string",
                            "enum": list(SUPERVISOR_DEFECTS),
                            "description": "The single defect that fails the keyframe.",
                        },
                        "reason": {
                            "type": "string",
                            "description": "One sentence naming the observed mismatch.",
                        },
                        "fixed_image_prompt": {
                            "type": "string",
                            "description": (
                                "Complete replacement image_prompt fixing only the "
                                "defect (color atmosphere suffix is re-stamped by code)."
                            ),
                        },
                        "fixed_end_image_prompt": {
                            "type": "string",
                            "description": "Fixed end-image prompt; empty when fine.",
                        },
                        "fixed_motion_prompt": {
                            "type": "string",
                            "description": (
                                "Complete replacement motion_prompt when the clip "
                                "direction itself is defective (ghost cut, wrong "
                                "screen direction, aggressive eye/mouth motion); "
                                "empty when the motion direction is fine."
                            ),
                        },
                    },
                    "required": ["scene_id", "defect", "reason", "fixed_image_prompt"],
                },
            },
            "summary": {
                "type": "string",
                "description": "One-line overall verdict of the episode.",
            },
        },
        "required": ["issues", "summary"],
    }
    return _sanitize_schema(schema)


def _extract_report(text: str) -> SupervisorReport:
    """Lenient parse of the Gemini reply (fail-open: empty report on garbage)."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match is None:
        return SupervisorReport(summary="unparseable supervisor reply; treated as pass")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return SupervisorReport(summary="unparseable supervisor reply; treated as pass")
    if not isinstance(data, dict):
        return SupervisorReport(summary="unparseable supervisor reply; treated as pass")
    issues: list[SupervisorIssue] = []
    raw_issues = data.get("issues")
    if isinstance(raw_issues, list):
        issues = [issue for raw in raw_issues if (issue := _validate_issue(raw)) is not None]
    return SupervisorReport(issues=issues, summary=str(data.get("summary", "")))


def _validate_issue(raw: Any) -> SupervisorIssue | None:
    """Validate one raw issue entry; ``None`` drops it (fail-open per issue)."""
    try:
        return SupervisorIssue.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 -- one bad issue must not drop the rest
        warnings.warn(f"supervisor: dropping invalid issue entry ({exc})")
        return None


def _supervise_with_gemini(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings,
    client: Any | None = None,
) -> SupervisorReport:
    """One Gemini call over the keyframe + ref (+ source) contact sheets.

    Raises whatever the SDK raises on failure (quota 429/503, auth, network):
    the orchestrator :func:`supervise_keyframes` owns the fallback decision.
    """
    from google import genai
    from google.genai import types

    if client is None:
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        client = genai.Client(api_key=settings.gemini_api_key)

    keyframe_entries = [
        (
            f"S{scene.scene_id:02d}",
            project_dir / "01_images" / comfy.scene_asset_filename(scene.scene_id, "png"),
        )
        for scene in manifest.scenes
        if (
            project_dir / "01_images" / comfy.scene_asset_filename(scene.scene_id, "png")
        ).is_file()
    ]
    # Auto-FLF2V end frames ride the SAME sheet, labelled S{id:02d}_END:
    # a broken *_end.png (black hole in the cheek, blade stabbed into the
    # chin) must be flagged just like a broken keyframe.
    for scene in manifest.scenes:
        end_path = _end_keyframe_path(project_dir, scene)
        if end_path is not None:
            keyframe_entries.append((f"S{scene.scene_id:02d}_END", end_path))
    ref_entries = _ref_portraits(project_dir)
    source_entries = _source_frames(project_dir, manifest)

    sheet_dir = Path(tempfile.mkdtemp(prefix="studio_supervisor_"))
    try:
        # Long episodes (> KEYFRAME_SHEET_MAX_CELLS keyframes) split into
        # several sheets of <=16 cells each (keyframes_sheet_1.jpg, _2.jpg,
        # ...): at sheet scale Gemini stops reading faces on denser grids.
        chunks = [
            keyframe_entries[start : start + KEYFRAME_SHEET_MAX_CELLS]
            for start in range(0, len(keyframe_entries), KEYFRAME_SHEET_MAX_CELLS)
        ] or [[]]
        keyframe_sheets: list[Path] = []
        for page, chunk in enumerate(chunks, start=1):
            dest = (
                sheet_dir / "keyframes_sheet.jpg"
                if len(chunks) == 1
                else sheet_dir / f"keyframes_sheet_{page}.jpg"
            )
            keyframe_sheets.append(build_contact_sheet(chunk, dest))
        parts: list[Any] = [
            types.Part.from_bytes(data=sheet.read_bytes(), mime_type="image/jpeg")
            for sheet in keyframe_sheets
        ]
        ref_sheet = build_contact_sheet(ref_entries, sheet_dir / "refs_sheet.jpg")
        parts.append(types.Part.from_bytes(data=ref_sheet.read_bytes(), mime_type="image/jpeg"))
        if source_entries:
            source_sheet = build_contact_sheet(
                source_entries, sheet_dir / "source_sheet.jpg"
            )
            parts.append(
                types.Part.from_bytes(
                    data=source_sheet.read_bytes(), mime_type="image/jpeg"
                )
            )
        n_sheets = len(keyframe_sheets)
        ref_index = n_sheets + 1
        if n_sheets == 1:
            kf_note = (
                "Image 1: KEYFRAME contact sheet (S01.. labels; S01_END = "
                "Auto-FLF2V ending frame)."
            )
        else:
            kf_note = (
                f"Images 1-{n_sheets}: KEYFRAME contact sheets (at most "
                f"{KEYFRAME_SHEET_MAX_CELLS} cells each, scenes in order; "
                "S01_END = Auto-FLF2V ending frame)."
            )
        sheet_note = (
            kf_note
            + f" Image {ref_index}: CAST IDENTITY contact sheet "
            "(REF: <slug> labels)."
            + (
                f" Image {ref_index + 1}: SOURCE FRAME contact sheet "
                "(S01.. labels)."
                if source_entries
                else ""
            )
            + " Judge every keyframe per the system rules and answer with the "
            "structured JSON report."
        )
        parts.append(
            types.Part.from_text(text=f"{sheet_note}\n\nMANIFEST SUMMARY:\n{_manifest_summary(manifest)}")
        )
        config = types.GenerateContentConfig(
            system_instruction=SUPERVISOR_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=_gemini_issue_schema(),
            temperature=0.4,
        )
        response = client.models.generate_content(
            model=settings.gemini_model, contents=parts, config=config
        )
        return _extract_report(getattr(response, "text", "") or "")
    finally:
        shutil.rmtree(sheet_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Route A: local Qwen3-VL (multi-image per scene, one VLM load)
# ---------------------------------------------------------------------------


def _local_verdict_prompt(
    scene: Scene,
    ref_slugs: list[str],
    has_source: bool,
    manifest: ProjectManifest,
    has_end: bool = False,
) -> str:
    """Per-scene ground-truth brief + strict-JSON verdict instructions."""
    lines = [f"You are supervising keyframe S{scene.scene_id:02d} of \"{manifest.title}\"."]
    if ref_slugs:
        lines.append(
            "The first image(s) are the CAST IDENTITY portraits (REF: "
            f"{', '.join(ref_slugs)}): the keyframe's face and identity MUST "
            "match them."
        )
    if has_source:
        lines.append(
            "The middle image is the SOURCE FRAME: the narrative and "
            "composition ground truth for this scene."
        )
    if has_end:
        lines.append(
            "The second-to-last image is the GENERATED KEYFRAME and the "
            "LAST image is its GENERATED ENDING KEYFRAME (Auto-FLF2V): "
            "review BOTH — a grotesque artifact, broken anatomy or "
            "burned-in text in EITHER frame makes the scene fail."
        )
    else:
        lines.append("The LAST image is the GENERATED KEYFRAME under review.")
    if scene.character_refs:
        lines.append(f"Cast characters: {', '.join(scene.character_refs)}")
        for slug in scene.character_refs:
            profile = manifest.character_profiles.get(slug)
            if profile:
                lines.append(f"  - {slug}: {profile}")
    if scene.visual_hint:
        lines.append(f"Source ground truth (visual_hint): {scene.visual_hint}")
    lines.append(f"Intended prompt: {scene.image_prompt}")
    lines.append(f"Intended motion: {scene.motion_prompt}")
    lines.append(SUPERVISOR_LOCAL_INSTRUCTIONS)
    return "\n".join(lines)


def _parse_supervisor_verdict(text: str) -> dict[str, str] | None:
    """Strict-JSON verdict extraction; ``None`` means fail-open (no issue)."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or bool(data.get("pass", True)):
        return None
    defect = str(data.get("defect", "")).strip()
    if defect not in SUPERVISOR_DEFECTS:
        return None  # unknown defect: fail-open, never re-render on a guess
    return {
        "defect": defect,
        "reason": str(data.get("reason", "")).strip() or "no reason given",
        "fixed_image_prompt": str(data.get("fixed_image_prompt", "")).strip(),
        "fixed_motion_prompt": str(data.get("fixed_motion_prompt", "")).strip(),
    }


def _supervise_one_scene(
    model: Any,
    processor: Any,
    scene: Scene,
    keyframe_path: Path,
    project_dir: Path,
    manifest: ProjectManifest,
) -> SupervisorIssue | None:
    """One scene: ``[portraits..., source_frame?, keyframe, end_frame?]`` -> one verdict."""
    images: list[Path] = []
    ref_slugs: list[str] = []
    for slug in scene.character_refs:
        portrait = project_dir / "00_refs" / f"{slug}_real.png"
        if portrait.is_file():
            images.append(portrait)
            ref_slugs.append(slug)
    has_source = False
    if scene.source_frame_path:
        candidate = Path(scene.source_frame_path)
        if not candidate.is_absolute():
            candidate = project_dir / candidate
        if candidate.is_file():
            images.append(candidate)
            has_source = True
    images.append(keyframe_path)
    # Auto-FLF2V: the ending keyframe joins the SAME inference when it
    # exists, so a broken *_end.png is flagged like a broken keyframe.
    end_path = _end_keyframe_path(project_dir, scene)
    if end_path is not None:
        images.append(end_path)

    prompt = _local_verdict_prompt(
        scene, ref_slugs, has_source, manifest, has_end=end_path is not None
    )
    text = _generate_for_images(model, processor, images, prompt)
    verdict = _parse_supervisor_verdict(text)
    if verdict is None:
        return None
    return SupervisorIssue(
        scene_id=scene.scene_id,
        defect=verdict["defect"],  # type: ignore[arg-type]
        reason=verdict["reason"],
        fixed_image_prompt=verdict["fixed_image_prompt"],
        fixed_motion_prompt=verdict["fixed_motion_prompt"],
    )


def _supervise_with_local_vlm(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings,
    model: Any | None,
    processor: Any | None,
    no_unload: bool = False,
) -> SupervisorReport:
    """One VLM load supervises every keyframed scene (same VRAM discipline as
    :func:`studio.vision.audit_keyframes`): on CUDA the Strata unload +
    ComfyUI free handshake runs ONLY when the model must actually load —
    injected ``model``/``processor`` pairs skip it. The model, the processor
    and the CUDA cache are released in ``finally`` so the next GPU stage
    never inherits VRAM."""
    targets = _collect_targets(project_dir, manifest)
    uses_cuda = settings.vision_device.startswith("cuda")
    needs_load = model is None or processor is None
    if needs_load and uses_cuda:
        if not no_unload:
            unload_strata(settings=settings)
        free_comfyui(settings=settings)
    if needs_load:
        model, processor = _load_vlm(settings.vision_model, settings.vision_device)

    issues: list[SupervisorIssue] = []
    try:
        for scene, keyframe_path in targets:
            issue = _supervise_one_scene(
                model, processor, scene, keyframe_path, project_dir, manifest
            )
            if issue is not None:
                issues.append(issue)
    finally:
        # Drop our references (injected objects survive for the caller) and
        # hand the VRAM back before the next GPU stage allocates.
        del model, processor
        if uses_cuda:
            import torch

            torch.cuda.empty_cache()
    return SupervisorReport(
        issues=issues,
        summary=(
            f"{len(issues)} of {len(targets)} keyframe(s) flagged by the local "
            "Qwen3-VL supervisor"
        ),
    )


# ---------------------------------------------------------------------------
# Auto-fix + orchestrator
# ---------------------------------------------------------------------------


def _apply_fixes(
    project_dir: Path,
    manifest: ProjectManifest,
    issues: list[SupervisorIssue],
    *,
    auto_fix: bool,
    settings: Settings,
    client: Any | None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Rewrite the flagged scenes and re-render EXACTLY those scenes.

    Per fix: re-stamp the ``Color atmosphere:`` suffix, clear ``seed`` and
    ``end_image_path`` (a rewritten prompt must draw a fresh frame), delete
    the stale ``*_end.png`` whenever the issue does NOT carry a corrected
    ending prompt (otherwise the next render regenerates the same broken end
    frame), flip ``image_status`` to ``needs_redo``, persist the manifest
    once, then re-render scene by scene so only the flagged scenes spend
    GPU time. An issue carrying ONLY ``fixed_end_image_prompt`` (the opening
    keyframe is fine, the ENDING moment is defective) still re-renders: it
    updates ``end_image_prompt``, drops the stale end frame and marks the
    scene ``needs_redo`` so Auto-FLF2V draws the corrected ending. An issue
    carrying ONLY ``fixed_motion_prompt`` (the keyframe itself is fine, the
    clip direction is defective) skips the image rewrite entirely: it sets
    ``motion_prompt`` + ``clip_status = "needs_redo"`` so the next clip
    stage re-animates the scene. Whenever a keyframe IS re-rendered, an
    already-``rendered`` clip is invalidated (``clip_status =
    "needs_redo"``): it was animated from the old frame.
    Returns ``(fixed_scene_ids, retried_results)``.
    """
    fixed_scenes: list[int] = []
    retried: list[dict[str, Any]] = []
    if not auto_fix:
        return fixed_scenes, retried
    atmosphere = (manifest.color_atmosphere or "").strip()
    manifest_dirty = False
    for issue in issues:
        scene = next(
            (s for s in manifest.scenes if s.scene_id == issue.scene_id), None
        )
        if scene is None:
            continue
        new_prompt = issue.fixed_image_prompt.strip()
        new_motion = issue.fixed_motion_prompt.strip()
        new_end = issue.fixed_end_image_prompt.strip()
        if not new_prompt and not new_motion and not new_end:
            continue  # defect flagged but no corrected prompt: nothing to rewrite
        if new_prompt or new_end:
            if new_prompt:
                scene.image_prompt = _apply_color_atmosphere(new_prompt, atmosphere)
                scene.seed = None
            if new_end:
                scene.end_image_prompt = _apply_color_atmosphere(new_end, atmosphere)
            elif new_prompt:
                # No corrected ending prompt and the keyframe is being
                # rewritten: the old ending prompt produced the broken end
                # frame — discard it so Auto-FLF2V degrades cleanly to the
                # plain I2V route instead of reproducing the same defect.
                scene.end_image_prompt = ""
            # The stale *_end.png was drawn from a defective prompt: delete
            # it so a failed re-render can never leave it on disk for the
            # next render (or Auto-FLF2V) to pick up.
            if scene.end_image_path:
                declared = Path(scene.end_image_path)
                stale = declared if declared.is_absolute() else project_dir / declared
                if stale.is_file():
                    stale.unlink(missing_ok=True)
            scene.end_image_path = None
            scene.image_status = "needs_redo"
            # The rendered clip was animated FROM the old keyframe (and old
            # ending frame): a fresh frame invalidates it, so the clip stage
            # must re-animate the scene instead of shipping the stale clip.
            if scene.clip_status == "rendered":
                scene.clip_status = "needs_redo"
            fixed_scenes.append(issue.scene_id)
        if new_motion:
            # Clip-direction fix (ghost cut, wrong screen direction,
            # aggressive eye/mouth motion): the keyframe is fine, so no
            # image re-render — the clip stage picks the scene up via
            # clip_status needs_redo on the next build/render.
            scene.motion_prompt = new_motion
            scene.clip_status = "needs_redo"
        manifest_dirty = True
    if fixed_scenes or manifest_dirty:
        comfy.persist_manifest(project_dir, manifest)
        for scene_id in fixed_scenes:
            results = comfy.render_images(
                project_dir,
                manifest,
                settings=settings,
                client=client,
                scene=scene_id,
            )
            for result in results:
                retried.append(
                    {
                        "scene_id": result.scene_id,
                        "status": result.status,
                        "detail": result.detail,
                    }
                )
    return fixed_scenes, retried


def supervise_keyframes(
    project_dir: Path,
    manifest: ProjectManifest,
    *,
    settings: Settings | None = None,
    use_gemini: bool | None = None,
    auto_fix: bool = True,
    max_rounds: int = 1,
    no_unload: bool = False,
    client: Any | None = None,
    gemini_client: Any | None = None,
    vlm_model: Any | None = None,
    vlm_processor: Any | None = None,
) -> dict[str, Any]:
    """Supervise every keyframe and auto-correct the mismatches.

    Backend selection: ``use_gemini=None`` picks Gemini automatically when
    ``GEMINI_API_KEY`` is set, else the local Qwen3-VL; ``use_gemini=False``
    forces local; ``use_gemini=True`` insists on Gemini (falling back only
    when the local VLM is available). ANY Gemini failure (429/503 quota,
    auth, network) warns and falls back to the local supervisor when it is
    usable, and re-raises otherwise. ``backend="skipped"`` when there are no
    keyframes on disk or no backend is available at all.

    ``auto_fix=True`` rewrites the flagged ``image_prompt`` values (color
    atmosphere re-stamped, seed cleared), marks the scenes ``needs_redo``,
    persists the manifest and re-renders exactly those scenes; ``max_rounds``
    caps how many supervise/fix rounds run (default 1). ``client`` is the
    ComfyUI client for the re-renders; ``gemini_client``/``vlm_model``/
    ``vlm_processor`` are injectable for tests. Returns
    ``{"backend", "issues", "fixed_scenes", "retried"}`` (JSON-safe).
    """
    settings = settings or get_settings()
    project_dir = Path(project_dir)
    if not _collect_targets(project_dir, manifest):
        return {"backend": "skipped", "issues": [], "fixed_scenes": [], "retried": []}

    want_gemini = (
        bool(settings.gemini_api_key) if use_gemini is None else bool(use_gemini)
    )
    local_available = bool(
        settings.vision_enabled or vlm_model is not None or vlm_processor is not None
    )
    if not want_gemini and not local_available:
        return {"backend": "skipped", "issues": [], "fixed_scenes": [], "retried": []}

    backend = "skipped"
    issues_all: list[SupervisorIssue] = []
    fixed_all: list[int] = []
    retried_all: list[dict[str, Any]] = []
    for _round in range(max(1, max_rounds)):
        report: SupervisorReport | None = None
        if want_gemini:
            try:
                report = _supervise_with_gemini(
                    project_dir, manifest, settings=settings, client=gemini_client
                )
                backend = "gemini"
            except Exception as exc:  # the fallback owns every Gemini failure
                if not local_available:
                    raise
                if is_gemini_quota_or_capacity_error(exc):
                    warnings.warn(
                        f"Gemini supervisor quota/capacity error ({exc}); {FALLBACK_WARNING_TAIL}"
                    )
                else:
                    warnings.warn(
                        f"Gemini supervisor unavailable; {FALLBACK_WARNING_TAIL} ({exc})"
                    )
        if report is None:
            report = _supervise_with_local_vlm(
                project_dir,
                manifest,
                settings=settings,
                model=vlm_model,
                processor=vlm_processor,
                no_unload=no_unload,
            )
            backend = "local_vlm"
        issues_all.extend(report.issues)
        fixed, retried = _apply_fixes(
            project_dir,
            manifest,
            report.issues,
            auto_fix=auto_fix,
            settings=settings,
            client=client,
        )
        fixed_all.extend(fixed)
        retried_all.extend(retried)
        if not fixed:
            break  # nothing changed on disk: another round would repeat itself

    return {
        "backend": backend,
        "issues": [issue.model_dump() for issue in issues_all],
        "fixed_scenes": fixed_all,
        "retried": retried_all,
    }