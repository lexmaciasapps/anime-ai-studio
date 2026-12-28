"""FASE B: 3D spatial pre-vis for 100% original fights (pinhole depth/blocking engine).

Before any GPU work, ``build_previs`` gives the director REAL spatial control
over a crossover episode (e.g. "Gojo vs Saitama en Shibuya"):

1. :func:`generate_previs_plan` asks the local LLM for a 3D blocking plan —
   one :class:`PrevisShot` per manifest scene with actor positions (world
   metres, Y up), props and a camera rig — validated by Pydantic and aligned
   to the manifest scene ids (mechanical fields are stamped by code, never
   trusted from the model).
2. :func:`derive_camera_directive` runs exact pinhole math on a full-frame
   sensor model (36 mm long side; 9:16 rotates the camera so 36 mm is
   vertical) and turns the rig into numeric directives: lens mm, camera
   height, pitch, subject screen position, focus distance and move end
   points. These directives are what the keyframe prompts must respect.
3. :func:`render_shot_previs` rasterizes each shot with a pure NumPy Z-buffer
   (< 100 ms/shot, no Playwright/Chromium, no GPU): a grayscale depth map
   (near = bright) and an RGB blocking diagram (color-coded actor capsules
   with facing arrows, props, ground and camera footprint).
4. :func:`write_threejs_viewer` emits a self-contained interactive HTML
   viewer (``00_previs/viewer.html``) for human shot review — Three.js loads
   from CDN at view time; the file itself needs no build step.
5. :func:`build_previs` orchestrates everything, persists the asset paths on
   the manifest and injects a ``Framing:`` clause into every scene's
   ``image_prompt`` idempotently (the ``Color atmosphere:`` suffix always
   stays last).

An optional ComfyUI depth-control workflow (``workflows/depth_control_api.json``,
see :data:`studio.comfy.DEPTH_CONTROL_WORKFLOW`) can consume the depth maps,
but it is NEVER mandatory: without it the render proceeds on the numeric
directives alone.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from studio.comfy import load_manifest, persist_manifest
from studio.config import Settings, get_settings
from studio.schemas import CameraMovement, ProjectManifest, Scene, slugify_name

#: Maximum LLM attempts: the first generation plus up to 2 self-correction retries.
MAX_ATTEMPTS = 3

#: Full-frame sensor: 36 mm long side. Landscape 16:9 crops to 36 x 20.25 mm;
#: portrait 9:16 rotates the camera, so the 36 mm side becomes the vertical one.
SENSOR_LONG_MM = 36.0
SENSOR_SHORT_MM = 20.25

#: Fraction of the frame's vertical extent the subject height should occupy
#: (a medium-wide action framing; keeps the fitted lens inside photographic
#: ranges for typical 8 m stunt distances).
SUBJECT_FRAME_FILL = 0.35

#: Screen-span epsilon (metres) below which the cast is treated as stacked on
#: one screen vertical and the historical height-only lens fit applies.
_SPAN_EPS_M = 1e-6

#: Raster resolutions for the pre-vis PNGs, keyed by aspect ratio: (width, height).
#: Kept small on purpose — the whole shot must rasterize + save in < 100 ms.
RASTER_SIZES: dict[str, tuple[int, int]] = {"9:16": (216, 384), "16:9": (384, 216)}

#: Actor colors for the blocking diagram (shared with the Three.js viewer).
ACTOR_PALETTE: list[tuple[int, int, int]] = [
    (225, 85, 65),
    (70, 165, 225),
    (125, 205, 95),
    (240, 200, 75),
    (190, 115, 230),
    (95, 220, 200),
]
PROP_COLOR = (135, 135, 145)
GROUND_COLOR = (34, 34, 42)
BG_COLOR = (16, 16, 22)
ARROW_COLOR = (235, 235, 240)
FOOTPRINT_COLOR = (95, 125, 165)

_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?\s*>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)

_CAMERA_RIG_RE = re.compile(
    r"\s*(?:Camera rig|Framing):.*?(?=\s*Color atmosphere:|\Z)", re.DOTALL
)
_COLOR_ATMOSPHERE_RE = re.compile(r"\s*Color atmosphere:\s*.*\Z", re.DOTALL)


class PrevisError(RuntimeError):
    """Raised when the LLM pre-vis plan cannot be repaired within MAX_ATTEMPTS."""


# ---------------------------------------------------------------------------
# Contracts (Pydantic boundaries stay lenient; sanitization lives in the
# stamping/alignment functions — the FASE A lesson)
# ---------------------------------------------------------------------------


class PrevisActor(BaseModel):
    """One performer in the 3D blocking volume (world metres, Y up)."""

    name: str = Field(description="Character slug or descriptive label (e.g. 'satoru_gojo').")
    position: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Feet position [x, y, z] in world metres; the default camera looks down -Z.",
    )
    height_m: float = Field(
        default=1.75,
        gt=0.2,
        le=100.0,
        description="Standing height in metres (cross-anime crossovers block giants/titans).",
    )
    facing_deg: float = Field(
        default=0.0,
        description="Yaw in degrees; 0 faces -Z (toward the default camera), +90 faces +X.",
    )
    role: Literal["fighter", "bystander", "creature"] = "fighter"


class PrevisProp(BaseModel):
    """A static blocker/prop: pillar, car, debris slab, FX volume..."""

    name: str = Field(description="Descriptive label (e.g. 'concrete_pillar').")
    position: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="CENTER of the box [x, y, z] in world metres.",
    )
    size: list[float] = Field(
        default_factory=lambda: [1.0, 1.0, 1.0],
        description="Box extents [width, height, depth] in metres.",
    )
    kind: Literal["blocker", "platform", "vehicle", "fx"] = "blocker"


class PrevisCamera(BaseModel):
    """The camera rig for one shot."""

    position: list[float] = Field(
        default_factory=lambda: [0.0, 1.6, 8.0],
        description="Camera position [x, y, z] in world metres (1.6 m = eye level).",
    )
    look_at: list[float] | None = Field(
        default=None,
        description=(
            "Optional aim point [x, y, z]. When set (or when the subject "
            "centroid is NOT in front along -Z), the rig yaws freely to aim "
            "at it — reverse shots, side profiles and top-downs included."
        ),
    )
    motion: CameraMovement = Field(
        default="static",
        description="Camera move over the shot (same vocabulary as Scene.camera_movement).",
    )


class PrevisShot(BaseModel):
    """Full 3D blocking of one manifest scene."""

    scene_id: int = Field(ge=1, description="Manifest scene this shot blocks (sequential).")
    actors: list[PrevisActor] = Field(default_factory=list)
    props: list[PrevisProp] = Field(default_factory=list)
    camera: PrevisCamera = Field(default_factory=PrevisCamera)
    notes: str = Field(default="", description="Free-form staging intent (never stamped).")


class PrevisPlan(BaseModel):
    """The whole episode's pre-vis plan (one shot per manifest scene)."""

    project_id: str = ""
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    scenes: list[PrevisShot] = Field(min_length=1)


class CameraDirective(BaseModel):
    """Numeric pinhole directives derived from a shot — what prompts must respect."""

    lens_mm: float = Field(description="Fitted full-frame equivalent focal length.")
    cam_height_m: float = Field(description="Camera height above ground (position Y).")
    pitch_deg: float = Field(description="Camera pitch; negative looks down at the subject.")
    yaw_deg: float = Field(default=0.0, description="Camera yaw; the rig keeps the -Z axis.")
    fov_h_deg: float = Field(description="Horizontal field of view.")
    fov_v_deg: float = Field(description="Vertical field of view.")
    distance_m: float = Field(description="Camera-to-subject (centroid) distance.")
    orbit_radius_m: float = Field(description="Radius of the camera's orbit around the subject.")
    end_distance_m: float = Field(description="Distance at the end of a push_in/pull_out move.")
    camera_motion: str = Field(description="The shot's camera move name.")
    subject_screen_x: float = Field(description="Subject centroid screen X (0..1, left..right).")
    subject_screen_y: float = Field(description="Subject centroid screen Y (0..1, top..bottom).")
    target_position: list[float] = Field(description="Subject centroid the rig is framed on.")


@dataclass(frozen=True)
class PrevisRenderResult:
    """What :func:`render_shot_previs` produced for one shot."""

    depth_path: Path
    blocking_path: Path
    width: int
    height: int
    objects: int


# ---------------------------------------------------------------------------
# Pinhole camera math
# ---------------------------------------------------------------------------


def _sensor_dims(aspect_ratio: str) -> tuple[float, float]:
    """(sensor width mm, sensor height mm) for the output frame.

    Landscape 16:9 uses the full 36 mm width cropped to 20.25 mm height;
    portrait 9:16 rotates the camera, so the 36 mm side is vertical and the
    horizontal sensor is the 20.25 mm crop — this is why the same rig needs a
    LONGER lens in portrait to keep the subject's height framed identically.
    """
    if aspect_ratio == "16:9":
        return SENSOR_LONG_MM, SENSOR_SHORT_MM
    return SENSOR_SHORT_MM, SENSOR_LONG_MM


def _subject_reference(shot: PrevisShot) -> tuple[np.ndarray, float]:
    """Centroid of the actors' mid-body heights + the tallest subject height."""
    if shot.actors:
        points = np.array([actor.position for actor in shot.actors], dtype=np.float64)
        heights = np.array([actor.height_m for actor in shot.actors], dtype=np.float64)
        target = points.mean(axis=0)
        target[1] += float(heights.mean()) / 2.0
        return target, float(heights.max())
    return np.array([0.0, 0.9, 0.0], dtype=np.float64), 1.75


@dataclass(frozen=True)
class _CameraFrame:
    """World-space camera basis + pinhole tangents + raster size."""

    position: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    tan_h: float
    tan_v: float
    width: int
    height: int
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0


def _camera_frame(shot: PrevisShot, aspect_ratio: str) -> tuple[_CameraFrame, np.ndarray, float]:
    """Build the camera frame for a shot.

    Two rig modes, decided by the shot itself:

    - LEGACY (-Z rig, byte-identical to the historical behaviour): no
      ``look_at`` AND the subject centroid in front along -Z. The rig TILTS
      (pitch solves the vertical aim) but keeps its yaw on -Z, so horizontal
      offsets surface as off-center ``subject_screen_x`` — the framing error
      the director must correct, not something the rig silently hides.
    - 360° rig: ``look_at`` is set OR the centroid is NOT in front along -Z
      (reverse shots, side profiles, top-downs). The rig yaws AND pitches to
      aim at ``look_at`` (or the centroid when no aim point is given), so any
      world position rasterizes; ``yaw_deg`` reports the horizontal turn.

    Returns ``(frame, target, lens_mm)``.
    """
    cam_pos = np.array(shot.camera.position, dtype=np.float64)
    target, subject_h = _subject_reference(shot)
    rel = target - cam_pos
    distance = max(float(np.linalg.norm(rel)), 0.5)
    sensor_w, sensor_h = _sensor_dims(aspect_ratio)
    look_at = shot.camera.look_at
    legacy_rig = look_at is None and rel[2] < -0.1
    if legacy_rig:
        # Historical basis — kept byte-identical for every legacy shot.
        horiz = max(math.hypot(rel[0], rel[2]), 1e-6)
        pitch = math.atan2(rel[1], horiz)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)
        right = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, cos_p, sin_p])
        forward = np.array([0.0, sin_p, -cos_p])
        yaw_rad = 0.0
    else:
        # 360° rig: aim at look_at when given, else at the subject centroid.
        aim = (
            np.array(look_at, dtype=np.float64) - cam_pos
            if look_at is not None
            else rel
        )
        horiz = max(math.hypot(aim[0], aim[2]), 1e-6)
        pitch = math.atan2(aim[1], horiz)
        yaw_rad = math.atan2(aim[0], -aim[2]) if horiz > 1e-6 else 0.0
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)
        right = np.array([cos_y, 0.0, sin_y])
        up = np.array([-sin_y * sin_p, cos_p, cos_y * sin_p])
        forward = np.array([sin_y * cos_p, sin_p, -cos_y * cos_p])
    # Cinema v7: width-aware lens. The rig basis is built BEFORE the lens so
    # the actors' positions project onto the rig right axis: ``span_x`` is
    # the cast's horizontal screen span. A single actor (or actors stacked on
    # one screen vertical) gives span_x == 0 and keeps the historical
    # height-only fit byte-identical; a spread cast needs a WIDER lens so
    # every actor lands inside the horizontal FOV (adult_gon_vs_meruem: the
    # 56mm height fit cropped Meruem out of 9:16 two-shots).
    lens_by_height = sensor_h * distance * SUBJECT_FRAME_FILL / subject_h
    span_x = 0.0
    if len(shot.actors) > 1:
        offsets = np.array(
            [
                np.array(actor.position, dtype=np.float64) - cam_pos
                for actor in shot.actors
            ]
        )
        projected = offsets @ right
        span_x = float(projected.max() - projected.min())
    if span_x > _SPAN_EPS_M:
        lens_mm = min(lens_by_height, sensor_w * distance * SUBJECT_FRAME_FILL / span_x)
    else:
        lens_mm = lens_by_height
    lens_mm = min(max(lens_mm, 12.0), 200.0)
    tan_h = (sensor_w / 2.0) / lens_mm
    tan_v = (sensor_h / 2.0) / lens_mm
    width, height = RASTER_SIZES.get(aspect_ratio, RASTER_SIZES["9:16"])
    frame = _CameraFrame(
        position=cam_pos,
        right=right,
        up=up,
        forward=forward,
        tan_h=tan_h,
        tan_v=tan_v,
        width=width,
        height=height,
        yaw_rad=yaw_rad,
        pitch_rad=pitch,
    )
    return frame, target, lens_mm


def derive_camera_directive(shot: PrevisShot, aspect_ratio: str) -> CameraDirective:
    """Exact pinhole math: rig geometry + subject screen position for a shot.

    The lens is fitted so the tallest subject occupies ``SUBJECT_FRAME_FILL``
    of the frame's vertical extent (sensor model documented in
    :func:`_sensor_dims`). Pitch aims at the subject centroid; the screen
    position of the centroid is then projected through the pitched camera
    basis. Motion end points follow the declared move (push_in/pull_out scale
    the distance; orbit keeps the radius).
    """
    frame, target, lens_mm = _camera_frame(shot, aspect_ratio)
    rel = target - frame.position
    distance = max(float(np.linalg.norm(rel)), 0.5)
    x_c = float(rel @ frame.right)
    y_c = float(rel @ frame.up)
    d_c = max(float(rel @ frame.forward), 1e-6)
    ndc_x = (x_c / d_c) / frame.tan_h
    ndc_y = (y_c / d_c) / frame.tan_v
    subject_screen_x = round(0.5 + ndc_x / 2.0, 4)
    subject_screen_y = round(0.5 - ndc_y / 2.0, 4)
    # Rig aim angles (single source of truth: _camera_frame). Legacy shots
    # keep yaw 0.0 and the historical atan2(rel_y, horiz) pitch bit-for-bit.
    pitch_deg = math.degrees(frame.pitch_rad)
    yaw_deg = math.degrees(frame.yaw_rad)
    motion = shot.camera.motion
    if motion == "push_in":
        end_distance = distance * 0.6
    elif motion == "pull_out":
        end_distance = distance * 1.6
    else:
        end_distance = distance
    return CameraDirective(
        lens_mm=round(lens_mm, 2),
        cam_height_m=round(float(frame.position[1]), 3),
        pitch_deg=round(pitch_deg, 2),
        yaw_deg=round(yaw_deg, 2),
        fov_h_deg=round(math.degrees(2.0 * math.atan(frame.tan_h)), 2),
        fov_v_deg=round(math.degrees(2.0 * math.atan(frame.tan_v)), 2),
        distance_m=round(distance, 3),
        orbit_radius_m=round(distance, 3),
        end_distance_m=round(end_distance, 3),
        camera_motion=motion,
        subject_screen_x=subject_screen_x,
        subject_screen_y=subject_screen_y,
        target_position=[round(float(v), 3) for v in target],
    )


# ---------------------------------------------------------------------------
# NumPy Z-buffer rasterizer (depth + blocking PNGs, < 100 ms/shot)
# ---------------------------------------------------------------------------


def _ray_dirs(frame: _CameraFrame) -> np.ndarray:
    """Per-pixel world-space ray directions (H, W, 3) float32, unit length."""
    px = (np.arange(frame.width, dtype=np.float32) + 0.5) / frame.width * 2.0 - 1.0
    py = 1.0 - (np.arange(frame.height, dtype=np.float32) + 0.5) / frame.height * 2.0
    ndc_x, ndc_y = np.meshgrid(px, py)
    d_x = ndc_x * frame.tan_h
    d_y = ndc_y * frame.tan_v
    # frame.forward points AT the scene (see _project_points: visible = rel @
    # forward > 0), so rays travel along +forward. Flipping this sign sends
    # every ray backwards and blanks the whole rasterizer.
    d_z = np.ones_like(ndc_x)
    dirs = (
        d_x[..., None] * frame.right
        + d_y[..., None] * frame.up
        + d_z[..., None] * frame.forward
    ).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs


def _project_points(frame: _CameraFrame, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points -> pixel coords + visibility mask (in front of the camera)."""
    rel = points - frame.position
    x_c = rel @ frame.right
    y_c = rel @ frame.up
    d_c = rel @ frame.forward
    visible = d_c > 1e-6
    safe_d = np.where(visible, d_c, 1.0)
    px = ((x_c / safe_d) / frame.tan_h + 1.0) / 2.0 * frame.width
    py = (1.0 - (y_c / safe_d) / frame.tan_v) / 2.0 * frame.height
    return px, py, visible


def _screen_bbox(frame: _CameraFrame, points: np.ndarray, margin: int = 3) -> tuple[int, int, int, int]:
    """Pixel bounding box (x0, y0, x1, y1) covering ``points``, clipped to the raster."""
    px, py, visible = _project_points(frame, points)
    if not visible.any():
        return 0, 0, 0, 0
    x0 = max(int(px[visible].min()) - margin, 0)
    y0 = max(int(py[visible].min()) - margin, 0)
    x1 = min(int(px[visible].max()) + margin + 1, frame.width)
    y1 = min(int(py[visible].max()) + margin + 1, frame.height)
    return x0, y0, x1, y1


def _rasterize_cylinder(
    frame: _CameraFrame,
    dirs: np.ndarray,
    center: np.ndarray,
    y0: float,
    y1: float,
    radius: float,
    depth_buf: np.ndarray,
    id_buf: np.ndarray,
    obj_id: int,
) -> None:
    """Vertical-cylinder intersection (actor capsule stand-in), Z-buffered."""
    axis_points = np.array(
        [
            [center[0] - radius, y0, center[2] - radius],
            [center[0] + radius, y0, center[2] + radius],
            [center[0] - radius, y1, center[2] + radius],
            [center[0] + radius, y1, center[2] - radius],
        ],
        dtype=np.float64,
    )
    x0, y0_px, x1, y1_px = _screen_bbox(frame, axis_points)
    if x1 <= x0 or y1_px <= y0_px:
        return
    sub = dirs[y0_px:y1_px, x0:x1]
    origin = frame.position.astype(np.float32)
    rel_x = origin[0] - center[0]
    rel_z = origin[2] - center[2]
    d_x = sub[..., 0]
    d_y = sub[..., 1]
    d_z = sub[..., 2]
    a = d_x * d_x + d_z * d_z
    b = 2.0 * (rel_x * d_x + rel_z * d_z)
    c = rel_x * rel_x + rel_z * rel_z - radius * radius
    disc = b * b - 4.0 * a * c
    valid = (disc >= 0.0) & (a > 1e-12)
    safe_disc = np.sqrt(np.where(valid, disc, 0.0))
    safe_a = np.where(a > 1e-12, a, 1.0)
    t_near = (-b - safe_disc) / (2.0 * safe_a)
    t_far = (-b + safe_disc) / (2.0 * safe_a)
    t = np.where(c < 0.0, t_far, t_near)  # inside-out rays exit at t_far
    y_hit = origin[1] + t * d_y
    valid &= (t > 1e-6) & (y_hit >= y0) & (y_hit <= y1)
    if not valid.any():
        return
    region = depth_buf[y0_px:y1_px, x0:x1]
    closer = valid & (t < region)
    region[closer] = t[closer]
    ids = id_buf[y0_px:y1_px, x0:x1]
    ids[closer] = obj_id


def _rasterize_box(
    frame: _CameraFrame,
    dirs: np.ndarray,
    center: np.ndarray,
    size: np.ndarray,
    depth_buf: np.ndarray,
    id_buf: np.ndarray,
    obj_id: int,
) -> None:
    """Axis-aligned box intersection (slab method), Z-buffered."""
    half = size / 2.0
    lo = center - half
    hi = center + half
    corners = np.array(
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [lo[0], hi[1], hi[2]],
            [hi[0], hi[1], hi[2]],
        ],
        dtype=np.float64,
    )
    x0, y0_px, x1, y1_px = _screen_bbox(frame, corners)
    if x1 <= x0 or y1_px <= y0_px:
        return
    sub = dirs[y0_px:y1_px, x0:x1]
    origin = frame.position.astype(np.float32)
    # Slab method: intersect the ray with each axis slab. t_near starts at
    # -inf and t_far at +inf so the maximum/minimum below SHRINK the interval;
    # inverted seeds would keep the interval empty and blank every prop.
    t_near = np.full(sub.shape[:2], -np.inf, dtype=np.float32)
    t_far = np.full(sub.shape[:2], np.inf, dtype=np.float32)
    for axis in range(3):
        d = sub[..., axis]
        d_safe = np.where(np.abs(d) < 1e-12, 1e-12, d)
        inv = 1.0 / d_safe
        t1 = (lo[axis] - origin[axis]) * inv
        t2 = (hi[axis] - origin[axis]) * inv
        t_axis_min = np.minimum(t1, t2)
        t_axis_max = np.maximum(t1, t2)
        t_near = np.maximum(t_near, t_axis_min)
        t_far = np.minimum(t_far, t_axis_max)
    valid = (t_far >= np.maximum(t_near, 0.0)) & (t_near > 1e-6)
    t_hit = np.where(t_near > 1e-6, t_near, t_far)
    if not valid.any():
        return
    region = depth_buf[y0_px:y1_px, x0:x1]
    closer = valid & (t_hit < region)
    region[closer] = t_hit[closer]
    ids = id_buf[y0_px:y1_px, x0:x1]
    ids[closer] = obj_id


def _draw_arrow(
    frame: _CameraFrame,
    rgb: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    """Plot a sampled world-space segment as a 3x3-pixel dashed line."""
    count = 24
    points = start[None, :] + (end - start)[None, :] * np.linspace(0.0, 1.0, count)[:, None]
    px, py, visible = _project_points(frame, points)
    h, w = rgb.shape[:2]
    for index in range(count):
        if index % 2 == 1 or not visible[index]:
            continue
        cx, cy = int(px[index]), int(py[index])
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                yy, xx = cy + dy, cx + dx
                if 0 <= yy < h and 0 <= xx < w:
                    rgb[yy, xx] = color


def render_shot_previs(
    shot: PrevisShot,
    aspect_ratio: str,
    depth_path: Path,
    blocking_path: Path,
) -> PrevisRenderResult:
    """Rasterize one shot into a depth map (L) and a blocking diagram (RGB).

    Pure NumPy Z-buffer: actors as vertical capsules (cylinder intersection),
    props as axis-aligned boxes (slab method), plus a ground plane at y=0.
    Depth is normalized per shot (2nd..98th percentile of visible depths) so
    NEAR pixels are bright and FAR pixels dark. No GPU, no browser: the whole
    shot stays under 100 ms.
    """
    frame, _target, _lens = _camera_frame(shot, aspect_ratio)
    dirs = _ray_dirs(frame)
    depth_buf = np.full((frame.height, frame.width), np.inf, dtype=np.float32)
    id_buf = np.zeros((frame.height, frame.width), dtype=np.int32)

    # Ground plane y=0 (id 0 = ground/background).
    d_y = dirs[..., 1]
    ground = d_y < -1e-6
    if ground.any():
        t_ground = np.where(ground, -frame.position[1] / np.where(ground, d_y, -1.0), np.inf)
        ground &= t_ground > 1e-6  # intersection must be IN FRONT of the camera
        closer = ground & (t_ground < depth_buf)
        depth_buf[closer] = t_ground[closer]

    # Props first (ids 100+), then actors (ids 1..) so equal-depth ties resolve
    # deterministically in favor of the Z-buffer minimum anyway.
    objects = 0
    for index, prop in enumerate(shot.props):
        _rasterize_box(
            frame,
            dirs,
            np.array(prop.position, dtype=np.float64),
            np.array(prop.size, dtype=np.float64),
            depth_buf,
            id_buf,
            100 + index,
        )
        objects += 1
    for index, actor in enumerate(shot.actors):
        pos = np.array(actor.position, dtype=np.float64)
        _rasterize_cylinder(
            frame,
            dirs,
            pos,
            float(pos[1]),
            float(pos[1] + actor.height_m),
            0.28,
            depth_buf,
            id_buf,
            index + 1,
        )
        objects += 1

    # Depth image: percentile-normalized, near = bright.
    hit = np.isfinite(depth_buf)
    depth_img = np.zeros((frame.height, frame.width), dtype=np.uint8)
    if hit.any():
        z_vals = depth_buf[hit]
        z_near = max(0.05, float(np.percentile(z_vals, 2.0)))
        z_far = max(z_near + 1.0, float(np.percentile(z_vals, 98.0)))
        norm = np.clip((z_far - depth_buf) / (z_far - z_near), 0.0, 1.0)
        norm[~hit] = 0.0
        depth_img = (norm * 255.0).astype(np.uint8)

    # Blocking image: ground shade, object colors, facing arrows, camera footprint.
    rgb = np.empty((frame.height, frame.width, 3), dtype=np.uint8)
    rgb[:] = BG_COLOR
    rgb[ground & hit] = GROUND_COLOR
    # id 0 = ground/background (already shaded), ids 1..N = actors, 100+ = props.
    palette = np.array([GROUND_COLOR, *ACTOR_PALETTE, PROP_COLOR], dtype=np.uint8)
    colored = palette[np.minimum(id_buf, len(palette) - 1)]
    rgb = np.where(id_buf[..., None] > 0, colored, rgb)
    for index, actor in enumerate(shot.actors):
        pos = np.array(actor.position, dtype=np.float64)
        rad = math.radians(actor.facing_deg)
        direction = np.array([math.sin(rad), 0.0, -math.cos(rad)])
        start = pos + direction * 0.4 + np.array([0.0, 0.03, 0.0])
        end = pos + direction * 1.4 + np.array([0.0, 0.03, 0.0])
        _draw_arrow(frame, rgb, start, end, ARROW_COLOR)
    # Camera footprint: the two bottom frustum rays projected onto the ground.
    origin = frame.position
    for corner in (dirs[frame.height - 1, 0], dirs[frame.height - 1, frame.width - 1]):
        if corner[1] < -1e-6 and -origin[1] / corner[1] > 0:
            t = -origin[1] / corner[1]
            foot = origin + corner * t
            _draw_arrow(
                frame,
                rgb,
                np.array([origin[0], 0.02, origin[2]]),
                np.array([foot[0], 0.02, foot[2]]),
                FOOTPRINT_COLOR,
            )

    depth_path = Path(depth_path)
    blocking_path = Path(blocking_path)
    depth_path.parent.mkdir(parents=True, exist_ok=True)
    blocking_path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(depth_img, "L").save(depth_path)
    Image.fromarray(rgb, "RGB").save(blocking_path)
    return PrevisRenderResult(
        depth_path=depth_path,
        blocking_path=blocking_path,
        width=frame.width,
        height=frame.height,
        objects=objects,
    )


# ---------------------------------------------------------------------------
# Three.js viewer (self-contained interactive HTML)
# ---------------------------------------------------------------------------

_VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Pre-vis viewer \u2014 {project_id}</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #101016; color: #e8e8f0;
    font-family: system-ui, sans-serif; overflow: hidden; }}
  #ui {{ position: fixed; top: 10px; left: 10px; z-index: 10; display: flex;
    gap: 8px; align-items: center; background: rgba(16,16,22,0.85);
    padding: 8px 12px; border-radius: 8px; }}
  select, button {{ background: #22222e; color: #e8e8f0; border: 1px solid #444;
    border-radius: 6px; padding: 4px 10px; font-size: 13px; cursor: pointer; }}
  #hint {{ position: fixed; bottom: 10px; left: 10px; z-index: 10; opacity: 0.6;
    font-size: 12px; }}
</style>
<script type="importmap">
{{"imports": {{"three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"}}}}
</script>
</head>
<body>
<div id="ui">
  <button id="prev">&#9664;</button>
  <select id="shotSelect"></select>
  <button id="next">&#9654;</button>
  <span id="label"></span>
</div>
<div id="hint">drag: orbit \u00b7 wheel: zoom \u00b7 right-drag: pan</div>
<script type="module">
import * as THREE from "three";
import {{ OrbitControls }} from "three/addons/controls/OrbitControls.js";

const PLAN = {plan_json};
const PALETTE = {palette_json};
const PROP_COLOR = {prop_color_json};

const viewport = document.getElementById("viewport") || document.body;
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101016);
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 200);
const controls = new OrbitControls(camera, renderer.domElement);

const groups = PLAN.scenes.map((shot, index) => {{
  const group = new THREE.Group();
  group.name = "shot_" + shot.scene_id;
  const grid = new THREE.GridHelper(30, 30, 0x333344, 0x222230);
  group.add(grid);
  let sumX = 0, sumZ = 0, count = 0;
  let actorIdx = 0;
  for (const actor of shot.actors) {{
    const [x, y, z] = actor.position;
    // Palette by the actor's index WITHIN the scene — the same mapping the
    // Python blocking PNGs use (never rotated by the scene index).
    const color = PALETTE[actorIdx % PALETTE.length];
    actorIdx += 1;
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(0.28, 0.28, actor.height_m, 16),
      new THREE.MeshLambertMaterial({{ color }})
    );
    body.position.set(x, y + actor.height_m / 2, z);
    group.add(body);
    const head = new THREE.Mesh(
      new THREE.SphereGeometry(0.16, 12, 12),
      new THREE.MeshLambertMaterial({{ color: 0xe8e8f0 }})
    );
    head.position.set(x, y + actor.height_m + 0.16, z);
    group.add(head);
    const rad = (actor.facing_deg || 0) * Math.PI / 180;
    const arrow = new THREE.ArrowHelper(
      new THREE.Vector3(Math.sin(rad), 0, -Math.cos(rad)),
      new THREE.Vector3(x, y + 0.05, z), 1.2, 0xebebf0, 0.3, 0.18);
    group.add(arrow);
    sumX += x; sumZ += z; count += 1;
  }}
  for (const prop of shot.props) {{
    const [x, y, z] = prop.position;
    const [w, h, d] = prop.size;
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(w, h, d),
      new THREE.MeshLambertMaterial({{ color: PROP_COLOR, wireframe: false }})
    );
    box.position.set(x, y, z);
    group.add(box);
  }}
  const cam = shot.camera || {{ position: [0, 1.6, 8] }};
  const camMarker = new THREE.Mesh(
    new THREE.ConeGeometry(0.18, 0.5, 12),
    new THREE.MeshBasicMaterial({{ color: 0x5f7da5 }})
  );
  camMarker.position.set(cam.position[0], cam.position[1], cam.position[2]);
  // The aim point wins over the actor centroid: a shot with look_at is framed
  // on THAT point (reverse/side/top-down rigs, rule-of-thirds framing).
  const target = cam.look_at ? new THREE.Vector3(cam.look_at[0], cam.look_at[1], cam.look_at[2])
                 : count > 0 ? new THREE.Vector3(sumX / count, 0.9, sumZ / count)
                 : new THREE.Vector3(0, 0.9, 0);
  camMarker.lookAt(target);
  camMarker.rotateX(-Math.PI / 2);
  group.add(camMarker);
  const light = new THREE.DirectionalLight(0xffffff, 1.1);
  light.position.set(5, 10, 7);
  group.add(light, new THREE.AmbientLight(0x8888aa, 0.7));
  group.userData.target = target;
  group.userData.camPos = cam.position;
  scene.add(group);
  return group;
}});

const select = document.getElementById("shotSelect");
const label = document.getElementById("label");
PLAN.scenes.forEach((shot, index) => {{
  const option = document.createElement("option");
  option.value = String(index);
  option.textContent = "scene " + shot.scene_id + " (" + shot.actors.length + " actors)";
  select.appendChild(option);
}});

let current = 0;
function show(index) {{
  current = ((index % groups.length) + groups.length) % groups.length;
  groups.forEach((group, i) => {{ group.visible = i === current; }});
  const shot = PLAN.scenes[current];
  const group = groups[current];
  camera.position.set(group.userData.camPos[0], group.userData.camPos[1], group.userData.camPos[2]);
  controls.target.copy(group.userData.target);
  controls.update();
  select.value = String(current);
  label.textContent = "scene " + shot.scene_id + " \u00b7 " + ((shot.camera || {{}}).motion || "static");
}}
select.addEventListener("change", () => show(Number(select.value)));
document.getElementById("prev").addEventListener("click", () => show(current - 1));
document.getElementById("next").addEventListener("click", () => show(current + 1));
window.addEventListener("resize", () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});
show(0);
renderer.setAnimationLoop(() => {{ controls.update(); renderer.render(scene, camera); }});
</script>
</body>
</html>
"""


def _hex_color(rgb: tuple[int, int, int]) -> str:
    """CSS hex string for an RGB tuple — the format Three.js ``Color.set`` parses.

    ``MeshLambertMaterial({ color })`` runs ``Color.set(value)``, which only
    understands numbers/strings/Colors: an ``[r, g, b]`` array is silently
    ignored and the mesh renders default white instead of the blocking colour.
    """
    r, g, b = rgb
    return f"#{r:02x}{g:02x}{b:02x}"


def write_threejs_viewer(plan: PrevisPlan, dest: Path) -> Path:
    """Write the self-contained interactive Three.js viewer for ``plan``.

    The plan JSON is embedded verbatim; Three.js itself loads from a CDN at
    view time (no build step, no local dependency). Actor colors match the
    Python blocking palette so the viewer and the PNGs read as one system.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    plan_json = json.dumps(plan.model_dump(mode="json"), ensure_ascii=False).replace("</", "<\\/")
    html = _VIEWER_TEMPLATE.format(
        project_id=plan.project_id or "previs",
        plan_json=plan_json,
        palette_json=json.dumps([_hex_color(color) for color in ACTOR_PALETTE]),
        prop_color_json=json.dumps(_hex_color(PROP_COLOR)),
    )
    dest.write_text(html, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# LLM plan generation (JSON-retry, manifest alignment)
# ---------------------------------------------------------------------------

PREVIS_SYSTEM_PROMPT = """You are the STAGING DIRECTOR of a live-action action reel. \
You block fights in a 3D world BEFORE any frame is rendered.

WORLD CONVENTS (non-negotiable):
- Right-handed world metres, Y is UP. The ground is y = 0.
- The default camera looks down the -Z axis from +Z: an actor at [0, 0, 0] \
facing 0 degrees faces the camera.
- One actor unit is ~1.75 m tall. Keep actors 1.5-4 m apart for a duel; \
props (pillars, cars, debris) give the fight real spatial logic.
- Positions are FEET for actors, CENTER for props.

For EVERY scene you receive, output one shot:
- "actors": every character_refs slug of that scene, with a position that \
tells the story (distance, height advantage, circling), facing_deg pointing \
at the opponent (0 = toward -Z, 90 = toward +X, 180 = away, -90 = toward -X).
- "props": optional static blockers that justify the geography.
- "camera": position (start at [0, 1.6, 8] eye level unless the shot demands \
otherwise), optional "look_at": [x, y, z] aim point — set it whenever the shot \
is NOT the default front-on rig (reverse shots behind the cast, side profiles, \
top-downs, rule-of-thirds off-center framing); the rig then yaws freely to \
aim at that point, and omit it only for the classic -Z front-on shot — plus \
motion from: static, push_in, pull_out, pan_left, pan_right, \
tilt_up, orbit, handheld_shake.

Reply with ONE JSON object only, no prose:
{"scenes": [{"scene_id": 1, "actors": [{"name": "slug", "position": [x, y, z], \
"height_m": 1.75, "facing_deg": 0, "role": "fighter"}], "props": [{"name": \
"pillar", "position": [x, y, z], "size": [w, h, d], "kind": "blocker"}], \
"camera": {"position": [x, y, z], "look_at": [x, y, z], "motion": "push_in"}, \
"notes": ""}]}

Cover EVERY scene_id you are given, in order. Never invent scene ids."""


def _extract_json(raw: str) -> str:
    """Strip <think> blocks and ``` fences; return the raw JSON text."""
    text = _THINK_BLOCK_RE.sub("", raw)
    match = _FENCED_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _build_previs_user_prompt(manifest: ProjectManifest) -> str:
    lines = [
        f"Episode: {manifest.title} ({manifest.project_id})",
        f"Aspect ratio: {manifest.aspect_ratio} (the rig adapts; block in world metres anyway).",
        "",
        "Characters:",
    ]
    for name in manifest.characters:
        slug = slugify_name(name)
        profile = manifest.character_profiles.get(slug, "")
        lines.append(f"- {name} (slug: {slug}): {profile or 'no profile sheet'}")
    lines.append("")
    lines.append("Scenes to block (EVERY one, in order):")
    for scene in manifest.scenes:
        refs = ", ".join(scene.character_refs) if scene.character_refs else "(no characters)"
        lines.append(
            f"- scene {scene.scene_id} ({scene.duration_sec:.1f}s, refs: {refs}): "
            f"{scene.image_prompt[:220]}"
        )
    lines.append("")
    lines.append("Reply with the JSON object only.")
    return "\n".join(lines)


def _default_camera_z(image_prompt: str) -> float:
    """Deterministic camera distance (world metres) from the framing words.

    ``close-up`` -> 2.6 m, ``wide``/``long shot``/``establishing`` -> 8.0 m,
    anything else -> 4.5 m (medium). "widescreen" is a FORMAT clause
    (16:9 reels), never a wide-shot framing cue, so it is stripped first.
    """
    text = image_prompt.lower()
    if "close-up" in text or "close up" in text or "extreme close" in text:
        return 2.6
    framing = text.replace("widescreen", "")
    if "wide" in framing or "long shot" in framing or "establishing" in framing:
        return 8.0
    return 4.5


def _default_shot(scene: Scene) -> PrevisShot:
    """Deterministic fallback shot with the sacred 180-degree fight blocking.

    Two characters ALWAYS face each other across the axis: the FIRST ref
    attacks from screen LEFT (x=-2.2, facing_deg=90 toward +X), the second
    defends/counters from screen RIGHT (x=+2.2, facing_deg=-90 toward -X).
    The camera sits at the framing distance the image_prompt asks for
    (:func:`_default_camera_z`). One character or none keeps the centered
    eye-level line-up.
    """
    refs = scene.character_refs
    count = len(refs)
    actors: list[PrevisActor] = []
    if count == 2:
        layout = [(-2.2, 90.0), (2.2, -90.0)]
    else:
        layout = [((index - (count - 1) / 2.0) * 1.6, 0.0) for index in range(count)]
    for index, slug in enumerate(refs):
        x, facing = layout[index]
        actors.append(PrevisActor(name=slug, position=[x, 0.0, 0.0], facing_deg=facing))
    camera = PrevisCamera(position=[0.0, 1.6, _default_camera_z(scene.image_prompt)])
    return PrevisShot(scene_id=scene.scene_id, actors=actors, camera=camera)


def _align_raw_scenes(raw: Any, manifest: ProjectManifest) -> list[PrevisShot]:
    """Align the LLM's raw scene list to the manifest scene ids.

    Every manifest scene gets exactly one shot, in order: the LLM entry when
    its scene_id matches (validated by Pydantic — an invalid entry fails the
    whole generation and triggers the JSON-retry), a deterministic default
    shot otherwise. Unknown scene ids are dropped. Mechanical fields
    (project_id, aspect_ratio) are stamped by the caller, never trusted.
    """
    if not isinstance(raw, list):
        raise TypeError("previs plan 'scenes' must be a list")
    by_id: dict[int, dict[str, Any]] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            raise TypeError("each previs scene must be a JSON object")
        scene_id = entry.get("scene_id")
        if isinstance(scene_id, bool) or not isinstance(scene_id, (int, str)):
            raise TypeError("each previs scene needs an integer scene_id")
        try:
            by_id[int(scene_id)] = entry
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid scene_id {scene_id!r}") from exc
    shots: list[PrevisShot] = []
    for scene in manifest.scenes:
        entry = by_id.pop(scene.scene_id, None)
        if entry is None:
            shots.append(_default_shot(scene))
        else:
            shots.append(PrevisShot.model_validate(entry))
    return shots


def generate_previs_plan(
    manifest: ProjectManifest,
    *,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> PrevisPlan:
    """Generate the validated :class:`PrevisPlan` for ``manifest`` via the local LLM.

    JSON-correction retries always run like the director's: the exact Pydantic
    error is fed back and generation retries up to ``MAX_ATTEMPTS`` times.
    The raw scene list is aligned to the manifest (defaults for missing
    scenes, unknown ids dropped) BEFORE validation, so a usable plan always
    covers every scene.
    """
    settings = settings or get_settings()
    client = client or OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": PREVIS_SYSTEM_PROMPT},
        {"role": "user", "content": _build_previs_user_prompt(manifest)},
    ]
    last_error = ""
    for _attempt in range(MAX_ATTEMPTS):
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.2,
            # Qwen4 on Strata: thinking OFF for pre-vis. The plan is rigid
            # JSON staging — a <think> block only burns tokens (and with
            # max_tokens=4096 it truncated 12-18 scene plans into the
            # deterministic fallback). 16384 leaves room for the FULL
            # episode: trailer fight reels plan 24-32 scenes and 8192
            # truncated those too.
            max_tokens=16384,
            extra_body={"top_k": 20, "reasoning_effort": "none"},
        )
        raw = response.choices[0].message.content or ""
        try:
            data = json.loads(_extract_json(raw))
            if not isinstance(data, dict):
                raise TypeError("previs plan must be a JSON object")
            shots = _align_raw_scenes(data.get("scenes"), manifest)
            return PrevisPlan(
                project_id=manifest.project_id,
                aspect_ratio=manifest.aspect_ratio,
                scenes=shots,
            )
        except (json.JSONDecodeError, TypeError, ValidationError, ValueError) as exc:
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
    raise PrevisError(last_error)


# ---------------------------------------------------------------------------
# build_previs: orchestration + render-time Framing injection (no manifest stamping)
# ---------------------------------------------------------------------------


def _directive_clause(directive: CameraDirective) -> str:
    """The deterministic 'Framing:' sentence stamped into image prompts.

    Cinema v7: ZERO physical-camera vocabulary. The clause describes frame
    GEOMETRY only (lens, elevation, pitch, subject placement, distance,
    move) — the legacy 'camera height' / 'camera move' wording taught the
    generative models to render a physical camera and crew INTO the keyframes
    (adult_gon_vs_meruem). The yaw fragment only appears when the rig
    actually turned (360° shots).
    """
    yaw_fragment = (
        f", yaw {directive.yaw_deg:+.1f}deg" if abs(directive.yaw_deg) > 1e-9 else ""
    )
    clause = (
        f"{directive.lens_mm:.0f}mm full-frame lens from "
        f"{directive.cam_height_m:.2f}m elevation, "
        f"pitch {directive.pitch_deg:+.1f}deg{yaw_fragment}, "
        f"subject at screen ({directive.subject_screen_x:.2f}, "
        f"{directive.subject_screen_y:.2f}), {directive.distance_m:.1f}m "
        f"distance, {directive.camera_motion} movement"
    )
    if directive.camera_motion in ("push_in", "pull_out"):
        clause += f" ending at {directive.end_distance_m:.1f}m"
    elif directive.camera_motion == "orbit":
        clause += f" on a {directive.orbit_radius_m:.1f}m arc"
    return clause


def _stamp_camera_rig(prompt: str, directive: CameraDirective, atmosphere: str) -> str:
    """Idempotently inject the framing clause; 'Color atmosphere:' stays last.

    Any previous framing block (the Cinema v7 'Framing:' marker OR the legacy
    'Camera rig:' marker, so previously-stamped projects re-stamp cleanly)
    and 'Color atmosphere:' suffix are stripped first, so repeated builds
    never duplicate them (the same discipline as the supervisor's atmosphere
    re-stamp).
    """
    base = _COLOR_ATMOSPHERE_RE.sub("", prompt)
    base = _CAMERA_RIG_RE.sub("", base).rstrip()
    out = f"{base} Framing: {_directive_clause(directive)}."
    if atmosphere:
        out += f" Color atmosphere: {atmosphere}."
    return out


def build_previs(
    project_dir: Path,
    *,
    apply_prompts: bool = True,
    force: bool = False,
    client: OpenAI | None = None,
    settings: Settings | None = None,
) -> PrevisPlan:
    """Build the full FASE B pre-vis for a project (idempotent).

    Generates (or repairs) the 3D plan, rasterizes depth + blocking PNGs into
    ``00_previs/`` (skipping existing assets unless ``force``), writes
    ``00_previs/viewer.html`` and persists the asset paths on the manifest.
    The LLM plan is cached to ``00_previs/previs.json`` and reused on later
    runs; ``force`` regenerates it. An unrepairable LLM plan falls back to
    deterministic default shots: the pre-vis never blocks the pipeline.

    Framing injection is IN-MEMORY at render time: the cached plan feeds
    :func:`studio.comfy._framed_scene_prompt`, which derives the numeric
    ``Framing:`` clause per scene when its keyframe renders. The manifest's
    ``image_prompt`` is never stamped or persisted anymore; ``apply_prompts``
    remains for backward compatibility as a vestigial no-op.
    """
    project_dir = Path(project_dir)
    manifest = load_manifest(project_dir)
    previs_dir = project_dir / "00_previs"
    previs_dir.mkdir(parents=True, exist_ok=True)
    plan_path = previs_dir / "previs.json"
    plan: PrevisPlan | None = None
    if not force and plan_path.is_file():
        try:
            plan = PrevisPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        except ValidationError:
            plan = None  # corrupt cache: fall through to LLM generation
    if plan is not None:
        # The manifest may have grown since the plan was cached: give every
        # scene a shot so the per-scene lookup below never misses.
        covered = {shot.scene_id for shot in plan.scenes}
        for scene in manifest.scenes:
            if scene.scene_id not in covered:
                plan.scenes.append(_default_shot(scene))
    if plan is None:
        try:
            plan = generate_previs_plan(manifest, client=client, settings=settings)
        except PrevisError as exc:
            # Deterministic fallback. Deliberately NOT cached: a transient
            # LLM failure must not pin the degraded plan until --force. The
            # degradation is NEVER silent: blocking/camera are generic, so
            # the operator must SEE that the plan fell back.
            warnings.warn(
                f"previs LLM plan failed ({exc}); using deterministic default "
                "shots — blocking and camera are generic until a rerun with "
                "--force succeeds",
                RuntimeWarning,
                stacklevel=2,
            )
            plan = PrevisPlan(
                project_id=manifest.project_id,
                aspect_ratio=manifest.aspect_ratio,
                scenes=[_default_shot(scene) for scene in manifest.scenes],
            )
        else:
            cached = plan.model_dump_json(indent=2, ensure_ascii=False)
            plan_path.write_text(cached, encoding="utf-8")
    shots_by_id = {shot.scene_id: shot for shot in plan.scenes}
    for scene in manifest.scenes:
        shot = shots_by_id[scene.scene_id]
        depth_rel = f"00_previs/scene_{scene.scene_id:02d}_depth.png"
        block_rel = f"00_previs/scene_{scene.scene_id:02d}_blocking.png"
        depth_path = project_dir / depth_rel
        block_path = project_dir / block_rel
        if force or not (depth_path.is_file() and block_path.is_file()):
            render_shot_previs(shot, manifest.aspect_ratio, depth_path, block_path)
        scene.previs_depth_path = depth_rel
        scene.previs_blocking_path = block_rel
        # Framing injection moved to render time (in-memory): the cached
        # previs.json plan feeds comfy._framed_scene_prompt, which derives
        # the numeric 'Framing:' clause per scene when its keyframe renders.
        # The manifest's image_prompt is NEVER stamped/persisted anymore
        # (the old build-time stamp polluted the manifest and needed
        # idempotent stripping on every re-stamp). ``apply_prompts`` stays
        # in the signature for backward compatibility as a no-op.
    write_threejs_viewer(plan, previs_dir / "viewer.html")
    persist_manifest(project_dir, manifest)
    return plan
