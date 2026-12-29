# Kling 4.5 cut quality: blockbuster grade, assembly trims, native L-cut, reactive score, impact FX

Objective: bring the final assembly to Kling 4.5-grade pacing/sharpness/transitions with 100% backward compatibility of old manifests.
Branch: `feat/kling-cut-quality` · Delivery: local work-unit commits (push/PR left to the user) · Runner: `uv run pytest`

## Specs

- S1: Exact new `Scene` fields: `trim_start_sec` / `trim_end_sec` (`float`, default `0.0`, `ge=0.0, le=5.0`), `audio_bleed_sec` (default `0.08`, `ge=0.0, le=0.5`), `impact_timestamps_sec: list[float]` (default `[]`), `music_volume: float | None` (default `None`, `ge=0.0, le=2.0`); `ProjectManifest.music_start_sec` (default `0.0`, `ge=0.0`). Old manifests must load unchanged (defaults only).
- S2: Preset `"blockbuster_vfx"` → exact filter string `"eq=contrast=1.07:saturation=1.12:gamma=1.02,unsharp=5:5:0.45:5:5:0.0"` (zero noise/vignette). `:flags=lanczos` appended to every video `scale=` filter in `_build_graph`.
- S3: `plan_scenes`: `clip_dur = raw_clip_dur - trim_start_sec - trim_end_sec`; if `<= MIN_CLIP_DURATION` raise a clear `RuntimeError`. Graph prepends `trim=start=...:duration=...,setpts=PTS-STARTPTS` before any timing stage; no trims → historical graph untouched.
- S4: Native L-cut (only in `native_av_mode`): concat `v=1:a=0`; per-scene audio `aresample,atrim=start={trim_start}:duration={eff+bleed},asetpts,volume={NATIVE_AV_FOLEY_VOLUME}` + micro-fades + `adelay` at the content start; mix `amix=inputs={count}:duration=longest:normalize=0,atrim=duration={total},apad=whole_dur={total}` → `[ca]`. TTS branch untouched (`concat=n=N:v=1:a=1`).
- S5: `_append_music_branch` gains `music_start_sec=0.0` and `scene_music_windows: list[tuple[float, float, float]] | None = None`; the default branch stays byte-identical to the historical form. With a start: `atrim` the tail + `adelay` + `apad=whole_dur={total}`. Per-scene windows: relative gain `volume={music_volume/MUSIC_VOLUME}:enable='between(t,start,end)'` before the final bed gain (which always stays last).
- S6: `impact_timestamps_sec` → per-scene flash (`eq=brightness=0.28:contrast=1.18:enable='between(t,...)'`, 85 ms) + micro-shake (4% Lanczos overscan + sine-offset crop, 220 ms, amplitude 10, freq 75), content-relative timestamps, applied after scale/crop/fps and before `tpad`; empty list = zero extra filters.
- S7: Subtitles follow the assembly trim: `_resolve_native_audio` cuts the foley track (or the clip demux) to the audible window (`-ss {trim_start}` / `-t {eff_dur}`) when `trim_start_sec > 0`; no trim → historical zero-cost path (file returned as-is, no subprocess).

## Tasks

- T1 (S1–S7, inline): implement changes 1–5 in `src/studio/schemas.py`, `src/studio/assemble.py`, `src/studio/subtitles.py`, `src/studio/cli.py`; update the 6 existing tests broken by the graph changes. — done (commit in Log L5)
- T2 (S1–S7, inline): new self-contained suite `tests/test_kling_cut.py` (19 tests: blockbuster preset, trims + error, L-cut drift/bleed/fades, `music_start_sec` + `music_volume` + byte-identical default branch, impact FX flash/shake/empty, subtitle trim alignment). — done (commit in Log L6)
- T3 (close, inline): full verification — `uv run pytest` green (old + new) and `uv run ruff check .` clean. — done (evidence in Log L4)

## Log

- L1 (user, original request, from session checkpoint): "Mejorar el montaje final (`src/studio/assemble.py`, `schemas.py`, `subtitles.py`, `cli.py`) a ritmo/nitidez/transiciones nivel Kling 4.5 con 100% retrocompatibilidad de manifiestos antiguos, implementando exactamente 6 cambios y dejados por tests nuevos + suite `uv run pytest` 100% verde." Plus: "TRABAJA TODO INLINE EN ESTA SESIÓN: NO lances subagentes ni delegues tareas con herramientas de subagente."
- L2 (analysis): the 6 changes = (1) 5 new `Scene` fields + `music_start_sec`; (2) `blockbuster_vfx` preset + Lanczos on every video scale; (3) `plan_scenes` trims + `RuntimeError` when they exhaust the clip; (4) native L-cut audio; (5) reactive score (`music_start_sec` + per-scene `music_volume`); (6) impact FX (`flash` + `micro-shake`) and subtitle trim alignment.
- L3 (decisions): L-cut path only when `any(item.native_av)`; mix ends at `[ca]` so the clean path and native ducking are reused untouched. Bleed capped by `min(audio_bleed_sec, raw_clip_dur - (trim_start + eff_dur))`, zero on the last scene. Music windows are absolute-tuple `(start, end, gain)` built in `render_final` from `item.music_volume` and the accumulated `content_start`. pydantic 2.14.4 `model_construct` applies defaults → new fields are backward compatible with manifest-based tests.
- L4 (verification): `uv run pytest -q` → 1385 passed (1366 pre-existing + 19 new), `uv run ruff check .` → All checks passed. No GPU commands were run (graph-building tests only).
- L5 (route + commit): all work inline per the explicit user instruction (no subagents). Slice 1 commit: `f892ef1` — feat(assemble): core pipeline (schemas, assemble, subtitles, cli) + 6 updated existing tests. RDD assessment on this slice: risk=high (`process_boundary`: ffmpeg spawn in `src/studio/subtitles.py`), `review_due=true` — native review left to the user decision (this session's constraints forbid subagent reviewers, which the native lifecycle requires).
- L6 (commit): Slice 2 commit: `96903ba` — test(assemble): `tests/test_kling_cut.py` (19 tests). RDD assessment on this slice: risk=medium (`executable_change`), `review_due=false` (`under_budget`) — not auto-reviewed, boundary stays pending.