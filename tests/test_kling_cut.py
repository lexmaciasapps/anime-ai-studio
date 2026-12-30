"""Kling 4.5 cut-quality suite: blockbuster preset, assembly trims, native
L-cut audio, reactive score, impact FX and subtitle trim alignment.

Every test is fully mocked (no GPU, no network, no LLM): the filtergraph is
asserted as exact filter strings. The single exception is the end-to-end
encode at the bottom — real ffmpeg compiles the generated filtergraph and
writes a real mp4 (skipped automatically when ffmpeg is not on PATH).
Helpers are self-contained on purpose (the suite has no conftest.py and no
cross-file test imports).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from studio import assemble, subtitles
from studio.assemble import (
    CINEMA_GRADE_FILTERS,
    GRADE_PRESETS,
    MUSIC_VOLUME,
    _ScenePlan,
    plan_scenes,
    render_final,
)
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

# ---------------------------------------------------------------------------
# Shared helpers (replicated, self-contained)
# ---------------------------------------------------------------------------


def make_settings(**overrides: Any) -> Settings:
    """Settings that never read the repo .env file."""
    values: dict[str, Any] = {"_env_file": None}
    values.update(overrides)
    return Settings(**values)


def scene_dict(scene_id: int, **overrides: Any) -> dict:
    base: dict[str, Any] = {
        "scene_id": scene_id,
        "duration_sec": 4.0,
        "narration_text": f"line {scene_id}",
        "image_prompt": f"gritty 35mm battlefield scene {scene_id} at golden hour",
        "motion_prompt": "slow push in through the dust",
        "camera_movement": "static",
        "sfx_cue": "clashing steel katana blades, heavy boots skidding in dirt",
    }
    base.update(overrides)
    return base


def manifest_dict(**overrides: Any) -> dict:
    base: dict[str, Any] = {
        "project_id": "kling_cut_test",
        "title": "Kling Cut Test Reel",
        "language": "en",
        "target_duration_sec": 15.0,
        "hook_text_overlay": "Who survives the storm?",
        "caption": "A dark fantasy reel built for the Kling-cut suite.",
        "hashtags": ["#anime", "#darkfantasy", "#reel"],
        "music_mood": "epic dark fantasy film score, gothic choir, 72 BPM",
        "cta_comment_question": "Who would win?",
        "characters": [],
        "scenes": [scene_dict(1), scene_dict(2), scene_dict(3), scene_dict(4)],
    }
    base.update(overrides)
    return base


class _FakeCompleted:
    def __init__(self, stdout: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.returncode = returncode


class _FakeSFInfo:
    def __init__(self, durations: dict[str, float]) -> None:
        self.durations = durations

    def __call__(self, path: object) -> SimpleNamespace:
        name = Path(str(path)).name
        return SimpleNamespace(duration=self.durations.get(name, 3.0))


def _assemble_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    audio_durations: dict[str, float] | None = None,
    clip_dur: float = 5.0,
):
    """Patch the assemble module's subprocess/soundfile/settings (no ffmpeg)."""
    ffmpeg_calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        argv = [str(arg) for arg in args]
        if argv[0] == "ffprobe":
            return _FakeCompleted(json.dumps({"format": {"duration": f"{clip_dur:.3f}"}}))
        if argv[0] == "ffmpeg":
            ffmpeg_calls.append(argv)
            return _FakeCompleted("")
        raise AssertionError(f"unexpected subprocess call: {argv[0]}")

    monkeypatch.setattr(assemble.subprocess, "run", fake_run)
    monkeypatch.setattr(
        assemble, "sf", SimpleNamespace(info=_FakeSFInfo(audio_durations or {}))
    )
    monkeypatch.setattr(
        assemble,
        "get_settings",
        lambda: Settings(_env_file=None, assets_dir=Path("/nonexistent-studio-assets")),
    )
    return SimpleNamespace(ffmpeg_calls=ffmpeg_calls)


def _graph_of(env) -> str:
    cmd = env.ffmpeg_calls[0]
    return cmd[cmd.index("-filter_complex") + 1]


def _assemble_project(
    tmp_path: Path,
    *,
    name: str = "assemble_proj",
    manifest_overrides: dict | None = None,
    scene_overrides: dict[int, dict] | None = None,
) -> Path:
    """Project with 4 scenes (5s clips, 3s audio -> eff_dur 5.0) + captions."""
    data = manifest_dict(**(manifest_overrides or {}))
    for scene in data["scenes"]:
        scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
        scene["audio_path"] = f"03_audio/scene_{scene['scene_id']:02d}.wav"
    for scene_id, overrides in (scene_overrides or {}).items():
        data["scenes"][scene_id - 1].update(overrides)
    project_dir = tmp_path / name
    for subdir in ("00_music", "02_clips", "03_audio", "04_subtitles", "05_output"):
        (project_dir / subdir).mkdir(parents=True)
    for scene in data["scenes"]:
        (project_dir / scene["clip_path"]).write_bytes(b"clip")
        (project_dir / scene["audio_path"]).write_bytes(b"wav")
    (project_dir / "04_subtitles" / "captions.ass").write_text(
        "[Script Info]\n", encoding="utf-8"
    )
    (project_dir / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    return project_dir


# ---------------------------------------------------------------------------
# 1. blockbuster_vfx preset
# ---------------------------------------------------------------------------


def test_blockbuster_vfx_preset_pins_the_exact_filter_string() -> None:
    # Soft VFX contrast + whisper of gamma + light sharpening (the old
    # punchy curve pushed AI frames toward neon/2D-looking VFX).
    assert GRADE_PRESETS["blockbuster_vfx"] == (
        "eq=contrast=1.05:saturation=1.06:gamma=1.01,unsharp=5:5:0.22:5:5:0.0"
    )


def test_blockbuster_vfx_graph_carries_no_grain_and_no_vignette(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Bloque 6 grade's noise/vignette painted over generated VFX detail:
    # the preset REPLACES it and must never re-introduce grain or vignette.
    project_dir = _assemble_project(tmp_path)
    env = _assemble_env(monkeypatch)
    render_final(project_dir, grade_preset="blockbuster_vfx")
    graph = _graph_of(env)
    assert f"[cv]{GRADE_PRESETS['blockbuster_vfx']}[cgrade]" in graph
    assert CINEMA_GRADE_FILTERS not in graph
    assert "noise=alls=2" not in graph
    assert "vignette" not in graph


# ---------------------------------------------------------------------------
# 2. Assembly trims
# ---------------------------------------------------------------------------


def _trim_project(tmp_path: Path, scene_overrides: dict) -> tuple[Path, ProjectManifest]:
    data = manifest_dict()
    for scene in data["scenes"]:
        scene["clip_path"] = f"02_clips/scene_{scene['scene_id']:02d}.mp4"
        # Voice-less scenes: no audio_path to resolve, the trim logic is what
        # this suite exercises.
        scene["narration_text"] = ""
    data["scenes"][0].update(scene_overrides)
    project_dir = tmp_path / "trim_proj"
    (project_dir / "02_clips").mkdir(parents=True)
    for scene in data["scenes"]:
        (project_dir / scene["clip_path"]).write_bytes(b"clip")
    (project_dir / "manifest.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    return project_dir, ProjectManifest.model_validate(data)


def test_plan_scenes_trims_shrink_the_playable_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, manifest = _trim_project(
        tmp_path, {"trim_start_sec": 1.0, "trim_end_sec": 0.5}
    )
    monkeypatch.setattr(assemble, "_probe_duration", lambda _p: 5.0)
    plan = plan_scenes(manifest, project_dir)
    item = plan[0]
    assert item.raw_clip_dur == 5.0
    assert item.clip_dur == 3.5  # 5.0 - 1.0 - 0.5
    assert item.trim_start_sec == 1.0
    # Untouched scenes keep the historical full-clip behavior.
    assert plan[1].clip_dur == 5.0
    assert plan[1].raw_clip_dur == 5.0
    assert plan[1].trim_start_sec == 0.0


def test_plan_scenes_trims_beyond_the_clip_raise_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, manifest = _trim_project(
        tmp_path, {"trim_start_sec": 4.0, "trim_end_sec": 1.5}
    )
    monkeypatch.setattr(assemble, "_probe_duration", lambda _p: 5.0)
    with pytest.raises(RuntimeError, match="trims leave no playable clip"):
        plan_scenes(manifest, project_dir)


def test_graph_prepends_the_trim_stage_before_any_timing(
    tmp_path: Path,
) -> None:
    clip = tmp_path / "c0.mp4"
    clip.write_bytes(b"clip")
    item = _ScenePlan(
        clip=clip,
        audio=None,
        clip_dur=3.5,
        raw_clip_dur=5.0,
        eff_dur=3.5,
        trim_start_sec=1.0,
    )
    _, graph, _ = assemble._build_graph(
        [item],
        total=3.5,
        project_dir=tmp_path,
        music=None,
        settings=make_settings(),
        burn_subtitles=False,
    )
    # The trim rides FIRST on the vchain: dead frames never reach setpts,
    # scale, fps, tpad or the fade stages.
    assert (
        "trim=start=1.000:duration=3.500,setpts=PTS-STARTPTS,scale=" in graph
    )
    assert graph.startswith("[0:v]trim=start=1.000:duration=3.500,")


def test_old_manifest_without_trims_keeps_the_historical_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, manifest = _trim_project(tmp_path, {})
    monkeypatch.setattr(assemble, "_probe_duration", lambda _p: 5.0)
    plan = plan_scenes(manifest, project_dir)
    assert plan[0].clip_dur == plan[0].raw_clip_dur == 5.0
    _, graph, _ = assemble._build_graph(
        plan,
        total=sum(item.eff_dur for item in plan),
        project_dir=project_dir,
        music=None,
        settings=make_settings(),
        burn_subtitles=False,
    )
    # No trims -> no trim stage anywhere (byte-compatible with the old graph).
    assert "trim=start=" not in graph


# ---------------------------------------------------------------------------
# 3. Native L-cut audio
# ---------------------------------------------------------------------------


def _native_item(
    tmp_path: Path, index: int, *, clip_dur: float, raw_clip_dur: float = 0.0, **overrides: Any
) -> _ScenePlan:
    clip = tmp_path / f"c{index}.mp4"
    clip.write_bytes(b"clip")
    base: dict[str, Any] = {
        "clip": clip,
        "audio": None,
        "clip_dur": clip_dur,
        "raw_clip_dur": raw_clip_dur,
        "eff_dur": clip_dur,
        "native_av": True,
    }
    base.update(overrides)
    return _ScenePlan(**base)


def _native_graph(
    tmp_path: Path,
    plan: list[_ScenePlan],
    total: float,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: True)
    _, graph, _ = assemble._build_graph(
        plan,
        total=total,
        project_dir=tmp_path,
        music=None,
        settings=make_settings(),
        burn_subtitles=False,
    )
    return graph


def test_l_cut_puts_every_native_track_on_the_shared_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scene 0 trims 0.5 s off its tail: the L-cut BLEEDS the leftover audio
    # (0.08 s request, 0.5 s available) under scene 1's first frames.
    first = _native_item(
        tmp_path, 0, clip_dur=4.5, raw_clip_dur=5.0, audio_bleed_sec=0.08
    )
    second = _native_item(tmp_path, 1, clip_dur=4.0, raw_clip_dur=4.0)
    graph = _native_graph(tmp_path, [first, second], total=8.5, monkeypatch=monkeypatch)
    # VIDEO ONLY concat: the audio is NOT serialized through it.
    assert "[v0][v1]concat=n=2:v=1:a=0[cv]" in graph
    assert "concat=n=2:v=1:a=1" not in graph
    # Scene 0 audio: trimmed window + 0.08 s bleed, delayed to t=0.
    assert "[0:a]aresample=48000,atrim=start=0.000:duration=4.580" in graph
    assert "adelay=0:all=1" in graph
    # Scene 1 audio: NO bleed (last scene), delayed to scene 1's content
    # start (4.5 s) — placed on the SHARED timeline, never drifts.
    assert "[1:a]aresample=48000,atrim=start=0.000:duration=4.000" in graph
    assert "adelay=4500:all=1" in graph
    # The mix pins the reel duration exactly (no drift, no silent tail).
    assert (
        "[n0][n1]amix=inputs=2:duration=longest:normalize=0,"
        "atrim=duration=8.500,apad=whole_dur=8.500" in graph
    )
    assert "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in graph


def test_l_cut_bleed_is_capped_by_the_audio_left_on_the_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only 0.05 s of audio remain after the video window: the 0.08 s bleed
    # request is capped, never reaching past the clip's real audio end.
    first = _native_item(
        tmp_path, 0, clip_dur=4.95, raw_clip_dur=5.0, audio_bleed_sec=0.08
    )
    second = _native_item(tmp_path, 1, clip_dur=4.0, raw_clip_dur=4.0)
    graph = _native_graph(tmp_path, [first, second], total=8.95, monkeypatch=monkeypatch)
    assert "atrim=start=0.000:duration=5.000" in graph  # 4.95 + 0.05 capped


def test_l_cut_micro_fades_keep_every_scene_boundary_click_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _native_item(
        tmp_path, 0, clip_dur=4.5, raw_clip_dur=5.0, audio_bleed_sec=0.08
    )
    second = _native_item(
        tmp_path, 1, clip_dur=4.0, raw_clip_dur=4.0, audio_bleed_sec=0.08
    )
    graph = _native_graph(tmp_path, [first, second], total=8.5, monkeypatch=monkeypatch)
    # Every non-first scene fades IN (30 ms); the bleeding scene fades OUT.
    assert "afade=t=in:st=0:d=0.03" in graph
    assert "afade=t=out:st=4.500:d=0.080" in graph
    # The LAST scene never bleeds and never fades out (nothing to bleed into).
    second_chain = graph.split("[1:a]")[1].split("[n1]")[0]
    assert "afade=t=out" not in second_chain


# ---------------------------------------------------------------------------
# 4. Reactive score: music_start_sec + per-scene music_volume
# ---------------------------------------------------------------------------


def test_music_start_sec_delays_the_bed_and_pads_it_back(tmp_path: Path) -> None:
    inputs: list[str] = []
    filters: list[str] = []
    bed = tmp_path / "bed.mp3"
    bed.write_bytes(b"bed")
    assemble._append_music_branch(inputs, filters, 0, 30.0, bed, music_start_sec=2.0)
    graph = filters[-1]
    # Only the 28 s tail of the bed is used, faded in at its own start...
    assert "atrim=duration=28.000" in graph
    assert "afade=t=in:st=0:d=0.35" in graph
    # ...delayed 2 s from the reel head and padded back to the full duration.
    assert "adelay=2000:all=1" in graph
    assert "apad=whole_dur=30.000" in graph
    # The final bed gain stays LAST (existing assertions pin it adjacent).
    assert graph.endswith(f"volume={MUSIC_VOLUME}[msc]")
    assert inputs[:3] == ["-stream_loop", "-1", "-i"]


def test_scene_music_windows_scale_the_bed_relatively(tmp_path: Path) -> None:
    inputs: list[str] = []
    filters: list[str] = []
    bed = tmp_path / "bed.mp3"
    bed.write_bytes(b"bed")
    assemble._append_music_branch(
        inputs, filters, 0, 30.0, bed,
        scene_music_windows=[(4.0, 9.0, 0.84)],
    )
    graph = filters[-1]
    # 0.84 over the 0.42 base = 2.0 relative gain, enabled over the act only.
    assert "volume=2.0000:enable='between(t,4.000,9.000)'" in graph
    # The window rides BEFORE the final bed gain (which always stays last).
    assert graph.index("between(t,4.000,9.000)") < graph.index(
        f"volume={MUSIC_VOLUME}[msc]"
    )
    assert graph.endswith(f"volume={MUSIC_VOLUME}[msc]")


def test_music_branch_default_is_byte_identical_to_the_historical_form(
    tmp_path: Path,
) -> None:
    inputs: list[str] = []
    filters: list[str] = []
    bed = tmp_path / "bed.mp3"
    bed.write_bytes(b"bed")
    assemble._append_music_branch(inputs, filters, 0, 30.0, bed)
    assert filters[-1] == (
        "[0:a]atrim=duration=30.000,asetpts=PTS-STARTPTS,"
        "afade=t=in:st=0:d=0.35,afade=t=out:st=28.800:d=1.2,"
        f"volume={MUSIC_VOLUME}[msc]"
    )


def test_delayed_bed_hard_caps_the_stream_and_skips_the_second_fade_in(
    tmp_path: Path,
) -> None:
    # A delayed bed (music_start_sec > 0) fades itself in BEFORE adelay, so
    # the shared fades must NOT stack a second afade=t=in, and the padded
    # stub must hard-cap at the reel length (atrim right after apad) so
    # [mixout] never outlives the video.
    inputs: list[str] = []
    filters: list[str] = []
    bed = tmp_path / "bed.mp3"
    bed.write_bytes(b"bed")
    assemble._append_music_branch(inputs, filters, 0, 20.0, bed, music_start_sec=5.0)
    graph = filters[-1]
    assert "adelay=5000:all=1,apad=whole_dur=20.000,atrim=duration=20.000" in graph
    # Exactly ONE fade-in: the head's own, never the shared one.
    assert graph.count("afade=t=in") == 1
    assert "afade=t=in:st=0:d=0.35,adelay=5000" in graph
    assert graph.endswith(f"volume={MUSIC_VOLUME}[msc]")


def test_delayed_fallback_bed_hard_caps_the_stream_too() -> None:
    # The FFmpeg drone/rain fallback gets the same treatment: head fade-in
    # before adelay, shared fades skip their own fade-in, hard cap at total.
    inputs: list[str] = []
    filters: list[str] = []
    assemble._append_music_branch(inputs, filters, 0, 20.0, None, music_start_sec=5.0)
    graph = filters[-1]
    assert "adelay=5000:all=1,apad=whole_dur=20.000,atrim=duration=20.000" in graph
    assert graph.count("afade=t=in") == 1
    assert graph.endswith(f"volume={MUSIC_VOLUME}[msc]")


def test_render_final_wires_the_reactive_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 4 x 5 s scenes = 20 s reel; scene 2 swells the bed to 0.84 over its
    # [5.0, 10.0) content window; the bed starts 2 s into the reel.
    project_dir = _assemble_project(
        tmp_path,
        manifest_overrides={"music_start_sec": 2.0},
        scene_overrides={2: {"music_volume": 0.84}},
    )
    (project_dir / "00_music" / "bed.mp3").write_bytes(b"bed")
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    assert "atrim=duration=18.000" in graph  # 20 - 2 s of silent head
    assert "adelay=2000:all=1" in graph
    assert "apad=whole_dur=20.000" in graph
    # Scene 2 window: 0.84 / 0.42 = 2.0 relative gain over [5.0, 10.0).
    assert "volume=2.0000:enable='between(t,5.000,10.000)'" in graph
    assert f"volume={MUSIC_VOLUME}[msc]" in graph


def test_music_window_does_not_double_count_a_preceding_black_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scene 1 carries a 1 s black lead; scene 2 swells the bed. The window
    # offset must advance to the END OF CONTENT (eff_dur), not past the black
    # lead twice: scene 2's window starts at 6.0 (= 5 s content + 1 s lead),
    # never at the historical 7.0 double-count.
    project_dir = _assemble_project(
        tmp_path,
        scene_overrides={
            1: {"black_lead_sec": 1.0},
            2: {"music_volume": 0.84},
        },
    )
    (project_dir / "00_music" / "bed.mp3").write_bytes(b"bed")
    env = _assemble_env(monkeypatch)
    render_final(project_dir)
    graph = _graph_of(env)
    # 0.84 / 0.42 = 2.0 relative gain over scene 2's content [6.0, 11.0).
    assert "volume=2.0000:enable='between(t,6.000,11.000)'" in graph
    # The old double-count would have pushed it to [7.0, 12.0).
    assert "between(t,7.000,12.000)" not in graph


# ---------------------------------------------------------------------------
# 5. Impact FX: flash + micro-shake
# ---------------------------------------------------------------------------


def test_impact_timestamps_fire_flash_and_micro_shake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = _native_item(tmp_path, 0, clip_dur=5.0, impact_timestamps_sec=[1.5])
    graph = _native_graph(tmp_path, [item], total=5.0, monkeypatch=monkeypatch)
    # 85 ms brightness flash, content-relative (rides before tpad).
    assert (
        "eq=brightness=0.28:contrast=1.18:enable='between(t,1.500,1.585)'"
        in graph
    )
    # 220 ms overscan micro-shake: 4% Lanczos upscale rounded to EVEN
    # dimensions, setsar=1 (scale compensates the off-ratio overscan with a
    # SAR tweak that would desync concat), detuned sin/cos offsets gated by
    # the active window, crop offsets QUOTED so between() commas never split
    # the filtergraph.
    active = "gt(between(t,1.500,1.720),0)"
    assert f"sin(t*75)*10*{active}" in graph
    assert f"cos(t*97)*10*{active}" in graph
    assert (
        "scale=trunc(iw*1.04/2)*2:trunc(ih*1.04/2)*2:flags=lanczos,setsar=1,"
        f"crop=1080:1920:'(iw-ow)/2+sin(t*75)*10*{active}':"
        f"'(ih-oh)/2+cos(t*97)*10*{active}'" in graph
    )


def test_multiple_impact_timestamps_sum_their_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = _native_item(
        tmp_path, 0, clip_dur=5.0, impact_timestamps_sec=[1.0, 3.0]
    )
    graph = _native_graph(tmp_path, [item], total=5.0, monkeypatch=monkeypatch)
    # gt() gate (a bare "sum)>0" suffix is rejected by ffmpeg's enable parser)
    assert "enable='gt(between(t,1.000,1.085)+between(t,3.000,3.085),0)'" in graph
    active = "gt(between(t,1.000,1.220)+between(t,3.000,3.220),0)"
    assert f"sin(t*75)*10*{active}" in graph
    assert f"cos(t*97)*10*{active}" in graph


def test_empty_impact_list_adds_zero_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = _native_item(tmp_path, 0, clip_dur=5.0)
    graph = _native_graph(tmp_path, [item], total=5.0, monkeypatch=monkeypatch)
    assert "eq=brightness=0.28" not in graph
    assert "sin(t*75)" not in graph
    assert "iw*1.04" not in graph


def test_impact_timestamps_outside_the_content_window_never_fire(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dead-head/tail timestamps (negative, or at/past eff_dur) are dropped
    # before the graph: only 2.0 survives inside [0, 3.0), so exactly ONE
    # flash + shake window fires.
    item = _native_item(
        tmp_path, 0, clip_dur=3.0, impact_timestamps_sec=[-1.0, 2.0, 3.0, 9.9]
    )
    graph = _native_graph(tmp_path, [item], total=3.0, monkeypatch=monkeypatch)
    assert "enable='between(t,2.000,2.085)'" in graph
    assert "gt(between(t,2.000,2.220),0)" in graph
    assert "between(t,-1.000" not in graph
    assert "between(t,3.000,3.085)" not in graph
    assert "between(t,9.900" not in graph


# ---------------------------------------------------------------------------
# 6. Subtitle alignment follows the assembly trim
# ---------------------------------------------------------------------------


def _fake_ffmpeg(monkeypatch: pytest.MonkeyPatch, calls: list[list[str]]) -> None:
    def fake_run(args, **kwargs):
        argv = [str(a) for a in args]
        calls.append(argv)
        # Materialize the output wav so the function sees a real file.
        Path(argv[-1]).write_bytes(b"RIFFxxxxWAVE")
        return _FakeCompleted("")

    monkeypatch.setattr(subtitles.subprocess, "run", fake_run)


def test_resolve_native_audio_cuts_the_foley_to_the_trimmed_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    _fake_ffmpeg(monkeypatch, calls)
    foley = tmp_path / "03_audio" / "scene_01_foley.wav"
    foley.parent.mkdir(parents=True)
    foley.write_bytes(b"foley")
    scene = Scene.model_validate(
        scene_dict(1, foley_path="03_audio/scene_01_foley.wav")
    )
    wav, temporary = subtitles._resolve_native_audio(
        tmp_path, scene, tmp_path / "c1.mp4", trim_start_sec=1.0, eff_dur=4.0
    )
    assert temporary is True
    assert wav.is_file()
    cmd = calls[0]
    # The foley track is the source (NEVER skipped) and gets cut to the
    # audible window: -ss {trim_start} -t {eff_dur}.
    assert str(foley) in cmd
    assert cmd[cmd.index("-ss") + 1] == "1.000"
    assert cmd[cmd.index("-t") + 1] == "4.000"
    wav.unlink()


def test_resolve_native_audio_without_trim_returns_the_foley_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    _fake_ffmpeg(monkeypatch, calls)
    foley = tmp_path / "03_audio" / "scene_01_foley.wav"
    foley.parent.mkdir(parents=True)
    foley.write_bytes(b"foley")
    scene = Scene.model_validate(
        scene_dict(1, foley_path="03_audio/scene_01_foley.wav")
    )
    wav, temporary = subtitles._resolve_native_audio(
        tmp_path, scene, tmp_path / "c1.mp4"
    )
    assert (wav, temporary) == (foley, False)
    assert calls == []  # no demux at all: the historical zero-cost path


def test_resolve_native_audio_trims_the_clip_demux(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    _fake_ffmpeg(monkeypatch, calls)
    clip = tmp_path / "c1.mp4"
    clip.write_bytes(b"clip")
    scene = Scene.model_validate(scene_dict(1))
    wav, temporary = subtitles._resolve_native_audio(
        tmp_path, scene, clip, trim_start_sec=0.5, eff_dur=3.5
    )
    assert temporary is True
    cmd = calls[0]
    assert str(clip) in cmd
    assert cmd[cmd.index("-ss") + 1] == "0.500"
    assert cmd[cmd.index("-t") + 1] == "3.500"
    wav.unlink()


def test_resolve_native_audio_tail_trim_alone_still_cuts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # trim_end_sec alone (no head trim) must STILL cut the source: the old
    # trigger only watched trim_start_sec, so tail-trimmed scenes fed whisper
    # the dead tail frames. The cut rides OUTPUT-side (-ss/-t AFTER -i,
    # sample-exact) and -t {eff_dur} already encodes the trimmed window.
    calls: list[list[str]] = []
    _fake_ffmpeg(monkeypatch, calls)
    foley = tmp_path / "03_audio" / "scene_01_foley.wav"
    foley.parent.mkdir(parents=True)
    foley.write_bytes(b"foley")
    scene = Scene.model_validate(
        scene_dict(1, foley_path="03_audio/scene_01_foley.wav", trim_end_sec=1.5)
    )
    wav, temporary = subtitles._resolve_native_audio(
        tmp_path, scene, tmp_path / "c1.mp4", trim_start_sec=0.0, eff_dur=4.0
    )
    assert temporary is True
    cmd = calls[0]
    assert str(foley) in cmd  # the foley track is the source, never skipped
    assert "-ss" not in cmd  # no head trim -> no -ss at all
    assert cmd.index("-i") < cmd.index("-t")  # output-side cut, after -i
    assert cmd[cmd.index("-t") + 1] == "4.000"
    wav.unlink()


def test_resolve_native_audio_untrimmed_foley_with_tail_trim_only_is_not_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The zero-cost shortcut (return the foley as-is) is ONLY for scenes with
    # no trims at all: a tail-trimmed scene must demux, not ride the dead tail.
    calls: list[list[str]] = []
    _fake_ffmpeg(monkeypatch, calls)
    foley = tmp_path / "03_audio" / "scene_01_foley.wav"
    foley.parent.mkdir(parents=True)
    foley.write_bytes(b"foley")
    scene = Scene.model_validate(
        scene_dict(1, foley_path="03_audio/scene_01_foley.wav", trim_end_sec=0.8)
    )
    wav, temporary = subtitles._resolve_native_audio(
        tmp_path, scene, tmp_path / "c1.mp4", trim_start_sec=0.0, eff_dur=4.2
    )
    assert (wav, temporary) != (foley, False)
    assert temporary is True
    assert calls != []  # a demux ran at all
    wav.unlink()


# ---------------------------------------------------------------------------
# 7. End-to-end: the generated filtergraph must RUN under real ffmpeg
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="real ffmpeg not available on PATH"
)
def test_native_reel_encodes_end_to_end_with_real_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every other test in this suite pins filter STRINGS; this one proves the
    # strings actually COMPILE and encode. Two synthetic lavfi clips (video +
    # tone audio) flow through the full h3_native graph: assembly trims, the
    # L-cut bleed, the quoted overscan micro-shake crop, the blockbuster
    # grade and the delayed reactive bed — real ffmpeg, real mp4 out.
    monkeypatch.setattr(
        assemble,
        "get_settings",
        lambda: Settings(_env_file=None, assets_dir=tmp_path / "no-assets"),
    )
    project_dir = tmp_path / "native_proj"
    (project_dir / "00_music").mkdir(parents=True)
    (project_dir / "02_clips").mkdir()

    def run_ffmpeg(args: list[str]) -> None:
        result = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-500:]

    for name in ("scene_01.mp4", "scene_02.mp4"):
        run_ffmpeg(
            [
                "-f", "lavfi", "-i", "testsrc2=size=540x960:rate=24:duration=8",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=8",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(project_dir / "02_clips" / name),
            ]
        )
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=25",
            "-c:a", "pcm_s16le", str(project_dir / "00_music" / "bed.wav"),
        ]
    )
    data = manifest_dict(
        scenes=[
            scene_dict(
                1,
                duration_sec=8.0,
                clip_path="02_clips/scene_01.mp4",
                trim_start_sec=1.0,
                trim_end_sec=1.0,
                impact_timestamps_sec=[1.5, 5.0],
                audio_bleed_sec=0.08,
            ),
            scene_dict(2, duration_sec=8.0, clip_path="02_clips/scene_02.mp4"),
        ],
        dialogue_engine="h3_native",
        grade_preset="blockbuster_vfx",
        music_start_sec=1.0,
    )
    (project_dir / "manifest.json").write_text(
        json.dumps(data), encoding="utf-8"
    )

    # Unmocked: real ffprobe durations, real filtergraph, real encode.
    render_final(project_dir, burn_subtitles=False)

    out = project_dir / "05_output" / "draft.mp4"
    assert out.is_file() and out.stat().st_size > 0
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = float(probe.stdout.strip())
    # total = (8 - 1 - 1) + 8 = 14 s of content; the delayed bed, the L-cut
    # bleed and loudnorm must not stretch the reel past the container.
    assert 13.5 <= duration <= 14.5