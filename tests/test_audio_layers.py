"""Audio-layer separation suite (Cinema v6): three isolated layers.

The levi_vs_beast_v5 follow-up audit found the three audio layers fighting
each other: the foley bed (0.22 gain + a 120-4500 Hz narrow band) drowned
the sword cuts and roars, the 0.70 music bed crushed both, and a single
duck stage could not keep a slash isolated under the voice. The fix:

- FOLEY_VOLUME 0.55 + a wideband cinema chain (50 Hz - 10 kHz, a -2 dB
  notch at 2.5 kHz opening the vocal band, limiter 0.88).
- MUSIC_VOLUME 0.42 + an equalizer carve at 2.8 kHz so the voice sits in
  a clean pocket.
- With foley: the voice splits THREE ways (``[ca_sc]`` music trigger,
  ``[ca_foley_sc]`` foley trigger, ``[ca_mix]`` final mix); the foley bed
  is ducked HARD under the voice (ratio 8), split again so its peaks drive
  a SECOND gentle music duck (ratio 2.8), and the ducked copy is the one
  that rides the mix.
- Without foley: the two-way split and the single voice duck are kept.
- The 9:16 letterbox warning reports the ~68 % vertical crop.
- MiniMax H3 / Ref2VA native-audio prompts carry the hardened anti-whisper
  guard: "no spoken dialogue, no whispers, no voice, no vocalizations, no
  background music."

Fully hermetic: no GPU, no network, no LLM. Helpers are self-contained on
purpose (the suite has no conftest.py and no cross-file test imports).
"""

from __future__ import annotations

from pathlib import Path

from studio import assemble, comfy
from studio.config import Settings
from studio.schemas import Scene

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _plan_item(tmp_path: Path, *, foley: Path | None = None) -> assemble._ScenePlan:
    clip = tmp_path / "c1.mp4"
    clip.write_bytes(b"clip")
    return assemble._ScenePlan(
        clip=clip, audio=None, clip_dur=5.0, eff_dur=5.0, foley=foley
    )


def _graph_for_plan(tmp_path: Path, plan: list[assemble._ScenePlan]) -> str:
    _, graph, _ = assemble._build_graph(
        plan,
        total=sum(item.eff_dur for item in plan),
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
    )
    return graph


def _scene(**overrides: object) -> Scene:
    base: dict[str, object] = {
        "scene_id": 1,
        "duration_sec": 4.0,
        "narration_text": "line",
        "image_prompt": "photorealistic dark rainy street scene",
        "motion_prompt": "slow push in through the rain",
        "sfx_cue": "",
    }
    base.update(overrides)
    return Scene.model_construct(**base)


# ---------------------------------------------------------------------------
# 1. Layer levels: foley crystalline, music with headroom
# ---------------------------------------------------------------------------


def test_foley_branch_rides_the_crystalline_gain(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # 0.22 + the old narrow band drowned sword cuts and roars (v5 audit);
    # the foley now rides a present 0.55 gain.
    assert "volume=0.55," in graph


def test_music_bed_keeps_headroom_for_sfx_and_voice(tmp_path: Path) -> None:
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path)])
    # 0.70 crushed the SFX and the voice; 0.42 leaves both room.
    assert "volume=0.42[msc]" in graph


# ---------------------------------------------------------------------------
# 2. Wideband cinema chain on the foley bed
# ---------------------------------------------------------------------------


def test_foley_bed_uses_the_wideband_cinema_chain(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # Sub-graves of impacts/roars (50-120 Hz) and the metallic edge of
    # blades/ODM gas (4.5-10 kHz) survive; a soft -2 dB notch at 2.5 kHz
    # opens the vocal band for the narration.
    assert (
        "highpass=f=50,lowpass=f=10000,"
        "equalizer=f=2500:t=q:w=1.2:g=-2.0,alimiter=limit=0.88," in graph
    )
    # The old narrow band is gone.
    assert "highpass=f=120,lowpass=f=4500" not in graph


# ---------------------------------------------------------------------------
# 3. Music EQ carve
# ---------------------------------------------------------------------------


def test_music_branch_carves_the_vocal_band(tmp_path: Path) -> None:
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path)])
    assert "[msc]equalizer=f=2800:t=q:w=1.5:g=-3.0[msc_eq]" in graph


# ---------------------------------------------------------------------------
# 4. Three isolated layers WITH foley
# ---------------------------------------------------------------------------


def test_with_foley_the_voice_splits_three_ways(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # Music trigger, dedicated foley trigger, final mix — the foley trigger
    # gets its OWN pad (no shared/second-hand label reuse).
    assert "[ca_eq]asplit=3[ca_sc][ca_foley_sc][ca_mix]" in graph


def test_foley_is_ducked_hard_under_the_voice(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # Bed FIRST, trigger SECOND (sidechaincompress keeps the first stream).
    # ratio=8 is the anti-whisper guard: under the voice the foley stays a
    # texture, never a second vocal track.
    assert (
        "[foleybed][ca_foley_sc]sidechaincompress="
        "threshold=0.05:ratio=8:attack=12:release=220[foley_ducked]" in graph
    )


def test_ducked_foley_splits_for_the_music_second_stage(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # The ducked foley feeds BOTH the final mix and the music's second
    # trigger — a label consumed twice aborts ffmpeg, hence the split.
    assert "[foley_ducked]asplit=2[foley_sc][foley_mix]" in graph


def test_music_ducks_under_voice_then_under_sfx_peaks(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    # Stage 1: the score ducks under the voice ...
    assert (
        "[msc_eq][ca_sc]sidechaincompress="
        "threshold=0.05:ratio=5.5:attack=20:release=320[msc_vduck]" in graph
    )
    # ... stage 2: and gently under the strong SFX peaks, so every
    # slash/roar sounds isolated and crisp instead of fighting the bed.
    assert (
        "[msc_vduck][foley_sc]sidechaincompress="
        "threshold=0.14:ratio=2.8:attack=15:release=260[ducked]" in graph
    )


def test_final_mix_uses_the_ducked_foley_copy(tmp_path: Path) -> None:
    foley = tmp_path / "f1.wav"
    foley.write_bytes(b"foley")
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path, foley=foley)])
    assert "[ca_mix][ducked][foley_mix]amix=inputs=3" in graph
    # The RAW foley bed never rides the mix.
    assert "[ca_mix][ducked][foleybed]amix" not in graph


# ---------------------------------------------------------------------------
# 5. Two layers WITHOUT foley (synthetic SFX path untouched)
# ---------------------------------------------------------------------------


def test_without_foley_keeps_the_two_way_split_and_single_duck(tmp_path: Path) -> None:
    graph = _graph_for_plan(tmp_path, [_plan_item(tmp_path)])
    assert "[ca_eq]asplit=2[ca_sc][ca_mix]" in graph
    assert (
        "[msc_eq][ca_sc]sidechaincompress="
        "threshold=0.05:ratio=5.5:attack=20:release=320[ducked]" in graph
    )
    assert "[ca_mix][ducked]amix=inputs=2" in graph
    # No foley machinery at all on this path.
    assert "foley_ducked" not in graph
    assert "ca_foley_sc" not in graph


# ---------------------------------------------------------------------------
# 6. 9:16 letterbox warning quantifies the crop
# ---------------------------------------------------------------------------


def test_letterbox_warning_reports_the_vertical_crop_percentage() -> None:
    warning = assemble._letterbox_warning(1080, 1920)
    assert warning is not None
    # 1080x608 inner window on a 1080x1920 canvas: ~68 % of the vertical
    # frame is lost to the bars.
    assert "68" in warning


# ---------------------------------------------------------------------------
# 7. Hardened anti-whisper guard on the native-audio prompts
# ---------------------------------------------------------------------------


def test_h3_prompt_guard_bans_whispers_and_vocalizations() -> None:
    prompt = comfy._h3_clip_prompt(_scene(sfx_cue="blade slashes, gas hiss"))
    assert (
        "diegetic foley and ambient sound effects only, no spoken dialogue, "
        "no whispers, no voice, no vocalizations, no background music."
        in prompt
    )


def test_h3_prompt_no_sfx_guard_is_hardened_too() -> None:
    prompt = comfy._h3_clip_prompt(_scene(sfx_cue=""))
    assert "no whispers" in prompt
    assert "no vocalizations" in prompt


def test_ref2va_prompt_guard_bans_whispers_and_vocalizations() -> None:
    prompt = comfy._ref2va_clip_prompt(
        _scene(image_prompt="The giant roars.", motion_prompt="", sfx_cue="blade slashes"),
        ["beast"],
    )
    assert (
        "diegetic foley and ambient sound effects only, no spoken dialogue, "
        "no whispers, no voice, no vocalizations, no background music."
        in prompt
    )


def test_ref2va_prompt_no_sfx_guard_is_hardened_too() -> None:
    prompt = comfy._ref2va_clip_prompt(
        _scene(image_prompt="The giant roars.", motion_prompt="", sfx_cue=""),
        ["beast"],
    )
    assert "no whispers" in prompt
    assert "no vocalizations" in prompt