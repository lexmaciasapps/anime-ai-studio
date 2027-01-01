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

import warnings
from pathlib import Path

import pytest

from studio import assemble, comfy
from studio.config import Settings
from studio.schemas import ProjectManifest, Scene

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
        # render_final counts every scene's black lead into the total, so the
        # final L-cut mix pads to the same duration.
        total=sum(item.eff_dur + item.black_lead_sec for item in plan),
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


# ---------------------------------------------------------------------------
# 8. H3 native A/V mode: the clip's own track is the mix — no duck, no SFX
# ---------------------------------------------------------------------------


def _native_plan_item(tmp_path: Path, *, index: int = 0, **overrides: object) -> assemble._ScenePlan:
    clip = tmp_path / f"c{index}.mp4"
    clip.write_bytes(b"clip")
    base: dict[str, object] = {
        "clip": clip,
        "audio": None,
        "clip_dur": 5.0,
        "eff_dur": 5.0,
        "native_av": True,
    }
    base.update(overrides)
    return assemble._ScenePlan(**base)  # type: ignore[arg-type]


def test_native_av_constants_pin_the_spec() -> None:
    # The native track rides at unity (never ducked/muted), the trailer score
    # sits under the dialogue, and a tts stretch past 1.2x is flagged.
    assert assemble.NATIVE_AV_FOLEY_VOLUME == 1.0
    assert assemble.TRAILER_MUSIC_VOLUME == 0.22
    assert assemble.TTS_STRETCH_WARN_RATIO == 1.20


def test_native_av_graph_rides_clip_audio_stereo_at_unity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake clip bytes carry no real audio stream, so force the probe to
    # report one and exercise the native-track branch.
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: True)
    graph = _graph_for_plan(tmp_path, [_native_plan_item(tmp_path)])
    # The clip's OWN audio stream is the scene sound, kept in stereo — the
    # L-cut mix labels it [n0] (the concat joins VIDEO ONLY).
    assert "[0:a]aresample=" in graph
    assert "channel_layouts=stereo[n0]" in graph
    # Unity gain — the native track is never attenuated.
    assert "volume=1.0," in graph
    # No duck stage touches a native track (it IS the lead).
    assert "sidechaincompress" not in graph
    assert "foley_ducked" not in graph
    # No synthetic SFX bed: the native audio owns the sound design.
    assert "sfxbed" not in graph
    # Clean-audio assembly (S4): no bed resolved for a native reel -> the
    # music branch is skipped ENTIRELY (no drone/rain fallback either) and
    # [ca] goes straight to loudnorm.
    assert "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in graph
    assert "[msc]" not in graph
    assert "[msc_eq]" not in graph
    assert "sine=frequency=55" not in graph
    # The ONLY amix left is the L-cut scene sum on the shared timeline:
    # normalize=0 keeps unity gains exact; no bed/duck mix rides in.
    assert "concat=n=1:v=1:a=0[cv]" in graph
    assert "[n0]amix=inputs=1:duration=longest:normalize=0" in graph
    assert "amix=inputs=2" not in graph


def test_native_av_black_lead_delays_and_pads_the_clip_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: True)
    item = _native_plan_item(tmp_path, black_lead_sec=1.0)
    graph = _graph_for_plan(tmp_path, [item])
    # The native audio is delayed to the scene's CONTENT start on the shared
    # timeline (black lead excluded from the audio window).
    assert "adelay=1000:all=1" in graph
    # The final L-cut mix pads back to the full reel duration — the apad now
    # lives on the mix, not per scene.
    assert "apad=whole_dur=6.000" in graph
    assert "channel_layouts=stereo[n0]" in graph


def test_native_av_clip_without_audio_stream_substitutes_silence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fake clip bytes genuinely carry no audio stream: the assembly must
    # warn and substitute stereo silence instead of aborting on [0:a].
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: False)
    with pytest.warns(UserWarning, match="the h3_native clip has no audio stream"):
        graph = _graph_for_plan(tmp_path, [_native_plan_item(tmp_path)])
    assert "anullsrc=r=48000:cl=stereo" in graph
    assert "atrim=duration=5.000" in graph
    # The silent substitute rides the L-cut shared timeline like every native
    # track: [n0] label, delayed to the content start.
    assert "channel_layouts=stereo[n0]" in graph
    assert "adelay=0:all=1" in graph
    # The silent scene still rides the clean-audio chain (no bed resolved).
    assert "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in graph


def test_no_music_flag_builds_a_clean_graph_in_tts_mode(
    tmp_path: Path,
) -> None:
    # --no-music (assemble CLI): the music branch — real bed AND the drone/rain
    # fallback alike — is skipped even for a tts plan; [ca] goes straight to
    # loudnorm.
    _, graph, _ = assemble._build_graph(
        [_plan_item(tmp_path)],
        total=5.0,
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
        no_music=True,
    )
    assert "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in graph
    assert "[msc]" not in graph
    assert "sidechaincompress" not in graph
    assert "sfxbed" not in graph
    assert "sine=frequency=55" not in graph


def test_native_av_with_real_bed_soft_ducks_the_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # h3_native WITH a real music bed: the native track stays the lead and the
    # score gets ONE gentle sidechain stage (threshold 0.06 / ratio 3.5) under
    # it — never the hard tts duck chain (ratio 5.5 / 0.05).
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: True)
    bed = tmp_path / "bed.mp3"
    bed.write_bytes(b"fake-bed")
    _, graph, _ = assemble._build_graph(
        [_native_plan_item(tmp_path)],
        total=5.0,
        project_dir=tmp_path,
        music=bed,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
    )
    assert "[ca]asplit=2[ca_sc][ca_mix]" in graph
    assert (
        "[msc][ca_sc]sidechaincompress="
        "threshold=0.06:ratio=3.5:attack=15:release=280[msc_ducked]" in graph
    )
    assert "[ca_mix][msc_ducked]amix=inputs=2:duration=first:normalize=0[mixed]" in graph
    # The hard tts duck stages never fire in native mode.
    assert "threshold=0.05:ratio=5.5" not in graph
    assert "threshold=0.14:ratio=2.8" not in graph
    assert "sfxbed" not in graph


def test_native_av_plan_needs_no_separate_foley_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The native clip audio is read from the clip input itself, so no extra
    # ``-i`` foley input is appended for native scenes.
    monkeypatch.setattr(assemble, "_has_audio_stream", lambda _p: True)
    inputs, _graph, _ = assemble._build_graph(
        [_native_plan_item(tmp_path)],
        total=5.0,
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
    )
    # Only the clip input — no foley file, no fallback-bed lavfi sources.
    assert all("foley" not in arg for arg in inputs)
    assert all("lavfi" not in arg for arg in inputs)


def test_plan_scenes_h3_native_routes_every_scene_to_native_av(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One voiced and one silent scene: BOTH become native_av using the clip's
    # own audio, and the voiced one must NOT raise "narration without audio".
    scenes = [
        Scene.model_construct(
            scene_id=1, clip_path="02_clips/scene_01.mp4", duration_sec=5.0,
            narration_text="ka", sfx_cue="", motion_prompt="push",
            image_prompt="x", black_lead_sec=0.0, fade_in_sec=0.0,
        ),
        Scene.model_construct(
            scene_id=2, clip_path="02_clips/scene_02.mp4", duration_sec=4.0,
            narration_text="", sfx_cue="roar", motion_prompt="",
            image_prompt="y", black_lead_sec=0.0, fade_in_sec=0.0,
        ),
    ]
    manifest = ProjectManifest.model_construct(
        dialogue_engine="h3_native", scenes=scenes, style_mode="story"
    )
    clips = tmp_path / "02_clips"
    clips.mkdir(parents=True)
    for name in ("scene_01.mp4", "scene_02.mp4"):
        (clips / name).write_bytes(b"clip")
    monkeypatch.setattr(assemble, "_probe_duration", lambda _p: 5.0)
    plan = assemble.plan_scenes(manifest, tmp_path)
    assert len(plan) == 2
    assert all(item.native_av for item in plan)
    assert all(item.audio is None for item in plan)
    assert all(item.foley is None for item in plan)
    # Effective duration is the clip itself — no TTS stretch.
    assert plan[0].eff_dur == 5.0
    assert plan[1].eff_dur == 5.0


def test_plan_scenes_tts_mode_still_raises_on_narration_without_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The native-AV exemption must NOT leak into tts mode: a voiced scene with
    # no audio file still fails fast.
    scenes = [
        Scene.model_construct(
            scene_id=1, clip_path="02_clips/scene_01.mp4", duration_sec=5.0,
            narration_text="ka", audio_path=None, sfx_cue="", motion_prompt="",
            image_prompt="x", black_lead_sec=0.0, fade_in_sec=0.0,
        ),
    ]
    manifest = ProjectManifest.model_construct(
        dialogue_engine="tts", scenes=scenes, style_mode="story"
    )
    clips = tmp_path / "02_clips"
    clips.mkdir(parents=True)
    (clips / "scene_01.mp4").write_bytes(b"clip")
    monkeypatch.setattr(assemble, "_probe_duration", lambda _p: 5.0)
    with pytest.raises(RuntimeError, match="narration text but no audio"):
        assemble.plan_scenes(manifest, tmp_path)


def test_trailer_music_volume_quiets_the_bed(tmp_path: Path) -> None:
    bed = tmp_path / "bgm.mp3"
    bed.write_bytes(b"bed")
    inputs: list[str] = []
    filters: list[str] = []
    assemble._append_music_branch(
        inputs, filters, 0, 30.0, bed, music_volume=assemble.TRAILER_MUSIC_VOLUME
    )
    assert any("volume=0.22[msc]" in f for f in filters)


def test_music_branch_default_gain_unchanged(tmp_path: Path) -> None:
    # music_volume=None keeps the cinematic 0.42 default (existing contract).
    bed = tmp_path / "bgm.mp3"
    bed.write_bytes(b"bed")
    inputs: list[str] = []
    filters: list[str] = []
    assemble._append_music_branch(inputs, filters, 0, 30.0, bed)
    assert any("volume=0.42[msc]" in f for f in filters)


def test_tts_stretch_over_ratio_warns(tmp_path: Path) -> None:
    # A tts take 1.5x the clip duration forces slow-motion video — flag it.
    audio = tmp_path / "a0.wav"
    audio.write_bytes(b"wav")
    item = assemble._ScenePlan(
        clip=tmp_path / "c0.mp4", audio=audio, clip_dur=4.0, eff_dur=6.0
    )
    (tmp_path / "c0.mp4").write_bytes(b"clip")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _graph_for_plan(tmp_path, [item])
    assert any("stretches its clip" in str(w.message) for w in caught)


def test_render_final_warns_when_no_music_bed_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = ProjectManifest.model_construct(
        grade_preset="none", letterbox=False, tiktok_frame=False,
        subtitle_style="karaoke", style_mode="story", aspect_ratio="9:16",
    )
    monkeypatch.setattr(assemble, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(assemble, "plan_scenes", lambda _m, _d: [])
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "_build_graph", lambda *a, **k: ([], "", "[cv]"))
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda *a, **k: None)
    with pytest.warns(UserWarning, match="no music bed available"):
        assemble.render_final(tmp_path)


def test_render_final_trailer_style_uses_quiet_music_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # style_mode="trailer" derives the quiet 0.22 bed gain into _build_graph.
    manifest = ProjectManifest.model_construct(
        grade_preset="none", letterbox=False, tiktok_frame=False,
        subtitle_style="karaoke", style_mode="trailer", aspect_ratio="9:16",
    )
    captured: dict[str, object] = {}

    def _capture(*args: object, **kwargs: object) -> tuple[list[str], str, str]:
        captured.update(kwargs)
        return ([], "", "[cv]")

    monkeypatch.setattr(assemble, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(assemble, "plan_scenes", lambda _m, _d: [])
    monkeypatch.setattr(assemble, "_resolve_music", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "_build_graph", _capture)
    monkeypatch.setattr(assemble, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(assemble, "persist_manifest", lambda *a, **k: None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assemble.render_final(tmp_path)
    assert captured.get("music_volume") == assemble.TRAILER_MUSIC_VOLUME


# ---------------------------------------------------------------------------
# Bloque A: native audio de-harsh (high-frequency filtering before loudnorm)
# ---------------------------------------------------------------------------


def test_final_mix_loudnorm_helper_toggles_the_deharsh_chain() -> None:
    # The helper is the single source of the final loudnorm stage: off keeps
    # the historical chain untouched; on inserts the de-harsh filters BEFORE
    # loudnorm so the -14 LUFS delivery target never changes.
    assert (
        assemble._final_mix_loudnorm("[ca]", native_audio_deharsh=False)
        == "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]"
    )
    assert (
        assemble._final_mix_loudnorm("[ca]", native_audio_deharsh=True)
        == f"[ca]{assemble.NATIVE_AUDIO_DEHARSH_FILTERS},"
        "loudnorm=I=-14:TP=-1.5:LRA=11[mixout]"
    )


def test_native_audio_deharsh_flag_filters_the_final_mix_in_the_graph(
    tmp_path: Path,
) -> None:
    # The flag rides _build_graph (every loudnorm site routes through the
    # helper): the de-harsh chain lands before loudnorm on the final mix.
    _, graph, _ = assemble._build_graph(
        [_plan_item(tmp_path)],
        total=5.0,
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
        no_music=True,
        native_audio_deharsh=True,
    )
    assert (
        f"[ca]{assemble.NATIVE_AUDIO_DEHARSH_FILTERS},"
        "loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in graph
    )
    # Default OFF keeps the historical graph untouched (no extra filters).
    _, plain_graph, _ = assemble._build_graph(
        [_plan_item(tmp_path)],
        total=5.0,
        project_dir=tmp_path,
        music=None,
        settings=Settings(_env_file=None),
        burn_subtitles=False,
        no_music=True,
    )
    assert "highshelf=f=7500" not in plain_graph
    assert "[ca]loudnorm=I=-14:TP=-1.5:LRA=11[mixout]" in plain_graph