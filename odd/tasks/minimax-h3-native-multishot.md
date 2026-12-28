# MiniMax H3 native multi-shot + joint audio/lip-sync

Objective: replicate Seedance 2.0 / Kling 3.0-style native multi-shot + joint
audio/lip-sync using the locally installed MiniMax H3 via the official
`H3-Context-IR` script format, with multi-shot 4-15s block support, a
`studio h3-test` CLI command, linter rules, and MMAudio protection.
Branch: `feat/minimax-h3-native-multishot` (from `main` @ ff51bc6).
Delivery strategy: single PR on the feature branch (push/PR is a human decision).
Test runner: `uv run pytest -v` + `uv run ruff check .`.

## Specs

- **S1 — Official H3-Context-IR formatter.** Add
  `comfy.format_h3_official_prompt(description, soundscape, *, music="N/A",
  alignment_line="") -> str`. It produces an optional `alignment_line` followed
  by a blank line, then the three official fields in order:
  `integrated_multimodal_description:`, `overall_soundscape:`,
  `non_diegetic_music:`. Dialogue uses `<d>[...]</d>` tags.
- **S2 — `_h3_clip_prompt` h3_native branch.** Update
  `comfy._h3_clip_prompt(scene, *, dialogue_engine="tts", language="ja")`. For
  `h3_native` use the official 3-field format with `non_diegetic_music: N/A`
  (never ghost music). If `scene.narration_text.strip()` is non-empty insert
  dialogue with speaker label `(S1)` and tag `<d>[{lang_name}] {text}</d>`
  (e.g. `[Japanese]`, `[English]`, `[Spanish]`) inside
  `integrated_multimodal_description`, describing vocal performance and
  character gender/timbre from `voice_instruct` (never `"no spoken dialogue"`).
  If empty include `"no one speaks; all characters keep their lips closed"` in
  the description and put hits/ambience in `overall_soundscape`. For
  `dialogue_engine == "tts"` keep current behavior without breaking existing
  tests. Apply the same h3_native treatment to `_ref2va_clip_prompt`.
- **S3 — Multi-shot 4-15s blocks.** `Scene.duration_sec` max 6.0 -> 15.0. Add
  `ProjectManifest.dialogue_engine: Literal["tts", "h3_native"] = "tts"`. Add
  `Scene.h3_script: str = ""` (when filled in `h3_native` mode, sent verbatim to
  H3 respecting the 3 fields and `<d>[...]</d>` tags). In `comfy`
  `_effective_clip_duration`: raise cap 6.0 -> 15.0 when `video_backend != "wan"`
  (or H3 scene).
- **S4 — Assembly native AV + trailer music.** In `assemble.py` add
  `TRAILER_MUSIC_VOLUME = 0.22` (when `manifest.style_mode == "trailer"`). In
  `h3_native` mode (clip has native audio in `foley_path` without TTS
  `audio_path`) do NOT duck/mute native audio — treat as clean main
  dialogue+SFX track (`FOLEY_VOLUME = 1.0` in `h3_native` or `native_av_mode`
  flag). Add warning when `music_path` is None or when a `tts`-mode scene
  stretches `ratio > 1.20` (slow-motion drift).
- **S5 — CLI `--dialogue-engine` + `h3-test`.** `--dialogue-engine tts|h3_native`
  on `studio build` (when `h3_native`: omit `tts()` and omit MMAudio `foley()`,
  keeping H3's native 32 kHz stereo audio). New `studio h3-test --script-file
  PATH --refs IMG1 [--refs IMG2] --duration 10 --aspect 16:9 --out clip.mp4
  [--hq] [--fl2va]` sending an official multi-shot H3-Context-IR script
  (3-4 cuts in 10-12s with `<d>[Japanese] ...</d>`) directly to
  `minimax_h3_ref2va_api.json` (or `fl2va` with 1 initial image) in ComfyUI and
  downloading the ready `.mp4` with native audio+lip-sync.
- **S6 — MMAudio protection.** `render_foley` gains `skip_voiced: bool = True` —
  never run MMAudio over scenes with `narration_text` (avoids Synchformer
  hallucinations like `"I bet"` / `"like sugar"`).
- **S7 — Linter rules.** In `linter.py` add: `vocal_word_in_sfx_cue` (error for
  `vocal|voice|speech|whisper|talking|mutter|singing|shout|scream|laugh|giggle`),
  `engine_roar_in_sfx_cue` (warning for `aura roar|roar building`),
  `male_pitch_drift_in_voice_instruct` (warning if `male` appears with
  `pitch rising|high-pitched|bright|cracked` without `deep|baritone|low`).
- **S8 — Tests + green suite.** Unit tests for all new blocks. `uv run pytest`
  and `uv run ruff check .` pass at the end.

## Tasks

- [x] T1 (S3, inline): schemas — `duration_sec` cap 15.0, `ProjectManifest.dialogue_engine`, `Scene.h3_script`. commit: 3092e46
- [x] T2 (S1,S2,S6, inline): comfy — `format_h3_official_prompt`, `_h3_clip_prompt`/`_ref2va_clip_prompt` h3_native, `render_foley(skip_voiced)`, `_effective_clip_duration` cap. commit: 3092e46
- [x] T3 (S4, inline): assemble — `TRAILER_MUSIC_VOLUME`, native AV mode, warnings. commit: e4e6c8f
- [x] T4 (S5, inline): cli — `--dialogue-engine` on build, `h3-test` command. commit: 1205cfa
- [x] T5 (S7, inline): linter — 3 new rules. commit: 968a0f0
- [x] T6 (S8, inline): full `uv run pytest` + `uv run ruff check .`. commit: (this unit)

## Log

- L1 (user request, verbatim from task checkpoint): Replicate Seedance 2.0 /
  Kling 3.0-style native multi-shot + joint audio/lip-sync using locally
  installed MiniMax H3 via the official `H3-Context-IR` script format (3 fields:
  `integrated_multimodal_description:` / `overall_soundscape:` /
  `non_diegetic_music:` with `<d>[...]</d>` dialogue tags), plus multi-shot
  4-15s block support, a `studio h3-test` CLI command, linter rules, and MMAudio
  protection. Work 100% INLINE (no subagents). Read schemas.py, comfy.py,
  assemble.py, subtitles.py, cli.py, and both H3 workflow JSONs before editing;
  run `uv run pytest` and `uv run ruff check .` at the end.
- 2026-12-28: Feature branch created; context gathering complete (schemas,
  comfy H3 regions, assemble audio graph, linter, cli build, tests, both
  workflow JSONs). Implementation starting with T1.
- 2026-12-28: T3 (assemble native A/V mode) done and committed as e4e6c8f.
  Full suite green (1265 passed), ruff clean. RDD assess: medium/under_budget
  (no native review). Next: T4 (cli).
- 2026-12-28: T4 (cli --dialogue-engine + h3-test) done. New comfy
  ``render_h3_script`` harness (verbatim script -> Ref2VA/FL2VA workflow,
  native audio + lip-sync mp4). ``build --dialogue-engine h3_native``
  persists the engine and skips tts + MMAudio foley (even with
  --foley-source mmaudio); warns when h3_native runs without an H3 backend.
  ``studio h3-test`` = standalone multi-shot test command (VRAM handshake +
  preflight + free). Suite green (1275 passed), ruff clean. Next: T5 (linter).
- 2026-12-28: T5 (linter) done. Three new rules: ``vocal_word_in_sfx_cue``
  (error — MMAudio Synchformer hallucinates speech over vocal tokens in
  sfx_cue), ``engine_roar_in_sfx_cue`` (warning — aura/dread roars resolve
  into a literal engine roar), ``male_pitch_drift_in_voice_instruct``
  (warning — 'male' + high/bright/cracked pitch without a deep/baritone/low
  anchor drifts feminine/childish). 8 new tests in section 10 of
  test_linter.py (scene-patching helper since the schema requires >= 4
  scenes; sfx_cue min_length=3 forbids empty strings). Suite green (1283
  passed), ruff clean. Next: T6 (final verification + report).
- 2026-12-28: T6 done — full `uv run pytest` 1283 passed, `uv run ruff check .`
  clean. Feature complete: 4 work-unit commits (3092e46 schemas+comfy,
  e4e6c8f assemble, 1205cfa cli, 968a0f0 linter) + this doc slice. RDD assess
  per commit: all medium/under_budget (no native review). Push/PR remains a
  human decision.