# MiniMax H3 Ref2VA integration gaps — close 5 pending gaps (validated on RTX 5090)

Objective: close the 5 pending integration gaps for MiniMax H3 Ref2VA multi-shot mode.
Delivery strategy: single local change set (no commits requested); test runner: `uv run pytest`.
Constraint: 100% inline work (no subagents). `dialogue_engine == "tts"` stays 100% backward compatible.

## Specs

- S1 (6-section Ref2VA prompt + vocal syntax + alignment lines):
  - Add `format_h3_ref2va_prompt(subject_definitions, summary, retention_analysis, detailed_description, soundscape, *, music="N/A")` -> 6 blank-line-separated sections: `subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music:` (validated shape: `test_gon_meruem_ref2va.txt`).
  - Vocal syntax before `<d>`: `speaking in a {vocal} voice (S1), says: <d>[{lang_name}] {narration}</d>`; prepend `[Shot 1] At 00:00.000, ` when the visual lacks `[Shot `.
  - Alignment lines: I2VA `"For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."`; FL2VA (Auto-FLF2V with end frame) `f"How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the {dur:.2f}-second mark of the target video."`
  - Ref2VA h3_native prompts use the 6-section format built mechanically from refs/profiles/body-sheet/env-plate + scene text.
- S2 (up to 9 refs + decoupled upscale):
  - Both H3 patchers accept 1-9 references (`REF2VA_MAX_REFS = 9`); `render_h3_script` and `_ref2va_scene_refs` follow the same cap.
  - `upscale: bool | None = None` on both patchers and render functions: None -> `enable_upscale = bool(hq)`; True/False control `Boolean (enable latent upscale)` + `Float (upscale factor)` (1.5 vs 1.0) independent of hq.
  - CLI `render --upscale/--no-upscale`; yellow warning when `--hq` rides with `--no-upscale`.
- S3 (subtitles over native H3 audio):
  - When `item.native_av`: resolve block audio from `scene.foley_path` on disk, else extract clip audio to a temp mono 16 kHz wav (fail-soft when the clip has no audio track); whisper the real speech window in karaoke AND cinema branches; no subtitles for fully-silent blocks.
- S4 (assemble clean-audio + relaxed scene-count schema):
  - Schemas: `scenes` min_length -> 1; `_validate_scene_sequence` enforces >= 2 scenes when `dialogue_engine == "h3_native"`, >= 4 when `"tts"`; total stays 15.0-95.0.
  - Assemble: `no_music=True` OR (`native_av_mode` and `music_bed is None`) -> no drone/bed; `[ca]` straight to `loudnorm=I=-14:TP=-1.5:LRA=11[mixout]`.
  - Native + real music: `[ca]asplit=2[ca_sc][ca_mix]`, `[msc][ca_sc]sidechaincompress=threshold=0.06:ratio=3.5:attack=15:release=280[msc_ducked]`, `[ca_mix][msc_ducked]amix=inputs=2:duration=first:normalize=0[mixed]`.
  - `_has_audio_stream(path)` via `ffprobe -select_streams a`; native clip missing audio -> warning + `anullsrc` stereo of `eff_dur + black_lead_sec`.
  - CLI `assemble --no-music`.
- S5 (Director/Linter h3_native multi-shot rules):
  - `H3_MULTISHOT_RULES` in prompts.py (multi-shot `[Shot N] At MM:SS.mmm,` structure, `<Subject N>`/`<Picture N>` discipline, vocal syntax, 6-section Ref2VA shape).
  - `generate_manifest(..., dialogue_engine=...)` param injecting the rules into the system prompt.
  - Linter: `too_many_two_char_scenes` exempt when `dialogue_engine == "h3_native"`.
  - CLI `studio new --dialogue-engine tts|h3_native` stamping `manifest.dialogue_engine`.

## Tasks

- T1 (S1, inline): comfy.py — `format_h3_ref2va_prompt`, `_h3_native_description` vocal syntax + shot prefix, `_h3_clip_prompt`/`_ref2va_clip_prompt` wiring, alignment lines, `_render_one_clip_h3` end-image/duration plumbing. Status: done.
- T2 (S2, inline): comfy.py — `REF2VA_MAX_REFS=9`, patcher caps, `upscale` param everywhere, cli `--upscale/--no-upscale` + warning. Status: done.
- T3 (S3, inline): subtitles.py — native-audio whisper pass. Status: done.
- T4 (S4, inline): schemas.py + assemble.py + cli.py — scene-count rules, clean-audio graph, `_has_audio_stream`, `--no-music`. Status: done.
- T5 (S5, inline): prompts.py + director.py + linter.py + cli.py — `H3_MULTISHOT_RULES`, `generate_manifest` param, linter exemption, `new --dialogue-engine`. Status: done.
- T6 (inline): update existing tests pinning old formats + add new unit tests per requirement list; run `uv run pytest` and `uv run ruff check .` until green. Status: done (1305 passed, ruff clean).

## Log

- L1 (original request, verbatim intent): close 5 pending integration gaps in the anime-ai-studio repo for MiniMax H3 Ref2VA multi-shot mode (validated on RTX 5090): 6-section Ref2VA prompt format, up to 9 refs + decoupled `--upscale`, subtitles over native H3 audio, clean-audio assemble + relaxed scene-count schema, and Director/Linter h3_native multi-shot rules. Work 100% INLINE — no subagents. Read schemas/comfy/subtitles/assemble/prompts/director/linter/cli + related tests before editing. End with `uv run pytest` and `uv run ruff check .` passing. Keep `dialogue_engine == "tts"` 100% backward compatible everywhere.
- L2: pre-compaction exploration completed (all 8 source files + H3 regions read); post-compaction re-read of comfy.py H3 regions, patchers, render_clips, and the test suites (test_audio_layers, test_minimax_h3, test_minimax_h3_ref2va) done. Validated 6-section script confirmed at `test_gon_meruem_ref2va.txt` (untracked, source of truth for S1 shapes).
- Assumption (A1): no-voice_instruct h3_native vocal clause falls back to `speaking in the reel's narrator voice (S1), says:` (spec fixes the `a {vocal} voice` template for explicit instructs only).
- Assumption (A2): body-sheet/env-plate extra slots now ride under the 9-ref budget (was 3); the 3-portrait skip test inverts accordingly.
- L3: T6 complete. New tests added this session: schemas (2-scene h3_native accepted / 1-scene rejected with engine message / tts keeps 4-scene floor), director+linter (H3_MULTISHOT_RULES injection, pre-validation engine stamp, scene-count rule inside the correction loop, trailer pacing exemption), alignment lines (I2VA single-reference anchor, FL2VA start/end marks, tts carries none), decoupled upscale (both patchers + render_clips wiring + CLI help flags), subtitles native (karaoke prefers foley on disk, temp-demux fallback with cleanup, silent block gets no subtitles, cinema speech-window alignment + lazy whisper, tts cinema never loads whisper). Full suite: 1305 passed, 72 warnings; `ruff check .` all checks passed.