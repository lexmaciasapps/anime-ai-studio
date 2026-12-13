# Block 3 — Audio & assembly: Qwen3-TTS narration, word-level ASS subtitles, FFmpeg studio assembly, MCP server, cinematic rule fixes

Objective: deliver Bloque 3 of anime-ai-studio: cinematic prompt rule fixes (anti-burial, consistent lighting,
villain presence, accessory coherence), `studio revise` iterative correction via Qwen4, local narration
synthesis with Qwen3-TTS, word-level subtitle alignment with faster-whisper (`.ass` karaoke), final
studio-style assembly with FFmpeg (ducking + loudnorm + NVENC), a native MCP server for OpenCode, and
mocked unit tests — 100% green. TikTok upload is OUT of scope (Bloque 4).
Branch: feat/bloque-3-audio-subtitles-mcp | Delivery: ask-on-risk (local work-unit commits; push/PR = user decision) | Test runner: `uv run pytest`

## Specs

- S1 — `pyproject.toml` (RTX 5090 cu130 + local audio): add to `dependencies`:
  `qwen-tts>=0.1.0`, `soundfile>=0.12.1`, `faster-whisper>=1.1.0`, `mcp>=1.2.0`, `torch>=2.6.0`,
  `torchaudio>=2.6.0`. Configure `[[tool.uv.index]]` with `name = "pytorch-cu130"`,
  `url = "https://download.pytorch.org/whl/cu130"`, `explicit = true`, and in `[tool.uv.sources]`:
  `torch = { index = "pytorch-cu130" }`, `torchaudio = { index = "pytorch-cu130" }`.
  Add the entry point `studio-mcp = "studio.mcp_server:main"`.
- S2 — `config.py` + `.env.example` optional settings (verbatim defaults):
  `TTS_MODEL: str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"`, `TTS_DEVICE: str = "cuda:0"`,
  `WHISPER_MODEL: str = "small"`, `WHISPER_DEVICE: str = "cpu"` (avoids cuDNN conflicts with PyTorch;
  runs in milliseconds on Ryzen 9950X3D with `int8`), `ASSETS_DIR: Path = Path("assets")`,
  `SUBTITLE_FONT: str = "DejaVu Sans"`.
- S3 — `schemas.py` + `prompts.py` cinematic improvements + voice, 100% backward compatible
  (defaults keep existing manifests loading):
  - `ProjectManifest.voice_instruct: str = Field(default="Deep, calm, authoritative male movie trailer narrator voice, dark cinematic cadence, crisp articulation")`
  - `ProjectManifest.final_video_path: str | None = None`
  - The 4 rules derived from real GPU tests, added OBLIGATORILY to `prompts.py`:
    1. REGLA ANTI-ENTIERRO: "Si el encuadre es `medium shot`, `medium close-up` o `close-up`, PROHIBIDO mencionar el suelo, pavimento, asfalto roto o charcos debajo de los personajes (el modelo sube el piso hasta el pecho y los entierra). Solo describe el suelo cuando sea explícitamente `full-body wide shot from head to toe`."
    2. "CONSISTENCIA DE ILUMINACIÓN Y HORA DEL DÍA: Cada escena debe repetir explícitamente la hora del día y esquema de iluminación del episodio (ej. `\"at night in dark rainy 1989 Shibuya with glowing cyan and red neon lights\"`), para evitar saltos de noche a día nublado."
    3. "PRESENCIA INTENSA EN PERSONAJES Y VILLANOS: Describe rasgos faciales marcados y emoción intensa (ej. `\"sharp angular jawline, heavy shadowed brow, narrowed cold predatory eyes, ruthless expression\"`), evitando rostros pasivos o infantiles."
    4. "COHERENCIA DE ACCESORIOS: Nunca mezcles gafas oscuras con ojos visibles descubiertos en el mismo plano; si un personaje no lleva gafas en esa escena, indica explícitamente `\"no sunglasses\"`."
- S4 — `director.revise_scenes()`:
  Signature `revise_scenes(project_dir: Path, feedback: str, scene_ids: list[int] | None = None, thinking: bool = True) -> ProjectManifest`.
  Loads `manifest.json`; builds a Qwen4 prompt with the `character_profiles` sheet, the current scenes
  (or those in `scene_ids`), the cinematic rules from `prompts.py`, and the user feedback in Spanish or
  English (e.g. `"en la escena 7 falta que Sukuna se vea malvado y no queden enterrados"`). Asks the LLM
  for a JSON with the updated scenes (and optionally `character_profiles` for global changes), strictly
  validates the complete `ProjectManifest` with Pydantic (retry with `thinking=False` on JSON failure),
  marks `image_status = "needs_redo"` and `clip_status = "needs_redo"` on modified scenes, and marks
  `audio_status = "needs_redo"` ONLY if `narration_text` changed. Saves `manifest.json` and returns the
  updated manifest.
- S5 — `src/studio/tts.py` local Qwen3-TTS synthesis:
  Calls `unload_strata()` and `free_comfyui()` before loading the model when
  `settings.tts_device.startswith("cuda")` (`--no-unload` skips the Strata step). Loads
  `Qwen3TTSModel.from_pretrained(settings.tts_model, device_map=settings.tts_device, dtype=torch.bfloat16, attn_implementation="sdpa")`
  (always `"sdpa"`, NEVER `flash_attention_2` — not installed in this environment). Processes only
  scenes with `narration_text.strip() != ""` whose `audio_status` is `"pending"` or `"needs_redo"`
  (or `--scene N`). Maps `manifest.language`: `"en"` -> `"English"`, `"es"` -> `"Spanish"`.
  Calls `model.generate_voice_design(text=scene.narration_text, language=lang_name, instruct=manifest.voice_instruct)`
  and saves to `projects/<id>/03_audio/scene_0X.wav` via soundfile. Updates `scene.audio_path` and
  `scene.audio_status = "rendered"`, saves `manifest.json` after each scene; at the end frees the model
  and calls `torch.cuda.empty_cache()`.
- S6 — `src/studio/subtitles.py` dynamic word-level `.ass`:
  `faster_whisper.WhisperModel(settings.whisper_model, device=settings.whisper_device, compute_type="int8")`
  with `word_timestamps=True` over each scene `.wav` (skipping scenes without narration). Real-time
  offsets = sum of the real durations of previous clips/audios, using the SAME effective-duration rule
  as `assemble.py` so subtitles never desync. Generates
  `projects/<id>/04_subtitles/captions.ass` for a 1080x1920 canvas:
  - Style `Hook` (safe top third: `Alignment=8`, `MarginV=360`, large bold font, thick black border)
    showing `manifest.hook_text_overlay` during the first `2.8` seconds.
  - Style `Captions` (TikTok safe zone: `Alignment=2`, `MarginV=480` from the bottom, above the 25%
    covered by the TikTok UI), grouping 2 to 4 words per block with karaoke/yellow/cyan highlight on
    the active word.
- S7 — `src/studio/assemble.py` FFmpeg studio assembler:
  Verifies clips exist in `02_clips/` and audios in `03_audio/` for narration scenes. Per scene: reads
  the real clip duration (`ffprobe`) and `.wav` duration (soundfile/ffprobe);
  `effective_dur = max(clip_dur, audio_dur + 0.35)` when there is audio; if
  `audio_dur + 0.35 > clip_dur`, adjusts clip speed slightly with `setpts=(effective_dur/clip_dur)*PTS`
  so video never cuts mid-phrase. Scales/crops with
  `scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1,fps=24`; generates
  silent audio for pure visual-impact/SFX scenes (`narration_text == ""`). Concatenates all scene
  segments in order. Background track (`assets/music/`): if `.mp3`/`.wav` files exist, selects one
  deterministically (or the `--music` one) and loops it for the total duration; if `assets/music/` is
  empty, generates a royalty-free dark ambient fallback with FFmpeg (deep 55 Hz sub-bass drone +
  filtered soft rain texture) so it never fails for lack of files. Mixes voice + music with
  `sidechaincompress` (auto-ducking) and normalizes with `loudnorm=I=-14:TP=-1.5:LRA=11`. Burns
  `04_subtitles/captions.ass` with the `ass=` filter and exports with `h264_nvenc` (automatic fallback
  to `libx264` if it fails) to `projects/<id>/05_output/draft.mp4`. Updates
  `manifest.final_video_path` and saves `manifest.json`.
- S8 — `cli.py`, `mcp_server.py`, `./opencode.json`, `AGENTS.md`:
  - `studio revise <project_dir> --feedback "..." [--scene N]`
  - `studio tts <project_dir> [--scene N] [--force] [--no-unload]`
  - `studio subtitles <project_dir>`
  - `studio assemble <project_dir> [--music PATH]`
  - `studio build <project_dir> [--stage-all]`: runs everything pending in order
    (`render` -> `tts` -> `subtitles` -> `assemble`).
  - `src/studio/mcp_server.py` using `mcp.server.fastmcp.FastMCP("anime-ai-studio")` exposing clean
    tools: `create_episode`, `inspect_episode`, `revise_scene`, `render_episode`, `assemble_episode`
    (all delegating to the real `director`, `comfy`, `tts`, `subtitles`, `assemble` functions and
    validating paths inside `projects/`).
  - `./opencode.json` at repo root registering the local MCP
    `"anime-studio": {"type": "local", "command": ["uv", "run", "studio-mcp"]}`; update `AGENTS.md`
    explaining to OpenCode to use these tools when the user asks to create, fix scenes, or rebuild
    the video.
- S9 — `tests/test_block3.py` + final verification (mocks for `Qwen3TTSModel`, `WhisperModel`, and
  `subprocess.run` of ffmpeg/ffprobe; no model downloads nor GPU required in CI):
  - `revise_scenes()` updating only the requested scene, Pydantic validation, correct `needs_redo`
    marking (no `audio_status` marking when `narration_text` did not change).
  - `prompts.py` verifying the 4 new rules (anti-burial, consistent lighting, villain presence,
    glasses coherence).
  - `tts.py` verifying `unload_strata()` + `free_comfyui()` calls, `attn_implementation="sdpa"`,
    `.wav` saving, and skipping scenes without narration.
  - `subtitles.py` verifying a valid `.ass` with `Hook` and `Captions` styles, safe-zone `MarginV`,
    and correct accumulated offsets.
  - `assemble.py` verifying FFmpeg command construction (`1080:1920`, `sidechaincompress`,
    `loudnorm`, `ass` filter, procedural music fallback, scenes without audio).
  - `mcp_server.py` verifying tool registration and basic validation.
  - Run in terminal: `uv sync`, `uv run pytest -v`, `uv run ruff check .` — fix every error/warning
    until 100% green. TikTok upload is NOT implemented (Bloque 4).

## Tasks

- T1 (S1) — pyproject.toml: dependencies + pytorch-cu130 index/sources + `studio-mcp` entry point — inline — DONE 2026-12-12 (commit 72cd642 / U1)
- T2 (S2) — config.py + .env.example: TTS/Whisper/Assets/Subtitle settings — inline — DONE 2026-12-12 (commit 72cd642 / U1)
- T3 (S3) — schemas.py fields (`voice_instruct`, `final_video_path`) + prompts.py `CINEMATIC_CONTINUITY_RULES` (4 rules as reusable constant) — inline — DONE 2026-12-12 (RED: 5 failing rule tests → GREEN: 5 passed; commit 72cd642 / U1)
- T4 (S4) — director.revise_scenes + tests (RED→GREEN) — inline — DONE 2026-12-12 (RED: collection error, function absent → GREEN: 6 revise tests passed; suite 67/67, ruff clean; commit 72cd642 / U1)
- T5 (S5) — tts.py + tests (RED→GREEN) — inline — DONE 2026-12-12 (RED: 8 ImportError → GREEN: 8 passed; SDPA handshake, no_unload, cpu, skip-empty, scene/force, es mapping; commit U2)
- T6 (S7) — assemble.py with shared effective-duration helper + tests (RED→GREEN) — inline — DONE 2026-12-12 (RED: 7 ImportError → GREEN: 7 passed; 1080:1920 chain, setpts 1.45, music loop/pick, nvenc→libx264 fallback, missing-file guards, anullsrc silent scenes; `plan_scenes` made public for T7 reuse; commit U2)
- T7 (S6) — subtitles.py reusing assemble's effective-duration rule + tests (RED→GREEN) — inline — DONE 2026-12-12 (RED: 7 ImportError → GREEN: 7 passed; WhisperModel int8/cpu, .ass 1080x1920, Hook/Captions styles+MarginV, 2.8s hook, effective-duration offsets, 2-4 word karaoke blocks, skip silent, missing-audio guard; commit U2)
- T8 (S8) — cli.py: revise/tts/subtitles/assemble/build commands — inline — DONE 2026-12-12 (RED: 3 failed → GREEN: 4 passed incl. registration + build order + stage_all force; suite 92/92; commit U2)
- T9 (S8) — mcp_server.py + opencode.json + AGENTS.md + mcp tests — inline — DONE 2026-12-12 (RED: 3 ImportError → GREEN: 3 passed; defensive FastMCP/MCPServer import verified live: 5 tools registered via list_tools(); `_resolve_project_dir` boundary enforced; opencode.json + AGENTS.md updated; .gitignore gains assets/; commit U2)
- T10 (S9) — uv sync + pytest -v + ruff check: 100% green — inline — DONE 2026-12-12 (uv sync: no changes; pytest 95 passed; ruff clean; MCP live probe 5 tools; commit 3816b2d / U2)
- T11 (S6/S7) — GPU bugfix pass (Bloque 3 real-run bugs): soundfile decode for subtitles (BUG 1), asplit ducking + extended filter escaping (BUG 2), bounded silent-scene audio (BUG 3, exposed by the graph audit) — inline — DONE 2026-12-12 (RED: new tests failing pre-fix → GREEN: suite 104/104 + ruff clean; real-ffmpeg smoke test 2.2 s; Log A14)

## Log

- L1 (2026-12-12, user request, verbatim opening): "Actúa como un Arquitecto de Software Senior en Python e Ingeniero Multimedia sobre CachyOS (Arch Linux + RTX 5090). Vamos a construir el Bloque 3 del proyecto `anime-ai-studio`: corrección de reglas cinematográficas, herramienta de revisión iterativa (`studio revise`), servidor MCP nativo para control total desde OpenCode, síntesis de voz local con Qwen3-TTS, alineación de subtítulos palabra por palabra con faster-whisper y ensamblaje final estilo estudio con FFmpeg." Plus PASO 0 directive: "PASO 0 OBLIGATORIO (INSPECCIÓN ANTES DE PROGRAMAR): Lee `AGENTS.md`, `pyproject.toml`, `.env.example`, `src/studio/config.py`, `src/studio/schemas.py`, `src/studio/prompts.py`, `src/studio/director.py`, `src/studio/vram.py`, `src/studio/comfy.py`, `src/studio/cli.py` y `tests/test_block2.py`. (NO leas `.env`)." The complete 9-section spec is recorded in S1–S9 above with verbatim literals (defaults, rule texts, signatures, FFmpeg filters); closing directive: "No implementes todavía la subida a TikTok (eso será el Bloque 4)."
- A1 (analysis): PASO 0 inspection delegated to one read-only explorer (10 files exceed the inline evidence budget); handoff pending.
- A2 (analysis): conflict resolved — Bloque 2 S1 said "Do NOT add torch (ComfyUI runs in its own environment)"; the user's Bloque 3 spec explicitly requires `torch`/`torchaudio` in THIS project for local Qwen3-TTS. Explicit user request wins; ComfyUI stays a separate environment (VRAM handshake unchanged).
- A3 (state): repo on `main`, clean except untracked user files (`bloque2-promtp.txt`, `bloque_3prompt.txt`, `projects/*` — not committed). Feature branch `feat/bloque-3-audio-subtitles-mcp` to be created before the first work-unit commit. Forecast ~1,300 changed lines over 10 tasks → multiple ~400-line work-unit commits. Delivery strategy ask-on-risk: no publish (push/PR) is requested now, so no chain decision is needed yet.
- A4 (decision, 2026-12-12): PASO 0 gap resolved — the explorer could not read `.env.example` (tool permission layer rejected it); the parent read it directly (7 existing keys: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_THINKING, COMFYUI_URL, PROJECTS_DIR). `.env` itself was never read, per user directive.
- A5 (decision): Settings fields use lowercase names (`tts_model`, `tts_device`, `whisper_model`, `whisper_device`, `assets_dir`, `subtitle_font`) matching the existing codebase convention; pydantic-settings maps the uppercase env keys (`TTS_MODEL`, …) case-insensitively, so `.env.example` keeps the user's exact key names and the verbatim defaults from S2.
- A6 (API verification via Context7): (1) `qwen_tts.Qwen3TTSModel.generate_voice_design(text, instruct, language)` returns `Tuple[List[np.ndarray], int]` (waveforms, sample rate) → save with `soundfile.write(path, wavs[0], sr)`; (2) in mcp 2.x `FastMCP` was renamed `MCPServer` (`mcp.server.fastmcp` becomes a stub raising ModuleNotFoundError) → `mcp_server.py` will use a defensive import covering both 1.x and 2.x; (3) test_block2.py pins DIRECTOR_SYSTEM_PROMPT via whitespace-normalized substring checks → appending a new section and exposing a reusable `CINEMATIC_CONTINUITY_RULES` constant is safe.
- A7 (state): branch `feat/bloque-3-audio-subtitles-mcp` created; `uv sync` running in background (delegated install: torch cu130 is a multi-GB download). RED observed for the 5 cinematic-rule tests against the pre-change prompts.py.
- A8 (environment, 2026-12-12): `uv sync` DONE (delegated): torch 2.14.1+cu130, torchaudio 2.11.0+cu130 (CUDA available: True, build 13.0), qwen-tts 0.1.1, soundfile 0.14.0, faster-whisper 1.2.1, mcp 2.3.0, pytest 9.2.0, ruff 0.17.6. Warnings: qwen-tts 0.1.1 pins `gradio==3.36.1` → markdown-it-py downgraded 4.3.0→2.2.0 (uv resolved with no conflict); importing `qwen_tts` emits a non-fatal "SoX could not be found" warning. mcp 2.3.0 CONFIRMED: `mcp.server.fastmcp.FastMCP` is GONE (ModuleNotFoundError); `mcp.server.mcpserver.MCPServer` is the entrypoint (has `.tool`, `.run(transport="stdio")`, `list_tools`). Real API probe: `generate_voice_design(self, text, instruct, language=None, non_streaming_mode=True, **kwargs) -> Tuple[List[np.ndarray], int]` → call with keywords per S5.
- A9 (decision): ruff 0.17.6 includes TRY004 + PLR0402 in its DEFAULT ruleset (verified with a zero-config probe file) → all new code raises `TypeError` for invalid types and avoids `import x as x` aliases. comfy.py: private `_persist_manifest` promoted to public `persist_manifest` (shared by every stage that mutates the manifest); the 2 internal call sites updated; no external references existed. `revise_scenes` design: patch JSON `{"scenes": [{"scene_id", ...changed fields}], "character_profiles": {...}}`; strictness = structural parse (ValueError/TypeError) + full `ProjectManifest` re-validation; MAX_ATTEMPTS=3 with `thinking=False` retry + exact-error feedback (matches `generate_manifest`); statuses: modified scenes → image/clip `needs_redo`, audio `needs_redo` only when `narration_text` VALUE changed.
- A10 (delivery, U1): commit `72cd642` — 10 files, 4,578 insertions (uv.lock = 4,106 generated lines excluded from the authored count; ~500 authored lines in one coherent unit — overage vs the ~400 heuristic reported per work-unit-commits, not code-golfed). Checks at commit: `.venv/bin/python -m pytest -q` → 67 passed; `.venv/bin/ruff check .` → All checks passed. Runtime harness: N/A (U1 is library/LLM-flow code with no runtime boundary beyond the unit tests; real LLM/ComfyUI exercise happens later via CLI). Rollback boundary: `git revert 72cd642` cleanly removes the Bloque 3 foundation (no migrations, no persisted state). RDD: mode on (default); assessment `--base-ref 900acad --committed-only --untracked-scope=exclude --expected-untracked-inventory=sha256:b42025…` → risk `medium` (configuration_change `.env.example`), `review_due: false` / `under_budget` → no review started; boundary stays pending until a high-risk commit or user request. Untracked user files (`bloque2-promtp.txt`, `bloque_3prompt.txt`, `projects/*`) declared excluded, never committed.
- A11 (implementation, T5-T9): T5 `tts.py` — `render_audio()` reuses `select_scenes`/`scene_asset_filename`/`persist_manifest`; `load_manifest` promoted to comfy.py (public counterpart of `persist_manifest`), director.py refactored to use it; model released in `finally` + `torch.cuda.empty_cache()` on CUDA only. T6 `assemble.py` — `plan_scenes()` public shared helper (S6/S7 single source of truth for effective duration); per-scene `apad=whole_dur` keeps audio/video segment lengths equal for concat; `-stream_loop -1` + `atrim` for music; lavfi `sine=55Hz` + `anoisesrc` pink→bandpass for the fallback bed; NVENC→libx264 retry. T7 `subtitles.py` — `_block_words` greedy 3-4 word blocks closing on >0.35s pauses; ASS karaoke `{\kf<centis>}` with yellow base/cyan highlight (Primary/SecondaryColour); offsets accumulate `plan_scenes` effective durations. T8 — commands delegate to stage functions; `build` calls the command functions so `--stage-all` maps to `force=True` on render+tts. T9 — defensive import verified live (mcp 2.3.0: `MCPServer.tool()`, async `list_tools()`, sync `run(transport="stdio")`); `.gitignore` gains `assets/` (m4a/flac/ogg were not covered by the global media extensions). Ruff 0.17.6 defaults also flag RUF100 (unused noqa), F541 (f-string without placeholders), PLW1510 (subprocess.run needs explicit check=); lavfi sources live in inputs, not the filter graph.
- A12 (verification, T10): `uv sync` → 159 packages resolved, no changes; `.venv/bin/python -m pytest -v` → 95 passed; `.venv/bin/ruff check .` → All checks passed. MCP live probe: 5 tools registered (`assemble_episode`, `create_episode`, `inspect_episode`, `render_episode`, `revise_scene`); `.venv/bin/studio-mcp` present. Bloque 3 complete; next = U2 commit + RDD assessment.
- A13 (delivery, U2 + RDD review outcome, 2026-12-12): commit `3816b2d` (U2 = T5–T10, HEAD). RDD assessment (`--base-ref 900acad --committed-only`): risk `high` (`process_boundary`, `src/studio/assemble.py`), `review_due: true`; consent via native v3 envelope → granted. START froze lineage `review-4bc7fc0d8257c11d` (risk high, correction budget 200, canonical 4 lenses). The whole-branch candidate (6,530 lines) hit terminal `lens_context_budget_exceeded`; per the native continuation the scope was reduced to U2 alone (base_tree `b08b4bd` → candidate_tree `6af98dd`, 1,959-line diff). All four lenses captured: readability first; risk/resilience/reliability reviewed inline by the principal per explicit user instruction ("No lo hagas con subagentes, hazlo todo tu el principal"). RDD was turned off globally mid-session; re-enabled on the user's explicit choice ("Reactivar y terminar la revisión": `gentle-ai review mode enable --scope=global`), and the frozen lineage resumed with identical slot tokens. Terminal closure on the last admitted capture: `state: approved`; 13 findings, all WARNING/SUGGESTION, all `informational` — no blockers, no correction opened. Acknowledged exactly once via the native operation: `gentle-ai.review-acknowledged/v1`, `authority: burned`. Non-blocking follow-ups for a later slice: R1-filtergraph-escape-incomplete, R1-mcp-music-path-unbounded, R2-block-words-doc-mismatch, R2-dup-caption-path-constants, R2-dup-vram-handshake, R2-public-api-private-type, R2-redundant-last-word-disjunct, R2-unused-loop-binding, R3-block-words-can-emit-single-word-blocks, R3-unguarded-ratio-division, R4-no-subprocess-timeout, R4-render-episode-skips-free-on-failure, R4-cli-narrow-exception-scope. U1 boundary (`900acad..72cd642`) stays pending `under_budget` (medium, A10): no review started; only on user request or a future due assessment. Delivery: nothing pushed; push/PR remains a user decision.
- A14 (bugfix pass, 2026-12-12): Fixed the two real GPU bugs from the `projects/sukuna_vs_gojo_rainy_shibuya_1989` Bloque 3 run, plus one latent bug the requested `_build_graph` audit exposed. User directive: "Haz todo este trabajo tú mismo inline como agente principal (NO delegues a subagentes ni lances revisiones paralelas)." BUG 1 (`subtitles.py`): `model.transcribe(str(wav), ...)` crashed inside faster-whisper's PyAV decode (`av.open(..., metadata_errors="ignore")` → `TypeError` with the installed PyAV build); fix: new `_load_audio_16k_mono()` decodes via soundfile (`dtype="float32", always_2d=True`), averages channels to mono, resamples to 16 kHz with `torchaudio.functional.resample` (torchaudio 2.11.0 already a dependency — no new deps) and passes the `np.ndarray` straight to `transcribe()`. BUG 2 (`assemble.py`): `[ca]` (output of `concat=…:v=1:a=1[cv][ca]`) was consumed by both `sidechaincompress` and `amix` → ffmpeg aborted with "matches no streams / Error binding filtergraph inputs/outputs: Invalid argument"; fix: `[ca]asplit=2[ca_sc][ca_mix]` feeding the sidechain detector and the mix; `_escape_filter_path` extended to escape `[ ] , ;` on top of `\ : '` (resolves follow-up R1-filtergraph-escape-incomplete). Full graph audit per the directive: lavfi/file input indices verified correct (`_append_music_branch` idx arithmetic), `[cv]ass=…[vout]` vs `-map [vout]/[cv]` + `-map [mixout]` verified, every label consumed exactly once after the split. BUG 3 (latent, found by that audit + the real-ffmpeg smoke test): silent scenes built `anullsrc` (infinite source) + `apad=whole_dur`, but `apad` only pads after input EOF — which anullsrc never reaches — so those audio branches were infinite (observed live: ffmpeg pinned ~97% CPU for >10 min with >19 GB RSS on a 3.7 s reel). Probe-verified the semantics: `anullsrc+apad=whole_dur=0.5` → rc=124 (timeout); `anullsrc+atrim=duration=0.5` → rc=0 in 25 ms. Fix: `atrim=duration=<eff_dur>` on the silent branch. Tests (RED→GREEN, `tests/test_block3.py`): 9 new — parametrized `_load_audio_16k_mono` (48k/24k × mono/stereo → 1-D float32 16 kHz, channel averaging proven), ndarray-not-str transcribe call, asplit presence + `[ca]` defined-once/consumed-once invariant, bounded silent branches, extended escaping, and a real-ffmpeg end-to-end smoke test (real ffprobe + soundfile wavs + lavfi clips + production `_render_ass` captions; pre-fix it hung >10 min, post-fix 2.2 s). Suite 104 passed (was 95); ruff clean (PLW1510: explicit `check=False`). Work-unit commit on main (single fix unit; hash in git log). RDD: assessment follows post-commit; no review started per the no-parallel-reviews directive.