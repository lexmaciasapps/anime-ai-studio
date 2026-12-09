# Block 1 — Core pipeline: uv scaffolding, data contracts, Director, CLI

Objective: deliver Bloque 1 of anime-ai-studio (modular agentic system for 100% local
9:16 "Anime Live-Action / Dark Fantasy" reels): uv + Python 3.12 setup, hardened
.gitignore, AGENTS.md operating rules, Pydantic v2 contracts, Director agent against a
local OpenAI-compatible API, Typer + Rich CLI (new/validate/inspect), pytest suite —
100% green. Bloque 2 (ComfyUI) and Bloque 3 (TTS/FFmpeg) are OUT of scope.
Branch: feat/block1-core-pipeline | Delivery: single-pr (local work-unit commits; push/PR = user decision) | Test runner: `uv run pytest`

## Specs

- S1 — uv setup (Python 3.12): `pyproject.toml` with hatchling build system
  (`packages = ["src/studio"]`); deps `pydantic>=2.9`, `pydantic-settings>=2.6`,
  `openai>=1.55`, `typer>=0.15`, `rich>=13.9`, `python-dotenv>=1.0`;
  `[dependency-groups] dev`: `pytest>=8.3`, `ruff>=0.8`; `[project.scripts]`
  `studio = "studio.cli:app"`; `.python-version` = 3.12 so uv provisions Python 3.12.
- S2 — Hardened `.gitignore` with EXACTLY the user-specified lines (Python env/caches;
  secrets `.env`/`*.pem`/`*.token`/`*.key`; heavy AI assets under
  `projects/*/01_images|02_clips|03_audio|04_subtitles|05_output`; media/binaries
  `*.safetensors|*.gguf|*.mp4|*.png|...`), with `!projects/.gitkeep` and
  `!workflows/.gitkeep`. Plus `.env.example` with LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
  LLM_TEMPERATURE, COMFYUI_URL, PROJECTS_DIR (documented defaults).
- S3 — `src/studio/config.py`: pydantic-settings `BaseSettings` reading `.env`
  (case-insensitive), fields: `llm_base_url` ("http://127.0.0.1:8080/v1"),
  `llm_api_key` ("local-no-key-needed"), `llm_model` ("qwen"), `llm_temperature` (0.7),
  `comfyui_url` ("http://127.0.0.1:8188"), `projects_dir` (Path("projects")); cached
  accessor `get_settings()`.
- S4 — `src/studio/schemas.py`: `CameraMovement` Literal (static, push_in, pull_out,
  pan_left, pan_right, tilt_up, orbit, handheld_shake); `AssetStatus` Literal (pending,
  rendered, approved, needs_redo); `Scene` (scene_id>=1; duration_sec 1.5–6.0;
  narration_text <=220 chars, may be empty; image_prompt >=20 chars English
  photorealistic live-action for Z-Image-Turbo/FLUX; negative_prompt with robust
  anti-2D/cartoon/watermark/black-bars default; motion_prompt >=10 chars for Wan 2.2 /
  LTX-2.5 I2V; camera_movement; sfx_cue >=3 chars; image/clip/audio_status default
  "pending"; image/clip/audio_path str|None); `ProjectManifest` (project_id slug
  `[a-z0-9_]+`; title 3–120; language "en"|"es"; target_duration_sec 15.0–95.0;
  aspect_ratio Literal["9:16"]="9:16"; fps Literal[24,30]=24; hook_text_overlay max 8
  words; caption 5–300; hashtags 3–6 normalized adding "#"; music_mood royalty-free
  only, never copyrighted songs; cta_comment_question; is_aigc=True; scenes >=4) with
  `@model_validator(mode="after")`: scene_id sequential starting at 1 AND sum of
  duration_sec within 15.0–95.0.
- S5 — `src/studio/prompts.py`: Director system prompt — dark-cinema director persona,
  TikTok retention rules (brutal 2–3s hook in scene 1, dynamic cuts), image_prompt /
  motion_prompt ALWAYS in English 100% photorealistic live-action regardless of reel
  language (never "anime style" words), zero copyrighted official music, strict JSON
  output with the exact schema skeleton.
- S6 — `src/studio/director.py`: `OpenAI(base_url=settings.llm_base_url,
  api_key=settings.llm_api_key)`; robust `_extract_json` (strips `<think>`/`<thinking>`
  reasoning blocks, markdown ```json fences, falls back to outermost braces);
  `generate_manifest` validates with `ProjectManifest.model_validate` and retries up to
  2 times feeding back the exact Pydantic error for self-correction;
  `scaffold_project_dir` creates `projects/<project_id>/` with the 5 subfolders
  (01_images, 02_clips, 03_audio, 04_subtitles, 05_output) and writes formatted
  `manifest.json`; refuses to clobber an existing project.
- S7 — `src/studio/cli.py`: Typer + Rich commands `new` (--idea required, --lang
  en|es default en, --duration int default 30, --slug optional; prints rich table scene
  by scene), `validate <project_dir>` (validates manifest.json, clear errors),
  `inspect <project_dir>` (summary, summed real duration, per-scene pending/approved
  status, whether referenced files exist on disk).
- S8 — `tests/test_schemas.py` (pytest): valid manifest; reject invalid project_id;
  reject hook_text_overlay > 8 words; reject non-sequential scene_id; reject total
  duration out of range; hashtag "#" normalization; `_extract_json` with `<think>` and
  markdown blocks; `scaffold_project_dir` with tmp_path.
- S9 — Final verification 100% green: `uv sync`, `uv run pytest -v`, `uv run ruff check .`
  — fix every error/warning until all pass.
- S10 — `AGENTS.md`: repo structure, how to edit/regenerate specific scenes via
  manifest.json (`*_status` → "needs_redo" or "pending"), security rules (respect
  .gitignore, NEVER browser bots to upload to TikTok, always keep is_aigc: true, never
  copyrighted official music), available `uv run` commands. Brief quick-start section
  appended to the END of README.md (never overwrite existing content).

Assumptions (documented design decisions, not user requirements):
- `narration_text` defaults to "" (empty allowed for pure visual/SFX scenes).
- `--duration` CLI option validated with min=15/max=95 (mirrors schema constraint).
- `studio new` refuses to overwrite an existing project (manifest.json present).

## Tasks

- T1 (S1, S2, S3) — Scaffolding + settings: pyproject.toml, .python-version,
  .gitignore, .env.example, directory tree (workflows/, projects/, src/studio/, tests/,
  odd/tasks/), .gitkeep files, src/studio/__init__.py, config.py. Route: inline.
  Status: done. Commit: 8dcbf78.
- T2 (S4, S5) — Contracts + prompts: schemas.py, prompts.py. Route: inline.
  Status: done. Commit: 8dcbf78.
- T3 (S6) — Director: director.py (tests written first, RED observed:
  ModuleNotFoundError exit 2). Route: inline. Status: done. Commit: b89d054.
- T4 (S7) — CLI: cli.py. Route: inline. Status: done. Commit: b89d054.
- T5 (S8) — Tests: tests/test_schemas.py. Route: inline. Status: done (10/10 green).
  Commit: b89d054.
- T6 (S9) — Verification: uv sync + pytest -v + ruff check until 100% green.
  Route: inline. Status: done (uv sync exit 0, pytest 10/10, ruff "All checks passed!";
  one ruff IS2-style implicit-concat error in cli.py fixed with explicit parens).
  Commit: b89d054 (fix included).
- T7 (S10) — Docs: AGENTS.md + README quick start append. Route: inline.
  Status: done (uncommitted — user decides commit/push).
- T8 — ODD close: work-unit commits on feature branch, engram mirror, session report.
  Route: inline. Status: done (commits 8dcbf78 + b89d054; engram mirror id 67 under
  topic odd/block1-core-pipeline/tasks; architecture context id 68; session summary saved).

## Log

- L1 (2026-12-08): User's original request (verbatim): the full Bloque 1 specification
  lives in `Bloque1-prompt.txt` at the repo root. Scope: Bloque 1 only (uv setup,
  .gitignore, AGENTS.md, Pydantic schemas, Director vs local OpenAI-compatible API,
  Typer+Rich CLI, pytest); ComfyUI/TTS/FFmpeg clients (Bloque 2/3) explicitly NOT in
  scope. User added: "Preguntame si tienes alguna sugerencia" and "agrega a engram lo
  pertinente de este primer bloque para tenero en contexto mas facilmente en tipo de
  desarrollo ODD".
- L2 (2026-12-08): Session resumed with "Terminaste?". Repo verified: only README.md,
  LICENSE (MIT), Bloque1-prompt.txt and .atl/ existed — nothing of Bloque 1 was
  implemented. Feature doc created; implementation proceeding inline (ODD, no writer
  trigger: single cohesive unit).
- L3 (2026-12-08): On the next resume ("ahora si terminaste?") the directories
  projects/, workflows/, tests/, odd/ and this feature doc were found missing again
  (environment reset between turns). pyproject.toml, .python-version, .gitignore,
  .env.example and src/studio/__init__.py had persisted and were verified on disk.
  Directories and feature doc recreated; uv sync + test-first implementation continued.
- L4 (2026-12-08): Implementation COMPLETE and verified. Evidence: uv sync exit 0
  (CPython 3.12.16 provisioned; pydantic 2.14.4, openai 3.66.0 with chat.completions
  verified via live introspection, typer 0.29.3, rich 15.0.0, pytest 9.2.0, ruff 0.17.6);
  RED observed first (ModuleNotFoundError studio.director, exit 2) then GREEN 10/10;
  ruff clean after fixing one implicit-concatenation finding in cli.py; CLI smoke test
  OK (new/validate/inspect registered). Work-unit commits on feat/block1-core-pipeline:
  8dcbf78 (scaffolding+contracts), b89d054 (director+CLI+tests). AGENTS.md written,
  README quick start appended (both uncommitted). RDD mode: on (default); native assess
  fail-closed on untracked declaration — review lifecycle intentionally NOT started
  (no push/PR requested; delivery remains the user's decision).