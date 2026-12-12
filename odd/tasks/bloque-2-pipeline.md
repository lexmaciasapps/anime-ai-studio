# Block 2 — Generation pipeline: Qwen4 thinking params, refs, VRAM handshake, casting, keyframes, I2V clips

Objective: deliver Bloque 2 of anime-ai-studio: official Qwen4-35B-A3B sampling parameters for the
Director (thinking / no-think), automatic anime reference fetching (AniList -> Jikan fallback) into
`00_refs/`, Strata<->ComfyUI VRAM handshake, universal live-action casting via Qwen-Image-Edit,
multi-character keyframes (up to 3 reference images), Wan 2.2 I2V clips, new CLI commands
(`refs`, `cast`, `render`, `--no-think`), mocked unit tests — 100% green.
Qwen3-TTS, faster-whisper, FFmpeg, TikTok API are OUT of scope (Bloque 3/4).
Branch: feat/bloque-2-pipeline | Delivery: single-pr (local work-unit commits; push/PR = user decision) | Test runner: `uv run pytest`

## Specs

- S1 — Dependencies: add to `pyproject.toml`: `httpx>=0.27.0`, `websockets>=13.0`,
  `pillow>=10.4.0`. Do NOT add `torch` (ComfyUI runs in its own environment).
- S2 — Official Qwen4 parameters: `LLM_THINKING: bool = True` in `config.py` + `.env.example`.
  Director sampling table (verbatim from user):
  - thinking=True (default for `studio new`): `temperature=1.0`, `top_p=0.95`,
    `presence_penalty=0.0`, `extra_body={"top_k": 20}`.
  - thinking=False (`--no-think` flag, and automatically on JSON correction retries):
    `temperature=0.7`, `top_p=0.80`, `presence_penalty=1.5`,
    `extra_body={"top_k": 20, "reasoning_effort": "none"}`.
  `director.py` accepts `thinking: bool = True` and sends those exact parameters to Strata.
- S3 — Backward-compatible schemas + prompts: `ProjectManifest.characters: list[str] = []`
  (e.g. `["Ryomen Sukuna", "Satoru Gojo"]`); `Scene.character_refs: list[str] = []`
  (max_length=3, normalized lowercase/underscore slugs) and `Scene.seed: int | None = None`.
  Bloque 1 manifests (no characters/character_refs/seed) must keep loading 100%.
  `prompts.py`: Qwen4 fills `characters` + per-scene `character_refs`; when refs are non-empty,
  `image_prompt` describes the live-action scene referencing `picture 1`/`picture 2`/`picture 3`
  in character_refs order, faithfully preserving features, clothing and skin of the references;
  when `[]`, a pure photorealistic environment/scenery shot for Z-Image-Turbo.
- S4 — `src/studio/vram.py`: `unload_strata()` POSTs `{llm_base_url}/unload`
  (e.g. base ending in `/v1` -> `http://127.0.0.1:8080/v1/unload`) with headers
  `Authorization: Bearer {llm_api_key}` and `Content-Type: application/json`, body `{}`;
  if Strata does not answer or is off, catch the connection error cleanly, return `False`
  with a warning, never break the flow. `free_comfyui()` POSTs `{comfyui_url}/free` with
  `{"unload_models": True, "free_memory": True}`. `check_comfyui_health()` GETs
  `{comfyui_url}/system_stats`; on failure raises a clear `RuntimeError` saying ComfyUI is
  not running at `settings.comfyui_url`.
- S5 — `src/studio/refs.py`: creates `projects/<project_id>/00_refs/`;
  `slugify_name(name: str) -> str` (e.g. `"Ryomen Sukuna"` -> `"ryomen_sukuna"`); for each
  `manifest.characters`: if `00_refs/<slug>.jpg` or `.png` already exists, NEVER overwrite
  (respects manually placed images); otherwise fetch a clean portrait image using first
  AniList GraphQL (`https://graphql.anilist.co`, `Character(search: $name)` asking
  `image { large }`) and as fallback Jikan API v4 (`https://api.jikan.moe/v4/characters?q=...`),
  download to `00_refs/<slug>.jpg` and verify with Pillow (`Image.verify()`) that it is not
  corrupt.
- S6 — `src/studio/comfy.py`: httpx REST (`/upload/image`, `/prompt`, `/history/{prompt_id}`,
  `/view`) + websockets for real-time progress (`ws://{host}:{port}/ws?clientId={client_id}`,
  fallback to `/history/{prompt_id}` polling if the WebSocket closes early). Never mute the
  on-disk `workflows/*.json` dicts; `copy.deepcopy` in memory. PASO 0 node map (verified
  against the real exports in `workflows/`):
  - `qwen_edit_api.json`: LoadImage `"41"` (input `image`) -> FluxKontextImageScale `"170:160"`
    -> TextEncodeQwenImageEditPlus `"170:151"` (positive; inputs `prompt`, `clip`, `vae`,
    `image1`) and `"170:149"` (negative; `prompt` empty) -> FluxKontextMultiReferenceLatentMethod
    `"170:148"`/`"170:147"` -> KSampler `"170:169"` (`seed`; `positive`/`negative`; latent via
    VAEEncode `"170:156"`) -> VAEDecode `"170:158"` -> SaveImageAdvanced `"195"`. The export
    has NO `image2`/`image3` keys: they must be added dynamically.
  - `wan22_i2v_api.json`: LoadImage `"97"` -> WanImageToVideo `"129:98"` (`width` 576,
    `height` 1024, `length` <- ComfyMathExpression `"129:163"` <- PrimitiveFloat Duration
    `"129:161"` and FPS `"129:162"`=16); CLIPTextEncode positive `"129:93"` / negative
    `"129:89"` (Chinese default, untouched); KSamplerAdvanced `"129:86"` (`noise_seed`,
    add_noise=enable) + `"129:85"`; CreateVideo `"129:94"` -> SaveVideo `"108"`.
  - `z_image_turbo_api.json`: CLIPTextEncode `"67"` positive / `"71"` negative -> KSampler
    `"70"` (`seed`) <- EmptySD3LatentImage `"68"` (720x1280, batch 1) -> VAEDecode `"65"` ->
    SaveImage `"9"`.
  Universal Casting Prompt (verbatim, positive node; negative left `""`; must NOT contain the
  word "glasses" — verified):
  > Convert the 2D anime illustration in picture 1 into an ultra-photorealistic live-action film
  > photograph. Strictly preserve every exact detail from picture 1 without altering or inventing
  > anything: keep the exact hairstyle and hair color, exact eye color and shape, exact pale fair
  > skin tone, exact facial expression, pose, markings, accessories, and exact clothing and
  > colors. Only replace the 2D flat cel-shaded drawing texture with realistic human skin pores,
  > individual real hair strands, natural fabric weave, and real glass/metal reflections, shot on
  > 85mm cinema lens with crisp neutral lighting.

  Stage A `cast_characters`: for each character find `00_refs/<slug>.(jpg|png)`; if
  `00_refs/<slug>_real.png` is missing (or `force=True`): upload the anime image to ComfyUI
  (`/upload/image`), load `qwen_edit_api.json`, assign the upload to the `LoadImage` feeding
  `image1`, inject the Universal Casting Prompt in the positive node, `negative_prompt=""`;
  download the result via `/view` -> `00_refs/<slug>_real.png`.
  Stage B `render_images`: process only scenes with `image_status` in ("pending","needs_redo")
  (or the `--scene N` one). With 1-3 `character_refs`: `qwen_edit_api.json`; upload each
  `00_refs/<slug>_real.png` (fallback to the anime file when `_real` is missing); first
  character -> the `LoadImage` connected to `image1`; for 2-3 characters clone a new `LoadImage`
  node per extra character (new unique IDs) and wire `[new_id, 0]` into `image2`/`image3` of
  ALL TextEncodeQwenImageEditPlus nodes (positive AND negative); inject `scene.image_prompt` in
  the positive prompt, `negative_prompt`, and `seed` (generate an integer when `scene.seed is
  None` and store it in `scene.seed`). With `[]`: `z_image_turbo_api.json`; inject
  `scene.image_prompt`, `scene.negative_prompt`, `width=720`, `height=1280` into
  EmptySD3LatentImage and `seed`. Save `projects/<id>/01_images/scene_0X.png`, update
  `scene.image_path` + `scene.image_status="rendered"`, persist `manifest.json` immediately
  after each scene.
  Stage C `render_clips`: process only scenes with `clip_status` in ("pending","needs_redo")
  (or `--scene N`) that already have an existing `image_path` on disk; upload `image_path` into
  the `LoadImage` of `wan22_i2v_api.json`; patch positive prompt (`scene.motion_prompt`),
  `width` (default 576), `height` (default 1024), `duration` (`scene.duration_sec`), and
  `noise_seed`/`seed`; download the generated `.mp4` from SaveVideo via `/view` ->
  `projects/<id>/02_clips/scene_0X.mp4`, update `scene.clip_path` +
  `scene.clip_status="rendered"`, persist `manifest.json` immediately after each clip.
- S7 — `cli.py`: `--no-think` on `studio new`; `studio refs <project_dir>`;
  `studio cast <project_dir> [--force] [--no-unload]` (health check -> unload_strata ->
  generate `*_real.png` -> free_comfyui); `studio render <project_dir> [--stage
  all|images|clips] [--scene N] [--force] [--no-unload] [--width 576] [--height 1024]`
  (health check -> unload_strata unless `--no-unload` -> download missing refs -> run cast when
  `*_real.png` missing -> images and/or clips -> free_comfyui; `--scene N` processes that scene
  even if already `rendered`; clean rich progress).
- S8 — `AGENTS.md`: document Bloque 2 commands (`refs`, `cast`, `render`), the
  Casting -> Keyframes -> Human Review -> Clips flow, and how to regenerate a single scene via
  `--scene N` or setting `*_status` to `"needs_redo"`.
- S9 — `tests/test_block2.py` (httpx mocks, no GPU, no real network): Bloque 1 manifest
  backward compatibility; director thinking=True sends `temperature=1.0, top_p=0.95,
  presence_penalty=0.0, extra_body={"top_k": 20}` and thinking=False sends `temperature=0.7,
  top_p=0.80, presence_penalty=1.5`; vram tests with `httpx.MockTransport` (unload_strata,
  silent failure when Strata is off, free_comfyui, check_comfyui_health); refs tests
  (slugify_name, existing file respected, mocked AniList/Jikan downloads); dynamic patching of
  the 3 REAL workflows (qwen_edit with 1 and 2 characters cloning LoadImage and injecting
  image2 into positive and negative; z_image_turbo 720x1280; wan22 duration/width/height/
  motion_prompt); incremental render tests (approved/rendered scenes skipped, needs_redo or
  --scene N processed).
- S10 — Final verification 100% green: `uv sync`, `uv run pytest -v`, `uv run ruff check .` —
  fix every error/warning until all pass.

Assumptions (documented design decisions, not user requirements):
- The official sampling table is authoritative for temperature/top_p/presence_penalty/top_k;
  `llm_temperature` stays in Settings for backward compatibility (existing `.env` keeps loading).
- CLI `--width`/`--height` override the I2V clip resolution; keyframes stay 720x1280 per S6.
- Casting reuses the workflow default seed (unspecified); keyframes/clips generate+persist
  `scene.seed` when it is None.
- Node discovery in comfy.py is class_type-based with KSampler-link tracing (no hardcoded
  subgraph IDs), so re-exports with different node IDs keep working; the S6 map is the
  verification reference.

## Tasks

- T1 (S1) — Dependencies: httpx/websockets/pillow in pyproject.toml + uv sync.
  Route: inline. Status: done (httpx 0.29.0, websockets 17.4, pillow 13.0.0; sync green).
- T2 (S2) — Qwen4 thinking: config.py (`llm_thinking`), .env.example, director.py
  (`thinking` param + sampling table; correction retries force thinking=False).
  Route: inline. Status: done (commit 0862488; tests green).
- T3 (S3) — schemas.py (characters, character_refs max 3 + normalization, seed) + prompts.py
  (character casting rules, picture N references). Route: inline. Status: done
  (commit 0862488; Bloque-1 backward-compat test green).
- T4 (S4) — vram.py. Route: inline. Status: done (commit dd058c6; 6 vram tests green).
- T5 (S5) — refs.py. Route: inline. Status: done (commit dd058c6; 5 refs tests green).
- T6 (S6) — comfy.py (upload/prompt/history/view + WS with polling fallback; dynamic patching;
  cast_characters/render_images/render_clips; manifest persisted after each asset).
  Route: inline. Status: done (commit dd058c6; patching + end-to-end mock tests green).
- T7 (S7) — cli.py (--no-think, refs, cast, render). Route: inline. Status: done
  (commit dd058c6; `studio --help` / `studio render --help` verified).
- T8 (S8) — AGENTS.md Bloque 2 section. Route: inline. Status: done (commit dd058c6).
- T9 (S9) — tests/test_block2.py written FIRST as the executable spec (RED observed), then
  modules implemented until GREEN. Route: inline. Status: done (40 tests in commit dd058c6;
  full suite 50/50 green).
- T10 — Verification (uv sync / pytest / ruff 100% green), work-unit commits on
  feat/bloque-2-pipeline, engram mirror, session report. Route: inline. Status: done
  (gates green 2026-12-11; commits 0862488 + dd058c6; RDD assess: medium/under_budget,
  review not due).

## Log

- L1 (2026-12-11): User's original request (verbatim): the full Bloque 2 specification lives in
  `bloque2-promtp.txt` at the repo root (88 lines: mandatory PASO 0 inspection of the 8 existing
  files + the 3 real workflow JSONs; strict scope items 1-9; final verification `uv sync` +
  `uv run pytest -v` + `uv run ruff check .` until 100% green; "No implementes todavía
  Qwen3-TTS, faster-whisper, FFmpeg ni TikTok API (eso pertenece al Bloque 3 y 4)").
- L2 (2026-12-11): "Ya terminaste? no pares hasta terminar todo el bloque y la verificacion" —
  continue without stopping until the whole block and verification are complete. PASO 0 done:
  8 files + 3 workflows read; node map recorded in S6. Implementation proceeds inline
  (ODD, no writer trigger: single cohesive unit).
- L3 (2026-12-11): Bloque 2 COMPLETE. All gates green: `uv sync` OK, `uv run pytest -v` 50/50
  passed (40 new Block-2 tests + 10 Bloque-1), `uv run ruff check .` clean. Work-unit commits
  on feat/bloque-2-pipeline: 0862488 (contract layer: thinking params + characters schema) and
  dd058c6 (pipeline layer: vram/refs/comfy/cli/tests/workflows/docs). Untracked leftovers kept
  local on purpose: bloque2-promtp.txt (user spec note) and projects/sukuna_rainy_shibuya_1989/
  (user's test episode). RDD assess on the committed range (base 02b620b): risk=medium,
  review_due=false (under_budget) — no native review required; boundary stays pending until a
  high-risk commit or an explicit user request. Push/PR remain the user's decision.