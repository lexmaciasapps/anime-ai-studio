# Bloque 4 — Buzzy AI look/sound, CPU HQ encode, Bloque 3 follow-ups, official TikTok draft upload

Objective: finish anime-ai-studio with Buzzy-AI-style viral pacing and sound design (fast scene rhythm, cut SFX,
better-placed subtitles), CPU-first maximum-sharpness H.264 for the Ryzen 9950X3D, the two Bloque 3 follow-up
fixes (orphan subtitle blocks, unguarded ratio division) plus the MCP VRAM-leak fix, and an official TikTok
Content Posting API v2 integration that uploads drafts to the user's inbox (publishing stays a human decision).
Branch: feat/block4-buzzy-tiktok | Delivery: ask-on-risk (local work-unit commits; push/PR = user decision) |
Test runner: `uv run pytest` (+ `uv run ruff check .`)

## Specs

- S1 — `src/studio/schemas.py` Buzzy floor: in `Scene`, `duration_sec` minimum moves from `1.5` to `1.2`
  (verbatim: "ajusta el mínimo de `duration_sec` de `1.5` a `1.2` segundos (manteniendo máximo `6.0`s, y
  manteniendo total `15.0`–`95.0`s para retrocompatibilidad con proyectos anteriores)").
- S2 — `src/studio/prompts.py` Buzzy rhythm in `DIRECTOR_SYSTEM_PROMPT` (verbatim targets):
  - "Para un video de 25–30 segundos, genera **entre 10 y 14 escenas dinámicas** de **`1.5` a `2.8` segundos**
    cada una (en vez de 6–7 escenas largas)."
  - "`narration_text` debe ser corto y punzante (**máximo 7 a 10 palabras por escena** que tenga voz, dejando
    1–2 escenas clave de puro impacto visual/SFX sin voz)."
  - "PROHIBICIÓN DE LABIOS EN VOZ EN OFF: en `motion_prompt`, indica explícitamente
    `"mouth closed, no talking, subtle natural breathing and eye movement only"` cuando la escena tiene
    narrador en off."
- S3 — `src/studio/subtitles.py` Buzzy finish + follow-up `R3-block-words-can-emit-single-word-blocks`:
  - Hook: `MarginV=210`, `Fontsize=64`, clean background/border (no shadow).
  - Captions: `Fontsize=76`, bold with thick border (MAYÚSCULAS o negrita — chosen: bold, keeps word text).
  - Orphan tail: a trailing single-word block is merged into the previous block when it fits
    (`len(prev) < MAX_BLOCK_WORDS`), otherwise the tail is rebalanced (4+1 -> 3+2); never emit a lonely
    1-word block when it can be grouped.
- S4 — `src/studio/assemble.py` follow-up `R3-unguarded-ratio-division`: validate `clip_dur > 0.05` and raise
  a clear `RuntimeError` for corrupt/zero-length clips (verbatim: "valida que `clip_dur > 0.05` (lanza
  `RuntimeError` claro si un clip viene corrupto o de duración 0)").
- S5 — `src/studio/assemble.py` transitions + SFX, with 100% exact `.ass` sync. Chosen option (verbatim
  rationale): "agrega un breve micro-flash/whoosh en los cortes sin alterar la duración total para mantener
  sincronía matemática perfecta con `captions.ass`" — clean hard cuts (NO `xfade` overlap, which would shift
  every later subtitle by 0.15 s per cut), a subtle whoosh starting `CUT_WHOOSH_LEAD` before every scene
  boundary, and a sub-bass impact on scenes marked impact/climax (keyword in `sfx_cue`/`motion_prompt`) or
  without narration. `assets/sfx/whoosh.*` / `assets/sfx/impact.*` (.wav/.mp3) override the generated SFX.
  SFX are mixed before `loudnorm=I=-14:TP=-1.5:LRA=11` so everything stays under -14 LUFS.
- S6 — `src/studio/assemble.py` CPU quality: default encode `libx264 -preset slow -crf 16 -pix_fmt yuv420p`
  (Ryzen 9950X3D, verbatim: "`libx264 -preset slow -crf 16 -pix_fmt yuv420p`"); `--fast-nvenc` flag on
  `render_final` / `studio assemble` / `studio build` selects `h264_nvenc` (with libx264 fallback).
- S7 — Config/secrets: `config.py` + `.env.example` get `TIKTOK_CLIENT_KEY: str = ""`,
  `TIKTOK_CLIENT_SECRET: str = ""`, `TIKTOK_REDIRECT_URI: str = "http://127.0.0.1:8765/callback"`,
  `TIKTOK_TOKEN_FILE: Path = Path(".tiktok_token.json")`; `.gitignore` includes `.tiktok_token.json`
  (verbatim: "Asegúrate de que `.gitignore` incluya `.tiktok_token.json` para jamás subir tokens a GitHub").
- S8 — `src/studio/tiktok.py` (httpx only, injectable client for tests): TikTok Content Posting API v2 draft
  mode — `build_auth_url()` + `authenticate_tiktok()` (local HTTP callback on the redirect URI, scope
  `video.upload`, code exchange `grant_type=authorization_code` at `POST https://open.tiktokapis.com/v2/oauth/token/`,
  token persisted to `settings.tiktok_token_file`), `refresh_access_token_if_needed()`
  (`grant_type=refresh_token` when expired), `upload_draft(project_dir, video_path=None)`: resolve
  `05_output/draft.mp4` or `manifest.final_video_path`; chunk plan (single chunk <= 64 MB, else 10 MB chunks);
  `POST .../v2/post/publish/inbox/video/init/` with `{"source_info": {"source": "FILE_UPLOAD", "video_size": ...,
  "chunk_size": ..., "total_chunk_count": ...}}`; PUT chunks to `upload_url` with `Content-Range` +
  `Content-Type: video/mp4`; poll `POST .../v2/post/publish/status/fetch/` until `SEND_TO_USER_INBOX` (or a
  clear timeout); return `publish_id`, `status`, and paste-ready text (`title`, `caption`, `hashtags`,
  `cta_comment_question`, AIGC-switch reminder). API/HTTP errors raise typed `TikTokAPIError`/`TikTokAuthError`.
- S9 — `src/studio/mcp_server.py`: `render_episode` wrapped so `free_comfyui(settings=settings)` runs in
  `finally` even when rendering throws (verbatim: "envuelve la ejecución de `render_episode` en un bloque
  `try ... finally: free_comfyui(settings=settings)`"); new `upload_draft` tool validating the project and the
  optional video path inside `projects/`.
- S10 — `src/studio/cli.py` + `AGENTS.md`: `studio auth-tiktok` (OAuth2 browser flow, local token),
  `studio upload <project_dir> [--video PATH]` (rich output: title, caption, hashtags, CTA, AIGC reminder),
  `--fast-nvenc` on `assemble`/`build`; AGENTS.md documents Bloque 4 (commands, config, security: official API
  drafts only, publishing remains manual, tokens never committed).
- S11 — `tests/test_block4.py` (mocks: `httpx.MockTransport`, `subprocess`, webbrowser/server): Scene 1.2 s
  accepted / below rejected; prompt pins 10–14 scenes, 1.5–2.8 s, 7–10 words, the exact
  "mouth closed, no talking, subtle natural breathing and eye movement only" string; Hook MarginV=210/size 64,
  Captions size 76 bold; orphan grouping (merge + rebalance); zero-duration clip rejected; SFX/transition
  presence without breaking duration sync with `subtitles.py`; libx264 HQ default vs `--fast-nvenc`; MCP
  `finally` free + `upload_draft` registered; TikTok OAuth URL scope, refresh of expired token, full
  init -> PUT chunks -> status/fetch sequence and API error handling. Full suite green + ruff clean.
  `tests/test_block3.py` assertions that Bloque 4 intentionally changes (hook MarginV 360->210, NVENC-first
  default, nvenc fallback) are updated in the same commits.

- S12 (follow-up increment) — TikTok Web mode OAuth: `tiktok_use_pkce: bool = False`
  (`TIKTOK_USE_PKCE`) in config + `.env.example`; helper
  `extract_code_from_redirect(redirect_input: str, expected_state: str | None = None) -> str`
  accepting the full browser URL (e.g.
  `https://github.com/lexmaciasapps/anime-ai-studio?code=abc&state=xyz`), a bare query
  string or a bare code, verifying `state` when present, raising on `error=` or state
  mismatch; optional PKCE (hex SHA-256 `hashlib.sha256(...).hexdigest()` challenge,
  default `False` for the Web platform); `authenticate_tiktok()` branches on the redirect
  URI scheme — `127.0.0.1`/`localhost` keeps the local callback server, `https://` opens
  the browser, prints the URL and uses a `prompt_redirect_fn` callback (CLI passes
  `typer.prompt`) so the user pastes the final redirect URL; code extracted with
  `extract_code_from_redirect(...)` and exchanged normally at `POST /v2/oauth/token/`,
  saving `.tiktok_token.json`. Tests: extract helper (full URL, bare code/query, state
  mismatch, TikTok error, missing code), https manual mode without an HTTP server
  (tokens stored 0600, no verifier by default), PKCE on (challenge == hex SHA-256 of the
  verifier sent in the exchange), state mismatch via prompt, https without prompt_fn.

- S13 (follow-up increment) — Real TikTok v2 OAuth response shapes (verified against the
  live API): `POST /v2/oauth/token/` returns the token JSON flat at the root
  (`{"access_token": ..., "refresh_token": ..., "expires_in": ..., "open_id": ...}`), NOT
  wrapped in `"data"`; OAuth2 v2 errors are flat too
  (`{"error": "invalid_grant", "error_description": "..."}` with `error` as a string).
  `_token_payload_to_record` accepts both shapes
  (`data = payload["data"] if isinstance(payload.get("data"), dict) else payload`);
  `_decode` raises `TikTokAPIError(code=<error>)` with `error_description or error` when
  `error` is a string (even on HTTP 200), so real TikTok errors are never hidden.
  Tests: flat+wrapped `_token_payload_to_record`, end-to-end flat token through
  `authenticate_tiktok` (stored 0600, `refresh_expires_at` kept), flat error on 400 and
  on 200, flat error end-to-end not hidden.

- S14 (follow-up increment) — Real TikTok init success shape (verified against the live
  API during `studio upload`): a successful `inbox/video/init` answers
  `{"error": {"code": "ok", "message": "OK"}}`, not `"error": null`. `_decode` must treat
  `"ok"` and `"success"` (case-insensitive) as legitimate success codes:
  - `isinstance(error, str)`: error only if `error and error.lower() not in ("ok", "success")`.
  - `isinstance(error, dict)`: error only if `response.status_code >= 400` or
    `str(error.get("code") or "").lower() not in ("", "none", "ok", "success")`.
  Previously `[ok]` was rejected (only `None`/`""`/`"success"` passed), so every real
  upload died with `TikTok API error [ok]: OK` right after a successful init. Tests:
  single-chunk upload flow now simulates the real init shape end-to-end; `_decode`
  unit tests for dict/flat ok+success codes in mixed case, HTTP >= 400 still raising
  despite an "ok" code, and real errors (S13) still raising.

- S15 (follow-up increment) — Copy-paste-ready description block: `upload_draft()` gains a
  `"description_block"` key combining in plain text with line breaks
  `f"{manifest.hook_text_overlay}\n\n{manifest.caption}\n\n{manifest.cta_comment_question}\n\n{' '.join(manifest.hashtags)}"`.
  The `studio upload` command prints that block in plain text (no borders, no table
  characters) under a `--- Copy & paste description ---` line after the summary table, so
  the user can copy it in one click into the TikTok upload form.

- S16 (follow-up increment) — Natural-language re-cast intent (mtime auto-refresh): when
  the user says "cambié la foto", "sustituí la referencia", "re-castea", "vuelve a generar
  el actor" or "rehacer", the live-action portrait must refresh without the user recalling
  the technical `--force` flag. `cast_characters` now auto-detects a stale portrait:
  `stale = real_path.is_file() and anime_path is not None and
  anime_path.stat().st_mtime > real_path.stat().st_mtime`; casting runs when
  `force or not real_path.is_file() or stale`. AGENTS.md documents the natural-language
  trigger. Test: a reference newer than the portrait re-casts with `force=False`.

## Tasks

- T1 — S1+S2: schemas floor 1.2 s + Buzzy pacing prompt. Route: inline. Status: done. Commit: ff18ba0.
  Risk: none (constraint loosened only; old manifests stay valid; prompt strings additive).
- T2 — S3: subtitles styles + orphan absorption. Route: inline. Status: done. Commit: 47c3562.
  Risk: none (visual style + pure grouping function, fully unit-tested).
- T3 — S4+S5+S6: clip guard, cut SFX with exact sync, x264 HQ default + fast_nvenc. Route: inline.
  Status: done. Commit: fea4244. Risk: none (shared assembly path, but covered by focused + real-ffmpeg tests).
- T4 — S7+S8: TikTok config/secrets + `tiktok.py`. Route: inline. Status: done. Commit: 2bd4dd6.
  Risk: item 2 (OAuth credentials + token file handling). Verification trigger fired -> independent audit at
  feature end; DEVIATION: user explicitly forbade subagents ("NO delegues a subagentes"), so the audit runs
  inline with fresh eyes (typed errors, token file chmod 0600 + gitignored, no token in logs/outputs).
- T5 — S9: MCP `finally` fix + `upload_draft` tool. Route: inline. Status: done. Commit: 18c2aea.
  Risk: none (error-path hardening + additive tool).
- T6 — S10: CLI commands + AGENTS.md. Route: inline. Status: done. Commit: 7fff9c2. Risk: none (additive).
- T7 — S11: `tests/test_block4.py` + test_block3 updates + full green (pytest + ruff). Route: inline.
  Status: done. Commit: (this commit). Risk: none.

- T8 — S12: TikTok Web mode (https redirect + paste flow + optional PKCE). Route: inline
  (user forbade subagents/parallel reviews). Status: done. Commit: 393b5e1.
  Risk: item 2 (OAuth flow). Verification: inline fresh-eyes audit + 10 new tests;
  localhost flow unchanged (existing S8 auth tests still green).

- T9 — S13: flat TikTok v2 OAuth token/error parsing. Route: inline (user forbade
  subagents). Status: done. Commit: c74beb6.
  Risk: item 2 (OAuth token handling) — behavior fix for the real API; wrapped shape and
  dict-error paths unchanged (existing S8/S10/S12 tests stay green).

- T10 — S14: `_decode` accepts real "ok"/"success" codes. Route: inline (user forbade
  subagents). Status: done. Commit: 2b316ba.
  Risk: item 2 (upload/error handling) — success-set widening only; real error codes,
  flat OAuth errors (S13) and HTTP >= 400 failures keep raising (regression tests).

- T11 — S15: `description_block` in upload_draft + plain-text CLI print. Route: inline
  (user forbade subagents). Status: done. Commit: 0eeabdc.
  Risk: none — purely additive (new dict key + extra console prints); existing keys,
  MCP upload_draft tool and upload flows untouched.

- T12 — S16: mtime auto-refresh in `cast_characters` + AGENTS.md natural-language rule.
  Route: inline (user forbade subagents). Status: done. Commit: (this commit).
  Risk: none — additive skip-condition widening; the existing skip/cast/failed paths and
  the Bloque 2 casting tests stay green (a fresh portrait is still skipped).

## Log

- L1 (2026-12-13) — original request (verbatim):

"Haz todo este trabajo tú mismo inline como agente principal (NO delegues a subagentes ni lances revisiones
paralelas).

Vamos a construir el Bloque 4 (final) de `anime-ai-studio`: acabado visual/sonoro estilo Buzzy AI (ritmo rápido
de más escenas, transiciones, SFX de corte, subtítulos mejor posicionados), aprovechamiento del CPU Ryzen
9950X3D para máxima nitidez H.264, corrección de los follow-ups del Bloque 3, e integración oficial con la API
de TikTok (modo Borrador `video.upload`).

PASO 0 OBLIGATORIO (INSPECCIÓN ANTES DE PROGRAMAR):
Lee `AGENTS.md`, `pyproject.toml`, `.env.example`, `src/studio/config.py`, `src/studio/schemas.py`,
`src/studio/prompts.py`, `src/studio/director.py`, `src/studio/subtitles.py`, `src/studio/assemble.py`,
`src/studio/mcp_server.py`, `src/studio/cli.py` y `tests/test_block3.py`. (NO leas `.env`).

ALCANCE ESTRICTO DEL BLOQUE 4:

1. Ritmo Buzzy AI en `src/studio/schemas.py` y `src/studio/prompts.py`:
- En `Scene` (`schemas.py`): ajusta el mínimo de `duration_sec` de `1.5` a `1.2` segundos (manteniendo máximo
  `6.0`s, y manteniendo total `15.0`–`95.0`s para retrocompatibilidad con proyectos anteriores).
- En `prompts.py`:
  - Actualiza `DIRECTOR_SYSTEM_PROMPT` para lograr ritmo viral rápido tipo Buzzy AI:
    - Para un video de 25–30 segundos, genera **entre 10 y 14 escenas dinámicas** de **`1.5` a `2.8` segundos**
      cada una (en vez de 6–7 escenas largas).
    - `narration_text` debe ser corto y punzante (**máximo 7 a 10 palabras por escena** que tenga voz, dejando
      1–2 escenas clave de puro impacto visual/SFX sin voz) para que la locución quepa dentro de los 2–3s del
      clip sin tener que ralentizar/estirar el video.
    - PROHIBICIÓN DE LABIOS EN VOZ EN OFF: en `motion_prompt`, indica explícitamente `"mouth closed, no
      talking, subtle natural breathing and eye movement only"` cuando la escena tiene narrador en off, para
      que los personajes no abran la boca ni sonrían raro al final del clip.

2. Acabado Buzzy AI + CPU Ryzen 9950X3D + Follow-ups en `subtitles.py`, `assemble.py` y `mcp_server.py`:
- En `src/studio/subtitles.py`:
  - Sube el texto `Hook` superior a `MarginV=210` (con `Fontsize=64` y fondo/borde limpio) para que quede
    encima del rostro/pelo del personaje sin taparle la cabeza.
  - Aumenta el impacto de `Captions` (`Fontsize=76`, texto en MAYÚSCULAS o negrita con borde grueso) y corrige
    el follow-up `R3-block-words-can-emit-single-word-blocks`: si al final queda una sola palabra huérfana y el
    bloque previo tiene `< MAX_BLOCK_WORDS` (o fusionando si es un bloque corto cercano), evita emitir bloques
    sueltos de 1 sola palabra cuando sea posible agruparla con el bloque anterior sin superar
    `MAX_BLOCK_WORDS` (o ajustando el reparto de la cola).
- En `src/studio/assemble.py`:
  - Corrige el follow-up `R3-unguarded-ratio-division`: valida que `clip_dur > 0.05` (lanza `RuntimeError`
    claro si un clip viene corrupto o de duración 0).
  - Transiciones fluidas estilo Buzzy AI: entre clips consecutivos usa `xfade=transition=fade:duration=0.15`
    (o `fadeblack`/`wipeleft` configurables, ajustando correctamente los offsets acumulados de video y
    `acrossfade` o audio alineado al nuevo total, o cortes limpios sin desfasar subtítulos — IMPORTANTE:
    `subtitles.py` y `assemble.py` DEBEN compartir exactamente la misma fórmula de offset/duración
    considerando los `0.15s` de traslape si usas `xfade`, o bien agrega un breve micro-flash/whoosh en los
    cortes sin alterar la duración total para mantener sincronía matemática perfecta con `captions.ass`).
    Elige la opción que garantice **sincronía 100% exacta** entre subtítulos `.ass` y clips.
  - SFX automáticos en cada corte: genera con FFmpeg (o lee de `assets/sfx/` si existen archivos `.wav`/`.mp3`)
    un sutil `whoosh` de transición justo en cada cambio de escena y un golpe grave (`sub-bass impact`) en
    escenas marcadas con impacto/clímax o sin narración, mezclados limpiamente por debajo del `-14 LUFS`.
  - Calidad CPU Ryzen 9950X3D (`--hq` / default): agrega soporte para codificar por defecto con
    **`libx264 -preset slow -crf 16 -pix_fmt yuv420p`** (que aprovecha tus 16 núcleos/32 hilos en pocos
    segundos dando máxima nitidez contra la compresión de TikTok), y deja una bandera `--fast-nvenc` en
    `render_final` / `studio assemble` por si se prefiere `h264_nvenc`.
- En `src/studio/mcp_server.py`:
  - Corrige el follow-up de Bloque 3: envuelve la ejecución de `render_episode` en un bloque
    `try ... finally: free_comfyui(settings=settings)` para liberar siempre la VRAM incluso si falla a mitad
    del render.

3. Subida Oficial a Borradores de TikTok (`src/studio/tiktok.py`):
- Lee configuraciones desde `config.py` / `.env.example`:
  - `TIKTOK_CLIENT_KEY: str = ""`
  - `TIKTOK_CLIENT_SECRET: str = ""`
  - `TIKTOK_REDIRECT_URI: str = "http://127.0.0.1:8765/callback"`
  - `TIKTOK_TOKEN_FILE: Path = Path(".tiktok_token.json")`
- Asegúrate de que `.gitignore` incluya `.tiktok_token.json` para jamás subir tokens a GitHub.
- Implementa en `src/studio/tiktok.py` usando `httpx` (sin dependencias pesadas extra) la **TikTok Content
  Posting API v2 (Modo Borrador / `video.upload`)**:
  - `build_auth_url()` y flujo OAuth2 local (`authenticate_tiktok()`): abre servidor HTTP temporal en
    `127.0.0.1:8765/callback`, genera URL `https://www.tiktok.com/v2/auth/authorize/` con scope `video.upload`,
    espera el `code` tras autorizar en navegador, intercambia en `POST
    https://open.tiktokapis.com/v2/oauth/token/` (`grant_type=authorization_code`) y guarda `access_token` +
    `refresh_token` + expiración en `settings.tiktok_token_file`.
  - `refresh_access_token_if_needed()`: refresca automáticamente con `grant_type=refresh_token` si expiró.
  - `upload_draft(project_dir: Path, video_path: Path | None = None)`:
    1. Toma `05_output/draft.mp4` (o `final_video_path`).
    2. Calcula tamaño en bytes y divide en chunks válidos según la API de TikTok (ej. chunk único si <= 64 MB,
       o chunks de 10 MB si es mayor).
    3. Llama a `POST https://open.tiktokapis.com/v2/post/publish/inbox/video/init/` con
       `{"source_info": {"source": "FILE_UPLOAD", "video_size": ..., "chunk_size": ...,
       "total_chunk_count": ...}}` y header `Authorization: Bearer ...`.
    4. Sube los chunks vía `PUT` al `upload_url` devuelto con `Content-Range` y `Content-Type: video/mp4`.
    5. Consulta estado vía `POST https://open.tiktokapis.com/v2/post/publish/status/fetch/` hasta confirmar
       `SEND_TO_USER_INBOX` / éxito (o timeout claro), y devuelve dict con `publish_id`, `status` y el texto
       listo para pegar en TikTok (`title`, `caption`, `hashtags`, `cta_comment_question`, recordatorio de
       activar `is_aigc`).

4. `src/studio/cli.py`, `src/studio/mcp_server.py` y `AGENTS.md`:
- Agrega en `cli.py`:
  - `studio auth-tiktok`: inicia flujo OAuth2 en navegador y guarda el token local.
  - `studio upload <project_dir> [--video PATH]`: sube el `.mp4` a la bandeja de borradores de TikTok e imprime
    con `rich` el título, caption, hashtags y recordatorio del switch `Contenido generado por IA`.
- En `studio assemble` y `studio build`: agrega flag `--fast-nvenc` (default CPU `libx264` HQ).
- Agrega la herramienta `upload_draft` en `src/studio/mcp_server.py` (validando ruta dentro de `projects/`) y
  actualiza `AGENTS.md` con las instrucciones del Bloque 4.

5. `tests/test_block4.py` y Verificación:
- Pruebas unitarias con `pytest` (mocks de `httpx`, `subprocess` y webbrowser/server):
  - `Scene` permitiendo `1.2s` y `prompts.py` exigiendo ritmo rápido (10–14 escenas, `1.5`–`2.8`s, sin
    movimiento de labios en voz en off).
  - `subtitles.py`: `Hook` en `MarginV=210`, agrupación evitando 1 sola palabra huérfana cuando cabe en bloque
    previo.
  - `assemble.py`: rechazo de clip de duración 0, presencia de pistas SFX/transición sin romper sincronía de
    duración con `subtitles.py`, comando CPU `libx264` por defecto vs `--fast-nvenc`.
  - `mcp_server.py`: `free_comfyui` llamado en bloque `finally` incluso si `render` lanza excepción, y
    herramienta `upload_draft` registrada.
  - `tiktok.py`: generación de URL OAuth2 con scope `video.upload`, refresh de token expirado, secuencia
    completa `inbox/video/init` -> `PUT` chunks -> `status/fetch` con `httpx.MockTransport` y manejo de error
    de API.
- Ejecuta:
  1. `uv sync`
  2. `uv run pytest -v`
  3. `uv run ruff check .`
Corrige todo hasta quedar 100% en verde y deja los commits limpios en `main` (o en rama limpia lista para
fusionar)."

- L2 (2026-12-13) — Decisions:
  - Transition strategy: clean cuts + whoosh/impact SFX chosen over `xfade` because xfade's 0.15 s overlap
    shortens the total and would desync `captions.ass` (offsets = sum of `plan_scenes` effective durations)
    unless subtitles and assembly share a new overlap formula; the user's spec explicitly allows the
    no-duration-change option and demands 100% exact sync.
  - Captions impact via BOLD (not uppercase) to keep the existing karaoke word-text contract intact.
  - SFX generated inline as lavfi sources (no extra ffmpeg processes, no cache files); `assets/sfx/`
    whoosh/impact files override them.
  - Feature doc mirrored to engram topic `odd/bloque-4-buzzy-tiktok/tasks` (capture_prompt=false).

- L3 (2026-12-13) — T7 verification evidence:
  - `tests/test_block4.py`: 42 tests, self-contained fixtures (no test_block3 imports). Coverage: S1 floor
    1.2 ok / 1.1 rejected / ceiling kept; S2 prompt needles (10-14 scenes 1.5-2.8 s, 7-10 words, mouth-closed
    clause); S3 orphan merge + 4+1->3+2 rebalance, no single-word events, Hook `,64,...,-1,...,210` /
    Captions `,76,...,-1` style fields; S4 corrupt (0.01 s) + missing clip -> RuntimeError; S5 whoosh leads
    4820/9820/14820 ms, impacts at 10000/15000 ms, keyword scene +1 impact, custom `assets/sfx` files in cmd
    (generated lavfi gone), no `xfade`, `[ca_mix][ducked][sfxbed]amix=inputs=3`, `atrim=duration=20.000`;
    S6 libx264 slow/crf16/yuv420p default, fast_nvenc opt-in, nvenc-fail fallback to libx264; S7 MCP
    `upload_draft` registered, outside-`projects/` video rejected, `render_episode` frees VRAM + closes client
    on failure (monkeypatched `comfy.render_images` raising); S8 auth URL scope/params, missing-key error,
    chunk plan (<=64 MB single, >64 MB 10 MB), full init -> PUT (Content-Range `bytes 0-199/200`) ->
    status/fetch sequence, poll timeout, API error code, empty video, refresh expired/valid/missing/corrupt,
    real local OAuth server on a freed port (store + 0600, state mismatch, error callback, browser open);
    S9 CLI `auth-tiktok`/`upload` registered, `--fast-nvenc` on assemble/build.
  - Fixture gotcha: `ProjectManifest` requires 3-6 hashtags (fixture uses 3).
  - SFX label counting: each event emits one `[sfxN]` label referenced twice (creation + amix input), so the
    test counts unique labels, not raw regex matches.
  - Full gate: `uv sync` OK; `uv run pytest -v` 147/147 passed; `uv run ruff check .` all checks passed
    (3 fixes: unused `noqa: N802` in tiktok.py `do_GET`, unused var + unused import in test_block4.py).
  - Bloque 4 complete: commits ba4942b (base) -> ff18ba0 -> 47c3562 -> fea4244 -> 2bd4dd6 -> 18c2aea ->
    7fff9c2 -> (T7). Branch `feat/block4-buzzy-tiktok`, merge-ready; push/PR remain a user decision.

- L4 (2026-12-13) — Follow-up increment: TikTok Web mode OAuth (user request, recorded
  from the conversation; verbatim spec preserved in session history):
  - Ask: support TikTok OAuth in Web mode with a real `https://` redirect URL (e.g.
    `https://github.com/lexmaciasapps/anime-ai-studio`) since TikTok Sandbox rejects
    `localhost`/`127.0.0.1`, with optional PKCE and a manual paste-the-redirect-URL flow,
    committed on `main`.
  - Verified via TikTok Login Kit docs: PKCE challenge is `hex(SHA-256(code_verifier))`
    with `code_challenge_method=S256` — TikTok deviates from RFC 7636 base64url, so the
    user's `hashlib.sha256(...).hexdigest()` spec is correct.
  - Implemented: `tiktok_use_pkce` setting; `extract_code_from_redirect()`; PKCE S256 in
    `build_auth_url`/`_exchange_code`; `authenticate_tiktok()` split into `_authorize_local_server`
    (unchanged behavior) and `_authorize_manual` (https branch, `prompt_redirect_fn`);
    CLI `auth-tiktok` passes a `typer.prompt` callback for `https://` URIs; AGENTS.md +
    `.env.example` documented.
  - Test-first: RED observed (`AttributeError: module 'studio.tiktok' has no attribute
    'extract_code_from_redirect'`); two test-side fixes (URL-encoded form parsing via
    `parse_qs`; empty-input error message match).
  - Gate: `uv run pytest -q` 157/157 passed (147 + 10 new S12 tests); `uv run ruff check .`
    all checks passed; `studio auth-tiktok --help` renders the new docstring.
  - Branch state: `main` already contained Bloque 4 (`cfe40f3`); this increment commits
    directly on `main` as requested. Push remains a user decision.

- L5 (2026-12-13) — Follow-up increment: real TikTok v2 OAuth shapes (user report from
  live API testing):
  - Bug 1: `_token_payload_to_record` only understood `{"data": {...}}`; the real v2 token
    endpoint returns flat JSON -> "TikTok token response missing" on every real auth.
  - Bug 2: `_decode` only understood dict errors; a flat string error crashed with
    `AttributeError` on HTTP >= 400 (`"invalid_grant".get(...)`) and passed silently on
    HTTP < 400, hiding the real reason behind the generic missing-tokens error.
  - Fix: shape-agnostic `_token_payload_to_record` per user spec; `_decode` string-error
    branch raising `TikTokAPIError(code=error)` with `error_description or error`
    (chose TikTokAPIError over TikTokAuthError: `_decode` is endpoint-agnostic and the
    CLI catches the `TikTokError` base either way; user allowed both).
  - `refresh_access_token_if_needed` shares both helpers -> refresh fixed too.
  - Test-first: RED observed (4 failures: 2x missing-tokens, 2x AttributeError path);
    gate after fix: `uv run pytest -q` 161/161 passed (157 + 4 new S13 tests);
    `uv run ruff check .` all checks passed. Committed on `main`.

- L6 (2026-12-13) — Follow-up increment: real init success shape (user report from live
  `studio upload`):
  - Bug: TikTok answered init with `{"error": {"code": "ok", "message": "OK"}}` and
    `_decode` rejected any dict code outside `(None, "", "success")` -> every real
    upload failed with `TikTok API error [ok]: OK` despite the API succeeding.
  - Fix per user spec: case-insensitive `("ok", "success")` success set for both the
    flat-string and dict error shapes; dict errors still raise on HTTP >= 400 or any
    real code (now including the literal string "none" in the quiet set); restructured
    as str/dict/else branches so a missing error object on HTTP >= 400 still raises with
    the http_ code (behavior-preserving vs the old `(error or {})` fallback).
  - Test-first: RED observed (`test_upload_draft_single_chunk_flow` reproduced the exact
    production error `TikTok API error [ok]: OK`); gate after fix: `uv run pytest -q`
    164/164 passed (161 + 3 new S14 tests, 1 updated to the real init shape);
    `uv run ruff check .` all checks passed. Committed on `main`.

- L7 (2026-12-13) — Follow-up increment: copy-paste description block (user request):
  - `upload_draft()` return dict gains `"description_block"` (hook overlay + caption + CTA
    + hashtags joined with blank lines, user's exact f-string); `studio upload` prints it
    after the summary table and the AIGC reminder under `--- Copy & paste description ---`
    as plain escaped text (rich `escape`, no markup/borders) so it copies cleanly.
  - Test-first: assertion added to `test_upload_draft_single_chunk_flow` (RED: KeyError
    'description_block' with the exact expected 4-part string); gate after fix:
    `uv run pytest -q` 164/164 passed (assertion inside existing test, no new test fn);
    `uv run ruff check .` all checks passed. Committed on `main`.

- L8 (2026-12-13) — Follow-up increment: natural-language re-cast (user request):
  - Goal: "cambié la foto" / "re-castea" / "rehacer" should refresh the live-action
    portrait without the user recalling `--force`. Two complementary mechanisms:
    (a) automatic mtime detection in `cast_characters`, (b) an AGENTS.md rule mapping
    those phrases to `force=True` / `--force`.
  - Fix: `cast_characters` computes `stale` (ref newer than the portrait, guarded for a
    missing ref) and re-casts on `force or not real_path.is_file() or stale`;
    `_find_anime_ref` moved above the skip check so its mtime is available. Docstring +
    AGENTS.md "Working on episodes" updated.
  - Test-first: RED observed (status 'skipped' != 'cast'); gate after fix:
    `uv run pytest -q` 165/165 passed (164 + 1 new); `uv run ruff check .` all passed.
    Committed on `main`. Test lives in `tests/test_block4.py` per user instruction (comfy
    is already imported/mocked there), though casting is a Bloque 2 concern.
