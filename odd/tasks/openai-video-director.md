# OpenAI video director route + gon_vs_pitou_v5 pipeline

Objective: add an OpenAI (gpt-6.3-astra `video_read`) video-native director route to `from-video` and run the gon_vs_pitou_v5 pipeline (from-video -> cast -> images HQ auto_qa, stop before clips).
Branch: feat/openai-video-director. Delivery: local work-unit commits (no publish requested; ask-on-risk deferred). Test runner: `uv run pytest -v`.

## Specs

- S1 (T3-T6): Add an OpenAI video-director route mirroring the Gemini route end-to-end (plan -> section download -> `extract_planned_segments` -> `plan_to_manifest`), reusing the `GeminiVideoPlan` schema, system prompt and mechanical stamping. Transport = Responses API `video_read` with SERVER execution: Files API upload (`purpose=user_data`) -> single `responses.create` -> file delete. URL sources download the full video first (OpenAI cannot stream YouTube). Routing: `--provider auto|openai|gemini|local` (CLI) / `director_provider` (MCP); auto prefers OpenAI when `OPENAI_API_KEY` is set, then Gemini, else local. `--local-director` / `use_gemini=False` keep forcing local; `use_gemini=True` keeps forcing Gemini (backward compat).
- S2 (T7): "Crear el proyecto `gon_vs_pitou_v5` desde `https://www.youtube.com/watch?v=7VSFncFZ_ko` con un director multimodal que vea el video (sección épica, escenas, personajes con perfiles completos, diálogos reales), narración `ja`, subtítulos/metadata `en`, estilo `trailer`, `9:16`, máx. 12 escenas"
- S3 (T8): "luego casting híbrido" — `uv run studio cast projects/gon_vs_pitou_v5` (hybrid frame/web auto-cast with VLM face-gate).
- S4 (T9): "render SOLO de keyframes HQ con Auto-QA, deteniéndose ahí" — `render_episode` stage=images, hq=True, auto_qa=True; NO clips, foley, música, TTS, ensamblado ni upload a TikTok.
- S5 (T10): compact final report: `anime_series`, `source_section_start`/`_end`, title, hook, `character_profiles`; per-character casting result (`cast`/`skipped`, frame vs internet, VLM validation); scene table (`scene_id`, `duration_sec`, `shot_type`, `has_clear_face`, `crop_anchor`, `character_refs`, `narration_text`, `subtitle_text`); Auto-QA results (passed/retry); asset paths (`00_refs/*_real.png`, `01_images/scene_*.png`).
- S6 (all tasks): "TODO inline, foreground y síncrono: PROHIBIDO background, `&` y subagentes (colisiones de VRAM Strata↔ComfyUI)."

Assumption: the OpenAI account has access to gpt-6.3-astra; verified with a minimal probe (T2) before implementation. If the probe fails on access/quota, stop and report instead of building on an unavailable model.

## Tasks

- [x] T1 — Feature branch + this document. (S1-S6) — inline — branch `feat/openai-video-director`
- [x] T2 — API probe: minimal `gpt-6.3-astra` Responses call — DONE: key authenticates but org has NO credits (429 "no credits remaining"); Gemini quota reset confirmed ('OK' text probe). Run route = user billing/provider decision. (S1) — inline
- [~] T3-T6 — SHELVED: user chose the Gemini route for this run (OpenAI org has no credits; 429 at T2). OpenAI `video_read` implementation deferred — design fully mapped (see L3), branch `feat/openai-video-director` kept for future. (S1) — deferred
- [ ] T7 — `studio from-video` URL, slug `gon_vs_pitou_v5`, ja/en, trailer, 9:16, max 12, provider GEMINI (auto-route: GEMINI_API_KEY set, quota reset confirmed). (S2) — inline foreground
- [ ] T8 — `studio cast projects/gon_vs_pitou_v5`. (S3) — inline foreground
- [ ] T9 — render images HQ auto_qa (MCP `render_episode`; CLI render has no auto-qa flag). (S4) — inline foreground
- [ ] T10 — Final report per S5. (S5) — inline

## Log

L1 (user, verbatim): "Crear el proyecto `gon_vs_pitou_v5` desde `https://www.youtube.com/watch?v=7VSFncFZ_ko` con un director multimodal que vea el video (sección épica, escenas, personajes con perfiles completos, diálogos reales), narración `ja`, subtítulos/metadata `en`, estilo `trailer`, `9:16`, máx. 12 escenas; luego casting híbrido y render SOLO de keyframes HQ con Auto-QA, deteniéndose ahí." Constraint: "TODO inline, foreground y síncrono: PROHIBIDO background, `&` y subagentes (colisiones de VRAM Strata↔ComfyUI)."

L2 (2026-12-21): Gemini free tier exhausted (429 RESOURCE_EXHAUSTED, 20 req/day, reset ~6h); user rejected waiting and the DeepSeek plan. Provider research (verified against primary docs): Anthropic ruled out (no free API tier, no native video input); OpenAI viable — native `video_read` tool, gpt-6.3-astra only. User created the account and added `OPENAI_API_KEY` to `.env` ("Listo, ya te agregue la api key de open IA").

L3 (2026-12-21): Docs verified (platform.openai.com/docs/guides/tools-video-understanding): server execution = Files API upload + ONE `responses.create` with `tools=[{"type":"video_read","execution":"server"}]` and an `input_video_reference` content part; OpenAI reads frames+audio agentially and returns the answer in the same response. SDK openai 3.66.0: no typed video params (raw dicts, as in the docs' Python example); `files.create`/`files.delete` available. CLI `render` has no auto-qa flag -> T9 uses MCP `render_episode` (existing params). RDD on (global) -> native assess after implementation commits.

L4 (2026-12-21): T2 probes. OpenAI: `OPENAI_API_KEY` authenticates but the org has NO credits — `429 RateLimitError: "You have no credits remaining. Add credits to continue using the API at https://platform.openai.com/settings/organization/billing/"`. Free daily-token program not active on this org (gpt-6.3-astra eligibility even if enabled: unconfirmed). Gemini: quota RESET — minimal `gemini-3.7-flash` text probe returned 'OK' (1 of 20 daily requests). T1/T2 closed; T3-T10 paused pending the user's provider/billing decision (options presented: run Gemini now vs add OpenAI credits vs both). No implementation code written; branch clean.

L5 (2026-12-21): USER DECISION — "Correr con Gemini ahora" (option 1). OpenAI route SHELVED for this run (T3-T6 deferred; org has no credits). Pipeline runs on the existing Gemini route, zero code changes: T7 from-video (Gemini auto-route) -> T8 cast -> T9 render images HQ auto_qa (MCP) -> T10 report. Branch returned to main (no code commits; run produces untracked project artifacts only).

L6 (2026-12-21): T7 Gemini run FAILED — 429. `studio from-video` (auto-route, requests gemini-3.7-flash) -> GeminiDirectorError: "429 RESOURCE_EXHAUSTED ... Quota exceeded for metric: generate_content_free_tier_requests, limit: 20, model: gemini-3.8-flash ... Please retry in 5h36m". Anomaly investigated: config.py default AND .env both say gemini-3.7-flash; no "3.8" anywhere in src/; `_generate_plan` has NO model fallback (same model on every attempt). So the 3.8-flash attribution is Google-side: the video-understanding path (Part.from_uri) is served/attributed to the gemini-3.8-flash backend, whose free-tier 20/day bucket is exhausted — even though the gemini-3.7-flash TEXT probe passed minutes earlier (text and video draw on different quota buckets). No partial project created (failed before scaffolding). No code-level workaround: model is already the recommended video model and the quota is server-side. T7 BLOCKED; provider decision re-opened: (a) wait ~5.6h for Gemini video quota reset, or (b) add OpenAI credits ($5-10) + implement the video_read route (design mapped in L3), or (c) gamble on a different Gemini model (speculative — older models may not support Part.from_uri video).