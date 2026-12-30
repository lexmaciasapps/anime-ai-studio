# AGENTS.md — Operating rules for AI agents in this repository

Rules for OpenCode (and any other AI agent) working on `anime-ai-studio`: a modular
agentic pipeline that produces vertical 9:16 "Anime Live-Action / Dark Fantasy" reels
100% locally. Read this file before touching anything in `projects/`.

## Repository structure

```
.
├── AGENTS.md              # This file: operating rules for agents
├── pyproject.toml         # uv project (Python 3.12, hatchling)
├── .env.example           # Template for local configuration (copy to .env)
├── workflows/             # ComfyUI workflow JSONs (qwen_edit, wan22_i2v, wan_vace_v2v, z_image_turbo, ace_step_music, mmaudio)
├── projects/              # One folder per episode project (heavy assets gitignored)
│   └── <slug>/
│       ├── manifest.json  # The single source of truth for the episode
│       ├── 00_refs/       # Anime references + live-action cast portraits (gitignored)
│       ├── 00_source/     # Bloque 7: source video, segments and frames (gitignored)
│       ├── 01_images/     # Generated keyframes (gitignored)
│       ├── 02_clips/      # Generated image-to-video clips (gitignored)
│       ├── 03_audio/      # Narration and music (gitignored)
│       ├── 04_subtitles/  # Subtitles (gitignored)
│       └── 05_output/     # Final rendered reel (gitignored)
├── src/studio/
│   ├── config.py          # Settings from .env (pydantic-settings)
│   ├── schemas.py         # Pydantic v2 contracts (Scene, ProjectManifest)
│   ├── prompts.py         # Director system prompt + cinematic continuity rules
│   ├── director.py        # LLM director, scaffolding + scene revision (Qwen4 thinking params)
│   ├── vram.py            # Strata <-> ComfyUI VRAM handshake (unload/free/health)
│   ├── refs.py            # Automatic anime reference fetcher (AniList -> Jikan)
│   ├── comfy.py           # ComfyUI client: workflow patching, casting, renders
│   ├── v2v.py             # Bloque 7: source fetch (yt-dlp), scene segmentation, whisper hints
│   ├── vision.py          # Bloque 8: local VLM frame analysis ("Ojos del Director" -> visual_hint)
│   ├── tts.py             # Local narration synthesis (Qwen3-TTS voice design)
│   ├── subtitles.py       # Word-level karaoke subtitles (faster-whisper -> .ass)
│   ├── assemble.py        # Studio-style FFmpeg assembly (ducking + loudnorm + NVENC)
│   ├── tiktok.py          # TikTok Content Posting API v2 draft upload (Bloque 4)
│   ├── mcp_server.py      # Native MCP server for OpenCode (`studio-mcp`)
│   ├── edits.py           # Shared manifest-edit contract (MCP + Web UI API)
│   ├── jobs.py            # Single-GPU job queue for the Web UI (JobManager)
│   ├── api.py             # Local FastAPI backend for the Studio Web UI (`studio ui`)
│   └── cli.py             # Typer + Rich CLI (`studio`)
├── assets/music/          # Optional royalty-free music beds (gitignored)
├── opencode.json          # Registers the local `anime-studio` MCP server
└── tests/                 # pytest suite
```

## Working on episodes in `projects/`

- `manifest.json` is the contract: every pipeline step reads and writes it. Never edit
  generated assets by hand; drive everything through the manifest.
- To regenerate specific scenes only, either:
  - use the CLI override: `uv run studio render projects/<slug> --stage images --scene 3`
    (processes exactly that scene even if already `rendered`), or
  - edit `projects/<slug>/manifest.json` and set the corresponding status field to
    `"needs_redo"` (asset exists but is bad) or `"pending"` (asset does not exist yet):
    - `image_status` → keyframe step (Qwen Edit multi-character / Z-Image-Turbo)
    - `clip_status` → image-to-video step (Wan 2.2 I2V)
    - `audio_status` → narration / music step (Bloque 3)
    - `foley_status` → per-clip MMAudio foley step (Bloque 6)
- After editing the manifest, always validate it: `uv run studio validate projects/<slug>`.
- Never reuse a `project_id` slug for a different episode: `studio new` refuses to
  overwrite an existing project.
- **Natural-language re-cast intent**: when the user says "cambié la foto", "sustituí la
  referencia", "re-castea", "vuelve a generar el actor" or "rehacer", assume they want
  the live-action portrait refreshed: pass `force=True` / `--force` to `studio cast`, or
  rely on the automatic mtime detection (`cast_characters` re-casts whenever ANY
  reference in `00_refs/` — settei sheet, numbered multi-angle photos or plain portrait —
  is newer than the existing `00_refs/<slug>_real.png`, even without `--force`).

## Bloque 2 pipeline: Casting → Keyframes → Human review → Clips

The render pipeline runs fully local through ComfyUI and manages VRAM for you:

1. **References** (`studio refs`): for every name in `manifest.characters`, fetch official
   artwork into `00_refs/` with a settei-first chain (Pillow-verified, never overwritten):
   (1) Safebooru model sheet — the highest-resolution original tagged
   `<character_tag> model_sheet` (or `settei`) lands as `00_refs/<slug>_settei.jpg`;
   (2) Jikan character pictures — up to 3 distinct angles land as
   `00_refs/<slug>_1.jpg` / `_2.jpg` / `_3.jpg`; (3) AniList → Jikan portrait fallback as
   `00_refs/<slug>.jpg`. Manual files (a settei sheet, numbered multi-angle photos or a
   plain portrait) are ALWAYS kept — drop your own images into `00_refs/` any time.
2. **Casting** (`studio cast`): turn the references in `00_refs/` into an
   ultra-photorealistic live-action portrait `00_refs/<slug>_real.png` via Qwen Edit.
   Reference detection is automatic (`find_character_refs`, max 3 images, `*_real.*`
   always excluded): a `<slug>_settei.*` sheet is fed as picture 1 with the turnaround
   cross-reference prompt (an optional second face close-up joins as picture 2); 2–3
   numbered `<slug>_1/2/3.*` photos are uploaded together (cloned `LoadImage` nodes wire
   `image2`/`image3`) with the multi-angle triangulation prompt; a single photo uses the
   universal casting prompt. Handshake order: ComfyUI health check → unload Strata from
   VRAM → cast → free ComfyUI memory (`--no-unload` skips the Strata step).
   `--character <name>` narrows the cast to a single character; combined with
   `--note "..."` it passes a puntual casting note (e.g.
   `--note "youthful 19yo face, zero wrinkles"`) that is appended LAST to that
   character's casting prompt (strongest recency over the fidelity anchors).
3. **Keyframes** (`studio render --stage images`): scenes with `character_refs` go through
   Qwen Edit (1–3 characters wired as `picture 1/2/3`); scenes with empty `character_refs`
   are pure environment shots rendered by Z-Image-Turbo at 720×1280. Output:
   `01_images/scene_0X.png`; the scene `seed` is persisted in the manifest for
   reproducibility, and `manifest.json` is saved after every scene.
4. **Human review**: inspect keyframes with `studio inspect`. Mark bad ones
   `"needs_redo"` (or re-render a single scene with `--scene N --force`) before animating.
5. **Clips** (`studio render --stage clips`): Wan 2.2 I2V animates each keyframe
   (default 576×1024, `--width`/`--height` to override). Scenes without a keyframe on
   disk are skipped — render images first.

`studio render` (stage `all`) chains the whole flow: refs if missing → cast if missing →
images → clips → free ComfyUI.

## Bloque 3 pipeline: Revision → Narration → Subtitles → Assembly

Everything after the clips is local too (Qwen3-TTS on the GPU, faster-whisper on CPU,
FFmpeg for the final mix):

1. **Revision** (`studio revise projects/<slug> --feedback "..." [--scene N]`): the
   Director rewrites only the fields you complain about (strict JSON patch, Pydantic
   re-validated). Modified scenes flip to `needs_redo` — `audio_status` only when the
   narration text itself changed — so the next steps re-render just what moved.
2. **Narration** (`studio tts projects/<slug> [--scene N] [--force] [--no-unload]`):
   Qwen3-TTS voice-design renders `03_audio/scene_0X.wav` for every scene with
   narration text, using `manifest.voice_instruct` as the voice prompt. Language
   `"en"`, `"es"` or `"ja"` is passed to the model's voice design (Japanese
   included). Every take is trimmed of excessive leading/trailing silence
   (numpy amplitude detection, 0.15 s margin kept per end) and guarded against
   runaway loops: takes longer than `max(7 s, scene duration × 3)` are retried
   up to twice and accepted with a warning if they persist. On CUDA it unloads
   Strata and frees ComfyUI first (`--no-unload` skips the Strata step); the
   manifest is saved after every scene.
3. **Subtitles** (`studio subtitles projects/<slug>`): faster-whisper (int8) aligns
   every narration word-by-word into `04_subtitles/captions.ass`: a hook overlay for
   the first 2.8 s plus 2–4 word karaoke blocks (yellow base, cyan active word).
   Offsets reuse the assembly effective-duration rule, so they stay frame-accurate.
   Scenes with `subtitle_text` set (Japanese reels) use whisper only to detect the
   real speech window and spread the `subtitle_text` uniformly inside it.
4. **Assembly** (`studio assemble projects/<slug> [--music PATH] [--fast-nvenc]`): FFmpeg normalizes
   every clip to 1080×1920@24, extends scenes whose audio runs long (`setpts`),
   concatenates in order, mixes a music bed (priority: `--music` → the project's
   generated bed `manifest.music_path` → `assets/music/` deterministic pick →
   generated 55 Hz drone + filtered rain fallback) at a present cinematic gain
   (`MUSIC_VOLUME = 0.42` on real and fallback beds alike) with a vocal-band
   carve (`equalizer=f=2800:g=-3.0`) and two-stage auto-ducking (Cinema v6:
   first under the voice `sidechaincompress threshold=0.05:ratio=5.5`, then
   gently under the strong foley peaks `threshold=0.14:ratio=2.8` — in every
   stage the bed is the first input and the trigger the discarded second, so
   the score keeps breathing while each slash/roar stays isolated), normalizes loudness
   (`loudnorm=I=-14:TP=-1.5:LRA=11`),
   burns the subtitles and exports `05_output/draft.mp4`. The default encode is
   libx264 HQ (`-preset slow -crf 16 -pix_fmt yuv420p`, Ryzen 9950X3D);
   `--fast-nvenc` switches to h264_nvenc with a libx264 fallback.
   `manifest.final_video_path` is updated.

`studio build projects/<slug>` runs everything pending in order
(render → music → tts → subtitles → assemble); `--stage-all` forces full
re-processing.

## Japanese narration & original soundtracks

- **Japanese reels** (`studio new --lang ja`): the Director writes short dramatic
  Japanese `narration_text` in **hiragana/katakana phonetic script only, never
  kanji** (Qwen3-TTS can mispronounce ambiguous kanji — e.g. `神羅天征` is written
  `しんらてんせい！`), synthesized with the "Japanese" voice language, plus a
  per-scene `subtitle_text`: the exact punchy translation shown as karaoke
  subtitles, synced to the real Japanese speech window. The subtitle language is
  picked with `--subtitle-lang en|es` (Bloque 7): with `"en"` (default) ALL
  audience-facing metadata is ENGLISH (`hook_text_overlay`, `caption`,
  `cta_comment_question`, `hashtags`); with `"es"` it is NATURAL SPANISH.
  Japanese appears only in the narration. `subtitle_language` records the
  subtitle language (`"en"`/`"es"` for ja reels; null for en/es reels, where
  `subtitle_text` stays null and subtitles come from the whisper transcript).
  Character ethnicity in `character_profiles`/`image_prompt` is flexible — the
  Director never forces "young Japanese man" as a template; it follows the
  idea/user canon instead.
- **Per-scene voices** (Bloque 7): narrated scenes may carry their own
  `voice_instruct` (timbre/pitch/cadence) giving that scene a distinct voice
  (e.g. a raspy villain vs. the calm narrator); `studio tts` uses
  `scene.voice_instruct or manifest.voice_instruct` per scene.
- **Original soundtracks** (`studio music projects/<slug> [--tags "..."] [--lyrics "..."]
  [--force] [--no-unload]`): ACE-Step 1.5 in ComfyUI renders an episode-original
  music bed from `manifest.music_mood` (style tags) and `manifest.music_lyrics`
  (structure). The workflow `workflows/ace_step_music_api.json` must be present;
  the bed lands in `03_audio/bgm.<ext>`, `manifest.music_path` is updated, and the
  assembly prefers it over `assets/music/`. Bed length is
  `max(45 s, total_duration + 10 s)`; assemble loops/trims it to the reel.
  `music_lyrics` defaults to `"[Instrumental]"` (pure instrumental); fill it with
  structured Latin choral sections (e.g. `[Choir - Haunting Dark Chants]`) to get
  an epic choral/vocal layer. `studio build` renders the bed automatically when
  the workflow exists and no bed is on disk yet.

## Bloque 4: Buzzy pacing, cut SFX and TikTok draft upload

Final-block upgrades on top of Bloque 3 (all local except the TikTok upload):

1. **Buzzy pacing** (Director prompt + schema): 25–30 s reels become 10–14 scenes
   of 1.5–2.8 s (`duration_sec` min lowered to 1.2); narration is capped at 7–10
   words per voiced scene with 1–2 pure visual/SFX scenes. Voice-over scenes must
   carry `"mouth closed, no talking, subtle natural breathing and eye movement only"`
   in `motion_prompt` so Wan 2.2 never lip-syncs fake speech.
2. **Subtitle reposition**: hook overlay at MarginV=210, karaoke Captions at
   Fontsize=76 bold with thick border; orphan 1-word tails are absorbed or
   rebalanced so no single-word blocks appear.
3. **Cut SFX** (assembly): clean cuts (no overlap → total duration untouched →
   `captions.ass` stays frame-accurate) with a subtle whoosh (volume 0.18) on
   spaced scene boundaries (every other cut — never repetitive, never louder
   than the voice) and a sub-bass impact on impact/climax or voice-less scenes.
   Drop `whoosh.*` / `impact.*` files into `assets/sfx/` to override the
   FFmpeg-generated ones; everything is mixed below the -14 LUFS loudnorm target.
4. **Encode**: libx264 HQ default (`-preset slow -crf 16`); `--fast-nvenc`
   (assemble/build) opts into h264_nvenc with libx264 fallback. Corrupt or
   zero-length clips are rejected with a clear error before the filtergraph runs.
5. **TikTok draft upload** (official Content Posting API v2, `video.upload`):
   `studio auth-tiktok` runs the OAuth2 flow with a local server on
   `127.0.0.1:8765` and stores tokens in `.tiktok_token.json` (gitignored, 0600);
   with an `https://` `TIKTOK_REDIRECT_URI` (Web platform, where TikTok Sandbox
   rejects localhost) it opens the browser and asks you to paste the final
   redirect URL back; `TIKTOK_USE_PKCE=true` adds an optional PKCE S256
   challenge (TikTok uses hex SHA-256, not RFC 7636 base64url).
   `studio upload projects/<slug> [--video PATH]` pushes the draft to your TikTok
   inbox (single chunk ≤ 64 MB, otherwise 10 MB chunks) and prints the paste-ready
   caption/hashtags. The video lands as a DRAFT — publishing is always a manual
   decision in the app, and the AIGC label must stay enabled (`is_aigc: true`).

## Bloque 6: "Calidad Cine Pro / Estilo Seedance"

Cinema-quality upgrades on top of Bloque 4 (all local; the foley stage needs
`workflows/mmaudio_api.json` installed in ComfyUI):

1. **Wan 2.2 HQ mode** (`studio render --hq`, `studio build --hq`): disables the
   4-step acceleration LoRAs (master switch OFF + strengths zeroed) and runs the
   full-quality route — 20 steps, CFG 3.5, noise split at step 10. HQ defaults
   to 720×1280 (9:16) / 1280×720 (16:9); without `--hq` the fast 4-step route
   and the old 576×1024 defaults are untouched.
2. **Per-clip MMAudio foley** (`studio foley projects/<slug> [--scene N]
   [--force] [--no-unload]`): renders each scene's `sfx_cue` into
   `03_audio/scene_0X_foley.<ext>` via MMAudio; `foley_path`/`foley_status` are
   persisted per scene. `studio build` runs it automatically after render when
   the workflow JSON is present. In assembly the foley bed (volume 0.55 with
   a wideband cinema chain — 50 Hz–10 kHz, a −2 dB vocal-band notch at 2.5 kHz,
   limiter 0.88 — and a hard voice-side duck `threshold=0.05:ratio=8`, limited
   to each scene's effective duration) replaces the synthetic cut
   whooshes; Bloque 7 ("Audio Limpio") extends this: when ANY scene has a foley
   track the WHOLE synthetic bed is dropped — whooshes AND 55 Hz impacts — the
   foley owns the full sound design (the synthetic events only survive on
   projects with no foley at all).
3. **16:9 format** (`studio new --aspect 16:9`): widescreen manifests render
   Z-Image keyframes at 1280×720, assemble at 1920×1080 and use landscape ASS
   geometry (PlayRes 1920×1080, Hook MarginV=90, Captions Fontsize=58
   MarginV=80). The default stays 9:16 everywhere.
4. **Trailer style** (`studio new --style trailer`): the Director enforces a
   gritty 35mm Seedance-style aesthetic in every image/motion prompt, 50–70%
   pure-action scenes (`narration_text: ""` + a descriptive `sfx_cue` for
   MMAudio) and only 2–5 iconic voice-over phrases. Default stays `story`.
5. **Cinema grade** (assemble/build): a 35mm grade
   (`eq=contrast=1.05:saturation=0.92,vignette=PI/5,noise=alls=2:allf=t+u`) is
   applied before the subtitle burn; `--no-cinema-grade` opts out. The voice
   gets a clarity EQ (`highpass=f=85` + 3 kHz presence lift) before ducking.

## Bloque 7: Anime video → live-action con Wan VACE

The video-to-video route adapts an existing source video into a live-action reel
without re-imagining its composition:

1. **Source ingestion** (`studio from-video <source> --idea "..." [--slug ...]
   [--start ...] [--end ...] [--lang ja] [--subtitle-lang es] [--aspect 9:16]
   [--style trailer]`): local files are copied to `00_source/source.mp4`;
   http(s) URLs are downloaded with the system `yt-dlp` binary (≤1080p mp4,
   `--download-sections` + `--force-keyframes-at-cuts` when `--start`/`--end`
   are given). The original audio is NEVER mixed into the final video — it is
   used in-memory for transcript hints only.
2. **Segmentation** (`studio.v2v.segment_source_video`): ffmpeg scene-change
   detection (`gt(scene,0.28)`) produces clean segments in [1.6, 3.2] s capped
   at 14 (even stride across the source); each segment is exported silent
   (`-an`) at 16 fps as `00_source/seg_XX.mp4` (never >~55 frames), a
   representative frame lands at 35% as `frame_XX.png`, and a faster-whisper
   transcript hint per segment comes from a temporary mono 16 kHz wav that is
   deleted immediately after transcription.
3. **v2v Director** (`generate_v2v_manifest`): one scene per segment, in order.
   The LLM writes the creative fields (`character_profiles`, per-character
   `voice_instruct`, ja-hiragana `narration_text`, `subtitle_text`,
   `image_prompt`, `motion_prompt`); the code stamps every mechanical field
   (`duration_sec`, `source_clip_path`, `source_frame_path`, `visual_hint`
   (Bloque 8), `scene_id`, `v2v_mode=True`, `source_video_path`) from the
   segments on disk, so the manifest can never drift from the cuts.
4. **Keyframes** (`studio render --stage images`): in `v2v_mode`, a scene's
   `source_frame_path` is uploaded as `picture 1` of Qwen Edit and the prompt
   transforms its EXACT composition/pose/framing into a 35mm live-action frame;
   cast `*_real.png` portraits join as `picture 2`/`3`. Faceless/aura/torso-only
   shots (scene `image_prompt` containing markers like `faceless`, `no human
   facial features`, `torso-only` or `no head`) take a silhouette branch that
   preserves darkness, shadows and glowing aura WITHOUT the youth-facial
   formula, so Qwen Edit never invents a human head with cartoon eyes on a dark
   torso.
5. **Clips** (`studio render --stage clips`): scenes whose `source_clip_path`
   segment is on disk animate through Wan VACE (`workflows/wan_vace_v2v_api.json`):
   the segment loads into `LoadVideo`, the keyframe into `LoadImage`
   (`reference_image`), sizes 544×960 fast / 720×1280 HQ (16:9 transposes),
   `length = clamp(round(seg_dur*16)+1, 25, 81)`. `--hq` disables the CausVid
   LoRA (strengths zeroed) and runs 20 steps / CFG 6.0; the fast route keeps
   4 steps / CFG 1.0. Scenes without a segment keep the Wan 2.2 I2V route.

`studio from-video` needs ffmpeg + ffprobe on PATH and `yt-dlp` only for URLs.

## Bloque 8: "Ojos del Director" — local VLM frame analysis

Before the v2v Director writes the manifest, every representative source frame
(`00_source/frame_XX.png`) is analyzed by a local vision-language model
(`src/studio/vision.py`), so the Director never casts from anime-wiki memory:

1. **Vision pass** (`studio.vision.describe_frames`, runs inside
   `segment_source_video` with `describe_visuals=True`): loads the VLM from
   `VISION_MODEL` (default `Qwen/Qwen3-VL-4B-Instruct` — needs transformers
   >= 4.57, which ships it; `Qwen/Qwen2.5-VL-7B-Instruct` is the fallback) in
   `torch.bfloat16` with SDPA attention, after the same VRAM handshake as
   `studio tts` (on CUDA: Strata unload + ComfyUI free; `no_unload` skips the
   Strata step; model/processor/CUDA cache released in `finally`). Each frame
   gets a strict 2-3 sentence factual description (apparent age, gender
   appearance, hair/eyes, non-human traits, pose/framing/lighting/background);
   subtitle text is ignored, white glowing eyes are reported ONLY when bright
   white orbs are literally drawn in place of normal eyes (the old
   "faceless pitch-black shadow silhouette with glowing white eyes" worked
   example made the 4B VLM echo it into every dark frame), and the generation
   is capped at 120 tokens.
2. **`visual_hint` per scene**: the description is stored as `visual_hint` on
   each segment and `_finalize_v2v_manifest` stamps it onto the scene as a
   mechanical field — the LLM never writes it (anything it invents is
   overridden). Blank hints are omitted, so `VISION_ENABLED=false` or
   `--no-vision` keeps segments in the exact Bloque 7 shape.
3. **Director ground-truth rule**: when any `visual_hint` exists, the v2v
   prompt states it is ground truth observed from the actual pixels: a child
   stays a child, a feminine figure stays feminine, and a faceless pitch-black
   shadow silhouette with glowing white eyes and NO visible human face is
   written as a faceless shadow specter with NO human facial features. The
   same block carries the aura rules: "flat opaque milky-white oval
   eye-lights" is FORBIDDEN (cartoon doll eyes) — confirmed glowing eyes are
   written as "piercing blinding white light flares blazing inside deep
   shadowed eye sockets" — and torso-only/no-face hints forbid inventing eyes
   or a face in `image_prompt` at all.
4. **Opt out**: `studio from-video --no-vision`, MCP `create_from_video` with
   `no_vision=true`, or `VISION_ENABLED=false` in `.env` skips the VLM pass
   entirely (no `visual_hint` anywhere; everything else is unchanged).

## Studio Web UI backend (Fase 2A)

`studio ui` launches a LOCAL FastAPI backend (`src/studio/api.py`, bound to
127.0.0.1 by default) that fronts the whole pipeline for the browser UI (the
frontend itself lands in Fase 2B under `web/`):

- **One GPU job at a time**: every GPU stage (cast, render, upscale, tts,
  foley, music, subtitles, assemble, build, continuum, previs, TikTok draft)
  is a job submitted to `src/studio/jobs.py::JobManager` — a single daemon
  worker thread consuming a `queue.Queue`, so N button clicks become N
  strictly sequential jobs and never race for the shared RTX 5090 VRAM (the
  AGENTS.md VRAM rule, enforced in code). Job endpoints return `202 +
  JobRecord`; `GET /api/jobs` polls and `GET /api/jobs/{id}/events` streams
  `log`/`status`/`done` events over SSE. Candidate pick (`scenes/{id}/pick`)
  is synchronous: it is a file swap.
- **One edit contract**: project/scene edits go through `src/studio/edits.py`
  (field whitelists, immutable-field rejection, `needs_redo` auto-marking
  with the keyframe->clip cascade, Pydantic re-validation). The MCP tools and
  the API both call it, so the two surfaces can never drift.
- **Boundary + uploads**: every project/file path resolves INSIDE
  `projects/` (traversal and symlink escapes are rejected); the file server
  answers HTTP `Range` with `206 Partial Content` (instant `<video>` seeking)
  and `Cache-Control: no-cache`; reference uploads are Pillow-verified
  (`base`/`real`/`body`/`env` kinds into `00_refs/`), body sheets copy in one
  click, and music beds upload into `00_music/` (extension-checked against
  `assemble.MUSIC_EXTENSIONS`).
- **Capabilities**: `GET /api/capabilities` serves the same catalog as the
  MCP tool, including `grade_looks` (the human description of every
  `grade_preset`); with `check_services=true` Strata is probed at the SERVER
  ROOT (`{root}/health` -> `{base}/models` -> `{root}`), because
  `LLM_BASE_URL` points at `/v1` but the control plane lives at the root.

## MCP server (OpenCode integration)

`opencode.json` registers the local MCP server `anime-studio` (`uv run studio-mcp`).
When the user asks to create an episode, fix scenes, or rebuild the video, prefer its
tools over shell commands: `create_episode` (with `style`/`aspect`/`subtitle_lang`/
`dialogue_engine`/`refs_dir` options), `create_from_video` (Bloque 7 v2v adaptation of
a source video, with Bloque 8 `no_vision` opt-out), `list_episodes`,
`validate_episode`, `update_project`, `update_scene`, `inspect_episode`, `revise_scene`,
`cast_episode` (with `character`/`note`/`body_sheets`), `render_episode` (with `hq`,
`candidates`, `upscale`, `supervise`), `pick_candidate`, `upscale_episode`,
`generate_tts`, `generate_subtitles` (with `style`), `generate_music`,
`generate_foley`, `render_continuum`, `supervise_episode`, `previs_episode`,
`assemble_episode` (with `no_music`/`cinema_grade`/`fast_nvenc`), `build_episode`
(full end-to-end pipeline), `audit_episode`, `audit_clips_episode`,
`get_studio_capabilities` and `upload_draft`. All project
arguments are validated inside `projects/`.

## Protocolo de Asistente de Producción (OpenCode)

Reglas de comportamiento del asistente cuando el usuario produce episodios vía MCP.
Esta sección rige al asistente conversacional; el contenido técnico de este archivo
(pipelines, VRAM, seguridad) sigue vigente.

### Nunca editar el manifest a mano

`manifest.json` es el contrato del episodio: **jamás** se edita a mano ni con
ediciones crudas de archivos. Todo cambio pasa por las tools MCP, que validan con
Pydantic, marcan `needs_redo` de forma inteligente y persisten:

- `update_project` — campos de proyecto (title, caption, hashtags, music_mood,
  voice_instruct, color_atmosphere, grade_preset, subtitle_style, show_hook,
  letterbox, tiktok_frame, fps, target_duration_sec, dialogue_engine, style_mode).
  Campos inmutables (`project_id`, `is_aigc`) y gestionados por el pipeline
  (paths, cast) se rechazan.
- `update_scene` — campos de una escena (image_prompt, negative_prompt,
  motion_prompt, h3_script, narration_text, subtitle_text, voice_instruct,
  sfx_cue, duration_sec, clip_route, chain_last_frame, trim_*, etc.). Si cambia
  un campo de contenido y el llamador no fijó el estado a mano, el asset
  afectado pasa solo a `needs_redo`: prompt de imagen → keyframe (y el clip
  encima, en cascada); motion/duration/ruta → clip; narración/subtítulo/voz →
  audio; sfx_cue → foley.
- `revise_scene` — cuando el cambio necesita re-escritura creativa del Director.

### Preguntas de opciones o recomendaciones: capabilities primero

Ante cualquier pregunta de "qué opciones hay", "cuál conviene" o "cómo hago X",
llamar `get_studio_capabilities(check_services=False)` ANTES de responder y
responder en español claro, con ejemplos concretos tomados del catálogo:

- Motor de voz: `dialogue_engine` `tts` (narración Qwen3-TTS sobre los clips)
  vs `h3_native` (MiniMax H3 sintetiza diálogo + SFX + ambiente dentro del
  video; se salta TTS y el foley MMAudio — el audio nativo H3 es el mix).
- Rutas de clip: `clip_route` `ref2va` (animación directa del retrato, 1+
  referencia) vs `fl2va` (keyframe inicio→fin) vs `chain_last_frame`
  (continuidad: el último frame del clip anterior entra como referencia extra).
- Grade de ensamblaje: `blockbuster_vfx` vs `amber_epic` vs `cold_noir` (y
  `none` para el grade 35mm por defecto).
- Formato: `tiktok_frame` (render 16:9 nativo con padding a lienzo vertical
  1080×1920, cero recorte).
- Selección de calidad: `render_episode(candidates=N)` (Best-of-N, 1-5) +
  `pick_candidate` — la galería `02_clips/review_candidates.html` se revisa a
  mano y el ganador lo elige un humano; el clip-QA automático se saltea.
- Continuidad: `character_states` (estados de casting por personaje: heridas,
  ropa, phase) y `location_phases` (fases de locación).
- Upscale: `upscale_episode` (RealESRGAN x2 sobre clips ya renderizados; el
  ensamblaje prefiere los clips upscales).
- Reel continuo: `render_continuum` (H3 Continuum EZ: un solo timeline largo
  con audio estéreo nativo, sin ensamblaje de cortes por escena).

Si la pregunta involucra si los servicios están vivos (ComfyUI/Strata), usar
`check_services=True`.

### GPU compartida (RTX 5090): jamás dos tools GPU en paralelo

La RTX 5090 es compartida entre Strata (el LLM) y ComfyUI (imágenes/clips/TTS/
música/foley). NUNCA lanzar dos tools GPU a la vez (ni MCP ni CLI):
`cast_episode`, `render_episode`, `generate_tts`, `generate_music`,
`generate_foley`, `upscale_episode`, `render_continuum`, `supervise_episode` y
`build_episode` corren UNA por una, en foreground y síncronas, hasta terminar y
liberar la VRAM antes de la siguiente tarea (ver "VRAM rule" abajo).

### Flujo de producción recomendado

1. `create_episode` (o `create_from_video` para v2v) con el brief del usuario.
2. `get_studio_capabilities` si hay dudas de opciones antes de decidir.
3. `validate_episode` ANTES de gastar GPU: `errors` = manifest roto (corregir
   primero con `update_scene`/`update_project`/`revise_scene`); `warnings` =
   leerlos antes de una sesión GPU. Es CPU e instantáneo; cada etapa de render
   es GPU y minutos. Validar primero, renderizar después.
4. `cast_episode` (retratos live-action) → revisar con `inspect_episode`.
5. `render_episode(stage="images")` (+ `supervise`/`auto_qa` cuando se pida
   calidad) → revisar keyframes, marcar `needs_redo` con `update_scene` o
   `revise_scene` antes de animar.
6. `build_episode` para el final end-to-end (o por etapas: `generate_tts` →
   `render_episode(stage="clips")` → `generate_foley` → `generate_music` →
   `generate_subtitles` → `assemble_episode`).
7. `upload_draft` — la publicación SIEMPRE es decisión humana manual (y con
   `is_aigc: true`).

## VRAM rule: NEVER run GPU commands in background

The GPU is shared: Strata (the LLM) and ComfyUI (images/clips/TTS/music/foley) cannot hold VRAM at
the same time. OpenCode must NEVER run `studio cast`, `studio render`, `studio build`,
`studio tts`, `studio music` or `studio foley` — nor their MCP tools (`render_episode`,
`generate_music`, `generate_foley`) —
in the background (`background: true` or `&`). They must run SYNCHRONOUSLY in the foreground,
blocking until they finish and free the GPU, before the next reply that wakes Strata.

Why: in the background, OpenCode answers the user immediately, which wakes Strata and reloads
~30 GB of weights into VRAM exactly when ComfyUI is trying to allocate its models — a real
OOM race. As a second layer, `vram.unload_strata()` waits `settle_sec` seconds (default 4.0 —
real RTX 5090 runs: 1.5 s left ComfyUI's `QwenImageTEModel_` OOMing after Strata's ~30 GB
unload; 4.0 s settles cleanly)
after freeing Strata so the CUDA driver releases the buffers before ComfyUI allocates.

## Security rules (non-negotiable)

1. Respect `.gitignore`: never commit `.env`, keys (`*.pem`, `*.token`, `*.key`), or
   generated media (`projects/*/01_images|02_clips|03_audio|04_subtitles|05_output`,
   `*.mp4`, `*.png`, model weights, etc.).
2. NEVER use browser bots or automation to upload to TikTok (or any other platform).
   Publishing is a human decision, done manually.
3. Always keep `is_aigc: true` in every manifest: the content is AI-generated and must
   be labeled as such.
4. Never use official copyrighted music. `music_mood` must describe royalty-free music
   (instruments, tempo, mood), never real songs or artists.

## Available commands

```bash
uv sync                                        # Create .venv (Python 3.12) and install deps
uv run studio new --idea "..." --lang en|es|ja --duration 30 [--slug my_slug] [--no-think] \
    [--style story|trailer] [--aspect 9:16|16:9] [--subtitle-lang en|es]         # Director scaffolding
uv run studio from-video <source> --idea "..." [--slug ...] [--start ...] [--end ...] \
    [--lang ja] [--subtitle-lang es] [--aspect 9:16] [--style trailer] [--no-vision] \
    # Bloque 7: Wan VACE v2v adaptation (+ Bloque 8 VLM visual_hint; --no-vision opts out)
uv run studio validate projects/<slug>
uv run studio inspect projects/<slug>
uv run studio refs projects/<slug>             # Download anime refs into 00_refs/
uv run studio cast projects/<slug> [--force] [--no-unload] \
    [--character NAME [--note "..."]]                  # Live-action portraits
uv run studio render projects/<slug> [--stage all|images|clips] [--scene N] \
    [--force] [--no-unload] [--hq] [--width 576] [--height 1024]  # Full local pipeline
uv run studio revise projects/<slug> --feedback "..." [--scene N]  # Director feedback loop
uv run studio tts projects/<slug> [--scene N] [--force] [--no-unload]  # Qwen3-TTS narration
uv run studio music projects/<slug> [--tags "..."] [--lyrics "..."] \
    [--force] [--no-unload]                          # ACE-Step 1.5 original soundtrack
uv run studio foley projects/<slug> [--scene N] [--force] [--no-unload]  # MMAudio per-clip foley
uv run studio subtitles projects/<slug>                      # Word-level .ass subtitles
uv run studio assemble projects/<slug> [--music PATH] [--fast-nvenc] [--no-cinema-grade]  # FFmpeg draft.mp4
uv run studio build projects/<slug> [--stage-all] [--fast-nvenc] [--hq] [--no-cinema-grade]  # render -> foley -> music -> tts -> subtitles -> assemble
uv run studio auth-tiktok                           # OAuth2 authorize (local server, token stored gitignored)
uv run studio upload projects/<slug> [--video PATH] # Push draft to TikTok inbox (publish manually)
uv run studio-mcp                           # Native MCP server for OpenCode (stdio)
uv run studio ui [--host H] [--port P] [--open/--no-open] [--reload]  # Local Web UI backend
uv run pytest -v                               # Unit tests
uv run ruff check .                            # Linter
```

Local LLM configuration lives in `.env` (see `.env.example`): point `LLM_BASE_URL` at
any OpenAI-compatible server (Strata, LM Studio, llama.cpp, vLLM). `LLM_THINKING=true`
(default) applies the official Qwen4-35B-A3B thinking sampling table; `--no-think` (or
`LLM_THINKING=false`) switches to the fast non-thinking table.

Bloque 3 configuration (`.env.example`): `TTS_MODEL` (default
`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`), `TTS_DEVICE` (`cuda:0`), `WHISPER_MODEL`
(`small`), `WHISPER_DEVICE` (`cpu` with int8 — avoids cuDNN conflicts), `ASSETS_DIR`
(`assets`, where `assets/music/` beds live) and `SUBTITLE_FONT` (`DejaVu Sans`).

Bloque 4 configuration (`.env.example`): `TIKTOK_CLIENT_KEY` / `TIKTOK_CLIENT_SECRET`
(app approved for the Content Posting API with the `video.upload` scope),
`TIKTOK_REDIRECT_URI` (local OAuth2 callback, default `http://127.0.0.1:8765/callback`;
an `https://` URI switches `auth-tiktok` to Web mode with a paste-the-redirect-URL flow),
`TIKTOK_TOKEN_FILE` (default `.tiktok_token.json`, gitignored, stored with 0600
permissions) and `TIKTOK_USE_PKCE` (default `false`; optional PKCE S256).
Optional custom sound effects: `assets/sfx/whoosh.*` and
`assets/sfx/impact.*` (`.wav`/`.mp3`) override the FFmpeg-generated cut SFX.
