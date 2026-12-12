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
├── workflows/             # ComfyUI workflow JSONs (qwen_edit, wan22_i2v, z_image_turbo)
├── projects/              # One folder per episode project (heavy assets gitignored)
│   └── <slug>/
│       ├── manifest.json  # The single source of truth for the episode
│       ├── 00_refs/       # Anime references + live-action cast portraits (gitignored)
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
│   ├── tts.py             # Local narration synthesis (Qwen3-TTS voice design)
│   ├── subtitles.py       # Word-level karaoke subtitles (faster-whisper -> .ass)
│   ├── assemble.py        # Studio-style FFmpeg assembly (ducking + loudnorm + NVENC)
│   ├── mcp_server.py      # Native MCP server for OpenCode (`studio-mcp`)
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
- After editing the manifest, always validate it: `uv run studio validate projects/<slug>`.
- Never reuse a `project_id` slug for a different episode: `studio new` refuses to
  overwrite an existing project.

## Bloque 2 pipeline: Casting → Keyframes → Human review → Clips

The render pipeline runs fully local through ComfyUI and manages VRAM for you:

1. **References** (`studio refs`): for every name in `manifest.characters`, download a
   clean anime portrait into `00_refs/<slug>.jpg` (AniList first, Jikan fallback,
   Pillow-verified). Existing files are NEVER overwritten — drop your own images into
   `00_refs/` any time.
2. **Casting** (`studio cast`): turn each `00_refs/<slug>.jpg` into an ultra-photorealistic
   live-action portrait `00_refs/<slug>_real.png` via Qwen Edit and the universal casting
   prompt. Handshake order: ComfyUI health check → unload Strata from VRAM → cast →
   free ComfyUI memory (`--no-unload` skips the Strata step).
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
   narration text, using `manifest.voice_instruct` as the voice prompt. On CUDA it
   unloads Strata and frees ComfyUI first (`--no-unload` skips the Strata step); the
   manifest is saved after every scene.
3. **Subtitles** (`studio subtitles projects/<slug>`): faster-whisper (int8) aligns
   every narration word-by-word into `04_subtitles/captions.ass`: a hook overlay for
   the first 2.8 s plus 2–4 word karaoke blocks (yellow base, cyan active word).
   Offsets reuse the assembly effective-duration rule, so they stay frame-accurate.
4. **Assembly** (`studio assemble projects/<slug> [--music PATH]`): FFmpeg normalizes
   every clip to 1080×1920@24, extends scenes whose audio runs long (`setpts`),
   concatenates in order, mixes a music bed (`assets/music/` deterministic pick, or
   `--music`, or a generated 55 Hz drone + filtered rain fallback) with auto-ducking
   (`sidechaincompress`), normalizes loudness (`loudnorm=I=-14:TP=-1.5:LRA=11`),
   burns the subtitles and exports `05_output/draft.mp4` (NVENC, libx264 fallback).
   `manifest.final_video_path` is updated.

`studio build projects/<slug>` runs everything pending in order
(render → tts → subtitles → assemble); `--stage-all` forces full re-processing.

## MCP server (OpenCode integration)

`opencode.json` registers the local MCP server `anime-studio` (`uv run studio-mcp`).
When the user asks to create an episode, fix scenes, or rebuild the video, prefer its
tools over shell commands: `create_episode`, `inspect_episode`, `revise_scene`,
`render_episode`, `assemble_episode`. All project arguments are validated inside
`projects/`.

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
uv run studio new --idea "..." --lang en --duration 30 [--slug my_slug] [--no-think]
uv run studio validate projects/<slug>
uv run studio inspect projects/<slug>
uv run studio refs projects/<slug>             # Download anime refs into 00_refs/
uv run studio cast projects/<slug> [--force] [--no-unload]   # Live-action portraits
uv run studio render projects/<slug> [--stage all|images|clips] [--scene N] \
    [--force] [--no-unload] [--width 576] [--height 1024]    # Full local pipeline
uv run studio revise projects/<slug> --feedback "..." [--scene N]  # Director feedback loop
uv run studio tts projects/<slug> [--scene N] [--force] [--no-unload]  # Qwen3-TTS narration
uv run studio subtitles projects/<slug>                      # Word-level .ass subtitles
uv run studio assemble projects/<slug> [--music PATH]        # FFmpeg draft.mp4
uv run studio build projects/<slug> [--stage-all]            # render -> tts -> subtitles -> assemble
uv run studio-mcp                           # Native MCP server for OpenCode (stdio)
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
