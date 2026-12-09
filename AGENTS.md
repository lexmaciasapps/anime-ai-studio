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
├── workflows/             # ComfyUI workflow JSONs (Bloque 2+)
├── projects/              # One folder per episode project (heavy assets gitignored)
│   └── <slug>/
│       ├── manifest.json  # The single source of truth for the episode
│       ├── 01_images/     # Generated images (gitignored)
│       ├── 02_clips/      # Generated image-to-video clips (gitignored)
│       ├── 03_audio/      # Narration and music (gitignored)
│       ├── 04_subtitles/  # Subtitles (gitignored)
│       └── 05_output/     # Final rendered reel (gitignored)
├── src/studio/
│   ├── config.py          # Settings from .env (pydantic-settings)
│   ├── schemas.py         # Pydantic v2 contracts (Scene, ProjectManifest)
│   ├── prompts.py         # Director system prompt
│   ├── director.py        # LLM director + project scaffolding
│   └── cli.py             # Typer + Rich CLI (`studio`)
└── tests/                 # pytest suite
```

## Working on episodes in `projects/`

- `manifest.json` is the contract: every pipeline step reads and writes it. Never edit
  generated assets by hand; drive everything through the manifest.
- To regenerate specific scenes only, edit `projects/<slug>/manifest.json` and set the
  corresponding status field to `"needs_redo"` (asset exists but is bad) or `"pending"`
  (asset does not exist yet):
  - `image_status` → image generation step (Z-Image-Turbo / FLUX)
  - `clip_status` → image-to-video step (Wan 2.2 / LTX-2.5)
  - `audio_status` → narration / music step
- After editing the manifest, always validate it: `uv run studio validate projects/<slug>`.
- Never reuse a `project_id` slug for a different episode: `studio new` refuses to
  overwrite an existing project.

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
uv run studio new --idea "..." --lang en --duration 30 [--slug my_slug]
uv run studio validate projects/<slug>
uv run studio inspect projects/<slug>
uv run pytest -v                               # Unit tests
uv run ruff check .                            # Linter
```

Local LLM configuration lives in `.env` (see `.env.example`): point `LLM_BASE_URL` at
any OpenAI-compatible server (Strata, LM Studio, llama.cpp, vLLM).
