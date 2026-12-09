# anime-ai-studio
anime-ai-studio

## Quick start (Bloque 1)

Requires [uv](https://docs.astral.sh/uv/) and a local OpenAI-compatible LLM server
(Strata / LM Studio / llama.cpp / vLLM).

```bash
uv sync                                # Create .venv (Python 3.12) and install dependencies
cp .env.example .env                   # Configure LLM_BASE_URL / LLM_MODEL for your server
uv run studio new --idea "A cursed samurai hunts the moon demon" --lang en --duration 30
uv run studio validate projects/<slug>
uv run studio inspect projects/<slug>
```
