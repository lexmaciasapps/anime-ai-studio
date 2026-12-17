"""VRAM handshake between Strata (the LLM) and ComfyUI (image/video generation).

The local GPU is shared: while Strata serves the Director LLM, ComfyUI cannot load
diffusion models. These helpers coordinate both sides so ``studio cast`` and
``studio render`` never fight for VRAM. Every failure here is non-fatal except the
ComfyUI health check, which must be explicit before any render work.
"""

from __future__ import annotations

import time
import warnings
from urllib.parse import urlsplit

import httpx

from studio.config import Settings, get_settings

_DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# After a successful /unload, wait this long so the CUDA driver can fully release
# Strata's VRAM buffers before ComfyUI allocates its own models (avoids the OOM
# race when Strata wakes up while ComfyUI is still allocating). Real RTX 5090
# runs: 1.5 s left ComfyUI's QwenImageTEModel_ OOMing after ~30 GB of Strata
# weights were freed; 4.0 s settled cleanly every time.
_DEFAULT_SETTLE_SEC = 4.0
# The engine answers 409 {"status": "busy"} to /unload while an inference request
# is in flight or queued. OpenCode fires overlapping completions at every
# tool-result boundary (observed serving for tens of seconds), so a GPU command
# started right after a tool returns can hit that window. Retry until the engine
# drains instead of warning-and-continuing: continuing left ~30 GB of weights
# resident and ComfyUI OOMed ("VRAM grow failed") on the next allocation.
_UNLOAD_BUSY_TIMEOUT_SEC = 120.0
_UNLOAD_BUSY_RETRY_SEC = 3.0


def _strata_server_root(llm_base_url: str) -> str:
    """Return the server root (``scheme://host[:port]``) for the control plane.

    ``LLM_BASE_URL`` points at the OpenAI-compatible API (typically ``.../v1``),
    but Strata's model load/unload control plane lives at the SERVER ROOT, not
    under ``/v1``: the Strata web UI itself calls root-relative ``unload``/``load``
    (verified against engine 0.1.79 — ``POST /v1/unload`` 404s while the UI's
    ``POST /unload`` is the real endpoint). Posting under ``/v1`` silently leaves
    ~30 GB of weights resident and OOMs ComfyUI on the next GPU run.
    """
    parts = urlsplit(llm_base_url)
    if not parts.scheme or not parts.netloc:
        return llm_base_url.rstrip("/")
    return f"{parts.scheme}://{parts.netloc}"


def _client(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    """Return ``(client, owns_client)`` so callers close only what they created."""
    if client is None:
        return httpx.Client(timeout=_DEFAULT_TIMEOUT), True
    return client, False


def unload_strata(
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    settle_sec: float = _DEFAULT_SETTLE_SEC,
    busy_timeout_sec: float = _UNLOAD_BUSY_TIMEOUT_SEC,
    busy_retry_sec: float = _UNLOAD_BUSY_RETRY_SEC,
) -> bool:
    """Ask Strata to free its VRAM: ``POST {server_root}/unload`` with body ``{}``.

    ``server_root`` is derived from ``llm_base_url`` by stripping any API path
    (``.../v1``): the control plane lives at the server root, exactly like the
    Strata web UI's Unload button. Sends ``Authorization: Bearer {llm_api_key}``
    and ``Content-Type: application/json``. Returns ``True`` on success. If Strata
    does not answer or is off, warns and returns ``False`` without breaking the
    flow (ComfyUI can still run, possibly sharing VRAM).

    The engine may answer ``409 {"status": "busy"}`` while an inference request is
    in flight (OpenCode fires overlapping completions at tool-result boundaries).
    Retry every ``busy_retry_sec`` until ``busy_timeout_sec`` elapses so the
    unload lands once the engine drains; only if it stays busy the whole window
    does the call warn and return ``False``.

    After a successful unload, sleeps ``settle_sec`` seconds so the CUDA driver can fully
    release Strata's buffers before ComfyUI allocates VRAM (otherwise ComfyUI can OOM while
    Strata's weights are still being freed). Tests inject ``settle_sec=0`` to skip the pause.
    """
    settings = settings or get_settings()
    client, owns = _client(client)
    url = f"{_strata_server_root(settings.llm_base_url)}/unload"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    deadline = time.monotonic() + busy_timeout_sec
    try:
        while True:
            response = client.post(url, json={}, headers=headers)
            if response.status_code == 409 and time.monotonic() < deadline:
                time.sleep(busy_retry_sec)
                continue
            response.raise_for_status()
            break
        if settle_sec > 0:
            time.sleep(settle_sec)
        return True
    except (httpx.HTTPError, OSError) as exc:
        warnings.warn(
            f"Strata did not answer the unload request at {url} ({exc}); "
            "continuing anyway — ComfyUI may share VRAM with the LLM.",
            stacklevel=2,
        )
        return False
    finally:
        if owns:
            client.close()


def free_comfyui(
    *, settings: Settings | None = None, client: httpx.Client | None = None
) -> bool:
    """Ask ComfyUI to unload its models: ``POST {comfyui_url}/free``.

    Body: ``{"unload_models": True, "free_memory": True}``. Non-fatal on failure:
    warns and returns ``False``.
    """
    settings = settings or get_settings()
    client, owns = _client(client)
    url = f"{settings.comfyui_url.rstrip('/')}/free"
    try:
        response = client.post(url, json={"unload_models": True, "free_memory": True})
        response.raise_for_status()
        return True
    except (httpx.HTTPError, OSError) as exc:
        warnings.warn(
            f"ComfyUI free-memory request failed at {url} ({exc}).",
            stacklevel=2,
        )
        return False
    finally:
        if owns:
            client.close()


def check_comfyui_health(
    *, settings: Settings | None = None, client: httpx.Client | None = None
) -> None:
    """``GET {comfyui_url}/system_stats``; raise a clear ``RuntimeError`` when down.

    Callers (``studio cast`` / ``studio render``) must run this first so a missing
    ComfyUI fails with an actionable message instead of a connection error per scene.
    """
    settings = settings or get_settings()
    client, owns = _client(client)
    url = f"{settings.comfyui_url.rstrip('/')}/system_stats"
    try:
        response = client.get(url)
        response.raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        raise RuntimeError(
            f"ComfyUI is not running at {settings.comfyui_url}. "
            f"Start ComfyUI before casting or rendering. ({exc})"
        ) from exc
    finally:
        if owns:
            client.close()