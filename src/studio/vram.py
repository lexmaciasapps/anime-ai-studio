"""VRAM handshake between Strata (the LLM) and ComfyUI (image/video generation).

The local GPU is shared: while Strata serves the Director LLM, ComfyUI cannot load
diffusion models. These helpers coordinate both sides so ``studio cast`` and
``studio render`` never fight for VRAM. Every failure here is non-fatal except the
ComfyUI health check, which must be explicit before any render work.
"""

from __future__ import annotations

import time
import warnings

import httpx

from studio.config import Settings, get_settings

_DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# After a successful /unload, wait this long so the CUDA driver can fully release
# Strata's VRAM buffers before ComfyUI allocates its own models (avoids the OOM
# race when Strata wakes up while ComfyUI is still allocating). Real RTX 5090
# runs: 1.5 s left ComfyUI's QwenImageTEModel_ OOMing after ~30 GB of Strata
# weights were freed; 4.0 s settled cleanly every time.
_DEFAULT_SETTLE_SEC = 4.0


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
) -> bool:
    """Ask Strata to free its VRAM: ``POST {llm_base_url}/unload`` with body ``{}``.

    Sends ``Authorization: Bearer {llm_api_key}`` and ``Content-Type: application/json``.
    Returns ``True`` on success. If Strata does not answer or is off, warns and returns
    ``False`` without breaking the flow (ComfyUI can still run, possibly sharing VRAM).

    After a successful unload, sleeps ``settle_sec`` seconds so the CUDA driver can fully
    release Strata's buffers before ComfyUI allocates VRAM (otherwise ComfyUI can OOM while
    Strata's weights are still being freed). Tests inject ``settle_sec=0`` to skip the pause.
    """
    settings = settings or get_settings()
    client, owns = _client(client)
    url = f"{settings.llm_base_url.rstrip('/')}/unload"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = client.post(url, json={}, headers=headers)
        response.raise_for_status()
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