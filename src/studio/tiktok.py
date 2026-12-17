"""Official TikTok Content Posting API v2 integration (Bloque 4).

Draft mode only: ``upload_draft`` pushes the assembled reel to the user's
TikTok inbox as a DRAFT (``video.upload`` scope). Publishing stays a human
decision made manually in the TikTok app — this module never posts publicly.

Flow:
1. ``authenticate_tiktok`` runs the OAuth2 authorization-code flow with a
   temporary local HTTP server on ``settings.tiktok_redirect_uri`` and stores
   access + refresh tokens in ``settings.tiktok_token_file`` (chmod 0600,
   gitignored).
2. ``refresh_access_token_if_needed`` renews an expired access token with
   ``grant_type=refresh_token``.
3. ``upload_draft`` resolves the draft video, plans the chunk upload (single
   chunk <= 64 MB, otherwise 10 MB chunks whose COUNT is
   ``floor(video_size / chunk_size)`` — TikTok rejects a ceil'd count — with
   the last chunk carrying the remainder), initializes the inbox publish,
   PUTs every chunk, polls ``status/fetch`` until ``SEND_TO_USER_INBOX`` and
   returns the publish id plus the paste-ready caption text from the manifest.

Only ``httpx`` is required; every network call accepts an injectable
``httpx.Client`` so tests run against ``httpx.MockTransport``.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from studio.comfy import load_manifest
from studio.config import Settings, get_settings

AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
STATUS_URL = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"
SCOPE = "video.upload"
#: Terminal success status of an inbox draft publish.
SUCCESS_STATUSES = frozenset({"SEND_TO_USER_INBOX"})
#: TikTok FILE_UPLOAD rules: one chunk when it fits, 10 MB chunks otherwise.
SINGLE_CHUNK_LIMIT = 64 * 1024 * 1024
CHUNK_SIZE = 10 * 1024 * 1024
#: Access tokens are refreshed when less than this many seconds remain.
TOKEN_REFRESH_MARGIN = 60.0
DEFAULT_DRAFT_SUBDIR = "05_output"
DEFAULT_DRAFT_FILENAME = "draft.mp4"
AIGC_REMINDER = (
    "Reminder: the draft is NOT published. Open it in the TikTok app, enable the "
    "'AI-generated content' label (the manifest keeps is_aigc: true) and publish "
    "manually — publishing is always a human decision."
)
HTTP_TIMEOUT = 120.0


class TikTokError(RuntimeError):
    """Base error for every TikTok integration failure."""


class TikTokAuthError(TikTokError):
    """OAuth2/configuration problem (missing keys, failed auth, expired refresh)."""


class TikTokAPIError(TikTokError):
    """A TikTok API call failed (HTTP error or ``error`` object in the payload)."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def build_auth_url(
    settings: Settings | None = None,
    *,
    state: str | None = None,
    code_challenge: str | None = None,
    code_challenge_method: str | None = None,
) -> str:
    """OAuth2 authorization URL with the ``video.upload`` scope."""
    settings = settings or get_settings()
    if not settings.tiktok_client_key:
        msg = "TIKTOK_CLIENT_KEY is not configured (copy .env.example to .env and fill it in)"
        raise TikTokAuthError(msg)
    params = {
        "client_key": settings.tiktok_client_key,
        "scope": SCOPE,
        "response_type": "code",
        "redirect_uri": settings.tiktok_redirect_uri,
        "state": state or secrets.token_urlsafe(16),
    }
    if code_challenge:
        params["code_challenge"] = code_challenge
        params["code_challenge_method"] = code_challenge_method or "S256"
    return f"{AUTH_URL}?{urlencode(params)}"


def extract_code_from_redirect(redirect_input: str, expected_state: str | None = None) -> str:
    """Extract the OAuth ``code`` from a pasted browser redirect URL.

    Accepts the full URL the browser landed on (e.g.
    ``https://github.com/lexmaciasapps/anime-ai-studio?code=abc&state=xyz``), a
    bare query string (``code=abc&state=xyz``) or just the code itself. An
    ``error`` parameter returned by TikTok is raised as :class:`TikTokAuthError`,
    and when the redirect carries a ``state`` and ``expected_state`` is given it
    must match (CSRF guard).
    """
    raw = redirect_input.strip()
    if not raw:
        raise TikTokAuthError(
            "empty redirect input; paste the full URL your browser landed on"
        )
    query = urlparse(raw).query
    if not query and "://" not in raw and ("=" in raw or "?" in raw):
        query = raw.lstrip("?")
    if query:
        params = {key: values[0] for key, values in parse_qs(query).items()}
    elif "://" not in raw and "=" not in raw:
        params = {"code": raw}  # bare authorization code
    else:
        params = {}
    if params.get("error"):
        raise TikTokAuthError(f"TikTok authorization failed: {params['error']}")
    code = params.get("code")
    if not code:
        raise TikTokAuthError(
            "no authorization code in the pasted redirect; paste the full browser URL"
        )
    state = params.get("state")
    if expected_state and state and state != expected_state:
        raise TikTokAuthError("TikTok redirect state mismatch (possible CSRF)")
    return code


def authenticate_tiktok(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    open_browser: bool = True,
    timeout: float = 300.0,
    prompt_redirect_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Run the OAuth2 flow and persist the tokens; returns the token record.

    Local redirect URIs (``127.0.0.1``/``localhost``) start a temporary HTTP
    server, open the browser (unless ``open_browser=False``), wait for the
    ``code`` callback and exchange it at the token endpoint. ``https://``
    redirect URIs (Web platform, where TikTok Sandbox rejects localhost) instead
    open the browser, print the authorize URL and call ``prompt_redirect_fn``
    (passed the expected state) so the user can paste the final redirect URL
    back; the code is extracted from it and exchanged normally.

    When ``settings.tiktok_use_pkce`` is true the flow also sends a PKCE S256
    challenge (TikTok Login Kit uses ``hex(SHA-256(verifier))``, not the RFC
    7636 base64url encoding).
    """
    settings = settings or get_settings()
    state = secrets.token_urlsafe(16)
    verifier = secrets.token_urlsafe(48) if settings.tiktok_use_pkce else None
    challenge = (
        hashlib.sha256(verifier.encode("utf-8")).hexdigest() if verifier else None
    )
    auth_url = build_auth_url(
        settings,
        state=state,
        code_challenge=challenge,
        code_challenge_method="S256" if challenge else None,
    )

    if urlparse(settings.tiktok_redirect_uri).scheme == "https":
        code = _authorize_manual(
            auth_url,
            state,
            open_browser=open_browser,
            prompt_redirect_fn=prompt_redirect_fn,
        )
    else:
        code = _authorize_local_server(settings, auth_url, state, open_browser, timeout)

    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        record = _exchange_code(client, settings, code, code_verifier=verifier)
    finally:
        if owned:
            client.close()
    _save_tokens(settings, record)
    return record


def _authorize_manual(
    auth_url: str,
    state: str,
    *,
    open_browser: bool,
    prompt_redirect_fn: Callable[[str], str] | None,
) -> str:
    """Web-platform flow: open the browser and let the user paste the redirect URL."""
    if prompt_redirect_fn is None:
        msg = (
            "the configured TIKTOK_REDIRECT_URI is https:// (Web platform mode): "
            "run `studio auth-tiktok` in a terminal so you can paste the final "
            "redirect URL back"
        )
        raise TikTokAuthError(msg)
    if open_browser:
        webbrowser.open(auth_url)
    print(f"\nOpen this URL in your browser to authorize:\n\n{auth_url}\n")
    pasted = prompt_redirect_fn(state)
    return extract_code_from_redirect(pasted, expected_state=state)


def _authorize_local_server(
    settings: Settings, auth_url: str, state: str, open_browser: bool, timeout: float
) -> str:
    """Loopback flow: catch the OAuth callback on a local HTTP server."""
    result: dict[str, str] = {}
    done = threading.Event()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            params = parse_qs(urlparse(self.path).query)
            result.update({key: values[0] for key, values in params.items()})
            body = (
                b"<html><body><h1>Authorization received</h1>"
                b"<p>You can close this tab and return to the studio.</p>"
                b"</body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            done.set()

        def log_message(self, *args: object) -> None:  # silence request logs
            pass

    host, port = _split_redirect_uri(settings.tiktok_redirect_uri)
    server = ThreadingHTTPServer((host, port), _CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if open_browser:
            webbrowser.open(auth_url)
        if not done.wait(timeout):
            msg = f"no TikTok authorization callback within {timeout:.0f}s"
            raise TikTokAuthError(msg)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    if result.get("error"):
        msg = f"TikTok authorization failed: {result['error']}"
        raise TikTokAuthError(msg)
    code = result.get("code")
    if not code:
        raise TikTokAuthError("TikTok callback did not include an authorization code")
    if result.get("state") and result["state"] != state:
        raise TikTokAuthError("TikTok callback state mismatch (possible CSRF)")
    return code


def refresh_access_token_if_needed(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Return valid tokens, refreshing the access token when it expired."""
    settings = settings or get_settings()
    record = _load_tokens(settings)
    if record is None:
        msg = "no TikTok token found; run `studio auth-tiktok` first"
        raise TikTokAuthError(msg)
    if not force and float(record.get("expires_at", 0.0)) - time.time() > TOKEN_REFRESH_MARGIN:
        return record
    data = {
        "client_key": settings.tiktok_client_key,
        "client_secret": settings.tiktok_client_secret,
        "refresh_token": record["refresh_token"],
        "grant_type": "refresh_token",
    }
    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        payload = _post_form(client, TOKEN_URL, data)
        new_record = _token_payload_to_record(payload)
    except TikTokAPIError as exc:
        msg = f"TikTok token refresh failed (run `studio auth-tiktok` again): {exc}"
        raise TikTokAuthError(msg) from exc
    finally:
        if owned:
            client.close()
    _save_tokens(settings, new_record)
    return new_record


def chunk_plan(video_size: int) -> tuple[int, int]:
    """TikTok FILE_UPLOAD chunking: ``(chunk_size, total_chunk_count)``.

    A video of at most 64 MB goes up as a single chunk; larger ones are split
    into 10 MB chunks. TikTok validates the count with
    ``total_chunk_count == floor(video_size / chunk_size)`` and rejects a
    ceil'd count with ``invalid_params: The total chunk count is invalid``,
    so the count is the FLOOR: the first ``count - 1`` chunks are exactly
    ``chunk_size`` bytes and the LAST chunk carries the remainder (it may
    grow up to ``2 * chunk_size``; TikTok allows a final chunk up to 128 MB).
    """
    if video_size <= SINGLE_CHUNK_LIMIT:
        return video_size, 1
    return CHUNK_SIZE, video_size // CHUNK_SIZE


def resolve_draft_video(project_dir: Path, video_path: Path | None = None) -> Path:
    """Resolve the video to upload: explicit path, ``final_video_path`` or draft."""
    if video_path is not None:
        video = Path(video_path)
    else:
        manifest = load_manifest(project_dir)
        relative = manifest.final_video_path or f"{DEFAULT_DRAFT_SUBDIR}/{DEFAULT_DRAFT_FILENAME}"
        video = project_dir / relative
    if not video.is_file():
        msg = f"draft video not found: {video} (run `studio assemble` first)"
        raise RuntimeError(msg)
    return video


def upload_draft(
    project_dir: Path,
    video_path: Path | None = None,
    *,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    poll_timeout: float = 120.0,
    poll_interval: float = 2.0,
) -> dict[str, Any]:
    """Upload the draft reel to the TikTok inbox and return publish + caption text.

    Raises :class:`TikTokAuthError` when authentication is missing/expired and
    :class:`TikTokAPIError` on any API failure or when the publish status does
    not confirm within ``poll_timeout`` seconds.
    """
    settings = settings or get_settings()
    video = resolve_draft_video(project_dir, video_path)
    manifest = load_manifest(project_dir)
    tokens = refresh_access_token_if_needed(settings, client=client)
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    video_size = video.stat().st_size
    if video_size == 0:
        raise TikTokAPIError(f"draft video is empty: {video}")
    chunk_size, total_chunks = chunk_plan(video_size)

    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        init_payload = _post_json(
            client,
            INIT_URL,
            headers,
            {
                "source_info": {
                    "source": "FILE_UPLOAD",
                    "video_size": video_size,
                    "chunk_size": chunk_size,
                    "total_chunk_count": total_chunks,
                }
            },
        )
        data = init_payload.get("data") or {}
        publish_id = data.get("publish_id")
        upload_url = data.get("upload_url")
        if not publish_id or not upload_url:
            raise TikTokAPIError("TikTok init response missing publish_id or upload_url")
        _upload_chunks(client, upload_url, video, video_size, chunk_size, total_chunks)
        status = _poll_until_success(client, headers, publish_id, poll_timeout, poll_interval)
    finally:
        if owned:
            client.close()

    return {
        "publish_id": publish_id,
        "status": status,
        "video_path": str(video),
        "title": manifest.title,
        "caption": manifest.caption,
        "hashtags": " ".join(manifest.hashtags),
        "cta_comment_question": manifest.cta_comment_question,
        "description_block": (
            f"{manifest.hook_text_overlay}\n\n{manifest.caption}\n\n"
            f"{manifest.cta_comment_question}\n\n{' '.join(manifest.hashtags)}"
        ),
        "aigc_reminder": AIGC_REMINDER,
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _split_redirect_uri(redirect_uri: str) -> tuple[str, int]:
    parsed = urlparse(redirect_uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8765
    return host, port


def _exchange_code(
    client: httpx.Client, settings: Settings, code: str, *, code_verifier: str | None = None
) -> dict[str, Any]:
    data = {
        "client_key": settings.tiktok_client_key,
        "client_secret": settings.tiktok_client_secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": settings.tiktok_redirect_uri,
    }
    if code_verifier:
        data["code_verifier"] = code_verifier
    return _token_payload_to_record(_post_form(client, TOKEN_URL, data))


def _token_payload_to_record(payload: dict[str, Any]) -> dict[str, Any]:
    # Real TikTok v2 OAuth returns the token JSON flat at the root; the wrapped
    # {"data": {...}} shape stays supported for backward compatibility.
    data = payload["data"] if isinstance(payload.get("data"), dict) else payload
    missing = [key for key in ("access_token", "refresh_token") if not data.get(key)]
    if missing:
        msg = f"TikTok token response missing: {', '.join(missing)}"
        raise TikTokAuthError(msg)
    now = time.time()
    record: dict[str, Any] = {
        "access_token": data["access_token"],
        "refresh_token": data["refresh_token"],
        "expires_at": now + float(data.get("expires_in", 86400)),
        "open_id": data.get("open_id", ""),
        "scope": data.get("scope", SCOPE),
    }
    if data.get("refresh_expires_in") is not None:
        record["refresh_expires_at"] = now + float(data["refresh_expires_in"])
    return record


def _load_tokens(settings: Settings) -> dict[str, Any] | None:
    path = settings.tiktok_token_file
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"corrupt TikTok token file {path}; run `studio auth-tiktok` again: {exc}"
        raise TikTokAuthError(msg) from exc
    if not isinstance(record, dict) or not record.get("access_token"):
        msg = f"invalid TikTok token file {path}; run `studio auth-tiktok` again"
        raise TikTokAuthError(msg)
    return record


def _save_tokens(settings: Settings, record: dict[str, Any]) -> None:
    path = settings.tiktok_token_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    # Tokens are secrets: owner-only read/write, and .gitignore covers the file.
    os.chmod(path, 0o600)


def _post_form(client: httpx.Client, url: str, data: dict[str, str]) -> dict[str, Any]:
    try:
        response = client.post(url, data=data)
    except httpx.HTTPError as exc:
        raise TikTokAPIError(f"TikTok request to {url} failed: {exc}") from exc
    return _decode(response, url)


def _post_json(
    client: httpx.Client, url: str, headers: dict[str, str], payload: dict[str, Any]
) -> dict[str, Any]:
    try:
        response = client.post(url, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise TikTokAPIError(f"TikTok request to {url} failed: {exc}") from exc
    return _decode(response, url)


def _decode(response: httpx.Response, url: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        msg = f"TikTok returned a non-JSON response from {url} (HTTP {response.status_code})"
        raise TikTokAPIError(msg, code=f"http_{response.status_code}") from exc
    if not isinstance(payload, dict):
        msg = f"TikTok returned an unexpected payload from {url}"
        raise TikTokAPIError(msg, code=f"http_{response.status_code}")
    error = payload.get("error")
    if isinstance(error, str):
        # OAuth2 v2 endpoints report flat errors — {"error": "invalid_grant",
        # "error_description": "..."} — but "ok"/"success" are legitimate answers.
        if error and error.lower() not in ("ok", "success"):
            description = str(payload.get("error_description") or error)
            msg = f"TikTok API error [{error}]: {description}"
            raise TikTokAPIError(msg, code=error)
    elif isinstance(error, dict):
        # TikTok answers a successful init with {"error": {"code": "ok",
        # "message": "OK"}}; only an HTTP failure or a real error code raises.
        code = str(error.get("code") or "")
        if response.status_code >= 400 or code.lower() not in ("", "none", "ok", "success"):
            code = code or f"http_{response.status_code}"
            message = str(error.get("message") or response.reason_phrase or "unknown error")
            raise TikTokAPIError(f"TikTok API error [{code}]: {message}", code=code)
    elif response.status_code >= 400:
        message = str(response.reason_phrase or "unknown error")
        msg = f"TikTok API error [http_{response.status_code}]: {message}"
        raise TikTokAPIError(msg, code=f"http_{response.status_code}")
    return payload


def _upload_chunks(
    client: httpx.Client,
    upload_url: str,
    video: Path,
    video_size: int,
    chunk_size: int,
    total_chunks: int,
) -> None:
    """PUT every chunk to the presigned ``upload_url`` with Content-Range.

    The first ``total_chunks - 1`` chunks are exactly ``chunk_size`` bytes
    and the LAST chunk carries the remainder up to EOF: TikTok's count is
    ``floor(video_size / chunk_size)``, so a chunk that stopped at a
    ``chunk_size`` boundary would leave the file tail un-uploaded.
    """
    with video.open("rb") as handle:
        for index in range(total_chunks):
            start = index * chunk_size
            if index == total_chunks - 1:
                end = video_size - 1  # last chunk carries the remainder
            else:
                end = start + chunk_size - 1
            handle.seek(start)
            body = handle.read(end - start + 1)
            try:
                response = client.put(
                    upload_url,
                    content=body,
                    headers={
                        "Content-Range": f"bytes {start}-{end}/{video_size}",
                        "Content-Type": "video/mp4",
                    },
                )
            except httpx.HTTPError as exc:
                raise TikTokAPIError(
                    f"chunk {index + 1}/{total_chunks} upload failed: {exc}"
                ) from exc
            if response.status_code >= 300:
                msg = (
                    f"chunk {index + 1}/{total_chunks} upload failed "
                    f"(HTTP {response.status_code})"
                )
                raise TikTokAPIError(msg, code=f"http_{response.status_code}")


def _poll_until_success(
    client: httpx.Client,
    headers: dict[str, str],
    publish_id: str,
    poll_timeout: float,
    poll_interval: float,
) -> str:
    """Poll ``status/fetch`` until the draft lands in the inbox (or timeout)."""
    deadline = time.monotonic() + poll_timeout
    last_status = "unknown"
    while True:
        payload = _post_json(client, STATUS_URL, headers, {"publish_id": publish_id})
        data = payload.get("data") or {}
        last_status = str(data.get("status") or "unknown")
        if last_status in SUCCESS_STATUSES:
            return last_status
        if "FAIL" in last_status:
            raise TikTokAPIError(f"TikTok publish failed with status {last_status}")
        if time.monotonic() >= deadline:
            msg = (
                f"TikTok publish status did not confirm within {poll_timeout:.0f}s "
                f"(last status: {last_status})"
            )
            raise TikTokAPIError(msg, code="poll_timeout")
        time.sleep(poll_interval)
