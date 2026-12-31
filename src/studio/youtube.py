"""Official YouTube Data API v3 integration (resumable uploads, httpx only).

Clean mirror of :mod:`studio.tiktok`: zero heavy SDKs (no
``google-api-python-client``), every network call accepts an injectable
``httpx.Client`` so tests run against ``httpx.MockTransport``.

Flow:
1. ``authenticate_youtube`` runs the OAuth2 authorization-code flow with a
    temporary loopback HTTP server on ``settings.youtube_redirect_uri`` and
    stores access + refresh tokens in ``settings.youtube_token_file``
    (chmod 0600, gitignored). ``access_type=offline`` + ``prompt=consent``
    make Google return a refresh token on the first consent.
2. ``refresh_access_token_if_needed`` renews an expired access token with
    ``grant_type=refresh_token``, PRESERVING the existing refresh token (the
    refresh response omits it unless Google rotates it).
3. ``upload_video`` resolves the video (explicit path > manifest
    ``final_video_path`` > ``05_output/draft.mp4``), initializes a RESUMABLE
    upload session (POST metadata -> ``Location`` header) and PUTs the video
    in ``CHUNK_SIZE`` chunks (multiples of 256 KB as YouTube requires),
    accepting 308 (Resume Incomplete) between chunks and 200/201 on the
    final one. The manifest's ``is_aigc`` flag is disclosed through the
    official ``containsSyntheticMedia`` status field.

Privacy defaults to ``private``: publishing (``public``/``unlisted``) is an
explicit human decision passed by the caller.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from studio.comfy import load_manifest
from studio.config import Settings, get_settings

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_INIT_URL = (
    "https://www.googleapis.com/upload/youtube/v3/videos"
    "?uploadType=resumable&part=snippet,status"
)
SCOPE = "https://www.googleapis.com/auth/youtube.upload"
#: YouTube resumable uploads require chunks that are multiples of 256 KB;
#: 8 MB is a safe, fast choice for short reels.
CHUNK_SIZE = 8 * 1024 * 1024
#: Valid ``privacyStatus`` values of the YouTube Data API v3.
VALID_PRIVACY = ("private", "unlisted", "public")
#: Access tokens are refreshed when less than this many seconds remain.
TOKEN_REFRESH_MARGIN = 60.0
DEFAULT_DRAFT_SUBDIR = "05_output"
DEFAULT_DRAFT_FILENAME = "draft.mp4"
HTTP_TIMEOUT = 120.0


class YouTubeError(RuntimeError):
    """Base error for every YouTube integration failure."""


class YouTubeAuthError(YouTubeError):
    """OAuth2/configuration problem (missing keys, failed auth, expired refresh)."""


class YouTubeAPIError(YouTubeError):
    """A YouTube API call failed (HTTP error or ``error`` object in the payload)."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def build_auth_url(settings: Settings | None = None, *, state: str | None = None) -> str:
    """OAuth2 authorization URL with the ``youtube.upload`` scope.

    ``access_type=offline`` + ``prompt=consent`` are mandatory: without them
    Google skips the refresh token and the integration could not upload
    unattended after the first access token expires.
    """
    settings = settings or get_settings()
    if not settings.youtube_client_id:
        msg = (
            "YOUTUBE_CLIENT_ID is not configured "
            "(copy .env.example to .env and fill it in)"
        )
        raise YouTubeAuthError(msg)
    params = {
        "client_id": settings.youtube_client_id,
        "redirect_uri": settings.youtube_redirect_uri,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state or secrets.token_urlsafe(16),
    }
    return f"{AUTH_URL}?{urlencode(params)}"


def authenticate_youtube(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    open_browser: bool = True,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Run the OAuth2 flow and persist the tokens; returns the token record.

    A temporary loopback HTTP server on ``settings.youtube_redirect_uri``
    catches the Google callback (the browser is opened unless
    ``open_browser=False``); the authorization code is exchanged at the token
    endpoint and the record is stored with owner-only permissions.
    """
    settings = settings or get_settings()
    state = secrets.token_urlsafe(16)
    auth_url = build_auth_url(settings, state=state)
    code = _authorize_local_server(settings, auth_url, state, open_browser, timeout)

    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        record = _exchange_code(client, settings, code)
    finally:
        if owned:
            client.close()
    _save_tokens(settings, record)
    return record


def refresh_access_token_if_needed(
    settings: Settings | None = None,
    *,
    client: httpx.Client | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Return valid tokens, refreshing the access token when it expired.

    The refresh response normally OMITS ``refresh_token`` (Google only rotates
    it in rare cases), so the existing one is preserved in the stored record.
    """
    settings = settings or get_settings()
    record = _load_tokens(settings)
    if record is None:
        msg = "no YouTube token found; run `studio auth-youtube` first"
        raise YouTubeAuthError(msg)
    if not force and float(record.get("expires_at", 0.0)) - time.time() > TOKEN_REFRESH_MARGIN:
        return record
    data = {
        "client_id": settings.youtube_client_id,
        "client_secret": settings.youtube_client_secret,
        "refresh_token": record["refresh_token"],
        "grant_type": "refresh_token",
    }
    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        payload = _post_form(client, TOKEN_URL, data)
        new_record = _token_payload_to_record(
            payload, previous_refresh_token=str(record["refresh_token"])
        )
    except YouTubeAPIError as exc:
        msg = f"YouTube token refresh failed (run `studio auth-youtube` again): {exc}"
        raise YouTubeAuthError(msg) from exc
    finally:
        if owned:
            client.close()
    _save_tokens(settings, new_record)
    return new_record


def resolve_upload_video(project_dir: Path, video_path: Path | None = None) -> Path:
    """Resolve the video to upload: explicit path, ``final_video_path`` or draft."""
    if video_path is not None:
        video = Path(video_path)
    else:
        manifest = load_manifest(project_dir)
        relative = manifest.final_video_path or f"{DEFAULT_DRAFT_SUBDIR}/{DEFAULT_DRAFT_FILENAME}"
        video = project_dir / relative
    if not video.is_file():
        msg = f"upload video not found: {video} (run `studio assemble` first)"
        raise YouTubeError(msg)
    return video


def upload_video(
    project_dir: Path,
    video_path: Path | None = None,
    *,
    privacy: str = "private",
    category_id: str = "1",
    publish_at: str | None = None,
    notify_subscribers: bool = True,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Upload the reel to YouTube via the resumable Data API v3 flow.

    Raises :class:`ValueError` for an invalid ``privacy`` value or a
    ``publish_at`` scheduled with a non-private privacy (YouTube API rule),
    :class:`YouTubeAuthError` when authentication is missing/expired and
    :class:`YouTubeAPIError` on any API failure.
    """
    if privacy not in VALID_PRIVACY:
        msg = f"privacy must be one of {', '.join(VALID_PRIVACY)} (got {privacy!r})"
        raise ValueError(msg)
    if publish_at is not None and privacy != "private":
        msg = "publishAt requires privacyStatus='private' (YouTube API rule)"
        raise ValueError(msg)
    settings = settings or get_settings()
    video = resolve_upload_video(project_dir, video_path)
    manifest = load_manifest(project_dir)
    tokens = refresh_access_token_if_needed(settings, client=client)
    video_size = video.stat().st_size
    if video_size == 0:
        raise YouTubeAPIError(f"upload video is empty: {video}")
    metadata = _build_video_metadata(
        manifest, privacy=privacy, category_id=category_id, publish_at=publish_at
    )
    init_url = UPLOAD_INIT_URL
    if not notify_subscribers:
        init_url = f"{init_url}&notifySubscribers=false"

    owned = client is None
    client = client or httpx.Client(timeout=HTTP_TIMEOUT)
    try:
        session_uri = _init_resumable(
            client, init_url, str(tokens["access_token"]), video_size, metadata
        )
        final_payload = _upload_chunks(client, session_uri, video, video_size)
    finally:
        if owned:
            client.close()

    video_id = str(final_payload.get("id") or "")
    if not video_id:
        raise YouTubeAPIError("YouTube final upload response missing the video id")
    return {
        "video_id": video_id,
        "url": f"https://youtu.be/{video_id}",
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "privacy_status": privacy,
        "contains_synthetic_media": bool(manifest.is_aigc),
        "title": manifest.title,
        "video_path": str(video),
    }


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _split_redirect_uri(redirect_uri: str) -> tuple[str, int]:
    parsed = urlparse(redirect_uri)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8766
    return host, port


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

    host, port = _split_redirect_uri(settings.youtube_redirect_uri)
    server = ThreadingHTTPServer((host, port), _CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if open_browser:
            webbrowser.open(auth_url)
        if not done.wait(timeout):
            msg = f"no YouTube authorization callback within {timeout:.0f}s"
            raise YouTubeAuthError(msg)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    if result.get("error"):
        msg = f"YouTube authorization failed: {result['error']}"
        raise YouTubeAuthError(msg)
    code = result.get("code")
    if not code:
        raise YouTubeAuthError("YouTube callback did not include an authorization code")
    if result.get("state") and result["state"] != state:
        raise YouTubeAuthError("YouTube callback state mismatch (possible CSRF)")
    return code


def _exchange_code(client: httpx.Client, settings: Settings, code: str) -> dict[str, Any]:
    data = {
        "client_id": settings.youtube_client_id,
        "client_secret": settings.youtube_client_secret,
        "code": code,
        "grant_type": "authorization_code",
        "redirect_uri": settings.youtube_redirect_uri,
    }
    return _token_payload_to_record(_post_form(client, TOKEN_URL, data))


def _token_payload_to_record(
    payload: dict[str, Any], *, previous_refresh_token: str | None = None
) -> dict[str, Any]:
    """Google token JSON is flat at the root (``access_token``, ``expires_in``, ...).

    ``refresh_token`` only arrives on the first consent (``access_type=offline``
    + ``prompt=consent``); refresh responses omit it unless Google rotates it,
    so ``previous_refresh_token`` is preserved when the response has none.
    """
    if not payload.get("access_token"):
        msg = "Google token response missing access_token"
        raise YouTubeAuthError(msg)
    refresh_token = payload.get("refresh_token") or previous_refresh_token
    if not refresh_token:
        msg = (
            "Google token response missing refresh_token; rerun `studio auth-youtube` "
            "and complete the consent screen (access_type=offline is required)"
        )
        raise YouTubeAuthError(msg)
    now = time.time()
    return {
        "access_token": payload["access_token"],
        "refresh_token": refresh_token,
        "expires_at": now + float(payload.get("expires_in", 3600)),
        "scope": payload.get("scope", SCOPE),
    }


def _load_tokens(settings: Settings) -> dict[str, Any] | None:
    path = settings.youtube_token_file
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        msg = f"corrupt YouTube token file {path}; run `studio auth-youtube` again: {exc}"
        raise YouTubeAuthError(msg) from exc
    if not isinstance(record, dict) or not record.get("access_token") or not record.get(
        "refresh_token"
    ):
        msg = f"invalid YouTube token file {path}; run `studio auth-youtube` again"
        raise YouTubeAuthError(msg)
    return record


def _save_tokens(settings: Settings, record: dict[str, Any]) -> None:
    path = settings.youtube_token_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    # Tokens are secrets: owner-only read/write, and .gitignore covers the file.
    os.chmod(path, 0o600)


def _post_form(client: httpx.Client, url: str, data: dict[str, str]) -> dict[str, Any]:
    try:
        response = client.post(url, data=data)
    except httpx.HTTPError as exc:
        raise YouTubeAPIError(f"YouTube request to {url} failed: {exc}") from exc
    return _decode(response, url)


def _decode(response: httpx.Response, url: str) -> dict[str, Any]:
    """Decode a Google JSON response, raising on HTTP or OAuth ``error`` payloads."""
    try:
        payload = response.json()
    except ValueError as exc:
        msg = f"YouTube returned a non-JSON response from {url} (HTTP {response.status_code})"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}") from exc
    if not isinstance(payload, dict):
        msg = f"YouTube returned an unexpected payload from {url}"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}")
    error = payload.get("error")
    if isinstance(error, str) and error:
        # Google OAuth2 errors are flat: {"error": "invalid_grant",
        # "error_description": "...", "error_uri": "..."}
        description = str(payload.get("error_description") or error)
        msg = f"YouTube API error [{error}]: {description}"
        raise YouTubeAPIError(msg, code=error)
    if response.status_code >= 400:
        message = str(payload.get("message") or response.reason_phrase or "unknown error")
        msg = f"YouTube API error [http_{response.status_code}]: {message}"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}")
    return payload


def _error_detail(response: httpx.Response) -> str:
    """Best-effort error message from a YouTube JSON error body."""
    try:
        payload = response.json()
    except ValueError:
        return response.reason_phrase or "no details"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if isinstance(error, str):
            return str(payload.get("error_description") or error)
        if payload.get("message"):
            return str(payload["message"])
    return response.reason_phrase or "unknown error"


def _init_resumable(
    client: httpx.Client,
    url: str,
    access_token: str,
    video_size: int,
    metadata: dict[str, Any],
) -> str:
    """POST the video metadata; YouTube answers the session URI in ``Location``."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "X-Upload-Content-Length": str(video_size),
        "X-Upload-Content-Type": "video/mp4",
    }
    try:
        response = client.post(url, json=metadata, headers=headers)
    except httpx.HTTPError as exc:
        raise YouTubeAPIError(f"YouTube resumable init failed: {exc}") from exc
    if response.status_code not in (200, 201):
        detail = _error_detail(response)
        msg = f"YouTube resumable init failed (HTTP {response.status_code}): {detail}"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}")
    location = response.headers.get("Location") or response.headers.get("location")
    if not location:
        raise YouTubeAPIError("YouTube resumable init response missing Location header")
    return location


def _upload_chunks(
    client: httpx.Client, session_uri: str, video: Path, video_size: int
) -> dict[str, Any]:
    """PUT every ``CHUNK_SIZE`` chunk; returns the final video resource.

    YouTube resumable uploads answer 308 (Resume Incomplete) for every
    intermediate chunk and 200/201 with the created video resource on the
    last one. ``Content-Range`` carries the inclusive byte span of each chunk
    over the total size (``bytes start-end/total``).
    """
    total_chunks = max(1, math.ceil(video_size / CHUNK_SIZE))
    with video.open("rb") as handle:
        for index in range(total_chunks):
            start = index * CHUNK_SIZE
            end = min(start + CHUNK_SIZE, video_size) - 1
            handle.seek(start)
            chunk = handle.read(end - start + 1)
            try:
                response = client.put(
                    session_uri,
                    content=chunk,
                    headers={"Content-Range": f"bytes {start}-{end}/{video_size}"},
                )
            except httpx.HTTPError as exc:
                raise YouTubeAPIError(
                    f"chunk {index + 1}/{total_chunks} upload failed: {exc}"
                ) from exc
            if response.status_code == 308:  # Resume Incomplete: keep going
                continue
            if response.status_code in (200, 201):
                return _decode_json(response, f"chunk {index + 1}/{total_chunks}")
            detail = _error_detail(response)
            msg = (
                f"chunk {index + 1}/{total_chunks} upload failed "
                f"(HTTP {response.status_code}): {detail}"
            )
            raise YouTubeAPIError(msg, code=f"http_{response.status_code}")
    raise YouTubeAPIError("chunked upload finished without a final response")


def _decode_json(response: httpx.Response, what: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        msg = f"YouTube returned a non-JSON response for {what} (HTTP {response.status_code})"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}") from exc
    if not isinstance(payload, dict):
        msg = f"YouTube returned an unexpected payload for {what}"
        raise YouTubeAPIError(msg, code=f"http_{response.status_code}")
    return payload


def _is_vertical(manifest: Any) -> bool:
    """A 9:16 reel (or a 16:9 letterboxed ``tiktok_frame``) is a YouTube Short."""
    return manifest.aspect_ratio == "9:16" or manifest.tiktok_frame


def _build_tags(manifest: Any) -> list[str]:
    tags = [tag.lstrip("#") for tag in manifest.hashtags if tag.strip("#")]
    if _is_vertical(manifest) and "Shorts" not in tags:
        tags.append("Shorts")
    return tags


def _build_description(manifest: Any) -> str:
    parts = [
        part
        for part in (
            manifest.hook_text_overlay,
            manifest.caption,
            manifest.cta_comment_question,
        )
        if part
    ]
    hashtags = [tag if tag.startswith("#") else f"#{tag}" for tag in manifest.hashtags]
    if _is_vertical(manifest) and not any(tag.lower() == "#shorts" for tag in hashtags):
        hashtags.append("#Shorts")
    if hashtags:
        parts.append(" ".join(hashtags))
    return "\n\n".join(parts)


def _build_video_metadata(
    manifest: Any, *, privacy: str, category_id: str, publish_at: str | None
) -> dict[str, Any]:
    snippet: dict[str, Any] = {
        "title": manifest.title[:100],  # YouTube title cap
        "description": _build_description(manifest),
        "tags": _build_tags(manifest),
        "categoryId": category_id,
    }
    status: dict[str, Any] = {
        "privacyStatus": privacy,
        "selfDeclaredMadeForKids": False,
        # Official AI-content disclosure driven by the manifest flag.
        "containsSyntheticMedia": bool(manifest.is_aigc),
    }
    if publish_at is not None:
        status["publishAt"] = publish_at
    return {"snippet": snippet, "status": status}