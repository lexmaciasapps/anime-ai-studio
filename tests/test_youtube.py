"""Offline tests for the YouTube Data API v3 integration (``studio.youtube``).

Everything runs against ``httpx.MockTransport`` + ``tmp_path``: no network,
no GPU, no real Google account. The resumable-upload flow (init POST ->
``Location`` session URI -> chunked PUTs with 308/201 semantics) is pinned
end to end, plus the OAuth token refresh rule (Google omits ``refresh_token``
on refresh responses and the stored one must survive) and the CLI/MCP/API
wiring.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from studio.config import Settings

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _manifest_dict(**overrides: Any) -> dict[str, Any]:
    """Minimal valid ProjectManifest dict (same shape as the Block 4 suite)."""
    scenes = []
    for scene_id in range(1, 5):
        narrated = scene_id in (1, 2)
        scenes.append(
            {
                "scene_id": scene_id,
                "duration_sec": 4.0,
                "narration_text": f"line {scene_id}" if narrated else "",
                "image_prompt": f"photorealistic dark rainy shibuya scene {scene_id} at night",
                "motion_prompt": "slow push in through the rain",
                "camera_movement": "static",
                "sfx_cue": "heavy rain, distant thunder",
                "image_status": "rendered",
                "clip_status": "rendered",
                "audio_status": "rendered" if narrated else "pending",
            }
        )
    data: dict[str, Any] = {
        "project_id": "yt_test",
        "title": "YouTube Test Reel",
        "language": "en",
        "target_duration_sec": 16.0,
        "hook_text_overlay": "Who survives Shibuya?",
        "caption": "A dark fantasy reel for the YouTube suite.",
        "hashtags": ["#anime", "#darkfantasy", "#shibuya"],
        "music_mood": "dark ambient cinematic",
        "cta_comment_question": "Who would win?",
        "characters": [],
        "character_profiles": {},
        "is_aigc": True,
        "scenes": scenes,
    }
    data.update(overrides)
    return data


def _youtube_project(
    tmp_path: Path,
    *,
    manifest_overrides: dict[str, Any] | None = None,
    video_bytes: bytes = b"x" * 200,
    valid_token: bool = True,
) -> tuple[Path, Settings, Path]:
    """Project dir with manifest + draft + token file; returns (dir, settings, token)."""
    project = tmp_path / "proj"
    (project / "05_output").mkdir(parents=True)
    if video_bytes is not None:
        (project / "05_output" / "draft.mp4").write_bytes(video_bytes)
    data = _manifest_dict(**(manifest_overrides or {}))
    (project / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    token_file = tmp_path / "yt_token.json"
    record: dict[str, Any] = {
        "access_token": "acc",
        "refresh_token": "ref1",
        "scope": "https://www.googleapis.com/auth/youtube.upload",
    }
    if valid_token:
        record["expires_at"] = time.time() + 3600
    else:
        record["expires_at"] = time.time() - 10  # already expired
    token_file.write_text(json.dumps(record), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        youtube_client_id="cid",
        youtube_client_secret="csec",
        youtube_token_file=token_file,
    )
    return project, settings, token_file


def _upload_client(
    *,
    video_id: str = "yt999",
    chunk_size: int | None = None,
) -> tuple[httpx.Client, dict[str, Any]]:
    """MockTransport simulating the resumable flow; records every request.

    ``chunk_size`` controls the 308-vs-201 script: the first ``chunk_size - 1``
    PUTs answer 308 (Resume Incomplete) and the last one 201 with the video
    resource. The init POST answers 200 with the session URI in ``Location``.
    """
    state: dict[str, Any] = {
        "init_requests": [],
        "put_ranges": [],
        "put_count": 0,
        "token_posts": [],
    }
    session_uri = "https://upload.example/session/abc"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and "oauth2.googleapis.com/token" in url:
            state["token_posts"].append(dict(request.content and {}))
            return httpx.Response(200, json={"access_token": "fresh", "expires_in": 3600})
        if request.method == "POST" and "upload/youtube/v3/videos" in url:
            state["init_requests"].append(
                {
                    "url": url,
                    # Keep the httpx Headers object: its lookup is
                    # case-insensitive (dict() would lowercase the keys).
                    "headers": request.headers,
                    "body": json.loads(request.content),
                }
            )
            return httpx.Response(200, headers={"Location": session_uri})
        if request.method == "PUT":
            state["put_count"] += 1
            state["put_ranges"].append(request.headers["Content-Range"])
            # With an explicit chunk_size, the first chunk_size-1 PUTs answer
            # 308; the default (None) is a single-chunk upload -> immediate 201.
            remaining = chunk_size is not None and state["put_count"] < chunk_size
            if remaining:
                return httpx.Response(308)
            return httpx.Response(201, json={"id": video_id, "kind": "youtube#video"})
        raise AssertionError(f"unexpected {request.method} {url}")

    return httpx.Client(transport=httpx.MockTransport(handler)), state


# ---------------------------------------------------------------------------
# 1. OAuth2 authorization URL
# ---------------------------------------------------------------------------


def test_build_auth_url_params() -> None:
    from urllib.parse import parse_qs, urlparse

    from studio import youtube

    settings = Settings(_env_file=None, youtube_client_id="cid123")
    url = youtube.build_auth_url(settings, state="st1")
    assert url.startswith(youtube.AUTH_URL)
    # The scope is percent-encoded by urlencode, so parse the query instead
    # of substring-matching the raw scope string.
    params = parse_qs(urlparse(url).query)
    assert params["client_id"] == ["cid123"]
    assert params["response_type"] == ["code"]
    assert params["scope"] == [youtube.SCOPE]
    # access_type=offline + prompt=consent are what make Google hand out a
    # refresh token; without them unattended uploads die after the first hour.
    assert params["access_type"] == ["offline"]
    assert params["prompt"] == ["consent"]
    assert params["state"] == ["st1"]
    assert params["redirect_uri"] == [settings.youtube_redirect_uri]


def test_build_auth_url_requires_client_id() -> None:
    from studio import youtube

    settings = Settings(_env_file=None, youtube_client_id="")
    with pytest.raises(youtube.YouTubeAuthError, match="YOUTUBE_CLIENT_ID"):
        youtube.build_auth_url(settings)


# ---------------------------------------------------------------------------
# 2. Token refresh (Google omits refresh_token on refresh responses)
# ---------------------------------------------------------------------------


def test_refresh_preserves_refresh_token_when_google_omits_it(tmp_path: Path) -> None:
    from studio import youtube

    _project, settings, token_file = _youtube_project(tmp_path, valid_token=False)
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        # Google's refresh response has NO refresh_token unless it rotates.
        return httpx.Response(200, json={"access_token": "fresh", "expires_in": 3600})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = youtube.refresh_access_token_if_needed(settings, client=client)

    assert record["access_token"] == "fresh"
    assert record["refresh_token"] == "ref1"  # preserved, not dropped
    # The stored file on disk carries the refreshed access token.
    on_disk = json.loads(token_file.read_text(encoding="utf-8"))
    assert on_disk["access_token"] == "fresh"
    assert on_disk["refresh_token"] == "ref1"
    # The refresh POST used the refresh_token grant.
    assert b"grant_type=refresh_token" in seen[0]
    assert b"refresh_token=ref1" in seen[0]


def test_refresh_skipped_while_token_is_still_valid(tmp_path: Path) -> None:
    from studio import youtube

    _project, settings, _token_file = _youtube_project(tmp_path, valid_token=True)

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no HTTP call expected while the token is valid")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = youtube.refresh_access_token_if_needed(settings, client=client)
    assert record["access_token"] == "acc"


def test_refresh_missing_token_raises_auth_error(tmp_path: Path) -> None:
    from studio import youtube

    _project, settings, _token_file = _youtube_project(tmp_path)
    settings.youtube_token_file = tmp_path / "does_not_exist.json"
    with pytest.raises(youtube.YouTubeAuthError, match="auth-youtube"):
        youtube.refresh_access_token_if_needed(settings)


def test_refresh_invalid_grant_maps_to_auth_error(tmp_path: Path) -> None:
    from studio import youtube

    _project, settings, _token_file = _youtube_project(tmp_path, valid_token=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "Token has been expired or revoked.",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(youtube.YouTubeAuthError, match="auth-youtube"):
        youtube.refresh_access_token_if_needed(settings, client=client)


# ---------------------------------------------------------------------------
# 3. Resumable upload flow
# ---------------------------------------------------------------------------


def test_upload_single_chunk_flow(tmp_path: Path) -> None:
    from studio import youtube

    video_bytes = b"y" * 100
    project, settings, _token_file = _youtube_project(tmp_path, video_bytes=video_bytes)
    client, state = _upload_client(video_id="yt123")

    result = youtube.upload_video(project, settings=settings, client=client)

    assert result["video_id"] == "yt123"
    assert result["url"] == "https://youtu.be/yt123"
    assert result["studio_url"] == "https://studio.youtube.com/video/yt123/edit"
    assert result["privacy_status"] == "private"
    assert result["contains_synthetic_media"] is True  # manifest is_aigc=True
    assert result["title"] == "YouTube Test Reel"
    assert result["video_path"].endswith("05_output/draft.mp4")

    # Init POST: metadata + resumable headers.
    assert len(state["init_requests"]) == 1
    init = state["init_requests"][0]
    assert init["headers"]["Authorization"] == "Bearer acc"
    assert init["headers"]["X-Upload-Content-Length"] == "100"
    assert init["headers"]["X-Upload-Content-Type"] == "video/mp4"
    body = init["body"]
    assert body["snippet"]["title"] == "YouTube Test Reel"
    assert body["snippet"]["categoryId"] == "1"
    assert body["status"]["privacyStatus"] == "private"
    assert body["status"]["selfDeclaredMadeForKids"] is False
    assert body["status"]["containsSyntheticMedia"] is True
    assert "publishAt" not in body["status"]  # only present when scheduled

    # Single chunk: one PUT covering the whole file.
    assert state["put_ranges"] == ["bytes 0-99/100"]


def test_upload_multi_chunk_308_then_201(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from studio import youtube

    # Shrink the chunk size so the multi-chunk path is exercised offline with
    # a tiny file (the 256 KB multiple is a YouTube-side requirement, not an
    # invariant the code enforces).
    monkeypatch.setattr(youtube, "CHUNK_SIZE", 100)
    video_bytes = b"z" * 250  # 3 chunks: 100 + 100 + 50
    project, settings, _token_file = _youtube_project(tmp_path, video_bytes=video_bytes)
    client, state = _upload_client(video_id="ytmulti", chunk_size=3)

    result = youtube.upload_video(project, settings=settings, client=client)

    assert result["video_id"] == "ytmulti"
    # Inclusive byte spans over the total size; the last chunk ends at total-1.
    assert state["put_ranges"] == [
        "bytes 0-99/250",
        "bytes 100-199/250",
        "bytes 200-249/250",
    ]
    assert state["put_count"] == 3


def test_upload_invalid_privacy_raises_value_error(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path)
    with pytest.raises(ValueError, match="privacy must be one of"):
        youtube.upload_video(project, privacy="secret", settings=settings)


def test_publish_at_requires_private_privacy(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path)
    with pytest.raises(ValueError, match="publishAt requires"):
        youtube.upload_video(
            project, privacy="public", publish_at="2026-01-01T00:00:00Z", settings=settings
        )


def test_publish_at_flows_into_status(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path)
    client, state = _upload_client()
    youtube.upload_video(
        project,
        privacy="private",
        publish_at="2026-06-01T12:00:00Z",
        settings=settings,
        client=client,
    )
    assert state["init_requests"][0]["body"]["status"]["publishAt"] == "2026-06-01T12:00:00Z"


def test_contains_synthetic_media_false_when_not_aigc(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(
        tmp_path, manifest_overrides={"is_aigc": False}
    )
    client, state = _upload_client()
    result = youtube.upload_video(project, settings=settings, client=client)
    assert result["contains_synthetic_media"] is False
    assert state["init_requests"][0]["body"]["status"]["containsSyntheticMedia"] is False


def test_vertical_manifest_adds_shorts_tag_and_hashtag(tmp_path: Path) -> None:
    from studio import youtube

    # Default aspect_ratio is 9:16 -> vertical -> Shorts tag + #Shorts hashtag.
    project, settings, _token_file = _youtube_project(tmp_path)
    client, state = _upload_client()
    youtube.upload_video(project, settings=settings, client=client)
    body = state["init_requests"][0]["body"]
    assert "Shorts" in body["snippet"]["tags"]
    assert "#Shorts" in body["snippet"]["description"]


def test_widescreen_manifest_has_no_shorts_markers(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(
        tmp_path,
        manifest_overrides={"aspect_ratio": "16:9", "tiktok_frame": False},
    )
    client, state = _upload_client()
    youtube.upload_video(project, settings=settings, client=client)
    body = state["init_requests"][0]["body"]
    assert "Shorts" not in body["snippet"]["tags"]
    assert "#Shorts" not in body["snippet"]["description"]


def test_tiktok_frame_widescreen_still_counts_as_vertical(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(
        tmp_path,
        manifest_overrides={"aspect_ratio": "16:9", "tiktok_frame": True},
    )
    client, state = _upload_client()
    youtube.upload_video(project, settings=settings, client=client)
    body = state["init_requests"][0]["body"]
    assert "Shorts" in body["snippet"]["tags"]
    assert "#Shorts" in body["snippet"]["description"]


def test_notify_subscribers_false_appends_query_param(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path)
    client, state = _upload_client()
    youtube.upload_video(project, settings=settings, client=client, notify_subscribers=False)
    assert "notifySubscribers=false" in state["init_requests"][0]["url"]


def test_missing_video_raises_youtube_error(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path, video_bytes=b"")
    # video_bytes=b"" still writes the file; remove it to simulate no draft.
    (project / "05_output" / "draft.mp4").unlink()
    with pytest.raises(youtube.YouTubeError, match="assemble"):
        youtube.upload_video(project, settings=settings)


def test_empty_video_raises_api_error(tmp_path: Path) -> None:
    from studio import youtube

    project, settings, _token_file = _youtube_project(tmp_path, video_bytes=b"")
    with pytest.raises(youtube.YouTubeAPIError, match="empty"):
        youtube.upload_video(project, settings=settings)


# ---------------------------------------------------------------------------
# 4. CLI wiring: `studio upload --platform ...` + `studio auth-youtube`
# ---------------------------------------------------------------------------


def _fake_tiktok_result() -> dict[str, Any]:
    return {
        "publish_id": "pub_1",
        "status": "SEND_TO_USER_INBOX",
        "video_path": "05_output/draft.mp4",
        "title": "YouTube Test Reel",
        "caption": "cap",
        "hashtags": "#anime",
        "cta_comment_question": "Who would win?",
        "aigc_reminder": "Keep the AIGC label enabled.",
        "description_block": "desc",
    }


def test_cli_upload_platform_youtube_prints_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from studio import cli

    project, settings, _token_file = _youtube_project(tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_upload(project_dir, video, **kwargs):
        calls.append({"project_dir": project_dir, "video": video, **kwargs})
        return {
            "video_id": "yt999",
            "url": "https://youtu.be/yt999",
            "studio_url": "https://studio.youtube.com/video/yt999/edit",
            "privacy_status": kwargs["privacy"],
            "contains_synthetic_media": True,
            "title": "YouTube Test Reel",
            "video_path": str(project_dir / "05_output" / "draft.mp4"),
        }

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.youtube, "upload_video", fake_upload)
    result = CliRunner().invoke(
        cli.app,
        [
            "upload",
            str(project),
            "--platform",
            "youtube",
            "--privacy",
            "unlisted",
            "--category",
            "22",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "YouTube upload complete" in result.output
    assert "yt999" in result.output
    assert "unlisted" in result.output
    assert len(calls) == 1
    assert calls[0]["privacy"] == "unlisted"
    assert calls[0]["category_id"] == "22"
    assert calls[0]["publish_at"] is None
    assert calls[0]["settings"] is settings


def test_cli_upload_platform_all_runs_tiktok_then_youtube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from studio import cli

    project, settings, _token_file = _youtube_project(tmp_path)
    order: list[str] = []

    def fake_tiktok(project_dir, video, **kwargs):
        order.append("tiktok")
        return _fake_tiktok_result()

    def fake_youtube(project_dir, video, **kwargs):
        order.append("youtube")
        return {
            "video_id": "yt1",
            "url": "https://youtu.be/yt1",
            "studio_url": "https://studio.youtube.com/video/yt1/edit",
            "privacy_status": "private",
            "contains_synthetic_media": True,
            "title": "YouTube Test Reel",
            "video_path": str(project_dir / "05_output" / "draft.mp4"),
        }

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.tiktok, "upload_draft", fake_tiktok)
    monkeypatch.setattr(cli.youtube, "upload_video", fake_youtube)
    result = CliRunner().invoke(cli.app, ["upload", str(project), "--platform", "all"])
    assert result.exit_code == 0, result.output
    assert order == ["tiktok", "youtube"]
    assert "TikTok draft uploaded" in result.output
    assert "YouTube upload complete" in result.output


def test_cli_upload_default_platform_is_tiktok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from studio import cli

    project, settings, _token_file = _youtube_project(tmp_path)
    called: list[str] = []

    def fake_tiktok(project_dir, video, **kwargs):
        called.append("tiktok")
        return _fake_tiktok_result()

    def fake_youtube(project_dir, video, **kwargs):
        called.append("youtube")  # must NOT happen on the default platform
        return {}

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.tiktok, "upload_draft", fake_tiktok)
    monkeypatch.setattr(cli.youtube, "upload_video", fake_youtube)
    result = CliRunner().invoke(cli.app, ["upload", str(project)])
    assert result.exit_code == 0, result.output
    assert called == ["tiktok"]


def test_cli_upload_youtube_auth_error_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from studio import cli, youtube

    project, settings, _token_file = _youtube_project(tmp_path)

    def fake_upload(project_dir, video, **kwargs):
        raise youtube.YouTubeAuthError("no YouTube token found")

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.youtube, "upload_video", fake_upload)
    result = CliRunner().invoke(cli.app, ["upload", str(project), "--platform", "youtube"])
    assert result.exit_code == 1
    assert "studio auth-youtube" in result.output


def test_cli_auth_youtube_command_registered() -> None:
    from studio import cli

    commands = {command.name for command in cli.app.registered_commands}
    assert "auth-youtube" in commands
    assert "auth-tiktok" in commands


# ---------------------------------------------------------------------------
# 5. MCP wiring: `upload_youtube` tool
# ---------------------------------------------------------------------------


def _mcp_projects(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    from studio import mcp_server

    projects = tmp_path / "projects"
    project = projects / "ep1"
    project.mkdir(parents=True)
    (project / "manifest.json").write_text(json.dumps(_manifest_dict()), encoding="utf-8")
    monkeypatch.setattr(
        mcp_server, "get_settings", lambda: Settings(_env_file=None, projects_dir=projects)
    )
    return projects


def test_mcp_registers_upload_youtube() -> None:
    import asyncio

    from studio import mcp_server

    tools = asyncio.run(mcp_server.server.list_tools())
    names = {tool.name for tool in tools}
    assert "upload_youtube" in names
    assert "upload_draft" in names


def test_mcp_upload_youtube_rejects_video_outside_projects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="inside"):
        mcp_server.upload_youtube("ep1", video=str(outside))


def test_mcp_upload_youtube_forwards_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from studio import mcp_server

    _mcp_projects(monkeypatch, tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_upload(project_dir, video, **kwargs):
        calls.append({"project_dir": project_dir, "video": video, **kwargs})
        return {"video_id": "yt1"}

    monkeypatch.setattr(mcp_server.youtube, "upload_video", fake_upload)
    result = mcp_server.upload_youtube(
        "ep1", privacy="unlisted", category_id="22", publish_at="2026-01-01T00:00:00Z"
    )
    assert result == {"video_id": "yt1"}
    assert len(calls) == 1
    assert calls[0]["privacy"] == "unlisted"
    assert calls[0]["category_id"] == "22"
    assert calls[0]["publish_at"] == "2026-01-01T00:00:00Z"
    assert calls[0]["video"] is None
    assert calls[0]["project_dir"].name == "ep1"