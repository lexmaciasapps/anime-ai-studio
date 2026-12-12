"""Automatic anime reference fetching into ``projects/<id>/00_refs/``.

For every character in the manifest, fetch a clean portrait: AniList GraphQL first,
Jikan API v4 as fallback. Existing files — including images placed manually by the
user — are NEVER overwritten. Every download is verified with Pillow
(``Image.verify()``) before being kept, so corrupt bytes never reach the pipeline.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image as PILImage

from studio.schemas import slugify_name

ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"
JIKAN_CHARACTERS_URL = "https://api.jikan.moe/v4/characters"
REFS_DIRNAME = "00_refs"

# Page-based query: never answers HTTP 404 when there is no exact match.
_ANILIST_CHARACTERS_QUERY = """\
query ($name: String) {
  Page(page: 1, perPage: 5) {
    characters(search: $name) {
      name {
        full
        native
      }
      image {
        large
      }
    }
  }
}
"""


@dataclass(frozen=True)
class RefResult:
    """Outcome for one character reference."""

    name: str
    slug: str
    status: str  # "kept" | "downloaded" | "failed"
    path: Path | None = None
    source: str | None = None  # "anilist" | "jikan"
    detail: str = ""


def ensure_refs_dir(project_dir: Path) -> Path:
    """Create (once) and return the project's ``00_refs/`` directory."""
    refs_dir = Path(project_dir) / REFS_DIRNAME
    refs_dir.mkdir(parents=True, exist_ok=True)
    return refs_dir


def ensure_character_refs(
    characters: list[str],
    project_dir: Path,
    *,
    client: httpx.Client | None = None,
) -> list[RefResult]:
    """Fetch missing references for ``characters`` into ``00_refs/``; never overwrite.

    For each name: keep any existing ``00_refs/<slug>.jpg|.png`` untouched, otherwise
    try AniList then Jikan, download to ``00_refs/<slug>.jpg`` and verify with Pillow.
    """
    refs_dir = ensure_refs_dir(project_dir)
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True)
    results: list[RefResult] = []
    try:
        for name in characters:
            results.append(_ensure_one(name, refs_dir, client))
    finally:
        if owns_client:
            client.close()
    return results


def _existing_ref(refs_dir: Path, slug: str) -> Path | None:
    for ext in (".jpg", ".png"):
        candidate = refs_dir / f"{slug}{ext}"
        if candidate.is_file():
            return candidate
    return None


def _ensure_one(name: str, refs_dir: Path, client: httpx.Client) -> RefResult:
    slug = slugify_name(name)
    existing = _existing_ref(refs_dir, slug)
    if existing is not None:
        return RefResult(
            name,
            slug,
            "kept",
            path=existing,
            detail="reference already present; kept untouched",
        )
    for source, fetch in (
        ("anilist", _fetch_anilist_image_url),
        ("jikan", _fetch_jikan_image_url),
    ):
        try:
            url = fetch(name, client)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            warnings.warn(
                f"{source} lookup failed for '{name}': {exc}", stacklevel=2
            )
            url = None
        if not url:
            continue
        dest = refs_dir / f"{slug}.jpg"
        try:
            _download_image(client, url, dest)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            warnings.warn(
                f"download from {source} failed for '{name}': {exc}", stacklevel=2
            )
            continue
        return RefResult(
            name,
            slug,
            "downloaded",
            path=dest,
            source=source,
            detail=f"fetched from {source}",
        )
    return RefResult(
        name,
        slug,
        "failed",
        detail="no usable portrait found on AniList or Jikan",
    )


def _anilist_search_terms(name: str) -> list[str]:
    """Search ladder for one character: full name, then last word, then first word.

    ``"Ryomen Sukuna"`` -> ``["Ryomen Sukuna", "Sukuna", "Ryomen"]`` (duplicates
    removed; single-word names are searched once).
    """
    words = name.split()
    if not words:
        return []
    if len(words) == 1:
        return [words[0]]
    unique: list[str] = []
    for term in (name, words[-1], words[0]):
        if term not in unique:
            unique.append(term)
    return unique


def _fetch_anilist_image_url(name: str, client: httpx.Client) -> str | None:
    """AniList GraphQL ``Page { characters(search: $name) }`` first large image.

    An empty page for the full name automatically retries with the last word
    (e.g. "Sukuna") and then the first word (e.g. "Ryomen"). Network or timeout
    errors propagate so the caller falls through cleanly to Jikan.
    """
    for term in _anilist_search_terms(name):
        response = client.post(
            ANILIST_GRAPHQL_URL,
            json={"query": _ANILIST_CHARACTERS_QUERY, "variables": {"name": term}},
        )
        response.raise_for_status()
        payload = response.json()
        page = (payload.get("data") or {}).get("Page") or {}
        characters = page.get("characters") or []
        if not isinstance(characters, list):
            continue
        for character in characters:
            if not isinstance(character, dict):
                continue
            image = character.get("image") or {}
            url = image.get("large")
            if isinstance(url, str) and url:
                return url
    return None


def _fetch_jikan_image_url(name: str, client: httpx.Client) -> str | None:
    """Jikan API v4 ``/characters?q=<name>`` first result with a large image."""
    # Explicit 20.0s timeout: Jikan is slow but tolerant; a short timeout here
    # would abort the fallback chain on otherwise valid responses.
    response = client.get(JIKAN_CHARACTERS_URL, params={"q": name}, timeout=20.0)
    response.raise_for_status()
    payload = response.json()
    entries = payload.get("data") or []
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        images = (entry.get("images") or {}).get("jpg") or {}
        url = images.get("large_image_url")
        if isinstance(url, str) and url:
            return url
    return None


def _download_image(client: httpx.Client, url: str, dest: Path) -> None:
    response = client.get(url)
    response.raise_for_status()
    data = response.content
    _verify_image_bytes(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _verify_image_bytes(data: bytes) -> None:
    """Raise ``ValueError`` when the bytes are not a valid image (Pillow verify)."""
    try:
        with PILImage.open(io.BytesIO(data)) as image:
            image.verify()
    except Exception as exc:  # UnidentifiedImageError, truncation, format errors...
        raise ValueError(f"downloaded reference is not a valid image ({exc})") from exc