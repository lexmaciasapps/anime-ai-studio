"""Automatic anime reference fetching into ``projects/<id>/00_refs/``.

For every character in the manifest, fetch official artwork with a settei-first
chain: Safebooru model sheet (``<slug>_settei.jpg``), then Jikan character
pictures (up to 3 distinct angles as ``<slug>_1/2/3.jpg``), then the AniList ->
Jikan single-portrait fallback (``<slug>.jpg``), and finally — when every
curated API source fails — a DuckDuckGo web image search (``ddgs``, no API
key) gated by a Pillow quality filter. Existing files — including images
placed manually by the user — are NEVER overwritten. Every download is
verified with Pillow (``Image.verify()``) before being kept, so corrupt bytes
never reach the pipeline.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image as PILImage
from PIL import ImageStat

from studio.schemas import slugify_name

ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"
JIKAN_CHARACTERS_URL = "https://api.jikan.moe/v4/characters"
JIKAN_PICTURES_URL = "https://api.jikan.moe/v4/characters/{mal_id}/pictures"
SAFEBOORU_DAPI_URL = "https://safebooru.org/index.php"
REFS_DIRNAME = "00_refs"

# Every reference file family shares these extensions. ``find_character_refs``
# probes exact filename patterns only, so cast portraits (``<slug>_real.*``)
# can never be picked up as references.
_REF_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Safebooru tag ladder for the model-sheet search: ``model_sheet`` first, then
# the Japanese production term ``settei``. The tag pair is joined with a
# literal "+" (the danbooru-family dapi tag separator).
_SAFEBOORU_TAG_SUFFIXES = ("model_sheet", "settei")
_SAFEBOORU_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

# Quality gate for the untrusted web-image search step (Pillow-measured, the
# only ladder step that may pull arbitrary bytes off the open web; the curated
# Safebooru/Jikan/AniList sources keep their verify-only path). Rejects
# thumbnails, extreme panoramas/squares and near-black/near-white frames so a
# bad search hit never becomes a casting reference.
_WEB_REF_MIN_SIDE_PX = 256
_WEB_REF_MIN_ASPECT = 0.35
_WEB_REF_MAX_ASPECT = 2.5
_WEB_REF_MIN_LUMA = 10.0
_WEB_REF_MAX_LUMA = 248.0
#: Only the first N search results are tried (each download costs a request).
_WEB_SEARCH_MAX_RESULTS = 6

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
    source: str | None = None  # "safebooru" | "jikan-pictures" | "anilist" | "jikan" | "web"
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
    context: str = "",
) -> list[RefResult]:
    """Fetch missing references for ``characters`` into ``00_refs/``; never overwrite.

    For each name: keep any existing reference untouched (settei sheet, numbered
    multi-angle photos or plain portrait — see :func:`find_character_refs`),
    otherwise try the Safebooru model sheet, then Jikan character pictures,
    then AniList -> Jikan single portraits, and finally a DuckDuckGo web image
    search. Every download is verified with Pillow; web-search hits must also
    pass the quality filter.

    ``context`` carries short series-title keywords (e.g. "Hunter x Hunter")
    for the web-search step: ambiguous names ("Kite") must never search alone
    when the series is known. It is ignored by the curated API sources.
    """
    refs_dir = ensure_refs_dir(project_dir)
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True)
    results: list[RefResult] = []
    try:
        for name in characters:
            results.append(_ensure_one(name, refs_dir, client, context=context))
    finally:
        if owns_client:
            client.close()
    return results


def find_character_refs(refs_dir: Path, slug: str) -> list[Path]:
    """Return the on-disk reference images for one character, best first.

    Priority: the official settei/turnaround sheet ``<slug>_settei.*`` first
    (alone or alongside other photos), then numbered multi-angle photos
    ``<slug>_1.*`` / ``_2.*`` / ``_3.*`` in numeric order, then the plain
    ``<slug>.*`` portrait. At most 3 paths are returned. Cast portraits
    (``<slug>_real.*``) are structurally excluded: only exact filename
    patterns are probed, so ``_real`` files can never match.
    """
    refs_dir = Path(refs_dir)
    selected: list[Path] = []
    selected += _ref_files(refs_dir, slug, "_settei")
    for index in (1, 2, 3):
        selected += _ref_files(refs_dir, slug, f"_{index}")
    selected += _ref_files(refs_dir, slug, "")
    return selected[:3]


def _ref_files(refs_dir: Path, slug: str, suffix: str) -> list[Path]:
    """Existing ``<slug><suffix>.<ext>`` files, sorted on disk."""
    found: list[Path] = []
    for extension in _REF_EXTENSIONS:
        candidate = refs_dir / f"{slug}{suffix}{extension}"
        if candidate.is_file():
            found.append(candidate)
    return sorted(found)


def _ensure_one(
    name: str, refs_dir: Path, client: httpx.Client, *, context: str = ""
) -> RefResult:
    slug = slugify_name(name)
    existing = find_character_refs(refs_dir, slug)
    if existing:
        return RefResult(
            name,
            slug,
            "kept",
            path=existing[0],
            detail="reference already present; kept untouched",
        )
    for attempt in (_try_safebooru_settei, _try_jikan_pictures):
        result = attempt(name, slug, refs_dir, client)
        if result is not None:
            return result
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
    # Last resort: DuckDuckGo web image search (no API key). Only reached when
    # every curated API source failed; hits pass verify + quality filter.
    result = _try_web_image_search(name, context, slug, refs_dir, client)
    if result is not None:
        return result
    return RefResult(
        name,
        slug,
        "failed",
        detail="no usable artwork found on Safebooru, Jikan, AniList or web search",
    )


def _try_safebooru_settei(
    name: str, slug: str, refs_dir: Path, client: httpx.Client
) -> RefResult | None:
    """Safebooru model sheet -> ``<slug>_settei.jpg``; None when nothing usable."""
    try:
        url = _fetch_safebooru_settei_url(name, client)
        if not url:
            return None
        dest = refs_dir / f"{slug}_settei.jpg"
        _download_image(client, url, dest)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        warnings.warn(f"safebooru model sheet failed for '{name}': {exc}", stacklevel=2)
        return None
    return RefResult(
        name,
        slug,
        "downloaded",
        path=dest,
        source="safebooru",
        detail="fetched official model sheet from safebooru",
    )


def _fetch_safebooru_settei_url(name: str, client: httpx.Client) -> str | None:
    """Safebooru dapi: highest-resolution original for ``<tag> model_sheet``.

    The tag is the slug-normalized character name (``"Itachi Uchiha"`` ->
    ``itachi_uchiha``); ``model_sheet`` is tried first, then ``settei``. A
    non-JSON response (Safebooru error pages) raises ``ValueError`` so the
    caller falls through cleanly to the next source.
    """
    tag = slugify_name(name)
    for suffix in _SAFEBOORU_TAG_SUFFIXES:
        # The tag pair must stay a literal "+" on the wire: danbooru-family
        # dapi decodes it as the tag separator.
        url = (
            f"{SAFEBOORU_DAPI_URL}?page=dapi&s=post&q=index&json=1&limit=100"
            f"&tags={tag}+{suffix}"
        )
        response = client.get(url)
        response.raise_for_status()
        payload = response.json()
        posts = payload if isinstance(payload, list) else [payload]
        candidates: list[tuple[int, str]] = []
        for post in posts:
            if not isinstance(post, dict):
                continue
            file_url = post.get("file_url")
            if not isinstance(file_url, str) or not file_url:
                continue
            if Path(file_url).suffix.lower() not in _SAFEBOORU_IMAGE_EXTENSIONS:
                continue
            try:
                pixels = int(post.get("width") or 0) * int(post.get("height") or 0)
            except (TypeError, ValueError):
                pixels = 0
            candidates.append((pixels, file_url))
        if candidates:
            return max(candidates)[1]
    return None


def _try_jikan_pictures(
    name: str, slug: str, refs_dir: Path, client: httpx.Client
) -> RefResult | None:
    """Jikan character pictures -> up to 3 ``<slug>_1/2/3.jpg`` multi-angles."""
    try:
        urls = _fetch_jikan_picture_urls(name, client)
    except (httpx.HTTPError, OSError, ValueError) as exc:
        warnings.warn(
            f"jikan pictures lookup failed for '{name}': {exc}", stacklevel=2
        )
        return None
    if not urls:
        return None
    paths: list[Path] = []
    for index, url in enumerate(urls, start=1):
        dest = refs_dir / f"{slug}_{index}.jpg"
        try:
            _download_image(client, url, dest)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            warnings.warn(
                f"jikan picture {index} download failed for '{name}': {exc}",
                stacklevel=2,
            )
            continue
        paths.append(dest)
    if not paths:
        return None
    return RefResult(
        name,
        slug,
        "downloaded",
        path=paths[0],
        source="jikan-pictures",
        detail=f"fetched {len(paths)} multi-angle pictures from jikan",
    )


def _fetch_jikan_picture_urls(name: str, client: httpx.Client) -> list[str]:
    """Jikan v4: character search -> mal_id -> up to 3 distinct picture URLs.

    Empty when the character is not found or has no pictures. The explicit
    20.0s timeout matches the search endpoint (Jikan is slow but tolerant).
    """
    response = client.get(JIKAN_CHARACTERS_URL, params={"q": name}, timeout=20.0)
    response.raise_for_status()
    entries = response.json().get("data") or []
    mal_id = None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("mal_id"):
            mal_id = entry["mal_id"]
            break
    if mal_id is None:
        return []
    response = client.get(JIKAN_PICTURES_URL.format(mal_id=mal_id), timeout=20.0)
    response.raise_for_status()
    pictures = response.json().get("data") or []
    urls: list[str] = []
    for picture in pictures:
        if not isinstance(picture, dict):
            continue
        jpg = picture.get("jpg") or {}
        url = jpg.get("url") or jpg.get("large_url") or jpg.get("small_url")
        if isinstance(url, str) and url and url not in urls:
            urls.append(url)
        if len(urls) >= 3:
            break
    return urls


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


def _web_search_query(name: str, context: str) -> str:
    """Query for the web-image ladder step: ``"<name> <context> anime official character"``.

    ``context`` carries short series-title keywords (e.g. "Hunter x Hunter")
    so ambiguous names ("Kite") never search alone when the series is known.
    Only the first 4 context words are kept: a long title would drown the
    character name in search noise.
    """
    keywords = context.split()[:4]
    parts = [name, *keywords, "anime", "official", "character"]
    return " ".join(parts)


def _passes_ref_quality_filter(data: bytes) -> bool:
    """Pillow quality gate for untrusted web-search images (True when usable).

    Rejects: a min side below 256 px (thumbnails), an aspect ratio below 0.35
    or above 2.5 (extreme panoramas/squares), and a mean luma below 10 or
    above 248 (near-black/near-white frames). Invalid bytes fail closed.
    """
    try:
        with PILImage.open(io.BytesIO(data)) as image:
            width, height = image.size
            if min(width, height) < _WEB_REF_MIN_SIDE_PX:
                return False
            aspect = width / height if height else 0.0
            if aspect < _WEB_REF_MIN_ASPECT or aspect > _WEB_REF_MAX_ASPECT:
                return False
            luma = ImageStat.Stat(image.convert("L")).mean[0]
    except Exception:  # noqa: BLE001 -- corrupt bytes, bad format, zero dims...
        return False
    return _WEB_REF_MIN_LUMA <= luma <= _WEB_REF_MAX_LUMA


def _try_web_image_search(
    name: str,
    context: str,
    slug: str,
    refs_dir: Path,
    client: httpx.Client,
) -> RefResult | None:
    """Last-resort DuckDuckGo web image search -> ``<slug>.jpg``; None if unusable.

    Queries ``"<name> <context> anime official character"`` (:func:`_web_search_query`)
    and downloads the first of the first :data:`_WEB_SEARCH_MAX_RESULTS` results
    that passes Pillow verify AND :func:`_passes_ref_quality_filter`. The
    ``ddgs`` import is lazy: the package is only needed when every curated API
    source failed, and unit tests mock this function (or ``DDGS``) instead of
    hitting the network.
    """
    query = _web_search_query(name, context)
    try:
        from ddgs import DDGS  # lazy: web fallback only

        results = DDGS().images(query)
    except Exception as exc:  # noqa: BLE001 -- ddgs errors, import failure, net...
        warnings.warn(f"web image search failed for '{name}': {exc}", stacklevel=2)
        return None
    dest = refs_dir / f"{slug}.jpg"
    for result in results[:_WEB_SEARCH_MAX_RESULTS]:
        if not isinstance(result, dict):
            continue
        url = result.get("image") or result.get("url")
        if not isinstance(url, str) or not url:
            continue
        try:
            response = client.get(url)
            response.raise_for_status()
            data = response.content
            _verify_image_bytes(data)
            if not _passes_ref_quality_filter(data):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            warnings.warn(
                f"web image download failed for '{name}': {exc}", stacklevel=2
            )
            continue
        return RefResult(
            name,
            slug,
            "downloaded",
            path=dest,
            source="web",
            detail=f"fetched from web image search ({url})",
        )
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