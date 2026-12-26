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
import re
import warnings
from dataclasses import dataclass
from difflib import SequenceMatcher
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
#: Browser User-Agent sent with every reference DOWNLOAD: fandom/wikia CDNs
#: 403 obvious bot UAs. ddgs.DDGS.images() takes no headers= parameter, so
#: the search calls stay bare and the UA rides on client.get() instead.
_WEB_REF_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
#: static.wikia.nocookie.net ALSO 403s requests without a fandom Referer
#: (levi_vs_beast_v3: the Beast Titan web photo came back 403 Forbidden), so
#: every download carries Referer + Accept alongside the browser UA.
_WEB_REF_HEADERS = {
    "User-Agent": _WEB_REF_USER_AGENT,
    "Referer": "https://www.fandom.com/",
    "Accept": "image/avif,image/webp,image/*,*/*;q=0.8",
}

# Page-based query: never answers HTTP 404 when there is no exact match.
_ANILIST_CHARACTERS_QUERY = """\
query ($name: String) {
  Page(page: 1, perPage: 5) {
    characters(search: $name) {
      name {
        full
        native
        alternative
      }
      media(perPage: 5) {
        nodes {
          title {
            romaji
            english
          }
        }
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
    character_contexts: dict[str, str] | None = None,
) -> list[RefResult]:
    """Fetch missing references for ``characters`` into ``00_refs/``; never overwrite.

    For each name: keep any existing reference untouched (settei sheet, numbered
    multi-angle photos or plain portrait — see :func:`find_character_refs`),
    otherwise try the Safebooru model sheet, then Jikan character pictures,
    then AniList -> Jikan single portraits, and finally a DuckDuckGo web image
    search. Every download is verified with Pillow; web-search hits must also
    pass the quality filter.

    ``context`` carries short series-title keywords (e.g. "Hunter x Hunter"):
    ambiguous names ("Kite") must never search alone when the series is
    known, and the AniList identity gate cross-checks candidate media titles
    against it. The Safebooru and Jikan steps ignore it.

    ``character_contexts`` (cross-anime support) maps character slugs to their
    canonical series title (``manifest.character_series``); when present it
    OVERRIDES ``context`` per character, so a crossover episode ("Gojo vs
    Saitama") resolves each character against its own canon instead of one
    global series. Characters missing from the map fall back to ``context``.
    """
    refs_dir = ensure_refs_dir(project_dir)
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=True)
    results: list[RefResult] = []
    try:
        for name in characters:
            slug = slugify_name(name)
            per_character = (character_contexts or {}).get(slug, "")
            results.append(
                _ensure_one(name, refs_dir, client, context=per_character or context)
            )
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
        ("anilist", lambda n, c: _fetch_anilist_image_url(n, c, context=context)),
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
    caller falls through cleanly to the next source; a 200 with an EMPTY body
    (rate limit, empty tag) is a silent skip — never a loud parse error.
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
        if not response.text.strip():
            # Rate-limited/empty tag: an empty body means "nothing here",
            # not a parse failure worth warning about.
            return None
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

    Empty when the character is not found (or only wrong-character entries
    match the name gate :func:`_jikan_entry_matches`) or has no pictures.
    The explicit 20.0s timeout matches the search endpoint (Jikan is slow
    but tolerant).
    """
    response = client.get(JIKAN_CHARACTERS_URL, params={"q": name}, timeout=20.0)
    response.raise_for_status()
    entries = response.json().get("data") or []
    mal_id = None
    for entry in entries:
        if (
            isinstance(entry, dict)
            and entry.get("mal_id")
            and _jikan_entry_matches(name, entry)
        ):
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
    """Search ladder for one character: full name, then given name only.

    ``"Ryomen Sukuna"`` -> ``["Ryomen Sukuna", "Ryomen"]`` (duplicates
    removed; single-word names are searched once). Surname-only retries were
    removed: a bare-surname search is exactly what surfaces same-series
    strangers (the levi_vs_beast_v2 defect accepted "Mikasa Ackerman" for
    "Levi Ackerman").
    """
    words = name.split()
    if not words:
        return []
    if len(words) == 1:
        return [words[0]]
    unique: list[str] = []
    for term in (name, words[0]):
        if term not in unique:
            unique.append(term)
    return unique


def _anilist_name_matches(target: str, candidate: str) -> bool:
    """Strict identity gate: does ``candidate`` name the SAME character?

    AniList/Jikan search happily returns same-series strangers: the
    levi_vs_beast_v2 defect accepted "Mikasa Ackerman" for "Levi Ackerman"
    because the surnames matched. Here the GIVEN name is a hard gate, and
    only then may surnames differ slightly (``SequenceMatcher`` ratio >= 0.6,
    which admits real spelling variants — "Zeke Jaeger" for "Zeke Yeager"
    scores 0.667 — while a shared surname alone is never identity). A
    single-token candidate counts only when it is the target's given name
    (truncated entries like "Levi"); a single-word target is ambiguous and
    matches exactly only.
    """
    target_words = [w for w in re.split(r"\s+", target.strip().lower()) if w]
    candidate_words = [w for w in re.split(r"\s+", candidate.strip().lower()) if w]
    if not target_words or not candidate_words:
        return False
    if target_words == candidate_words:
        return True
    if len(candidate_words) == 1 and candidate_words[0] == target_words[0]:
        return True  # truncated entry: "Levi" for target "Levi Ackerman"
    if len(target_words) == 1:
        return False  # ambiguous single-word target: exact match only (above)
    if target_words[0] not in candidate_words:
        return False  # different given name: never the same character
    return any(
        SequenceMatcher(None, target_words[1], word).ratio() >= 0.6
        for word in candidate_words[1:]
    )


def _media_matches_context(entry: dict, context: str) -> bool:
    """Does the entry's media title overlap the series ``context`` tokens?

    Guards against same-name characters from other franchises. Context/title
    tokens drop single letters ("x" in "Hunter x Hunter") and pure digits
    ("2011"); a title passes when it contains enough context tokens (2+ for a
    multi-word context, 1 for a single word). All payload shapes are read:
    the real AniList answer nests the MediaConnection under ``media`` with
    its entries under ``nodes`` (titles nested under ``title``); flattened
    fixtures keep ``romaji``/``english`` directly on the item. Entries
    without ``media`` and empty contexts FAIL OPEN (legacy payloads/mocks
    must not regress).
    """
    context_tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", context.lower())
        if len(token) > 1 and not token.isdigit()
    ]
    if not context_tokens:
        return True
    media = entry.get("media")
    if isinstance(media, dict):  # real AniList: media is a MediaConnection
        media = media.get("nodes")
    if not isinstance(media, list) or not media:
        return True  # no media info: fail open
    needed = 2 if len(context_tokens) > 1 else 1
    for item in media:
        if not isinstance(item, dict):
            continue
        title_sources = [item]
        title = item.get("title")
        if isinstance(title, dict):
            title_sources.append(title)
        for source in title_sources:
            for key in ("romaji", "english"):
                title_text = source.get(key)
                if not isinstance(title_text, str):
                    continue
                title_tokens = {
                    token
                    for token in re.split(r"[^a-z0-9]+", title_text.lower())
                    if len(token) > 1 and not token.isdigit()
                }
                shared = sum(1 for token in context_tokens if token in title_tokens)
                if shared >= needed:
                    return True
    return False


def _jikan_entry_matches(target: str, entry: dict) -> bool:
    """Name gate for one Jikan search entry (True when usable).

    Jikan search can return a same-series stranger; the strict identity gate
    (:func:`_anilist_name_matches`) rejects it. Parenthetical nicknames are
    stripped and "Family, Given" inverted order normalized. Entries without
    a usable ``name`` FAIL OPEN (sparse payloads and legacy mocks must not
    regress).
    """
    raw = entry.get("name")
    if not isinstance(raw, str) or not raw.strip():
        return True
    name = re.sub(r"\([^)]*\)", " ", raw).strip()
    if not name:
        return True
    if "," in name:  # "Family, Given" inverted order
        first, _, second = name.partition(",")
        first, second = first.strip(), second.strip()
        if first and second:
            name = f"{second} {first}"
    return _anilist_name_matches(target, name)


def _fetch_anilist_image_url(
    name: str, client: httpx.Client, *, context: str = ""
) -> str | None:
    """AniList GraphQL ``Page { characters(search: $name) }`` first large image.

    An empty page for the full name retries with the given name (e.g.
    "Ryomen"). Every candidate entry must pass the strict identity gate
    (:func:`_anilist_name_matches` over ``full``/``native``/``alternative``)
    and — when a series ``context`` is known — the media-title overlap check
    (:func:`_media_matches_context`): a same-series-but-different character
    (the levi_vs_beast_v2 defect) is never accepted. Network or timeout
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
            name_field = character.get("name")
            name_field = name_field if isinstance(name_field, dict) else {}
            alternative = name_field.get("alternative")
            names = [
                value
                for value in (
                    name_field.get("full"),
                    name_field.get("native"),
                    *(alternative if isinstance(alternative, list) else []),
                )
                if isinstance(value, str) and value
            ]
            if not any(_anilist_name_matches(name, value) for value in names):
                continue  # same-series stranger: never the target character
            if not _media_matches_context(character, context):
                continue  # same name, different franchise
            image = character.get("image") or {}
            url = image.get("large")
            if isinstance(url, str) and url:
                return url
    return None


def _fetch_jikan_image_url(name: str, client: httpx.Client) -> str | None:
    """Jikan API v4 ``/characters?q=<name>`` first result with a large image.

    Only entries passing the name gate (:func:`_jikan_entry_matches`) count:
    a same-series stranger is never the target character.
    """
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
        if not _jikan_entry_matches(name, entry):
            continue  # same-series stranger: never the target character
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


def _is_fandom_url(url: str) -> bool:
    """True when the URL belongs to a fandom/wiki host (preferred source)."""
    lowered = url.lower()
    return "static.wikia.nocookie.net" in lowered or "fandom.com" in lowered


def _web_candidate_urls(name: str, context: str) -> list[str]:
    """Deduped image URLs from two web searches, fandom hosts first.

    Query 1 combines the character name, the first words of the series
    context and ``wiki fandom anime`` — a bare name search is exactly what
    returns wrong characters; Query 2 is the classic :func:`_web_search_query`
    ladder. Fandom-hosted images merge before everything else (the most
    character-accurate source); per-query search failures warn and continue,
    so one flaky engine never kills the whole ladder.
    """
    seen: set[str] = set()
    fandom: list[str] = []
    others: list[str] = []

    def _collect(query: str) -> None:
        if not query.strip():
            return
        try:
            from ddgs import DDGS  # lazy: web fallback only

            # ddgs.DDGS.images() takes no headers= parameter: extra kwargs
            # are absorbed and dropped before the HTTP layer, so the browser
            # UA rides on the DOWNLOAD requests instead (see _WEB_REF_HEADERS).
            results = DDGS().images(query, max_results=_WEB_SEARCH_MAX_RESULTS)
        except Exception as exc:  # noqa: BLE001 -- ddgs errors, import failure, net...
            warnings.warn(f"web image search failed for '{query}': {exc}", stacklevel=3)
            return
        for result in results or []:
            if not isinstance(result, dict):
                continue
            url = result.get("image") or result.get("url")
            if not isinstance(url, str) or not url or url in seen:
                continue
            seen.add(url)
            (fandom if _is_fandom_url(url) else others).append(url)

    _collect(
        " ".join(
            part
            for part in (name, " ".join(context.split()[:4]), "wiki fandom anime")
            if part
        )
    )
    _collect(_web_search_query(name, context))
    return fandom + others


def search_web_ref_candidates(
    name: str,
    *,
    context: str = "",
    max_candidates: int = 3,
    client: httpx.Client | None = None,
    dest_dir: Path,
) -> list[Path]:
    """Download up to ``max_candidates`` quality-checked web images for ``name``.

    Public candidate source for the VLM identity reconciliation
    (:mod:`studio.vision`): unlike the curated API ladder, these images are
    NOT trusted — the caller judges them. Returns the saved paths in
    ``dest_dir`` (``cand_0.jpg``...), empty when nothing survives the quality
    filter. Failed or rejected URLs never shrink the total: the loop walks
    the merged candidates (capped at :data:`_WEB_SEARCH_MAX_RESULTS`) until
    ``max_candidates`` are saved. Owns and closes ``client`` when not supplied.
    """
    urls = _web_candidate_urls(name, context)[:_WEB_SEARCH_MAX_RESULTS]
    owns_client = client is None
    client = client or httpx.Client(timeout=15.0, follow_redirects=True)
    saved: list[Path] = []
    try:
        for url in urls:
            try:
                response = client.get(url, headers=_WEB_REF_HEADERS)
                response.raise_for_status()
                data = response.content
                _verify_image_bytes(data)
                if not _passes_ref_quality_filter(data):
                    continue
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"cand_{len(saved)}.jpg"
                dest.write_bytes(data)
                saved.append(dest)
                if len(saved) >= max_candidates:
                    break
            except (httpx.HTTPError, OSError, ValueError) as exc:
                warnings.warn(
                    f"web image download failed for '{name}': {exc}", stacklevel=2
                )
                continue
    finally:
        if owns_client:
            client.close()
    return saved


def _try_web_image_search(
    name: str,
    context: str,
    slug: str,
    refs_dir: Path,
    client: httpx.Client,
) -> RefResult | None:
    """Last-resort DuckDuckGo web image search -> ``<slug>.jpg``; None if unusable.

    Runs two searches (:func:`_web_candidate_urls`: a fandom-targeted query
    first, then the classic ``"<name> <context> anime official character"``
    ladder) and downloads the first of the first :data:`_WEB_SEARCH_MAX_RESULTS`
    merged candidates that passes Pillow verify AND
    :func:`_passes_ref_quality_filter`. The ``ddgs`` import is lazy: the
    package is only needed when every curated API source failed, and unit
    tests mock this function (or ``DDGS``) instead of hitting the network.
    """
    candidates = _web_candidate_urls(name, context)
    dest = refs_dir / f"{slug}.jpg"
    for url in candidates[:_WEB_SEARCH_MAX_RESULTS]:
        try:
            response = client.get(url, headers=_WEB_REF_HEADERS)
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