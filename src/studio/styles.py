"""Numeric style bibles: quantitative cinematography recipes for the Director.

A style bible is a markdown file of NUMERIC cinematography rules (focal
lengths, light temperatures, key:fill ratios, grade values, motion speeds)
that the Director must honor in every ``image_prompt`` and ``motion_prompt``.
Bundled bibles live in ``assets/styles/`` (resolved from the repository root,
next to ``assets/music/`` and ``assets/sfx/``); a custom bible is any markdown
file path. The manifest records the bible used in ``style_bible`` so a reel
can be re-created with the exact same quantitative look.
"""

from __future__ import annotations

from pathlib import Path

#: Bundled style bibles live here, relative to the repository root.
STYLES_SUBDIR = Path("assets") / "styles"

#: Repository root: src/studio/styles.py -> src/studio -> src -> root.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def styles_dir() -> Path:
    """Directory holding the bundled style bibles (``assets/styles/``)."""
    return _REPO_ROOT / STYLES_SUBDIR


def list_style_bibles() -> list[str]:
    """Names (without ``.md``) of the bundled style bibles, sorted."""
    directory = styles_dir()
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.md"))


def load_style_bible(name: str | None) -> str | None:
    """Resolve a style bible NAME or PATH to its markdown content.

    ``None``, the empty string and ``"none"`` (any case) mean "no bible" and
    return ``None``. An existing file path returns that file's content.
    Anything else is looked up as a bundled bible name in ``assets/styles/``
    (``<name>.md``); an unknown name raises ``ValueError`` listing the
    available bibles instead of silently ignoring the request.
    """
    if name is None:
        return None
    stripped = name.strip()
    if not stripped or stripped.lower() == "none":
        return None
    candidate = Path(stripped).expanduser()
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    bundled = styles_dir() / f"{stripped}.md"
    if bundled.is_file():
        return bundled.read_text(encoding="utf-8")
    available = ", ".join(list_style_bibles()) or "(none installed)"
    msg = f"unknown style bible {name!r} (available: {available})"
    raise ValueError(msg)


def style_bible_prompt_block(style_bible: str | None) -> str | None:
    """The NUMERIC STYLE BIBLE prompt block for a bible name/path, or None.

    Shared by the local Director and the Gemini director prompt builders so
    every route injects the SAME quantitative contract: resolve ``style_bible``
    (name, file path, ``"none"``/empty -> None) and wrap the loaded content in
    the directive block the Director must honor in every ``image_prompt`` and
    ``motion_prompt``. Raises :func:`load_style_bible`'s ``ValueError`` for an
    unknown name — a typo'd bible must fail loudly, never silently vanish.
    """
    content = load_style_bible(style_bible)
    if content is None:
        return None
    return (
        "NUMERIC STYLE BIBLE — every image_prompt and motion_prompt MUST honor "
        "these QUANTITATIVE rules (focal lengths, light temperatures, key:fill "
        "ratios, grade values, motion speeds). Vague adjectives without a "
        "number are NOT enough: translate every rule below into the prompts, "
        "scene by scene:\n"
        f"{content.strip()}"
    )