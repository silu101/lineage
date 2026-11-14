"""Turn an image, a carousel (a folder of slides) or a video into a document.

Each slide (or each on-screen caption of a video) becomes one or more
paragraphs. Posts rarely link their sources; they name them ("Source: IEA,
2024"). Source lines are taken out of the claim text and become citations:

- a DOI, arXiv id or URL in the line (also a bare "iea.org/reports/..." as OCR
  reads it) is used directly;
- otherwise the named source is kept as a reference entry, which the corpus
  tries to match (Crossref, with the usual title-and-year check) only if the
  tracer follows it. A short name such as "IEA 2024" will usually stay
  unmatched and be reported as such.

A slide's own sources apply to its sentences. A slide without any uses the
post's general sources (for example a final "Sources" slide) and any links
the user supplied with ``--source``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from ..fetch.web import best_link
from ..parser import split_sentences
from .ocr import OcrEngine
from .video import Caption, fmt_time, read_video

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

SOURCE_LINE = re.compile(r"^\s*(?:sources?|data|via|references?|credits?)\s*[:\-–—]\s*(.+)$", re.I | re.S)
SOURCE_INLINE = re.compile(r"\s*\(?\b(?:sources?|data|via)\s*:\s*([^)]+)\)?\s*$", re.I)
BARE_URL = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:org|com|gov|edu|int|net|io|ai|co|uk|eu|de|fr|info)(?:/[^\s,;)]*)?)", re.I)


def is_media_path(arg: str) -> bool:
    p = Path(arg)
    if p.is_file():
        return p.suffix.lower() in MEDIA_EXTENSIONS
    return p.is_dir() and any(f.suffix.lower() in IMAGE_EXTENSIONS for f in p.iterdir()) \
        and not (p / "sources.json").exists()


def _natural(p: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


def _paragraphs(text: str) -> list[str]:
    """OCR blocks as paragraphs, re-joining a sentence the OCR split across blocks
    (a block not ending a sentence, followed by one starting in lower case)."""
    out: list[str] = []
    for par in re.split(r"\n\s*\n", fix_ocr(text)):
        par = re.sub(r"\s+", " ", par).strip()
        if not par:
            continue
        if out and not re.search(r"[.!?:]$", out[-1]) and par[0].islower():
            out[-1] += " " + par
        else:
            out.append(par)
    return out


def fix_ocr(text: str) -> str:
    """Common OCR confusions that matter for matching claims to sources."""
    # "Al" for "AI" (lower-case l for capital I) when a lower-case word follows, so names
    # such as "Al Gore" are left alone.
    return re.sub(r"\bAl\b(?=\s+[a-z])", "AI", text)


def _is_noise(text: str) -> bool:
    """Handles, hashtags, page numbers and fragments too short to be a claim."""
    words = [w for w in text.split() if not w.startswith(("@", "#"))]
    return len(words) < 3 and not any(ch.isdigit() for ch in text) or not words


def source_link(text: str) -> str:
    """A URL for a named source, or ``ref:<text>`` to be matched later."""
    text = text.strip().strip(".")
    link = best_link([], text)
    if link:
        return link.rstrip(".,;)")
    if m := BARE_URL.search(text):
        return "https://" + m.group(1).rstrip(".,;)")
    return "ref:" + text


def split_sources(par: str) -> tuple[str, list[str]]:
    """(claim text, named sources) for one paragraph."""
    if m := SOURCE_LINE.match(par):
        return "", [s for s in re.split(r"\s*(?:;|\n|\|)\s*", m.group(1)) if s.strip()]
    if m := SOURCE_INLINE.search(par):
        return par[: m.start()].strip(), [s for s in re.split(r"\s*;\s*", m.group(1)) if s.strip()]
    return par, []


def units_from(path: Path, engine: OcrEngine, every: float = 2.0) -> tuple[str, list[tuple[str, str]], list[str], list[float]]:
    """(kind, [(label, text)], uncertain words, confidences) for an image, folder or video."""
    if path.is_dir():
        files = sorted((f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS), key=_natural)
        kind = "carousel" if len(files) > 1 else "image post"
    elif path.suffix.lower() in VIDEO_EXTENSIONS:
        caps: list[Caption] = read_video(path, engine, every=every)
        return ("video", [(f"{fmt_time(c.start)}–{fmt_time(c.end)}", c.text) for c in caps],
                [w for c in caps for w in c.uncertain], [c.confidence for c in caps if c.confidence is not None])
    else:
        files, kind = [path], "image post"
    units, uncertain, confs = [], [], []
    for n, f in enumerate(files, 1):
        r = engine.read(f)
        units.append((f"slide {n}" if len(files) > 1 else f.name, r.text))
        uncertain += r.uncertain
        if r.mean_confidence is not None:
            confs.append(r.mean_confidence)
    return kind, units, uncertain, confs


def load_post(path: Path | str, engine: OcrEngine, user_sources: Optional[list[str]] = None,
              every: float = 2.0) -> dict:
    """Read a post and return document data in the corpus's format (text with [@L<n>] markers)."""
    path = Path(path)
    kind, units, uncertain, confs = units_from(path, engine, every)
    links: list[str] = []
    index: dict[str, int] = {}

    def ref(link: str) -> int:
        if link not in index:
            index[link] = len(links)
            links.append(link)
        return index[link]

    parsed = []  # (label, [claim paragraphs], [source links found on this unit])
    general: list[str] = []
    for label, text in units:
        claims, found = [], []
        for par in _paragraphs(text):
            if not par:
                continue
            body, named = split_sources(par)
            found += [source_link(s) for s in named]
            if body and _is_noise(body):
                body = ""
            if body:
                found += ["https://" + u for u in BARE_URL.findall(body) if "/" in u]
                claims.append(body)
        if found and not claims:
            general += found  # a slide that only lists sources applies to the whole post
        parsed.append((label, claims, found))
    extra = [source_link(s) for s in (user_sources or [])]

    paragraphs = []
    for label, claims, found in parsed:
        cites = list(dict.fromkeys((found or general) + extra))
        marks = " ".join(f"[@L{ref(c)}]" for c in cites)
        for body in claims:
            if not re.search(r"[.!?]$", body):
                body += "."
            sents = []
            for s in split_sentences(body):
                sents.append(f"{s[:-1]} {marks}{s[-1]}" if marks and s[-1] in ".!?" else f"{s} {marks}".strip())
            paragraphs.append(" ".join(sents))
    return {
        "url": path.resolve().as_uri(), "title": path.name, "kind": kind, "text": "\n\n".join(paragraphs),
        "links": links, "text_scope": "ocr", "uncertain": sorted(set(uncertain)),
        "found_via": [f"ocr:{engine.name}"], "units": [{"label": lb, "text": tx} for lb, tx in units],
        "mean_confidence": round(sum(confs) / len(confs), 1) if confs else None,
    }
