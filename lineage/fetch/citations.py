"""Citations in plain text, such as text extracted from a PDF.

PDF text has no links, so citations are recovered from the text itself:

- the reference list is found under a "References" (or similar) heading and
  split into entries, keeping line breaks so entries can be told apart;
- numbered citations ``[3]``, ``[2, 5]``, ``[4-6]`` point to numbered entries;
- author-year citations ``(Chiang et al., 2024)`` and ``Chiang et al. (2024)``
  point to the single entry with that first author and year.

Each cited entry becomes a ``[@L<n>]`` marker; ``links[n]`` is the entry's
DOI or arXiv URL when it contains one, otherwise ``ref:<entry text>``, which
the corpus resolves only if the tracer follows that citation. Anything
ambiguous is left uncited rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .web import best_link

REF_HEADING = re.compile(
    r"^(?:\d+\.?\s*|[A-Z]\.?\s+)?(references|bibliography|works cited|literature cited|reference list|"
    r"references and notes|cited literature)\s*:?\s*$",
    re.I,
)
AFTER_REFS = re.compile(r"^(?:appendix|appendices|supplementary (?:material|information)|"
                        r"a\.?\s+[A-Z][a-z]+(?:\s+[A-Za-z]+){0,6})\s*$", re.I)
_YEAR = re.compile(r"\b((?:19|20)\d\d)([a-z]?)\b")
_NAME = r"[A-Z][A-Za-z'’\-]+(?:\s(?:van|von|de|der|da|del|le|la)\s[A-Z][A-Za-z'’\-]+)?"
_SECOND = rf"(?:\s+et\s+al\.?|\s+(?:and|&)\s+{_NAME})?"
_PAREN_PART = re.compile(rf"({_NAME}){_SECOND},?\s+((?:19|20)\d\d[a-z]?)")
_NARRATIVE = re.compile(rf"\b({_NAME}){_SECOND}\s+\(((?:19|20)\d\d[a-z]?)\)")
_NUMBERED = re.compile(r"\[(\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*)\]")
_ENTRY_START_AUTHOR = re.compile(rf"^(?:{_NAME},\s+[A-Z]|{_NAME}\s+[A-Z][a-z]+(?:,|\s+and\b)|{_NAME}\.\s)")


@dataclass
class Entry:
    text: str
    number: Optional[int] = None
    surname: str = ""
    year: str = ""  # with suffix letter, e.g. 2023b


def unwrap(raw: str) -> str:
    """Join lines broken inside paragraphs; keep blank-line paragraph breaks."""
    text = re.sub(r"-\n(?=[a-z])", "", raw)
    text = re.sub(r"(?<![.!?:\n])\n(?!\n)", " ", text)
    return text.strip()


def split_references(raw: str) -> tuple[str, Optional[str]]:
    """(body, reference section) of a document; the section keeps its line breaks.

    Uses the last references heading, so a table of contents is not mistaken
    for it. Text after the list that starts an appendix goes back to the body.
    """
    lines = raw.splitlines()
    heads = [i for i, l in enumerate(lines) if REF_HEADING.match(l.strip())]
    if not heads:
        return raw, None
    start = heads[-1]
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if AFTER_REFS.match(lines[j].strip()):
            end = j
            break
    body = "\n".join(lines[:start] + lines[end:])
    return body, "\n".join(lines[start + 1 : end])


def parse_entries(section: str) -> list[Entry]:
    lines = [l.strip() for l in section.splitlines() if l.strip()]
    bracket = [i for i, l in enumerate(lines) if re.match(r"^\[\d{1,3}\]", l)]
    dotted = [i for i, l in enumerate(lines) if re.match(r"^\d{1,3}\.\s+\S", l)]
    entries: list[Entry] = []
    if len(bracket) >= 2:
        entries = _numbered(lines, bracket, r"^\[(\d{1,3})\]\s*")
    elif len(dotted) >= 3:
        entries = _numbered(lines, dotted, r"^(\d{1,3})\.\s+")
    else:
        current: list[str] = []
        for line in lines:
            prev_done = not current or re.search(r"[.)]$", current[-1])
            if current and prev_done and _ENTRY_START_AUTHOR.match(line):
                entries.append(Entry(" ".join(current)))
                current = []
            current.append(line)
        if current:
            entries.append(Entry(" ".join(current)))
    for e in entries:
        e.text = re.sub(r"-\s(?=[a-z])", "", e.text)  # hyphenated line breaks
        if m := _YEAR.search(e.text):
            e.year = m.group(1) + m.group(2)
        if m := re.match(rf"\s*({_NAME})", e.text):
            e.surname = m.group(1).casefold()
    return entries


def _numbered(lines: list[str], starts: list[int], pattern: str) -> list[Entry]:
    out = []
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else len(lines)
        m = re.match(pattern, lines[i])
        out.append(Entry(" ".join([lines[i][m.end():]] + lines[i + 1 : j]), number=int(m.group(1))))
    return out


def _expand(spec: str) -> list[int]:
    nums = []
    for part in re.split(r"\s*,\s*", spec):
        if m := re.match(r"(\d+)\s*[–\-]\s*(\d+)$", part):
            a, b = int(m.group(1)), int(m.group(2))
            if 0 < b - a <= 30:
                nums += list(range(a, b + 1))
        elif part.strip().isdigit():
            nums.append(int(part))
    return nums


def mark(body: str, entries: list[Entry], links: list[str]) -> str:
    """Add a citation marker for each in-text citation that matches one entry."""
    index = {u: i for i, u in enumerate(links)}

    def marker(e: Entry) -> str:
        link = best_link([], e.text) or "ref:" + e.text[:600]
        if link not in index:
            index[link] = len(links)
            links.append(link)
        return f"[@L{index[link]}]"

    numbered = {e.number: e for e in entries if e.number is not None}
    if numbered:
        def num(m: re.Match) -> str:
            ns = _expand(m.group(1))
            if not ns or any(n not in numbered for n in ns):
                return m.group(0)  # not a citation (or not one we can resolve)
            return " " + " ".join(marker(numbered[n]) for n in ns)
        return _NUMBERED.sub(num, body)

    by_key: dict[tuple[str, str], list[Entry]] = {}
    for e in entries:
        if e.surname and e.year:
            by_key.setdefault((e.surname, e.year), []).append(e)

    def lookup(name: str, year: str) -> Optional[Entry]:
        found = by_key.get((name.casefold(), year), [])
        return found[0] if len(found) == 1 else None

    def paren(m: re.Match) -> str:
        found = [e for p in m.group(1).split(";") if (pm := _PAREN_PART.search(p))
                 and (e := lookup(pm.group(1), pm.group(2)))]
        return m.group(0) + "".join(" " + marker(e) for e in found)

    body = re.sub(r"\(([^()]*\b(?:19|20)\d\d[a-z]?[^()]*)\)", paren, body)

    def narrative(m: re.Match) -> str:
        e = lookup(m.group(1), m.group(2))
        return m.group(0) + (" " + marker(e) if e else "")

    return _NARRATIVE.sub(narrative, body)


def process(raw: str) -> tuple[str, list[str]]:
    """Plain text (line breaks intact) -> (text with citation markers, links)."""
    body, section = split_references(raw)
    links: list[str] = []
    text = unwrap(body)
    if section:
        entries = parse_entries(section)
        if entries:
            text = mark(text, entries, links)
    return text, links
