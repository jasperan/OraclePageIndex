"""Rows -> section tree -> passages.

The author already wrote the best index of a document: its headings. They are recovered from the
PDF's own bookmarks when it has them and from typography when it does not. No model is involved,
so the tree is reproducible and costs nothing.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import reduce

import pymupdf

from .layout import Box, Row, read_layout

PASSAGE_CHARS = 1400
_MAX_TITLE = 320  # risk factors are titled with whole sentences

_PART = re.compile(r"^part\s+([ivx]+|\d+)\b", re.I)
_ITEM = re.compile(r"^(item|chapter|article|appendix|section)\s+(\d+|[a-z])[a-z]?\b", re.I)
_NOTE = re.compile(r"^note\s+\d+", re.I)
_DECIMAL = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+\S")
_NOT_HEADING = re.compile(
    r"^(?:(?:three|six|nine|twelve|fiscal)?\s*(?:years?|months|quarters?) end|\(?in (?:millions|thousands)|as of |total\b|"
    r"continued\b|page\b|\(continued|(?:figure|fig\.|table|algorithm)\s+\d)|[,;:]$",
    re.I,
)


_UNIT = re.compile(r"\bin (?:thousands|millions|billions)\b", re.I)
_COLUMN_DATES = re.compile(  # "Year Ended", "Jan 26, 2025 | Jan 28, 2024", "2024 | Change | 2023"
    r"^(?:(?:(?:three|six|nine|twelve|fiscal|years?|months|quarters?|ended|as|of|and|change|"
    r"(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*|\d{1,2}|(?:19|20)\d\d|[$%])[\s,.|]*)++)$",
    re.I,
)


@dataclass(slots=True)
class Passage:
    """A page-bound run of text: the unit that is searched, linked to entities and cited."""

    page: int
    text: str
    boxes: list[Box]  # as fractions of the page, so they fit a rendering of any size


@dataclass(slots=True)
class Section:
    title: str
    depth: int  # 0 = top level
    start_page: int
    end_page: int
    parent: int | None = None  # index into Outline.sections
    passages: list[Passage] = field(default_factory=list)


@dataclass(slots=True)
class Outline:
    sections: list[Section]
    page_count: int
    source: str  # "bookmarks", "typography" or "pages"
    labels: list[str]  # the page number printed on each page, "" where there is none
    unread: list[int]  # pages without a text layer

    def headings(self, title: str) -> list[str]:
        """The path to each section, such as ``Annual report > Item 7 > Gross margin``."""
        paths: list[str] = []
        for s in self.sections:  # parents come before their children
            above = title[:200] if s.parent is None else paths[s.parent]
            paths.append(f"{above} > {s.title[:200]}")
        return paths


@dataclass(slots=True)
class _Heading:
    at: int  # index of its first row
    rows: int  # rows it spans
    title: str
    rank: tuple


def read_outline(doc: pymupdf.Document) -> Outline:
    layout = read_layout(doc)
    rows = layout.rows
    if not rows:
        raise ValueError("No text layer found. Scanned PDFs need OCR first (try `ocrmypdf in.pdf out.pdf`).")

    _label_tables(rows)

    headings, source = _from_bookmarks(doc, rows), "bookmarks"
    if len(headings) < 3:
        headings, source = _from_typography(rows, doc.page_count), "typography"
    if len(headings) < 3 and doc.page_count > 2:
        headings, source = [], "pages"
    sections = _build_sections(rows, headings, doc.page_count)
    sizes = [page.rect for page in doc]
    for section in sections:
        for passage in section.passages:
            w, h = sizes[passage.page - 1].width, sizes[passage.page - 1].height
            passage.boxes = [
                (round(a / w, 4), round(b / h, 4), round(c / w, 4), round(d / h, 4)) for a, b, c, d in passage.boxes
            ]
    return Outline(sections, doc.page_count, source, layout.labels, layout.unread)


# -- headings ----------------------------------------------------------------------------------


def _from_bookmarks(doc: pymupdf.Document, rows: list[Row]) -> list[_Heading]:
    first_row: dict[int, int] = {}
    for i, row in enumerate(rows):
        first_row.setdefault(row.page, i)

    headings: list[_Heading] = []
    floor = 0  # bookmarks are in reading order, so each search starts after the previous hit
    for level, title, page in doc.get_toc(simple=True):
        title = " ".join(title.split())
        if page not in first_row or not title:
            continue
        start = max(first_row[page], floor)
        key = _squash(title)
        at, span = start, 0
        for i in range(start, len(rows)):
            if rows[i].page != page:
                break
            # A printed heading may add its number ("3.2 Attention") or wrap onto a second row.
            joined = _squash(rows[i].text)
            wrapped = joined + _squash(rows[i + 1].text) if i + 1 < len(rows) else joined
            if joined.endswith(key) and len(joined) <= len(key) + 8:
                at, span = i, 1
                break
            if wrapped.endswith(key) and len(wrapped) <= len(key) + 8:
                at, span = i, 2
                break
        headings.append(_Heading(at, span, title, (level,)))
        floor = at + span
    return headings


def _from_typography(rows: list[Row], page_count: int) -> list[_Heading]:
    body_size, body_bold = _body_style(rows)
    contents = _contents_pages(rows, page_count)

    headings: list[_Heading] = []
    i = 0
    while i < len(rows):
        row = rows[i]
        if row.page in contents or not _looks_like_heading(row, body_size, body_bold):
            i += 1
            continue
        end = i + 1
        while end < len(rows) and _continues(rows[end - 1], rows[end], body_size, body_bold):
            end += 1
        title = reduce(_flow, (r.text.replace(" | ", " ") for r in rows[i:end]))
        numbered = _numbered(title)
        in_table = end < len(rows) and rows[end].page == row.page and rows[end].cells >= 3
        if len(title) <= _MAX_TITLE and not _NOT_HEADING.search(title) and (numbered or not in_table):
            headings.append(_Heading(i, end - i, title, _rank(title, row)))
        i = end
    return headings


def _body_style(rows: list[Row]) -> tuple[float, bool]:
    weight: Counter = Counter()
    for row in rows:
        weight[row.size, row.bold] += len(row.text)
    return weight.most_common(1)[0][0]


def _looks_like_heading(row: Row, body_size: float, body_bold: bool) -> bool:
    text = row.text
    letters = sum(c.isalpha() for c in text)
    if letters < 3 or letters < 0.5 * len(text.replace(" ", "")) or not (text[0].isupper() or text[0].isdigit()):
        return False
    if row.cells > (2 if _numbered(text.replace(" | ", " ")) else 1):
        return False
    return row.size >= body_size + 1 or (row.bold and not body_bold and row.size >= body_size - 0.5)


def _continues(prev: Row, row: Row, body_size: float, body_bold: bool) -> bool:
    """A heading that wraps: same style, directly below, and not a new numbered heading."""
    return (
        row.page == prev.page
        and (row.size, row.bold, row.italic) == (prev.size, prev.bold, prev.italic)
        and row.cells == 1
        and row.box[1] - prev.box[3] < 0.5 * prev.height
        and not _numbered(row.text)
        and (_looks_like_heading(row, body_size, body_bold) or row.text[0].islower())
    )


def _numbered(title: str) -> bool:
    return any(p.match(title) for p in (_PART, _ITEM, _NOTE, _DECIMAL))


def _rank(title: str, row: Row) -> tuple:
    """Sort key where a smaller tuple means a higher-level heading."""
    decimal = _DECIMAL.match(title)
    if _PART.match(title):
        kind = 0
    elif _ITEM.match(title):
        kind = 1
    elif _NOTE.match(title) or decimal:
        kind = 2
    else:
        kind = 3
    depth = decimal.group(1).count(".") if decimal else 0
    letters = [c for c in title if c.isalpha()]
    caps = sum(c.isupper() for c in letters) > 0.9 * len(letters)
    if kind < 2:  # "Part I" outranks everything whatever its size
        return (kind,)
    return (2, -row.size, kind, depth, not caps, not row.bold, row.italic)


def _contents_pages(rows: list[Row], page_count: int) -> set[int]:
    """Pages of a printed table of contents: mostly rows that end in rising page numbers."""
    targets: dict[int, list[int]] = {}
    totals: Counter[int] = Counter()
    for row in rows:
        if row.page > max(6, 0.1 * page_count):
            break
        totals[row.page] += 1
        m = re.search(r"[A-Za-z].*?\D(\d{1,3})$", row.text)
        if m and int(m[1]) <= page_count:
            targets.setdefault(row.page, []).append(int(m[1]))
    return {
        page
        for page, nums in targets.items()
        if len(nums) >= 5
        and len(nums) > 0.4 * totals[page]
        and sum(a <= b for a, b in zip(nums, nums[1:])) >= 0.8 * (len(nums) - 1)
    }


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


# -- tree --------------------------------------------------------------------------------------


def _build_sections(rows: list[Row], headings: list[_Heading], page_count: int) -> list[Section]:
    headings = _fold_empty(headings, rows)
    if not headings:
        by_page: dict[int, list[Row]] = {}
        for row in rows:
            by_page.setdefault(row.page, []).append(row)
        return [Section(f"Page {p}", 0, p, p, None, _passages(r)) for p, r in by_page.items()]

    sections: list[Section] = []
    if headings[0].at > 0:
        front = rows[: headings[0].at]
        sections.append(Section("Front matter", 0, front[0].page, front[-1].page, None, _passages(front)))

    stack: list[tuple[tuple, int]] = []
    for n, h in enumerate(headings):
        end = headings[n + 1].at if n + 1 < len(headings) else len(rows)
        while stack and stack[-1][0] >= h.rank:
            stack.pop()
        body = rows[h.at + h.rows : end]
        first = rows[min(h.at, len(rows) - 1)].page
        section = Section(
            h.title,
            len(stack),
            first,
            body[-1].page if body else first,
            stack[-1][1] if stack else None,
            _passages(body),
        )
        sections.append(section)
        stack.append((h.rank, len(sections) - 1))

    for section in reversed(sections):  # a parent ends where its last descendant ends
        if section.parent is not None:
            parent = sections[section.parent]
            parent.end_page = max(parent.end_page, section.end_page)
    return sections


def _fold_empty(headings: list[_Heading], rows: list[Row]) -> list[_Heading]:
    """Deal with headings that have neither text nor sub-headings.

    "Revenue Recognition" directly above "Revenue Allowances" in the same style becomes the title
    "Revenue Recognition: Revenue Allowances". Others (cover lines, signature blocks) turn back into text.
    """
    kept: list[_Heading] = []
    folded: set[int] = set()
    for n in range(len(headings) - 1, -1, -1):
        h = headings[n]
        end = headings[n + 1].at if n + 1 < len(headings) else len(rows)
        below = kept[-1] if kept else None
        if end > h.at + h.rows or (below and below.rank > h.rank):
            kept.append(h)
        elif (
            below
            and below.at == end
            and below.at not in folded
            and rows[h.at].page == rows[end].page
            and len(h.title) + len(below.title) < _MAX_TITLE
        ):
            kept[-1] = _Heading(h.at, below.at + below.rows - h.at, f"{h.title}: {below.title}", below.rank)
            folded.add(h.at)
    return kept[::-1]


def _passages(rows: list[Row]) -> list[Passage]:
    """Cut a section into passages at paragraph gaps, never crossing a page."""
    chunks: list[list[Row]] = []
    chunk: list[Row] = []
    size = 0

    def flush():
        nonlocal chunk, size
        if chunk and size < PASSAGE_CHARS * 0.2 and chunks and chunks[-1][-1].page == chunk[0].page:
            chunks[-1].extend(chunk)  # a stray last line is no passage of its own
        elif chunk:
            chunks.append(chunk)
        chunk, size = [], 0

    for row in rows:
        if chunk:
            prev = chunk[-1]
            gap = row.box[1] - prev.box[3]
            new_paragraph = gap > 0.55 * prev.height or gap < -prev.height
            if (
                row.page != prev.page
                or size + len(row.text) > PASSAGE_CHARS * 1.5
                or (size > PASSAGE_CHARS * 0.7 and new_paragraph and row.cells == 1)
            ):
                flush()
        chunk.append(row)
        size += len(row.text) + 1
    flush()
    passages = []
    for c in chunks:
        head = c[0].table_head if any(r.cells > 1 for r in c[:3]) else ""
        passages.append(Passage(c[0].page, f"{head}\n{_text(c)}" if head else _text(c), _boxes(c)))
    return passages


def _label_tables(rows: list[Row]) -> None:
    """Give every row of a table its head: the unit and the column dates.

    A long table is cut into several passages. Without the head, "$1,404" in the second one could be
    dollars or millions, of any year.
    """
    head = ""
    for i, row in enumerate(rows):
        if row.page != rows[i - 1].page or (row.cells == 1 and len(row.text) > 90):  # new page, or prose
            head = ""
        if _UNIT.search(row.text) and len(row.text) <= 90:
            first = last = i
            while first > 0 and rows[first - 1].page == row.page and _COLUMN_DATES.match(rows[first - 1].text):
                first -= 1
            while last + 1 < len(rows) and rows[last + 1].page == row.page and _COLUMN_DATES.match(rows[last + 1].text):
                last += 1
            head = "\n".join(r.text for r in rows[first : last + 1])
            head_ends = last
        elif head and i > head_ends:
            row.table_head = head


def _text(rows: list[Row]) -> str:
    """Re-flow prose, keep table rows and paragraph breaks on their own lines."""
    out = rows[0].text
    for prev, row in zip(rows, rows[1:]):
        paragraph = row.box[1] - prev.box[3] > 0.55 * prev.height or row.box[1] < prev.box[1]
        if row.cells > 1 or prev.cells > 1 or paragraph:
            out += "\n" + row.text
        else:
            out = _flow(out, row.text)
    return out


def _flow(text: str, line: str) -> str:
    """Continue a text with its next line."""
    if text.endswith("\u00ad"):  # the word was only broken to fit
        return text[:-1] + line
    return text + ("" if text.endswith("-") and line[:1].islower() else " ") + line


def _boxes(rows: list[Row]) -> list[Box]:
    """One rectangle per column the passage touches."""
    boxes: list[list[float]] = []
    for row in rows:
        x0, y0, x1, y1 = row.box
        if boxes and y0 > boxes[-1][1] - 2:
            last = boxes[-1]
            last[0], last[2], last[3] = min(last[0], x0), max(last[2], x1), max(last[3], y1)
        else:
            boxes.append([x0, y0, x1, y1])
    return [tuple(b) for b in boxes]
