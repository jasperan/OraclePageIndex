"""PDF page -> reading-order rows, with the typography and position of each one.

Everything downstream (section tree, passages, citation boxes) is derived from these rows, so a
citation can always be traced back to a rectangle on a page.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import pymupdf

Box = tuple[float, float, float, float]

_CELL_SEP = " | "
_SERIF_JUNK = str.maketrans({"\u00a0": " ", "\u200b": "", "\ufb01": "fi", "\ufb02": "fl", "\u00ad": ""})


@dataclass(slots=True)
class Row:
    """One visual line of text. Table rows keep their cells, joined by ``" | "``."""

    page: int  # 1-based
    text: str
    box: Box
    size: float
    bold: bool
    italic: bool
    cells: int = 1
    table_head: str = ""  # unit and column dates, for rows that continue a table

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass(slots=True)
class _Fragment:
    text: str
    box: Box
    size: float
    bold: bool
    italic: bool


def read_rows(doc: pymupdf.Document) -> list[Row]:
    """Rows of the whole document in reading order, without running headers and page numbers."""
    pages = [_page_rows(page) for page in doc]
    running = _running_lines(pages, [page.rect.height for page in doc])
    return [row for rows in pages for row in rows if id(row) not in running]


def _page_rows(page: pymupdf.Page) -> list[Row]:
    fragments = list(_fragments(page))
    if not fragments:
        return []
    rows: list[Row] = []
    for column in _columns(fragments, page.rect.width):
        rows.extend(_rows_in_column(column, page.number + 1))
    return rows


def _fragments(page: pymupdf.Page):
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", ()):
            if abs(line["dir"][1]) > 0.1:  # rotated margin text, e.g. the arXiv stamp
                continue
            text = "".join(span["text"] for span in line["spans"]).translate(_SERIF_JUNK)
            if not text.strip():
                continue
            weight = Counter()
            for span in line["spans"]:
                font = span["font"].lower()
                bold = bool(span["flags"] & 16) or "bold" in font or "medi" in font or "cmbx" in font
                italic = bool(span["flags"] & 2) or "ital" in font or "obli" in font
                weight[round(span["size"] * 2) / 2, bold, italic] += len(span["text"].strip())
            (size, bold, italic), _ = weight.most_common(1)[0]
            yield _Fragment(text.strip(), tuple(line["bbox"]), size, bold, italic)


def _columns(fragments: list[_Fragment], width: float) -> list[list[_Fragment]]:
    """Split a two-column page into bands of left / right text; otherwise return it whole."""
    mid, slack = width / 2, width * 0.02
    wide = [f for f in fragments if f.box[2] - f.box[0] > width * 0.25]
    left = sum(f.box[2] <= mid + slack for f in wide)
    right = sum(f.box[0] >= mid - slack for f in wide)
    if min(left, right) < 8 or left + right < 0.6 * len(wide):
        return [fragments]

    spanning = sorted(f.box[1] for f in fragments if f.box[0] < mid - slack and f.box[2] > mid + slack)
    groups: dict[tuple[int, int], list[_Fragment]] = {}
    for f in fragments:
        crosses = f.box[0] < mid - slack and f.box[2] > mid + slack
        band = sum(y <= f.box[1] for y in spanning)
        side = 0 if crosses else (1 if (f.box[0] + f.box[2]) / 2 < mid else 2)
        groups.setdefault((band, side), []).append(f)
    return [groups[key] for key in sorted(groups)]


def _rows_in_column(fragments: list[_Fragment], page: int) -> list[Row]:
    fragments.sort(key=lambda f: ((f.box[1] + f.box[3]) / 2, f.box[0]))
    lines: list[list[_Fragment]] = []
    for f in fragments:
        centre = (f.box[1] + f.box[3]) / 2
        if lines:
            last = lines[-1][-1]
            if abs(centre - (last.box[1] + last.box[3]) / 2) < 0.45 * min(
                f.box[3] - f.box[1], last.box[3] - last.box[1]
            ):
                lines[-1].append(f)
                continue
        lines.append([f])
    return [_join(line, page) for line in lines]


def _join(line: list[_Fragment], page: int) -> Row:
    line.sort(key=lambda f: f.box[0])
    text, cells = line[0].text, 1
    for prev, f in zip(line, line[1:]):
        gap = f.box[0] - prev.box[2]
        if prev.text in {"$", "(", "$("} or f.text in {"%", ")", ")%"}:
            text += f.text
        elif gap > 1.5 * f.size or (gap > 0.6 * f.size and _is_number(f.text)):
            text += _CELL_SEP + f.text
            cells += 1
        else:
            text += ("" if gap < 0.1 * f.size else " ") + f.text
    lead = max(line, key=lambda f: len(f.text))
    box = (
        min(f.box[0] for f in line),
        min(f.box[1] for f in line),
        max(f.box[2] for f in line),
        max(f.box[3] for f in line),
    )
    text = re.sub(r"\$ (?=[\d(])", "$", re.sub(r"[ \t]+", " ", text))
    return Row(page, text, box, lead.size, all(f.bold for f in line), lead.italic, cells)


def _is_number(text: str) -> bool:
    return bool(re.fullmatch(r"[$(]?[\d,.]+[)%]*|[—–-]", text))


def _running_lines(pages: list[list[Row]], heights: list[float]) -> set[int]:
    """Identify headers, footers and page numbers: margin text that repeats across pages."""
    seen: Counter[str] = Counter()
    margin: list[tuple[str, Row]] = []
    numbers: set[int] = set()
    for rows, height in zip(pages, heights):
        numbers |= {id(row) for row in (rows[:1] + rows[-1:]) if re.fullmatch(r"[-–\s]*\d{1,4}[-–\s]*", row.text)}
        keys = set()
        for row in rows:
            if row.box[3] < height * 0.09 or row.box[1] > height * 0.91:
                key = re.sub(r"\d+|\b[ivxl]+\b", "#", row.text.lower())
                margin.append((key, row))
                keys.add(key)
        seen.update(keys)
    enough = max(3, 0.15 * len(pages))
    return numbers | {id(row) for key, row in margin if seen[key] >= enough or key.strip(" -–|") == "#"}
