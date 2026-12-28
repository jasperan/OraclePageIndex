"""Section trees and passages, from PDFs drawn in the test."""

import pytest

from oracle_pageindex.outline import PASSAGE_CHARS, read_outline


def titles(outline):
    return [(s.depth, s.title) for s in outline.sections]


def test_nested_headings_are_recovered_from_font_size_and_weight(pdf, prose):
    pdf.line("Shipping manual", 18).line(prose, gap=10)
    pdf.line("Packing", 13, bold=True, gap=12).line(prose, gap=4)
    pdf.line("Fragile goods", 10, bold=True, gap=8).line(prose, gap=4)
    pdf.line("Returns", 13, bold=True, gap=12).line(prose, gap=4)
    outline = read_outline(pdf.build())
    assert outline.source == "typography"
    assert titles(outline) == [(0, "Shipping manual"), (1, "Packing"), (2, "Fragile goods"), (1, "Returns")]
    assert [s.parent for s in outline.sections] == [None, 0, 1, 0]


def test_item_and_part_numbering_outranks_font_size(pdf, prose):
    for heading in ("PART I", "Item 1. Business", "Item 2. Properties", "PART II", "Item 5. Market"):
        pdf.line(heading, 10, bold=True, gap=14).line(prose, gap=4)
    assert titles(read_outline(pdf.build())) == [
        (0, "PART I"),
        (1, "Item 1. Business"),
        (1, "Item 2. Properties"),
        (0, "PART II"),
        (1, "Item 5. Market"),
    ]


def test_bookmarks_win_over_typography(pdf, prose):
    for n in (1, 2, 3):
        pdf.line(f"{n} Chapter {n}", 10, gap=12).line(prose, gap=4)
    pdf.doc.set_toc([[1, "Chapter 1", 1], [2, "Chapter 2", 1], [1, "Chapter 3", 1]])
    outline = read_outline(pdf.build())
    assert outline.source == "bookmarks"
    assert titles(outline) == [(0, "Chapter 1"), (1, "Chapter 2"), (0, "Chapter 3")]
    assert all(s.passages[0].text == prose for s in outline.sections)  # each heading was located on the page


def test_document_without_headings_falls_back_to_pages(pdf, prose):
    for _ in range(2):
        pdf.line(prose).new_page()
    pdf.line(prose)
    outline = read_outline(pdf.build())
    assert outline.source == "pages"
    assert titles(outline) == [(0, "Page 1"), (0, "Page 2"), (0, "Page 3")]


def test_scanned_pdf_is_refused_with_advice(pdf):
    with pytest.raises(ValueError, match="OCR"):
        read_outline(pdf.build())


def test_running_headers_footers_and_page_numbers_are_dropped(pdf, prose):
    for n in range(1, 6):
        pdf.at(60, 40, "Shipping manual, draft").at(300, 770, str(n)).line(f"{prose} Batch {n}.")
        if n < 5:
            pdf.new_page()
    text = "\n".join(p.text for s in read_outline(pdf.build()).sections for p in s.passages)
    assert "draft" not in text
    assert text.splitlines() == [f"{prose} Batch {n}." for n in range(1, 6)]


def test_table_rows_keep_their_columns_and_currency(pdf):
    pdf.line("Net sales by region, in millions, for the years presented below", gap=10)
    pdf.row((60, "Americas"), (300, "$"), (312, "167,045"), (400, "3"), (406, "%"))
    pdf.row((60, "Europe"), (312, "101,328"), (400, "7"), (406, "%"))
    [section] = read_outline(pdf.build()).sections
    assert section.passages[0].text.splitlines()[1:] == ["Americas | $167,045 | 3%", "Europe | 101,328 | 7%"]


def test_two_column_pages_are_read_column_by_column(pdf):
    for n in range(12):
        pdf.at(50, 100 + n * 14, f"Left column line {n:02} has quite a few words")
        pdf.at(320, 100 + n * 14, f"Right column line {n:02} has as many words")
    [section] = read_outline(pdf.build()).sections
    text = " ".join(p.text for p in section.passages)
    assert text.index("Left column line 11") < text.index("Right column line 00")


def test_passages_stay_on_one_page_and_near_the_target_size(pdf, prose):
    for _ in range(3):
        for _ in range(9):
            for _ in range(5):
                pdf.line(prose)
            pdf.y += 10
        pdf.new_page()
    passages = [p for s in read_outline(pdf.build()).sections for p in s.passages]
    assert {p.page for p in passages} == {1, 2, 3}
    assert all(len(p.text) <= PASSAGE_CHARS * 1.8 for p in passages)
    assert sum(p.text.count("warehouse") for p in passages) == 3 * 9 * 5  # nothing lost, nothing repeated


def test_boxes_are_page_fractions_around_the_text(pdf, prose):
    pdf.y = 396
    pdf.line(prose)
    [[x0, y0, x1, y1]] = read_outline(pdf.build()).sections[0].passages[0].boxes
    assert x0 == pytest.approx(60 / 612, abs=0.01)
    assert y0 < 0.5 < y1 + 0.01
    assert 0.4 < x1 < 1


def test_a_heading_may_be_a_whole_sentence_over_several_lines(pdf, prose):
    first = "We may not be able to realize the potential benefits of investments or acquisitions, and we may"
    second = "not be able to integrate the companies we buy, which could hurt our ability to grow the business,"
    third = "to develop new products or to sell the ones we have."
    pdf.line("Risk factors", size=16, bold=True)
    for _ in range(4):
        pdf.line(prose, gap=6)
    pdf.line("Climate change may harm us.", bold=True, gap=10)
    pdf.line(prose, gap=6)
    pdf.line(first, bold=True, gap=10).line(second, bold=True).line(third, bold=True)
    pdf.line(prose, gap=6)
    assert read_outline(pdf.build()).sections[-1].title == f"{first} {second} {third}"


def test_every_piece_of_a_long_table_keeps_its_unit_and_years(pdf, prose):
    pdf.line("Cash flows", size=16, bold=True)
    pdf.line("(In millions)").row((300, "Jan 29, 2023"), (420, "Jan 30, 2022"))
    for n in range(28):
        pdf.row(
            (60, f"Payments for the item numbered {n} of this long table"), (300, f"{1000 + n}"), (420, f"{2000 + n}")
        )
        if n in (12, 20):
            pdf.line("Investing activities, continued below", gap=12)
    pdf.line("Notes", size=16, bold=True, gap=10)
    pdf.line(prose, gap=6)

    table, *rest = [s for s in read_outline(pdf.build()).sections if s.title == "Cash flows"][0].passages
    assert rest
    for passage in (table, *rest):
        assert passage.text.startswith("(In millions)\nJan 29, 2023 | Jan 30, 2022\n")
        assert passage.text.count("In millions") == 1
    assert "In millions" not in read_outline(pdf.build()).sections[-1].passages[0].text


def test_a_footer_right_below_a_short_text_is_still_a_footer(pdf, prose):
    for n in range(1, 7):
        if n > 1:
            pdf.new_page()
        pdf.line(f"{prose} {n}").line(prose[::-1])
        pdf.line(f"Acme Inc. | 2024 Annual Report | {n + 4}", 8, gap=60)
    outline = read_outline(pdf.build())
    texts = [p.text for s in outline.sections for p in s.passages]
    assert len(texts) == 6 and not any("Annual Report" in t for t in texts)
    assert outline.labels == ["5", "6", "7", "8", "9", "10"]


def test_hyphens_at_line_ends(pdf):
    pdf.line("We rely on third-").line("party suppliers for a repre-").line("sentation of our long-").line(
        "term plans."
    )
    pdf.line("Any third party plans a long term.", gap=30)
    [passage] = [p for s in read_outline(pdf.build()).sections for p in s.passages]
    assert "third-party suppliers for a representation of our long-term plans" in passage.text


def test_a_page_stored_sideways_is_read_as_it_is_shown(pdf, prose):
    pdf.line(prose)
    doc = pdf.build()
    page = doc.new_page()
    page.insert_text((100, 700), "Rotor sales by region", rotate=90)
    page.set_rotation(90)
    outline = read_outline(doc)
    [passage] = [p for s in outline.sections for p in s.passages if p.page == 2]
    assert passage.text == "Rotor sales by region"
    [[x0, y0, x1, y1]] = passage.boxes
    assert x1 - x0 > y1 - y0  # upright, in the coordinates of the page as shown


def test_pages_without_a_text_layer_are_reported(pdf, prose):
    pdf.line(prose)
    doc = pdf.build()
    doc.new_page().draw_rect((50, 50, 300, 300), fill=(0, 0, 0))  # a scan
    doc.new_page()  # blank
    assert read_outline(doc).unread == [2]
