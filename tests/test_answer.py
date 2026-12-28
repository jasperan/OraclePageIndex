"""Search terms, rank fusion, citations and the check on figures."""

import pytest

from oracle_pageindex.answer import Citations, uncited_statements, unverified_figures
from oracle_pageindex.index import could_be_same
from oracle_pageindex.retrieve import Retriever, fuse, text_query


def test_text_query_stems_words_and_keeps_figures_whole():
    assert text_query("What were the gross margins in 2024?") == "${gross} ACCUM ${margins} ACCUM {2024}"


@pytest.mark.parametrize("hostile", ["}) or 1=1 --", "NEAR((a,b),5)", "{unclosed", "50% & |", "", "?"])
def test_text_query_never_passes_operators_through(hostile):
    query = text_query(hostile)
    assert all(t.strip("$").startswith("{") and t.endswith("}") for t in query.split(" ACCUM ") if t)


def test_fusion_prefers_agreement_over_a_single_first_place():
    assert fuse({"text": [1, 2, 3], "vector": [9, 2, 4]})[0] == 2
    assert fuse({}) == []


@pytest.mark.parametrize(
    "a, b, plausible",
    [
        ("iPhone 15", "iPhone 16", False),
        ("Apple Inc.", "Apple Canada Inc.", False),
        ("iOS", "iPhone", False),
        ("GPU", "CPU", False),
        ("principal financial officer", "principal executive officer", False),
        ("Consolidated Statements of Operations", "Consolidated Financial Statements", False),
        ("central bank of the United Kingdom", "United Kingdom", False),
        ("Securities and Exchange Act of 1934", "Securities Exchange Act of 1934", True),
        ("State of California", "California", True),
        ("SEC", "Securities and Exchange Commission", True),
        ("U.S.", "United States", True),
        ("China", "China mainland", True),
        ("Amkor Technology", "Amkor Technology Inc.", True),
        ("Mellanox", "Mellanox Technologies, Ltd", True),
    ],
)
def test_spelling_vetoes_impossible_merges(a, b, plausible):
    assert could_be_same(a, b) is plausible


def test_citations_are_renumbered_in_reading_order_and_invented_ones_dropped():
    citations = Citations(count=6)
    assert citations.feed("Up 3% [6]. Down [2, 6] [9]. Flat [2][5].") == "Up 3% [1]. Down [2][1]. Flat [2][3]."
    assert citations.order == [6, 2, 5]


def test_citation_split_across_tokens_is_never_shown_half_finished():
    citations = Citations(count=12)
    shown = [citations.feed(t) for t in ("Up 3%", " [", "1", "2", "] and [", "see note")]
    assert shown == ["Up 3%", "", "", "", " [1] and", " [see note"]
    assert citations.feed(" [3") + citations.flush() == " [3"


@pytest.mark.parametrize(
    "written, shown, cited",
    [
        ("Up 3% [1-3].", "Up 3% [1][2][3].", [1, 2, 3]),
        ("a [4; 2] b [excerpt 4]", "a [1][2] b [1]", [4, 2]),
        ("A [3], [99], B.", "A [1], B.", [3]),
        ("In [2024] it rose.", "In [2024] it rose.", []),
    ],
)
def test_other_ways_models_write_citations(written, shown, cited):
    citations = Citations(count=12)
    assert citations.feed(written) + citations.flush() == shown
    assert citations.order == cited


SOURCES = [
    "Revenue grew 114% to $130,497 million. The gross margin was 73.9%.",
    "(In millions)\nJan 26, 2025 | Jan 28, 2024\nNet income | 72,880 | 26,974\nTax rate (%) | 13.3 | 12.0",
    "2023 | 2022\nResearch and development | $29,915 | $26,251\nPercentage of total net sales | 8% | 7%",
]


@pytest.mark.parametrize(
    "answer, suspicious",
    [
        ("It was 73.9% [1].", []),
        ("It rose by 3.1 points to 73.9% [1].", ["3.1"]),
        ("$72,880 million, or $72.9 billion [2].", []),
        ("$71.9 billion [2].", ["$71.9 billion"]),
        ("It fell $5 billion [1].", ["$5 billion"]),
        ("It rose 9% [1].", ["9%"]),
        ("A margin of 26,974% [2].", ["26,974%"]),
        ("Yes, it was $50 billion [1].", ["$50 billion"]),  # the question said so, no document does
        ("A tax rate of 13.3% [2].", []),
        ("In 2023, 3 products of the H100 class in the 10-K [1].", []),
        ("It was $26,251 million in 2022 [3].", []),
        ("$72.9B, then €130.5bn [2].", []),
        ("$71.9B and $5 B [2].", ["$71.9B", "$5 B"]),
        ("A 12B model read 3.2.1 of it [1].", []),
    ],
)
def test_figures_that_no_cited_passage_prints_are_reported(answer, suspicious):
    assert unverified_figures(answer, "Was it $50 billion in 2023?", SOURCES) == suspicious


def test_statements_without_a_source_are_reported():
    text = "Revenue grew threefold.\n\nThe reasons:\n* Demand rose [1].\n* Prices rose.\n\nThe excerpts do not state the volume."
    assert uncited_statements(text) == ["Revenue grew threefold.", "Prices rose."]


@pytest.mark.parametrize(
    "text, missing",
    [
        ("As follows:\n\n| Year | Sales |\n| :-- | --: |\n| 2024 | 5 |", ["Table: Year, Sales"]),
        ("As follows:\n\n| Year | Sales |\n| :-- | --: |\n| 2024 | 5 [1] |", []),
        ("As follows:\n\n| Year | Sales |\n| :-- | --: |\n| 2024 | 5 |\n\n[1][2]", []),
        (
            "NVIDIA did not include Intel as a supplier in 2024.",
            ["NVIDIA did not include Intel as a supplier in 2024."],
        ),
        ("The documents do not say who the customers are.", []),
        ("The amount is not explicitly stated.", []),
        ("The excerpts contain no information about it.", []),
    ],
)
def test_what_needs_a_source(text, missing):
    assert uncited_statements(text) == missing


@pytest.mark.parametrize(
    "question, query",
    [
        ("How much was spent on R&D?", "${spent} ACCUM {r&d}"),
        ("What does it use IT for?", "${it}"),
        ("Umsatzerlöse 2024", "${umsatzerlöse} ACCUM {2024}"),
    ],
)
def test_text_query_keeps_short_names_and_accents(question, query):
    assert text_query(question) == query


DOCS = [{"doc_id": 7, "title": "Report 2024", "doc_group": "report", "doc_version": 2024}]


def test_plan_drops_documents_the_model_invented(scripted):
    reply = {
        "question": "q",
        "searches": [{"documents": [7, 99, 7], "query": "margin", "entities": [], "overview": False}],
    }
    plan = Retriever(None, scripted({"Library": reply})).plan("margin?", DOCS)
    assert plan.searches[0].doc_ids == [7]


def test_follow_up_shows_the_model_the_earlier_turn(scripted):
    model = scripted(
        {
            "Library": {
                "question": "What about 2023?",
                "searches": [{"documents": [], "query": "x", "entities": [], "overview": False}],
            }
        }
    )
    Retriever(None, model).plan("And in 2023?", DOCS, [{"question": "Margin in 2024?", "answer": "73.9% [1]"}])
    assert "Margin in 2024?" in model.prompts[0] and "73.9%" in model.prompts[0]
