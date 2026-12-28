"""Search terms, rank fusion, citations and the check on figures."""

import pytest

from oracle_pageindex.answer import Citations, unverified_figures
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


def test_figures_missing_from_the_cited_text_are_reported():
    source = "Services gross margin | 71,050 | 73.9%"
    assert unverified_figures("It was 73.9% [1], or $71,050 million [1].", "", [source]) == []
    assert unverified_figures("It rose by 3.1 points to 73.9% [1].", "", [source]) == ["3.1"]


def test_years_from_the_question_need_no_citation():
    assert unverified_figures("In 2024 it was 73.9% [1].", "And in 2024?", ["73.9%"]) == []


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
