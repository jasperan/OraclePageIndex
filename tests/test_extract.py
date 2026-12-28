"""Grounding: what the model proposes against what the text says."""

import pytest

from oracle_pageindex.extract import Profile, extract_graph, ground
from oracle_pageindex.llm import LLMError
from oracle_pageindex.outline import Passage

APPLE = Profile("Apple 10-K 2024", "Apple Inc.", "Annual report")


def passages(*texts):
    return [Passage(n, text, []) for n, text in enumerate(texts, 1)]


def entity(name, type_="ORGANIZATION"):
    return {"name": name, "type": type_}


def fact(source, relation, target):
    return {"source": source, "relation": relation, "target": target}


def names(graph):
    return {e.name for e in graph.entities}


def edges(graph):
    return {(graph.entities[s].name, r, graph.entities[t].name, p) for s, r, t, p in graph.relations}


def test_entity_absent_from_the_text_is_dropped():
    graph = ground(APPLE, passages("Apple sells the Mac."), [entity("Mac", "PRODUCT"), entity("Tesla")], [])
    assert names(graph) == {"Apple Inc.", "Mac"} or names(graph) == {"Mac"}


def test_generic_words_and_amounts_are_not_entities():
    proposed = [entity("the Company"), entity("suppliers"), entity("sales", "CONCEPT"), entity("$3 billion", "CONCEPT")]
    graph = ground(
        APPLE, passages("the Company pays suppliers from sales of $3 billion", "sales, suppliers"), proposed, []
    )
    assert names(graph) <= {"Apple Inc."}


def test_defined_abbreviation_is_an_alias():
    text = passages("The Department of Justice (“DOJ”) filed a complaint.", "The DOJ replied.")
    graph = ground(APPLE, text, [entity("Department of Justice"), entity("DOJ")], [])
    [doj] = [e for e in graph.entities if "DOJ" in e.aliases]
    assert "Department of Justice" in doj.aliases


def test_short_names_in_the_style_of_annual_reports_are_aliases():
    tsmc, samsung = "Taiwan Semiconductor Manufacturing Company Limited", "Samsung Electronics Co., Ltd."
    text = passages(f"We use foundries such as {tsmc}, or TSMC, and {samsung}, or Samsung, to make wafers.")
    graph = ground(APPLE, text, [entity(tsmc), entity("TSMC"), entity(samsung), entity("Samsung")], [])
    assert {frozenset(e.aliases) for e in graph.entities} == {
        frozenset({tsmc, "TSMC"}),
        frozenset({samsung, "Samsung"}),
    }


def test_relation_needs_both_ends_in_one_passage():
    proposed = [entity("Foxconn"), entity("Vietnam", "LOCATION"), entity("India", "LOCATION")]
    text = passages("Foxconn runs plants in Vietnam.", "Sales grew in India.")
    relations = [([0, 1], fact("Foxconn", "OPERATES_IN", "Vietnam")), ([0, 1], fact("Foxconn", "OPERATES_IN", "India"))]
    assert edges(ground(APPLE, text, proposed, relations)) == {("Foxconn", "OPERATES_IN", "Vietnam", 0)}


def test_we_stands_for_the_subject_of_the_document():
    text = passages("We rely on assembly partners in Vietnam.")
    graph = ground(APPLE, text, [entity("Vietnam", "LOCATION")], [([0], fact("Apple Inc.", "OPERATES_IN", "Vietnam"))])
    assert edges(graph) == {("Apple Inc.", "OPERATES_IN", "Vietnam", 0)}


def test_relation_with_impossible_types_is_refused():
    text = passages("Apple designs the Mac.")
    graph = ground(APPLE, text, [entity("Mac", "PRODUCT")], [([0], fact("Apple", "REGULATES", "Mac"))])
    assert not graph.relations


def test_a_mutual_relation_is_stored_once():
    text = passages("Apple competes with Samsung.")
    relations = [([0], fact("Apple", "COMPETES_WITH", "Samsung")), ([0], fact("Samsung", "COMPETES_WITH", "Apple"))]
    assert edges(ground(APPLE, text, [entity("Samsung")], relations)) == {("Apple Inc.", "COMPETES_WITH", "Samsung", 0)}


def test_us_the_country_does_not_speak_for_the_subject():
    text = passages("The US market is regulated by the FDA.")
    graph = ground(APPLE, text, [entity("FDA")], [([0], fact("FDA", "REGULATES", "Apple Inc."))])
    assert not graph.relations


def test_only_relations_confirmed_by_a_second_reading_are_kept(scripted):
    text = passages("Foxconn assembles our products in Vietnam. The Irish Revenue taxes us. " * 3)
    found = {
        "entities": [entity("Foxconn"), entity("Irish Revenue")],
        "relations": [fact("Foxconn", "SUPPLIES", "Apple Inc."), fact("Irish Revenue", "PARTNERS_WITH", "Apple Inc.")],
    }

    def confirm(prompt):
        claims = [line for line in prompt.splitlines() if line[:2] in ("1.", "2.")]
        return {"true": [int(claim[0]) for claim in claims if "Foxconn" in claim]}

    graph = extract_graph(scripted({"Excerpt": found, "Which of these claims": confirm}), APPLE, text, workers=1)
    assert edges(graph) == {("Foxconn", "SUPPLIES", "Apple Inc.", 0)}


def test_job_titles_are_not_people():
    text = passages("The Chief Executive Officer signed. Our Vice President did not.")
    proposed = [entity("Chief Executive Officer", "PERSON"), entity("Vice President", "PERSON")]
    assert not names(ground(APPLE, text, proposed, [])) & {"Chief Executive Officer", "Vice President"}


def test_tables_of_numbers_are_not_sent_to_the_model(scripted):
    model = scripted({"Excerpt": {"entities": [entity("Mac", "PRODUCT")], "relations": []}})
    prose = "The Mac is a line of personal computers that is designed and sold around the world. " * 2
    table = "\n".join(f"Row {n} | {n * 1234567} | {n * 7654321}" for n in range(1, 30))
    extract_graph(model, APPLE, passages(prose, table + " Mac"), workers=1)
    assert len(model.prompts) == 1 and "7654321" not in model.prompts[0]


def test_one_failed_excerpt_is_skipped_and_reported(scripted):
    def reply(prompt):
        if "Vietnam" in prompt:
            raise LLMError("ran out of tokens")
        return {"entities": [entity("Mac", "PRODUCT")], "relations": []}

    text = passages("The Mac is made here. " * 150, "Plants in Vietnam make parts. " * 150)
    graph = extract_graph(scripted({"Excerpt": reply}), APPLE, text, workers=1)
    assert graph.failed_chunks == 1 and "Mac" in names(graph)


def test_total_failure_is_an_error_not_an_empty_graph(scripted):
    def reply(prompt):
        raise LLMError("down")

    with pytest.raises(LLMError, match="every excerpt"):
        extract_graph(scripted({"Excerpt": reply}), APPLE, passages("The Mac is made here. " * 10), workers=1)
