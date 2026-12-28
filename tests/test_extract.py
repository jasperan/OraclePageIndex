"""Grounding: what the model proposes against what the text says."""

import pytest

from oracle_pageindex.extract import Profile, extract_graph, ground, name_key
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


@pytest.mark.parametrize(
    "a, b",
    [
        ("Apple Inc.", "APPLE"),
        ("the SEC", "SEC"),
        ("GPUs", "GPU"),
        ("Foxconn Technology Co., Ltd.", "Foxconn Technology"),
        ("Moody's", "Moody"),
        ("CUDA-X", "cuda x"),
    ],
)
def test_spellings_of_one_name_share_a_key(a, b):
    assert name_key(a) == name_key(b)


@pytest.mark.parametrize("a, b", [("iPhone 15", "iPhone 16"), ("iOS", "iPadOS"), ("US", "U"), ("Paris", "Pari")])
def test_different_names_keep_different_keys(a, b):
    assert name_key(a) != name_key(b)


def test_entity_absent_from_the_text_is_dropped():
    graph = ground(APPLE, passages("Apple sells the Mac."), [entity("Mac", "PRODUCT"), entity("Tesla")], [])
    assert names(graph) == {"Apple Inc.", "Mac"} or names(graph) == {"Mac"}


def test_generic_words_and_amounts_are_not_entities():
    proposed = [entity("the Company"), entity("suppliers"), entity("sales", "CONCEPT"), entity("$3 billion", "CONCEPT")]
    graph = ground(
        APPLE, passages("the Company pays suppliers from sales of $3 billion", "sales, suppliers"), proposed, []
    )
    assert names(graph) <= {"Apple Inc."}


def test_mentions_are_counted_by_matching_every_passage():
    text = passages("The Mac and the Mac mini.", "No product here.", "Macao is a place. The Mac is not.")
    graph = ground(APPLE, text, [entity("Mac", "PRODUCT")], [])
    mac = next(n for n, e in enumerate(graph.entities) if e.name == "Mac")
    assert {p: n for (p, e), n in graph.mentions.items() if e == mac} == {0: 2, 2: 1}


def test_longest_name_wins_so_a_part_is_not_counted_as_the_whole():
    proposed = [entity("Mac", "PRODUCT"), entity("Mac Studio", "PRODUCT")]
    graph = ground(APPLE, passages("The Mac Studio is new."), proposed, [])
    assert names(graph) == {"Mac Studio"}


def test_defined_abbreviation_is_an_alias():
    text = passages("The Department of Justice (“DOJ”) filed a complaint.", "The DOJ replied.")
    graph = ground(APPLE, text, [entity("Department of Justice"), entity("DOJ")], [])
    [doj] = [e for e in graph.entities if "DOJ" in e.aliases]
    assert "Department of Justice" in doj.aliases
    assert {p for p, _ in graph.mentions} == {0, 1}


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


def test_tables_of_numbers_are_not_sent_to_the_model(scripted):
    model = scripted({"Excerpt": {"entities": [entity("Mac", "PRODUCT")], "relations": []}})
    prose = "The Mac is a line of personal computers that is designed and sold around the world. " * 2
    table = "\n".join(f"Row {n} | {n * 1234567} | {n * 7654321}" for n in range(1, 30))
    graph = extract_graph(model, APPLE, passages(prose, table + " Mac"), workers=1)
    assert len(model.prompts) == 1 and "7654321" not in model.prompts[0]
    assert {p for p, _ in graph.mentions} == {0, 1}  # but names inside tables are still linked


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
