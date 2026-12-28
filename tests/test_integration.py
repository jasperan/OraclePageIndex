"""The whole path through a live Oracle database, with a scripted model.

Run with ``ORACLE_TEST_DSN=localhost:1521/FREEPDB1 pytest -m integration``. It deletes the document graph!
"""

import pytest

from oracle_pageindex.answer import Answerer, conversation
from oracle_pageindex.db import Trace
from oracle_pageindex.index import EmbedModelMismatch, index_pdf
from oracle_pageindex.retrieve import Plan, Retriever, Search
from oracle_pageindex.store import DuplicateDocument, Store

pytestmark = pytest.mark.integration


def report(pdf, year, supplier):
    pdf.line(f"Acme annual report {year}", 18).line(
        f"This is the annual report of Acme Corporation for {year}.", gap=10
    )
    pdf.line("Item 1. Suppliers", 13, bold=True, gap=14)
    pdf.line(f"We buy rotors from {supplier}, whose plants are in Vietnam.", gap=4)
    pdf.line("Item 2. Results", 13, bold=True, gap=14)
    pdf.line(f"Revenue was ${year - 1900} million, as the Falcon drone sold well.", gap=4)
    return pdf.build().tobytes()


@pytest.fixture
def model(scripted):
    def graph(prompt):
        supplier = "Borealis" if "Borealis" in prompt else "Cumulus"
        return {
            "entities": [
                {"name": supplier, "type": "ORGANIZATION"},
                {"name": "Vietnam", "type": "LOCATION"},
                {"name": "Falcon", "type": "PRODUCT"},
                {"name": "Atlantis", "type": "LOCATION"},
            ],
            "relations": [
                {"source": supplier, "relation": "SUPPLIES", "target": "Acme Corporation"},
                {"source": supplier, "relation": "OPERATES_IN", "target": "Vietnam"},
            ],
        }

    def profile(prompt):
        year = "2024" if "2024" in prompt else "2025"
        return {"title": f"Acme {year}", "subject": "Acme Corporation", "description": "Annual report."}

    def sections(prompt):
        return {"sections": [int(line.split(".")[0]) for line in prompt.splitlines() if "Item 2. Results" in line]}

    return scripted(
        {
            "Identify this document": profile,
            "Extract a knowledge graph": graph,
            "Which of these claims": {"true": [1, 2]},
            "numbered pairs": {"same": []},
            "Write three questions": {"questions": ["Who supplies Acme?"]},
            "table of contents": sections,
            "Plan how": {
                "question": "Who supplies Acme?",
                "searches": [{"documents": [], "query": "rotors", "entities": ["Acme"], "overview": False}],
            },
        },
        tokens=("Borealis supplies rotors [1]", ", worth 999 million [1]."),
    )


@pytest.fixture
def library(database, model, pdf, tmp_path):
    store = Store(database)
    ids = {}
    for year, supplier in ((2025, "Cumulus"), (2024, "Borealis")):  # newest first, to test the chain
        path = tmp_path / f"acme-{year}.pdf"
        path.write_bytes(report(type(pdf)().new_page(), year, supplier))
        ids[year] = index_pdf(store, model, path, "acme", year, workers=1)["doc_id"]
    return store, ids


def test_indexing_builds_one_graph_across_editions(library):
    store, ids = library
    stats = store.stats()
    assert stats["documents"] == 2 and stats["relations"] == 4
    names = {e["name"]: e for e in store.entities()}
    assert {"Vietnam", "Borealis", "Cumulus", "Falcon"} <= set(names) and "Atlantis" not in names
    assert len(store.entity(names["Vietnam"]["entity_id"])["pages"]) == 2  # shared, not duplicated


def test_editions_are_chained_whatever_the_indexing_order(library):
    store, ids = library
    rows = store.db.query("""
        SELECT newer, older FROM GRAPH_TABLE (document_graph
            MATCH (a IS document) -[IS supersedes]-> (b IS document)
            COLUMNS (a.doc_version AS newer, b.doc_version AS older))""")
    assert rows == [{"newer": 2025, "older": 2024}]


def test_changes_between_editions(library):
    store, _ = library
    changed = {r["name"]: (r["old_hits"], r["new_hits"]) for r in store.changes("acme", 2024, 2025)}
    assert changed["Borealis"] == (1, 0) and changed["Cumulus"] == (0, 1) and changed["Vietnam"] == (1, 1)


@pytest.mark.parametrize(
    "channel, search, expected",
    [
        ("text", Search("revenue"), "Revenue was"),
        ("vector", Search("revenue million drone sold"), "Revenue was"),
        ("graph", Search("", entities=["Borealis"]), "Borealis"),
        ("tree", Search("anything", overview=True), "Revenue was"),
    ],
)
def test_each_channel_finds_its_passage(library, model, channel, search, expected):
    store, _ = library
    evidence = Retriever(store.db, model, (channel,)).retrieve(Plan("q", [search]))
    assert expected in evidence.passages[0]["text"]
    assert evidence.passages[0]["found_by"] == [channel]


def test_document_filter_holds_in_every_channel(library, model):
    store, ids = library
    search = Search("revenue rotors", [ids[2024]], ["Vietnam", "Acme"], overview=True)
    evidence = Retriever(store.db, model).retrieve(Plan("revenue", [search]))
    assert {p["doc_id"] for p in evidence.passages} == {ids[2024]}


def test_answer_is_cited_checked_and_remembered(library, model):
    store, ids = library
    events = {e.kind: e.data for e in Answerer(store, model).ask("Who supplies Acme?")}
    answer = events["answer"]
    assert [c["marker"] for c in answer["citations"]] == [1]
    assert len(answer["citations"][0]["boxes"][0]) == 4
    assert answer["unverified"] == ["999 million"]
    assert any("GRAPH_TABLE" in q["sql"] for q in events["evidence"]["queries"])
    [turn] = store.recent_turns(answer["session_id"])
    assert turn["question"] == "Who supplies Acme?"
    [stored] = conversation(store, answer["session_id"])
    assert stored == {"question": turn["question"]} | {
        k: answer[k] for k in ("text", "citations", "unverified", "uncited")
    }


def test_a_large_library_is_shortlisted_for_the_planner(library, model, monkeypatch):
    store, ids = library
    monkeypatch.setattr("oracle_pageindex.retrieve._MAX_LISTED", 1)
    listed = Retriever(store.db, model)._shortlist("We buy rotors from Borealis", store.documents())
    assert [d["doc_id"] for d in listed] == [ids[2024]]


def test_failed_model_leaves_nothing_behind(database, scripted, pdf, tmp_path):
    from oracle_pageindex.llm import LLMError

    def fail(prompt):
        raise LLMError("down")

    path = tmp_path / "a.pdf"
    path.write_bytes(report(pdf, 2024, "Borealis"))
    model = scripted({"Identify": {"title": "A", "subject": "Acme", "description": ""}, "Extract": fail})
    with pytest.raises(LLMError):
        index_pdf(Store(database), model, path, workers=1)
    assert Store(database).stats()["documents"] == 0


def test_changing_the_embedding_model_is_refused_not_garbled(library, model):
    store, _ = library
    model.embed_model = "digits"
    with pytest.raises(EmbedModelMismatch, match="letters"):
        list(Answerer(store, model).ask("Who supplies Acme?"))


def test_same_file_is_refused(library, model, tmp_path):
    with pytest.raises(DuplicateDocument, match="already indexed"):
        index_pdf(library[0], model, tmp_path / "acme-2024.pdf")


def test_removing_a_document_keeps_what_others_mention(library):
    store, ids = library
    assert store.delete_document(ids[2024])
    names = {e["name"] for e in store.entities()}
    assert "Borealis" not in names and "Vietnam" in names
    assert not store.delete_document(ids[2024])


def test_merging_moves_edges_and_keeps_the_old_name_findable(library, model):
    store, _ = library
    ids = {e["name"]: e["entity_id"] for e in store.entities()}
    before = store.stats()["mentions"]
    store.merge_entities(keep=ids["Borealis"], drop=ids["Cumulus"])
    assert store.stats()["mentions"] == before
    [found] = Retriever(store.db, model)._link(["Cumulus"], Trace())
    assert found["entity_id"] == ids["Borealis"]


def test_abbreviation_defined_in_a_later_document_joins_two_entities(database, scripted, pdf, tmp_path):
    texts = {
        "a": "The Global Drone Board met in May. GDB rules apply to drones.",  # never says they are the same
        "b": "The Global Drone Board (GDB) met again in June to discuss drones.",
    }
    entities = [{"name": n, "type": "ORGANIZATION"} for n in ("Global Drone Board", "GDB")]
    model = scripted(
        {
            "Identify": {"title": "T", "subject": "", "description": ""},
            "Write three questions": {"questions": []},
            "Extract": {"entities": entities, "relations": []},
            "numbered pairs": {"same": []},
        }
    )
    store = Store(database)
    counts = []
    for name, text in texts.items():
        path = tmp_path / f"{name}.pdf"
        path.write_bytes(type(pdf)().new_page().line(text).build().tobytes())
        index_pdf(store, model, path, workers=1)
        counts.append(len(store.entities()))
    assert counts == [2, 1]
    assert store.entities("GDB") == store.entities("Global Drone")


def test_a_name_from_a_later_document_is_linked_in_earlier_ones(database, scripted, pdf, tmp_path):
    def graph(prompt):  # the model overlooks the Osprey in the first document
        found = [{"name": "Osprey", "type": "PRODUCT"}] if "second" in prompt else []
        return {"entities": found, "relations": []}

    model = scripted(
        {
            "Identify": {"title": "T", "subject": "", "description": ""},
            "Write three questions": {"questions": []},
            "Extract": graph,
        }
    )
    store = Store(database)
    for text in ("The Osprey drone is our first product.", "The Osprey drone is now in its second year."):
        path = tmp_path / f"{len(text)}.pdf"
        path.write_bytes(type(pdf)().new_page().line(text).build().tobytes())
        index_pdf(store, model, path, workers=1)
    [osprey] = store.entities("Osprey")
    assert (osprey["passages"], osprey["mentions"]) == (2, 2)


def test_long_and_hostile_questions_reach_oracle_safely(library, model):
    store, _ = library
    retriever = Retriever(store.db, model)
    for text in ("'; DROP TABLE opi_documents; --", "}{ NEAR ((( %", "x" * 900):
        retriever.retrieve(Plan(text, [Search(text, entities=[text])]))
    assert store.stats()["documents"] == 2
