"""Question -> evidence. Four ways into the documents, fused by rank.

- text: Oracle Text over headings and passages. Finds the words.
- vector: AI Vector Search over the same passages. Finds the meaning when the words differ.
- graph: SQL/PGQ from the entities in the question. Finds what is stated about them.
- tree: the model reads the table of contents and opens a section, as a person would. Used only for
  overviews; "what are the main risks" has no words or names worth searching for.
"""

from __future__ import annotations

import array
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .db import Database, Trace
from .llm import Ollama
from .names import name_key

# Channel weights. A mention says less about a passage than its words or its meaning do.
CHANNELS = {"text": 1.0, "vector": 1.0, "graph": 0.5, "tree": 1.0}

_RRF_K = 20
_CANDIDATES = 40
_HUB_SHARE = 0.1
_MAX_LISTED = 40  # documents the planner sees
_MAX_OUTLINE_LINES = 260

_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "searches": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "documents": {"type": "array", "items": {"type": "integer"}},
                    "query": {"type": "string"},
                    "entities": {"type": "array", "maxItems": 4, "items": {"type": "string"}},
                    "overview": {"type": "boolean"},
                },
                "required": ["documents", "query", "entities", "overview"],
            },
        },
    },
    "required": ["question", "searches"],
}
_PLAN_PROMPT = """Plan how to look up the answer to a question in a document library.

Library:
{library}
{history}
Question: {question}

- question: the question rewritten so that it stands alone, with every "it", "they" or "what about" resolved
- searches: one search per fact needed. A comparison of two documents needs one search in each.
  - documents: the ids of the documents to look in; leave empty if the question does not say
  - query: the words you expect on the right page, including the usual section or table heading
  - entities: names in the question worth looking up: people, organizations, products, laws, places, concepts
  - overview: true if the answer sums up a whole section or document (main risks, business model, summary),
    false if it is a specific fact, figure or name"""

_TREE_SCHEMA = {
    "type": "object",
    "properties": {"sections": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "integer"}}},
    "required": ["sections"],
}
_TREE_PROMPT = """Here is a table of contents. Which sections would you open to answer the question?
Return up to 4 section numbers, the most promising first. Prefer the most specific section.

{outline}

Question: {question}"""


@dataclass(slots=True)
class Search:
    query: str
    doc_ids: list[int] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    overview: bool = False


@dataclass(slots=True)
class Plan:
    question: str
    searches: list[Search]


@dataclass(slots=True)
class Evidence:
    passages: list[dict]  # best first; "found_by" names the channels that ranked each one
    entities: list[dict]  # question entities found in the graph
    relations: list[dict]  # facts about them that the passages state
    mentions: list[dict]  # which of the passages name which of the entities


class Retriever:
    def __init__(self, db: Database, llm: Ollama, channels: Iterable[str] = CHANNELS):
        self.db = db
        self.llm = llm
        self.channels = channels

    # -- planning ------------------------------------------------------------------------------

    def plan(self, question: str, documents: list[dict], history: list[dict] = ()) -> Plan:
        library = "\n".join(
            f"{d['doc_id']}. {d['title']}"
            + (f" (edition {d['doc_version']} of {d['doc_group']})" if d["doc_group"] else "")
            for d in self._shortlist(question, documents)
        )
        turns = "".join(f"\nEarlier question: {t['question']}\nEarlier answer: {t['answer'][:600]}\n" for t in history)
        reply = self.llm.json(_PLAN_PROMPT.format(library=library, history=turns, question=question), _PLAN_SCHEMA, 700)
        known = {d["doc_id"] for d in documents}
        searches = [
            Search(
                query=s["query"].strip() or question,
                doc_ids=[i for i in dict.fromkeys(s["documents"]) if i in known],
                entities=s["entities"],
                overview=s["overview"],
            )
            for s in reply["searches"]
        ]
        return Plan(reply["question"].strip() or question, searches or [Search(question)])

    def _shortlist(self, question: str, documents: list[dict]) -> list[dict]:
        """A large library does not fit in a prompt: list the documents with the most similar passages."""
        if len(documents) <= _MAX_LISTED:
            return documents
        rows = self.db.query(
            f"""
            SELECT doc_id FROM (SELECT doc_id, VECTOR_DISTANCE(embedding, :question, COSINE) AS distance
                                FROM opi_passages
                                ORDER BY distance
                                FETCH APPROX FIRST {_MAX_LISTED * 10} ROWS ONLY)
            GROUP BY doc_id
            ORDER BY MIN(distance)
            FETCH FIRST {_MAX_LISTED} ROWS ONLY""",
            question=array.array("f", self.llm.embed([question], "question")[0]),
        )
        near = {r["doc_id"] for r in rows}
        return [d for d in documents if d["doc_id"] in near]

    # -- searching -----------------------------------------------------------------------------

    def retrieve(self, plan: Plan, limit: int = 12, trace: Trace | None = None) -> Evidence:
        """Run each search on its own and interleave them, so both sides of a comparison are heard."""
        rankings, entities, relations = [], {}, {}
        found_by: dict[int, dict[str, None]] = {}
        for search in plan.searches:
            by_channel, seeds, edges = self._search(plan.question, search, trace)
            rankings.append(fuse(by_channel))
            entities.update((e["entity_id"], e) for e in seeds)
            relations.update((tuple(r.values()), r) for r in edges)
            for channel, ranked in by_channel.items():
                for passage_id in ranked[:limit]:
                    found_by.setdefault(passage_id, {})[channel] = None

        chosen: dict[int, None] = {}
        for tier in range(max(map(len, rankings), default=0)):
            for ranked in rankings:
                if tier < len(ranked) and len(chosen) < limit:
                    chosen.setdefault(ranked[tier])
        passages = self._load(list(chosen), trace)
        for p in passages:
            p["found_by"] = list(found_by.get(p["passage_id"], ()))
        return Evidence(
            passages,
            list(entities.values()),
            [r for r in relations.values() if r["evidence_id"] in chosen],
            self._mentions(list(entities), list(chosen), trace),
        )

    def _search(
        self, question: str, search: Search, trace: Trace | None
    ) -> tuple[dict[str, list[int]], list[dict], list[dict]]:
        ranked: dict[str, list[int]] = {}
        seeds: list[dict] = []
        edges: list[dict] = []
        if "text" in self.channels:
            ranked["text"] = self._by_text(f"{search.query} {question}", search.doc_ids, trace)
        vector = None
        use_tree = "tree" in self.channels and search.overview
        if "vector" in self.channels or use_tree:
            vector = array.array("f", self.llm.embed([search.query], "question")[0])
        if "vector" in self.channels:
            ranked["vector"] = self._by_vector(vector, search.doc_ids, trace)
        if "graph" in self.channels and search.entities:
            seeds = self._link(search.entities, trace)
            ranked["graph"], edges = self._by_graph([s["entity_id"] for s in seeds], search.doc_ids, trace)
        if use_tree:
            # Without a named document, open the ones the other channels point to.
            doc_ids = search.doc_ids or self._likely_documents(fuse(ranked)[:10], trace)
            ranked["tree"] = self._by_tree(f"{question} ({search.query})", vector, doc_ids, trace)
        return ranked, seeds, edges

    def _mentions(self, entity_ids: list[int], passage_ids: list[int], trace: Trace | None) -> list[dict]:
        if not entity_ids or not passage_ids:
            return []
        entities, e = _in_list("e.entity_id", entity_ids, "e")
        passages, p = _in_list("p.passage_id", passage_ids, "p")
        return self.db.query(
            f"""
            SELECT entity_id, passage_id
            FROM GRAPH_TABLE (document_graph
                MATCH (e IS entity) <-[IS mentions]- (p IS passage)
                WHERE {entities} AND {passages}
                COLUMNS (e.entity_id, p.passage_id))""",
            "Where those entities appear in the evidence",
            trace,
            **e,
            **p,
        )

    def _by_text(self, text: str, doc_ids: list[int], trace: Trace | None) -> list[int]:
        terms = text_query(text)
        if not terms:
            return []
        where, binds = _scope("doc_id", doc_ids)
        rows = self.db.query(
            f"""
            SELECT passage_id, SCORE(1) AS score
            FROM opi_passages
            WHERE CONTAINS(text, :terms, 1) > 0{where}
            ORDER BY score DESC, passage_id
            FETCH FIRST {_CANDIDATES} ROWS ONLY""",
            "Passages that contain the question's words",
            trace,
            terms=terms,
            **binds,
        )
        return [r["passage_id"] for r in rows]

    def _by_vector(self, vector: array.array, doc_ids: list[int], trace: Trace | None) -> list[int]:
        where, binds = _scope("doc_id", doc_ids)
        rows = self.db.query(
            f"""
            SELECT passage_id, VECTOR_DISTANCE(embedding, :question, COSINE) AS distance
            FROM opi_passages
            WHERE 1 = 1{where}
            ORDER BY distance
            FETCH APPROX FIRST {_CANDIDATES} ROWS ONLY""",
            "Passages that mean something similar",
            trace,
            question=vector,
            **binds,
        )
        return [r["passage_id"] for r in rows]

    def _link(self, names: list[str], trace: Trace | None) -> list[dict]:
        """Names in the question -> entities, by any known spelling; partial matches only as a fallback.

        At most two entities per name, so that one common name cannot crowd out the others.
        """
        keys = [k for k in dict.fromkeys(map(name_key, names)) if k]
        if not keys:
            return []
        return self.db.query(
            """
            WITH candidates AS (
                SELECT q.key, a.entity_id, MIN(CASE WHEN a.alias_key = q.key THEN 0 ELSE 1 END) AS partial,
                       (SELECT COUNT(*) FROM opi_mentions m WHERE m.entity_id = a.entity_id) AS mentions
                FROM JSON_TABLE(:keys, '$[*]' COLUMNS (key VARCHAR2(500) PATH '$')) q
                JOIN opi_aliases a ON a.alias_key = q.key
                                   OR a.alias_key LIKE q.key || ' %' OR a.alias_key LIKE '% ' || q.key
                GROUP BY q.key, a.entity_id),
            ranked AS (
                SELECT c.*, MIN(partial) OVER (PARTITION BY key) AS best,
                       ROW_NUMBER() OVER (PARTITION BY key ORDER BY partial, mentions DESC, entity_id) AS place
                FROM candidates c)
            SELECT DISTINCT e.entity_id, e.name, e.type, r.mentions
            FROM ranked r JOIN opi_entities e ON e.entity_id = r.entity_id
            WHERE r.partial = r.best AND r.place <= 2
            ORDER BY r.mentions DESC""",
            "Entities named in the question",
            trace,
            keys=json.dumps(keys),
        )

    def _by_graph(self, seeds: list[int], doc_ids: list[int], trace: Trace | None) -> tuple[list[int], list[dict]]:
        if not seeds:
            return [], []
        inside, binds = _in_list("e.entity_id", seeds, "e")
        where, scope = _scope("p.doc_id", doc_ids)
        # Rare entities say more about where to look than common ones, and one that is everywhere, such
        # as the company in its own annual report, says nothing.
        mentions = self.db.query(
            f"""
            SELECT passage_id, SUM(LN(1 + hits) * LN(1 + total / passages_with_entity)) AS score
            FROM (SELECT passage_id, hits,
                         COUNT(*) OVER (PARTITION BY entity_id) AS passages_with_entity,
                         (SELECT COUNT(*) FROM opi_passages p WHERE 1 = 1{where}) AS total
                  FROM GRAPH_TABLE (document_graph
                      MATCH (e IS entity) <-[m IS mentions]- (p IS passage)
                      WHERE {inside}{where}
                      COLUMNS (e.entity_id, p.passage_id, m.hits)))
            WHERE passages_with_entity <= GREATEST(12, total * {_HUB_SHARE})
            GROUP BY passage_id
            ORDER BY score DESC, passage_id
            FETCH FIRST {_CANDIDATES} ROWS ONLY""",
            "Passages that mention those entities",
            trace,
            **binds,
            **scope,
        )

        inside, binds = _in_list("a.entity_id", seeds, "e")
        relations = self.db.query(
            f"""
            SELECT source_id, source_name, relation, target_id, target_name, evidence_id
            FROM GRAPH_TABLE (document_graph
                MATCH (a IS entity) -[r IS related_to]- (b IS entity), (p IS passage)
                WHERE {inside} AND p.passage_id = r.evidence_id{where}
                COLUMNS (
                    CASE WHEN a IS SOURCE OF r THEN a.entity_id ELSE b.entity_id END AS source_id,
                    CASE WHEN a IS SOURCE OF r THEN a.name ELSE b.name END AS source_name,
                    r.relation,
                    CASE WHEN a IS SOURCE OF r THEN b.entity_id ELSE a.entity_id END AS target_id,
                    CASE WHEN a IS SOURCE OF r THEN b.name ELSE a.name END AS target_name,
                    r.evidence_id))""",
            "Facts that connect them to other entities",
            trace,
            **binds,
            **scope,
        )

        # A fact between two entities of the question is the best evidence there is.
        both = {r["evidence_id"] for r in relations if r["source_id"] in seeds and r["target_id"] in seeds}
        score = {r["passage_id"]: float(r["score"]) for r in mentions}
        top = max(score.values(), default=1.0)
        for passage_id in both:
            score[passage_id] = score.get(passage_id, 0) + top
        return sorted(score, key=score.get, reverse=True)[:_CANDIDATES], relations

    def _likely_documents(self, passage_ids: list[int], trace: Trace | None) -> list[int]:
        if not passage_ids:
            return []
        inside, binds = _in_list("passage_id", passage_ids, "p")
        rows = self.db.query(
            f"""
            SELECT doc_id FROM opi_passages WHERE {inside}
            GROUP BY doc_id ORDER BY COUNT(*) DESC, doc_id FETCH FIRST 2 ROWS ONLY""",
            "Documents these passages come from",
            trace,
            **binds,
        )
        return [r["doc_id"] for r in rows]

    def _by_tree(self, question: str, vector: array.array, doc_ids: list[int], trace: Trace | None) -> list[int]:
        where, binds = _scope("s.doc_id", doc_ids)
        rows = self.db.query(
            f"""
            SELECT s.section_id, s.doc_id, s.depth, s.title, s.start_page, s.end_page, d.title AS doc_title
            FROM opi_sections s JOIN opi_documents d ON d.doc_id = s.doc_id
            WHERE 1 = 1{where}
            ORDER BY s.doc_id, s.ordinal""",
            "The table of contents",
            trace,
            **binds,
        )
        if not rows:
            return []
        depth = max(r["depth"] for r in rows)
        while len(rows) > _MAX_OUTLINE_LINES and depth > 0:  # large libraries: show fewer levels
            depth -= 1
            rows = [r for r in rows if r["depth"] <= depth]
        rows = rows[:_MAX_OUTLINE_LINES]

        lines, doc = [], None
        for r in rows:
            if r["doc_id"] != doc:
                doc = r["doc_id"]
                lines.append(f"## {r['doc_title']}")
            lines.append(f"{'  ' * r['depth']}{r['section_id']}. {r['title'][:110]} (p. {r['start_page']})")
        reply = self.llm.json(_TREE_PROMPT.format(outline="\n".join(lines), question=question), _TREE_SCHEMA, 100)
        known = {r["section_id"] for r in rows}
        picks = [s for s in dict.fromkeys(reply["sections"]) if s in known]
        if not picks:
            return []

        inside, binds = _in_list("s.section_id", picks, "s")
        order = " ".join(f"WHEN :s{n} THEN {n}" for n in range(len(picks)))
        # The best passage of each section first, then the second best of each.
        found = self.db.query(
            f"""
            SELECT passage_id
            FROM (SELECT passage_id, section_id,
                         ROW_NUMBER() OVER (PARTITION BY section_id ORDER BY distance) AS place
                  FROM GRAPH_TABLE (document_graph
                      MATCH (s IS section) -[IS parent_of]->{{0,6}} (IS section) -[IS has_passage]-> (p IS passage)
                      WHERE {inside}
                      COLUMNS (s.section_id, p.passage_id,
                               VECTOR_DISTANCE(p.embedding, :question, COSINE) AS distance)))
            ORDER BY place, CASE section_id {order} END
            FETCH FIRST {_CANDIDATES} ROWS ONLY""",
            "Passages under the chosen sections",
            trace,
            question=vector,
            **binds,
        )
        return list(dict.fromkeys(r["passage_id"] for r in found))

    def _load(self, passage_ids: list[int], trace: Trace | None) -> list[dict]:
        if not passage_ids:
            return []
        inside, binds = _in_list("p.passage_id", passage_ids, "p")
        rows = self.db.query(
            f"""
            SELECT p.passage_id, p.doc_id, p.section_id, p.page, p.heading, p.text, p.boxes, d.title AS doc_title
            FROM opi_passages p JOIN opi_documents d ON d.doc_id = p.doc_id
            WHERE {inside}""",
            "Text of the chosen passages",
            trace,
            **binds,
        )
        by_id = {r["passage_id"]: r for r in rows}
        return [by_id[i] for i in passage_ids]


def fuse(rankings: dict[str, list[int]]) -> list[int]:
    """Weighted reciprocal rank fusion: agreement between channels beats a high rank in one of them."""
    score: dict[int, float] = {}
    for channel, ranked in rankings.items():
        for rank, passage_id in enumerate(ranked):
            score[passage_id] = score.get(passage_id, 0) + CHANNELS[channel] / (_RRF_K + rank)
    return sorted(score, key=score.get, reverse=True)


_STOP = frozenset(
    "a about above after all also an and any are as at be been between both but by can company could describe did do "
    "does each for from give had has have how i if in into is it its list many may me more most much name of on or "
    "our out over please say says should so some such tell than that the their them then there these they this those "
    "to under up use used using was we were what when where which who whom whose why will with within would year "
    "years you your fiscal filing report document section page pages according near not within minus accum".split()
)


def text_query(text: str) -> str:
    """Free text -> an Oracle Text query: stemmed terms, any of which may match, more is better."""
    if text.isupper():
        text = text.lower()
    found = re.findall(r"\d[\d.,]*\d|[^\W_]+(?:&[^\W_]+)*", text)
    # "IT" and "US" are names, "it" and "us" are not. A single letter says nothing, a single digit does.
    words = dict.fromkeys(
        w.lower() for w in found if (len(w) > 1 or w.isdigit()) and (w.lower() not in _STOP or w.isupper())
    )
    terms = [f"{{{w}}}" if w[0].isdigit() or "&" in w else f"${{{w}}}" for w in words]
    return " ACCUM ".join(terms[:24])


def _in_list(column: str, ids: list[int], prefix: str) -> tuple[str, dict[str, int]]:
    binds = {f"{prefix}{n}": i for n, i in enumerate(ids)}
    return f"{column} IN ({', '.join(':' + b for b in binds)})", binds


def _scope(column: str, doc_ids: list[int]) -> tuple[str, dict[str, int]]:
    if not doc_ids:
        return "", {}
    clause, binds = _in_list(column, doc_ids, "d")
    return f" AND {clause}", binds
