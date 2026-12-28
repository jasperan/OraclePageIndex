"""Everything the project reads from or writes to Oracle, one method per question asked of it."""

from __future__ import annotations

import array
import json
import re
from dataclasses import dataclass

import oracledb

from .db import Database
from .extract import Graph, Profile
from .names import NameIndex, name_key
from .outline import Outline


class DuplicateDocument(ValueError):
    pass


@dataclass(slots=True)
class DocumentFile:
    name: str
    sha256: str
    data: bytes
    embed_model: str
    group: str | None = None
    version: int | None = None


class Store:
    def __init__(self, db: Database):
        self.db = db

    # -- documents -----------------------------------------------------------------------------

    def documents(self) -> list[dict]:
        return self.db.query("""
            SELECT d.doc_id, d.name, d.title, d.subject, d.description, d.questions, d.doc_group, d.doc_version,
                   d.page_count, d.page_labels, d.unread_pages, d.outline_source, d.embed_model, d.created_at,
                   (SELECT COUNT(*) FROM opi_sections s WHERE s.doc_id = d.doc_id) AS sections,
                   (SELECT COUNT(*) FROM opi_passages p WHERE p.doc_id = d.doc_id) AS passages
            FROM opi_documents d
            ORDER BY d.doc_group NULLS LAST, d.doc_version, d.doc_id""")

    def find_by_hash(self, sha256: str) -> dict | None:
        rows = self.db.query("SELECT doc_id, title FROM opi_documents WHERE sha256 = :h", h=sha256)
        return rows[0] if rows else None

    def file_hash(self, doc_id: int) -> str | None:
        rows = self.db.query("SELECT sha256 FROM opi_documents WHERE doc_id = :id", id=doc_id)
        return rows[0]["sha256"] if rows else None

    def pdf(self, doc_id: int) -> bytes | None:
        rows = self.db.query("SELECT pdf FROM opi_documents WHERE doc_id = :id", id=doc_id)
        return rows[0]["pdf"] if rows else None

    def outline(self, doc_id: int) -> list[dict]:
        return self.db.query(
            """
            SELECT section_id, parent_id, depth, title, start_page, end_page
            FROM opi_sections WHERE doc_id = :id ORDER BY ordinal""",
            id=doc_id,
        )

    def save_document(
        self,
        file: DocumentFile,
        profile: Profile,
        outline: Outline,
        graph: Graph,
        headings: list[str],  # one per section
        vectors: list[list[float]],  # one per passage
        questions: list[str],
    ) -> int:
        """Write a document and its whole graph in one transaction."""
        with self.db.transaction() as cur:
            doc_id = self._insert_document(cur, file, profile, outline, questions)
            passage_ids = self._insert_outline(cur, doc_id, outline, headings, vectors)
            entity_ids, new_names = self._upsert_entities(cur, graph)
            self._link_mentions(cur, doc_id, new_names)
            relations = {
                (entity_ids[s], entity_ids[t], r, passage_ids[p])
                for s, r, t, p in graph.relations
                if entity_ids[s] != entity_ids[t]
            }
            _insert_many(
                cur,
                "INSERT INTO opi_relations (source_id, target_id, relation, passage_id) VALUES (:1, :2, :3, :4)",
                sorted(relations),
            )
        return doc_id

    def _insert_document(
        self, cur, file: DocumentFile, profile: Profile, outline: Outline, questions: list[str]
    ) -> int:
        out = cur.var(int)
        previous = None
        if file.group:
            cur.execute(
                """
                SELECT doc_id FROM opi_documents WHERE doc_group = :g AND doc_version < :v
                ORDER BY doc_version DESC FETCH FIRST 1 ROW ONLY""",
                g=file.group,
                v=file.version,
            )
            row = cur.fetchone()
            previous = row[0] if row else None
        cur.setinputsizes(pdf=oracledb.DB_TYPE_BLOB)
        try:
            cur.execute(
                """
                INSERT INTO opi_documents (name, title, subject, description, questions, doc_group, doc_version, previous_id,
                                           page_count, page_labels, unread_pages, outline_source, embed_model, sha256, pdf)
                VALUES (:name, :title, :subject, :description, :questions, :grp, :ver, :previous, :pages, :labels, :unread, :source, :model, :sha, :pdf)
                RETURNING doc_id INTO :out""",
                name=file.name,
                title=profile.title,
                subject=profile.subject,
                description=profile.description,
                questions=json.dumps(questions),
                grp=file.group,
                ver=file.version,
                previous=previous,
                pages=outline.page_count,
                labels=json.dumps(outline.labels),
                unread=json.dumps(outline.unread),
                source=outline.source,
                model=file.embed_model,
                sha=file.sha256,
                pdf=file.data,
                out=out,
            )
        except oracledb.IntegrityError as e:
            raise DuplicateDocument(
                f"{file.name} is already indexed, or {file.group!r} already has version {file.version}"
            ) from e
        doc_id = out.getvalue()[0]
        if file.group:  # an edition added out of order slots into the chain
            cur.execute(
                """
                UPDATE opi_documents SET previous_id = :id
                WHERE doc_id = (SELECT doc_id FROM opi_documents WHERE doc_group = :g AND doc_version > :v
                                ORDER BY doc_version FETCH FIRST 1 ROW ONLY)""",
                id=doc_id,
                g=file.group,
                v=file.version,
            )
        return doc_id

    def _insert_outline(
        self, cur, doc_id: int, outline: Outline, headings: list[str], vectors: list[list[float]]
    ) -> list[int]:
        sections = outline.sections
        section_ids = _insert_returning(
            cur,
            """INSERT INTO opi_sections (doc_id, ordinal, depth, title, start_page, end_page)
                    VALUES (:1, :2, :3, :4, :5, :6) RETURNING section_id INTO :7""",
            [(doc_id, n, s.depth, s.title[:250], s.start_page, s.end_page) for n, s in enumerate(sections)],
        )
        _insert_many(
            cur,
            "UPDATE opi_sections SET parent_id = :1 WHERE section_id = :2",
            [(section_ids[s.parent], section_ids[n]) for n, s in enumerate(sections) if s.parent is not None],
        )
        rows = []
        for n, section in enumerate(sections):
            for p in section.passages:
                vector = array.array("f", vectors[len(rows)])
                rows.append(
                    (section_ids[n], doc_id, len(rows), p.page, headings[n], p.text, json.dumps(p.boxes), vector)
                )
        return _insert_returning(
            cur,
            """INSERT INTO opi_passages (section_id, doc_id, ordinal, page, heading, text, boxes, embedding)
                    VALUES (:1, :2, :3, :4, :5, :6, :7, :8) RETURNING passage_id INTO :9""",
            rows,
        )

    def _link_mentions(self, cur, doc_id: int, new_names: set[str]) -> None:
        """An entity is mentioned wherever one of its names is printed, whichever document introduced the name.

        Otherwise an edition would seem silent about a name only because the model did not propose it there.
        """
        cur.execute("SELECT alias, entity_id FROM opi_aliases")
        names = NameIndex(dict(cur.fetchall()))
        fresh = NameIndex(dict.fromkeys(new_names, True))
        cur.execute("SELECT passage_id, text FROM opi_passages WHERE doc_id = :id", id=doc_id)
        passages = dict(cur.fetchall())
        phrases = sorted(re.sub(r"[{}]", " ", name) for name in new_names)
        for i in range(0, len(phrases), 50):  # Oracle Text finds the older passages worth another look
            cur.execute(
                "SELECT passage_id, text FROM opi_passages WHERE doc_id <> :id AND CONTAINS(text, :names) > 0",
                id=doc_id,
                names=" OR ".join(f"{{{phrase}}}" for phrase in phrases[i : i + 50]),
            )
            passages.update((p, text) for p, text in cur if fresh.count(text))
        _insert_many(cur, "DELETE FROM opi_mentions WHERE passage_id = :1", [(p,) for p in passages])
        _insert_many(
            cur,
            "INSERT INTO opi_mentions (passage_id, entity_id, hits) VALUES (:1, :2, :3)",
            [(p, entity_id, hits) for p, text in passages.items() for entity_id, hits in names.count(text).items()],
        )

    def _upsert_entities(self, cur, graph: Graph) -> tuple[list[int], set[str]]:
        """The id of each entity, and the spellings the library did not know.

        An entity is reused when any of its spellings is known, whichever document introduced it.

        When this document defines "FASB" as a name that another one spelled out, two known entities
        turn out to be one, and they are merged.
        """
        cur.execute("LOCK TABLE opi_aliases IN EXCLUSIVE MODE")  # two runs must not both create an entity
        cur.execute("SELECT alias_key, alias, entity_id FROM opi_aliases")
        rows = cur.fetchall()
        spelled = {alias for _, alias, _ in rows}
        known = {key: entity_id for key, _, entity_id in rows}
        keys = [sorted({name_key(a) for a in e.aliases | {e.name}} - {""}) for e in graph.entities]
        ids: list[int | None] = []
        for ks in keys:
            same = sorted({known[k] for k in ks if k in known})
            for other in same[1:]:
                _merge(cur, same[0], other)
                known = {k: same[0] if v == other else v for k, v in known.items()}
                ids = [same[0] if v == other else v for v in ids]
            ids.append(same[0] if same else None)

        new = [n for n, entity_id in enumerate(ids) if entity_id is None]
        created = _insert_returning(
            cur,
            "INSERT INTO opi_entities (name, type) VALUES (:1, :2) RETURNING entity_id INTO :3",
            [(graph.entities[n].name, graph.entities[n].type) for n in new],
        )
        for n, entity_id in zip(new, created):
            ids[n] = entity_id

        aliases = []
        for entity, entity_id in zip(graph.entities, ids):
            for alias in sorted((entity.aliases | {entity.name}) - spelled):
                if key := name_key(alias):
                    aliases.append((key, alias, known.setdefault(key, entity_id)))
                    spelled.add(alias)
        _insert_many(cur, "INSERT INTO opi_aliases (alias_key, alias, entity_id) VALUES (:1, :2, :3)", aliases)
        return ids, {alias for _, alias, _ in aliases}

    def delete_document(self, doc_id: int) -> bool:
        with self.db.transaction() as cur:
            cur.execute(
                """
                UPDATE opi_documents SET previous_id = (SELECT previous_id FROM opi_documents WHERE doc_id = :id)
                WHERE previous_id = :id""",
                id=doc_id,
            )
            cur.execute("DELETE FROM opi_documents WHERE doc_id = :id", id=doc_id)
            deleted = cur.rowcount > 0
            cur.execute(
                "DELETE FROM opi_entities e WHERE NOT EXISTS (SELECT 1 FROM opi_mentions m WHERE m.entity_id = e.entity_id)"
            )
        return deleted

    # -- entity resolution ---------------------------------------------------------------------

    def entities_without_embedding(self) -> list[dict]:
        return self.db.query("SELECT entity_id, name FROM opi_entities WHERE embedding IS NULL ORDER BY entity_id")

    def set_embeddings(self, ids: list[int], vectors: list[list[float]]) -> None:
        with self.db.transaction() as cur:
            _insert_many(
                cur,
                "UPDATE opi_entities SET embedding = :1 WHERE entity_id = :2",
                [(array.array("f", v), i) for i, v in zip(ids, vectors)],
            )

    def similar_entities(self, since_id: int, max_distance: float) -> list[dict]:
        """Pairs with near-identical names where at least one of the two is new."""
        return self.db.query(
            """
            SELECT a.entity_id AS a_id, a.name AS a_name, b.entity_id AS b_id, b.name AS b_name, a.type,
                   VECTOR_DISTANCE(a.embedding, b.embedding, COSINE) AS distance
            FROM opi_entities a JOIN opi_entities b ON b.type = a.type AND b.entity_id < a.entity_id
            WHERE a.entity_id >= :since
              AND VECTOR_DISTANCE(a.embedding, b.embedding, COSINE) < :max_distance
            ORDER BY distance""",
            since=since_id,
            max_distance=max_distance,
        )

    def merge_entities(self, keep: int, drop: int) -> None:
        with self.db.transaction() as cur:
            _merge(cur, keep, drop)

    def mention_counts(self, ids: list[int]) -> dict[int, int]:
        rows = self.db.query(
            """
            SELECT entity_id, COUNT(*) AS n FROM opi_mentions
            WHERE entity_id IN (SELECT id FROM JSON_TABLE(:ids, '$[*]' COLUMNS (id NUMBER PATH '$')))
            GROUP BY entity_id""",
            ids=json.dumps(ids),
        )
        return {r["entity_id"]: r["n"] for r in rows}

    # -- conversations -------------------------------------------------------------------------

    def recent_turns(self, session_id: str, limit: int = 3) -> list[dict]:
        rows = self.db.query(
            """
            SELECT question, answer FROM opi_turns WHERE session_id = :s
            ORDER BY turn_id DESC FETCH FIRST :n ROWS ONLY""",
            s=session_id,
            n=limit,
        )
        return rows[::-1]

    def conversation(self, session_id: str) -> list[dict]:
        """Every turn of a conversation with the passages it cites."""
        turns = self.db.query(
            "SELECT turn_id, question, answer FROM opi_turns WHERE session_id = :s ORDER BY turn_id", s=session_id
        )
        cited = self.db.query(
            """
            SELECT g.*, (SELECT text FROM opi_passages p WHERE p.passage_id = g.passage_id) AS text
            FROM GRAPH_TABLE (document_graph
                MATCH (t IS turn) -[c IS cites]-> (p IS passage) <-[IS has_passage]- (s IS section)
                      <-[IS contains]- (d IS document)
                WHERE t.session_id = :s
                COLUMNS (t.turn_id, c.marker, p.passage_id, p.doc_id, s.section_id, d.title AS doc_title,
                         p.page, p.heading, p.boxes)) g
            ORDER BY turn_id, marker""",
            s=session_id,
        )
        return [
            {
                "question": t["question"],
                "text": t["answer"],
                "citations": [
                    {k: v for k, v in c.items() if k != "turn_id"} for c in cited if c["turn_id"] == t["turn_id"]
                ],
            }
            for t in turns
        ]

    def save_turn(self, session_id: str, question: str, answer: str, cited: dict[int, int]) -> None:
        with self.db.transaction() as cur:
            out = cur.var(int)
            cur.execute(
                """
                INSERT INTO opi_turns (session_id, question, answer) VALUES (:s, :q, :a)
                RETURNING turn_id INTO :out""",
                s=session_id,
                q=question[:1000],
                a=answer,
                out=out,
            )
            turn_id = out.getvalue()[0]
            _insert_many(
                cur,
                "INSERT INTO opi_citations (turn_id, passage_id, marker) VALUES (:1, :2, :3)",
                [(turn_id, passage_id, marker) for passage_id, marker in cited.items()],
            )

    # -- browsing ------------------------------------------------------------------------------

    def stats(self) -> dict:
        return self.db.query("""
            SELECT (SELECT COUNT(*) FROM opi_documents) AS documents,
                   (SELECT NVL(SUM(page_count), 0) FROM opi_documents) AS pages,
                   (SELECT COUNT(*) FROM opi_sections)  AS sections,
                   (SELECT COUNT(*) FROM opi_passages)  AS passages,
                   (SELECT COUNT(*) FROM opi_entities)  AS entities,
                   (SELECT COUNT(*) FROM opi_mentions)  AS mentions,
                   (SELECT COUNT(*) FROM opi_relations) AS relations""")[0]

    def document_counts(self, doc_id: int) -> dict:
        return self.db.query(
            """
            SELECT COUNT(DISTINCT m.entity_id) AS entities, NVL(SUM(m.hits), 0) AS mentions
            FROM opi_mentions m JOIN opi_passages p ON p.passage_id = m.passage_id WHERE p.doc_id = :id""",
            id=doc_id,
        )[0]

    def passage(self, passage_id: int) -> dict | None:
        rows = self.db.query(
            """
            SELECT p.passage_id, p.doc_id, p.section_id, p.page, p.heading, p.text, p.boxes, d.title AS doc_title
            FROM opi_passages p JOIN opi_documents d ON d.doc_id = p.doc_id
            WHERE p.passage_id = :id""",
            id=passage_id,
        )
        return rows[0] if rows else None

    def entities(self, q: str = "", type_: str | None = None, limit: int = 60) -> list[dict]:
        """Best connected first, then most mentioned; ``q`` matches any known spelling.

        By mentions alone, the defined terms of a legal annex ("Participant", "Award") would lead.
        """
        return self.db.query(
            """
            SELECT e.entity_id, e.name, e.type, COUNT(*) AS passages, SUM(m.hits) AS mentions,
                   (SELECT COUNT(*) FROM opi_relations r WHERE e.entity_id IN (r.source_id, r.target_id)) AS relations,
                   COUNT(*) OVER () AS total
            FROM opi_entities e JOIN opi_mentions m ON m.entity_id = e.entity_id
            WHERE (:q IS NULL OR EXISTS (SELECT 1 FROM opi_aliases a WHERE a.entity_id = e.entity_id
                                        AND INSTR(LOWER(a.alias), LOWER(:q)) > 0))
              AND (:kind IS NULL OR e.type = :kind)
            GROUP BY e.entity_id, e.name, e.type
            ORDER BY relations DESC, mentions DESC, e.name
            FETCH FIRST :n ROWS ONLY""",
            q=q.strip(),
            kind=type_,
            n=limit,
        )

    def entity(self, entity_id: int) -> dict | None:
        """One entity with every page it appears on and every fact it takes part in."""
        found = self.db.query("SELECT entity_id, name, type FROM opi_entities WHERE entity_id = :id", id=entity_id)
        if not found:
            return None
        aliases = self.db.query("SELECT alias FROM opi_aliases WHERE entity_id = :id ORDER BY alias", id=entity_id)
        pages = self.db.query(
            """
            SELECT doc_id, page, SUM(hits) AS hits, MIN(passage_id) AS passage_id
            FROM GRAPH_TABLE (document_graph
                MATCH (e IS entity) <-[m IS mentions]- (p IS passage)
                WHERE e.entity_id = :id
                COLUMNS (p.doc_id, p.page, m.hits, p.passage_id))
            GROUP BY doc_id, page ORDER BY doc_id, page""",
            id=entity_id,
        )
        relations = self.db.query(
            """
            SELECT outgoing, relation, other_id, other_name, COUNT(*) AS times, MIN(evidence_id) AS evidence_id
            FROM GRAPH_TABLE (document_graph
                MATCH (e IS entity) -[r IS related_to]- (o IS entity)
                WHERE e.entity_id = :id
                COLUMNS (CASE WHEN e IS SOURCE OF r THEN 1 ELSE 0 END AS outgoing, r.relation,
                         o.entity_id AS other_id, o.name AS other_name, r.evidence_id))
            GROUP BY outgoing, relation, other_id, other_name
            ORDER BY outgoing DESC, relation, times DESC, other_name""",
            id=entity_id,
        )
        return {**found[0], "aliases": [a["alias"] for a in aliases], "pages": pages, "relations": relations}

    def changes(self, group: str, old: int, new: int, type_: str | None = None) -> list[dict]:
        """How often each entity is mentioned in two editions of a document."""
        return self.db.query(
            """
            SELECT entity_id, name, type,
                   SUM(CASE WHEN doc_version = :old THEN hits ELSE 0 END) AS old_hits,
                   SUM(CASE WHEN doc_version = :new THEN hits ELSE 0 END) AS new_hits
            FROM GRAPH_TABLE (document_graph
                MATCH (d IS document) -[IS contains]-> (IS section)
                      -[IS has_passage]-> (IS passage) -[m IS mentions]-> (e IS entity)
                WHERE d.doc_group = :grp AND d.doc_version IN (:old, :new)
                COLUMNS (e.entity_id, e.name, e.type, d.doc_version, m.hits))
            WHERE :kind IS NULL OR type = :kind
            GROUP BY entity_id, name, type
            ORDER BY ABS(new_hits - old_hits) DESC, name""",
            grp=group,
            old=old,
            new=new,
            kind=type_,
        )


def _merge(cur, keep: int, drop: int) -> None:
    """Move every edge of one entity onto another. The dropped name lives on as an alias."""
    cur.execute(
        """
        MERGE INTO opi_mentions t
        USING (SELECT passage_id, hits FROM opi_mentions WHERE entity_id = :d) s
        ON (t.passage_id = s.passage_id AND t.entity_id = :k)
        WHEN MATCHED THEN UPDATE SET t.hits = t.hits + s.hits
        WHEN NOT MATCHED THEN INSERT (passage_id, entity_id, hits) VALUES (s.passage_id, :k, s.hits)""",
        d=drop,
        k=keep,
    )
    cur.execute(
        """
        INSERT INTO opi_relations (source_id, target_id, relation, passage_id)
        SELECT src, dst, relation, passage_id
        FROM (SELECT DECODE(source_id, :d, :k, source_id) AS src, DECODE(target_id, :d, :k, target_id) AS dst,
                     relation, passage_id
              FROM opi_relations WHERE :d IN (source_id, target_id))
        WHERE src <> dst
        MINUS
        SELECT source_id, target_id, relation, passage_id FROM opi_relations""",
        d=drop,
        k=keep,
    )
    cur.execute("UPDATE opi_aliases SET entity_id = :k WHERE entity_id = :d", d=drop, k=keep)
    cur.execute("DELETE FROM opi_entities WHERE entity_id = :d", d=drop)


def _insert_many(cur, sql: str, rows: list[tuple]) -> None:
    if rows:
        cur.executemany(sql, rows)


def _insert_returning(cur, sql: str, rows: list[tuple]) -> list[int]:
    """executemany that also returns the generated ids, in input order."""
    if not rows:
        return []
    out = cur.var(int, arraysize=len(rows))
    width = len(rows[0])
    cur.setinputsizes(*[None] * width, out)
    cur.executemany(sql, rows)
    return [out.getvalue(n)[0] for n in range(len(rows))]
