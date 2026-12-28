-- OraclePageIndex schema: nine tables and one property graph over them.
-- Applied by `oracle-pageindex init`; safe to re-run. Requires Oracle AI Database 26ai (Free is fine).

-- Vertices -----------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS opi_documents (
    doc_id         NUMBER GENERATED ALWAYS AS IDENTITY (NOCACHE) PRIMARY KEY,  -- people type these ids
    name           VARCHAR2(500)  NOT NULL,
    title          VARCHAR2(1000) NOT NULL,
    subject        VARCHAR2(500),                 -- who or what the document is about
    description    VARCHAR2(4000),
    questions      JSON,                          -- a few that the document answers, to start from
    doc_group      VARCHAR2(200),                 -- successive editions share a group
    doc_version    NUMBER,
    previous_id    NUMBER REFERENCES opi_documents ON DELETE SET NULL,
    page_count     NUMBER         NOT NULL,
    page_labels    JSON           NOT NULL,       -- the number printed on each page, "" where there is none
    unread_pages   JSON           NOT NULL,       -- pages without a text layer
    outline_source VARCHAR2(20)   NOT NULL,       -- bookmarks | typography | pages
    embed_model    VARCHAR2(200)  NOT NULL,       -- vectors of different models cannot be compared
    sha256         VARCHAR2(64)   NOT NULL UNIQUE,
    pdf            BLOB           NOT NULL,
    created_at     TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL,
    UNIQUE (doc_group, doc_version)
);

CREATE TABLE IF NOT EXISTS opi_sections (
    section_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc_id     NUMBER         NOT NULL REFERENCES opi_documents ON DELETE CASCADE,
    parent_id  NUMBER         REFERENCES opi_sections ON DELETE CASCADE,
    ordinal    NUMBER         NOT NULL,           -- reading order within the document
    depth      NUMBER         NOT NULL,
    title      VARCHAR2(1000) NOT NULL,
    start_page NUMBER         NOT NULL,
    end_page   NUMBER         NOT NULL
);

CREATE TABLE IF NOT EXISTS opi_passages (
    passage_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    section_id NUMBER         NOT NULL REFERENCES opi_sections ON DELETE CASCADE,
    doc_id     NUMBER         NOT NULL REFERENCES opi_documents ON DELETE CASCADE,
    ordinal    NUMBER         NOT NULL,
    page       NUMBER         NOT NULL,
    heading    VARCHAR2(4000) NOT NULL,           -- "Item 7 > Gross Margin", searched with the text
    text       CLOB           NOT NULL,
    boxes      JSON           NOT NULL,           -- where it is printed: [x0, y0, x1, y1] as page fractions
    embedding  VECTOR(*, FLOAT32) NOT NULL        -- of heading and text
);

CREATE TABLE IF NOT EXISTS opi_entities (
    entity_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name      VARCHAR2(500) NOT NULL,
    type      VARCHAR2(30)  NOT NULL,
    embedding VECTOR(*, FLOAT32)                  -- of the name, to find duplicate entities
);

CREATE TABLE IF NOT EXISTS opi_turns (
    turn_id    NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id VARCHAR2(36) NOT NULL,
    question   VARCHAR2(4000) NOT NULL,
    answer     CLOB,
    asked_at   TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL
);

-- Edges --------------------------------------------------------------------------------------
-- parent_of, contains, has_passage and supersedes need no tables: they are the foreign keys above.

CREATE TABLE IF NOT EXISTS opi_aliases (
    alias_key VARCHAR2(500) NOT NULL,             -- normalised; writers lock the table to keep one key with one entity
    alias     VARCHAR2(500) NOT NULL,
    entity_id NUMBER        NOT NULL REFERENCES opi_entities ON DELETE CASCADE,
    PRIMARY KEY (alias_key, alias)
);

CREATE TABLE IF NOT EXISTS opi_mentions (
    passage_id NUMBER NOT NULL REFERENCES opi_passages ON DELETE CASCADE,
    entity_id  NUMBER NOT NULL REFERENCES opi_entities ON DELETE CASCADE,
    hits       NUMBER NOT NULL,
    PRIMARY KEY (entity_id, passage_id)
) ORGANIZATION INDEX;

CREATE TABLE IF NOT EXISTS opi_relations (
    relation_id NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id   NUMBER       NOT NULL REFERENCES opi_entities ON DELETE CASCADE,
    target_id   NUMBER       NOT NULL REFERENCES opi_entities ON DELETE CASCADE,
    relation    VARCHAR2(40) NOT NULL,
    passage_id  NUMBER       NOT NULL REFERENCES opi_passages ON DELETE CASCADE,  -- the evidence
    UNIQUE (source_id, target_id, relation, passage_id)
);

CREATE TABLE IF NOT EXISTS opi_citations (
    turn_id    NUMBER NOT NULL REFERENCES opi_turns ON DELETE CASCADE,
    passage_id NUMBER NOT NULL REFERENCES opi_passages ON DELETE CASCADE,
    marker     NUMBER NOT NULL,                   -- the [n] printed in the answer
    PRIMARY KEY (turn_id, passage_id)
);

-- Indexes: every foreign key that a traversal follows ----------------------------------------

CREATE INDEX IF NOT EXISTS opi_documents_previous ON opi_documents (previous_id);
CREATE INDEX IF NOT EXISTS opi_sections_doc      ON opi_sections (doc_id, ordinal);
CREATE INDEX IF NOT EXISTS opi_sections_parent   ON opi_sections (parent_id);
CREATE INDEX IF NOT EXISTS opi_passages_section  ON opi_passages (section_id);
CREATE INDEX IF NOT EXISTS opi_passages_doc      ON opi_passages (doc_id, ordinal);
CREATE INDEX IF NOT EXISTS opi_aliases_entity    ON opi_aliases (entity_id);
CREATE INDEX IF NOT EXISTS opi_mentions_passage  ON opi_mentions (passage_id);
CREATE INDEX IF NOT EXISTS opi_relations_target  ON opi_relations (target_id);
CREATE INDEX IF NOT EXISTS opi_relations_passage ON opi_relations (passage_id);
CREATE INDEX IF NOT EXISTS opi_citations_passage ON opi_citations (passage_id);
CREATE INDEX IF NOT EXISTS opi_turns_session     ON opi_turns (session_id, turn_id);

-- Oracle Text over heading + body, so "gross margin 2024" finds a table that never says "gross margin".
BEGIN
    ctx_ddl.create_preference('opi_passage_store', 'MULTI_COLUMN_DATASTORE');
    ctx_ddl.set_attribute('opi_passage_store', 'columns', 'heading, text');
EXCEPTION
    WHEN OTHERS THEN
        IF SQLERRM NOT LIKE '%DRG-10701%' THEN RAISE; END IF;  -- the preference already exists
END;
/

CREATE SEARCH INDEX IF NOT EXISTS opi_passages_text ON opi_passages (text) FOR TEXT
    PARAMETERS ('DATASTORE opi_passage_store SYNC (ON COMMIT)');

-- The property graph -------------------------------------------------------------------------
-- Metadata only: no data is copied, and the graph is never out of date.

CREATE OR REPLACE PROPERTY GRAPH document_graph
    VERTEX TABLES (
        opi_documents KEY (doc_id) LABEL document
            PROPERTIES (doc_id, name, title, subject, doc_group, doc_version, page_count),
        opi_sections KEY (section_id) LABEL section
            PROPERTIES (section_id, doc_id, title, depth, ordinal, start_page, end_page),
        opi_passages KEY (passage_id) LABEL passage
            PROPERTIES (passage_id, doc_id, page, ordinal, heading, text, boxes, embedding),
        opi_entities KEY (entity_id) LABEL entity
            PROPERTIES (entity_id, name, type, embedding),
        opi_turns KEY (turn_id) LABEL turn
            PROPERTIES (turn_id, session_id, question, asked_at)
    )
    EDGE TABLES (
        opi_documents AS supersedes KEY (doc_id)
            SOURCE KEY (doc_id) REFERENCES opi_documents (doc_id)
            DESTINATION KEY (previous_id) REFERENCES opi_documents (doc_id)
            LABEL supersedes NO PROPERTIES,
        opi_sections AS contains KEY (section_id)
            SOURCE KEY (doc_id) REFERENCES opi_documents (doc_id)
            DESTINATION KEY (section_id) REFERENCES opi_sections (section_id)
            LABEL contains NO PROPERTIES,
        opi_sections AS parent_of KEY (section_id)
            SOURCE KEY (parent_id) REFERENCES opi_sections (section_id)
            DESTINATION KEY (section_id) REFERENCES opi_sections (section_id)
            LABEL parent_of NO PROPERTIES,
        opi_passages AS has_passage KEY (passage_id)
            SOURCE KEY (section_id) REFERENCES opi_sections (section_id)
            DESTINATION KEY (passage_id) REFERENCES opi_passages (passage_id)
            LABEL has_passage NO PROPERTIES,
        opi_mentions KEY (entity_id, passage_id)
            SOURCE KEY (passage_id) REFERENCES opi_passages (passage_id)
            DESTINATION KEY (entity_id) REFERENCES opi_entities (entity_id)
            LABEL mentions PROPERTIES (hits),
        opi_relations KEY (relation_id)
            SOURCE KEY (source_id) REFERENCES opi_entities (entity_id)
            DESTINATION KEY (target_id) REFERENCES opi_entities (entity_id)
            LABEL related_to PROPERTIES (relation_id, relation, passage_id AS evidence_id),
        opi_citations KEY (turn_id, passage_id)
            SOURCE KEY (turn_id) REFERENCES opi_turns (turn_id)
            DESTINATION KEY (passage_id) REFERENCES opi_passages (passage_id)
            LABEL cites PROPERTIES (marker)
    );
