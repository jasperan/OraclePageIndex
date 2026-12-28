# SQL tour

Eight questions asked of the graph directly, with the output they gave on five annual reports of NVIDIA (fiscal 2022 to
2026, 631 pages). To follow along, index them with `python bench/nvidia_10k.py fetch` and `index`, then connect with any
SQL client:

```bash
docker compose exec oracle sqlplus pageindex/pageindex@//localhost:1521/FREEPDB1
```

The vertices are `document`, `section`, `passage`, `entity` and `turn`; the edges are `supersedes`, `contains`,
`parent_of`, `has_passage`, `mentions`, `related_to` and `cites`. [schema.sql](../oracle_pageindex/schema.sql) has every
property.

## Which chapters talk about China?

`parent_of{0,6}` walks from a chapter to its sub-sections at any depth up to six. `WITH RECURSIVE` is not needed.

```sql
SELECT chapter, COUNT(DISTINCT passage_id) AS passages, SUM(hits) AS mentions
FROM GRAPH_TABLE (document_graph
    MATCH (d IS document) -[IS contains]-> (c IS section) -[IS parent_of]->{0,6} (IS section)
          -[IS has_passage]-> (p IS passage) -[m IS mentions]-> (e IS entity)
    WHERE d.doc_version = 2025 AND c.depth = 1 AND e.name = 'China'
    COLUMNS (c.title AS chapter, p.passage_id, m.hits))
GROUP BY chapter
ORDER BY mentions DESC
FETCH FIRST 3 ROWS ONLY;
```

| chapter | passages | mentions |
|---|---:|---:|
| Item 1A. Risk Factors | 18 | 40 |
| Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations | 4 | 10 |
| Item 1. Business | 2 | 7 |

## How has a topic grown over the years?

The same walk, grouped by edition. Risk factors only.

```sql
SELECT edition, SUM(hits) AS mentions_of_china
FROM GRAPH_TABLE (document_graph
    MATCH (d IS document) -[IS contains]-> (c IS section) -[IS parent_of]->{0,6} (IS section)
          -[IS has_passage]-> (IS passage) -[m IS mentions]-> (e IS entity)
    WHERE UPPER(c.title) LIKE 'ITEM 1A%' AND e.name = 'China'
    COLUMNS (d.doc_version AS edition, m.hits))
GROUP BY edition
ORDER BY edition;
```

| edition | mentions_of_china |
|---:|---:|
| 2022 | 1 |
| 2023 | 22 |
| 2024 | 38 |
| 2025 | 40 |
| 2026 | 48 |

## What is new in the latest edition?

Products and technologies that no earlier filing mentions.

```sql
SELECT name, LOWER(type) AS type, SUM(hits) AS mentions
FROM GRAPH_TABLE (document_graph
    MATCH (d IS document) -[IS contains]-> (IS section) -[IS has_passage]-> (IS passage)
          -[m IS mentions]-> (e IS entity)
    WHERE e.type IN ('PRODUCT', 'TECHNOLOGY')
    COLUMNS (e.name, e.type, d.doc_version AS edition, m.hits))
GROUP BY name, type
HAVING MIN(edition) = 2026
ORDER BY mentions DESC, name
FETCH FIRST 8 ROWS ONLY;
```

| name | type | mentions |
|---|---|---:|
| H20 | product | 24 |
| GB300 | product | 4 |
| Blackwell GPUs | product | 2 |
| Data Center accelerated computing and networking platforms | product | 2 |
| GB200 NVL72 | product | 2 |
| Hopper HGX systems | product | 2 |
| Rubin platform | technology | 2 |
| Blackwell Ultra platforms | technology | 1 |

## What appears together with export controls?

Two `mentions` edges that meet in one passage.

```sql
SELECT neighbour, LOWER(type) AS type, COUNT(*) AS passages
FROM GRAPH_TABLE (document_graph
    MATCH (a IS entity) <-[IS mentions]- (IS passage) -[IS mentions]-> (b IS entity)
    WHERE LOWER(a.name) = 'export controls' AND b.entity_id <> a.entity_id
    COLUMNS (b.name AS neighbour, b.type))
GROUP BY neighbour, type
ORDER BY passages DESC, neighbour
FETCH FIRST 8 ROWS ONLY;
```

| neighbour | type | passages |
|---|---|---:|
| China | location | 34 |
| USG | organization | 23 |
| United States | location | 22 |
| AI | technology | 17 |
| Data Center | concept | 14 |
| Europe | location | 10 |
| GPUs | technology | 10 |
| AI Diffusion | event | 8 |

## Which organizations does each report name under Manufacturing?

A name is linked wherever it is printed, by matching. That makes mentions the right edge for comparing editions, while a relation is only there if the model noticed it.

```sql
WITH partners AS (
    SELECT company, LISTAGG(DISTINCT edition, ', ') WITHIN GROUP (ORDER BY edition) AS reports
    FROM GRAPH_TABLE (document_graph
        MATCH (d IS document) -[IS contains]-> (s IS section) -[IS has_passage]-> (IS passage)
              -[IS mentions]-> (e IS entity)
        WHERE UPPER(s.title) = 'MANUFACTURING' AND e.type = 'ORGANIZATION'
        COLUMNS (e.name AS company, d.doc_version AS edition))
    GROUP BY company)
SELECT reports, COUNT(*) AS names, LISTAGG(company, '; ') WITHIN GROUP (ORDER BY company) AS companies
FROM partners
GROUP BY reports
ORDER BY reports DESC;
```

| reports | names | companies |
|---|---:|---|
| 2022, 2023, 2024, 2025, 2026 | 8 | Fabrinet; Hon Hai Precision Industry Co.; International Organization for Standardization; Micron Technology; SK Hynix; Samsung Electronics Co. Ltd; Taiwan Semiconductor Manufacturing Company Limited; Wistron Corporation |
| 2022, 2023 | 12 | Advantest America Inc.; Amkor Technology; BYD Auto Co. Ltd.; Flex Ltd.; Ibiden Co. Ltd.; Jabil Inc.; King Yuan Electronics Co., Ltd.; Kinsus Interconnect Technology Corporation; Omni Logistics, LLC; Siliconware Precision Industries Company Ltd.; Unimicron Technology Corporation; Universal Scientific Industrial Co., Ltd. |

After fiscal 2023, the report stopped naming twelve suppliers. (The ISO is there for its standards.)

## Who does NVIDIA say it competes with?

A relation carries the passage it was read from, so an answer can always be checked.

```sql
SELECT competitor, LISTAGG(DISTINCT edition || ' p. ' || page, ', ') WITHIN GROUP (ORDER BY edition) AS evidence
FROM GRAPH_TABLE (document_graph
    MATCH (a IS entity) -[r IS related_to]-> (b IS entity),
          (d IS document) -[IS contains]-> (IS section) -[IS has_passage]-> (p IS passage)
    WHERE a.name = 'NVIDIA Corporation' AND r.relation = 'COMPETES_WITH' AND p.passage_id = r.evidence_id
    COLUMNS (b.name AS competitor, d.doc_version AS edition, p.page))
GROUP BY competitor
ORDER BY competitor;
```

| competitor | evidence |
|---|---|
| AMD | 2024 p. 9, 2025 p. 9, 2026 p. 9 |
| Alibaba Group | 2024 p. 9, 2025 p. 9, 2026 p. 9 |
| Alphabet Inc. | 2024 p. 9, 2025 p. 9, 2026 p. 9 |
| Amazon, Inc. | 2024 p. 9, 2025 p. 9, 2026 p. 9 |
| Huawei | 2024 p. 9, 2025 p. 9, 2026 p. 9 |
| Intel | 2024 p. 9, 2025 p. 9, 2026 p. 9 |

## Where does another edition say something similar?

Graph and vector search in one statement: start at the passage on page 9 of the 2025 filing that names the foundries, and rank by meaning the passages of *other* editions that mention the same companies.

```sql
SELECT edition, page, section, ROUND(MIN(distance), 3) AS distance, COUNT(*) AS shared_names
FROM GRAPH_TABLE (document_graph
    MATCH (d1 IS document) -[IS contains]-> (IS section) -[IS has_passage]-> (p IS passage)
          -[IS mentions]-> (IS entity)
          <-[IS mentions]- (q IS passage) <-[IS has_passage]- (s IS section) <-[IS contains]- (d2 IS document)
    WHERE d1.doc_version = 2025 AND p.page = 9 AND p.heading LIKE '%Manufacturing'
      AND d2.doc_version <> d1.doc_version
    COLUMNS (d2.doc_version AS edition, q.passage_id, q.page, s.title AS section,
             VECTOR_DISTANCE(p.embedding, q.embedding, COSINE) AS distance))
GROUP BY edition, passage_id, page, section
ORDER BY distance
FETCH FIRST 4 ROWS ONLY;
```

| edition | page | section | distance | shared_names |
|---:|---:|---|---:|---:|
| 2024 | 8 | Manufacturing | 0.04 | 9 |
| 2026 | 8 | Manufacturing | 0.048 | 8 |
| 2023 | 10 | Manufacturing | 0.109 | 7 |
| 2022 | 9 | Manufacturing | 0.127 | 6 |

## Which pages do readers end up on?

Conversations are part of the graph too. Each answer links to the passages it cites.

```sql
SELECT edition, page, section, COUNT(*) AS times_cited
FROM GRAPH_TABLE (document_graph
    MATCH (IS turn) -[c IS cites]-> (p IS passage) <-[IS has_passage]- (s IS section) <-[IS contains]- (d IS document)
    COLUMNS (d.doc_version AS edition, p.page, s.title AS section))
GROUP BY edition, page, section
ORDER BY times_cited DESC, edition, page
FETCH FIRST 5 ROWS ONLY;
```

| edition | page | section | times_cited |
|---:|---:|---|---:|
| 2026 | 26 | Risks Related to Regulatory, Legal, Our Stock and Other Matters: We are subject to complex laws, rules, regulations, and political and other actions, including restrictions on the export of our products, which may adversely impact our business. | 4 |
| 2026 | 10 | Government Regulations | 3 |
| 2024 | 8 | Manufacturing | 2 |
| 2022 | 5 | Termination of the Arm Share Purchase Agreement | 1 |
| 2022 | 9 | Manufacturing | 1 |
