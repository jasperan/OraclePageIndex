# OraclePageIndex

Ask questions of long PDFs and check every answer on the page it came from. Runs on your own machine, with
Oracle AI Database and a local model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/reading-room-dark.png">
  <img src="docs/images/reading-room.png" alt="A question about Apple's annual report with its cited answer in the middle, the report's outline on the left, and on the right the page with the cited passage highlighted.">
</picture>

It is for people who have to be able to prove an answer: analysts, auditors, lawyers, researchers.

- **Compared with plain RAG**, a citation is a highlighted passage on the original page, not a chunk of text. Figures
  that the cited passages do not print are flagged. In two runs of [our benchmark](#does-it-work), 81% and 87% of the
  answers were complete and correct, against 71% for plain RAG.
- **Compared with [PageIndex](https://github.com/VectifyAI/PageIndex)**, which it grew out of: there, a model finds its
  way through a tree of sections, one of the four ways to search here. The others are words, meaning and names, and
  everything is kept in a database you can query. PageIndex reads images too, with its cloud service. The two were not
  measured against each other.
- **Compared with a chat window**, everything ends up in a database. Documents, passages, companies, products and their
  relations are one property graph that you can query in SQL, and successive editions of a document can be compared.

```console
$ oracle-pageindex ask "How much did the European State Aid decision cost Apple in 2024?"
During the fourth quarter of 2024, Apple Inc. recorded a one-time income tax charge of $10.2 billion,
net, related to the State Aid Decision [1][2].

This net charge represents:

 • $15.8 billion payable to Ireland via release of the escrow [1]
 • Offset by a U.S. foreign tax credit of $4.8 billion [1]
 • Offset by a decrease in unrecognized tax benefits of $823 million [1]

  [1] Apple Inc. Form 10-K 2024, page 43 (printed 40)  PART II > Item 8. Financial Statements and ...
  [2] Apple Inc. Form 10-K 2024, page 28 (printed 25)  PART II > Item 7. Management's Discussion ...
```

## Quick start

You need [Docker](https://docs.docker.com/get-docker/), [uv](https://docs.astral.sh/uv/) and
[Ollama](https://ollama.com).

```bash
git clone https://github.com/jasperan/OraclePageIndex.git && cd OraclePageIndex
ollama pull gemma4:12b && ollama pull embeddinggemma

docker compose up -d --wait         # Oracle AI Database 26ai Free (2.7 GB), with a ready-made user
uv sync && source .venv/bin/activate
oracle-pageindex init               # tables and property graph
oracle-pageindex doctor             # checks every part and says how to fix what is missing

oracle-pageindex index demo/apple-10k-2024.pdf
oracle-pageindex serve              # http://localhost:8000
```

Indexing this 121-page report took just under five minutes on an NVIDIA A10. If you interrupt it, the next run continues
where it stopped. `gemma4:12b` took up to 13.4 GB of GPU memory. With less, set `PAGEINDEX_MODEL=gemma4` in `.env`: it
takes about 5 GB and works, but the benchmark below was not run with it.

![Typing a question, watching the answer arrive as a table, and opening its second source on the page.](docs/images/demo.gif)

<sub>Recorded live; the wait for the model is shown at four times the speed.</sub>

## Muse-Glimmer

Muse-Glimmer is a ready-made alternative chat model. It needs its own server (ExLlamaV3 through TabbyAPI, about
8.7 GB of free GPU memory), not Ollama; see
[the model page](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR). Add
`--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's TabbyAPI
start command, and keep it on `127.0.0.1`, because it has no login. Set it in `.env`:

```bash
PAGEINDEX_MODEL=muse-glimmer
PAGEINDEX_MUSE_URL=http://127.0.0.1:8020/v1   # the default
```

It is text-only and has no embeddings, so keep Ollama and `PAGEINDEX_EMBED_MODEL` for those. Its thinking stays out of
the answers, and requests keep at least 4,096 tokens so the thinking has room to finish. `oracle-pageindex doctor`
checks its server separately from Ollama.

## How it works

![Indexing reads the layout, rebuilds the outline, proposes a graph and stores it in Oracle. Asking plans the search, runs it by text, vector, graph and tree, fuses the results and writes a cited answer.](docs/diagrams/how-it-works.svg)

**The outline comes from the document, not from a model.** Headings are read from the PDF's bookmarks or, without
them, recovered from type size, weight and numbering. That takes about a second for 121 pages, and the same file always
gives the same tree. Passages follow the outline and never cross a page, so each has a place on paper that a citation
can point to. A table that is cut in two keeps its unit and its years in both halves.

**The model proposes, the text decides.** An entity is kept only if its name is printed in the document, and it is then
linked wherever one of its spellings is printed, in every document. (A single word inside a longer name does not count:
"Mac Studio" is not a "Mac".) A relation is kept only if its types make sense, both ends occur in one passage, and a
second reading of that passage confirms it. The passage stays attached to the relation as evidence.
Of 100 random relations from five annual reports, Claude Opus judged 77 right, 19 loosely right and 4 wrong.

**One question, four searches, one database.** Oracle Text finds the words, AI Vector Search the meaning, SQL/PGQ the
connections; for overview questions the model also opens sections from the table of contents. The rankings are fused.

**The answer is checked by code.** Citations of passages that do not exist are removed. Figures that no cited passage
prints, allowing for rounding and units, are listed under the answer, and so are statements without any citation. This
catches invented numbers. It does not catch a real number used for the wrong thing, which is why the page is one click
away.

## The graph is yours to query

![The property graph: documents contain sections, sections have passages, passages mention entities, entities relate to each other, and conversation turns cite passages.](docs/diagrams/graph-model.svg)

`document_graph` is a [SQL property graph](https://docs.oracle.com/en/database/oracle/property-graph/), so anything
that speaks SQL can walk it. Which organizations does NVIDIA name under "Manufacturing" in its reports of 2022 to 2026?

```sql
SELECT company, LISTAGG(DISTINCT edition, ', ') WITHIN GROUP (ORDER BY edition) AS reports
FROM GRAPH_TABLE (document_graph
    MATCH (d IS document) -[IS contains]-> (s IS section) -[IS has_passage]-> (IS passage)
          -[IS mentions]-> (e IS entity)
    WHERE UPPER(s.title) = 'MANUFACTURING' AND e.type = 'ORGANIZATION'
    COLUMNS (e.name AS company, d.doc_version AS edition))
GROUP BY company;
```

Seven companies are in every report, among them TSMC, Samsung, Hon Hai and Micron. Twelve others, such as Amkor, BYD,
Flex and Jabil, are in the reports of 2022 and 2023 only: since then, NVIDIA no longer says who they are. (The query
finds every organization the section names, so it also returns the ISO, whose standards the suppliers meet.)

The [SQL tour](docs/sql-tour.md) has more, all with real output: walking the outline to any depth, what is new in the
latest edition, and graph and vector search in a single statement.

### Editions

Give successive editions of a document a shared name, and the graph links them:

```console
$ oracle-pageindex index nvidia-2026.pdf --group nvidia-10k --edition 2026
$ oracle-pageindex diff nvidia-10k 2024 2026 --type product
 entity     type     2024  2026
 H20        product  0     24    new
 DGX Cloud  product  11    0     gone
 H200       product  0     11    new
 A100       product  15    8
 H100       product  15    8
```

The numbers are mentions. In the reading room, each name has a page that shows where every edition mentions it.

## Does it work?

Measured on PageIndex's 63 questions about five NVIDIA annual reports (631 pages), with a 12B model on one GPU. Two
separate runs of Claude Opus graded every answer without knowing which system wrote it. They agreed on all 189
verdicts.

| | figures found | complete, correct answers | seconds per answer |
|---|---:|---:|---:|
| Plain RAG: fixed windows, vector search | 87% | 71% | 10 |
| Vector search over OraclePageIndex passages | 90% | 78% | 10 |
| **OraclePageIndex** | **92%** | **87%** | 16 |

Against plain RAG, that is 12 questions better and 2 worse; the 95% interval of the gain is 5 to 27 points. A first run
of nearly the same code gave 71%, 76% and 81%, because a model on a busy GPU does not write the same text twice. So
the gain is somewhere around 10 to 16 points. For the figures found, the difference is within noise.

The biggest gain is on questions that need several facts from one report (50% to 88%). On single facts, plain RAG is as
good (94% to 88%, one question). The design was adjusted on these same questions, so expect less elsewhere.

[bench/](bench/README.md) has every answer, the method and its weaknesses.

## Commands

| | |
|---|---|
| `index FILE...` | add PDFs; `--group NAME --edition N` for editions of one document |
| `ask QUESTION` | answer with citations; `--sql` prints every query that ran, `--session ID` continues a conversation |
| `serve` | the reading room and its JSON API, described at `/openapi.json` |
| `docs`, `outline ID` | what is in the library; the section tree of a document |
| `diff GROUP OLD NEW` | which names two editions mention; `--type product` narrows it |
| `remove ID` | delete a document and the entities only it mentions |
| `init`, `doctor` | create the schema; check the database, the models and the configuration |

Settings come from the environment or a `.env` file; [.env.example](.env.example) lists them all.

## Limits

- **Scanned pages** have no text layer. They are reported and skipped; run `ocrmypdf` on the file first.
- **Charts and images** are not read, only text and tables.
- **Relations are incomplete.** A name the graph knows is linked by matching, but a relation is only there if a small
  model noticed it. The graph has NVIDIA's competitors from three of the five reports, though all five name some.
  Compare editions by mentions, and open the evidence before relying on a relation.
- **An answer is written from 12 passages.** A question that compares long lists from several reports can miss part of
  them. Ask about one report at a time, or raise it with `ask --passages 24`.
- **Languages:** tested on English. Other languages written with spaces should work with a model that reads them; the
  text search has no dictionary for Chinese or Japanese.
- **There is no login.** The server listens on localhost and answers only to local host names. To share it, put a proxy
  that asks for a password in front and start it with `serve --allow-host docs.example.com`.
- **Vector search is exact** and takes about 20 ms for 2,400 passages. Before you have tens of thousands, run
  `CREATE VECTOR INDEX opi_passages_vector ON opi_passages (embedding) ORGANIZATION NEIGHBOR PARTITIONS DISTANCE COSINE`.
  The same queries then use it: 20 ms instead of 218 ms in a test with 20,000 vectors.

## Development

```bash
uv run ruff check . && uv run pytest                                              # no services needed
ORACLE_TEST_DSN=localhost:1521/FREEPDB1 uv run pytest -m integration              # erases the document graph!
```

CI runs both, the second against a real Oracle AI Database Free container.

## Licence and credits

The code is [MIT](LICENSE). It reads PDFs with [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright),
which is AGPL or commercial. **If you distribute this software or offer it over a network, those terms apply to you**,
unless you buy a licence from Artifex. All use of it is in `layout.py`, `outline.py`, `index.py` and `server.py`.

The idea of searching a document through its outline comes from [PageIndex](https://github.com/VectifyAI/PageIndex) by
VectifyAI (MIT). This project started as a fork of it, and the benchmark uses its questions. The interface is set in
[Instrument Sans](https://github.com/Instrument/instrument-sans) and
[Newsreader](https://github.com/productiontype/Newsreader) (OFL).
