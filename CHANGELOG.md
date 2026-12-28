# Changelog

## 0.3.0 - 2026-12-28

A rewrite. Libraries indexed with 0.2.0 have to be indexed again; the old tables are not touched.

### Added

- Outlines from the PDF's bookmarks or typography, without a model. Apple's 121-page 10-K goes from 121 flat "Page N"
  sections to 267 nested ones.
- Citations as rectangles on the page, shown over the original in the new reading room.
- One property graph, `document_graph`, over documents, sections, passages, entities and conversations.
- Search by words (Oracle Text) and by meaning (AI Vector Search) next to the graph and the outline.
- Editions: successive versions of a document are linked and can be compared with `diff`.
- Conversations are stored and can be reopened from their address.
- `doctor`, which checks the database, the models and the configuration and says how to fix them.
- Figures that no cited passage prints, and statements without a citation, are reported under the answer.
- A benchmark on five NVIDIA annual reports, with every answer published.

### Changed

- Entities are kept only if the document prints them, relations only if a second reading of the passage confirms them.
- A document is indexed in one transaction. It is either there or not.
- Model replies are cached on disk, so an interrupted run continues where it stopped.

### Removed

- The vendored OpenAI-based PageIndex code, its cookbooks and tutorials. Use
  [the original](https://github.com/VectifyAI/PageIndex) for those.
- The Cytoscape front end and the separate `api/` package. `oracle-pageindex serve` replaces both.
- `install.sh`. The quick start is five commands.

## 0.2.0 and earlier

See the [commit history](https://github.com/jasperan/OraclePageIndex/commits/main).
