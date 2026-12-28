"""PDF file -> graph in Oracle."""

from __future__ import annotations

import hashlib
import logging
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import pymupdf

from .extract import Progress, extract_graph, profile_document, suggest_questions
from .llm import LLMError, Ollama
from .names import SMALL_WORDS
from .outline import read_outline
from .store import DocumentFile, DuplicateDocument, Store

logger = logging.getLogger(__name__)


class EmbedModelMismatch(RuntimeError):
    pass


_MAX_NAME_DISTANCE = 0.25
_PAIRS_PER_CALL = 20
_QUALIFIERS = frozenset(
    "The State U.S. US Inc Inc. Corp Corp. Corporation Company Ltd Ltd. Limited Technology Technologies Group".split()
)
_SAME_SCHEMA = {
    "type": "object",
    "properties": {"same": {"type": "array", "items": {"type": "integer"}}},
    "required": ["same"],
}
_SAME_PROMPT = """Below are numbered pairs of names found in documents. Return the numbers of the pairs where both names
refer to exactly the same real-world thing: a spelling variant, an abbreviation, a singular and its plural.
Different products, versions, places, people or parts of a whole are not the same.

{pairs}"""


def index_pdf(
    store: Store,
    llm: Ollama,
    path: Path,
    group: str | None = None,
    version: int | None = None,
    workers: int = 4,
    progress: Progress = lambda stage, done, total: None,
) -> dict:
    """Index one PDF. Nothing is written until every model call has succeeded."""
    started = time.monotonic()
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if known := store.find_by_hash(sha256):
        raise DuplicateDocument(f"{path.name} is already indexed as document {known['doc_id']} ({known['title']})")

    check_embed_model(store.documents(), llm.embed_model)

    progress("Reading layout", 0, 0)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        outline = read_outline(doc)
    passages = [p for s in outline.sections for p in s.passages]

    profile = profile_document(llm, path.name, outline)
    graph = extract_graph(llm, profile, passages, workers, progress)

    progress("Embedding passages", 0, 0)
    headings = outline.headings(profile.title)
    vectors = llm.embed([f"{h}\n{p.text}" for h, s in zip(headings, outline.sections) for p in s.passages], "passage")

    progress("Writing graph", 0, 0)
    questions = suggest_questions(llm, profile, headings, outline, graph)
    file = DocumentFile(path.name, sha256, data, llm.embed_model, group, version)
    doc_id = store.save_document(file, profile, outline, graph, headings, vectors, questions)
    progress("Merging duplicates", 0, 0)
    merged = merge_duplicates(store, llm)
    return {
        "doc_id": doc_id,
        "title": profile.title,
        "pages": outline.page_count,
        "outline_source": outline.source,
        "sections": len(outline.sections),
        "passages": len(passages),
        **store.document_counts(doc_id),
        "relations": len(graph.relations),
        "merged": merged,
        "skipped_excerpts": graph.failed_chunks,
        "unread_pages": outline.unread,
        "seconds": round(time.monotonic() - started, 1),
    }


def check_embed_model(documents: list[dict], model: str) -> None:
    others = {d["embed_model"] for d in documents} - {model}
    if others:
        raise EmbedModelMismatch(
            f"The library was indexed with {', '.join(sorted(others))}, not {model}. Set PAGEINDEX_EMBED_MODEL to match, "
            "or start over with: oracle-pageindex init --reset"
        )


def could_be_same(a: str, b: str) -> bool:
    """Veto pairs that sit close together as vectors but whose spelling says they differ.

    "iPhone 15" / "iPhone 16", "Apple Inc." / "Apple Canada Inc." and "iOS" / "iPhone" are all near
    neighbours. "China" / "China mainland" and "U.S." / "United States" deserve a second look.
    """
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    words_a, words_b = (set(re.findall(r"\w[\w.&]*", name)) for name in (a, b))
    if words_a < words_b or words_b < words_a:
        extra = [w for w in words_a ^ words_b if w not in _QUALIFIERS and w not in SMALL_WORDS]
        return not extra or (len(extra) == 1 and extra[0].islower())
    if _initials(a) == _letters(b) or _initials(b) == _letters(a):
        return True
    if a.isupper() and b.isupper():  # GPU and CPU are one letter apart
        return False
    if len(words_a) > 1 and len(words_b) > 1 and words_a & words_b:  # what differs has to be a spelling variant
        ours, theirs = " ".join(sorted(words_a - words_b)), " ".join(sorted(words_b - words_a))
        return SequenceMatcher(None, ours.casefold(), theirs.casefold()).ratio() > 0.75
    return SequenceMatcher(None, a.casefold(), b.casefold()).ratio() > 0.65


def _initials(name: str) -> str:
    return "".join(w[0] for w in re.findall(r"\w+", name) if w[0].isupper())


def _letters(name: str) -> str:
    return re.sub(r"\W", "", name)


def merge_duplicates(store: Store, llm: Ollama) -> int:
    """Merge entities whose names mean the same thing.

    Oracle proposes pairs by vector distance between names, spelling rules out the impossible ones
    and the model decides the rest.
    """
    new = store.entities_without_embedding()
    if not new:
        return 0
    store.set_embeddings([e["entity_id"] for e in new], llm.embed([e["name"] for e in new], "name"))
    pairs = [
        p
        for p in store.similar_entities(new[0]["entity_id"], _MAX_NAME_DISTANCE)
        if could_be_same(p["a_name"], p["b_name"])
    ]

    accepted = []
    for i in range(0, len(pairs), _PAIRS_PER_CALL):
        batch = pairs[i : i + _PAIRS_PER_CALL]
        listing = "\n".join(f"{n}. {p['a_name']} / {p['b_name']} ({p['type'].lower()})" for n, p in enumerate(batch, 1))
        try:
            same = llm.json(_SAME_PROMPT.format(pairs=listing), _SAME_SCHEMA, 300)["same"]
        except LLMError as e:
            logger.warning("Left %d possible duplicates unmerged: %s", len(batch), e)
            continue
        accepted.extend(batch[n - 1] for n in set(same) if 1 <= n <= len(batch))
    if not accepted:
        return 0

    counts = store.mention_counts(sorted({p[k] for p in accepted for k in ("a_id", "b_id")}))
    moved: dict[int, int] = {}

    def current(entity_id: int) -> int:
        while entity_id in moved:
            entity_id = moved[entity_id]
        return entity_id

    for pair in accepted:
        a, b = current(pair["a_id"]), current(pair["b_id"])
        if a == b:
            continue
        keep, drop = (a, b) if counts.get(a, 0) > counts.get(b, 0) else (b, a)
        store.merge_entities(keep, drop)
        logger.info("Merged '%s' and '%s'", pair["a_name"], pair["b_name"])
        moved[drop] = keep
    return len(moved)
