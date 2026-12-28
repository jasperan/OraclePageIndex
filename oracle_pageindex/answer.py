"""Evidence -> an answer whose every claim points at a page."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from .db import Trace
from .index import check_embed_model
from .llm import LLMError, Ollama
from .retrieve import Evidence, Plan, Retriever
from .store import Store

_SYSTEM = """You answer questions from numbered excerpts of documents.

- Use only the excerpts. If they do not contain the answer, say what is missing instead of guessing.
- After each fact, cite the excerpt it came from, like this: [2]. Use only numbers that exist below.
- Copy figures as printed, with their unit and period. A table headed "(In millions)" prints 1,404 for $1,404 million.
- Take each figure from the document and column of the year in question; excerpts of other years look alike.
- Start with the answer. Be brief: a few sentences or a short list. To compare figures over several years or
  items, use a small Markdown table with a citation in each row."""

NO_EVIDENCE = "Nothing in the indexed documents matches this question."


@dataclass(slots=True)
class Event:
    """One step of an answer in progress: ``plan``, ``evidence``, ``token`` or ``answer``."""

    kind: str
    data: dict


class Answerer:
    def __init__(self, store: Store, llm: Ollama, retriever: Retriever | None = None):
        self.store = store
        self.llm = llm
        self.retriever = retriever or Retriever(store.db, llm)

    def ask(self, question: str, session_id: str | None = None, limit: int = 12) -> Iterator[Event]:
        """Answer a question, reporting each step as it happens."""
        documents = self.store.documents()
        if not documents:
            yield Event(
                "answer",
                {
                    "text": "No documents are indexed yet.",
                    "citations": [],
                    "unverified": [],
                    "uncited": [],
                    "session_id": None,
                },
            )
            return
        check_embed_model(documents, self.llm.embed_model)
        history = self.store.recent_turns(session_id) if session_id else []
        session_id = session_id or str(uuid.uuid4())
        trace = Trace()

        plan = self.retriever.plan(question, documents, history)
        yield Event("plan", asdict(plan))
        evidence = self.retriever.retrieve(plan, limit, trace)
        yield Event("evidence", {**asdict(evidence), "queries": [asdict(q) for q in trace.queries]})

        citations = Citations(len(evidence.passages))
        if not evidence.passages:
            text = NO_EVIDENCE
            yield Event("token", {"text": text, "cited": []})
        else:
            parts = []
            for token in self.llm.stream(messages(plan, evidence)):
                if ready := citations.feed(token):
                    parts.append(ready)
                    yield Event("token", {"text": ready, "cited": citations.order.copy()})
            text = ("".join(parts) + citations.flush()).strip()
            if not text:
                raise LLMError(f"{self.llm.model} returned an empty answer")

        cited = [evidence.passages[n - 1] for n in citations.order]
        self.store.save_turn(session_id, question, text, {p["passage_id"]: n for n, p in enumerate(cited, 1)})
        shown = ("passage_id", "doc_id", "section_id", "doc_title", "page", "heading", "boxes")
        yield Event(
            "answer",
            {
                "text": text,
                "session_id": session_id,
                "citations": [{"marker": n, **{k: p[k] for k in shown}} for n, p in enumerate(cited, 1)],
                "unverified": unverified_figures(text, question, [f"{p['heading']}\n{p['text']}" for p in cited]),
                "uncited": uncited_statements(text) if evidence.passages else [],
            },
        )


def messages(plan: Plan, evidence: Evidence) -> list[dict]:
    excerpts = "\n\n".join(
        f"[{n}] {p['heading']} (page {p['page']})\n{p['text']}" for n, p in enumerate(evidence.passages, 1)
    )
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {plan.question}"},
    ]


_NUMBERS = r"(?:excerpts?\s*)?\d{1,3}(?:\s*(?:,|;|-|–|and)\s*(?:excerpts?\s*)?\d{1,3})*"
_MARKER = rf"\[\s*{_NUMBERS}\s*\]"
_CITATION = re.compile(rf"(,?\s*)({_MARKER}(?:\s*,?\s*{_MARKER})*)", re.I)
_UNFINISHED = re.compile(r",?\s*\[(?:[\d,;\s–-]|excerpts?|and)*(?:e[a-z]{0,6}|an?)?$", re.I)


class Citations:
    """Renumbers citations while the answer streams, so a reader meets [1] first, then [2].

    The model cites excerpts by their rank, as [2], [1, 3], [1-3] or [excerpt 2]. Numbers of excerpts that do
    not exist are dropped.
    """

    def __init__(self, count: int):
        self.order: list[int] = []  # excerpt numbers, in order of first use
        self._count = count
        self._held = ""

    def feed(self, token: str) -> str:
        """Text that is ready to show; an unfinished marker is held back until it closes."""
        text = self._held + token
        cut = _UNFINISHED.search(text)
        self._held = text[cut.start() :] if cut else ""
        return _CITATION.sub(self._renumber, text[: cut.start()] if cut else text)

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held

    def _renumber(self, match: re.Match) -> str:
        shown: dict[str, None] = {}
        for first, last in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", match[2]):
            for n in range(int(first), int(last or first) + 1):
                if 1 <= n <= self._count:
                    if n not in self.order:
                        self.order.append(n)
                    shown[f"[{self.order.index(n) + 1}]"] = None
        return match[1].lstrip(",") + "".join(shown) if shown else ""


# -- checks on the finished answer ---------------------------------------------------------------

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_FIGURE = re.compile(
    r"(?<![\w.,])(?P<currency>[$€£¥]\s?)?(?P<number>\d[\d,]*(?:\.\d+)?)(?!-?[A-Za-z]|[\d,]*\d)"
    r"(?P<percent>\s?%|\s+percent(?:age)?\b)?(?:\s+(?P<scale>thousand|million|billion|trillion)\b)?",
    re.I,
)
_TABLE_UNIT = re.compile(r"\bin (thousand|million|billion)s\b", re.I)
_ADMISSION = re.compile(
    r"\bnot\b.{0,40}\b(?:state|provide|contain|mention|specif|say|include|give|disclose|found)", re.I
)


def unverified_figures(text: str, question: str, sources: list[str]) -> list[str]:
    """Figures in the answer that none of the cited passages prints, allowing for rounding and for units.

    Either the model calculated them or it made them up; a reader should check which.
    """
    printed = [f for source in sources for f in _printed_figures(source)]
    asked = set(re.findall(r"\b(?:19|20)\d\d\b", question))
    missing: dict[str, None] = {}
    for line in text.splitlines():
        for m in _FIGURE.finditer(re.sub(r"^\s*\d+[.)]\s|\[\d+\]", " ", line)):
            digits = m["number"].replace(",", "")
            plain = not (m["currency"] or m["percent"] or m["scale"])
            if plain and (len(digits) == 1 or digits in asked):  # "3 customers", "in 2024"
                continue
            scale = _SCALE.get((m["scale"] or "").lower(), 1)
            value = float(digits) * scale
            slack = 0.501 * 10 ** -len(digits.partition(".")[2]) * scale if m["scale"] or "." in digits else 0
            if not any(
                percent == bool(m["percent"]) and any(abs(value - number * unit) <= slack for unit in units)
                for number, units, percent in printed
            ):
                missing[m[0].strip()] = None
    return list(missing)


def _printed_figures(source: str) -> Iterator[tuple[float, set[float], bool]]:
    """Each figure of a passage, the units it may be in, and whether it is a percentage.

    A bare number is in the unit the table states. If the passage states none, any unit is given the benefit of the doubt.
    """
    in_table = {_SCALE[unit.lower()] for unit in _TABLE_UNIT.findall(source)}
    for m in _FIGURE.finditer(source):
        number = float(m["number"].replace(",", ""))
        yield (
            number,
            {_SCALE[m["scale"].lower()]} if m["scale"] else {1, *(in_table or _SCALE.values())},
            bool(m["percent"]),
        )
        if not (m["currency"] or m["percent"] or m["scale"]) and number <= 100:
            yield number, {1}, True  # a column headed "%" prints bare numbers


def uncited_statements(text: str) -> list[str]:
    """Paragraphs and list items without any citation, apart from introductions and admissions of ignorance."""
    lines = [line.strip(" *-•") for line in text.splitlines() if line.strip()]
    return [
        line
        for line in lines
        if not re.search(r"\[\d+\]", line)
        and not line.endswith(":")
        and not _ADMISSION.search(line)
        and not line.startswith("|")
    ]
