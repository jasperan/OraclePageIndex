"""Evidence -> an answer whose every claim points at a page."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from .db import Trace
from .index import check_embed_model
from .llm import CUT_OFF, LLMError, Ollama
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
                **check(question, text, cited),
            },
        )


def conversation(store: Store, session_id: str) -> list[dict]:
    """A stored conversation, with every answer checked again against the passages it cites."""
    turns = store.conversation(session_id)
    for turn in turns:
        turn |= check(turn["question"], turn["text"], turn["citations"])
        for passage in turn["citations"]:
            del passage["text"]
    return turns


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
_SCALE |= {"k": 1e3, "m": 1e6, "mn": 1e6, "b": 1e9, "bn": 1e9, "t": 1e12}
_FIGURE = re.compile(
    r"(?<![\w.,])(?P<currency>[$€£¥]\s?)?(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:(?(currency)\s?(?P<short>bn|mn|[kmbt])\b|(?!))"  # $5B, but not the 5B of a model's name
    r"|(?!\.\d|[\d,]*\d|-?[A-Za-z])"
    r"(?(currency)|(?P<percent>[ \t]?%|[ \t]+percent(?:age)?\b)?)(?:\s+(?P<scale>thousand|million|billion|trillion)\b)?)",
    re.I,
)
_TABLE_UNIT = re.compile(r"\bin (thousand|million|billion)s\b", re.I)
_ADMISSION = re.compile(
    r"\b(?:excerpts?|documents?|filings?|passages?|texts?|sources?|context|information)\b.{0,60}\b(?:not?|nor|nothing)\b"
    r"|\bnot (?:\w+ ){0,3}(?:state|provide|contain|mention|specifie|disclose|found)d?\b",
    re.I,
)


def check(question: str, text: str, cited: list[dict]) -> dict[str, list[str]]:
    """What a reader should look at before trusting an answer."""
    return {
        "unverified": unverified_figures(text, question, [f"{p['heading']}\n{p['text']}" for p in cited]),
        "uncited": uncited_statements(text),
    }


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
            unit = (m["scale"] or m["short"] or "").lower()
            plain = not (m["currency"] or m["percent"] or unit)
            if plain and (len(digits) == 1 or digits in asked):  # "3 customers", "in 2024"
                continue
            scale = _SCALE.get(unit, 1)
            value = float(digits) * scale
            slack = 0.501 * 10 ** -len(digits.partition(".")[2]) * scale if unit or "." in digits else 0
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
        unit = (m["scale"] or m["short"] or "").lower()
        yield number, {_SCALE[unit]} if unit else {1, *(in_table or _SCALE.values())}, bool(m["percent"])
        if not (m["currency"] or m["percent"] or unit) and number <= 100:
            yield number, {1}, True  # a column headed "%" prints bare numbers


def uncited_statements(text: str) -> list[str]:
    """Paragraphs, list items and tables without any citation.

    Introductions and admissions of ignorance need none. A table may have its sources in the line above or below.
    """
    lines = [line.strip(" *-•") for line in text.splitlines() if line.strip()]
    blocks: list[str] = []
    for line in lines:
        if line.startswith("|") and blocks and blocks[-1].startswith("|"):
            blocks[-1] += f"\n{line}"
        else:
            blocks.append(line)
    cited = [bool(re.search(r"\[\d+\]", block)) for block in blocks]
    missing = []
    for n, block in enumerate(blocks):
        if block.startswith("|"):
            if not any(cited[max(0, n - 1) : n + 2]):
                missing.append("Table: " + ", ".join(c.strip() for c in block.splitlines()[0].split("|") if c.strip()))
        elif not (cited[n] or block.endswith(":") or block in (NO_EVIDENCE, CUT_OFF) or _ADMISSION.search(block)):
            missing.append(block)
    return missing
