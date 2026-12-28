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
- Copy figures as printed and add their unit and period: under "(In millions)", 1,404 is $1,404 million.
- Take each figure from the document and column of the year in question; excerpts of other years look alike.
- Start with the answer. Be brief: a few sentences or a short list."""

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
                {"text": "No documents are indexed yet.", "citations": [], "unverified": [], "session_id": None},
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
                "unverified": unverified_figures(text, question, [p["text"] for p in cited]),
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


class Citations:
    """Renumbers citations while the answer streams, so a reader meets [1] first, then [2].

    The model cites excerpts by their rank. Numbers of excerpts that do not exist are dropped.
    """

    def __init__(self, count: int):
        self.order: list[int] = []  # excerpt numbers, in order of first use
        self._count = count
        self._held = ""

    def feed(self, token: str) -> str:
        """Text that is ready to show; an unfinished marker is held back until it closes."""
        text = self._held + token
        cut = re.search(r"\s*\[[\d,\s]*$", text)
        self._held = text[cut.start() :] if cut else ""
        return re.sub(r"(\s*)\[(\d+(?:\s*,\s*\d+)*)\]", self._renumber, text[: cut.start()] if cut else text)

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held

    def _renumber(self, match: re.Match) -> str:
        shown = []
        for n in map(int, match[2].split(",")):
            if not 1 <= n <= self._count:
                continue
            if n not in self.order:
                self.order.append(n)
            shown.append(f"[{self.order.index(n) + 1}]")
        return match[1] + "".join(shown) if shown else ""


def unverified_figures(text: str, question: str, sources: list[str]) -> list[str]:
    """Figures in the answer that are printed in none of the passages it cites.

    Either the model computed them or it made them up; a reader should check which.
    """
    number = r"\d[\d,]*(?:\.\d+)?"
    printed = {n.replace(",", "") for s in (*sources, question) for n in re.findall(number, s)}
    answer = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", text)
    figures = dict.fromkeys(n.rstrip(",") for n in re.findall(rf"(?<![\w.]){number}", answer))
    return [n for n in figures if len(n.replace(",", "")) > 1 and n.replace(",", "") not in printed]
