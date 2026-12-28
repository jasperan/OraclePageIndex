"""Shared fixtures: PDFs drawn on the fly, a scripted model, and an optional live database."""

from __future__ import annotations

import os
import socket

import pymupdf
import pytest

from oracle_pageindex.db import Database


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    """Only integration tests may open connections."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(self, address):
        raise AssertionError(f"unit test tried to connect to {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)


class PdfBuilder:
    """Draws text at given positions, the way a typesetter would."""

    def __init__(self):
        self.doc = pymupdf.open()
        self.page = None
        self.y = 0.0

    def new_page(self) -> PdfBuilder:
        self.page = self.doc.new_page(width=612, height=792)
        self.y = 90
        return self

    def line(self, text: str, size: float = 10, bold: bool = False, x: float = 60, gap: float = 0) -> PdfBuilder:
        self.y += gap
        self.page.insert_text((x, self.y), text, fontsize=size, fontname="hebo" if bold else "helv")
        self.y += size * 1.25
        return self

    def row(self, *cells: tuple[float, str], size: float = 10) -> PdfBuilder:
        for x, text in cells:
            self.page.insert_text((x, self.y), text, fontsize=size, fontname="helv")
        self.y += size * 1.25
        return self

    def at(self, x: float, y: float, text: str, size: float = 9) -> PdfBuilder:
        self.page.insert_text((x, y), text, fontsize=size, fontname="helv")
        return self

    def build(self) -> pymupdf.Document:
        """Reopen from bytes, so tests see what a reader of the file would see."""
        return pymupdf.open(stream=self.doc.tobytes(), filetype="pdf")


@pytest.fixture
def pdf() -> PdfBuilder:
    return PdfBuilder().new_page()


PROSE = "Orders are shipped from the warehouse within two working days of payment."


@pytest.fixture
def prose() -> str:
    return PROSE


class ScriptedModel:
    """Stands in for Ollama. ``replies`` maps a word found in the prompt to the reply."""

    model = "scripted"
    embed_model = "letters"

    def __init__(self, replies: dict[str, object] | None = None, tokens: tuple[str, ...] = ()):
        self.replies = replies or {}
        self.tokens = tokens
        self.prompts: list[str] = []

    def json(self, prompt, schema, max_tokens=0):
        self.prompts.append(prompt)
        for key, reply in self.replies.items():
            if key in prompt:
                return reply(prompt) if callable(reply) else reply
        raise AssertionError(f"no scripted reply for: {prompt[:200]}")

    def stream(self, messages, max_tokens=0):
        self.prompts.append(messages[-1]["content"])
        yield from self.tokens

    def embed(self, texts, kind):
        """Letter frequencies: names with similar spelling get similar vectors."""
        return [[t.lower().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts]


@pytest.fixture
def scripted():
    return ScriptedModel


@pytest.fixture
def database():
    dsn = os.environ.get("ORACLE_TEST_DSN")
    if not dsn:
        pytest.skip("set ORACLE_TEST_DSN to a database whose document graph may be deleted")
    db = Database(os.environ.get("ORACLE_USER", "pageindex"), os.environ.get("ORACLE_PASSWORD", "pageindex"), dsn)
    db.drop_schema()
    db.create_schema()
    yield db
    db.close()
