"""The HTTP layer, with a fake store."""

import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from oracle_pageindex.config import Settings
from oracle_pageindex.server import create_app


class FakeStore:
    db = None

    def __init__(self):
        self.pdf_reads = 0
        self.hashes = {1: "first"}

    def documents(self):
        return []

    def stats(self):
        return {"documents": 0}

    def file_hash(self, doc_id):
        return self.hashes.get(doc_id)

    def pdf(self, doc_id):
        self.pdf_reads += 1
        if doc_id != 1:
            return None
        doc = pymupdf.open()
        doc.new_page(width=600, height=800)
        return doc.tobytes()


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def client(store, scripted):
    with TestClient(create_app(Settings(), store, scripted()), base_url="http://localhost") as client:
        yield client


def test_page_is_rendered_at_the_requested_width_and_the_pdf_read_once(client, store):
    for _ in range(2):
        response = client.get("/api/documents/1/pages/1.png?width=300")
        assert response.headers["content-type"] == "image/png"
        assert pymupdf.Pixmap(response.content).width == 300
    assert store.pdf_reads == 1


def test_a_replaced_or_removed_pdf_is_not_served_from_memory(client, store):
    page = "/api/documents/1/pages/1.png?width=300"
    client.get(page)
    store.hashes = {1: "second"}
    assert client.get(page).status_code == 200 and store.pdf_reads == 2
    store.hashes = {}
    assert client.get(page).status_code == 404


@pytest.mark.parametrize(
    "path", ["/api/documents/2/pages/1.png", "/api/documents/1/pages/0.png", "/api/documents/1/pages/2.png"]
)
def test_missing_pages_are_404(client, path):
    assert client.get(path).status_code == 404


def test_oversized_rendering_is_refused(client):
    assert client.get("/api/documents/1/pages/1.png?width=100000").status_code == 422


def test_foreign_host_names_are_refused(client):
    """A DNS-rebinding page reaches 127.0.0.1 under its own host name."""
    assert client.get("/api/library", headers={"host": "evil.example"}).status_code == 400


def test_form_posts_from_other_sites_are_refused(client):
    response = client.post("/api/ask", content='{"question": "x"}', headers={"content-type": "text/plain"})
    assert response.status_code == 415


def test_ask_streams_json_lines(client):
    response = client.post("/api/ask", json={"question": "anything?"})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]["kind"] == "answer" and "No documents" in events[-1]["text"]


def test_page_and_scripts_are_served(client):
    assert "OraclePageIndex" in client.get("/").text
    assert client.get("/web/app.js").status_code == 200
