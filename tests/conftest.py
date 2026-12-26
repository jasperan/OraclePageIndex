"""Shared pytest configuration."""

import socket

import pytest
import tiktoken


@pytest.fixture(autouse=True)
def _mocked_tests_open_no_connections(request, monkeypatch):
    """Unmarked tests run fully mocked: opening a real network connection fails the test.

    Oracle (``oracledb``) and Ollama (``httpx``) must be stubbed. A test that really needs a live
    service carries ``@pytest.mark.integration`` and is exempt.
    """
    if request.node.get_closest_marker("integration"):
        return

    def refuse(self, *args, **kwargs):
        raise AssertionError(
            "test opened a network connection: mock oracledb/httpx, or mark it "
            "@pytest.mark.integration if it needs a live service"
        )

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


class _OfflineEncoding:
    """One token per four characters, close enough to cl100k_base for budget tests."""

    def encode(self, text):
        return list(range(0, len(text), 4))


@pytest.fixture(autouse=True)
def _offline_tokenizer(request, monkeypatch):
    """tiktoken downloads its vocabulary on first use, so unmarked tests get a stub encoding."""
    if request.node.get_closest_marker("integration"):
        return
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: _OfflineEncoding())
