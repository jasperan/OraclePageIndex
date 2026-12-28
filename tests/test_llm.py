"""The Ollama client against a fake server."""

import json

import httpx
import pytest

from oracle_pageindex import llm as llm_module
from oracle_pageindex.llm import CUT_OFF, LLMError, Ollama

SCHEMA = {"type": "object"}


def client(handler, monkeypatch, cache=None):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    ollama = Ollama("http://test", "m", "e", cache=cache)
    ollama._http = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    return ollama


def reply(content):
    return httpx.Response(200, json={"message": {"content": content}})


def test_schema_is_sent_as_a_decoding_constraint(monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return reply('{"a": 1}')

    assert client(handler, monkeypatch).json("hi", SCHEMA) == {"a": 1}
    assert seen[0]["format"] == SCHEMA and seen[0]["options"]["temperature"] == 0


def test_missing_model_says_how_to_get_it(monkeypatch):
    with pytest.raises(LLMError, match="ollama pull m"):
        client(lambda r: httpx.Response(404, json={"error": "not found"}), monkeypatch).json("hi", SCHEMA)


def test_server_errors_are_retried(monkeypatch):
    responses = iter([httpx.Response(500), httpx.Response(503), reply("{}")])
    assert client(lambda r: next(responses), monkeypatch).json("hi", SCHEMA) == {}


def test_unreachable_server_fails_at_once(monkeypatch):
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="ollama serve"):
        client(handler, monkeypatch).json("hi", SCHEMA)
    assert len(calls) == 1


def test_truncated_json_is_reported_not_returned(monkeypatch):
    with pytest.raises(LLMError, match="tokens"):
        client(lambda r: reply('{"a": ['), monkeypatch).json("hi", SCHEMA)


def test_cache_survives_a_restart_and_depends_on_the_prompt(monkeypatch, tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return reply(json.dumps({"n": len(calls)}))

    first = client(handler, monkeypatch, tmp_path / "c.db")
    assert first.json("a", SCHEMA) == {"n": 1}
    second = client(handler, monkeypatch, tmp_path / "c.db")
    assert second.json("a", SCHEMA) == {"n": 1}
    assert second.json("b", SCHEMA) == {"n": 2}


def test_error_in_the_middle_of_a_stream_is_raised(monkeypatch):
    lines = '{"message": {"content": "Net "}}\n{"error": "out of memory"}\n'
    with pytest.raises(LLMError, match="out of memory"):
        list(client(lambda r: httpx.Response(200, text=lines), monkeypatch).stream([]))


def test_a_reply_that_hits_the_limit_says_so(monkeypatch):
    line = '{"message": {"content": "B [1] and"}, "done": true, "done_reason": "length"}'
    reply = client(lambda r: httpx.Response(200, text=line), monkeypatch).stream([])
    assert "".join(reply) == f"B [1] and\n\n{CUT_OFF}"


def test_stream_yields_text_as_it_arrives(monkeypatch):
    lines = "\n".join(json.dumps({"message": {"content": c}}) for c in ("Net ", "sales", "")) + "\n"
    assert list(client(lambda r: httpx.Response(200, text=lines), monkeypatch).stream([])) == ["Net ", "sales"]
