"""The Muse-Glimmer client against a fake OpenAI-compatible server."""

import json

import httpx
import pytest

from oracle_pageindex import llm as llm_module
from oracle_pageindex.config import Settings
from oracle_pageindex.llm import CUT_OFF, LLMError, MuseGlimmer, Ollama, create_llm

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def reply(content, reasoning="thinking", finish="stop"):
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish}
            ]
        },
    )


def events(*deltas, finish=None):
    lines = []
    for delta in deltas:
        lines.append(f"data: {json.dumps({'choices': [{'delta': delta}]})}")
    lines.append(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': finish}]})}")
    lines.append("data: [DONE]")
    return "\n".join(lines) + "\n"


class Embedder:
    embed_model = "embeddinggemma"

    def __init__(self):
        self.seen = []

    def embed(self, texts, kind):
        self.seen.append(kind)
        return [[float(len(t))] for t in texts]

    def missing_models(self):
        return []

    def close(self):
        pass


def client(handler, monkeypatch, embedder=None, **kwargs):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    muse = MuseGlimmer("http://test/v1", "muse-glimmer", embedder or Embedder(), **kwargs)
    muse._http = httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler))
    return muse


def test_json_sends_the_schema_effort_and_a_floor_under_max_tokens(monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return reply('{"a": 1}')

    assert client(handler, monkeypatch).json("hi", SCHEMA, 200) == {"a": 1}
    assert seen[0]["model"] == "muse-glimmer"
    assert seen[0]["reasoning_effort"] == "low"
    assert seen[0]["max_tokens"] == 4096
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert seen[0]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert "temperature" not in seen[0]


def test_thinking_that_uses_up_the_limit_is_reported_not_returned(monkeypatch):
    with pytest.raises(LLMError, match="thinking"):
        client(lambda r: reply(None, finish="length"), monkeypatch).json("hi", SCHEMA)


def test_truncated_json_is_reported_not_returned(monkeypatch):
    with pytest.raises(LLMError, match="tokens"):
        client(lambda r: reply('{"a": [', finish="length"), monkeypatch).json("hi", SCHEMA)


def test_server_errors_are_retried(monkeypatch):
    responses = iter([httpx.Response(500), httpx.Response(503), reply("{}")])
    assert client(lambda r: next(responses), monkeypatch).json("hi", SCHEMA) == {}


def test_unreachable_server_says_where_to_point_it(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="PAGEINDEX_MUSE_URL"):
        client(handler, monkeypatch).json("hi", SCHEMA)


def test_context_length_error_is_explained(monkeypatch):
    response = httpx.Response(400, json={"error": {"code": "context_length_exceeded", "message": "too long"}})
    with pytest.raises(LLMError, match="context window"):
        client(lambda r: response, monkeypatch).json("hi", SCHEMA)


def test_cache_survives_a_restart_and_depends_on_the_prompt(monkeypatch, tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return reply(json.dumps({"n": len(calls)}))

    first = client(handler, monkeypatch, cache=tmp_path / "c.db")
    assert first.json("a", SCHEMA) == {"n": 1}
    second = client(handler, monkeypatch, cache=tmp_path / "c.db")
    assert second.json("a", SCHEMA) == {"n": 1}
    assert second.json("b", SCHEMA) == {"n": 2}


def test_stream_yields_the_answer_and_leaves_out_the_thinking(monkeypatch):
    seen = []
    text = events({"reasoning_content": "Let me think. "}, {"content": "Net "}, {"content": "sales"}, finish="stop")

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, text=text)

    assert list(client(handler, monkeypatch).stream([{"role": "user", "content": "hi"}], 100)) == ["Net ", "sales"]
    assert seen[0]["stream"] is True and seen[0]["max_tokens"] == 4096 and seen[0]["reasoning_effort"] == "low"


def test_a_stream_that_only_thinks_says_so(monkeypatch):
    text = events({"reasoning_content": "Still thinking."}, finish="length")
    with pytest.raises(LLMError, match="thinking"):
        list(client(lambda r: httpx.Response(200, text=text), monkeypatch).stream([]))


def test_a_stream_that_hits_the_limit_says_so(monkeypatch):
    text = events({"content": "B [1] and"}, finish="length")
    reply = client(lambda r: httpx.Response(200, text=text), monkeypatch).stream([])
    assert "".join(reply) == f"B [1] and\n\n{CUT_OFF}"


def test_embeddings_stay_on_ollama(monkeypatch):
    embedder = Embedder()
    muse = client(lambda r: httpx.Response(200), monkeypatch, embedder=embedder)
    assert muse.embed(["abc", "d"], "passage") == [[3.0], [1.0]]
    assert muse.embed_model == "embeddinggemma" and embedder.seen == ["passage"]


def test_missing_models_checks_muse_and_only_the_embedding_model_on_ollama(monkeypatch):
    def muse_handler(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"data": [{"id": "muse-glimmer"}]})

    def ollama_handler(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "embeddinggemma:latest"}]})

    embedder = Ollama("http://ollama", "embeddinggemma", "embeddinggemma")
    embedder._http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(ollama_handler))
    muse = client(muse_handler, monkeypatch, embedder=embedder)
    assert muse.missing_models() == []

    embedder._http = httpx.Client(
        base_url="http://ollama",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"models": []})),
    )
    assert muse.missing_models() == ["embeddinggemma"]


def test_the_factory_picks_muse_only_for_its_own_model():
    muse = create_llm(Settings(model="muse-glimmer"))
    assert isinstance(muse, MuseGlimmer) and muse.embed_model == "embeddinggemma"
    assert muse.model == "muse-glimmer"
    muse.close()
    ollama = create_llm(Settings())
    assert isinstance(ollama, Ollama)
    ollama.close()


def test_the_muse_url_can_be_set_from_the_environment(monkeypatch):
    monkeypatch.setenv("PAGEINDEX_MODEL", "muse-glimmer")
    monkeypatch.setenv("PAGEINDEX_MUSE_URL", "http://127.0.0.1:9000/v1")
    settings = Settings.from_env()
    assert settings.model == "muse-glimmer" and settings.muse_url == "http://127.0.0.1:9000/v1"
