"""Ollama client: schema-constrained JSON, streaming text and batched embeddings."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

_ATTEMPTS = 3

CUT_OFF = "The answer was cut off here, at the length limit."

# Some embedding models are trained with a prefix that says what the text is for.
_EMBED_PREFIX = {
    "embeddinggemma": {
        "passage": "title: none | text: ",
        "question": "task: search result | query: ",
        "name": "task: sentence similarity | query: ",
    },
    "nomic-embed-text": {"passage": "search_document: ", "question": "search_query: ", "name": "clustering: "},
}


class LLMError(RuntimeError):
    """The model could not be reached or did not return a usable reply."""


class Ollama:
    def __init__(self, url: str, model: str, embed_model: str, num_ctx: int = 16384, cache: Path | None = None):
        self.model = model
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self._http = httpx.Client(base_url=url, timeout=httpx.Timeout(600, connect=5))
        self._url = url
        self._cache = _Cache(cache) if cache else None

    def close(self) -> None:
        self._http.close()

    def json(self, prompt: str, schema: dict, max_tokens: int = 2048) -> dict:
        """Ask for a reply that matches a JSON schema. The grammar is enforced while decoding."""
        body = self._chat_body([{"role": "user", "content": prompt}], max_tokens) | {"format": schema}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if self._cache and (hit := self._cache.get(key)) is not None:
            return json.loads(hit)
        reply = self._post("/api/chat", body)["message"]["content"]
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:  # only possible when the reply hit max_tokens
            raise LLMError(f"{self.model} ran past {max_tokens} tokens without closing its JSON reply") from None
        if self._cache:
            self._cache.put(key, reply)
        return parsed

    def stream(self, messages: list[dict], max_tokens: int = 1024) -> Iterator[str]:
        """The reply as it is written. One that reaches the limit says so instead of just ending."""
        body = self._chat_body(messages, max_tokens) | {"stream": True}
        try:
            with self._http.stream("POST", "/api/chat", json=body) as response:
                if response.status_code != 200:
                    response.read()
                    self._raise_for(response)
                for line in filter(None, response.iter_lines()):
                    part = json.loads(line)
                    if "error" in part:
                        raise LLMError(f"Ollama stopped while answering: {part['error']}")
                    if text := part["message"]["content"]:
                        yield text
                    if part.get("done_reason") == "length":
                        yield f"\n\n{CUT_OFF}"
        except httpx.TransportError as e:
            raise LLMError(self._unreachable(e)) from e

    def embed(self, texts: list[str], kind: Literal["passage", "question", "name"]) -> list[list[float]]:
        prefix = _EMBED_PREFIX.get(self.embed_model.split(":")[0], {}).get(kind, "")
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = [prefix + t for t in texts[i : i + 64]]
            reply = self._post("/api/embed", {"model": self.embed_model, "input": batch})
            vectors.extend(reply["embeddings"])
        return vectors

    def missing_models(self) -> list[str]:
        """Configured models that are not pulled yet. Raises LLMError if Ollama is not running."""
        try:
            tags = self._http.get("/api/tags").raise_for_status().json()["models"]
        except httpx.HTTPError as e:
            raise LLMError(self._unreachable(e)) from e
        have = {t["name"] for t in tags} | {t["name"].removesuffix(":latest") for t in tags}
        return [m for m in (self.model, self.embed_model) if m not in have]

    # -- internals -----------------------------------------------------------------------------

    def _chat_body(self, messages: list[dict], max_tokens: int) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }

    def _post(self, path: str, body: dict) -> dict:
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                response = self._http.post(path, json=body)
                if response.status_code < 500:
                    self._raise_for(response)
                    return response.json()
                problem = f"HTTP {response.status_code}: {response.text[:200]}"
            except httpx.ConnectError as e:
                raise LLMError(self._unreachable(e)) from e
            except httpx.TransportError as e:
                problem = repr(e)
            logger.warning("Ollama call failed (%d/%d): %s", attempt, _ATTEMPTS, problem)
            if attempt < _ATTEMPTS:
                time.sleep(2**attempt)
        raise LLMError(f"Ollama failed {_ATTEMPTS} times: {problem}")

    def _raise_for(self, response: httpx.Response) -> None:
        if response.status_code == 404:
            model = json.loads(response.request.content).get("model", self.model)
            raise LLMError(f"Model '{model}' is not available. Run: ollama pull {model}")
        if response.status_code >= 400:
            raise LLMError(f"Ollama rejected the request: {response.text[:300]}")

    def _unreachable(self, error: Exception) -> str:
        return f"Ollama is not reachable at {self._url} ({type(error).__name__}). Start it with: ollama serve"


class _Cache:
    """Replies kept on disk, so an interrupted indexing run resumes instead of starting over."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, reply TEXT) WITHOUT ROWID")
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, reply: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO replies VALUES (?, ?)", (key, reply))
