"""The reading room: a small JSON API and the page that uses it.

There is no authentication, so it binds to localhost by default and answers only to local host names
(a web page elsewhere could otherwise reach it through DNS rebinding).
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import pymupdf
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .answer import Answerer, Event, conversation
from .config import Settings
from .db import Database
from .extract import ENTITY_TYPES
from .index import EmbedModelMismatch
from .llm import LLMError, Ollama
from .store import Store

logger = logging.getLogger(__name__)

WEB = Path(__file__).parent / "web"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(None, max_length=36)


class PageRenderer:
    """Renders pages of the PDFs stored in Oracle. MuPDF is not thread-safe, hence the lock."""

    def __init__(self, store: Store, keep: int = 4):
        self._store = store
        self._keep = keep
        self._open: OrderedDict[str, pymupdf.Document] = OrderedDict()  # by hash: ids start over after a reset
        self._lock = threading.Lock()

    def png(self, doc_id: int, page: int, width: int) -> bytes | None:
        file = self._store.file_hash(doc_id)
        if file is None:
            return None
        with self._lock:
            doc = self._open.pop(file, None)
            if doc is None:
                data = self._store.pdf(doc_id)
                if data is None:
                    return None
                doc = pymupdf.open(stream=data, filetype="pdf")
            self._open[file] = doc
            while len(self._open) > self._keep:
                self._open.popitem(last=False)[1].close()
            if not 1 <= page <= doc.page_count:
                return None
            sheet = doc[page - 1]
            zoom = width / sheet.rect.width
            return sheet.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")


class WebFiles(StaticFiles):
    """Lets the browser keep files but ask whether they changed, so an upgrade never mixes versions."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    settings: Settings | None = None,
    store: Store | None = None,
    llm: Ollama | None = None,
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1"),
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = None
        if store is None:
            db = Database(settings.oracle_user, settings.oracle_password, settings.oracle_dsn)
        app.state.store = store or Store(db)
        app.state.llm = llm or Ollama(settings.ollama_url, settings.model, settings.embed_model, settings.num_ctx)
        app.state.pages = PageRenderer(app.state.store)
        yield
        if db:
            db.close()

    # No /docs: that page loads its scripts from a CDN. The API is described at /openapi.json.
    app = FastAPI(title="OraclePageIndex", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware("http")
    async def only_json_posts(request: Request, call_next):
        # Other sites can send a form or text/plain POST here without asking; JSON needs a preflight, which fails.
        if request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "Send application/json"}, status_code=415)
        return await call_next(request)

    @app.get("/api/library")
    def library(request: Request) -> dict:
        db: Store = request.app.state.store
        return {"documents": db.documents(), "stats": db.stats(), "model": request.app.state.llm.model}

    @app.get("/api/documents/{doc_id}/outline")
    def outline(request: Request, doc_id: int) -> list[dict]:
        return _found(request.app.state.store.outline(doc_id), "document")

    @app.get("/api/documents/{doc_id}/pages/{page}.png", response_class=Response)
    def page_image(request: Request, doc_id: int, page: int, width: Annotated[int, Query(ge=100, le=2400)] = 1200):
        png = _found(request.app.state.pages.png(doc_id, page, width), "page")
        return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/passages/{passage_id}")
    def passage(request: Request, passage_id: int) -> dict:
        return _found(request.app.state.store.passage(passage_id), "passage")

    @app.get("/api/entities")
    def entities(
        request: Request,
        q: str = "",
        type: Literal[*ENTITY_TYPES] | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 60,
    ) -> list[dict]:
        return request.app.state.store.entities(q, type, limit)

    @app.get("/api/entities/{entity_id}")
    def entity(request: Request, entity_id: int) -> dict:
        return _found(request.app.state.store.entity(entity_id), "entity")

    @app.get("/api/conversations/{session_id}")
    def stored_conversation(request: Request, session_id: str) -> list[dict]:
        return _found(conversation(request.app.state.store, session_id), "conversation")

    @app.post("/api/ask")
    def ask(request: Request, body: Question) -> StreamingResponse:
        answerer = Answerer(request.app.state.store, request.app.state.llm)
        events = answerer.ask(body.question.strip(), body.session_id)
        return StreamingResponse(_ndjson(events), media_type="application/x-ndjson")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/web", WebFiles(directory=WEB), name="web")
    return app


def _found(value, what: str):
    if not value:
        raise HTTPException(404, f"No such {what}")
    return value


def _ndjson(events: Iterator[Event]) -> Iterator[str]:
    """One JSON object per line. The status line is long gone, so failures travel as an event too."""
    try:
        for event in events:
            yield json.dumps({"kind": event.kind, **event.data}, default=str) + "\n"
    except (EmbedModelMismatch, LLMError) as e:
        yield json.dumps({"kind": "error", "message": str(e)}) + "\n"
    except Exception:
        logger.exception("Answering failed")
        yield json.dumps({"kind": "error", "message": "Something went wrong; the server log has the details."}) + "\n"
