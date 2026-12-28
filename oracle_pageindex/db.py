"""Oracle connection pool, schema management and a small query tracer."""

from __future__ import annotations

import logging
import time
from array import array
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.resources import files

import oracledb

logger = logging.getLogger(__name__)

oracledb.defaults.fetch_lobs = False  # CLOB/BLOB columns arrive as str/bytes, without a round trip each

_TABLES = (
    "citations",
    "turns",
    "relations",
    "mentions",
    "aliases",
    "entities",
    "passages",
    "sections",
    "documents",
)


@dataclass(slots=True)
class TracedQuery:
    purpose: str
    sql: str
    binds: dict
    rows: int
    ms: float


@dataclass(slots=True)
class Trace:
    """Every statement one question ran, so an answer can show its work."""

    queries: list[TracedQuery] = field(default_factory=list)


class Database:
    def __init__(self, user: str, password: str, dsn: str, pool_max: int = 8):
        self._pool = oracledb.create_pool(user=user, password=password, dsn=dsn, min=1, max=pool_max, increment=1)

    def close(self) -> None:
        self._pool.close(force=True)

    @contextmanager
    def transaction(self):
        """A cursor whose work is committed as one unit, or not at all."""
        with self._pool.acquire() as conn:
            try:
                with conn.cursor() as cur:
                    yield cur
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def query(self, sql: str, purpose: str = "", trace: Trace | None = None, /, **binds) -> list[dict]:
        started = time.perf_counter()
        with self._pool.acquire() as conn, conn.cursor() as cur:
            cur.arraysize = cur.prefetchrows = 1000
            cur.execute(sql, binds)
            names = [d.name.lower() for d in cur.description]
            rows = [dict(zip(names, row)) for row in cur]
        if trace is not None:
            ms = (time.perf_counter() - started) * 1000
            shown = {k: f"<vector of {len(v)}>" if isinstance(v, array) else v for k, v in binds.items()}
            trace.queries.append(TracedQuery(purpose, _dedent(sql), shown, len(rows), round(ms, 1)))
        return rows

    # -- schema --------------------------------------------------------------------------------

    def create_schema(self) -> None:
        with self.transaction() as cur:
            for statement in schema_statements():
                cur.execute(statement)

    def drop_schema(self) -> None:
        with self.transaction() as cur:
            cur.execute("DROP PROPERTY GRAPH IF EXISTS document_graph")
            for table in _TABLES:
                cur.execute(f"DROP TABLE IF EXISTS opi_{table} CASCADE CONSTRAINTS PURGE")

    def has_schema(self) -> bool:
        return bool(self.query("SELECT 1 FROM user_property_graphs WHERE graph_name = 'DOCUMENT_GRAPH'"))


def schema_statements() -> list[str]:
    """Split schema.sql the way SQL*Plus does: ';' ends SQL, a lone '/' ends PL/SQL."""
    statements: list[str] = []
    lines: list[str] = []
    in_plsql = False
    for raw in files(__package__).joinpath("schema.sql").read_text("utf-8").splitlines():
        line = raw if in_plsql else raw.split("--", 1)[0].rstrip()
        if not lines and not line.strip():
            continue
        if not lines and line.strip().upper() in ("BEGIN", "DECLARE"):
            in_plsql = True
        if in_plsql and line.strip() == "/":
            statements.append("\n".join(lines))
            lines, in_plsql = [], False
        elif not in_plsql and line.endswith(";"):
            statements.append("\n".join([*lines, line[:-1]]))
            lines = []
        else:
            lines.append(line)
    if lines:
        raise ValueError(f"schema.sql ends inside a statement: {lines[0]!r}")
    return statements


def _dedent(sql: str) -> str:
    lines = sql.strip("\n").rstrip().splitlines()
    margin = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
    return "\n".join(line[margin:] for line in lines)
