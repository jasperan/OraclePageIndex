"""Command line: ``oracle-pageindex index report.pdf``, then ``oracle-pageindex ask "..."``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from functools import partial
from pathlib import Path

import oracledb
import pymupdf
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from . import __version__
from .answer import Answerer
from .config import Settings, SettingsError
from .db import Database
from .extract import ENTITY_TYPES
from .index import EmbedModelMismatch, index_pdf
from .llm import LLM, LLMError, MuseGlimmer, create_llm
from .store import DuplicateDocument, Store

out = Console(highlight=False)
err = Console(stderr=True, highlight=False)


class CommandError(Exception):
    """A problem the user can fix; printed without a traceback."""


# -- commands ----------------------------------------------------------------------------------


def cmd_doctor(args, settings: Settings) -> int:
    """Check every dependency and say how to fix what is missing."""
    healthy = True

    def report(ok: bool, name: str, detail: str) -> None:
        nonlocal healthy
        healthy &= ok
        out.print(
            Text.assemble(
                ("ok    " if ok else "FIX   ", "green" if ok else "bold red"),
                f"{name:<10}",
                (detail, "dim" if ok else ""),
            )
        )

    try:
        db = Database(settings.oracle_user, settings.oracle_password, settings.oracle_dsn)
        version = db.query("SELECT version_full AS v FROM product_component_version FETCH FIRST 1 ROW ONLY")[0]["v"]
        report(True, "database", f"{settings.oracle_user}@{settings.oracle_dsn}, version {version}")
        ready = db.has_schema()
        if ready:
            s = Store(db).stats()
            report(True, "schema", f"{s['documents']} documents, {s['passages']} passages, {s['entities']} entities")
        else:
            report(False, "schema", "run: oracle-pageindex init")
        db.close()
    except oracledb.Error as e:
        report(False, "database", f"{_first_line(e)}\n{'':16}run: docker compose up -d --wait")
    llm = create_llm(settings)
    if isinstance(llm, MuseGlimmer):
        try:
            llm.check_chat()
            report(True, "model", f"{settings.model} at {settings.muse_url}")
        except LLMError as e:
            report(False, "model", str(e))
        try:
            missing = llm.missing_embed_models()
            report(True, "ollama", settings.ollama_url)
            if settings.embed_model in missing:
                report(False, "model", f"run: ollama pull {settings.embed_model}")
            else:
                report(True, "model", settings.embed_model)
        except LLMError as e:
            report(False, "ollama", str(e))
    else:
        try:
            missing = llm.missing_models()
            report(True, "ollama", settings.ollama_url)
            for model in (settings.model, settings.embed_model):
                report(model not in missing, "model", model if model not in missing else f"run: ollama pull {model}")
        except LLMError as e:
            report(False, "ollama", str(e))
    return 0 if healthy else 1


def cmd_init(args, settings: Settings) -> int:
    db = _connect(settings, need_schema=False)
    if args.reset:
        if not args.yes and input("This deletes every indexed document. Type 'reset' to continue: ") != "reset":
            raise CommandError("Nothing was changed.")
        db.drop_schema()
    db.create_schema()
    out.print("Schema and property graph [bold]document_graph[/] are ready.")
    return 0


def cmd_index(args, settings: Settings) -> int:
    paths = [Path(p) for p in args.files]
    for path in paths:
        if not path.is_file():
            raise CommandError(f"No such file: {path}")
    if args.edition is not None and not args.group:
        raise CommandError("--edition needs --group, the name shared by all editions of the document.")
    if args.group and args.edition is None:
        raise CommandError("--group needs --edition, for example the year of this edition.")
    if args.group and len(paths) > 1:
        raise CommandError("--group and --edition describe one file; index the editions one by one.")

    store, llm = Store(_connect(settings)), _llm(settings, cached=True)
    if missing := llm.missing_models():
        raise CommandError("Models are missing. Run: " + " && ".join(f"ollama pull {m}" for m in missing))
    failed = 0
    for path in paths:
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("{task.description:<22}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=err,
                transient=True,
            ) as bar:
                task = bar.add_task("Starting", total=None)
                stats = index_pdf(
                    store,
                    llm,
                    path,
                    args.group,
                    args.edition,
                    settings.workers,
                    partial(_show_progress, bar, task),
                )
        except (DuplicateDocument, ValueError, pymupdf.FileDataError) as e:
            err.print(f"[yellow]Skipped[/] {escape(f'{path.name}: {e}')}")
            failed += 1
            continue
        out.print(f"[bold]{stats['title']}[/]  [dim]document {stats['doc_id']}, {stats['seconds']:.0f} s[/]")
        out.print(
            f"  {stats['pages']} pages, {stats['sections']} sections (from {stats['outline_source']}), {stats['passages']} passages\n"
            f"  {stats['entities']} entities, {stats['mentions']} mentions, {stats['relations']} relations"
        )
        if stats["skipped_excerpts"]:
            out.print(
                f"  [yellow]{stats['skipped_excerpts']} excerpts gave no usable reply and carry no new entities[/]"
            )
        if stats["unread_pages"]:
            pages = ", ".join(map(str, stats["unread_pages"][:12])) + (" …" if len(stats["unread_pages"]) > 12 else "")
            out.print(f"  [yellow]No text layer on pages {pages}. Run ocrmypdf on the file to have them read.[/]")
    return 1 if failed else 0


def _show_progress(bar: Progress, task, stage: str, done: int, total: int) -> None:
    bar.update(task, description=stage, completed=done, total=total or None)


def cmd_ask(args, settings: Settings) -> int:
    store = Store(_connect(settings))
    answerer = Answerer(store, _llm(settings))
    evidence: dict = {}
    for event in answerer.ask(args.question, args.session, args.passages):
        if event.kind == "plan":
            for search in event.data["searches"]:
                err.print(Text(f"looking for: {search['query']}", style="dim"))
        elif event.kind == "evidence":
            evidence = event.data
            if args.sql:
                _print_queries(evidence["queries"])
        elif event.kind == "answer":
            answer = event.data
    out.print()
    out.print(Markdown(answer["text"]))
    if answer["citations"]:
        out.print()
        labels = {d["doc_id"]: d["page_labels"] for d in store.documents()}
    for c in answer["citations"]:
        path = c["heading"].split(" > ", 1)[-1]
        printed = labels[c["doc_id"]][c["page"] - 1]
        page = f"page {c['page']}" + (f" (printed {printed})" if printed not in ("", str(c["page"])) else "")
        out.print(
            Text.assemble((f"  [{c['marker']}] ", "bold"), f"{c['doc_title']}, {page}", (f"  {path}", "dim")),
            soft_wrap=True,
        )
    if answer["unverified"]:
        out.print(f"\n[yellow]Not printed in the cited passages, so check them:[/] {', '.join(answer['unverified'])}")
    if answer["uncited"]:
        out.print("\n[yellow]Stated without a source:[/] " + escape("; ".join(answer["uncited"])))
    if answer["session_id"]:
        out.print(f"\n[dim]Follow up with: --session {answer['session_id']}[/]", soft_wrap=True)
    return 0


def _print_queries(queries: list[dict]) -> None:
    for q in queries:
        out.print(f"\n[bold]{q['purpose']}[/]  [dim]{q['rows']} rows, {q['ms']} ms[/]")
        out.print(Syntax(q["sql"], "sql", theme="ansi_dark", background_color="default", word_wrap=True))
        out.print(Text(", ".join(f":{k} = {v!r}" for k, v in q["binds"].items()), style="dim"))


def cmd_docs(args, settings: Settings) -> int:
    table = Table("id", "title", "edition", "pages", "sections", "passages", box=None, header_style="dim")
    for d in Store(_connect(settings)).documents():
        edition = f"{d['doc_group']} {d['doc_version']}" if d["doc_group"] else ""
        table.add_row(
            str(d["doc_id"]), d["title"], edition, str(d["page_count"]), str(d["sections"]), str(d["passages"])
        )
    out.print(table if table.row_count else "No documents yet. Add one with: oracle-pageindex index report.pdf")
    return 0


def cmd_outline(args, settings: Settings) -> int:
    store = Store(_connect(settings))
    doc = next((d for d in store.documents() if d["doc_id"] == args.document), None)
    if not doc:
        raise CommandError(f"There is no document {args.document}. See: oracle-pageindex docs")
    tree = Tree(Text(doc["title"], style="bold"))
    branches = {None: tree}
    for s in store.outline(args.document):
        if args.depth is None or s["depth"] < args.depth:
            label = Text.assemble(s["title"], (f"  {s['start_page']}", "dim"))
            branches[s["section_id"]] = branches[s["parent_id"]].add(label)
    out.print(tree)
    return 0


def cmd_diff(args, settings: Settings) -> int:
    store = Store(_connect(settings))
    editions = {d["doc_version"] for d in store.documents() if d["doc_group"] == args.group}
    for edition in (args.old, args.new):
        if edition not in editions:
            raise CommandError(f"There is no edition {edition} of {args.group!r}. See: oracle-pageindex docs")
    rows = store.changes(args.group, args.old, args.new, args.type and args.type.upper())
    table = Table("entity", "type", str(args.old), str(args.new), "", box=None, header_style="dim")
    for r in [r for r in rows if r["old_hits"] != r["new_hits"]][: args.limit]:
        note = "new" if not r["old_hits"] else "gone" if not r["new_hits"] else ""
        style = {"new": "green", "gone": "red"}.get(note)
        table.add_row(r["name"], r["type"].lower(), str(r["old_hits"]), str(r["new_hits"]), note, style=style)
    out.print(table)
    return 0


def cmd_remove(args, settings: Settings) -> int:
    if not Store(_connect(settings)).delete_document(args.document):
        raise CommandError(f"There is no document {args.document}. See: oracle-pageindex docs")
    out.print(f"Removed document {args.document}.")
    return 0


def cmd_serve(args, settings: Settings) -> int:
    import uvicorn

    from .server import create_app

    _connect(settings).close()  # fail here, with advice, rather than inside the server
    err.print(f"Open [bold]http://{args.host}:{args.port}[/]")
    app = create_app(settings, allowed_hosts=("localhost", "127.0.0.1", *args.allow_host))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


# -- wiring ------------------------------------------------------------------------------------


def _connect(settings: Settings, need_schema: bool = True) -> Database:
    try:
        db = Database(settings.oracle_user, settings.oracle_password, settings.oracle_dsn)
        ready = db.has_schema()  # the pool connects on first use, so this is also the test of the connection
        if need_schema and not ready:
            raise CommandError("The database has no schema yet. Run: oracle-pageindex init")
        return db
    except oracledb.Error as e:
        raise CommandError(
            f"Cannot use Oracle at {settings.oracle_dsn}: {_first_line(e)}\nRun `oracle-pageindex doctor` for help."
        ) from e


def _llm(settings: Settings, cached: bool = False) -> LLM:
    home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return create_llm(settings, home / "oracle-pageindex" / "replies.db" if cached else None)


def _first_line(e: Exception) -> str:
    return str(e).splitlines()[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oracle-pageindex",
        description="Ask questions of PDFs, answered with page citations from an Oracle property graph.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log what happens inside")
    parser.add_argument("--model", help="Ollama model, or muse-glimmer, instead of PAGEINDEX_MODEL")
    parser.add_argument("--dsn", help="Oracle DSN, instead of ORACLE_DSN")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, handler, help: str) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=help, description=help)
        p.set_defaults(handler=handler)
        return p

    add("doctor", cmd_doctor, "check the database, the models and the schema")

    p = add("init", cmd_init, "create the tables and the property graph")
    p.add_argument("--reset", action="store_true", help="drop everything first")
    p.add_argument("--yes", action="store_true", help="do not ask before --reset")

    p = add("index", cmd_index, "add PDFs")
    p.add_argument("files", nargs="+", metavar="PDF")
    p.add_argument("--group", help="name shared by all editions of this document, e.g. nvidia-10k")
    p.add_argument("--edition", type=int, help="number of this edition, e.g. 2025")

    p = add("ask", cmd_ask, "answer a question, with citations")
    p.add_argument("question")
    p.add_argument("--session", help="continue an earlier conversation")
    p.add_argument("--sql", action="store_true", help="show every query that ran")
    p.add_argument(
        "--passages", type=int, choices=range(1, 31), default=12, metavar="N", help="passages to read (default 12)"
    )

    add("docs", cmd_docs, "list the documents")

    p = add("outline", cmd_outline, "print the section tree of a document")
    p.add_argument("document", type=int)
    p.add_argument("--depth", type=int, help="levels to show")

    p = add("diff", cmd_diff, "compare which entities two editions talk about")
    p.add_argument("group")
    p.add_argument("old", type=int)
    p.add_argument("new", type=int)
    p.add_argument("--type", choices=[t.lower() for t in ENTITY_TYPES], help="only entities of this type")
    p.add_argument("--limit", type=int, default=30)

    p = add("remove", cmd_remove, "delete a document and what only it mentions")
    p.add_argument("document", type=int)

    p = add("serve", cmd_serve, "open the reading room in a browser")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="NAME",
        help="also answer to this host name, for use behind a proxy (there is no login; the proxy has to ask for one)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=err, show_path=False, show_time=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = Settings.from_env()
        settings.model = args.model or settings.model
        settings.oracle_dsn = args.dsn or settings.oracle_dsn
        return args.handler(args, settings)
    except (CommandError, EmbedModelMismatch, LLMError, SettingsError) as e:
        err.print(escape(str(e)), style="red")
        return 1
    except oracledb.Error as e:
        err.print(escape(f"Oracle: {_first_line(e)}"), style="red")
        return 1
    except KeyboardInterrupt:
        err.print("Stopped. Finished model calls are cached, so running it again picks up from here.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
