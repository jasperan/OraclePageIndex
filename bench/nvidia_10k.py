"""Benchmark on NVIDIA's 10-K filings for fiscal 2022 to 2026: 631 pages, 63 questions.

The questions, reference answers and key points were written by VectifyAI for PageIndex's own
benchmark (MIT licence); see bench/README.md. Everything but the grading runs locally.

    python bench/nvidia_10k.py fetch
    python bench/nvidia_10k.py index
    python bench/nvidia_10k.py retrieval                # no answers, just: was the figure retrieved?
    python bench/nvidia_10k.py answer                   # answers of plain RAG and of the product
    python bench/nvidia_10k.py sheet                    # answers in random order, without the system's name
    python bench/nvidia_10k.py report                   # after the sheet has been graded
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path

import httpx
import pymupdf

from oracle_pageindex.answer import messages
from oracle_pageindex.config import Settings
from oracle_pageindex.db import Database, Trace
from oracle_pageindex.index import index_pdf
from oracle_pageindex.llm import Ollama
from oracle_pageindex.retrieve import CHANNELS, Evidence, Plan, Retriever, Search
from oracle_pageindex.store import DuplicateDocument, Store

DATA = Path(__file__).parent / "data"
RESULTS = Path(__file__).parent / "results"
QUESTIONS_URL = (
    "https://raw.githubusercontent.com/VectifyAI/PageIndex/7d1163f046c230dd9cb184b605651f8bb06e8a33/"
    "cookbook/pageindex-vs-vector-10k/nvidia-10k-questions.json"
)
QUESTIONS_SHA256 = "3d2cf951d59f20c307810838ec0875b4fa656f168165ecf2a3f28092f4bab61f"
FILING_URL = "https://d18rn0p25nwr6d.cloudfront.net/CIK-0001045810/{}.pdf"
FILINGS = {  # fiscal year: (id of the file, SHA-256)
    2022: ("ca04d49f-caab-436f-9e6f-e8493c8e8515", "61ce01bbcd3886fa512dce61613a242a95c081d60b2f8bc0583b2f89ccad40eb"),
    2023: ("4e9abe7b-fdc7-4cd2-8487-dc3a99f30e98", "89981bbfcd91e20498c1060d7efb39022ac8f85e639f2841091695885aa9f8a8"),
    2024: ("1cbe8fe7-e08a-46e3-8dcc-b429fc06c1a4", "536f66d7f1c3413abbf643e0a02bd0aab65639116fe630225f3f93529244658b"),
    2025: ("177440d5-3b32-4185-8cc8-95500a9dc783", "b67bd67a64488a54886de001c788bc5059a965fc6ef5b4d8b71624951e13df8e"),
    2026: ("e361e58a-7483-44f5-bc62-a9080ae6ec72", "a056b59e4170c0123217a8e861a39af4a4a48d2df0d27b641017a618a280a396"),
}
PASSAGES = 12
CHUNK, OVERLAP = 1400, 200  # characters, about the size of the product's passages

# How each system searches: whether the model plans the search, and the channels it uses.
SYSTEMS = {
    "fixed": (False, ()),  # plain RAG: fixed-size chunks of the raw text, nearest vectors
    "vector": (False, ("vector",)),  # the same over the product's passages
    "plan+vector": (True, ("vector",)),
    "plan+text": (True, ("text",)),
    "plan+graph": (True, ("graph",)),
    "plan+text+vector": (True, ("text", "vector")),
    "full": (True, tuple(CHANNELS)),  # the product
}
ANSWERED = ("fixed", "vector", "full")


def fetch(*_):
    DATA.mkdir(exist_ok=True)
    wanted = {f"NVIDIA_{year}_10K.pdf": (FILING_URL.format(file_id), sha) for year, (file_id, sha) in FILINGS.items()}
    wanted["questions.json"] = QUESTIONS_URL, QUESTIONS_SHA256
    for name, (url, sha256) in wanted.items():
        path = DATA / name
        if not path.exists():
            path.write_bytes(httpx.get(url, timeout=120).raise_for_status().content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise SystemExit(f"{path} is not the file this benchmark was made for; delete it and try again")
    print(f"5 filings and {len(questions())} questions in {DATA}")


def questions() -> list[dict]:
    return json.loads((DATA / "questions.json").read_text())


def index(store: Store, llm: Ollama, args, settings: Settings):
    for year in FILINGS:
        try:
            print(index_pdf(store, llm, DATA / f"NVIDIA_{year}_10K.pdf", "nvidia-10k", year, settings.workers))
        except DuplicateDocument as e:
            print(e)


# -- systems -------------------------------------------------------------------------------------


class FixedChunks:
    """Plain RAG: windows of raw text, with the title of the filing, ranked by vector distance."""

    def __init__(self, store: Store, llm: Ollama):
        self.db, self.llm = store.db, llm
        with self.db.transaction() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS bench_chunks (
                    chunk_id NUMBER PRIMARY KEY, doc_id NUMBER, page NUMBER, title VARCHAR2(200), text CLOB,
                    embedding VECTOR(*, FLOAT32))""")
        documents = store.documents()
        stored = {r["doc_id"] for r in self.db.query("SELECT DISTINCT doc_id FROM bench_chunks")}
        if stored == {d["doc_id"] for d in documents}:
            return
        rows = []
        for d in documents:
            starts, text = [], ""
            for page in pymupdf.open(stream=store.pdf(d["doc_id"]), filetype="pdf"):
                starts.append(len(text))
                text += page.get_text() + "\n"
            for at in range(0, len(text), CHUNK - OVERLAP):
                page = sum(start <= at for start in starts)
                rows.append([len(rows), d["doc_id"], page, d["title"], text[at : at + CHUNK]])
        vectors = llm.embed([f"{title}\n{text}" for *_, title, text in rows], "passage")
        with self.db.transaction() as cur:
            cur.execute("DELETE FROM bench_chunks")
            cur.executemany(
                "INSERT INTO bench_chunks VALUES (:1, :2, :3, :4, :5, :6)",
                [(*row, array.array("f", v)) for row, v in zip(rows, vectors)],
            )

    def retrieve(self, plan: Plan, limit: int, trace: Trace | None = None) -> Evidence:
        rows = self.db.query(
            f"""
            SELECT chunk_id AS passage_id, doc_id, page, title AS doc_title, title AS heading, text
            FROM bench_chunks
            ORDER BY VECTOR_DISTANCE(embedding, :question, COSINE)
            FETCH FIRST {limit} ROWS ONLY""",
            "Nearest chunks",
            trace,
            question=array.array("f", self.llm.embed([plan.question], "question")[0]),
        )
        return Evidence(rows, [], [], [])


def systems(names, store: Store, llm: Ollama) -> dict[str, FixedChunks | Retriever]:
    return {n: FixedChunks(store, llm) if n == "fixed" else Retriever(store.db, llm, SYSTEMS[n][1]) for n in names}


def make_plan(q: dict, name: str, store: Store, llm: Ollama) -> Plan:
    if SYSTEMS[name][0]:
        return Retriever(store.db, llm).plan(q["question"], store.documents())
    return Plan(q["question"], [Search(q["question"])])


# -- retrieval -----------------------------------------------------------------------------------


def retrieval(store: Store, llm: Ollama, args, settings: Settings):
    """Share of the reference figures that appear in the retrieved passages of the right filing."""
    edition = {d["doc_id"]: d["doc_version"] for d in store.documents()}
    measured = [q for q in questions() if needles(q)]
    scores: dict[str, dict[str, float]] = {}
    millis: dict[str, float] = {}
    for name, system in systems(args.systems or SYSTEMS, store, llm).items():
        scores[name], times = {}, []
        for q in measured:
            trace = Trace()
            evidence = system.retrieve(make_plan(q, name, store, llm), PASSAGES, trace)
            scores[name][q["id"]] = found(q, evidence.passages, edition)
            times.append(sum(query.ms for query in trace.queries))
            if args.verbose and scores[name][q["id"]] < 1:
                print(name, q["id"], f"{scores[name][q['id']]:.0%}", q["question"][:160])
        millis[name] = statistics.median(times)
    if args.systems:
        for name in scores:
            print(f"{name}: {statistics.mean(scores[name].values()):.1%}")
        return
    scores["random"] = by_chance(measured, store, edition)
    RESULTS.mkdir(exist_ok=True)
    result = {"run": provenance(llm), "sql_ms": {n: round(ms) for n, ms in millis.items()}, "figures_found": scores}
    (RESULTS / "retrieval.json").write_text(json.dumps(result, indent=1) + "\n")
    report()


def found(q: dict, passages: list[dict], edition: dict[int, int]) -> float:
    filings = {int(f.split("_")[1]) for f in q["filings"]}
    printed = figures_in("\n".join(p["text"] for p in passages if edition[p["doc_id"]] in filings))
    return statistics.mean(any(way in printed for way in ways) for ways in needles(q))


def by_chance(measured: list[dict], store: Store, edition: dict[int, int], draws: int = 50) -> dict[str, float]:
    """What twelve random passages of the right filings would score."""
    passages = store.db.query("SELECT doc_id, text FROM opi_passages ORDER BY passage_id")
    pick = random.Random(0)
    scores = {}
    for q in measured:
        filings = {int(f.split("_")[1]) for f in q["filings"]}
        pool = [p for p in passages if edition[p["doc_id"]] in filings]
        scores[q["id"]] = statistics.mean(found(q, pick.sample(pool, PASSAGES), edition) for _ in range(draws))
    return scores


def needles(q: dict) -> list[list[str]]:
    """Figures the key points state and the question does not, each as the ways a filing may print it."""
    asked = figures_in(q["question"])
    out = []
    for point in q["key_points"]:
        point = re.sub(
            r"(January|February|March|April|May|June|July|August|September|October|November|December) \d+", "", point
        )
        for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand)?", point):
            number = m[1].rstrip(",").replace(",", "")
            if re.fullmatch(r"(19|20)\d\d", number) or number in asked or len(number.replace(".", "")) < 2:
                continue
            ways = [number]
            if m[2] == "billion":  # tables are printed in millions
                ways.append(f"{float(number) * 1000:.0f}")
            out.append(ways)
    return out


def figures_in(text: str) -> set[str]:
    return {n.rstrip(",").replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


# -- answers -------------------------------------------------------------------------------------


def answer(store: Store, llm: Ollama, args, settings: Settings):
    RESULTS.mkdir(exist_ok=True)
    run = provenance(llm)
    for name, system in systems(args.systems or ANSWERED, store, llm).items():
        path = RESULTS / f"answers-{name}.jsonl"
        rows = read(path)
        if rows and rows[0]["run"] != run:
            print(f"{name}: the earlier answers come from other code or models, starting over")
            rows = []
        done = {row["id"] for row in rows}
        with path.open("a" if rows else "w") as out:
            for q in questions():
                if q["id"] in done:
                    continue
                started = time.monotonic()
                plan = make_plan(q, name, store, llm)
                evidence = system.retrieve(plan, PASSAGES)
                reply = "".join(llm.stream(messages(plan, evidence)))
                pages = [f"{p['doc_title']} p. {p['page']}" for p in evidence.passages]
                seconds = round(time.monotonic() - started, 1)
                out.write(json.dumps({"id": q["id"], "answer": reply, "seconds": seconds, "pages": pages, "run": run}))
                out.write("\n")
                out.flush()
        print(name, "answered")


def sheet(*_):
    """One file for a judge, human or model, who must not know which system wrote which answer."""
    by_id = {q["id"]: q for q in questions()}
    rows = [(path.stem.removeprefix("answers-"), row) for path in answer_files() for row in read(path)]
    random.Random(7).shuffle(rows)
    key, items = {}, []
    for n, (name, row) in enumerate(rows, 1):
        q = by_id[row["id"]]
        key[n] = [name, row["id"]]
        shown = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", row["answer"])
        items.append({"item": n, **{k: q[k] for k in ("question", "answer", "key_points")}, "to_grade": shown})
    write(DATA / "sheet.jsonl", items)
    (RESULTS / "key.json").write_text(json.dumps(key) + "\n")
    print(f"{len(items)} answers in {DATA / 'sheet.jsonl'}; put the verdicts in {RESULTS / 'verdicts.jsonl'}")


# -- report --------------------------------------------------------------------------------------


def report(*_):
    kinds = {q["id"]: q["type"] for q in questions()}
    result = json.loads((RESULTS / "retrieval.json").read_text())
    print("\nReference figures found in 12 passages\n")
    table(result["figures_found"], kinds, result["sql_ms"], "SQL ms")
    if not (RESULTS / "verdicts.jsonl").exists():
        return
    key = json.loads((RESULTS / "key.json").read_text())
    correct: dict[str, dict[str, float]] = {}
    for v in read(RESULTS / "verdicts.jsonl"):
        name, question = key[str(v["item"])]
        correct.setdefault(name, {})[question] = float(all(v["points"]) and not v["contradiction"])
    seconds = {
        path.stem.removeprefix("answers-"): round(statistics.median(r["seconds"] for r in read(path)))
        for path in answer_files()
    }
    print("\nAnswers that state every key point and contradict nothing\n")
    table({n: correct[n] for n in SYSTEMS if n in correct}, kinds, seconds, "seconds")


def table(scores: dict[str, dict[str, float]], kinds: dict[str, str], extra: dict[str, int], extra_name: str) -> None:
    """Means by question type, and the paired difference to plain RAG with a bootstrap interval."""
    types = sorted(set(kinds.values()))
    print(f"| system | {' | '.join(types)} | all | against `fixed` | better / worse | {extra_name} |")
    print("|---" * (len(types) + 5) + "|")
    for name, by_question in scores.items():
        cells = [f"{statistics.mean(s for q, s in by_question.items() if kinds[q] == t):.0%}" for t in types]
        difference = [s - scores["fixed"][q] for q, s in by_question.items()]
        low, high = interval(difference)
        against = f"{statistics.mean(difference) * 100:+.0f} ({low * 100:+.0f} to {high * 100:+.0f})"
        wins = f"{sum(d > 0 for d in difference)} / {sum(d < 0 for d in difference)}"
        if name in ("fixed", "random"):
            against = wins = ""
        mean = f"{statistics.mean(by_question.values()):.0%}"
        print(f"| {name} | {' | '.join(cells)} | {mean} | {against} | {wins} | {extra.get(name, '')} |")


def interval(differences: list[float], draws: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval of the mean over questions."""
    pick = random.Random(0)
    means = sorted(statistics.fmean(pick.choices(differences, k=len(differences))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws)]


# -- plumbing ------------------------------------------------------------------------------------


def provenance(llm: Ollama) -> dict:
    """The models and a hash of the package: results of different code must not be mixed."""
    package = Path(__file__).parent.parent / "oracle_pageindex"
    code = hashlib.sha256()
    for name in ("answer.py", "extract.py", "index.py", "layout.py", "llm.py", "names.py", "outline.py", "retrieve.py"):
        code.update((package / name).read_bytes())
    return {"model": llm.model, "embed_model": llm.embed_model, "code": code.hexdigest()[:12]}


def answer_files() -> list[Path]:
    return sorted(RESULTS.glob("answers-*.jsonl"))


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    commands = {f.__name__: f for f in (fetch, index, retrieval, answer, sheet, report)}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=commands)
    parser.add_argument("systems", nargs="*", metavar="system", help=f"any of: {', '.join(SYSTEMS)}")
    parser.add_argument("-v", "--verbose", action="store_true", help="print the questions whose figures were missed")
    args = parser.parse_args()
    if unknown := set(args.systems) - set(SYSTEMS):
        parser.error(f"unknown system: {', '.join(unknown)}")
    if args.command in ("fetch", "sheet", "report"):
        return commands[args.command]()
    s = Settings.from_env()
    store = Store(Database(s.oracle_user, s.oracle_password, s.oracle_dsn))
    # Answers are never cached, so that their times are real.
    cache = {"index": Path.home() / ".cache/oracle-pageindex/replies.db", "retrieval": DATA / "bench-cache.db"}
    llm = Ollama(s.ollama_url, s.model, s.embed_model, s.num_ctx, cache.get(args.command))
    commands[args.command](store, llm, args, s)


if __name__ == "__main__":
    main()
