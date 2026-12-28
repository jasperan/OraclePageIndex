"""Passages -> entities and relations, each one checked against the text it came from.

The model proposes; the text decides. An entity is kept only if its name occurs in the document,
its mentions are found by matching rather than by asking, and a relation is kept only if both of
its ends occur in one passage, which becomes its evidence.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from .llm import LLMError, Ollama
from .names import NameIndex, abbreviations, name_key, short_forms, without_suffix
from .outline import Outline, Passage

logger = logging.getLogger(__name__)

Progress = Callable[[str, int, int], None]  # stage, done, total

ENTITY_TYPES = ["ORGANIZATION", "PERSON", "PRODUCT", "TECHNOLOGY", "LOCATION", "LAW", "EVENT", "CONCEPT"]
_ORG, _WHO = {"ORGANIZATION"}, {"ORGANIZATION", "PERSON"}
_THING = {"PRODUCT", "TECHNOLOGY"}
_IDEA = _THING | {"CONCEPT"}
# relation -> (meaning, allowed source types, allowed target types). Small models assert things like
# "Apple REGULATES Mac"; the signature is a cheap way to refuse them.
RELATIONS: dict[str, tuple[str, set[str], set[str]]] = {
    "PRODUCES": ("makes, develops or sells", _WHO, _THING),
    "SUPPLIES": ("sells components, materials or manufacturing to", _ORG, _ORG),
    "USES": ("uses or runs on", _WHO | _THING, _THING),
    "PART_OF": ("is a component, subsidiary or variant of", _ORG | _IDEA, _ORG | _IDEA),
    "BASED_ON": ("extends or is derived from", _IDEA, _IDEA),
    "COMPARED_WITH": ("is measured against", _THING, _THING),
    "COMPETES_WITH": ("is a rival of", _ORG | _THING, _ORG | _THING),
    "PARTNERS_WITH": ("develops or sells products jointly with", _ORG, _ORG),
    "ACQUIRED": ("bought", _ORG, _ORG | _THING),
    "OWNS": ("holds shares or rights in", _WHO, _ORG | {"PRODUCT"}),
    "LEADS": ("is today an executive, director or founder of", {"PERSON"}, _ORG),
    "OPERATES_IN": ("has offices, plants or sales in", _ORG, {"LOCATION"}),
    "LOCATED_IN": ("is a place within", {"LOCATION", "EVENT"}, {"LOCATION"}),
    "REGULATES": ("has legal authority over", _ORG | {"LAW", "LOCATION"}, _ORG),
    "SUED": ("brought a legal case against", _WHO | {"LOCATION"}, _WHO),
}
_SAME_TYPE = {"PART_OF", "COMPARED_WITH", "COMPETES_WITH"}  # both ends must be the same kind of thing
_SYMMETRIC = {"COMPARED_WITH", "COMPETES_WITH", "PARTNERS_WITH"}  # stored one way round

_CHUNK_CHARS = 4800
_GENERIC = frozenset(
    "company companies customer customers competitor competitors supplier suppliers partner partners employee "
    "employees management board director directors shareholder shareholders stockholder stockholders investor "
    "investors product products service services report filing document section table figure note market markets "
    "government governments authors author paper model models data method methods results we our us registrant "
    "subsidiary subsidiaries affiliate affiliates third party parties committee administrator trustee participant "
    "participants employer recipient holder dealer chief executive financial operating accounting officer officers "
    "president vice chairman secretary".split()
)
_PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "subject": {"type": "string"},
        "description": {"type": "string"},
    },
    "required": ["title", "subject", "description"],
}
_PROFILE_PROMPT = """Identify this document from its first page and its headings.

- title: a short, specific name a colleague would use, including the year or edition if there is one
- subject: the one company, person, system or topic it is about, as a proper name
- description: one sentence on what it covers

File name: {name}

First page:
{first_page}

Headings:
{headings}"""

_GRAPH_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "maxItems": 24,
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string", "maxLength": 80}, "type": {"enum": ENTITY_TYPES}},
                "required": ["name", "type"],
            },
        },
        "relations": {
            "type": "array",
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string", "maxLength": 80},
                    "relation": {"enum": list(RELATIONS)},
                    "target": {"type": "string", "maxLength": 80},
                },
                "required": ["source", "relation", "target"],
            },
        },
    },
    "required": ["entities", "relations"],
}
_GRAPH_PROMPT = """Extract a knowledge graph from an excerpt of "{title}", which is about {subject}.

entities: the specific people, organizations, products, technologies, places, laws, events and key technical or
business concepts that a reader might look up, the most important first. Copy each name exactly as the text spells
it. Skip generic words (customers, suppliers, the Company), dates, amounts and defined contract terms (Award, Plan).

relations: facts the excerpt states between two of those entities, read as "source RELATION target". Where the
text says "we" or "the Company", use {subject}. Most excerpts state only a few; return none rather than guess.
{relations}

Excerpt:
{text}"""

_CONFIRM_SCHEMA = {
    "type": "object",
    "properties": {"true": {"type": "array", "maxItems": 40, "items": {"type": "integer"}}},
    "required": ["true"],
}
_CONFIRM_PROMPT = """This passage is from "{title}", which is about {subject} (called "we" or "the Company").

{text}

Which of these claims does the passage state as a present fact? Return their numbers. Leave out a claim that is
reversed, only possible, planned, abandoned or in the past, that is about someone else, or that merely sounds likely
because both names occur. A completed acquisition counts as a present fact.

{claims}"""

_QUESTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "string", "maxLength": 110}}
    },
    "required": ["questions"],
}
_QUESTIONS_PROMPT = """Write three questions that a reader would ask this document and that the excerpts answer.
The first about a figure, the second about a cause or a risk, the third about how something works or is organized.
Each under 90 characters, understandable without having seen the document, and about its subject matter, not its form
and not about who holds an office.

{title}. {description}

{excerpts}"""


@dataclass(slots=True)
class Profile:
    title: str
    subject: str
    description: str


@dataclass(slots=True)
class Entity:
    name: str
    type: str
    aliases: set[str]


@dataclass(slots=True)
class Graph:
    entities: list[Entity]
    relations: set[tuple[int, str, int, int]]  # source, relation, target, passage index
    failed_chunks: int = 0


def profile_document(llm: Ollama, name: str, outline: Outline) -> Profile:
    passages = [p for s in outline.sections for p in s.passages]
    first_page = "\n".join(p.text for p in passages if p.page == passages[0].page)[:3000]
    headings = "\n".join("  " * s.depth + s.title for s in outline.sections if s.depth < 2)[:3000]
    reply = llm.json(_PROFILE_PROMPT.format(name=name, first_page=first_page, headings=headings), _PROFILE_SCHEMA, 400)
    return Profile(reply["title"].strip() or name, reply["subject"].strip(), reply["description"].strip())


def suggest_questions(llm: Ollama, profile: Profile, headings: list[str], outline: Outline, graph: Graph) -> list[str]:
    """Questions to start from, written from prose that states figures and from prose that states relations."""
    texts = [f"{h}\n{p.text}" for h, s in zip(headings, outline.sections) for p in s.passages]
    prose = [i for i, text in enumerate(texts) if len(text) > 500 and text.count(" | ") < 4]
    facts = Counter(passage for *_, passage in graph.relations)
    figures = {i: len(re.findall(r"[$€£]\d|\d%", texts[i])) for i in prose}
    best = {*sorted(prose, key=figures.get, reverse=True)[:4], *sorted(prose, key=lambda i: -facts[i])[:4]}
    excerpts = "\n\n".join(texts[i] for i in sorted(best or range(min(8, len(texts)))))
    prompt = _QUESTIONS_PROMPT.format(title=profile.title, description=profile.description, excerpts=excerpts)
    return [q.strip() for q in llm.json(prompt, _QUESTIONS_SCHEMA, 300)["questions"] if q.strip()]


def extract_graph(
    llm: Ollama,
    profile: Profile,
    passages: list[Passage],
    workers: int = 4,
    progress: Progress = lambda stage, done, total: None,
) -> Graph:
    chunks = _chunks(passages)
    entities: list[dict] = []
    relations: list[tuple[list[int], dict]] = []
    failed = 0
    vocabulary = "\n".join(f"  {name}: source {meaning} target" for name, (meaning, _, _) in RELATIONS.items())

    def ask(chunk: list[int]) -> dict:
        text = "\n\n".join(passages[i].text for i in chunk)
        prompt = _GRAPH_PROMPT.format(
            title=profile.title, subject=profile.subject or "its author", relations=vocabulary, text=text
        )
        return llm.json(prompt, _GRAPH_SCHEMA, 2000)

    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(ask, chunk): n for n, chunk in enumerate(chunks)}
        replies: dict[int, dict] = {}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                replies[futures[future]] = future.result()
            except LLMError as e:
                failed += 1
                logger.warning("Skipped one excerpt: %s", e)
            progress("Extracting entities", done, len(chunks))
    if chunks and failed == len(chunks):
        raise LLMError("Entity extraction failed for every excerpt; see the warnings above.")

    for n in sorted(replies):  # document order, so results do not depend on thread timing
        entities.extend(replies[n]["entities"])
        relations.extend((chunks[n], r) for r in replies[n]["relations"])
    graph = ground(profile, passages, entities, relations)
    graph.failed_chunks = failed
    graph.relations = _confirmed(llm, profile, passages, graph, workers, progress)
    return graph


def _confirmed(
    llm: Ollama, profile: Profile, passages: list[Passage], graph: Graph, workers: int, progress: Progress
) -> set[tuple[int, str, int, int]]:
    """The relations that a second reading of their passage confirms.

    Asked to extract, a small model fills the form: "Irish Minister for Finance PARTNERS_WITH Apple". Shown one
    passage and one claim, the same model is a much better judge.
    """
    by_passage: dict[int, list[tuple[int, str, int, int]]] = defaultdict(list)
    for relation in sorted(graph.relations):
        by_passage[relation[3]].append(relation)

    def ask(item: tuple[int, list]) -> list:
        passage, claims = item
        names = [e.name for e in graph.entities]
        listing = "\n".join(f"{n}. {names[s]} {RELATIONS[r][0]} {names[t]}" for n, (s, r, t, _) in enumerate(claims, 1))
        prompt = _CONFIRM_PROMPT.format(
            title=profile.title, subject=profile.subject or "its author", text=passages[passage].text, claims=listing
        )
        try:
            true = set(llm.json(prompt, _CONFIRM_SCHEMA, 200)["true"])
        except LLMError as e:
            logger.warning("Dropped %d relations that could not be checked: %s", len(claims), e)
            return []
        return [claim for n, claim in enumerate(claims, 1) if n in true]

    confirmed: set[tuple[int, str, int, int]] = set()
    with ThreadPoolExecutor(workers) as pool:
        for done, claims in enumerate(pool.map(ask, by_passage.items()), 1):
            confirmed.update(claims)
            progress("Checking relations", done, len(by_passage))
    return confirmed


def ground(
    profile: Profile, passages: list[Passage], proposed: list[dict], relations: list[tuple[list[int], dict]]
) -> Graph:
    """Merge spellings and drop whatever the text does not support."""
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    types: dict[str, Counter[str]] = defaultdict(Counter)
    if profile.subject:
        spellings[name_key(profile.subject)].update((profile.subject, without_suffix(profile.subject)))
    for item in proposed:
        name = _tidy(item["name"])
        if _is_specific(name, item["type"]):
            spellings[name_key(name)][name] += 1
            types[name_key(name)][item["type"]] += 1

    full_text = "\n".join(p.text for p in passages)
    printed = {name for names in spellings.values() for name in names}
    for long, short in sorted({*abbreviations(full_text), *short_forms(printed, full_text)}):
        a, b = name_key(long), name_key(short)
        if a in spellings and a != b:
            spellings[a][short] += 1
            spellings[a].update(spellings.pop(b, ()))
            types[a].update(types.pop(b, ()))

    owner = {spelling: key for key, names in spellings.items() for spelling in names}
    index = NameIndex(owner)
    mentioned_in: dict[str, set[int]] = defaultdict(set)
    for i, passage in enumerate(passages):
        for key in index.count(passage.text):
            mentioned_in[key].add(i)

    subject = name_key(profile.subject)
    speaks_for_subject = {
        i for i, p in enumerate(passages) if re.search(r"\b([Tt]he Company|[Ww]e|[Oo]ur|us)\b", p.text)
    }

    edges: set[tuple[str, str, str, int]] = set()
    alias_key = {name_key(s): k for s, k in owner.items()}
    kind = {key: types[key].most_common(1)[0][0] if types[key] else "ORGANIZATION" for key in spellings}
    for chunk, relation in relations:
        source, target = (alias_key.get(name_key(relation[end])) for end in ("source", "target"))
        if not source or not target or source == target:
            continue
        name = relation["relation"]
        _, sources, targets = RELATIONS[name]
        if kind[source] not in sources or kind[target] not in targets:
            continue
        if name in _SAME_TYPE and kind[source] != kind[target]:
            continue
        # The passage that names both ends, or else one where the subject calls itself "we".
        for i in sorted(chunk, key=lambda i: (i not in mentioned_in[source]) + (i not in mentioned_in[target])):
            present = [
                i in mentioned_in[key] or (key == subject and i in speaks_for_subject) for key in (source, target)
            ]
            if all(present):
                if name in _SYMMETRIC and (target == subject or (source != subject and target < source)):
                    source, target = target, source
                edges.add((source, name, target, i))
                break

    connected = {key for s, _, t, _ in edges for key in (s, t)}
    keep = [
        key
        for key in spellings
        if key in connected or len(mentioned_in[key]) > 1 or (mentioned_in[key] and kind[key] != "CONCEPT")
    ]
    number = {key: n for n, key in enumerate(keep)}
    return Graph(
        [Entity(_best_name(spellings[key]), kind[key], set(spellings[key])) for key in keep],
        {(number[s], r, number[t], i) for s, r, t, i in edges},
    )


def _chunks(passages: list[Passage]) -> list[list[int]]:
    """Group consecutive passages into prompts, leaving out tables of numbers."""
    chunks: list[list[int]] = []
    size = _CHUNK_CHARS
    for i, passage in enumerate(passages):
        digits = sum(c.isdigit() for c in passage.text)
        letters = sum(c.isalpha() for c in passage.text)
        if letters < 20 or digits > 0.25 * letters:
            continue
        if size + len(passage.text) > _CHUNK_CHARS:
            chunks.append([])
            size = 0
        chunks[-1].append(i)
        size += len(passage.text)
    return chunks


def _tidy(name: str) -> str:
    name = " ".join(name.split()).strip(" ,;:\"'“”")
    return name.rstrip(".") if len(name.split(" ")[-1]) > 5 else name  # keep the dot of "Inc." and "U.S."


def _is_specific(name: str, type_: str) -> bool:
    words = name.casefold().split()
    if not 2 <= len(name) <= 80 or len(words) > 8 or not re.search(r"[^\W\d]", name) or re.search(r"[%$]", name):
        return False
    if type_ == "CONCEPT" and len(words) == 1 and name.islower():  # "sales", "litigation"
        return False
    if all(w.strip("-'’") in _GENERIC for w in words if w not in {"the", "of", "and", "a", "third-party", "its"}):
        return False
    return type_ == "CONCEPT" or any(c.isupper() or c.isdigit() for c in name)


def _best_name(names: Counter[str]) -> str:
    """The most used spelling; on a tie, the longer one."""
    return max(names, key=lambda s: (names[s], len(s)))
