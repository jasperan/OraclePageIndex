"""Names: when two spellings are one, and where a text prints them."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator

_CORPORATE = r"(?i:incorporated|inc|corporation|corp|company|co|limited|ltd|llc|l\.l\.c|llp|plc|gmbh|ag|n\.v|s\.a)"
_SUFFIX = re.compile(rf"[\s,]+{_CORPORATE}\.?$", re.I)
SMALL_WORDS = frozenset(("of", "the", "and", "for", "in", "on"))


def name_key(name: str) -> str:
    """Spelling-independent key: "Apple Inc." and "APPLE", or "GPU" and "GPUs", are the same entity."""
    text = re.sub(r"[’']s\b", "", name.strip())
    text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.I)
    text = without_suffix(text)
    text = re.sub(r"(?<=[A-Z])s$", "", text)  # GPUs
    key = re.sub(r"[^\w+#]+|_+", " ", text).strip().casefold()  # C++ is not C#
    return key[:-1] if len(key) > 3 and key.endswith("s") and key[-2] not in "sui" else key  # but not status, analysis


def without_suffix(name: str) -> str:
    """ "Hon Hai Precision Industry Co., Ltd." -> "Hon Hai Precision Industry"."""
    while (shorter := _SUFFIX.sub("", name)) != name and shorter:
        name = shorter
    return name


class NameIndex:
    """Finds many names in a text in one pass.

    Inside a longer name, a name of several words still counts: "generative and agentic AI" mentions "agentic AI".
    A single word does not: "Mac Studio" is not a "Mac".
    """

    def __init__(self, owners: dict[str, Hashable]):
        """``owners`` maps each spelling to whatever it stands for."""
        self._by_first_word: dict[str, list[tuple[re.Pattern, Hashable]]] = {}
        for name in sorted(owners, key=len, reverse=True):
            if first := re.match(r"\w+", name):
                self._by_first_word.setdefault(first[0].casefold(), []).append(
                    (_pattern(name), " " in name, owners[name])
                )

    def count(self, text: str) -> Counter:
        """Owner -> how often one of its names is printed."""
        hits: Counter = Counter()
        end = 0  # of the longest name found last
        inside: set[Hashable] = set()  # whose names were counted within it
        for word in re.finditer(r"(?<![\w-])\w+", text):
            if word.start() >= end:
                inside = set()
            for pattern, several_words, owner in self._by_first_word.get(word[0].casefold(), ()):
                if inside and (owner in inside or not several_words):
                    continue
                m = pattern.match(text, word.start())
                if m and (not inside or m.end() <= end):
                    hits[owner] += 1
                    inside.add(owner)
                    end = max(end, m.end())
        return hits


def _pattern(name: str) -> re.Pattern:
    """Line breaks and commas between the words may differ. Short and all-caps names must match case."""
    *words, last = name.split()
    body = "".join(re.escape(w.rstrip(".,")) + r"[.,]*\s+" for w in words) + re.escape(last)
    exact = len(name) <= 4 or name.isupper() or (not words and name[0].isupper())
    return re.compile(body + r"(?!\w)", 0 if exact else re.I)


def abbreviations(text: str) -> Iterator[tuple[str, str]]:
    """Definitions such as ``Department of Justice (“DOJ”)``, checked letter by letter."""
    for m in re.finditer(r"((?:[\w&’'.-]+\s+){1,8})\(\s*(?:the\s+)?[“\"]?([A-Z][A-Za-z&-]{1,9})[”\"]?\s*\)", text):
        words, short = m[1].split(), m[2]
        initials = [c for c in short if c.isupper()]
        if len(initials) < 2:
            continue
        for start in range(len(words)):
            tail = words[start:]
            if initials in (_initials(tail), _initials(w for w in tail if w.lower() not in SMALL_WORDS)):
                yield " ".join(tail), short
                break


def short_forms(names: Iterable[str], text: str) -> Iterator[tuple[str, str]]:
    """Definitions in the style of annual reports: ``Taiwan Semiconductor Manufacturing Company Limited, or TSMC,``."""
    for name in names:
        core = without_suffix(name)
        if " " not in name:
            continue
        body = r"[.,]*\s+".join(re.escape(w.rstrip(".,")) for w in core.split())
        definition = rf"\b{body}(?:[.,]*\s+{_CORPORATE}\b)*[.,]*\s+(?:or\s+|\(\s*)[“\"]?([A-Z][\w&-]*(?: [A-Z][\w&-]*){{0,3}})[”\"]?\s*[,.;)]"
        for m in re.finditer(definition, text):
            short = m[1]
            if short != core and (
                f"{core} ".startswith(f"{short} ")
                or (len(short) > 2 and "".join(_initials(name.split())).startswith(short))
            ):
                yield name, short


def _initials(words: Iterable[str]) -> list[str]:
    return [w[0].upper() for w in words]
