"""Shared technology-term dictionary (used by translation and labeling)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "resources"

# Terms that are also ordinary words/letters. They count as technology only
# when the line already contains other technology terms (a skills list).
AMBIGUOUS = {
    "c", "r", "go", "spring", "express", "rest", "swift", "excel", "apache",
    "oracle", "unity", "transformers", "agile", "scrum", "kanban", "oop",
    "solid", "dart", "elixir", "spark", "flask", "keras", "redux", "helm",
    "jest", "vite", "looker", "trello", "sap", "linux", "git",
}


@lru_cache(maxsize=1)
def load_terms(path: str | None = None) -> tuple[str, ...]:
    p = Path(path) if path else RES / "tech_terms.txt"
    terms = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    # longest first so "Spring Boot" wins over "Spring"
    return tuple(sorted(set(terms), key=len, reverse=True))


def _term_pattern(term: str) -> str:
    esc = re.escape(term)
    # word boundaries that also work for C++, C#, .NET, Node.js
    return rf"(?<![\w.+#-]){esc}(?![\w+#]|\.\w)"


@lru_cache(maxsize=1)
def term_regex() -> re.Pattern:
    alts = "|".join(_term_pattern(t) for t in load_terms())
    return re.compile(alts, re.IGNORECASE)


def find_terms(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, surface) of technology terms, resolving ambiguity
    per line: ambiguous terms are kept only if the same line has at least
    two unambiguous terms."""
    out = []
    offset = 0
    for line in text.split("\n"):
        hits = [(m.start() + offset, m.end() + offset, m.group(0))
                for m in term_regex().finditer(line)]
        strong = [h for h in hits if h[2].lower() not in AMBIGUOUS]
        for h in hits:
            if h[2].lower() not in AMBIGUOUS or len(strong) >= 2:
                out.append(h)
        offset += len(line) + 1
    return out
