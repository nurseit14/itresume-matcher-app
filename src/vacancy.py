"""
Vacancy requirements: which skills a vacancy asks for, and which of them are
mandatory.

Skills are found with the taxonomy dictionary (fast, deterministic) and can be
merged with NER spans when a model is available. Each skill gets a requirement
level from the section it appears in and from cues on its own line:

  required   "Requirements", "Must have", "Требования", "Обязательно", "Талаптар", "Міндетті"
  preferred  "Nice to have", "Will be a plus", "Будет плюсом", "Желательно", "Артықшылық"
  duties     "Responsibilities", "Обязанности", "Міндеттері" (what the person will do)
  other      company description, benefits, no cue

A cue on the line itself wins over the section ("Docker is a plus" inside
Requirements -> preferred). A vacancy without any section cue is treated as
all-required, which is what such short postings usually mean.

    from src.vacancy import parse_vacancy
    reqs = parse_vacancy(text)   # [{"id","name","level","weight","surface","line"}]
"""
from __future__ import annotations

import re
from pathlib import Path
from functools import lru_cache

from .normalize import Normalizer, clean, load_taxonomy
from .terms import AMBIGUOUS

# taxonomy aliases that are ordinary words in other contexts ("PDF, Word, CSV files",
# "role-based access"): counted only next to two unambiguous skills, like AMBIGUOUS
# AMBIGUOUS (src.terms) was made for NER labeling functions and is broad. For extraction only true
# homonyms stay ambiguous: "Linux", "Scrum", "Agile", "Git" in an IT text are the skill (found on
# SkillSpan dev: "experience in Scrum" was lost).
EXTRACTION_AMBIGUOUS = AMBIGUOUS - {"linux", "scrum", "kanban", "agile", "git", "oop", "keras", "jest", "trello",
                                    "looker", "redux", "vite", "sap", "helm", "elixir", "flask", "oracle"}
TAXONOMY_AMBIGUOUS = {"word", "access", "outlook", "teams", "office", "project", "windows", "data"}
# generic words added from hh.kz tags ("Аналитика", "Планирование", "Обучение"): src.taxonomy_hh_tags
_CTX = Path(__file__).resolve().parent.parent / "resources" / "context_only_aliases.txt"
CONTEXT_ONLY = ({ln.strip() for ln in _CTX.read_text(encoding="utf-8").splitlines() if ln.strip()}
                if _CTX.exists() else set())

# Unknown technical terms: Latin ALLCAPS acronyms ("SCADA", "OPC UA") or CamelCase names
# ("ClickUp") that the taxonomy does not know. Used so that a requirement outside the taxonomy
# does not silently vanish from the score. Common non-skill acronyms are excluded.
UNKNOWN_TERM_RE = re.compile(r"(?<![\w.+#/-])(?:[A-Z][A-Z0-9]{1,9}(?:[ -][A-Z]{2,5})?|[A-Z]?[a-z]+[A-Z][A-Za-z0-9]+)"
                             r"(?![\w+#/-])")
NOT_SKILL_ACRONYMS = {
    "IT", "HR", "CEO", "CTO", "CIO", "CFO", "COO", "CPO", "KPI", "OKR", "MBA", "BSC", "MSC", "PHD", "GPA",
    "IELTS", "TOEFL", "PDF", "CSV", "DOC", "DOCX", "XLS", "XLSX", "PPT", "USA", "UK", "EU", "KZ", "RK", "RF", "ID",
    "OK", "AM", "PM", "PC", "TV", "NDA", "SLA", "FAQ", "B2B", "B2C", "B2G", "CV", "LLC", "LTD", "TOO", "IP", "IEEE",
    "FAO", "GMT", "UTC", "ASAP", "TBD", "NB", "ETC", "QA", "AI", "ML", "UI", "UX", "IOS", "MVP", "ERP", "SAAS",
    "LinkedIn", "WhatsApp", "YouTube", "TikTok", "iPhone", "MacBook", "PayPal", "PowerPoint", "JavaScript",
    "TypeScript", "GitHub", "GitLab", "DevOps", "FinTech", "EdTech", "HealthTech", "PropTech", "MacOS", "iPad",
    "A1", "A2", "B1", "B2", "C1", "C2", "MS", "L1", "L2", "L3", "HP", "IBM", "USD", "KZT", "RUB", "EUR", "OS", "DB",
    "OC", "CI", "IOT", "PlayStation", "VK", "TOP", "NEW", "SMS", "ОК",
}

LEVEL_WEIGHT = {"required": 2.0, "preferred": 1.0, "duties": 1.0, "other": 1.0}
UNKNOWN_WEIGHT = 0.5          # heuristic terms outside the taxonomy count half

# Kazakh: "міндетті" = mandatory, "міндеттері" = duties. Duties is checked first.
SECTION_CUES = [
    ("preferred", r"nice to have|good to have|would be a plus|will be a plus|is a plus|bonus points|"
                  r"preferred|desirable|optional|plus if|advantage|будет плюсом|плюсом будет|желательно|"
                  r"приветствуется|преимуществ\w*|дополнительн\w* требован\w*|артықшылық|қосымша талап|"
                  r"болса жақсы|құптала\w*"),
    ("duties", r"responsibilit\w*|what you will do|what you'll do|your role|duties|you will:|обязанност\w*|"
               r"задачи|чем предстоит заниматься|что нужно делать|міндеттері|атқаратын жұмыс|"
               r"будет заниматься|будете заниматься|необходимо будет заниматься|предстоит делать|что предстоит|"
               r"будет входить|в ваши обязанности|функционал|what you.ll be doing"),
    ("required", r"requirement\w*|required|must have|must-have|qualifications|what you need|you have|"
                 r"we expect|требовани\w*|требуем\w*|требуетс\w*|обязательно|необходим\w*|ожидаем|талаптар\w*|міндетті|қажет|"
                 r"hard skills|tech stack|technical skills|skills|who you are|about you|what we.re looking for|"
                 r"стек|технологи\w* важн|что важно|для нас важно|нам важно|ключевые навыки|навыки|"
                 r"мы ждем|мы ждём|ждем от|ждём от|кого мы ищем|кого ищем|ваш опыт|ваши навыки|что нужно знать|"
                 r"от вас|от тебя|наши ожидания|профиль кандидата|дағдылар"),
    ("other", r"about (?:us|the company)|we offer|benefits|perks|условия|мы предлагаем|о компании|"
              r"мы гарантируем|что мы даем|что мы даём|график работы|от нас|что вас ждет|что вас ждёт|что тебя ждет|"
              r"что тебя ждёт|почему мы|why join|what we offer|біз ұсынамыз|компания туралы|жағдайлар"),
]
SECTION_RES = [(lvl, re.compile(rf"^\s*[#*•\-]*\s*(?:{pat})", re.IGNORECASE)) for lvl, pat in SECTION_CUES]
SECTION_ANY = [(lvl, re.compile(rf"(?<!\w)(?:{pat})", re.IGNORECASE)) for lvl, pat in SECTION_CUES]
BULLET = re.compile(r"^\s*(?:[•·*\-–—▪●◦]|\d+[.)])\s*")


def _header_level(seg: str):
    """Section a line opens, or None. A header is a line ending with ':' ("Профессиональные
    требования:") or a short line of up to four words ("Будет плюсом"); there the cue may
    stand anywhere. A bullet item ("- Желательно знание C#") is never a header: its cue
    applies to that line only. Longer plain lines keep the old rule (cue at line start)."""
    s = seg.strip()
    if not s:
        return None
    if s.endswith(":") or (not BULLET.match(s) and len(s.split()) <= 4 and len(s) <= 50):
        body = BULLET.sub("", s)
        for lvl, rx in SECTION_ANY:
            if rx.search(body):
                return lvl
        return None
    if BULLET.match(s):
        return None
    for lvl, rx in SECTION_RES:
        if rx.search(s):
            return lvl
    return None


INLINE_PREFERRED = re.compile(SECTION_CUES[0][1], re.IGNORECASE)
INLINE_REQUIRED = re.compile(r"\bmust\b|\brequired\b|\bstrong (?:knowledge|experience)\b|обязательн\w*|"
                             r"уверенн\w* знани\w*|міндетті", re.IGNORECASE)


def _stemmable(k: str) -> bool:
    last = k.split()[-1] if k.split() else ""
    return bool(re.fullmatch(r"[а-яәғқңөұүһі]{6,}", last))


# Dictionary-form endings cut from the last word of an alias, and the endings allowed after the stem.
# Cutting a fixed two letters matched "тенде" + "нции" ("Тендеры" in "тенденции"); now only a real
# ending is cut ("тендер|ы") and only a real Russian / Kazakh ending may follow ("тендер|ов").
_CUT = ("ых", "их", "ые", "ие", "ая", "яя", "ое", "ее", "ой", "ий", "ый", "ия", "ья", "ье", "ов", "ев", "ей",
        "ом", "ем", "ы", "а", "я", "о", "е", "и", "у", "ю", "ь", "й")
_INFLECT = ("иями", "ями", "ами", "ыми", "ими", "ого", "его", "ому", "ему", "ием", "иям", "иях", "ией", "ость",
            "ой", "ей", "ом", "ем", "ам", "ям", "ах", "ях", "ов", "ев", "ых", "их", "ым", "им", "ую", "юю", "ая",
            "яя", "ое", "ее", "ые", "ие", "ия", "ии", "ию", "ья", "ье", "ьи", "ью", "ью",
            "ы", "а", "я", "о", "е", "и", "у", "ю", "ь", "й",
            # Kazakh case endings: "бағдарламалауды", "тестілеумен"
            "ның", "нің", "дың", "дің", "тың", "тің", "мен", "бен", "пен", "ды", "ді", "ты", "ті", "да", "де",
            "та", "те", "ға", "ге", "қа", "ке", "ны", "ні")
# adjectives made from the noun: "микросервис|ной архитектуры", "тендер|ной документации"
_DERIV = ("ный", "ная", "ное", "ной", "ных", "ные", "ным", "ными", "ному", "ского", "ский", "ская", "ские", "ских",
          "ском", "ской")
_INFLECT = tuple(dict.fromkeys(_INFLECT + _CUT + _DERIV))
_INFLECT_SET = set(_INFLECT) | {""}


def _stem(k: str) -> str:
    """Alias without the dictionary ending of its last word: "тендеры" -> "тендер",
    "базы данных" -> "базы данн", "планирование" -> "планирован"."""
    last = k.split()[-1]
    for e in _CUT:
        if last.endswith(e) and len(last) - len(e) >= 4:
            return k[:-len(e)]
    return k


@lru_cache(maxsize=4)
def _alias_regex(tax_key: int = 0):
    tax = load_taxonomy()
    alias_to_id, ambiguous = {}, set()
    for e in tax:
        for a in [e["name"]] + [x for v in e["aliases"].values() for x in v]:
            k = clean(a)
            if len(k) < 2 and k not in ("c", "r"):
                continue
            alias_to_id.setdefault(k, e["id"])
            # short plain words (c, r, go) are ambiguous; "c#", "f#", "1с" are not
            if (k in EXTRACTION_AMBIGUOUS or k in TAXONOMY_AMBIGUOUS or k in CONTEXT_ONLY
                    or (len(k) <= 2 and k.isalpha())):
                ambiguous.add(k)
    # All aliases go into ONE prefix tree, turned into a regex: shared beginnings ("1с: ...",
    # "microsoft ...") are tried once instead of ~3000 separate alternatives at every position
    # (the flat alternation made parsing 1068 vacancies take 109 s).
    #   * "1С" may be typed with Latin C; "1С:Предприятие" with or without spaces; "amazon web services"
    #     also as "amazon-web-services"
    #   * Cyrillic words inflect ("микросервисы" -> "микросервисов"): a stemmable alias (its LAST word is
    #     long enough to lose two letters) matches its stem plus a short ending
    END_FULL = r"(?![\w+#]|\.\w)"
    END_STEM = r"(?:" + "|".join(sorted(set(_INFLECT), key=len, reverse=True)) + r")?(?![\w+#])"

    def units(k):
        out, i = [], 0
        while i < len(k):
            if k[i:i + 2] == "1с":
                out.append("1[cс]"); i += 2
            elif k[i:i + 2] == ": ":
                out.append(r"\s*:\s*"); i += 2
            elif k[i] == " ":
                out.append(r"[\s\-]"); i += 1
            else:
                out.append(re.escape(k[i])); i += 1
        return out

    trie = {}
    for k in alias_to_id:
        for word, end in ((_stem(k), END_STEM),) if _stemmable(k) else ((k, END_FULL),):
            node = trie
            for u in units(word):
                node = node.setdefault(u, {})
            node.setdefault("", set()).add(end)

    def build(node):
        alts = [u + build(child) for u, child in sorted(node.items()) if u != ""]
        alts += sorted(node.get("", ()), key=lambda e: e != END_STEM)    # longer matches are tried first
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    pat = r"(?<![\w.+#-])" + build(trie)
    return re.compile(pat, re.IGNORECASE), alias_to_id, ambiguous


def _dehyphen(k):
    return re.sub(r"(?<=\w)-(?=\w)", " ", k)


def _stem_lookup(k, alias_to_id, with_alias=False):
    for a, sid in alias_to_id.items():
        if _stemmable(a):
            st = _stem(a)
            if k.startswith(st) and k[len(st):] in _INFLECT_SET:
                return (sid, a) if with_alias else sid
    return (None, None) if with_alias else None


def _resolve(k, alias_to_id):
    """surface key -> (skill id, the alias it matched): exact, without hyphens, or a Cyrillic stem
    ("аналитики" -> "аналитика"), so ambiguity is judged on the alias and not on the inflected form."""
    if k in alias_to_id:
        return alias_to_id[k], k
    d = _dehyphen(k)
    if d in alias_to_id:
        return alias_to_id[d], d
    return _stem_lookup(k, alias_to_id, with_alias=True)


def find_skills(text: str) -> list[dict]:
    """Dictionary skill mentions: [{"id","start","end","surface"}]. Ambiguous
    aliases (go, r, c, rest, spring, excel...) count only on a line that also has
    two unambiguous skills."""
    rx, alias_to_id, ambiguous = _alias_regex()
    out, offset = [], 0
    for line in (text or "").split("\n"):
        hits = []
        for m in rx.finditer(line):
            sid, alias = _resolve(clean(m.group(0)), alias_to_id)
            hits.append((m.start(), m.end(), m.group(0), sid, alias))
        strong = [h for h in hits if h[3] and h[4] not in ambiguous]
        for s, e, surf, sid, alias in hits:
            if alias in ambiguous and len(strong) < 2:
                continue
            if sid:
                out.append({"id": sid, "start": offset + s, "end": offset + e, "surface": surf})
        offset += len(line) + 1
    return out + _across_line_breaks(text or "", rx, alias_to_id, ambiguous)


def _across_line_breaks(text, rx, alias_to_id, ambiguous):
    """Phrases that a PDF broke over two lines ("Big\nData Technologies", "Database\nManagement
    Systems"): match on each pair of neighbouring lines joined by a space and keep only the hits
    that cross the join. Ambiguous aliases are not taken this way."""
    lines = text.split("\n")
    w = _max_alias_len(len(alias_to_id))      # a phrase that crosses the break fits in this window
    out, offset = [], 0
    for a, b in zip(lines, lines[1:]):
        if a.strip() and b.strip():
            tail, head = a[-w:], b[:w]          # only the join, not both lines again (was 65% of the time)
            joined = tail + " " + head
            cut, base = len(tail), offset + len(a) - len(tail)
            for m in rx.finditer(joined):
                if m.start() < cut < m.end() - 1:
                    k = clean(m.group(0))
                    sid = alias_to_id.get(k) or alias_to_id.get(_dehyphen(k)) or _stem_lookup(k, alias_to_id)
                    if sid and k not in ambiguous:
                        start = base + m.start()
                        end = offset + len(a) + 1 + (m.end() - cut - 1)
                        out.append({"id": sid, "start": start, "end": end, "surface": text[start:end]})
        offset += len(a) + 1
    return out


@lru_cache(maxsize=4)
def _max_alias_len(_key=0):
    _, alias_to_id, _ = _alias_regex()
    return min(64, max((len(k) for k in alias_to_id), default=32)) + 4


def find_unknown_terms(text: str, known_spans=()) -> list[dict]:
    """Acronym / CamelCase terms not covered by the taxonomy: [{"id": "x:<term>", ...}]."""
    from .normalize import Normalizer

    n = _normalizer()
    out, offset = [], 0
    for m in UNKNOWN_TERM_RE.finditer(text or ""):
        term = m.group(0)
        if term.upper() in NOT_SKILL_ACRONYMS or term in NOT_SKILL_ACRONYMS:
            continue
        if any(a <= m.start() < b for a, b in known_spans):
            continue
        r = n.normalize(term)
        if not r["id"].startswith("x:"):
            continue
        out.append({"id": r["id"], "start": m.start(), "end": m.end(), "surface": term})
    return out


@lru_cache(maxsize=1)
def _normalizer():
    return Normalizer()


def _segments(text: str):
    """Split into lines; long one-line postings are also split at sentence ends,
    so that cues like 'is a plus' stay with their sentence."""
    pos = 0
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.;!?])\s+|\s+(?=[•·])", line) if len(line) > 200 else [line]
        p0 = pos
        for part in parts:
            i = text.find(part, p0) if part else p0
            yield i, part
            p0 = i + len(part)
        pos += len(line) + 1


ALT_WORD = re.compile(r"^\s*(?:,\s*)?(?:или|либо|or|немесе|не болмаса)\s*$", re.IGNORECASE)
ALT_SLASH = re.compile(r"^\s*/\s*$")


def _alternatives(text, mentions, tax) -> dict:
    """Skills written as alternatives: "AWS / Azure / GCP", "Django или FastAPI", "Jenkins or GitLab CI".
    "или/or/немесе" always links two neighbouring skills; "/" links them only when both belong to the
    same family ("Python/Django" is a stack, not a choice). Returns {skill_id: group key}."""
    ms = sorted({(m["start"], m["end"], m["id"]) for m in mentions})
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for (s1, e1, a), (s2, e2, b) in zip(ms, ms[1:]):
        if a == b:
            continue
        gap = text[e1:s2]
        fam_a, fam_b = tax.get(a, {}).get("family"), tax.get(b, {}).get("family")
        if ALT_WORD.match(gap) or (ALT_SLASH.match(gap) and fam_a and fam_a == fam_b):
            parent[find(a)] = find(b)
    groups = {}
    for x in parent:
        groups.setdefault(find(x), set()).add(x)
    for root in list(groups):
        groups[root].add(root)
    return {x: "alt:" + "|".join(sorted(g)) for g in groups.values() for x in g}


def parse_vacancy(text: str, normalizer: Normalizer | None = None,
                  ner_spans: list[dict] | None = None, unknown_terms: bool = True) -> list[dict]:
    text = text or ""
    segs = list(_segments(text))
    heads = [_header_level(seg) for _, seg in segs]
    any_cue = any(heads)
    section = "required" if not any_cue else "other"
    seg_level = []
    first = next((i for i, (_, sg) in enumerate(segs) if sg.strip()), None)
    for i, (start, seg) in enumerate(segs):
        if i == first and any_cue and len(seg) <= 120 and not heads[i]:
            # the title ("Middle Node.js Developer"): its skills are the core requirement
            seg_level.append((start, start + len(seg), "required", seg))
            continue
        if heads[i]:
            section = heads[i]
        lvl = section
        if INLINE_PREFERRED.search(seg):
            lvl = "preferred"
        elif INLINE_REQUIRED.search(seg) and lvl in ("other", "duties"):
            lvl = "required"
        seg_level.append((start, start + len(seg), lvl, seg))

    mentions = find_skills(text)
    if ner_spans:
        from .match import ner_filter
        ner_spans = ner_filter(text, ner_spans)
        n = normalizer or Normalizer()
        for s in ner_spans:
            if s["label"] in ("TECH", "SKILL") and re.search(r"[^\W\d_]{2,}", text[s["start"]:s["end"]]):
                r = n.normalize(text[s["start"]:s["end"]], s["label"])
                # only model spans that map to the taxonomy: on hh.kz vacancies the model's unknown spans were
                # mostly fragments and names ("VPS on", "Order", "Jet Finance", "IT") and each one lowered the
                # skill score as a fake requirement. Unknown requirements come from acronyms (SCADA) only.
                if r["id"] and not r["id"].startswith("x:"):
                    mentions.append({"id": r["id"], "start": s["start"], "end": s["end"],
                                     "surface": text[s["start"]:s["end"]]})
    if unknown_terms:
        known = [(m["start"], m["end"]) for m in mentions]
        for u in find_unknown_terms(text, known):
            lvl = next((l_ for a, b, l_, _ in seg_level if a <= u["start"] < max(b, a + 1)), "other")
            if lvl in ("required", "preferred"):     # company names etc. live in "other"
                mentions.append({**u, "unknown": True})
    tax = {e["id"]: e for e in load_taxonomy()}
    alt_of = _alternatives(text, mentions, tax)
    order = {"required": 0, "preferred": 1, "duties": 2, "other": 3}
    best = {}
    for m in mentions:
        lvl, line = "other", ""
        for a, b, l_, seg in seg_level:
            if a <= m["start"] < max(b, a + 1):
                lvl, line = l_, seg
                break
        prev = best.get(m["id"])
        if prev is None or order[lvl] < order[prev["level"]]:
            best[m["id"]] = {"id": m["id"], "name": tax.get(m["id"], {}).get("name", m["surface"]),
                             "level": lvl, "weight": LEVEL_WEIGHT[lvl] * (UNKNOWN_WEIGHT if m.get("unknown") else 1.0),
                             "surface": m["surface"], "line": line.strip()[:160],
                             "unknown": bool(m.get("unknown")), "alt": alt_of.get(m["id"])}
    return sorted(best.values(), key=lambda r: (order[r["level"]], r["name"]))
