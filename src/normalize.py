"""
Skill normalization: surface form -> canonical skill id from skills_taxonomy.json.

Steps, first hit wins (the method is recorded for every result):
  1. exact      cleaned surface equals a name or alias (any language)
  2. cleaned    after removing versions and suffixes: "Python 3.10" -> python,
                "React.js" / "ReactJS" -> react, "Vue 3" -> vue, "Java 17" -> java
  3. fuzzy      typo-level difference, only for surfaces of 5+ characters:
                "Kubernets" -> kubernetes, "Postgress" -> postgresql
  4. embedding  (optional) multilingual sentence embedding, for phrases in RU/KZ
                that no alias covers: "разработка серверной части" -> backend_development
  5. unmapped   kept as "x:<cleaned surface>", so nothing is silently lost

    from src.normalize import Normalizer
    n = Normalizer()                       # n = Normalizer(use_embeddings=True)
    n.normalize("ReactJS")  -> {"id": "react", "name": "React", "method": "cleaned", "score": 1.0}
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "resources"

VERSION_RE = re.compile(r"(?:\s*v?\d+(?:\.\d+)*\+?|\s+\d+(?:\.\d+)*\s*(?:lts)?)$", re.IGNORECASE)
JS_SUFFIX_RE = re.compile(r"(?:\.js|js)$", re.IGNORECASE)
KZ_RU_SUFFIX_RE = re.compile(r"[-\s]?(?:мен|бен|пен|ды|ді|ты|ті|да|де|та|те|ның|нің|тың|тің|"
                             r"дың|дің|ом|ем|ой|а|е|у)$")


def clean(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("ё", "е").replace("’", "'").replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?<![\w])1c(?![a-z])", "1с", s)          # Latin "1C" -> Cyrillic "1С"
    s = re.sub(r"\s*:\s*", ": ", s)
    s = s.strip(" .,;:()[]{}\"'«»")
    return s


HOMOGLYPHS = str.maketrans("асеорхкміт", "aceopxkmit")
CEFR_RE = re.compile(r"\s*-\s*(?:a1|a2|b1|b2|c1|c2)\b.*$")      # hh.kz: "Английский — B1 — Средний"


def variants(s: str) -> list[str]:
    """Cleaned forms tried after the exact lookup."""
    out = []
    base = clean(s)
    base = CEFR_RE.sub("", base).strip() or base
    out.append(base)
    # Cyrillic look-alike letters in a Latin tag: "С#" typed with Cyrillic С
    if re.search(r"[a-z#+]", base) or len(base) <= 3:
        out.append(base.translate(HOMOGLYPHS))
    v = VERSION_RE.sub("", base).strip()
    out.append(v)
    if JS_SUFFIX_RE.search(v) and len(v) > 4 and v not in ("node.js", "next.js"):
        out.append(JS_SUFFIX_RE.sub("", v).strip(" ."))
        out.append(v.replace(" ", "") if " " in v else v)
    # Latin term with a Kazakh/Russian case ending glued on: "Python-мен", "Docker-ді"
    m = re.match(r"^([a-z0-9.+#/ ]+?)[-\s]?([а-яәғқңөұүһі]+)$", base)
    if m:
        out.append(m.group(1).strip())
    # hh.kz-style tags: "Atlassian Jira", "Apache Kafka", "CMS Wordpress", "Django Framework",
    # "MS PowerPoint", "Английский язык", "Знание MS Office"
    w = re.sub(r"^(?:знание|опыт работы с|опыт работы в|работа с|работа в|основы|atlassian|apache|cms|"
               r"microsoft|ms|mc|google|adobe|oracle|ос|os|orm|crm|cisco|autodesk)\s+", "", v)
    w = re.sub(r"\s+(?:framework|server|язык|тілі|программа|программы|система|системы|os|ос|orm|cms|ide)$", "", w)
    out.append(w)
    out.append(VERSION_RE.sub("", w).strip())
    out.append(re.sub(r"[\s\-_]", "", v))
    out.append(re.sub(r"(?<=\w)-(?=\w)", " ", v))          # "amazon-web-services"
    # model names with version and size: "qwen3-8b", "mistral-7b", "llama-3.1-70b", "gemma2-9b"
    out.append(re.sub(r"(?<=[a-z])[\s\-]?\d+(?:\.\d+)*(?:[\s\-]?\d+(?:\.\d+)?[bm])?(?:[\s\-](?:instruct|chat|it))?$",
                      "", w))
    out.append(re.sub(r"[\s\-]\d+(?:\.\d+)?[bm](?:[\s\-](?:instruct|chat|it))?$", "", w))
    return [x for x in dict.fromkeys(out) if x]


@lru_cache(maxsize=1)
def load_taxonomy(path: str | None = None) -> list[dict]:
    # ITR_TAXONOMY lets an experiment run with another taxonomy file (e.g. before/after)
    p = Path(path or os.environ.get("ITR_TAXONOMY") or RES / "skills_taxonomy.json")
    return json.loads(p.read_text(encoding="utf-8"))


class Normalizer:
    def __init__(self, taxonomy=None, use_embeddings=False, fuzzy_threshold=90,
                 embed_threshold=0.80, embed_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.tax = taxonomy or load_taxonomy()
        self.by_id = {e["id"]: e for e in self.tax}
        self.lookup = {}
        for e in self.tax:
            names = [e["name"], e["id"]] + [a for v in e["aliases"].values() for a in v]
            for n in names:
                k = clean(n)
                if k and k not in self.lookup:
                    self.lookup[k] = e["id"]
                k2 = re.sub(r"[\s\-_]", "", k)
                if k2 and k2 not in self.lookup:
                    self.lookup[k2] = e["id"]
        self.fuzzy_threshold = fuzzy_threshold
        self._fuzzy_keys = [k for k in self.lookup if len(k) >= 5]
        self.use_embeddings = use_embeddings
        self.embed_threshold = embed_threshold
        self._embed_model_name = embed_model
        self._emb = None

    # --------------------------------------------------------------- lookups

    def _fuzzy(self, s):
        from rapidfuzz import fuzz, process

        if len(s) < 5:
            return None
        best = process.extractOne(s, self._fuzzy_keys, scorer=fuzz.ratio)
        if best and best[1] >= self.fuzzy_threshold:
            return self.lookup[best[0]], best[1] / 100
        return None

    def _ensure_embeddings(self):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._embed_model_name)
            keys, ids = [], []
            for e in self.tax:
                for n in [e["name"]] + [a for v in e["aliases"].values() for a in v]:
                    keys.append(n)
                    ids.append(e["id"])
            vecs = model.encode(keys, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            self._emb = (model, vecs, ids)
        return self._emb

    def _embedding(self, s):
        model, vecs, ids = self._ensure_embeddings()
        q = model.encode([s], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = vecs @ q
        i = int(sims.argmax())
        if sims[i] >= self.embed_threshold:
            return ids[i], float(sims[i])
        return None

    # --------------------------------------------------------------- API

    def normalize(self, surface: str, label: str | None = None) -> dict:
        c = clean(surface)
        if not c:
            return {"id": None, "name": None, "method": "empty", "score": 0.0, "surface": surface}
        if c in self.lookup:
            return self._res(self.lookup[c], "exact", 1.0, surface)
        for v in variants(surface):
            if v in self.lookup:
                return self._res(self.lookup[v], "cleaned", 1.0, surface)
        f = self._fuzzy(c)
        if f:
            return self._res(f[0], "fuzzy", f[1], surface)
        # composite tags "C/C++", "HTML/CSS", "Git, GitHub": the first known part
        parts = [x for x in re.split(r"\s*[/,]\s*", c) if x]
        if len(parts) > 1:
            for part in parts:
                r = self.normalize(part, label)
                if not r["id"].startswith("x:"):
                    return {**r, "method": "part", "surface": surface}
        if self.use_embeddings and label in (None, "SKILL", "SOFT") and len(c.split()) >= 2:
            em = self._embedding(c)
            if em:
                return self._res(em[0], "embedding", em[1], surface)
        return {"id": f"x:{c}", "name": surface.strip(), "type": label, "method": "unmapped",
                "score": 0.0, "surface": surface}

    def _res(self, sid, method, score, surface):
        e = self.by_id[sid]
        return {"id": sid, "name": e["name"], "type": e["type"], "method": method,
                "score": round(float(score), 3), "surface": surface}

    def normalize_spans(self, text: str, spans: list[dict],
                        keep=("TECH", "SKILL", "SOFT", "LANG")) -> list[dict]:
        """Spans from NER/Snorkel -> unique normalized skills with all surfaces seen."""
        out = {}
        for s in spans:
            if s["label"] not in keep:
                continue
            surface = text[s["start"]:s["end"]]
            if not re.search(r"[^\W\d_]{2,}", surface):     # dates, numbers, punctuation
                continue
            r = self.normalize(surface, s["label"])
            if not r["id"]:
                continue
            # the model's LANG / SOFT spans are noisy (it learned "2021-03-04" as LANG from weak
            # labels): keep them only when they map to a known skill
            if s["label"] in ("LANG", "SOFT") and r["id"].startswith("x:"):
                continue
            cur = out.setdefault(r["id"], {**r, "surfaces": [], "conf": 0.0})
            cur["surfaces"].append(surface)
            cur["conf"] = max(cur["conf"], float(s.get("conf", 1.0)))
        return list(out.values())
