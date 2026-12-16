"""
Vacancy index: parse a vacancy collection ONCE and reuse it for every resume.

Without an index every resume check parses all vacancies again (requirements, experience, level)
and, with --semantic, embeds all of them again. With the index a resume check only processes the
resume itself and then does dictionary look-ups and vector products.

What the index holds (one gzip pickle):
  * per vacancy: id, title, meta (salary, area, experience field), parsed requirements, required
    years, level, and optionally its Sentence-BERT vector (--semantic) and model spans (--vacancy-spans)
  * an inverted index skill_id -> vacancies that ask for it (and for skills of the same family or
    that a skill implies), used to RETRIEVE candidates: a vacancy that shares no skill with the
    resume, directly or through relations, cannot get a skill score above 0 and is skipped.

    python -m src.vacancy_index build --vacancies data/hh/hh_it_test.parquet --output data/hh/index_it_test.pkl.gz
    python -m src.vacancy_index build --vacancies data/hh/hh_it_test.parquet --output ... --semantic
    python -m src.match --resume cv.pdf --index data/hh/index_it_test.pkl.gz --top 10
"""
from __future__ import annotations

import argparse
import gzip
import pickle
import time
from pathlib import Path

import pandas as pd

from . import experience as X
from .normalize import Normalizer, load_taxonomy
from .vacancy import parse_vacancy

META_COLS = ("experience", "salary_from", "salary_to", "currency", "gross", "area")
VERSION = 1


def build(df: pd.DataFrame, normalizer=None, vacancy_spans=None, embed=None, log=print) -> dict:
    n = normalizer or Normalizer()
    t = time.time()
    items = []
    for i, r in enumerate(df.itertuples(index=False)):
        vid, text = str(r.vacancy_id), r.text
        title = getattr(r, "name", None) or (text or "").strip().split("\n")[0][:150]
        meta = {"title": title, **{c: getattr(r, c) for c in META_COLS if hasattr(r, c)}}
        req = X.vacancy_years(text, meta.get("experience"))
        spans = (vacancy_spans or {}).get(vid)
        items.append({"vacancy_id": vid, "meta": meta, "reqs": parse_vacancy(text, n, spans), "req_years": req,
                      "level": X.vacancy_level(title, req), "text_len": len(text or "")})
        if log and (i + 1) % 5000 == 0:
            log(f"  {i + 1} vacancies, {time.time() - t:.0f}s")
    vectors = None
    if embed:
        vectors = embed(list(df.text))
    inverted = {}
    for j, it in enumerate(items):
        for q in it["reqs"]:
            for sid in (q.get("alternatives") or [q["id"]]):
                inverted.setdefault(sid, set()).add(j)
    if log:
        log(f"index: {len(items)} vacancies, {len(inverted)} distinct requirements, {time.time() - t:.1f}s"
            + (", with vectors" if vectors is not None else ""))
    return {"version": VERSION, "items": items, "inverted": inverted, "vectors": vectors,
            "taxonomy_size": len(load_taxonomy())}


def save(index, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path) -> dict:
    with gzip.open(path, "rb") as f:
        index = pickle.load(f)
    if index.get("version") != VERSION:
        raise SystemExit(f"{path}: built by another version of the code, rebuild it")
    if index.get("taxonomy_size") != len(load_taxonomy()):
        print(f"warning: {path} was built with another skills taxonomy ({index.get('taxonomy_size')} skills); "
              f"rebuild it for exact results")
    return index


def retrieve(index, candidate_ids, matcher) -> list[int]:
    """Vacancies that share at least one requirement with the candidate, directly, through a skill
    the candidate's skills imply, or through a skill of the same family."""
    cand = set(candidate_ids)
    keys = cand | set(matcher.implied(cand))
    fams = {matcher.tax.get(c, {}).get("family") for c in cand} - {None}
    if fams:
        keys |= {sid for sid, e in matcher.tax.items() if e.get("family") in fams}
    hit = set()
    for k in keys:
        hit |= index["inverted"].get(k, set())
    return sorted(hit)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--vacancies", required=True, help="parquet from src.hh_data (vacancy_id, name, text, ...)")
    b.add_argument("--output", required=True)
    b.add_argument("--vacancy-spans", default=None, help="model spans JSONL keyed by vacancy_id (optional)")
    b.add_argument("--semantic", action="store_true", help="also store Sentence-BERT vectors")
    b.add_argument("--sbert-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    a = p.parse_args()
    df = pd.read_parquet(a.vacancies) if a.vacancies.endswith(".parquet") else pd.read_csv(a.vacancies)
    spans = None
    if a.vacancy_spans:
        from .spans_io import spans_by_id
        spans = spans_by_id(a.vacancy_spans)
    embed = None
    if a.semantic:
        from .match import _embedder
        embed = _embedder(a.sbert_model)
    save(build(df, vacancy_spans=spans, embed=embed), a.output)
    print(f"-> {a.output}")


if __name__ == "__main__":
    main()
