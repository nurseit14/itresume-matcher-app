"""
Match one resume against one or more vacancies and print the inter-module JSON.

    python -m src.match --resume cv_anon.csv --vacancies vacancies.csv --output match.jsonl
    python -m src.match --resume-text "Python, Django, PostgreSQL ..." --vacancy-text "Requirements: ..."
    python -m src.match --resume my_cv.pdf --vacancies data/hh/hh_it_test.parquet --top 10

Resume skills come from the dictionary (and from NER spans if --resume-spans is
given, e.g. the output of src.train_ner predict or src.snorkel_ner). Vacancy
requirements come from src.vacancy.parse_vacancy.

Output, one line per (resume, vacancy): the contract shared with the salary (2)
and RAG (3) modules: candidate_skills, missing_skills, match_score,
meets_mandatory, status ("priority" / "on_review"; never an automatic rejection),
plus "explanation" with how every requirement was matched.
"""
from __future__ import annotations

import argparse
import re
import json
from pathlib import Path

import pandas as pd

from . import experience as X
from .matching import Matcher, load_idf, to_contract

MIN_HARD_REQ = 3
from .score import DEFAULT_WEIGHTS, combine, rescale_sem
from .normalize import RES, Normalizer
from .spans_io import read_jsonl
from .vacancy import find_skills, parse_vacancy


# model spans that are not skills although the model tagged them on real resumes (December 2026):
# contacts, social networks, file formats
NER_NOT_SKILL = re.compile(r"@|https?://|www\.|\.(?:com|kz|ru|org|io|dev|me)\b|github\.com|linkedin|gmail|telegram|"
                           r"whatsapp|instagram|^(?:pdf|word|csv|docx?|xlsx?|pptx?|txt|png|jpe?g)$", re.IGNORECASE)


def ner_filter(text, spans):
    """Drop model spans that are contacts, links, social networks or file formats, and ambiguous words
    (Word, Access, Excel...) unless the dictionary also found them in the same place."""
    from .vacancy import EXTRACTION_AMBIGUOUS, TAXONOMY_AMBIGUOUS
    from .normalize import clean

    dict_spans = [(m["start"], m["end"]) for m in find_skills(text)]
    out = []
    for sp in spans:
        surf = text[sp["start"]:sp["end"]].strip()
        if NER_NOT_SKILL.search(surf):
            continue
        k = clean(surf)
        if (k in EXTRACTION_AMBIGUOUS or k in TAXONOMY_AMBIGUOUS) and not any(
                a < sp["end"] and sp["start"] < b for a, b in dict_spans):
            continue
        out.append(sp)
    return out


def candidate_skills(text, normalizer, spans=None):
    found = {}
    for m in find_skills(text):
        r = normalizer.normalize(m["surface"])
        if r["id"]:
            found.setdefault(r["id"], {**r, "surfaces": [], "conf": 1.0})["surfaces"].append(m["surface"])
    from .vacancy import find_unknown_terms
    known = [(m["start"], m["end"]) for m in find_skills(text)]
    # unknown terms only on lines that list at least two known skills ("Python, Neo4j, PyPDF"),
    # so project titles and venues ("AUTO-HR", "IEEE DG") do not become skills
    line_of = lambda pos: text.count("\n", 0, pos)  # noqa: E731
    known_per_line = {}
    for a, _ in known:
        known_per_line[line_of(a)] = known_per_line.get(line_of(a), 0) + 1
    for u in find_unknown_terms(text, known):          # e.g. SCADA in both resume and vacancy
        if known_per_line.get(line_of(u["start"]), 0) < 2:
            continue
        found.setdefault(u["id"], {"id": u["id"], "name": u["surface"], "type": None, "method": "unknown_term",
                                   "score": 0.0, "surface": u["surface"], "surfaces": [u["surface"]], "conf": 0.5})
    for v in found.values():
        v.setdefault("source", "unknown_term" if v.get("method") == "unknown_term" else "dictionary")
    if spans:
        for r in normalizer.normalize_spans(text, ner_filter(text, spans)):
            if r["id"] not in found:
                found[r["id"]] = {**r, "source": "model"}
            else:
                found[r["id"]]["source"] += "+model"
    return list(found.values())


def _embedder(model_name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def enc(texts):
        out = []
        for t in texts:
            words = (t or "").split()
            parts = [" ".join(words[j:j + 150]) for j in range(0, max(len(words), 1), 150)][:8]
            v = model.encode(parts, normalize_embeddings=True, show_progress_bar=False).mean(0)
            out.append(v / (float((v ** 2).sum()) ** 0.5 + 1e-9))
        return out
    return enc


def ner_spans(model_dir, texts):
    """Run a trained NER model (src.train_ner) on a few texts locally: [[spans], ...]."""
    from .train_ner import load, predict_docs

    model, tok, id2tag, device = load(model_dir)
    docs = [{"doc_id": str(i), "text": t} for i, t in enumerate(texts)]
    return [d["spans"] for d in predict_docs(model, tok, docs, id2tag, device=device)]


def run(resumes, vacancies, normalizer, matcher, spans_by_id=None, vacancy_meta=None, weights=None,
        embed=None, today=None, vacancy_spans=None, index=None, stats=None):
    """vacancy_meta: {vacancy_id: {"title":..., "experience": hh field}} (optional).
    index: a prebuilt src.vacancy_index (then `vacancies` is ignored): vacancies are not parsed again,
    and only those sharing a skill with the resume (directly or through relations) are scored."""
    vacancy_meta = vacancy_meta or {}
    vinfo, vemb = {}, {}
    if index is not None:
        items = index["items"]
        vinfo = {it["vacancy_id"]: it for it in items}
        if embed and index.get("vectors") is not None:
            vemb = {it["vacancy_id"]: v for it, v in zip(items, index["vectors"])}
        elif embed:
            raise SystemExit("this index has no vectors: rebuild it with --semantic, or run without --semantic")
        vacancies = []
    for vid, vtext in vacancies:
        meta = vacancy_meta.get(vid, {})
        title = meta.get("title") or (vtext or "").strip().split("\n")[0][:150]
        req = X.vacancy_years(vtext, meta.get("experience"))
        from .spans_io import text_key
        vsp = (vacancy_spans or {}).get(vid) or (vacancy_spans or {}).get(text_key(vtext))
        vinfo[vid] = {"reqs": parse_vacancy(vtext, normalizer, vsp), "req_years": req,
                      "level": X.vacancy_level(title, req)}
    if embed and vacancies:
        vemb = dict(zip([v for v, _ in vacancies], embed([t for _, t in vacancies])))
    out = []
    for rid, rtext in resumes:
        cands = candidate_skills(rtext, normalizer, (spans_by_id or {}).get(str(rid)))
        ids = [c["id"] for c in cands]
        yrs = X.resume_years(rtext, today)
        lvl = X.resume_level(rtext, yrs["years"])
        remb = embed([rtext])[0] if embed else None
        if index is not None:
            from .vacancy_index import retrieve
            pool = [index["items"][j]["vacancy_id"] for j in retrieve(index, ids, matcher)]
            if stats is not None:
                stats["retrieved"], stats["total"] = len(pool), len(index["items"])
        else:
            pool = [vid for vid, _ in vacancies]
        for vid in pool:
            vi = vinfo[vid]
            m = matcher.match(ids, vi["reqs"])
            comp = {
                "skill": m["score_raw"],
                "sem": rescale_sem(float(remb @ vemb[vid])) if embed else None,
                "exp": X.s_exp(yrs["years"], vi["req_years"]),
                "level": X.s_level(lvl["level"], vi["level"]["level"]),
            }
            M = combine(comp, weights, m["meets_mandatory"], threshold=matcher.threshold)
            rec = to_contract(cands, m, vacancy_id=vid, candidate_id=rid)
            rec["skill_score"] = rec["match_score"]
            rec["match_score"] = M["M"]              # the combined score M is what modules 2/3 receive
            rec["status"] = M["status"]
            rec["components"] = M["components"]
            rec["weights_used"] = M["weights_used"]
            # ranking vacancies for one resume: a vacancy where we recognised fewer than 3 hard
            # requirements says too little to be trusted at the top ("1 of 1 matched")
            rec["rank_score"] = round(M["M"] * min(1.0, m["n_hard_requirements"] / MIN_HARD_REQ), 4)
            rec["n_hard_requirements"] = m["n_hard_requirements"]
            rec["candidate_experience"] = {"years": yrs["years"], "method": yrs["method"], "level": lvl["level"]}
            rec["vacancy_experience"] = {**vi["req_years"], "level": vi["level"]["level"]}
            rec["requirements"] = vi["reqs"]
            rec["explanation"] = m["explanation"]
            out.append(rec)
    return out


def _missing_str(m):
    return (m["name"] + (" (обязательный)" if m["required"] else "")
            + (f" ~частично: {m['partial_via']}" if m.get("partial_via") else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", help="CSV with doc_id,text")
    p.add_argument("--resume-text")
    p.add_argument("--resume-spans", help="NER spans JSONL for the resumes (optional)")
    p.add_argument("--ner-model", help="trained NER model folder: run it on the resume(s) here")
    p.add_argument("--vacancy-spans", help="NER spans JSONL for the vacancies, keyed by vacancy_id or md5(text)")
    p.add_argument("--vacancies", help="CSV with vacancy_id,text")
    p.add_argument("--index", help="prebuilt vacancy index (src.vacancy_index build): no re-parsing, fast")
    p.add_argument("--vacancy-text")
    p.add_argument("--idf", default=str(RES / "skill_idf_hh.json"),
                   help="skill idf JSON (default: idf over hh.kz IT vacancies, train period); 'none' to disable")
    p.add_argument("--threshold", type=float, default=0.6)
    p.add_argument("--embeddings", action="store_true", help="embedding fallback in normalization")
    p.add_argument("--output", default=None)
    p.add_argument("--top", type=int, default=None, help="print only the N best vacancies per resume")
    p.add_argument("--split-columns", action="store_true", help="two-column PDF layout (e.g. Canva)")
    p.add_argument("--semantic", action="store_true",
                   help="add S_sem (needs sentence-transformers; ~1-2 min for 1000 vacancies on CPU)")
    p.add_argument("--sbert-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--json", action="store_true", help="print one JSON line per vacancy instead of text")
    p.add_argument("--html", default=None, help="also write a readable HTML report to this file")
    p.add_argument("--weights", default=None,
                   help="alpha,beta,gamma,delta for skill,sem,exp,level (default 0.5,0.2,0.2,0.1)")
    a = p.parse_args()

    if a.resume and Path(a.resume).suffix.lower() in (".pdf", ".docx", ".txt"):
        from .pdf_to_csv import read_any
        text, status = read_any(Path(a.resume), split_columns=a.split_columns)
        if not text.strip():
            raise SystemExit(f"could not read {a.resume}: {status}")
        resumes = [(Path(a.resume).stem, text)]
    elif a.resume:
        df = pd.read_csv(a.resume)
        resumes = list(zip(df["doc_id"].astype(str), df["text"]))
    elif a.resume_text:
        resumes = [("resume_0", a.resume_text)]
    else:
        raise SystemExit("give --resume or --resume-text")
    titles, meta = {}, {}
    index = None
    if a.index:
        from .vacancy_index import load as load_index
        index = load_index(a.index)
        meta = {it["vacancy_id"]: it["meta"] for it in index["items"]}
        titles = {k: v.get("title") for k, v in meta.items()}
        vacancies = []
    elif a.vacancies:
        dv = pd.read_parquet(a.vacancies) if a.vacancies.endswith(".parquet") else pd.read_csv(a.vacancies)
        vacancies = list(zip(dv["vacancy_id"].astype(str), dv["text"]))
        if "name" in dv:
            titles = dict(zip(dv["vacancy_id"].astype(str), dv["name"]))
        extra = [c for c in ("experience", "salary_from", "salary_to", "currency", "gross", "area") if c in dv]
        for i, vid in enumerate(dv["vacancy_id"].astype(str)):
            meta[vid] = {"title": titles.get(vid), **{c: dv[c].iloc[i] for c in extra}}
    elif a.vacancy_text:
        vacancies = [("vacancy_0", a.vacancy_text)]
    else:
        raise SystemExit("give --vacancies or --vacancy-text")
    spans = {str(d["doc_id"]): d["spans"] for d in read_jsonl(a.resume_spans)} if a.resume_spans else None
    if a.ner_model:
        spans = dict(zip([rid for rid, _ in resumes], ner_spans(a.ner_model, [t for _, t in resumes])))
    vspans = None
    if a.vacancy_spans:
        from .spans_io import spans_by_id
        vspans = spans_by_id(a.vacancy_spans)
    use_idf = a.idf and a.idf != "none" and Path(a.idf).exists()
    matcher = Matcher(threshold=a.threshold, idf=load_idf(a.idf) if use_idf else None)
    weights = DEFAULT_WEIGHTS
    if a.weights:
        weights = dict(zip(("skill", "sem", "exp", "level"), map(float, a.weights.split(","))))
    embed = _embedder(a.sbert_model) if a.semantic else None
    stats = {}
    res = run(resumes, vacancies, Normalizer(use_embeddings=a.embeddings), matcher, spans,
              vacancy_meta=meta, weights=weights, embed=embed, vacancy_spans=vspans, index=index, stats=stats)
    n_vac = len(index["items"]) if index else len(vacancies)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(res)} matches -> {a.output}")
    else:
        from .report import render_html, render_text

        res = sorted(res, key=lambda r: (r["candidate_id"], -r["rank_score"]))
        top = a.top or (10 if n_vac > 10 else n_vac)
        if stats.get("retrieved") is not None:
            print(f"индекс: {stats['retrieved']} из {stats['total']} вакансий имеют общие навыки с резюме и оценены")
        html_parts = []
        for rid, _ in resumes:
            recs = [r for r in res if r["candidate_id"] == rid][:top]
            if a.json:
                for r in recs:
                    short = {k: r[k] for k in ("vacancy_id", "match_score", "rank_score", "meets_mandatory",
                                               "status", "components")}
                    short["title"] = titles.get(r["vacancy_id"])
                    short["missing"] = [_missing_str(m) for m in r["missing_skills"]]
                    print(json.dumps(short, ensure_ascii=False))
                continue
            print(render_text(rid, recs, n_vac, meta))
            if a.html:
                html_parts.append(render_html(rid, recs, n_vac, meta))
        if a.html and html_parts:
            Path(a.html).write_text(html_parts[0] if len(html_parts) == 1 else "\n".join(html_parts),
                                    encoding="utf-8")
            print(f"\nHTML-отчёт: {Path(a.html).resolve()}")

if __name__ == "__main__":
    main()
