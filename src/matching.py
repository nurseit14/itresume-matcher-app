"""
Candidate-vacancy matching on normalized skills, with skill gap and an
explanation for every requirement.

Credit for one vacancy requirement r:
  1.0  the candidate has r                                  (exact)
  0.9  the candidate has a skill that implies r             (Django -> Python)
  0.5  the candidate has a skill from the same family as r  (MySQL for PostgreSQL)
  0.0  otherwise                                            (missing)

score_raw = sum(weight_r * credit_r) / sum(weight_r), where
  weight_r = level weight (required 2, other 1)
           x type weight (TECH/SKILL 1.0, SOFT/LANG/BASIC 0.2: generic, rarely decide a fit)
           x idf_r (optional, from a vacancy corpus: Excel/Git/teamwork appear
             everywhere and say little; rare skills say more). Fit with fit_idf().

Mandatory constraint: a required skill with credit < 0.5 is "missing required" (soft skills and
basic PC literacy excepted: resumes rarely state them and text cannot verify them).
Any missing required skill scales the score into [0, mandatory_cap] (score = 0.49 * raw), so a
high overall overlap cannot hide a missing must-have, and candidates who all miss one keep their order.

Status is never "rejected": the system only prioritizes. A person decides.
  priority   score >= threshold and no missing required skill
  on_review  everything else

    from src.matching import Matcher
    m = Matcher()
    res = m.match(candidate_skill_ids, vacancy_requirements)   # see parse_vacancy
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .normalize import load_taxonomy

CREDIT_EXACT, CREDIT_IMPLIED, CREDIT_FAMILY = 1.0, 0.9, 0.5
RANK_PRIOR = 2.0
NOT_MANDATORY = {"SOFT", "BASIC"}
TYPE_WEIGHT = {"TECH": 1.0, "SKILL": 1.0, "SOFT": 0.2, "LANG": 0.2, "BASIC": 0.2}


def fit_idf(vacancy_requirements: list[list[dict]]) -> dict:
    """idf per skill id over a list of parsed vacancies (use TRAIN vacancies only)."""
    n = len(vacancy_requirements)
    df = {}
    for reqs in vacancy_requirements:
        for sid in {r["id"] for r in reqs}:
            df[sid] = df.get(sid, 0) + 1
    out = {k: math.log((n + 1) / (v + 1)) + 1 for k, v in df.items()}
    out["__default__"] = math.log(n + 1) + 1   # a skill never seen in the corpus = rare
    return out


def save_idf(idf: dict, path):
    Path(path).write_text(json.dumps(idf, ensure_ascii=False, indent=1), encoding="utf-8")


def load_idf(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Matcher:
    def __init__(self, taxonomy=None, threshold=0.6, mandatory_cap=0.49, use_relations=True,
                 idf: dict | None = None, type_weights: dict | None = TYPE_WEIGHT,
                 popularity: dict | None = None):
        self.tax = {e["id"]: e for e in (taxonomy or load_taxonomy())}
        self.threshold = threshold
        self.cap = mandatory_cap
        self.use_relations = use_relations
        self.idf = idf
        vals = sorted(v for k, v in (idf or {}).items() if k != "__default__")
        self._median_idf = vals[len(vals) // 2] if vals else 1.0
        self.type_weights = type_weights or {}
        if popularity is None:
            pp = Path(__file__).resolve().parent.parent / "resources" / "skill_popularity_hh.json"
            popularity = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
        self.popularity = popularity

    def weight(self, r) -> float:
        w = float(r.get("weight", 1.0))
        w *= self.type_weights.get(self.tax.get(r["id"], {}).get("type"), 1.0)
        if self.idf and not r["id"].startswith("x:"):
            w *= self.idf.get(r["id"], self.idf.get("__default__", 1.0))
        elif self.idf:      # unknown terms: typical (median) idf, not the "never seen = rare" maximum
            w *= self._median_idf
        return w

    def _type(self, row):
        first = (row.get("alternatives") or [row["skill_id"]])[0]
        return self.tax.get(first, {}).get("type")

    # ------------------------------------------------------------ relations

    def _pop(self, sid):
        return self.popularity.get(sid, 0)

    def _explain_key(self, sid):
        """Order for choosing which candidate skill explains a credit: the more
        widely used (in hh.kz vacancies) and then alphabetical, so the reason
        shown is stable and recognizable (LoRA rather than Liger Kernel)."""
        return (-self._pop(sid), self.tax.get(sid, {}).get("name", sid).lower(), sid)

    def implied(self, ids):
        """Transitive closure of 'implies': {implied_id: via_id}.
        Breadth-first, so a skill that implies the target directly wins over a
        longer chain; among equally close skills the most common one is shown."""
        ids = set(ids)
        out = {}
        frontier = {i: i for i in ids}          # node -> origin
        seen = set(ids)
        while frontier:
            level = {}
            for cur, origin in frontier.items():
                for t in self.tax.get(cur, {}).get("implies", []):
                    if t in seen:
                        continue
                    level.setdefault(t, set()).add(origin)
            nxt = {}
            for t, origins in level.items():
                best = min(origins, key=self._explain_key)
                out[t] = best
                nxt[t] = best
            seen.update(level)
            frontier = nxt
        return out

    def credit(self, req_id, cand_ids, implied):
        if req_id in cand_ids:
            return CREDIT_EXACT, "exact", None
        if not self.use_relations:
            return 0.0, "missing", None
        if req_id in implied:
            return CREDIT_IMPLIED, "implied", implied[req_id]
        fam = self.tax.get(req_id, {}).get("family")
        if fam:
            req_impl = set(self.tax.get(req_id, {}).get("implies", []))
            same = [c for c in cand_ids
                    if c != req_id and self.tax.get(c, {}).get("family") == fam]
            if same:
                best = min(same, key=lambda c: (
                    -len(req_impl & set(self.tax.get(c, {}).get("implies", []))),
                    *self._explain_key(c)))
                return CREDIT_FAMILY, "family", best
        return 0.0, "missing", None

    # ------------------------------------------------------------ API

    def match(self, candidate_ids, requirements) -> dict:
        cand = set(candidate_ids)
        implied = self.implied(cand) if self.use_relations else {}
        rows, num, den = [], 0.0, 0.0
        # alternatives ("AWS / Azure / GCP") form one requirement: the best member counts
        units, seen = [], {}
        for r in requirements:
            g = r.get("alt")
            if g and g in seen:
                units[seen[g]].append(r)
            else:
                if g:
                    seen[g] = len(units)
                units.append([r])
        order = {"required": 0, "preferred": 1, "duties": 2, "other": 3}
        for unit in units:
            scored = []
            for r in unit:
                c, how, via = self.credit(r["id"], cand, implied)
                scored.append((c, how, via, r))
            c, how, via, best = max(scored, key=lambda x: (x[0], -order.get(x[3].get("level"), 3)))
            w = max(self.weight(r) for r in unit)
            level = min((r.get("level", "required") for r in unit), key=lambda x: order.get(x, 3))
            num += w * c
            den += w
            name = " / ".join(r.get("name", r["id"]) for r in unit)
            sid = best["id"] if len(unit) == 1 else "|".join(r["id"] for r in unit)
            rows.append({"skill_id": sid, "name": name, "level": level, "weight": w, "credit": c,
                         "matched_by": how, "alternatives": [r["id"] for r in unit] if len(unit) > 1 else None,
                         "via": self.tax.get(via, {}).get("name", via) if via else None})
        raw = num / den if den else 0.0
        # soft skills and basic PC literacy are rarely written in resumes and cannot be checked from
        # text, so they never make a candidate fail the mandatory constraint
        missing_req = [x for x in rows if x["level"] == "required" and x["credit"] < 0.5
                       and self._type(x) not in NOT_MANDATORY
                       and not x["skill_id"].startswith("x:")]      # heuristic terms are never mandatory
        score = self.cap * raw if missing_req else raw     # scaled: keeps order, stays <= cap
        req_rows = [x for x in rows if x["level"] == "required"]
        # ranking many vacancies for one candidate: a vacancy where 1 of 1 skills matched must not
        # outrank one where 6 of 8 matched. rank_score = match_score * m / (m + RANK_PRIOR), m = matched
        # credit on hard (TECH/SKILL) requirements.
        hard_rows = [x for x in rows if self._type(x) in ("TECH", "SKILL")]
        hard_matched = sum(x["credit"] for x in hard_rows)
        status = "priority" if (score >= self.threshold and not missing_req) else "on_review"
        return {
            "match_score": round(score, 4),
            "score_raw": round(raw, 4),
            "required_coverage": round(sum(x["credit"] for x in req_rows) / len(req_rows), 4)
            if req_rows else None,
            "rank_score": round(score * hard_matched / (hard_matched + RANK_PRIOR), 4),
            "hard_matched": round(hard_matched, 3),
            "n_hard_requirements": len(hard_rows),
            "meets_mandatory": not missing_req,
            "status": status,
            "missing_skills": [
                {"skill_id": x["skill_id"], "name": x["name"], "required": x["level"] == "required",
                 "partial_via": x["via"] if x["matched_by"] == "family" else None}
                for x in rows if x["credit"] < 1.0 and x["matched_by"] != "implied"],
            "explanation": rows,
        }


def skill_jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def to_contract(candidate_skills: list[dict], match: dict, vacancy_id=None, candidate_id=None) -> dict:
    """The JSON passed to the salary (2) and RAG (3) modules."""
    return {
        "candidate_id": candidate_id,
        "vacancy_id": vacancy_id,
        "candidate_skills": [
            {"skill_id": s["id"], "name": s["name"], "type": s.get("type"),
             "surface": s.get("surfaces", [s.get("surface")])[0], "conf": s.get("conf", 1.0),
             "normalized_by": s.get("method"), "found_by": s.get("source", "dictionary")}
            for s in candidate_skills],
        "missing_skills": match["missing_skills"],
        "match_score": match["match_score"],
        "meets_mandatory": match["meets_mandatory"],
        "status": match["status"],
    }
