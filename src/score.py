"""
The combined matching score

    M = alpha * S_skill + beta * S_sem + gamma * S_exp + delta * S_level,   alpha+beta+gamma+delta = 1

  S_skill  structured skill score (src.matching, before the mandatory cap), 0..1
  S_sem    Sentence-BERT cosine of resume and vacancy texts, rescaled to 0..1 with fixed bounds
           (5th / 95th percentile of cosines on reference pairs): raw cosines sit in a narrow
           band (about 0.2-0.8), so without rescaling beta would not mean what it says
  S_exp    years of experience vs required years (src.experience.s_exp), 0..1
  S_level  seniority match (src.experience.s_level), 0..1

A component that cannot be computed (no dates in the resume, no requirement in the vacancy,
no embedding model) is left out and the remaining weights are renormalized, so a missing
value neither rewards nor punishes the candidate. The mandatory constraint is applied AFTER
the sum: a missing required skill scales M into [0, 0.49] (M = 0.49 * M_raw), whatever the other
components say; scaling rather than clipping keeps the order among such candidates.

Default weights are an expert prior (skills dominate); src.eval_matching also tunes them on
labeled train pairs and reports both.
"""
from __future__ import annotations

DEFAULT_WEIGHTS = {"skill": 0.5, "sem": 0.2, "exp": 0.2, "level": 0.1}
# 5th / 95th percentile of multilingual MiniLM cosines on cnamuangtoun TRAIN pairs
SEM_BOUNDS = (0.334, 0.701)


def rescale_sem(cos: float | None, bounds=SEM_BOUNDS) -> float | None:
    if cos is None:
        return None
    lo, hi = bounds
    return min(1.0, max(0.0, (cos - lo) / (hi - lo)))


def combine(components: dict, weights: dict | None = None, meets_mandatory: bool = True,
            cap: float = 0.49, threshold: float = 0.6) -> dict:
    w = weights or DEFAULT_WEIGHTS
    components = {k: (None if v is None or v != v else float(v)) for k, v in components.items()}   # NaN -> None
    used = {k: w.get(k, 0.0) for k, v in components.items() if v is not None and w.get(k, 0.0) > 0}
    tot = sum(used.values())
    raw = sum(used[k] * components[k] for k in used) / tot if tot else 0.0
    # scaled, not clipped: min(raw, cap) would give every candidate without a must-have the same
    # 0.49 and lose their order (found on SynthMatch-KZ); cap * raw keeps M <= cap and the order
    m = raw if meets_mandatory else cap * raw
    return {
        "M": round(m, 4), "M_raw": round(raw, 4),
        "components": {k: (None if v is None else round(v, 4)) for k, v in components.items()},
        "weights_used": {k: round(v / tot, 3) for k, v in used.items()} if tot else {},
        "status": "priority" if (m >= threshold and meets_mandatory) else "on_review",
    }
