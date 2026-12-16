"""
Human-readable output of src.match: a terminal report (colours, bars, what matched and what is
missing per vacancy) and a self-contained HTML report for the browser.

    python -m src.match --resume cv.pdf --vacancies data/hh/hh_it_test.parquet --top 10
    python -m src.match --resume cv.pdf --vacancies data/hh/hh_it_test.parquet --top 10 --html report.html
"""
from __future__ import annotations

import html
import os
import sys

from .normalize import load_taxonomy

LEVEL_NAME = {0: "стажёр", 0.5: "стажёр / джуниор", 1: "джуниор", 1.5: "джуниор / мидл", 2: "мидл",
              2.5: "мидл / сеньор", 3: "сеньор", 3.5: "сеньор+", 4: "лид / руководитель"}
YEARS_HOW = {"date_ranges": "по датам работы", "explicit": "указан в резюме", "none": "не найден",
             "no_experience_stated": "в резюме указано «без опыта»",
             "no_experience_section": "в резюме нет раздела «Опыт работы»",
             "unparsed": "раздел «Опыт работы» есть, но даты не распознаны: проверьте вручную"}
TYPE_GROUP = [("TECH", "Технологии"), ("SKILL", "Области и навыки"), ("LANG", "Языки"),
              ("SOFT", "Soft skills"), ("BASIC", "Базовые"), (None, "Другие термины")]
COMP_NAME = [("skill", "Навыки"), ("sem", "Смысл текста"), ("exp", "Опыт"), ("level", "Уровень")]
_TAX = None


def _tax():
    global _TAX
    if _TAX is None:
        _TAX = {e["id"]: e for e in load_taxonomy()}
    return _TAX


def _type(row):
    first = (row.get("alternatives") or [row["skill_id"]])[0]
    return _tax().get(first, {}).get("type")


def _cap(s):
    return s[:1].upper() + s[1:] if s else s


def years_str(y):
    if y is None:
        return "не найден"
    if y < 1:
        return f"{max(1, round(y * 12))} мес."
    return f"{y:.1f} г." if y % 1 else f"{int(y)} г."


def req_exp_str(ve):
    a, b = ve.get("min"), ve.get("max")
    if a is None:
        return "не указан"
    if a == 0 and not b:
        return "без опыта"
    n = b if b else a
    word = "год" if n % 10 == 1 and n % 100 != 11 else "года" if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else "лет"
    return f"{a}–{b} {word}" if b else f"от {a} {word}"


def salary_str(m):
    lo, hi, cur = m.get("salary_from"), m.get("salary_to"), m.get("currency") or ""
    f = lambda x: f"{int(x):,}".replace(",", " ")  # noqa: E731
    ok = lambda x: x is not None and x == x  # noqa: E731
    if not ok(lo) and not ok(hi):
        return None
    if ok(lo) and ok(hi):
        s = f(lo) if lo == hi else f"{f(lo)} – {f(hi)}"
    else:
        s = f"от {f(lo)}" if ok(lo) else f"до {f(hi)}"
    gross = {"True": " до вычета налогов", "False": " на руки"}.get(str(m.get("gross")), "")
    return f"{s} {cur}{gross}".strip()


def link(vid):
    return f"https://hh.kz/vacancy/{vid[2:]}" if vid.startswith("hh") and vid[2:].isdigit() else None


def split_requirements(r):
    """explanation rows -> have / partial / missing required / missing preferred / not checkable."""
    have, partial, miss_req, miss_opt, soft = [], [], [], [], []
    for x in r["explanation"]:
        t = _type(x)
        name = _cap(x["name"])
        if x["matched_by"] in ("exact",):
            have.append(name)
        elif x["matched_by"] == "implied":
            have.append(f"{name} (через {x['via']})")
        elif x["matched_by"] == "family":
            partial.append(f"{name} (есть {x['via']})")
        elif t in ("SOFT", "BASIC"):
            soft.append(name)
        elif x["level"] == "required" and not x["skill_id"].startswith("x:"):
            miss_req.append(name)
        else:
            miss_opt.append(name)
    return have, partial, miss_req, miss_opt, soft


def few_req_note(r, min_req=3):
    """Why a vacancy with a high M sits low in the list: too few recognised requirements."""
    n = r.get("n_hard_requirements")
    if n is None or n >= min_req:
        return None
    return (f"в вакансии распознано мало требований ({n} из {min_req} нужных для уверенной оценки): "
            f"место в списке понижено")


def status_str(r):
    if r["status"] == "priority":
        return "ok", "Подходит"
    if not r["meets_mandatory"]:
        return "warn", "На рассмотрение: нет обязательного навыка"
    return "warn", "На рассмотрение: оценка ниже порога 0.60"


# ----------------------------------------------------------------------------- terminal

class _C:
    def __init__(self, on):
        self.on = on

    def __call__(self, s, code):
        return f"\033[{code}m{s}\033[0m" if self.on else s


def _bar(v, c, width=10):
    if v is None:
        return c("░" * width, "2") + "   —"
    n = round(v * width)
    col = "32" if v >= 0.7 else "33" if v >= 0.4 else "31"
    return c("█" * n, col) + c("░" * (width - n), "2") + f" {v:.2f}"


def _wrap(label, items, c, code, width=100, indent=6):
    """'      ✔ Есть:              a, b, c' with continuation lines aligned under the first item."""
    if not items:
        return []
    lead = " " * indent + f"{label:<21}"
    pad = " " * len(lead)
    out, line, cur = [], "", len(lead)
    for i, it in enumerate(items):
        piece = it + (", " if i < len(items) - 1 else "")
        if cur + len(piece) > width and line:
            out.append(line.rstrip())
            line, cur = "", len(pad)
        line += piece
        cur += len(piece)
    out.append(line.rstrip())
    return [c(lead, code) + out[0]] + [pad + x for x in out[1:]]


def render_text(resume_id, recs, n_vacancies, meta, color=None) -> str:
    c = _C(sys.stdout.isatty() and not os.environ.get("NO_COLOR") if color is None else color)
    first = recs[0] if recs else None
    L = []
    line = "═" * 78
    L += [c(line, "36"), c(f"  РЕЗЮМЕ: {resume_id}", "1;36"), c(line, "36")]
    if first:
        ce = first["candidate_experience"]
        L.append(f"  Опыт:     {years_str(ce['years'])}  ({YEARS_HOW.get(ce['method'], ce['method'])})")
        L.append(f"  Уровень:  {LEVEL_NAME.get(ce['level'], 'не определён') if ce['level'] is not None else 'не определён'}")
        skills = first["candidate_skills"]
        L.append(f"  Навыки:   {len(skills)}")
        for t, title in TYPE_GROUP:
            names = [_cap(s["name"]) + ("*" if s.get("found_by") == "model" else "")
                     for s in skills if (s.get("type") or None) == t]
            L += _wrap(title + ":", names, c, "0", indent=4)
        if any(s.get("found_by") == "model" for s in skills):
            L.append(c("    * найдено только NER-моделью", "2"))
    L += ["", c(f"  ЛУЧШИЕ ВАКАНСИИ: {len(recs)} из {n_vacancies}", "1"), c("─" * 78, "2")]
    for i, r in enumerate(recs, 1):
        vid = r["vacancy_id"]
        m = meta.get(vid, {})
        kind, st = status_str(r)
        icon = c("✔ " + st, "1;32") if kind == "ok" else c("● " + st, "33")
        title = m.get("title") or vid
        L.append("")
        L.append(c(f"  {i:>2}. {title}", "1") + c(f"   M = {r['match_score']:.2f}", "1;36"))
        L.append(f"      {icon}")
        if few_req_note(r):
            L.append(c(f"      ↓ {few_req_note(r)}", "2;33"))
        info = [f"требуемый опыт: {req_exp_str(r['vacancy_experience'])}"]
        if salary_str(m):
            info.append(f"зарплата: {salary_str(m)}")
        if m.get("area"):
            info.append(str(m["area"]))
        L.append(c("      " + " · ".join(info), "2"))
        if link(vid):
            L.append(c(f"      {link(vid)}", "2;4"))
        comp = r["components"]
        for pair in (COMP_NAME[:2], COMP_NAME[2:]):
            L.append("      " + "     ".join(f"{name:<13}{_bar(comp.get(k), c)}" for k, name in pair))
        have, partial, miss_req, miss_opt, soft = split_requirements(r)
        L += _wrap("✔ Есть:", have, c, "32")
        L += _wrap("~ Частично:", partial, c, "33")
        L += _wrap("✘ Нет обязательных:", miss_req, c, "1;31")
        L += _wrap("– Нет желательных:", miss_opt[:12] + (["…"] if len(miss_opt) > 12 else []), c, "31")
        L += _wrap("· Soft skills:", soft[:8], c, "2")
    L += ["", c("─" * 78, "2"),
          c("  M = 0.5·навыки + 0.2·смысл текста + 0.2·опыт + 0.1·уровень (части без данных не учитываются).", "2"),
          c("  Нет обязательного навыка → M умножается на 0.49. «Подходит» = все обязательные навыки есть и M ≥ 0.60.", "2"),
          c("  Система не отклоняет кандидатов: решение остаётся за человеком.", "2")]
    if first and first["components"].get("sem") is None:
        L.append(c("  Смысл текста не считался: добавьте --semantic (нужен пакет sentence-transformers).", "2"))
    return "\n".join(L)


# ----------------------------------------------------------------------------- html

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--quiet:#6b6b66;--line:#e4e3de;--ok:#1f8a4c;--warn:#b7791f;--bad:#c0392b;
--ok-bg:#e6f4ec;--warn-bg:#fbf1df;--bad-bg:#fbe9e7;--acc:#2f5fb3;--acc-bg:#e8eefa;--chip:#efeee9}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecebe6;--quiet:#9d9c95;--line:#33332f;
--ok:#4cc27d;--warn:#e0a84a;--bad:#ef7464;--ok-bg:#1d3326;--warn-bg:#3a2f1b;--bad-bg:#3b2220;--acc:#7ea3ea;--acc-bg:#24304a;--chip:#2b2b28}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,system-ui,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:920px;margin:0 auto;padding:32px 16px 64px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 12px}
.sub{color:var(--quiet)}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:12px 0}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.fact b{display:block;font-size:20px}.fact span{color:var(--quiet);font-size:13px}
.group{margin:8px 0}.group .lbl{color:var(--quiet);font-size:13px;margin-right:6px}
.chip{display:inline-block;padding:2px 9px;margin:3px 4px 3px 0;border-radius:999px;font-size:13px;background:var(--chip)}
.chip.ok{background:var(--ok-bg);color:var(--ok)}.chip.part{background:var(--warn-bg);color:var(--warn)}
.chip.bad{background:var(--bad-bg);color:var(--bad);font-weight:600}.chip.opt{background:var(--bad-bg);color:var(--bad)}
.chip.soft{background:var(--chip);color:var(--quiet)}
.chip.model{background:transparent;border:1px dashed var(--quiet)}
.head{display:flex;gap:16px;align-items:flex-start;justify-content:space-between}
.rank{color:var(--quiet);font-weight:600;margin-right:6px}.title{font-size:17px;font-weight:600}
.score{min-width:84px;text-align:center;border-radius:10px;padding:6px 8px;background:var(--acc-bg);color:var(--acc)}
.score b{display:block;font-size:24px;line-height:1.1}.score span{font-size:12px}
.status{display:inline-block;margin:6px 0 2px;font-size:13px;font-weight:600;padding:2px 10px;border-radius:999px}
.status.ok{background:var(--ok-bg);color:var(--ok)}.status.warn{background:var(--warn-bg);color:var(--warn)}
.meta{color:var(--quiet);font-size:13px}.meta a{color:var(--acc)}
.bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px 20px;margin:14px 0 10px}
.bar .t{display:flex;justify-content:space-between;font-size:13px}.bar .t span{color:var(--quiet)}
.track{height:8px;border-radius:4px;background:var(--chip);overflow:hidden}.fill{height:100%;border-radius:4px}
.legend{color:var(--quiet);font-size:13px;margin-top:28px;line-height:1.6}
"""


def _chips(items, cls):
    return "".join(f"<span class='chip {cls}'>{html.escape(x)}</span>" for x in items)


def _hbar(name, v):
    if v is None:
        return (f"<div class='bar'><div class='t'>{name}<span>не считалось</span></div>"
                f"<div class='track'></div></div>")
    col = "var(--ok)" if v >= 0.7 else "var(--warn)" if v >= 0.4 else "var(--bad)"
    return (f"<div class='bar'><div class='t'>{name}<span>{v:.2f}</span></div><div class='track'>"
            f"<div class='fill' style='width:{v * 100:.0f}%;background:{col}'></div></div></div>")


def render_html(resume_id, recs, n_vacancies, meta) -> str:
    e = html.escape
    first = recs[0] if recs else None
    out = [f"<!doctype html><html lang='ru'><head><meta charset='utf-8'><meta name='viewport' "
           f"content='width=device-width,initial-scale=1'><title>Подбор вакансий: {e(resume_id)}</title>"
           f"<style>{CSS}</style></head><body><div class='wrap'>",
           f"<h1>Подбор вакансий</h1><div class='sub'>Резюме «{e(resume_id)}» · лучшие {len(recs)} из "
           f"{n_vacancies} IT-вакансий hh.kz</div>"]
    if first:
        ce = first["candidate_experience"]
        skills = first["candidate_skills"]
        lvl = LEVEL_NAME.get(ce["level"], "не определён") if ce["level"] is not None else "не определён"
        out.append("<div class='card'><div class='facts'>"
                   f"<div class='fact'><b>{e(years_str(ce['years']))}</b><span>опыт, "
                   f"{e(YEARS_HOW.get(ce['method'], ''))}</span></div>"
                   f"<div class='fact'><b>{e(lvl)}</b><span>уровень</span></div>"
                   f"<div class='fact'><b>{len(skills)}</b><span>навыков найдено</span></div></div>")
        for t, title in TYPE_GROUP:
            grp = [s for s in skills if (s.get("type") or None) == t]
            if grp:
                chips = "".join(f"<span class='chip{' model' if s.get('found_by') == 'model' else ''}'>"
                                f"{html.escape(_cap(s['name']))}</span>" for s in grp)
                out.append(f"<div class='group'><span class='lbl'>{title}</span>{chips}</div>")
        if any(s.get("found_by") == "model" for s in skills):
            out.append("<div class='group'><span class='lbl'>Пунктир</span><span class='chip model'>навык</span>"
                       "<span class='lbl'> — найден только NER-моделью, справочник его не знает</span></div>")
        out.append("</div>")
    out.append("<h2>Вакансии</h2>")
    for i, r in enumerate(recs, 1):
        vid, m = r["vacancy_id"], meta.get(r["vacancy_id"], {})
        kind, st = status_str(r)
        have, partial, miss_req, miss_opt, soft = split_requirements(r)
        info = [f"требуемый опыт: {req_exp_str(r['vacancy_experience'])}"]
        if salary_str(m):
            info.append(f"зарплата: {salary_str(m)}")
        if m.get("area"):
            info.append(str(m["area"]))
        lk = link(vid)
        out.append(
            "<div class='card'><div class='head'><div>"
            f"<div class='title'><span class='rank'>{i}.</span>{e(m.get('title') or vid)}</div>"
            f"<div class='status {kind}'>{e(st)}</div>"
            + (f"<div class='meta'>↓ {e(few_req_note(r))}</div>" if few_req_note(r) else "")
            +             f"<div class='meta'>{e(' · '.join(info))}"
            + (f" · <a href='{lk}' target='_blank' rel='noopener'>открыть на hh.kz</a>" if lk else "")
            + f"</div></div><div class='score'><b>{r['match_score']:.2f}</b><span>оценка M</span></div></div>"
            + "<div class='bars'>" + "".join(_hbar(n, r["components"].get(k)) for k, n in COMP_NAME) + "</div>")
        for label, items, cls in [("Есть", have, "ok"), ("Частично", partial, "part"),
                                  ("Нет обязательных", miss_req, "bad"), ("Нет желательных", miss_opt, "opt"),
                                  ("Soft skills из вакансии", soft, "soft")]:
            if items:
                out.append(f"<div class='group'><span class='lbl'>{label}</span>{_chips(items, cls)}</div>")
        out.append("</div>")
    out.append("<div class='legend'>M = 0.5·навыки + 0.2·смысл текста + 0.2·опыт + 0.1·уровень; части без данных "
               "не учитываются, веса остальных пересчитываются. Нет обязательного навыка — M умножается на 0.49. "
               "«Подходит» — все обязательные навыки есть и M ≥ 0.60. Система не отклоняет кандидатов: решение "
               "остаётся за человеком. Soft skills по тексту резюме не проверяются.</div></div></body></html>")
    return "".join(out)
