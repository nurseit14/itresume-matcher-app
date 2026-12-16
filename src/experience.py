"""
Work experience and seniority: the S_exp and S_level parts of the matching score.

Resume, years of experience
  0. "без опыта" / "no work experience" / "жұмыс тәжірибесі жоқ" -> 0 years;
  1. an explicit statement wins ("5+ years of experience", "Опыт работы — 5 лет 3 месяца",
     "опыт 3 года", "4 жыл тәжірибе");
  2. otherwise date ranges ("09/2015 - 06/2016", "June–July 2026", "2021 – по настоящее время",
     "2024 ж. қыркүйек – қазір") outside the Education section and outside lines that look like
     study ("University", "BSc", "GPA", "expected"). Overlapping ranges are merged, so two
     parallel jobs are not counted twice. A range of bare years counts from mid-year to mid-year;
  3. nothing found: 0 years if the resume has NO work-experience section and no years outside study
     (a student with no jobs), otherwise unknown ("unparsed": experience is probably there but its
     dates were not read; the report asks a person to check).

Vacancy, required years
  hh.kz field `experience` (noExperience / between1And3 / between3And6 / moreThan6) when given,
  else the text ("опыт от 3 лет", "не менее 2 лет", "3+ years", "at least 5 years", "без опыта").

Level (0 intern, 1 junior, 2 middle, 3 senior, 4 lead/head)
  vacancy: words in the title ("Junior+ / Middle" -> 1.5), else from required years;
  resume:  words in the first lines (the desired position), else from years.

Scores (None = unknown, the component is then left out of M and the weights renormalized):
  s_exp   1 if years >= required; years / required below it (lack of experience is penalized
          linearly); 0.9 if far above the stated maximum (overqualified, mild)
  s_level 1 - 0.5 * (vacancy - candidate) when the candidate is below the level,
          1 - 0.25 * (candidate - vacancy) when above (asymmetric on purpose)
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "resources"

MONTHS = {
    # en
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4, "may": 5,
    "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
    # ru (nominative, genitive, short)
    "январь": 1, "января": 1, "янв": 1, "февраль": 2, "февраля": 2, "фев": 2, "март": 3, "марта": 3, "мар": 3,
    "апрель": 4, "апреля": 4, "апр": 4, "май": 5, "мая": 5, "июнь": 6, "июня": 6, "июн": 6, "июль": 7,
    "июля": 7, "июл": 7, "август": 8, "августа": 8, "авг": 8, "сентябрь": 9, "сентября": 9, "сен": 9,
    "сент": 9, "октябрь": 10, "октября": 10, "окт": 10, "ноябрь": 11, "ноября": 11, "ноя": 11,
    "декабрь": 12, "декабря": 12, "дек": 12,
    # kz
    "қаңтар": 1, "ақпан": 2, "наурыз": 3, "сәуір": 4, "мамыр": 5, "маусым": 6, "шілде": 7, "тамыз": 8,
    "қыркүйек": 9, "қазан": 10, "қараша": 11, "желтоқсан": 12,
}
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
PRESENT = (r"present|now|current|currently|today|till now|to date|ongoing|по настоящее время|"
           r"настоящее время|по н\.?\s?в\.?|н\.\s?в\.|сейчас|по сегодняшний день|қазіргі уақытқа дейін|"
           r"қазіргі уақытқа|қазірге дейін|қазір")
# one date: "09/2015", "09.2015", "June 2026", "июнь 2026", "2026 ж. маусым", "2026"


def _date_re(p: str) -> str:
    return (r"(?:(?:(?P<Pm1>\d{1,2})[./](?P<Py1>(?:19|20)\d\d))|"
            r"(?:(?P<Pmn>MON)\.?,?\s*(?P<Py2>(?:19|20)\d\d)?)|"
            r"(?:(?P<Py3>(?:19|20)\d\d)(?:\s*ж\.?)?(?:\s*(?P<Pmk>MON))?))").replace("MON", _MON).replace("?P<P", f"?P<{p}")


RANGE_RE = re.compile(
    r"(?<![\d/.])" + _date_re("s") + r"\s*(?:-|–|—|to|по|до|until|бастап)\s*"
    r"(?:(?P<present>" + PRESENT + r")|" + _date_re("e") + r")(?![\d/])",
    re.IGNORECASE)

EXPLICIT_RESUME = [
    re.compile(r"(?:опыт работы|общий стаж|стаж работы|work experience|total experience)\s*[:\-—–]?\s*"
               r"(?P<y>\d{1,2})\s*(?:год|года|лет|years?|yrs?)(?:\s*(?P<m>\d{1,2})\s*(?:месяц\w*|months?))?",
               re.IGNORECASE),
    re.compile(r"(?P<y>\d{1,2})\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+|hands-on\s+|commercial\s+)?"
               r"(?:experience|exp)", re.IGNORECASE),
    re.compile(r"(?P<y>\d{1,2})\+?\s*(?:год|года|лет)\s+(?:коммерческого\s+|практического\s+)?опыта", re.IGNORECASE),
    re.compile(r"(?P<y>\d{1,2})\+?\s*жыл(?:дық)?\s+(?:жұмыс\s+)?тәжірибе", re.IGNORECASE),
]
NO_EXPERIENCE_RESUME = re.compile(
    r"(?:опыт\w* работы|опыт)\s*[:\-—–]?\s*(?:нет|отсутствует)|без опыта работы|нет опыта работы|"
    r"no (?:work |professional )?experience|жұмыс тәжірибесі\s*[:\-—–]?\s*жоқ|тәжірибем жоқ|тәжірибесі жоқ",
    re.IGNORECASE)
NO_EXPERIENCE = re.compile(r"без опыта|опыт не требуется|опыт не обязателен|no experience (?:required|needed)|"
                           r"тәжірибесіз|тәжірибе талап етілмейді|entry[- ]level|стажировк|internship",
                           re.IGNORECASE)
REQ_YEARS = [
    re.compile(r"years of experience\s*[:\-–]?\s*(?P<a>\d{1,2})\s*\+?(?:\s*[-–]\s*(?P<b>\d{1,2}))?", re.IGNORECASE),
    re.compile(r"(?:опыт\w*|стаж\w*)[^.\n]{0,60}?(?:от|не менее|более|свыше|минимум)\s*(?P<a>\d{1,2})(?:-?х|-?ти)?"
               r"(?:\s*[-–]\s*(?P<b>\d{1,2}))?\s*(?:год|года|лет)", re.IGNORECASE),
    re.compile(r"(?:опыт\w*|стаж\w*)[^.\n]{0,60}?(?P<a>\d{1,2})\s*[-–]\s*(?P<b>\d{1,2})\s*(?:год|года|лет)",
               re.IGNORECASE),
    re.compile(r"(?:от|не менее|более)\s*(?P<a>\d{1,2})(?:-?х|-?ти)?\s*(?:год|года|лет)\s+(?:опыт|стаж)",
               re.IGNORECASE),
    re.compile(r"(?:at least|minimum(?: of)?|min\.?|over)?\s*(?P<a>\d{1,2})\s*(?:\+|plus)?\s*(?:-|–|to)?\s*"
               r"(?P<b>\d{1,2})?\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:\w+\s+){0,3}?(?:experience|exp\b)",
               re.IGNORECASE),
    re.compile(r"(?P<a>\d{1,2})\+?\s*жыл\w*\s+(?:жұмыс\s+)?тәжірибе", re.IGNORECASE),
]
HH_EXPERIENCE = {"noExperience": (0, 0), "between1And3": (1, 3), "between3And6": (3, 6), "moreThan6": (6, None)}

LEVEL_WORDS = [
    (0, r"intern|internship|trainee|стажер|стажёр|практикант|тағылымдамашы|стажировк"),
    (1, r"junior|джуниор|джун|младший|начинающий|entry[- ]level|кіші"),
    (2, r"middle|мидл|mid[- ]level|regular"),
    (3, r"senior|сеньор|синьор|старший|ведущий|аға"),
    (4, r"team ?lead|tech ?lead|lead|тимлид|техлид|head of|руководитель|principal|architect|архитектор|"
        r"\bcto\b|\bcio\b|director|директор|chief"),
]
LEVEL_RES = [(lvl, re.compile(rf"(?<![\w-])(?:{p})(?![\w-])", re.IGNORECASE)) for lvl, p in LEVEL_WORDS]
STUDY_LINE = re.compile(r"universit|университет|университеті|college|колледж|institute|институт|school|школа|"
                        r"bachelor|master|bsc|msc|ph\.?d|gpa|expected|degree|бакалавр|магистр|студент|student|"
                        r"exchange|coursework|курс\w* обучени", re.IGNORECASE)


def _headers():
    lex = json.loads((RES / "lexicons.json").read_text(encoding="utf-8"))
    return {k: [h.lower() for h in v] for k, v in lex["SECTION_HEADERS"].items()}


_HEADERS = None


def _section_of_lines(lines):
    """Section name for every line ("education", "experience", ... or None)."""
    global _HEADERS
    if _HEADERS is None:
        _HEADERS = _headers()
    cur, out = None, []
    for ln in lines:
        k = ln.strip().lower().rstrip(":").strip()
        short = len(k.split()) <= 6 and not re.search(r"[\d|,•@]", k)
        for sec, hs in _HEADERS.items():
            # exact header, or a short heading that contains one ("Research and Engineering Experience")
            if k in hs or (short and any(re.search(rf"(?<!\w){re.escape(h)}(?!\w)", k) for h in hs if len(h) > 3)):
                cur = sec
                break
        out.append(cur)
    return out


def _month(mstr):
    return MONTHS.get(mstr.lower().rstrip(".")) if mstr else None


def _date(gd, p, mid_year):
    y = gd.get(f"{p}y1") or gd.get(f"{p}y2") or gd.get(f"{p}y3")
    m = gd.get(f"{p}m1")
    m = int(m) if m else (_month(gd.get(f"{p}mn")) or _month(gd.get(f"{p}mk")))
    return (int(y) if y else None), m


def _today(today):
    t = today or _dt.date.today()
    return t.year * 12 + t.month - 1


def ranges(text: str, today: _dt.date | None = None) -> list[tuple[int, int, str]]:
    """Work date ranges as (start_month_index, end_month_index, matched text)."""
    now = _today(today)
    lines = (text or "").split("\n")
    sections = _section_of_lines(lines)
    out = []
    for ln, sec in zip(lines, sections):
        if sec == "education" or STUDY_LINE.search(ln):
            continue
        for m in RANGE_RE.finditer(ln):
            gd = m.groupdict()
            sy, sm = _date(gd, "s", True)
            if m.group("present"):
                ey, em = None, None
                end = now
            else:
                ey, em = _date(gd, "e", True)
                if ey is None:
                    continue
                end = None
            if sy is None:
                if ey is None or sm is None:
                    continue
                sy = ey                       # "June–July 2026"
            if sm is None and sy is not None and not gd.get("sm1") and not gd.get("smn") and not gd.get("smk"):
                sm = 7                        # bare year: mid-year
            start = sy * 12 + (sm or 7) - 1
            if end is None:
                end = ey * 12 + (em or 7) - 1
            if sm and em and ey and sy == ey and sm > em:   # malformed
                continue
            if 1970 * 12 <= start <= end <= now + 12 and end - start <= 50 * 12:
                out.append((start, end, m.group(0)))
    return out


def merged_months(rs) -> int:
    total, cur = 0, None
    for s, e, _ in sorted(rs):
        if cur is None or s > cur[1] + 1:
            if cur:
                total += cur[1] - cur[0] + 1
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        total += cur[1] - cur[0] + 1
    return total


def resume_years(text: str, today: _dt.date | None = None) -> dict:
    for rx in EXPLICIT_RESUME:
        m = rx.search(text or "")
        if m:
            y = int(m.group("y")) + (int(m.group("m")) / 12 if "m" in rx.groupindex and m.group("m") else 0)
            if y <= 50:
                return {"years": round(y, 2), "method": "explicit", "evidence": m.group(0)}
    if NO_EXPERIENCE_RESUME.search(text or ""):
        m = NO_EXPERIENCE_RESUME.search(text)
        return {"years": 0.0, "method": "no_experience_stated", "evidence": m.group(0)}
    rs = ranges(text, today)
    if rs:
        return {"years": round(merged_months(rs) / 12, 2), "method": "date_ranges",
                "evidence": [r[2] for r in rs]}
    # Nothing parsed. Two different situations:
    #   * the resume has a work-experience section, or years on lines outside Education:
    #     there probably IS experience we could not read -> unknown (a person should check);
    #   * no such section and no years outside study: the candidate has no work history -> 0.
    lines = (text or "").split("\n")
    sections = _section_of_lines(lines)
    has_section = "experience" in sections
    years_outside_study = any(re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)", ln)
                              and sec not in ("education", "projects", "certifications")
                              and not STUDY_LINE.search(ln) for ln, sec in zip(lines, sections))
    if has_section or years_outside_study:
        return {"years": None, "method": "unparsed", "evidence": None}
    return {"years": 0.0, "method": "no_experience_section", "evidence": None}


def vacancy_years(text: str, hh_experience: str | None = None) -> dict:
    if hh_experience in HH_EXPERIENCE:
        a, b = HH_EXPERIENCE[hh_experience]
        return {"min": a, "max": b, "method": "hh_field"}
    best = None
    for rx in REQ_YEARS:
        for m in rx.finditer(text or ""):
            a = int(m.group("a"))
            b = int(m.group("b")) if "b" in rx.groupindex and m.group("b") else None
            if a > 20 or (b is not None and (b < a or b > 25)):
                continue
            if best is None or m.start() < best[2]:
                best = (a, b, m.start())
    if best:
        return {"min": best[0], "max": best[1], "method": "text"}
    if NO_EXPERIENCE.search(text or ""):
        return {"min": 0, "max": None, "method": "text"}
    return {"min": None, "max": None, "method": "none"}


def level_from_text(text: str) -> float | None:
    found = sorted({lvl for lvl, rx in LEVEL_RES if rx.search(text or "")})
    if not found:
        return None
    if len(found) > 1 and 4 in found and found[0] < 3:     # "Lead generation junior manager" etc.
        found = [f for f in found if f != 4]
    return sum(found) / len(found)


def level_from_years(y: float | None) -> float | None:
    if y is None:
        return None
    return 0.5 if y < 1 else 1.0 if y < 3 else 2.0 if y < 5 else 3.0 if y < 8 else 3.5


def vacancy_level(title: str, req: dict) -> dict:
    lv = level_from_text(title)
    if lv is not None:
        return {"level": lv, "method": "title"}
    if req.get("min") is not None:
        a = req["min"]
        return {"level": 1.0 if a == 0 else 1.5 if a < 3 else 2.5 if a < 6 else 3.0, "method": "years"}
    return {"level": None, "method": "none"}


def resume_level(text: str, years: float | None) -> dict:
    head = "\n".join([ln for ln in (text or "").split("\n") if ln.strip()][:3])
    lv = level_from_text(head)
    if lv is not None:
        return {"level": lv, "method": "header"}
    lv = level_from_years(years)
    return {"level": lv, "method": "years" if lv is not None else "none"}


def s_exp(years: float | None, req: dict) -> float | None:
    if years is None or req.get("min") is None:
        return None
    a, b = req["min"], req.get("max")
    if a == 0:
        return 0.9 if (b is not None and years > b + 3) else 1.0
    if years >= a:
        return 0.9 if (b is not None and years > b + 3) else 1.0
    return max(0.0, years / a)


def s_level(cand: float | None, vac: float | None) -> float | None:
    if cand is None or vac is None:
        return None
    d = vac - cand
    return max(0.0, 1 - 0.5 * d) if d > 0 else max(0.0, 1 - 0.25 * (-d))
