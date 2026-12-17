"""MVP: подбор IT-вакансий под резюме (модуль 1).

Запуск (локально, резюме никуда не отправляется):
    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.match import RES, _embedder, run
from src.matching import Matcher, load_idf
from src.normalize import Normalizer
from src.report import render_html
from src.score import DEFAULT_WEIGHTS

ROOT = Path(__file__).resolve().parent
HOSTED = bool(os.environ.get("SPACE_ID")) or Path("/mount/src").exists() or bool(os.environ.get("ITR_HOSTED"))
# SPACE_ID: Hugging Face; /mount/src: Streamlit Community Cloud; ITR_HOSTED=1: публичная ссылка через туннель
SBERT = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
APP_VERSION = "2026-12-18b · справочник v988"   # меняйте при каждом обновлении, чтобы видеть его на сайте

st.set_page_config(page_title="IT Resume Matcher KZ", page_icon="🧭", layout="wide")


# ------------------------------------------------------------------ cached resources

def _data_stamp() -> str:
    """Changes whenever the code version or the taxonomy / index files change: part of every cache key,
    so an update pushed to Streamlit Cloud is used at once instead of objects cached by the old version."""
    parts = [APP_VERSION]
    for f in [ROOT / "resources" / "skills_taxonomy.json", ROOT / "resources" / "context_only_aliases.txt",
              *sorted((ROOT / "data" / "hh").glob("*.pkl.gz"))]:
        if f.exists():
            st_ = f.stat()
            parts.append(f"{f.name}:{st_.st_size}:{int(st_.st_mtime)}")
    return "|".join(parts)


@st.cache_resource(show_spinner="Загружаю индекс вакансий…")
def load_index(path: str, stamp: str = ""):   # stamp is part of the cache key
    from src.vacancy_index import load
    return load(path)


@st.cache_resource(show_spinner=False)
def load_tools(stamp: str):
    # drop module-level caches of an older taxonomy (lru_cache in normalize / vacancy)
    from src import normalize as _nm, vacancy as _vc
    for fn in (_nm.load_taxonomy, _vc._alias_regex):
        try:
            fn.cache_clear()
        except AttributeError:
            pass
    idf_path = RES / "skill_idf_hh.json"
    matcher = Matcher(idf=load_idf(idf_path) if idf_path.exists() else None)
    return Normalizer(), matcher


@st.cache_resource(show_spinner="Загружаю модель для «смысла текста»…")
def load_embedder():
    return _embedder(SBERT)


def read_resume(upload) -> str:
    from src.pdf_to_csv import read_any
    suffix = Path(upload.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(upload.getvalue())
        tmp = Path(f.name)
    try:
        text, status = read_any(tmp, split_columns=split_columns)
    finally:
        tmp.unlink(missing_ok=True)
    if not text.strip():
        st.error(f"Не удалось прочитать файл: {status}")
    return text


def show_report(resume_id, recs, n_vac, meta):
    # render_html escapes every text field (resume and vacancy text), so the page is safe to embed
    html = render_html(resume_id, recs, n_vac, meta)
    height = min(9000, 700 + 420 * len(recs))
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:                                   # older Streamlit
        components.html(html, height=height, scrolling=True)


# ------------------------------------------------------------------ sidebar

st.sidebar.title("Настройки")
try:
    from src.normalize import load_taxonomy
    _n_skills = len(load_taxonomy())
except Exception:          # noqa: BLE001
    _n_skills = "?"
st.sidebar.caption(f"Версия: {APP_VERSION} · навыков в справочнике: {_n_skills}")
indexes = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data" / "hh").glob("*.pkl.gz"))
default = next((i for i, p in enumerate(indexes) if "sem" in p), 0)
index_path = st.sidebar.selectbox("Индекс вакансий", indexes, index=default if indexes else None,
                                  help="Собирается командой python -m src.vacancy_index build … (--semantic — с векторами)")
top_n = st.sidebar.slider("Сколько вакансий показать", 5, 50, 10)
semantic = st.sidebar.checkbox("Учитывать «смысл текста» (S_sem)", value=True,
                               help="Нужен sentence-transformers. Для индекса без векторов считается дольше.")
only_ok = st.sidebar.checkbox("Только «Подходит»", value=False)
split_columns = st.sidebar.checkbox("PDF в две колонки (Canva и т.п.)", value=False)
with st.sidebar.expander("Веса формулы M"):
    w_skill = st.slider("навыки α", 0.0, 1.0, DEFAULT_WEIGHTS["skill"], 0.05)
    w_sem = st.slider("смысл текста β", 0.0, 1.0, DEFAULT_WEIGHTS["sem"], 0.05)
    w_exp = st.slider("опыт γ", 0.0, 1.0, DEFAULT_WEIGHTS["exp"], 0.05)
    w_lvl = st.slider("уровень δ", 0.0, 1.0, DEFAULT_WEIGHTS["level"], 0.05)
weights = {"skill": w_skill, "sem": w_sem, "exp": w_exp, "level": w_lvl}
if HOSTED:
    st.sidebar.caption("Файл резюме читается в памяти сервера только на время расчёта и не сохраняется. "
                       "Загружайте только своё резюме.")
else:
    st.sidebar.caption("Всё считается на этом компьютере: резюме никуда не отправляется.")

# ------------------------------------------------------------------ main

st.title("Подбор IT-вакансий под резюме")
st.caption("Модуль 1: извлечение навыков → нормализация по справочнику → оценка "
           "M = α·навыки + β·смысл текста + γ·опыт + δ·уровень → недостающие навыки.")

if HOSTED:
    st.info("Демо дипломного проекта (Astana IT University). Вакансии: hh.kz, IT, февраль–апрель 2025, "
            "1068 шт. Резюме не сохраняется. Загружайте только своё резюме.", icon="ℹ️")

c1, c2 = st.columns([1, 1])
with c1:
    upload = st.file_uploader("Резюме (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
with c2:
    pasted = st.text_area("…или вставьте текст резюме", height=150)

tab_all, tab_one = st.tabs(["Резюме → лучшие вакансии", "Резюме ↔ одна вакансия"])

with tab_one:
    vac_text = st.text_area("Текст вакансии (первая строка — название)", height=220, key="vac")
    go_one = st.button("Сравнить", type="primary", key="go_one")
with tab_all:
    go_all = st.button("Найти вакансии", type="primary", key="go_all", disabled=not indexes)
    if not indexes:
        st.warning("Нет индекса в data/hh/. Соберите: python -m src.vacancy_index build "
                   "--vacancies data/hh/hh_it_test.parquet --output data/hh/index_it_test_sem.pkl.gz --semantic")

if go_all or go_one:
    text = read_resume(upload) if upload else pasted
    if not text or not text.strip():
        st.error("Загрузите файл или вставьте текст резюме.")
        st.stop()
    rid = Path(upload.name).stem if upload else "резюме"
    normalizer, matcher = load_tools(_data_stamp())
    embed = load_embedder() if semantic else None

    if go_one:
        if not vac_text.strip():
            st.error("Вставьте текст вакансии.")
            st.stop()
        title = next((ln.strip() for ln in vac_text.splitlines() if ln.strip()), "Вакансия")[:120]
        meta = {"vacancy_0": {"title": title}}
        with st.spinner("Считаю…"):
            res = run([(rid, text)], [("vacancy_0", vac_text)], normalizer, matcher,
                      vacancy_meta=meta, weights=weights, embed=embed)
        n_vac = 1
        target = tab_one
    else:
        index = load_index(str(ROOT / index_path), _data_stamp())
        meta = {it["vacancy_id"]: it["meta"] for it in index["items"]}
        stats = {}
        with st.spinner("Сопоставляю с вакансиями…"):
            res = run([(rid, text)], [], normalizer, matcher, vacancy_meta=meta, weights=weights,
                      embed=embed, index=index, stats=stats)
        n_vac = len(index["items"])
        target = tab_all
        if stats.get("retrieved") is not None:
            target.caption(f"Индекс: {stats['retrieved']} из {stats['total']} вакансий имеют общие "
                           f"навыки с резюме и оценены.")

    res = sorted(res, key=lambda r: -r["rank_score"])
    if only_ok:
        res = [r for r in res if r["status"] == "priority"]
    recs = res[:top_n]
    with target:
        if not recs:
            st.info("Ничего не найдено с такими фильтрами.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.metric("Навыков в резюме", len(recs[0]["candidate_skills"]))
            k2.metric("«Подходит»", sum(r["status"] == "priority" for r in res))
            k3.metric("Лучшая оценка M", f"{max(r['match_score'] for r in recs):.2f}")
            show_report(rid, recs, n_vac, meta)
            st.download_button("Скачать JSON (контракт для модулей 2 и 3)",
                               "\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in recs),
                               file_name=f"{rid}_matches.jsonl", mime="application/json")
