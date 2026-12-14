"""Overview page: the 10 required steps, live status, and a quick search."""

import os

import pandas as pd
import streamlit as st

import ui_components as ui
from collections_io import CRAWLED_PATH
from state import crawled_docs, get_cfg, get_engine, lecture_search
from preprocessing import STEMMER_LABELS

OPT_CSV = os.path.join("data", "cisi", "optimization_results.csv")

STEPS = [
    (1, "Gather documents", "Crawler with requests + BeautifulSoup · 100+ pages → documents.json", "crawl"),
    (2, "Preprocess the text", "Tokenize · lowercase · stop words · stemming", "lab"),
    (3, "Build an inverted index", "term → {doc_id: tf}, sorted postings, Boolean merges", "lab"),
    (4, "Represent documents as vectors", "TF-IDF  w = (1 + log tf) × log(N / df)", "search"),
    (5, "Process the query", "Same preprocessing → TF-IDF query vector", "search"),
    (6, "Calculate the similarity", "Cosine similarity with every document (BM25 = bonus)", "search"),
    (7, "Rank the documents", "Sort by decreasing similarity score", "search"),
    (8, "Return the top X results", "Rank · score · title · URL · snippet", "search"),
    (9, "Evaluate the system", "Precision · recall · P@k · MAP · MRR on judged queries", "eval"),
    (10, "Optimize the engine", "Compare stemming, stop words, fields, BM25 k1/b", "opt"),
]


def render(pages: dict) -> None:
    ls, _, _ = lecture_search()
    docs = crawled_docs()
    ui.hero(
        "Build your own search engine",
        "A complete information-retrieval project: a crawler, an inverted index, TF-IDF + cosine ranking, "
        "evaluation and optimization, plus a course assistant that answers from your lectures first and "
        "falls back to the web when they do not cover the question.",
        [ui.chip("CS418 · Information Retrieval", "accent"), ui.chip("10 / 10 steps", "ok"),
         ui.chip("Lectures-first assistant", "ok"), ui.chip("TF-IDF · BM25", "")])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Crawled pages", f"{len(docs):,}", "data/documents.json")
    with c2:
        ui.kpi("Lecture pages", f"{len(ls.docs):,}", f"{len(ls.sources)} lecture files")
    with c3:
        ui.kpi("CISI documents", "1,460", "76 judged queries")
    with c4:
        best = pd.read_csv(OPT_CSV).iloc[0] if os.path.exists(OPT_CSV) else None
        ui.kpi("Best MAP found", f"{best['MAP']:.4f}" if best is not None else "—",
               f"{best['Model']} · {best['Stemming']}" if best is not None else "run Step 10")

    st.markdown("### Quick search")
    q = st.text_input("Search the crawled pages", placeholder="e.g. bm25 ranking library, web scraping, stemming",
                      label_visibility="collapsed", key="home_q")
    if q.strip() and docs:
        for r in get_engine("crawled", "TF-IDF").search(q, 3):
            ui.result_card(r)
        st.page_link(pages["search"], label="Open the full search engine →", icon="🔎")

    st.markdown("### The 10 required steps")
    done = {1: len(docs) >= 100, 10: os.path.exists(OPT_CSV)}
    for row in range(0, 10, 2):
        cols = st.columns(2)
        for col, (n, title, desc, target) in zip(cols, STEPS[row:row + 2]):
            ok = done.get(n, True)
            with col:
                st.markdown(
                    f"<div class='nv-step'><div class='n'>{n}</div><div style='flex:1'><b>{title}</b>"
                    f"<small>{desc}</small>{ui.chip('Done' if ok else 'Run it', 'ok' if ok else 'warn')}</div></div>",
                    unsafe_allow_html=True)
                st.page_link(pages[target], label="Open", icon="➡️")

    cfg = get_cfg()
    st.caption(f"Active engine settings: {STEMMER_LABELS[cfg['stemmer']]} · stop words "
               f"{'removed' if cfg['stops'] else 'kept'} · fields: {cfg['fields_name']}  "
               "(change them in the Search page or apply the best configuration in Step 10)")
