"""
Nova IR - course project: build your own search engine (CS418).

    streamlit run app.py
"""

import streamlit as st
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import ui_components as ui

st.set_page_config(page_title="Nova IR · Search Engine Lab", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()
ui.sidebar_brand()

from views import (assistant, crawler_page, evaluation, home, lab, library,  # noqa: E402
                   optimization, search)

pages = {
    "home": st.Page(lambda: home.render(pages), title="Overview", icon="🏠", url_path="overview", default=True),
    "ask": st.Page(assistant.render, title="Ask the course", icon="💬", url_path="ask"),
    "library": st.Page(library.render, title="Lecture library", icon="📚", url_path="library"),
    "crawl": st.Page(crawler_page.render, title="1 · Crawl the web", icon="🕷️", url_path="crawl"),
    "lab": st.Page(lab.render, title="2-3 · Preprocess & index", icon="🧬", url_path="index-lab"),
    "search": st.Page(search.render, title="4-8 · Search engine", icon="🔎", url_path="search"),
    "eval": st.Page(evaluation.render, title="9 · Evaluation", icon="📊", url_path="evaluation"),
    "opt": st.Page(optimization.render, title="10 · Optimization", icon="🔧", url_path="optimization"),
}

nav = st.navigation({
    "Start": [pages["home"]],
    "Course assistant": [pages["ask"], pages["library"]],
    "Search engine · 10 steps": [pages["crawl"], pages["lab"], pages["search"]],
    "Evaluate & improve": [pages["eval"], pages["opt"]],
})
nav.run()
