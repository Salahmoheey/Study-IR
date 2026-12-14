"""Steps 4-8: query -> TF-IDF vector -> cosine with every document -> rank -> top X."""

import time

import pandas as pd
import streamlit as st

import ui_components as ui
from collections_io import field_presets
from preprocessing import STEMMER_CHOICES, STEMMER_LABELS
from state import COLLECTIONS, collection_docs, get_cfg, get_engine, set_cfg

EXAMPLES = {
    "crawled": ["bm25 ranking", "web scraping html parser", "stemming and tokenization", "vector similarity search"],
    "cisi": ["information retrieval evaluation", "automatic indexing of documents", "library catalog systems"],
    "lectures": ["cranfield paradigm", "spider trap", "cosine similarity", "inverted index"],
}


def render() -> None:
    ui.page_header("🔎", "Search engine",
                   "Preprocess the query like the documents, build its TF-IDF vector, score every document with cosine "
                   "similarity, rank them and return the top X.", "Steps 4-8")
    cfg = get_cfg()
    available = [k for k in COLLECTIONS if collection_docs(k)]
    c1, c2, c3 = st.columns([4, 2, 1])
    with c1:
        coll = st.segmented_control("Collection", available, default=available[0], format_func=COLLECTIONS.get,
                                    key="s_coll") or available[0]
    with c2:
        model = st.segmented_control("Ranking model", ["TF-IDF", "BM25"], default=st.session_state.get("model_pref", "TF-IDF"),
                                     key="s_model", help="TF-IDF + cosine is the required model; BM25 is the bonus.") or "TF-IDF"
    with c3:
        top_x = st.number_input("Top X", 1, 50, 10, key="s_topx")

    presets = field_presets(collection_docs(coll))
    with st.expander("⚙️ Preprocessing & fields (Steps 2 and 10 settings)"):
        a, b, c = st.columns(3)
        stemmer = a.selectbox("Stemming", STEMMER_CHOICES, index=STEMMER_CHOICES.index(cfg["stemmer"]),
                              format_func=STEMMER_LABELS.get)
        stops = b.toggle("Remove stop words", value=cfg["stops"])
        names = list(presets)
        fields_name = c.selectbox("Indexed fields", names,
                                  index=names.index(cfg["fields_name"]) if cfg["fields_name"] in names else names.index("title + text"))
        alnum = st.toggle("Keep tokens with digits (bm25, python3…)", value=cfg.get("alnum", True),
                          help="Off = the exact Section 2 recipe (isalpha): only purely alphabetic tokens are kept.")
        k1, bb = cfg.get("k1", 1.5), cfg.get("b", 0.75)
        if model == "BM25":
            d, e = st.columns(2)
            k1 = d.slider("k1", 0.5, 3.0, float(k1), 0.1)
            bb = e.slider("b", 0.0, 1.0, float(bb), 0.05)
        set_cfg(stemmer=stemmer, stops=stops, alnum=alnum, fields_name=fields_name, k1=k1, b=bb)
    engine = get_engine(coll, model)

    st.session_state.setdefault("s_query", "")
    ex = EXAMPLES[coll]
    chips = st.columns(len(ex))
    for i, q in enumerate(ex):
        chips[i].button(q, key=f"ex_{coll}_{i}", use_container_width=True,
                        on_click=lambda q=q: st.session_state.__setitem__("s_query", q))
    query = st.text_input("Your query", key="s_query", placeholder="Type a query and press Enter",
                          label_visibility="collapsed")
    if not query.strip():
        st.caption(f"Searching {len(engine.documents):,} documents · {len(engine.index.postings):,} index terms · {engine.pre.label}")
        return

    t0 = time.perf_counter()
    results = engine.search(query, int(top_x))
    ms = (time.perf_counter() - t0) * 1000
    st.markdown(f"**{len(results)} results** &nbsp;·&nbsp; {ui.chip(f'{ms:.1f} ms', 'accent')} "
                f"{ui.chip(engine.name)} {ui.chip(engine.pre.label)}", unsafe_allow_html=True)

    if model == "TF-IDF":
        q = engine.query_vector(query)
        raw = engine.pre.process(query)
        unknown = sorted({t for t in raw if t not in engine.idf})
        with st.expander("🧮 Step 5 · the query vector"):
            st.markdown(f"After preprocessing: `{raw}`")
            if q:
                st.dataframe(pd.DataFrame([{"term": t, "df": engine.index.df[t], "idf = log10(N/df)": round(engine.idf[t], 3),
                                            "w = (1+log10 tf)·idf": round(w, 3)} for t, w in q.items()]),
                             hide_index=True, use_container_width=True)
            if unknown:
                st.caption(f"Not in the index (ignored): {', '.join(unknown)}")
    if not results:
        st.warning("No document contains any of the query words. Try different words.")
        return
    for r in results:
        ui.result_card(r)
        if model == "TF-IDF":
            with st.expander(f"Show the math · result {r['rank']}"):
                ex_ = engine.explain(query, r["id"])
                st.dataframe(pd.DataFrame(ex_["rows"]), hide_index=True, use_container_width=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Σ w(q)·w(d)", f"{ex_['dot']:.4f}")
                m2.metric("|q|", f"{ex_['q_norm']:.4f}")
                m3.metric("|d|", f"{ex_['d_norm']:.4f}")
                m4.metric("cosine", f"{ex_['cosine']:.4f}")
