"""Steps 2-3: preprocessing pipeline, inverted index, Boolean retrieval, term-document matrix."""

import altair as alt
import pandas as pd
import streamlit as st

import ui_components as ui
from boolean_search import search_inverted, search_matrix
from inverted_index import InvertedIndex, TermDocumentMatrix
from preprocessing import STEMMER_CHOICES, STEMMER_LABELS, Preprocessor
from state import COLLECTIONS, collection_docs, get_cfg, get_engine

SAMPLE_TEXT = "Information retrieval systems help users find relevant documents. The runners were running quickly, studies show!"
MINI = """Chicken with rice and garlic
Tomato pasta with cheese
Cheese with garlic
Chicken with tomato
Rice with garlic and tomato"""
MAX_MATRIX_CELLS = 15_000_000


def _tab_preprocess() -> None:
    text = st.text_area("Text", SAMPLE_TEXT, height=90)
    stemmer = st.segmented_control("Stemmer", STEMMER_CHOICES, default="porter", format_func=STEMMER_LABELS.get) or "porter"
    stops = st.toggle("Remove stop words (NLTK English list)", value=True)
    pre = Preprocessor(stemmer, stops)
    stages = pre.steps(text)
    for name, toks in stages.items():
        st.markdown(f"**{name}** &nbsp; {ui.chip(str(len(toks)) + ' tokens')}", unsafe_allow_html=True)
        st.code("  ".join(toks) if toks else "(nothing left)", language=None)

    st.markdown("##### Stemmers side by side")
    words = [w for w in stages["3. stop words removed"]]
    rows = []
    pres = {s: Preprocessor(s, stops) for s in STEMMER_CHOICES}
    for w in dict.fromkeys(words):
        rows.append({"word": w, **{STEMMER_LABELS[s]: pres[s].normalize_word(w) for s in STEMMER_CHOICES}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Porter is the course default for IR. Lancaster is the most aggressive; the lemmatizer returns real words.")


def _tab_index() -> None:
    avail = [k for k in COLLECTIONS if collection_docs(k)]
    coll = st.segmented_control("Collection", avail, default=avail[0], format_func=COLLECTIONS.get, key="lab_coll") or avail[0]
    engine = get_engine(coll, "TF-IDF")
    idx = engine.index
    s = idx.stats()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui.kpi("Documents", f"{s['documents']:,}")
    with k2:
        ui.kpi("Dictionary terms", f"{s['terms']:,}", engine.pre.label)
    with k3:
        ui.kpi("Postings", f"{s['postings']:,}", f"{s['tokens']:,} tokens")
    with k4:
        ui.kpi("Matrix cells", f"{s['matrix_cells']:,}", f"only {s['matrix_ones_pct']}% are 1s")
    st.caption("Section 6: the term-document matrix is almost all zeros, the inverted index stores only the ones.")

    top = pd.DataFrame(s["top_df"], columns=["term", "df"])
    st.markdown("##### The 10 terms with the highest document frequency")
    st.altair_chart(alt.Chart(top).mark_bar(color="#818CF8", cornerRadiusEnd=6).encode(
        x=alt.X("df:Q", title="documents containing the term"), y=alt.Y("term:N", sort="-x", title=None)).properties(height=280),
        use_container_width=True)

    st.markdown("##### Look up a term")
    term_in = st.text_input("Term", placeholder="e.g. retrieval (it is preprocessed like the documents)", key="lab_term")
    if term_in.strip():
        toks = engine.pre.process(term_in)
        if not toks:
            st.warning("That word is a stop word and is not indexed.")
        for t in toks[:1]:
            plist = idx.postings.get(t, [])
            st.markdown(f"`{t}` → df = **{len(plist)}**" + (f", idf = **{engine.idf[t]:.3f}**" if t in engine.idf else ""))
            rows = [{"doc_id": d, "tf": tf, "title": engine.by_id[d].get("title", "")[:90]} for d, tf in plist[:50]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    with st.expander("Browse the whole dictionary"):
        df = pd.DataFrame({"term": list(idx.df), "df": list(idx.df.values())})
        df["idf"] = df.term.map(engine.idf).round(3)
        st.dataframe(df.sort_values("df", ascending=False), hide_index=True, use_container_width=True, height=320)


def _tab_boolean() -> None:
    avail = [k for k in COLLECTIONS if collection_docs(k)]
    coll = st.segmented_control("Collection", avail, default=avail[0], format_func=COLLECTIONS.get, key="bool_coll") or avail[0]
    engine = get_engine(coll, "TF-IDF")
    st.caption("Operators: AND · OR · NOT · parentheses. Example: `(search OR retrieval) AND index AND NOT web`")
    q = st.text_input("Boolean query", value="python AND scraping" if coll == "crawled" else "index AND query", key="bool_q")
    if not q.strip():
        return
    try:
        ids, trace = search_inverted(engine.index, q, engine.pre)
    except ValueError as e:
        st.error(f"Could not parse the query: {e}")
        return
    st.markdown(f"**{len(ids)} matching documents** (no ranking: a document either matches or not)")
    with st.expander("Merge steps (inverted index, rarest term first)", expanded=True):
        st.code("\n".join(trace), language=None)
    cells = engine.index.num_docs * len(engine.index.postings)
    if cells <= MAX_MATRIX_CELLS:
        matrix = TermDocumentMatrix(engine.docs_tokens)
        m_ids, _ = search_matrix(matrix, q, engine.pre)
        st.markdown(f"Term-document matrix ({len(matrix.terms):,} × {len(matrix.doc_ids):,}) gives "
                    f"{'the **same** result ✅' if m_ids == ids else '**a different** result ⚠️'}")
    for d in ids[:25]:
        doc = engine.by_id[d]
        url = doc.get("url", "")
        title = f"[{doc['title']}]({url})" if url else doc["title"]
        st.markdown(f"- `{d}` · {title}")
    if len(ids) > 25:
        st.caption(f"… and {len(ids) - 25} more")


def _tab_mini() -> None:
    st.caption("Type one document per line, exactly like the section exercises. See the incidence matrix (Section 5) "
               "and the inverted index (Section 6) side by side.")
    text = st.text_area("Documents (one per line)", MINI, height=140)
    c1, c2 = st.columns(2)
    stem = c1.toggle("Apply stemming", value=False)
    stops = c2.toggle("Remove stop words", value=True)
    pre = Preprocessor("porter" if stem else "none", stops)
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return
    toks = {i + 1: pre.process(l) for i, l in enumerate(lines)}
    matrix, index = TermDocumentMatrix(toks), InvertedIndex(toks)
    st.markdown("##### Term-document incidence matrix (Section 5)")
    st.dataframe(pd.DataFrame(matrix.binary, index=matrix.terms, columns=[f"D{d}" for d in matrix.doc_ids]),
                 use_container_width=True)
    st.markdown("##### Inverted index (Section 6): term · df · postings")
    st.dataframe(pd.DataFrame([{"term": t, "df": index.df[t], "postings": " → ".join(f"{d}:{tf}" for d, tf in index.postings[t])}
                               for t in index.dictionary]), hide_index=True, use_container_width=True)
    q = st.text_input("Boolean query", "garlic AND NOT chicken", key="mini_q")
    try:
        a, ta = search_inverted(index, q, pre)
        b, tb = search_matrix(matrix, q, pre)
        st.success(f"Inverted index → {a}   |   Matrix → {b}   {'✅ same answer' if a == b else '⚠️ differ'}")
        l, r = st.columns(2)
        l.code("\n".join(ta), language=None)
        r.code("\n".join(tb), language=None)
    except ValueError as e:
        st.error(str(e))


def render() -> None:
    ui.page_header("🧬", "Preprocess & index", "How raw text becomes tokens, and how tokens become a searchable inverted index.",
                   "Steps 2-3")
    t1, t2, t3, t4 = st.tabs(["Preprocessing", "Inverted index", "Boolean search", "Mini lab (section examples)"])
    with t1:
        _tab_preprocess()
    with t2:
        _tab_index()
    with t3:
        _tab_boolean()
    with t4:
        _tab_mini()
