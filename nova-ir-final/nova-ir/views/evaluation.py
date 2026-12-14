"""Step 9: evaluate on judged queries: precision, recall, P@k, MAP, MRR."""

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui_components as ui
from evaluator import evaluate_engine, retrieved_ranking
from preprocessing import STEMMER_LABELS
from state import cisi_data, crawled_docs, get_cfg, get_engine

JUDGE_PATH = os.path.join("data", "web_judgments.json")
METRICS = [("precision_at_k", "P@{k}"), ("recall_at_k", "Recall@{k}"), ("precision", "Precision (all retrieved)"),
           ("recall", "Recall (all retrieved)"), ("f1", "F1"), ("map", "MAP"), ("mrr", "MRR")]


def _cfg_key():
    c = get_cfg()
    return (c["stemmer"], c["stops"], c.get("alnum", True), c["fields_name"], c.get("k1", 1.5), c.get("b", 0.75))


@st.cache_data(show_spinner="Running every judged query…")
def _run_cisi(cfg_key, k: int):
    _, queries, relevance = cisi_data()
    out = {}
    for model in ("TF-IDF", "BM25"):
        out[model] = evaluate_engine(get_engine("cisi", model), queries, relevance, k)
    return out


def _metric_table(res: dict, k: int) -> pd.DataFrame:
    rows = []
    for key, label in METRICS:
        a, b = res["TF-IDF"][0][key], res["BM25"][0][key]
        rows.append({"Metric": label.format(k=k), "TF-IDF": round(a, 4), "BM25": round(b, 4),
                     "Δ BM25 − TF-IDF": round(b - a, 4)})
    return pd.DataFrame(rows)


def _cisi_tab() -> None:
    docs, queries, relevance = cisi_data()
    cfg = get_cfg()
    k = st.segmented_control("Cutoff k", [5, 10, 20], default=10, key="ev_k") or 10
    judged_n = sum(1 for q in queries if relevance.get(str(q["id"])))
    st.caption(f"{judged_n} judged queries · {sum(len(v) for v in relevance.values()):,} relevance judgments · engine settings: "
               f"{STEMMER_LABELS[cfg['stemmer']]}, stop words {'removed' if cfg['stops'] else 'kept'}, fields {cfg['fields_name']}")
    res = _run_cisi(_cfg_key(), k)
    tf, bm = res["TF-IDF"][0], res["BM25"][0]

    cols = st.columns(4)
    for col, (key, label) in zip(cols, [("map", "MAP"), ("mrr", "MRR"), ("precision_at_k", f"P@{k}"), ("recall_at_k", f"Recall@{k}")]):
        with col:
            d = bm[key] - tf[key]
            ui.kpi(label, f"{tf[key]:.4f}", "TF-IDF (required model)", f"BM25 {bm[key]:.4f}  ({d:+.4f})", up=d >= 0)

    st.markdown("##### All measures")
    table = _metric_table(res, k)
    st.dataframe(table, hide_index=True, use_container_width=True)
    long = table.melt(id_vars="Metric", value_vars=["TF-IDF", "BM25"], var_name="Model", value_name="Value")
    long = long[~long.Metric.str.contains("all retrieved|F1")]
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("Metric:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Model:N", y=alt.Y("Value:Q", title=None),
        color=alt.Color("Model:N", scale=alt.Scale(domain=["TF-IDF", "BM25"], range=["#818CF8", "#34D399"]))).properties(height=300),
        use_container_width=True)
    st.caption("Precision and recall over *all* retrieved documents are shown in the table: CISI queries are long, so almost every "
               "document matches a word and recall is high while precision is low. That is why P@k, MAP and MRR are the useful numbers.")

    st.markdown("##### Query by query")
    a = res["TF-IDF"][1][["Query ID", "Query", "Relevant", "AP", "RR"]].rename(columns={"AP": "AP (TF-IDF)", "RR": "RR (TF-IDF)"})
    b = res["BM25"][1][["Query ID", "AP", "RR"]].rename(columns={"AP": "AP (BM25)", "RR": "RR (BM25)"})
    per = a.merge(b, on="Query ID")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(per, hide_index=True, use_container_width=True, height=330,
                     column_config={c: st.column_config.ProgressColumn(c, min_value=0, max_value=1) for c in per.columns if c.startswith(("AP", "RR"))})
    with right:
        wins = int((per["AP (BM25)"] > per["AP (TF-IDF)"]).sum())
        ties = int((per["AP (BM25)"] == per["AP (TF-IDF)"]).sum())
        st.altair_chart(alt.Chart(per).mark_circle(size=70, opacity=.75, color="#C084FC").encode(
            x=alt.X("AP (TF-IDF):Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("AP (BM25):Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=["Query ID", "AP (TF-IDF)", "AP (BM25)"]).properties(height=300), use_container_width=True)
        st.caption(f"Above the diagonal = BM25 better. BM25 wins {wins} queries, TF-IDF wins {len(per) - wins - ties}, ties {ties}.")

    st.markdown("##### Look inside one query")
    qid = st.selectbox("Query", [f"{q['id']} · {q['query'][:100]}" for q in queries if relevance.get(str(q["id"]))])
    q = next(q for q in queries if str(q["id"]) == qid.split(" · ")[0])
    rel = set(relevance[str(q["id"])])
    model = st.segmented_control("Model", ["TF-IDF", "BM25"], default="TF-IDF", key="ev_model") or "TF-IDF"
    engine = get_engine("cisi", model)
    ranked = retrieved_ranking(engine, q["query"])
    st.markdown(f"> {q['query']}")
    pos = [i + 1 for i, d in enumerate(ranked) if d in rel]
    st.markdown(f"{ui.chip(f'{len(rel)} relevant documents', 'accent')} {ui.chip('first relevant at rank ' + str(pos[0]) if pos else 'none retrieved', 'ok' if pos else 'bad')} "
                f"{ui.chip('relevant ranks: ' + ', '.join(map(str, pos[:12])) + (' …' if len(pos) > 12 else ''))}", unsafe_allow_html=True)
    rows = [{"rank": i + 1, "relevant": "✅" if d in rel else "", "doc": d, "title": engine.by_id[d]["title"][:90]}
            for i, d in enumerate(ranked[:15])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


# ------------------------------------------------------------- crawled pages ----
def _load_judgments() -> dict:
    if os.path.exists(JUDGE_PATH):
        return json.load(open(JUDGE_PATH, encoding="utf-8"))
    return {"queries": [], "relevance": {}}


def _save_judgments(data: dict) -> None:
    with open(JUDGE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def _crawled_tab() -> None:
    docs = crawled_docs()
    if not docs:
        st.info("Crawl some pages first (Step 1).")
        return
    data = _load_judgments()
    judged = [q for q in data["queries"] if data["relevance"].get(str(q["id"]))]
    st.markdown(f"Judge queries on **your own crawled collection**: pool the top results of both models, tick the pages that "
                f"really answer the query, and the metrics are computed from your judgments. "
                f"{ui.chip(f'{len(judged)} / 10 queries judged', 'ok' if len(judged) >= 10 else 'warn')}", unsafe_allow_html=True)

    new_q = st.text_input("Add a test query", placeholder="e.g. bm25 ranking library", key="judge_new")
    if st.button("➕ Add query") and new_q.strip():
        nid = max([q["id"] for q in data["queries"]] + [0]) + 1
        data["queries"].append({"id": nid, "query": new_q.strip()})
        _save_judgments(data)
        st.rerun()

    if data["queries"]:
        labels = [f"{q['id']} · {q['query']}  ({len(data['relevance'].get(str(q['id']), []))} relevant)" for q in data["queries"]]
        pick = st.selectbox("Judge this query", labels)
        q = data["queries"][labels.index(pick)]
        tf, bm = get_engine("crawled", "TF-IDF"), get_engine("crawled", "BM25")
        r_tf, r_bm = retrieved_ranking(tf, q["query"]), retrieved_ranking(bm, q["query"])
        current = set(data["relevance"].get(str(q["id"]), []))
        pool = list(dict.fromkeys(r_tf[:10] + r_bm[:10] + sorted(current)))      # keep pages judged earlier
        table = pd.DataFrame([{"relevant": d in current, "id": d, "title": tf.by_id[d]["title"],
                               "TF-IDF rank": r_tf.index(d) + 1 if d in r_tf else None,
                               "BM25 rank": r_bm.index(d) + 1 if d in r_bm else None,
                               "summary": tf.by_id[d]["text"][:160]} for d in pool])
        edited = st.data_editor(table, hide_index=True, use_container_width=True, key=f"judge_{q['id']}",
                                disabled=["id", "title", "TF-IDF rank", "BM25 rank", "summary"],
                                column_config={"relevant": st.column_config.CheckboxColumn("relevant?")})
        c1, c2 = st.columns([1, 1])
        if c1.button("💾 Save judgments", type="primary"):
            data["relevance"][str(q["id"])] = [int(i) for i in edited[edited.relevant].id]
            _save_judgments(data)
            st.toast("Saved", icon="✅")
            st.rerun()
        if c2.button("🗑️ Delete this query"):
            data["queries"] = [x for x in data["queries"] if x["id"] != q["id"]]
            data["relevance"].pop(str(q["id"]), None)
            _save_judgments(data)
            st.rerun()

    if judged:
        st.markdown("##### Results on your judged queries")
        k = st.segmented_control("Cutoff k", [5, 10], default=10, key="ev_k2") or 10
        out = {m: evaluate_engine(get_engine("crawled", m), judged, data["relevance"], k) for m in ("TF-IDF", "BM25")}
        st.dataframe(_metric_table(out, k), hide_index=True, use_container_width=True)
        st.caption("Pooling (as in TREC): the top 10 of each model, plus pages you judged before, are shown. Pages nobody judged count as not relevant.")


def render() -> None:
    ui.page_header("📊", "Evaluation", "Judge the engine on test queries with known relevant documents: precision, recall, P@k, MAP and MRR.",
                   "Step 9")
    t1, t2 = st.tabs(["CISI benchmark (76 judged queries)", "My crawled pages (judge your own queries)"])
    with t1:
        _cisi_tab()
    with t2:
        _crawled_tab()
