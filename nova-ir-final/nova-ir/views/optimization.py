"""Step 10: compare settings and keep the best one."""

import os

import altair as alt
import pandas as pd
import streamlit as st

import ui_components as ui
from optimizer import best_config, run_optimization
from state import cisi_data, set_cfg

CSV = os.path.join("data", "cisi", "optimization_results.csv")
BASELINE = dict(Model="TF-IDF", Stemming="Porter stemmer", **{"Stop words": "removed", "Fields": "title + author + text",
                                                                  "Tokens": "letters + digits"})


def _baseline_row(df: pd.DataFrame):
    m = (df.Model == "TF-IDF") & (df.Stemming == "Porter stemmer") & (df["Stop words"] == "removed") & \
        (df.Fields == "title + author + text") & (df.Tokens == "letters + digits")
    return df[m].iloc[0] if m.any() else None


def render() -> None:
    ui.page_header("🔧", "Optimization", "Compare stemming, stop words, indexed fields and BM25 parameters, then keep the best setting.",
                   "Step 10")
    docs, queries, relevance = cisi_data()
    if st.button("▶️ Re-run all experiments (about a minute)"):
        bar, log = st.progress(0.0), st.empty()
        df = run_optimization(docs, queries, relevance, 10, lambda p, m: (bar.progress(p), log.caption(m)))
        df.to_csv(CSV, index=False)
        bar.empty(), log.empty()
        st.toast("Experiments finished", icon="✅")
    if not os.path.exists(CSV):
        st.info("Run the experiments to see the comparison.")
        return
    df = pd.read_csv(CSV)
    best, base = df.iloc[0], _baseline_row(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Settings compared", len(df), "on 76 judged queries")
    with c2:
        ui.kpi("Course default", f"{base['MAP']:.4f}" if base is not None else "—", "TF-IDF · Porter · stop words removed")
    with c3:
        gain = best["MAP"] - base["MAP"] if base is not None else 0
        ui.kpi("Best MAP", f"{best['MAP']:.4f}", f"{best['Model']} · {best['Stemming']}", f"{gain:+.4f} vs course default")
    with c4:
        ui.kpi("Best MRR", f"{best['MRR']:.4f}", f"P@10 {best['P@10']:.3f} · R@10 {best['R@10']:.3f}")

    st.success(f"🏆 **Best setting:** {best['Model']} · {best['Stemming']} · stop words {best['Stop words']} · "
               f"fields *{best['Fields']}* · tokens {best['Tokens']}" + (f" · k1={best['k1']}, b={best['b']}" if best['Model'] == 'BM25' else ""))
    if st.button("✅ Use the best setting in the search engine", type="primary"):
        cfg = best_config(df)
        set_cfg(stemmer=cfg["stemmer"], stops=cfg["stops"], alnum=cfg["alnum"], fields_name=cfg["fields_name"], k1=cfg["k1"], b=cfg["b"])
        st.session_state["model_pref"] = cfg["model"]
        st.toast("Applied. The Search and Evaluation pages now use it.", icon="✅")

    st.markdown("### What each setting changes")
    st.caption("For each value, the best MAP reached by any configuration that uses it (bars do not start at zero, read the numbers).")
    factors = ["Model", "Stemming", "Stop words", "Fields", "Tokens"]
    cols = st.columns(2)
    for i, f in enumerate(factors):
        g = df.groupby(f, as_index=False)["MAP"].max().sort_values("MAP", ascending=False)
        with cols[i % 2]:
            st.markdown(f"**{f}**")
            st.altair_chart(ui.hbar(g, f, "MAP"), use_container_width=True)

    st.markdown("### All configurations")
    flt = st.segmented_control("Show", ["All", "TF-IDF", "BM25"], default="All", key="opt_filter") or "All"
    view = df if flt == "All" else df[df.Model == flt]
    st.dataframe(view, hide_index=True, use_container_width=True, height=420,
                 column_config={"MAP": st.column_config.ProgressColumn("MAP", min_value=0.15, max_value=0.25, format="%.4f"),
                                "MRR": st.column_config.ProgressColumn("MRR", min_value=0.5, max_value=0.75, format="%.4f")})
