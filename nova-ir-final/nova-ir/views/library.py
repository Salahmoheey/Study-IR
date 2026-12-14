"""Lecture library: upload / manage lecture files, see what was indexed, calibrate the threshold."""

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ui_components as ui
from lecture_loader import SUPPORTED_EXTENSIONS, _load_ocr_cache, list_material_files
from state import MATERIALS_DIR, lecture_search

ICONS = {".pdf": "📕", ".pptx": "📙", ".docx": "📘", ".txt": "📄", ".md": "📄"}


def _calibration(ls):
    cal = json.load(open(os.path.join("data", "lecture_calibration.json"), encoding="utf-8"))
    rows = [(q, ls.best_confidence(q), 1) for q in cal["in_domain"]] + \
           [(q, ls.best_confidence(q), 0) for q in cal["out_of_domain"]]
    return pd.DataFrame(rows, columns=["question", "confidence", "in_lectures"])


def render() -> None:
    ui.page_header("📚", "Lecture library",
                   "The course material the assistant searches first. Drop new files here and they are indexed automatically.")
    os.makedirs(MATERIALS_DIR, exist_ok=True)
    ls, errors, chunks = lecture_search()
    files = list_material_files(MATERIALS_DIR)

    words = sum(len(c["text"].split()) for c in chunks)
    ocr_pages = sum(len(_load_ocr_cache(p)) for p in files if p.lower().endswith(".pdf"))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ui.kpi("Lecture files", len(files))
    with c2:
        ui.kpi("Indexed pages", f"{len(chunks):,}")
    with c3:
        ui.kpi("Words", f"{words:,}")
    with c4:
        ui.kpi("OCR'd slides", ocr_pages, "pictures converted to text")

    st.markdown("### Add lectures")
    uploads = st.file_uploader("PDF, PPTX, DOCX, TXT or MD", accept_multiple_files=True,
                               type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], label_visibility="collapsed")
    if uploads and st.button("📥 Save and index", type="primary"):
        for up in uploads:
            with open(os.path.join(MATERIALS_DIR, os.path.basename(up.name)), "wb") as f:
                f.write(up.getbuffer())
        st.toast(f"Saved {len(uploads)} file(s)", icon="✅")
        st.rerun()

    st.markdown("### Indexed files")
    counts = {}
    for c in chunks:
        counts[c["source"]] = counts.get(c["source"], 0) + 1
    if not files:
        st.info("No lecture files yet.")
    for path in files:
        name = os.path.basename(path)
        ext = os.path.splitext(name)[1].lower()
        a, b, d, e = st.columns([6, 2, 1.4, 1])
        with a:
            bad = f" {ui.chip('unreadable', 'bad')}" if name in errors else ""
            st.markdown(f"<div class='nv-card' style='margin:0;padding:10px 14px'>{ICONS.get(ext, '📄')} "
                        f"<b>{ui.esc(name)}</b>{bad}</div>", unsafe_allow_html=True)
            if name in errors:
                st.caption(errors[name])
        b.markdown(f"<div style='padding-top:10px'>{ui.chip(str(counts.get(name, 0)) + ' pages', 'accent')}</div>",
                   unsafe_allow_html=True)
        with open(path, "rb") as f:
            d.download_button("⬇️", f.read(), file_name=name, key=f"lib_dl_{name}", help="Download")
        if e.button("🗑️", key=f"lib_del_{name}", help="Delete this lecture"):
            os.remove(path)
            st.rerun()

    st.markdown("### Routing calibration")
    st.caption("How well does the confidence score tell apart questions the lectures cover from questions they do not? "
               "Questions are in `data/lecture_calibration.json` (edit them to test your own).")
    if st.button("▶️ Run calibration on the current lectures"):
        df = _calibration(ls)
        pos, neg = df[df.in_lectures == 1].confidence.values, df[df.in_lectures == 0].confidence.values
        auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
        ths = np.round(np.arange(0.10, 0.80, 0.05), 2)
        acc = pd.DataFrame({"threshold": ths, "accuracy": [
            (np.sum(pos >= t) + np.sum(neg < t)) / len(df) for t in ths]})
        best = acc.loc[acc.accuracy.idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("AUC", f"{auc:.3f}", help="1.0 = lecture questions always score above the others")
        k2.metric("Best threshold", f"{best.threshold:.2f}")
        k3.metric("Accuracy there", f"{best.accuracy:.1%}")
        st.altair_chart(alt.Chart(acc).mark_line(point=True, color="#818CF8").encode(
            x=alt.X("threshold:Q", title="threshold"), y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0.5, 1]),
                                                                 axis=alt.Axis(format="%"))).properties(height=240),
            use_container_width=True)
        st.dataframe(df.sort_values("confidence", ascending=False), hide_index=True, use_container_width=True,
                     column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1),
                                    "in_lectures": st.column_config.CheckboxColumn("covered by lectures")})
