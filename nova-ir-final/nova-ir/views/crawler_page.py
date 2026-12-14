"""Step 1: crawl web pages into data/documents.json."""

import json
import os

import pandas as pd
import streamlit as st

import ui_components as ui
from collections_io import CRAWLED_PATH
from crawler import PRESETS, crawl
from state import crawled_docs

CODE = '''r = requests.get(url, timeout=10); r.raise_for_status()          # status check
soup = BeautifulSoup(r.content, "html.parser")
box = soup.select_one(link_container)                                # where the article links live
links = [urljoin(url, a["href"]) for a in box.find_all("a", href=True)]   # absolute, de-duplicated
...
text = " ".join(p.text.strip() for p in soup.find_all("p"))          # article text = its <p> tags
time.sleep(delay)                                                    # be polite'''


def render() -> None:
    ui.page_header("🕷️", "Crawl the web", "Gather the document collection with requests + BeautifulSoup and save it to documents.json.",
                   "Step 1")
    docs = crawled_docs()
    labels = {k: v["label"] for k, v in PRESETS.items()}
    labels["custom"] = "Custom site"

    st.markdown("### Crawler settings")
    choice = st.segmented_control("What to crawl", list(labels), default="pypi", format_func=lambda k: labels[k].split(" - ")[0]
                                  if k != "custom" else "Custom", key="crawl_preset")
    choice = choice or "pypi"
    st.caption(labels[choice])
    p = PRESETS.get(choice, {})
    with st.expander("Details", expanded=choice == "custom"):
        c1, c2 = st.columns(2)
        starts = c1.text_area("Start URLs (one per line)", "\n".join(p.get("start_urls", [])[:8]) if choice != "pypi"
                              else "(a seed list of 190+ PyPI package pages is built in)",
                              height=130, disabled=choice == "pypi")
        link_container = c2.text_input("CSS selector of the box with the links", p.get("link_container") or "")
        link_pattern = c2.text_input("Link must match (regex)", p.get("link_pattern") or "")
        content_container = c2.text_input("CSS selector of the article body", p.get("content_container") or "")
        follow = c1.toggle("Keep following links found in pages", value=bool(p.get("follow_links", False)))
    c1, c2, c3 = st.columns(3)
    max_pages = c1.slider("Pages to collect", 20, 300, 130, 10)
    delay = c2.slider("Delay between requests (s)", 0.2, 3.0, 0.5 if choice == "pypi" else 1.0, 0.1)
    min_words = c3.slider("Skip pages shorter than (words)", 20, 200, 60, 10)

    if st.button("🚀 Start crawling", type="primary"):
        start_urls = [u.strip() for u in starts.splitlines() if u.strip()] if choice == "custom" else p["start_urls"]
        if not start_urls:
            st.error("Add at least one start URL.")
            st.stop()
        bar, log = st.progress(0.0), st.empty()
        with st.status("Crawling… this takes a minute or two", expanded=False) as status:
            new = crawl(start_urls, max_pages=max_pages, delay=delay, follow_links=follow,
                        link_container=link_container or None, link_pattern=link_pattern or None,
                        content_container=content_container or None,
                        content_tags=p.get("content_tags"), prepend=p.get("prepend"),
                        title_suffix=p.get("title_suffix", ""), min_words=min_words,
                        progress=lambda n, m, u: (bar.progress(min(n / m, 1.0)), log.caption(f"[{n}/{m}] {u}")))
            status.update(label=f"Done: {len(new)} pages saved to {CRAWLED_PATH}", state="complete")
        if new:
            st.toast(f"Saved {len(new)} pages", icon="✅")
            st.rerun()
        else:
            st.error("No pages were collected. Check your internet connection and the selectors.")

    st.markdown("### Current collection")
    if not docs:
        st.info("No crawled pages yet. Start the crawler above.")
    else:
        words = [d.get("words") or len(d["text"].split()) for d in docs]
        sources = sorted({d.get("source", "") for d in docs})
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            ui.kpi("Pages", len(docs), "✅ at least 100" if len(docs) >= 100 else "⚠️ need 100+")
        with k2:
            ui.kpi("Total words", f"{sum(words):,}")
        with k3:
            ui.kpi("Average length", f"{sum(words) // len(words):,}", "words per page")
        with k4:
            ui.kpi("Sites", len(sources), ", ".join(sources[:2]))
        df = pd.DataFrame({"id": [d["id"] for d in docs], "title": [d["title"] for d in docs],
                           "url": [d["url"] for d in docs], "words": words})
        st.dataframe(df, hide_index=True, use_container_width=True, height=320,
                     column_config={"url": st.column_config.LinkColumn("url"),
                                    "words": st.column_config.ProgressColumn("words", min_value=0, max_value=max(words), format="%d")})
        pick = st.selectbox("Preview a page", [f"{d['id']} · {d['title']}" for d in docs])
        d = docs[int(pick.split(" · ")[0]) - 1]
        st.markdown(f"<div class='nv-card'><b>{ui.esc(d['title'])}</b>"
                    f"<div style='font-size:.78rem;color:var(--nv-accent3);margin:2px 0 8px 0'>{ui.esc(d['url'])}</div>"
                    f"<div style='font-size:.92rem;line-height:1.55;opacity:.9'>{ui.esc(d['text'][:700])}…</div></div>",
                    unsafe_allow_html=True)
        with open(CRAWLED_PATH, "rb") as f:
            st.download_button("⬇️ Download documents.json", f.read(), file_name="documents.json", mime="application/json")

    with st.expander("How the crawler works (Section 3)"):
        st.code(CODE, language="python")
        st.markdown("It respects **robots.txt**, waits between requests, skips broken links, and keeps a page only if its "
                    "text has enough words. Every page becomes one document: `{id, title, url, text, source, words}`.")
