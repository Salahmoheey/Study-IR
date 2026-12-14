"""Chat page: lectures first, web as fallback (+ optional LLM that explains)."""

import os
from typing import Any, Dict, Optional

import streamlit as st

import ui_components as ui
from assistant import DEFAULT_THRESHOLD, answer_question
from chatbot import DEFAULT_MODELS, ENV_KEYS, PROVIDERS, LLMClient
from lecture_loader import page_number, render_pdf_page
from state import MATERIALS_DIR, lecture_search

NO_LLM = "No chatbot (show lecture pages)"
SUGGESTIONS = [
    "What is the Cranfield paradigm?",
    "How does the vector space model rank?",
    "What is a spider trap?",
    "Explain precision and recall",
    "How does backpropagation work?",
    "What is Zipf's law?",
]


def _secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


def settings_panel() -> Dict[str, Any]:
    with st.expander("⚙️ Assistant settings", expanded=False):
        c1, c2 = st.columns([3, 2])
        with c1:
            threshold = st.slider(
                "Lecture confidence threshold", 0.05, 0.95, DEFAULT_THRESHOLD, 0.05, key="as_threshold",
                help="At or above this score the answer comes from the lectures; below it the assistant "
                     "says the lectures do not cover it and searches the web. 0.35 was calibrated on 71 questions.")
            top_k = st.slider("Lecture pages to retrieve", 1, 8, 5, key="as_topk")
        with c2:
            route = st.segmented_control("Routing", ["Auto", "Lectures only", "Web only"], default="Auto",
                                         key="as_route", help="Force a route to demonstrate each path.")
            provider = st.selectbox("Chatbot (explains the answer)", [NO_LLM] + PROVIDERS, key="as_provider")
        llm: Optional[LLMClient] = None
        if provider != NO_LLM:
            k1, k2 = st.columns(2)
            default_key = os.getenv(ENV_KEYS[provider], "") or _secret(ENV_KEYS[provider])
            api_key = k1.text_input(f"{provider} API key", value=default_key, type="password", key=f"as_key_{provider}")
            model = k2.text_input("Model", value=DEFAULT_MODELS[provider], key=f"as_model_{provider}")
            base_url = None
            if provider == "openai":
                base_url = st.text_input("Base URL (OpenAI-compatible: Groq, OpenRouter…)",
                                         value=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"), key="as_base")
            llm = LLMClient(provider, api_key=api_key, model=model, base_url=base_url)
            if not llm.available:
                st.warning("Add an API key to turn the chatbot on. Until then you get the lecture pages / web results.")
    return {"threshold": threshold, "top_k": top_k, "llm": llm,
            "force": {"Lectures only": "lectures", "Web only": "web"}.get(route)}


@st.cache_data(show_spinner=False, max_entries=64)
def _slide_png(path: str, page: int):
    return render_pdf_page(path, page)


def _render_sources(hits, key_prefix: str, max_show: int = 3, expanded: bool = False):
    for h in hits[:max_show]:
        st.markdown(
            f"<div class='nv-src'><div class='h'>📄 {ui.esc(h['source'])}</div>"
            f"<div class='m'>{ui.esc(h['location'])} · match {h['confidence']:.2f} · cosine {h['cosine']:.3f}</div>"
            f"<div class='b'>{h['snippet']}</div></div>", unsafe_allow_html=True)
        path = os.path.join(MATERIALS_DIR, h["source"])
        c1, c2 = st.columns([1, 3])
        if os.path.exists(path):
            with open(path, "rb") as f:
                c1.download_button("⬇️ Download lecture", f.read(), file_name=h["source"],
                                   key=f"{key_prefix}_dl_{h['rank']}", use_container_width=True)
        pg = page_number(h["location"])
        if pg and path.lower().endswith(".pdf"):
            with c2.expander(f"👁️ View the slide (page {pg})", expanded=expanded and h["rank"] == 1):
                png = _slide_png(path, pg)
                if png:
                    st.image(png, width=680)
                else:
                    st.caption("Slide preview needs `pypdfium2` (pip install pypdfium2).")


def render_result(res: Dict[str, Any], key_prefix: str) -> None:
    lecture = res["route"] == "lectures"
    cls, icon = ("lec", "📚") if lecture else ("web", "🌐")
    head = "Found in your lectures" if lecture else "Not covered well in the lectures — using the web"
    st.markdown(f"<div class='nv-route {cls}'><div class='h'>{icon} {head}</div>"
                f"{ui.meter(res['confidence'], res['threshold'])}</div>", unsafe_allow_html=True)
    if res["search_query"]:
        st.caption(f"Search query used: `{res['search_query']}`")
    if res["llm_error"]:
        st.error(f"Chatbot error: {res['llm_error']}")
    if res["answer"]:
        st.markdown(res["answer"])

    if lecture:
        st.markdown("**📎 Lecture sources**")
        _render_sources(res["hits"], key_prefix, expanded=not res["answer"])
    else:
        if not res["web_results"]:
            st.error("The web search returned nothing (offline, or the search service is blocked).")
        else:
            st.markdown("**🔗 Web sources**")
            for r in res["web_results"]:
                st.markdown(f"<div class='nv-src' style='border-left-color:var(--nv-warn)'><div class='h'>"
                            f"<a href='{ui.esc(r['url'])}' target='_blank'>{ui.esc(r['title'])}</a></div>"
                            f"<div class='m'>{ui.esc(r['url'])}</div><div class='b'>{ui.esc(r['snippet'])}</div></div>",
                            unsafe_allow_html=True)
        if res["hits"]:
            with st.expander("Closest lecture pages (below the threshold)"):
                _render_sources(res["hits"], key_prefix, max_show=2)
    if not res["answer"] and not res["llm_error"]:
        st.caption("ℹ️ No chatbot connected: showing the retrieved material. Choose a provider in "
                   "⚙️ Assistant settings to get an explanation written from it.")


def render() -> None:
    ui.page_header("💬", "Ask the course",
                   "Questions are answered from your lectures first. If they do not cover the topic, the assistant searches the web.")
    ls, errors, _ = lecture_search()
    settings = settings_panel()
    if ls.empty:
        st.info("No lectures indexed yet. Add files in **Lecture library**; until then every question goes to the web.")

    st.session_state.setdefault("chat", [])
    top = st.columns([6, 1])
    with top[0]:
        st.caption(f"📚 {len(ls.sources)} lecture files · {len(ls.docs)} pages indexed")
    if top[1].button("🧹 Clear", use_container_width=True) and st.session_state["chat"]:
        st.session_state["chat"] = []
        st.rerun()

    if not st.session_state["chat"]:
        st.markdown("##### Try one of these")
        cols = st.columns(3)
        for i, q in enumerate(SUGGESTIONS):
            cols[i % 3].button(q, key=f"sugg_{i}", use_container_width=True,
                               on_click=lambda q=q: st.session_state.__setitem__("pending_q", q))

    for i, msg in enumerate(st.session_state["chat"]):
        with st.chat_message(msg["role"], avatar="🧑‍🎓" if msg["role"] == "user" else "⚡"):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_result(msg["result"], f"m{i}")

    question = st.chat_input("اسأل عن أي موضوع في المادة… / Ask about any course topic…") or st.session_state.pop("pending_q", None)
    if not question:
        return

    history = []
    for msg in st.session_state["chat"]:
        if msg["role"] == "user":
            history.append({"role": "user", "content": msg["content"]})
        elif msg["result"].get("answer"):
            history.append({"role": "assistant", "content": msg["result"]["answer"]})
    st.session_state["chat"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="⚡"):
        with st.spinner("Searching the lectures…"):
            result = answer_question(question, ls, llm=settings["llm"], history=history,
                                     threshold=settings["threshold"], top_k=settings["top_k"],
                                     force_route=settings["force"])
        render_result(result, f"m{len(st.session_state['chat'])}")
    st.session_state["chat"].append({"role": "assistant", "result": result})
