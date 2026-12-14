"""Integration tests: collections, lectures, assistant routing, crawler helpers."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from assistant import answer_question
from bs4 import BeautifulSoup
from collections_io import field_presets, load_cisi, load_crawled
from crawler import extract_links, extract_text
from evaluator import evaluate_engine
from ir_engine import TFIDFEngine
from lecture_loader import load_materials
from lecture_search import LectureSearch
from preprocessing import Preprocessor


@pytest.fixture(scope="module")
def lectures():
    chunks, errors = load_materials("materials")
    assert not errors
    return LectureSearch(chunks)


def test_all_lectures_loaded(lectures):
    assert len(lectures.sources) == 8 and len(lectures.docs) > 150


def test_crawled_collection_has_100_plus_pages():
    docs = load_crawled()
    assert len(docs) >= 100
    assert all(d["url"].startswith("http") and d["title"] and len(d["text"].split()) >= 60 for d in docs)


def test_cisi_benchmark_runs():
    docs, queries, rel = load_cisi()
    e = TFIDFEngine(docs, Preprocessor("porter"), field_presets(docs)["title + author + text"])
    s, df = evaluate_engine(e, queries, rel, 10)
    assert s["num_queries_evaluated"] >= 10 and 0.15 < s["map"] < 0.4 and 0 < s["mrr"] <= 1


def test_lecture_question_goes_to_lectures(lectures):
    r = answer_question("what is the cranfield paradigm", lectures)
    assert r["route"] == "lectures" and "07" in r["hits"][0]["source"]


def test_off_topic_question_goes_to_web(lectures, monkeypatch):
    import assistant
    monkeypatch.setattr(assistant, "web_search", lambda q, max_results=5: [])
    assert answer_question("how does backpropagation train a neural network", lectures)["route"] == "web"


def test_threshold_and_force_route(lectures, monkeypatch):
    import assistant
    monkeypatch.setattr(assistant, "web_search", lambda q, max_results=5: [])
    q = "what is the url frontier in a crawler"
    assert answer_question(q, lectures, threshold=1.5)["route"] == "web"
    assert answer_question(q, lectures, force_route="web")["route"] == "web"
    assert answer_question("capital of egypt", lectures, force_route="lectures")["route"] == "lectures"


def test_llm_prompts_and_failure(lectures, monkeypatch):
    import assistant

    class Fake:
        available = True
        calls = []
        def generate(self, system, messages, max_tokens=1200):
            self.calls.append(system); return "ANSWER"

    fake = Fake()
    assert answer_question("what is tokenization", lectures, llm=fake)["answer"] == "ANSWER"
    assert "ONLY the lecture excerpts" in fake.calls[0]

    class Boom(Fake):
        def generate(self, *a, **k): raise RuntimeError("quota")
    res = answer_question("what is tokenization", lectures, llm=Boom())
    assert res["answer"] is None and "quota" in res["llm_error"]


def test_crawler_extraction_helpers():
    html = """<html><title>T</title><body><div id="nav"><a href="/a">a</a></div>
    <div class="box"><a href="/read/1">1</a><a href="/read/1">dup</a><a href="javascript:void(0)">x</a>
    <a href="/other">o</a></div><div class="body"><p>First para.</p><p>Second   para.</p></div></body></html>"""
    soup = BeautifulSoup(html, "html.parser")
    links = extract_links(soup, "https://site.com/", "div.box", r"/read/")
    assert links == ["https://site.com/read/1"]
    assert extract_text(soup, "div.body", ["p"], []) == "First para. Second para."


def test_judged_queries_for_crawled_pages():
    data = json.load(open("data/web_judgments.json", encoding="utf-8"))
    ids = {d["id"] for d in load_crawled()}
    judged = [q for q in data["queries"] if data["relevance"].get(str(q["id"]))]
    assert len(judged) >= 10
    assert all(set(v) <= ids for v in data["relevance"].values())


def test_alnum_tokens_keep_bm25():
    assert "bm25" in Preprocessor("none").process("The bm25 ranking function")
    assert "bm25" not in Preprocessor("none", alnum=False).process("The bm25 ranking function")


def test_every_view_renders():
    """Each Streamlit view runs without exceptions."""
    from streamlit.testing.v1 import AppTest
    for mod in ["assistant", "crawler_page", "evaluation", "lab", "library", "optimization", "search"]:
        at = AppTest.from_string(f"import ui_components as ui\nui.inject_css()\nfrom views.{mod} import render\nrender()\n",
                                 default_timeout=240).run()
        assert not at.exception, (mod, [e.value for e in at.exception])
