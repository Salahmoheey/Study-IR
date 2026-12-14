"""
Every number below comes from the SOLVED EXAMPLES in the course sections (sec 5, 6, 7) and the
lectures. If these pass, the code computes exactly what was taught.      Run:  pytest -q
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from boolean_search import search_inverted, search_matrix
from evaluator import average_precision, f1_score, precision_at_k, recall_at_k, reciprocal_rank
from inverted_index import InvertedIndex, TermDocumentMatrix, and_postings, or_postings, and_not_postings
from ir_engine import BM25Engine, TFIDFEngine
from preprocessing import Preprocessor


def plain(stop=()):
    """Preprocessor like the section examples: no stemming, only the listed stop words."""
    pre = Preprocessor("none", remove_stopwords=False)
    pre.is_stop = lambda w: w in set(stop)
    return pre


def docs_of(texts):
    return [{"id": i + 1, "title": "", "text": t} for i, t in enumerate(texts)]


# ---------------------------------------------------------------- Section 2 ----
def test_stemmers_section2():
    assert [Preprocessor("porter").normalize_word(w) for w in ("retrieval", "retrieved", "retrieves")] == ["retriev"] * 3
    assert Preprocessor("porter").normalize_word("caresses") == "caress"
    assert Preprocessor("snowball").normalize_word("fairly") == "fair"
    assert Preprocessor("lancaster").normalize_word("organization") == "org"
    assert Preprocessor("lemma").normalize_word("mice") == "mouse"


def test_pipeline_order():
    assert Preprocessor("porter").process("The runners were running!") == ["runner", "run"]


# ------------------------------------------------------- Sections 5 and 6 -------
RECIPES = ["Chicken with rice and garlic", "Tomato pasta with cheese", "Cheese with garlic",
           "Chicken with tomato", "Rice with garlic and tomato"]


def test_inverted_index_structure():
    pre = plain(("with", "and"))
    idx = InvertedIndex({d["id"]: pre.process(d["text"]) for d in docs_of(RECIPES)})
    assert idx.postings["garlic"] == [(1, 1), (3, 1), (5, 1)]
    assert idx.df["garlic"] == 3 and idx.get_postings("rice") == [1, 5]


@pytest.mark.parametrize("query,expected", [
    ("garlic AND rice", [1, 5]), ("chicken OR pasta", [1, 2, 4]),
    ("garlic AND NOT chicken", [3, 5]), ("(chicken OR cheese) AND garlic", [1, 3]),
])
def test_boolean_index_and_matrix_agree(query, expected):
    pre = plain(("with", "and"))
    toks = {d["id"]: pre.process(d["text"]) for d in docs_of(RECIPES)}
    assert search_inverted(InvertedIndex(toks), query, pre)[0] == expected
    assert search_matrix(TermDocumentMatrix(toks), query, pre)[0] == expected


def test_max_jen_index_section6():
    pre = plain()
    toks = {i + 1: pre.process(t) for i, t in enumerate(["Max lives in Texas", "Jen worked in Seattle", "Max met Jen in Texas"])}
    idx = InvertedIndex(toks)
    s = idx.stats()
    assert (s["documents"], s["terms"], s["postings"], s["tokens"]) == (3, 8, 13, 13)
    assert search_inverted(idx, "in AND NOT max", pre)[0] == [2]


def test_posting_merges():
    assert and_postings([1, 3, 5], [1, 5, 9]) == [1, 5]
    assert or_postings([1, 3], [2, 3, 4]) == [1, 2, 3, 4]
    assert and_not_postings([1, 2, 3, 4], [2, 4]) == [1, 3]


def test_rarest_term_first():
    pre = plain()
    idx = InvertedIndex({1: ["a", "b"], 2: ["a"], 3: ["a", "b", "c"], 4: ["a"]})
    res, trace = search_inverted(idx, "a AND b AND c", pre)
    assert res == [3] and any("rarest first" in t for t in trace)


# -------------------------------------------------------------- Section 7 -------
def test_example1_great_music():
    e = TFIDFEngine(docs_of(["great movie great acting", "boring movie",
                             "great story great great music", "movie music"]), plain(), fields=("text",))
    assert e.idf["great"] == pytest.approx(0.301, abs=1e-3) and e.idf["movie"] == pytest.approx(0.125, abs=1e-3)
    q = e.query_vector("great music")
    totals = {i: sum(e.tf_weight(e.index.tf(t, i)) * e.idf[t] for t in q) for i in (1, 2, 3, 4)}
    assert totals[3] == pytest.approx(0.746, abs=1e-3) and totals[1] == pytest.approx(0.392, abs=1e-3)
    assert totals[4] == pytest.approx(0.301, abs=1e-3) and totals[2] == 0


def test_example5_cosine():
    pre = plain(("is", "for", "and"))
    e = TFIDFEngine(docs_of(["Python is great for data science", "Java is great for web apps",
                             "Data science needs data and Python", "Web apps use Java and Python"]), pre, fields=("text",))
    q = e.query_vector("python data science")
    assert q["python"] == pytest.approx(0.125, abs=1e-3) and q["data"] == pytest.approx(0.301, abs=1e-3)
    assert [round(x, 3) for x in e.doc_norms] == [0.536, 0.602, 0.789, 0.806]
    res = {r["id"]: r["score"] for r in e.search("python data science", 4)}
    assert res[1] == pytest.approx(0.828, abs=1e-3) and res[3] == pytest.approx(0.640, abs=1e-3)
    assert res[4] == pytest.approx(0.044, abs=1e-3) and 2 not in res
    assert [r["id"] for r in e.search("python data science", 4)] == [1, 3, 4]


def test_sky_collection_ranking():
    e = TFIDFEngine(docs_of(["sun moon sun", "moon star", "sun star star star", "moon night"]), plain(), fields=("text",))
    res = {r["id"]: r["score"] for r in e.search("sun star", 4)}
    assert res[3] == pytest.approx(0.982, abs=1e-3) and res[1] == pytest.approx(0.674, abs=1e-3)
    assert res[2] == pytest.approx(0.653, abs=1e-3) and e.rank("sun star") == [3, 1, 2, 4]


def test_explain_matches_search():
    e = TFIDFEngine(docs_of(["sun moon sun", "moon star", "sun star star star"]), plain(), fields=("text",))
    top = e.search("sun star", 1)[0]
    assert e.explain("sun star", top["id"])["cosine"] == pytest.approx(top["score"], abs=1e-4)


def test_bm25_prefers_matching_doc():
    e = BM25Engine(docs_of(["cats and dogs", "stock market news today", "dogs bark loudly at night"]), Preprocessor("porter"), fields=("text",))
    assert e.search("dogs", 2)[0]["id"] in (1, 3) and e.search("market", 1)[0]["id"] == 2


# --------------------------------------------------------------- Lecture 7 -------
def test_lecture7_average_precision():
    ranked = list("ALGFDEBHCI")
    assert average_precision(ranked, set("AGEBH")) == pytest.approx(0.6727, abs=1e-3)


def test_rank_metrics():
    assert precision_at_k([5, 7, 9], {9, 5}, 2) == 0.5
    assert recall_at_k([5, 7, 9], {9, 5}, 2) == 0.5
    assert reciprocal_rank([5, 7, 9], {9}) == pytest.approx(1 / 3) and reciprocal_rank([1], {2}) == 0
    assert f1_score(0.5, 0.5) == 0.5 and f1_score(0, 0) == 0
