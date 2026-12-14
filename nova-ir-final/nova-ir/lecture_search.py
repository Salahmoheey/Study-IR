"""
Search over the course lectures (one document per page / slide).

Ranking uses the project's own engines (Section 7): TF-IDF + cosine, with BM25 as the bonus.
On top of the ranking we compute a CONFIDENCE in [0, 1] that says "do the lectures really
cover this question?". The assistant compares it with a threshold:

    confidence >= threshold  -> answer from the lectures
    confidence <  threshold  -> not covered -> search the web

Confidence = cosine(query, best page) x coverage
    cosine    similarity of the question with the best matching page (Section 7)
    coverage  share of the question's important words (weighted by idf) that appear in
              the lectures at all. Words the lectures never mention ("dijkstra") pull it down.
Calibration on real questions: see calibrate_threshold.py.
"""

import math
from typing import Any, Dict, List, Optional

from ir_engine import BM25Engine, TFIDFEngine
from preprocessing import Preprocessor

# Question filler that says nothing about the topic ("please explain ... briefly").
_FILLER = {
    "explain", "describe", "tell", "work", "works", "working", "mean", "means", "meaning",
    "define", "definition", "brief", "briefly", "please", "give", "show", "example", "examples",
    "understand", "difference", "differences", "concept", "topic", "use", "used", "using", "know",
    "want", "need", "help", "could", "would", "get", "make", "thing", "things", "simple", "simply",
    "lecture", "lectures", "slide", "slides", "course", "does", "do", "mention",
}


class LectureSearch:
    def __init__(self, chunks: List[Dict[str, Any]], stemmer: str = "porter"):
        self.pre = Preprocessor(stemmer, remove_stopwords=True)
        self.filler = {self.pre.normalize_word(w) for w in _FILLER}
        self.docs = [{
            "id": c["id"], "title": f"{c['source']} · {c['location']}", "text": c["text"],
            "url": "", "source": c["source"], "location": c["location"],
        } for c in chunks]
        self.empty = not self.docs
        if self.empty:
            return
        self.tfidf = TFIDFEngine(self.docs, self.pre, fields=("text",))
        self.bm25 = BM25Engine(self.docs, self.pre, fields=("text",))
        self.index = self.tfidf.index
        self._by_source: Dict[str, List[int]] = {}
        for d in self.docs:
            self._by_source.setdefault(d["source"], []).append(d["id"])

    @property
    def sources(self) -> List[str]:
        return [] if self.empty else sorted(self._by_source)

    # ------------------------------------------------------------------
    def _content_terms(self, query: str) -> List[str]:
        terms = self.pre.process(query)
        kept = [t for t in terms if t not in self.filler]
        return kept or terms

    def coverage(self, terms: List[str]) -> float:
        """idf-weighted share of the question's words that exist in the lectures."""
        if not terms:
            return 0.0
        n = self.index.num_docs
        missing_idf = math.log10(n)                    # an unseen word is rarer than any known one
        known = sum(self.tfidf.idf.get(t, 0.0) + 0.3 for t in terms if t in self.tfidf.idf)
        unseen = sum(missing_idf + 0.3 for t in terms if t not in self.tfidf.idf)
        return known / (known + unseen) if (known + unseen) else 0.0

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Ranked pages with `score` (cosine), `bm25` and `confidence`."""
        if self.empty or not query.strip():
            return []
        terms = self._content_terms(query)
        clean_query = " ".join(terms)
        hits = self.tfidf.search(query, top_k=top_k)
        if not hits:
            return []
        cov = self.coverage(terms)
        bm = self.bm25.score_all(query)
        for h in hits:
            h["cosine"] = h["score"]
            h["bm25"] = round(float(bm[self.bm25.pos[h["id"]]]), 3)
            h["coverage"] = round(cov, 3)
            h["confidence"] = round(min(1.0, h["cosine"] * cov * 2.0), 4)   # x2: cosine of a good page is ~0.3-0.6
        return hits

    def best_confidence(self, query: str) -> float:
        hits = self.search(query, top_k=1)
        return hits[0]["confidence"] if hits else 0.0

    def context(self, doc_id: int, window: int = 1) -> List[Dict[str, Any]]:
        """The page plus its neighbours (same file) - gives the chatbot more to explain from."""
        doc = self.tfidf.by_id[doc_id]
        ids = self._by_source[doc["source"]]
        p = ids.index(doc_id)
        return [self.tfidf.by_id[i] for i in ids[max(0, p - window): p + window + 1]]
