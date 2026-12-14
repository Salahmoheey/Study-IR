"""
Ranking engines (Section 7 + bonus).

TFIDFEngine  (required)   w(t,d) = (1 + log10 tf) * log10(N / df)
                          cosine(q, d) = q.d / (|q| * |d|)
BM25Engine   (bonus)      probabilistic ranking on the same inverted index

Both engines:
    * build an InvertedIndex from the preprocessed documents      (Step 3)
    * preprocess the query with the SAME pipeline                 (Step 5)
    * score every document                                        (Step 6)
    * sort by decreasing score                                    (Step 7)
    * return the top X with rank, score, title, URL, snippet      (Step 8)
"""

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from inverted_index import InvertedIndex
from preprocessing import Preprocessor, make_snippet

DEFAULT_FIELDS = ("title", "text")


def doc_text(doc: Dict[str, Any], fields: Sequence[str]) -> str:
    return " ".join(str(doc.get(f) or "") for f in fields)


class BaseEngine:
    name = "base"

    def __init__(self, documents: List[Dict[str, Any]], preprocessor: Optional[Preprocessor] = None,
                 fields: Sequence[str] = DEFAULT_FIELDS,
                 docs_tokens: Optional[Dict[int, List[str]]] = None):
        self.documents = documents
        self.by_id = {d["id"]: d for d in documents}
        self.pre = preprocessor or Preprocessor()
        self.fields = tuple(fields)
        if docs_tokens is None:
            # tokenize each field on its own, then concatenate (same as the optimizer, so numbers agree)
            docs_tokens = {d["id"]: [t for f in self.fields for t in self.pre.process(str(d.get(f) or ""))]
                           for d in documents}
        self.docs_tokens = docs_tokens
        self.index = InvertedIndex(docs_tokens)            # Step 3
        self.doc_ids = self.index.doc_ids                    # sorted
        self.pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.N = self.index.num_docs

    # to be provided by subclasses -------------------------------------
    def score_all(self, query: str) -> np.ndarray:
        raise NotImplementedError

    # common -------------------------------------------------------------
    def rank(self, query: str) -> List[int]:
        """All documents sorted by decreasing score (Step 7); ties keep docID order."""
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")
        return [self.doc_ids[i] for i in order]

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Step 8: top X results with rank, score, title, URL and snippet."""
        if not query or not query.strip():
            return []
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")
        terms = set(self.pre.process(query))
        results = []
        for rank, p in enumerate(order[:top_k], start=1):
            score = float(scores[p])
            if score <= 0.0:
                break
            doc = self.by_id[self.doc_ids[p]]
            body = doc.get("text") or doc.get("abstract") or doc.get("title", "")
            results.append({
                "rank": rank, "id": doc["id"], "score": round(score, 4),
                "title": doc.get("title", ""), "url": doc.get("url", ""),
                "author": doc.get("author", ""), "source": doc.get("source", ""),
                "location": doc.get("location", ""),
                "text": body,
                "snippet": make_snippet(body, terms, self.pre),
            })
        return results


class TFIDFEngine(BaseEngine):
    name = "TF-IDF (cosine)"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        N = self.N
        # idf(t) = log10(N / df)                      (Section 7)
        self.idf = {t: math.log10(N / df) for t, df in self.index.df.items()}
        # document vector lengths |d| from w = (1 + log10 tf) * idf
        sq = np.zeros(N)
        for term, plist in self.index.postings.items():
            idf = self.idf[term]
            for d, tf in plist:
                w = (1.0 + math.log10(tf)) * idf
                sq[self.pos[d]] += w * w
        self.doc_norms = np.sqrt(sq)

    # -- weights ----------------------------------------------------------
    @staticmethod
    def tf_weight(tf: int) -> float:
        return 1.0 + math.log10(tf) if tf > 0 else 0.0

    def query_vector(self, query: str) -> Dict[str, float]:
        """Step 5: same preprocessing, then tf-idf weight of every query term in the index."""
        counts: Dict[str, int] = {}
        for t in self.pre.process(query):
            if t in self.idf:
                counts[t] = counts.get(t, 0) + 1
        return {t: self.tf_weight(c) * self.idf[t] for t, c in counts.items()}

    def score_all(self, query: str) -> np.ndarray:
        """Step 6: cosine similarity between the query and EVERY document."""
        q = self.query_vector(query)
        scores = np.zeros(self.N)
        for term, w_q in q.items():
            idf = self.idf[term]
            for d, tf in self.index.postings[term]:
                scores[self.pos[d]] += w_q * self.tf_weight(tf) * idf       # dot product
        q_norm = math.sqrt(sum(w * w for w in q.values()))
        if q_norm == 0.0:
            return scores
        denom = self.doc_norms * q_norm
        np.divide(scores, denom, out=scores, where=denom > 0)
        return scores

    def explain(self, query: str, doc_id: int) -> Dict[str, Any]:
        """The 'by hand' table of Section 7 for one document."""
        q = self.query_vector(query)
        rows, dot = [], 0.0
        for term, w_q in sorted(q.items()):
            tf = self.index.tf(term, doc_id)
            w_d = self.tf_weight(tf) * self.idf[term]
            dot += w_q * w_d
            rows.append({"term": term, "df": self.index.df[term], "idf": round(self.idf[term], 3),
                         "tf in doc": tf, "w(q)": round(w_q, 3), "w(d)": round(w_d, 3),
                         "w(q)·w(d)": round(w_q * w_d, 3)})
        q_norm = math.sqrt(sum(w * w for w in q.values()))
        d_norm = float(self.doc_norms[self.pos[doc_id]])
        cos = dot / (q_norm * d_norm) if q_norm and d_norm else 0.0
        return {"rows": rows, "dot": dot, "q_norm": q_norm, "d_norm": d_norm, "cosine": cos}


class BM25Engine(BaseEngine):
    name = "BM25 (bonus)"

    def __init__(self, documents, preprocessor=None, fields=DEFAULT_FIELDS, docs_tokens=None,
                 k1: float = 1.5, b: float = 0.75):
        super().__init__(documents, preprocessor, fields, docs_tokens)
        self.k1, self.b = k1, b
        self.doc_len = np.array([self.index.doc_len[d] for d in self.doc_ids], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        self.idf = {t: math.log(1.0 + (self.N - df + 0.5) / (df + 0.5)) for t, df in self.index.df.items()}

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.N)
        for term in self.pre.process(query):          # repeated query words count again (qtf)
            if term not in self.idf:
                continue
            idf = self.idf[term]
            for d, tf in self.index.postings[term]:
                p = self.pos[d]
                norm = 1.0 - self.b + self.b * (self.doc_len[p] / max(self.avgdl, 1e-9))
                scores[p] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return scores
