"""
Inverted index (Section 6) and term-document matrix (Section 5).

Building the index follows the section recipe step by step:
    1. tokenize every document -> (term, docID) pairs
    2. sort the pairs by term, then by docID
    3. merge equal terms -> dictionary entry + df + postings list
Postings are SORTED LISTS (not sets) so two-pointer merges work.
We also keep the term frequency, so each posting is (docID, tf) as in
Section 7:  term -> [(doc_id, tf), ...]
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np


class InvertedIndex:
    def __init__(self, docs_tokens: Dict[int, List[str]]):
        """docs_tokens: {doc_id: [preprocessed tokens]}"""
        self.doc_ids: List[int] = sorted(docs_tokens)
        self.num_docs = len(self.doc_ids)
        self.doc_len: Dict[int, int] = {d: len(t) for d, t in docs_tokens.items()}

        # Step 1: (term, docID) pairs (duplicates are kept: they give us tf)
        pairs: List[Tuple[str, int]] = [(term, d) for d in self.doc_ids for term in docs_tokens[d]]
        # Step 2: sort by term, then docID
        pairs.sort()
        # Step 3: merge equal terms into dictionary + df + postings
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        for term, d in pairs:
            plist = self.postings.setdefault(term, [])
            if plist and plist[-1][0] == d:
                plist[-1] = (d, plist[-1][1] + 1)
            else:
                plist.append((d, 1))
        self.df: Dict[str, int] = {t: len(p) for t, p in self.postings.items()}

    # ------------------------------------------------------------------
    @property
    def dictionary(self) -> List[str]:
        return sorted(self.postings)

    def get_postings(self, term: str) -> List[int]:
        """Sorted docIDs of `term` (the 'postings list' of the slides)."""
        return [d for d, _ in self.postings.get(term, [])]

    def tf(self, term: str, doc_id: int) -> int:
        for d, tf in self.postings.get(term, []):
            if d == doc_id:
                return tf
        return 0

    # ------------------------------------------------------------------
    def stats(self, top: int = 10) -> Dict:
        """Numbers asked for in the Section 6 assignment."""
        n_terms = len(self.postings)
        n_postings = sum(self.df.values())
        top_df = sorted(self.df.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        return {
            "documents": self.num_docs,
            "terms": n_terms,
            "tokens": sum(self.doc_len.values()),
            "postings": n_postings,
            "matrix_cells": self.num_docs * n_terms,
            "matrix_ones_pct": round(100.0 * n_postings / max(1, self.num_docs * n_terms), 3),
            "top_df": top_df,
        }


# ----------------------------------------------------------------------------
# Section 6: merging sorted postings lists (two pointers, O(x + y))
# ----------------------------------------------------------------------------
def or_postings(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    i = j = 0
    out: List[int] = []
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            out.append(p1[i]); i += 1; j += 1
        elif p1[i] > p2[j]:
            out.append(p2[j]); j += 1
        else:
            out.append(p1[i]); i += 1
    out.extend(p1[i:])
    out.extend(p2[j:])
    return out


def and_postings(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    i = j = 0
    out: List[int] = []
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            out.append(p1[i]); i += 1; j += 1
        elif p1[i] > p2[j]:
            j += 1
        else:
            i += 1
    return out


def and_not_postings(p1: Sequence[int], p2: Sequence[int]) -> List[int]:
    """docIDs of p1 that are NOT in p2."""
    i = j = 0
    out: List[int] = []
    while i < len(p1) and j < len(p2):
        if p1[i] == p2[j]:
            i += 1; j += 1
        elif p1[i] > p2[j]:
            j += 1
        else:
            out.append(p1[i]); i += 1
    out.extend(p1[i:])
    return out


# ----------------------------------------------------------------------------
# Section 5: term-document matrix (bit vectors)
# ----------------------------------------------------------------------------
class TermDocumentMatrix:
    """Binary incidence matrix and count matrix, rows = sorted terms, columns = docs."""

    def __init__(self, docs_tokens: Dict[int, List[str]]):
        self.doc_ids = sorted(docs_tokens)
        self.terms = sorted({t for toks in docs_tokens.values() for t in toks})
        self._row = {t: i for i, t in enumerate(self.terms)}
        self.counts = np.zeros((len(self.terms), len(self.doc_ids)), dtype=np.int32)
        for c, d in enumerate(self.doc_ids):
            for t in docs_tokens[d]:
                self.counts[self._row[t], c] += 1
        self.binary = (self.counts > 0).astype(np.uint8)

    def vector(self, term: str) -> np.ndarray:
        """Incidence vector of a term (zeros if unknown)."""
        r = self._row.get(term)
        return self.binary[r] if r is not None else np.zeros(len(self.doc_ids), dtype=np.uint8)

    def to_doc_ids(self, bits: np.ndarray) -> List[int]:
        return [d for d, b in zip(self.doc_ids, bits) if b]

    @staticmethod
    def bits_to_str(bits: np.ndarray) -> str:
        return "".join(str(int(b)) for b in bits)
