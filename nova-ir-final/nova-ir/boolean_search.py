"""
Boolean retrieval over the inverted index (Section 6) or the matrix (Section 5).

Supported queries:   a AND b      a OR b      a AND NOT b      NOT a      ( ... )
Precedence: NOT > AND > OR.  Terms get the SAME preprocessing as the documents.

For the inverted index, a chain of ANDs is processed from the rarest term
(smallest df) to the most frequent one: the result can only shrink (Section 6).
Every call also returns a human-readable trace of the merges.
"""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from inverted_index import (InvertedIndex, TermDocumentMatrix, and_not_postings,
                            and_postings, or_postings)
from preprocessing import Preprocessor

_TOKEN = re.compile(r"\(|\)|[^\s()]+")
_OPS = {"AND", "OR", "NOT"}


# ---------------------------------------------------------------- parser -----
def _tokenize(q: str) -> List[str]:
    return _TOKEN.findall(q)


class _Parser:
    """Recursive descent:  or_expr -> and_expr (OR and_expr)* ..."""

    def __init__(self, tokens: List[str]):
        self.t, self.i = tokens, 0

    def _peek(self) -> Optional[str]:
        return self.t[self.i] if self.i < len(self.t) else None

    def _eat(self) -> str:
        tok = self.t[self.i]; self.i += 1
        return tok

    def parse(self):
        node = self._or()
        if self._peek() is not None:
            raise ValueError(f"Unexpected token: {self._peek()!r}")
        return node

    def _or(self):
        node = self._and()
        while self._peek() == "OR":
            self._eat()
            node = ("OR", node, self._and())
        return node

    def _and(self):
        node = self._not()
        while self._peek() == "AND":
            self._eat()
            node = ("AND", node, self._not())
        return node

    def _not(self):
        if self._peek() == "NOT":
            self._eat()
            return ("NOT", self._not())
        return self._atom()

    def _atom(self):
        tok = self._peek()
        if tok is None:
            raise ValueError("Query ended unexpectedly")
        if tok == "(":
            self._eat()
            node = self._or()
            if self._peek() != ")":
                raise ValueError("Missing closing parenthesis")
            self._eat()
            return node
        if tok in _OPS or tok == ")":
            raise ValueError(f"Unexpected token: {tok!r}")
        return ("TERM", self._eat())


def parse_query(query: str):
    toks = [t.upper() if t.upper() in _OPS else t for t in _tokenize(query)]
    if not toks:
        raise ValueError("Empty query")
    return _Parser(toks).parse()


def _normalize_term(raw: str, pre: Preprocessor) -> Optional[str]:
    """Same preprocessing as the documents; None if it disappears (stop word)."""
    out = pre.process(raw)
    return out[0] if out else None


def _fmt(ids: List[int], limit: int = 14) -> str:
    return "[" + ", ".join(map(str, ids[:limit])) + (", …" if len(ids) > limit else "") + "]"


def _flatten_and(node) -> List:
    if node[0] == "AND":
        return _flatten_and(node[1]) + _flatten_and(node[2])
    return [node]


# -------------------------------------------------- inverted index engine -----
def search_inverted(index: InvertedIndex, query: str, pre: Preprocessor) -> Tuple[List[int], List[str]]:
    trace: List[str] = []
    all_ids = list(index.doc_ids)

    def ev(node) -> Optional[List[int]]:
        kind = node[0]
        if kind == "TERM":
            term = _normalize_term(node[1], pre)
            if term is None:
                trace.append(f"'{node[1]}' is a stop word: ignored")
                return None
            plist = index.get_postings(term)
            trace.append(f"postings({term}) = {_fmt(plist)}   df = {len(plist)}")
            return plist
        if kind == "NOT":
            inner = ev(node[1])
            if inner is None:
                return None
            res = and_not_postings(all_ids, inner)
            trace.append(f"NOT {_fmt(inner)} = {_fmt(res)}")
            return res
        if kind == "OR":
            a, b = ev(node[1]), ev(node[2])
            if a is None or b is None:
                return a if b is None else b
            res = or_postings(a, b)
            trace.append(f"{_fmt(a)} OR {_fmt(b)} = {_fmt(res)}")
            return res
        # AND: flatten the chain, rarest list first (Section 6 optimization)
        parts = _flatten_and(node)
        pos, neg = [], []
        for p in parts:
            if p[0] == "NOT":
                inner = ev(p[1])
                if inner is not None:
                    neg.append(inner)
            else:
                lst = ev(p)
                if lst is not None:
                    pos.append(lst)
        if not pos:
            return None
        pos.sort(key=len)
        if len(pos) > 1:
            trace.append("AND order (rarest first): " + " -> ".join(str(len(p)) for p in pos) + " postings")
        res = pos[0]
        for other in pos[1:]:
            new = and_postings(res, other)
            trace.append(f"{_fmt(res)} AND {_fmt(other)} = {_fmt(new)}")
            res = new
        for other in neg:
            new = and_not_postings(res, other)
            trace.append(f"{_fmt(res)} AND NOT {_fmt(other)} = {_fmt(new)}")
            res = new
        return res

    result = ev(parse_query(query))
    return ([] if result is None else result), trace


# --------------------------------------------------------- matrix engine -----
def search_matrix(matrix: TermDocumentMatrix, query: str, pre: Preprocessor) -> Tuple[List[int], List[str]]:
    trace: List[str] = []
    ones = np.ones(len(matrix.doc_ids), dtype=np.uint8)
    show = matrix.bits_to_str

    def ev(node) -> Optional[np.ndarray]:
        kind = node[0]
        if kind == "TERM":
            term = _normalize_term(node[1], pre)
            if term is None:
                trace.append(f"'{node[1]}' is a stop word: ignored")
                return None
            v = matrix.vector(term)
            trace.append(f"{term:<12} -> {show(v)}")
            return v
        if kind == "NOT":
            inner = ev(node[1])
            if inner is None:
                return None
            res = ones - inner
            trace.append(f"NOT {show(inner)} = {show(res)}")
            return res
        a, b = ev(node[1]), ev(node[2])
        if a is None or b is None:
            return a if b is None else b
        res = (a & b) if kind == "AND" else (a | b)
        trace.append(f"{show(a)} {kind} {show(b)} = {show(res)}")
        return res

    bits = ev(parse_query(query))
    return ([] if bits is None else matrix.to_doc_ids(bits)), trace
