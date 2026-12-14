"""
Step 10 - Optimize the engine.

Compares many settings on the judged CISI queries and keeps the best one:
    * stemming:    Porter / Snowball / Lancaster / WordNet lemmatizer / none   (Section 2)
    * stop words:  removed / kept                                              (Section 1)
    * fields:      title only / text only / title + text / title + author + text
    * BM25 k1, b   (bonus model)
Tokens are computed once per (stemmer, stop words, field) and reused.
"""

import itertools
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from collections_io import field_presets
from evaluator import evaluate_engine
from ir_engine import BM25Engine, TFIDFEngine
from preprocessing import STEMMER_CHOICES, STEMMER_LABELS, Preprocessor

BM25_VARIANTS = [(1.2, 0.75), (2.0, 0.75), (1.5, 0.5), (1.5, 0.9)]


def _field_tokens(docs, pre: Preprocessor, field: str) -> Dict[int, List[str]]:
    return {d["id"]: pre.process(str(d.get(field) or "")) for d in docs}


def _combine(per_field: Dict[str, Dict[int, List[str]]], fields) -> Dict[int, List[str]]:
    ids = per_field[fields[0]].keys()
    return {i: [t for f in fields for t in per_field[f][i]] for i in ids}


def run_optimization(documents, queries, relevance, k: int = 10,
                     progress: Optional[Callable[[float, str], None]] = None) -> pd.DataFrame:
    presets = field_presets(documents)
    needed = sorted({f for fs in presets.values() for f in fs})
    jobs = list(itertools.product(STEMMER_CHOICES, [True, False], presets))
    total = len(jobs) * 2 + len(BM25_VARIANTS) + 2
    rows, done = [], 0

    def record(model, pre, stops, fname, engine, k1=None, b=None):
        nonlocal done
        m, _ = evaluate_engine(engine, queries, relevance, k=k)
        rows.append({
            "Model": model, "Stemming": STEMMER_LABELS[pre.stemmer_name],
            "Stop words": "removed" if stops else "kept", "Fields": fname,
            "Tokens": "letters + digits" if pre.alnum else "letters only", "k1": k1, "b": b,
            f"P@{k}": round(m["precision_at_k"], 4), f"R@{k}": round(m["recall_at_k"], 4),
            "MAP": round(m["map"], 4), "MRR": round(m["mrr"], 4),
        })
        done += 1
        if progress:
            progress(min(done / total, 1.0), f"{done}/{total}  {model} · {STEMMER_LABELS[pre.stemmer_name]} · "
                                             f"stop words {'removed' if stops else 'kept'} · {fname}")

    cache: Dict[tuple, Dict[str, Dict[int, List[str]]]] = {}
    for stemmer, stops, fname in jobs:
        pre = Preprocessor(stemmer, stops)
        if (stemmer, stops) not in cache:
            cache[(stemmer, stops)] = {f: _field_tokens(documents, pre, f) for f in needed}
        toks = _combine(cache[(stemmer, stops)], presets[fname])
        record("TF-IDF", pre, stops, fname, TFIDFEngine(documents, pre, presets[fname], toks))
        record("BM25", pre, stops, fname, BM25Engine(documents, pre, presets[fname], toks), 1.5, 0.75)

    # BM25 parameter sweep on the course defaults (Porter, stop words removed, title + text)
    base_fields = "title + author + text" if "title + author + text" in presets else "title + text"
    pre = Preprocessor("porter", True)
    toks = _combine(cache[("porter", True)], presets[base_fields])
    for k1, b in BM25_VARIANTS:
        record("BM25", pre, True, base_fields, BM25Engine(documents, pre, presets[base_fields], toks, k1, b), k1, b)

    # tokens: letters only (the exact section recipe, isalpha) vs letters + digits (isalnum, the default)
    pre = Preprocessor("porter", True, alnum=False)
    ftoks = {f: _field_tokens(documents, pre, f) for f in presets[base_fields]}
    toks = _combine(ftoks, presets[base_fields])
    record("TF-IDF", pre, True, base_fields, TFIDFEngine(documents, pre, presets[base_fields], toks))
    record("BM25", pre, True, base_fields, BM25Engine(documents, pre, presets[base_fields], toks), 1.5, 0.75)

    df = pd.DataFrame(rows).sort_values(["MAP", "MRR"], ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def best_config(df: pd.DataFrame, model: Optional[str] = None) -> Dict[str, Any]:
    """Best row (optionally restricted to one model) as an engine configuration."""
    sub = df if model is None else df[df["Model"] == model]
    r = sub.iloc[0]
    label_to_key = {v: k for k, v in STEMMER_LABELS.items()}
    return {
        "model": r["Model"], "stemmer": label_to_key[r["Stemming"]],
        "stops": r["Stop words"] == "removed", "fields_name": r["Fields"],
        "alnum": r["Tokens"] == "letters + digits",
        "k1": float(r["k1"]) if r["k1"] == r["k1"] and r["k1"] is not None else 1.5,
        "b": float(r["b"]) if r["b"] == r["b"] and r["b"] is not None else 0.75,
    }
