"""
Evaluation (Step 9) - definitions from Lecture 7 (Evaluation measures).

Set-based      Precision = relevant retrieved / retrieved
               Recall    = relevant retrieved / relevant
               F1        = harmonic mean of precision and recall
Rank-based     P@k, Recall@k
               AP  = (1/r) * sum_{k=1..n} P@k * rel(k)      r = #relevant, n = #retrieved
               MAP = mean of AP over all queries
               MRR = mean of 1 / (rank of the first relevant document)
"retrieved" = the documents with a score > 0, sorted by decreasing score.
"""

from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd


def precision_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked: Sequence[int], relevant: Set[int], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def set_precision(ranked: Sequence[int], relevant: Set[int]) -> float:
    return sum(1 for d in ranked if d in relevant) / len(ranked) if ranked else 0.0


def set_recall(ranked: Sequence[int], relevant: Set[int]) -> float:
    return sum(1 for d in ranked if d in relevant) / len(relevant) if relevant else 0.0


def f1_score(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def average_precision(ranked: Sequence[int], relevant: Set[int]) -> float:
    """AP = (1/r) * sum P@k * rel(k)."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, d in enumerate(ranked, start=1):
        if d in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def reciprocal_rank(ranked: Sequence[int], relevant: Set[int]) -> float:
    for rank, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / rank
    return 0.0


def retrieved_ranking(engine: Any, query: str) -> List[int]:
    """Documents with score > 0, best first."""
    scores = engine.score_all(query)
    order = np.argsort(-scores, kind="stable")
    return [engine.doc_ids[i] for i in order if scores[i] > 0]


def evaluate_engine(engine: Any, queries: List[Dict[str, Any]],
                    relevance: Dict[str, List[int]], k: int = 10) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Runs every judged query. Returns (summary, per-query table)."""
    acc: Dict[str, List[float]] = {m: [] for m in
                                   ("p_at_k", "r_at_k", "precision", "recall", "f1", "ap", "rr")}
    rows = []
    for q in queries:
        qid = str(q["id"])
        relevant = set(relevance.get(qid, []))
        if not relevant:
            continue
        ranked = retrieved_ranking(engine, q["query"])
        p_k, r_k = precision_at_k(ranked, relevant, k), recall_at_k(ranked, relevant, k)
        p, r = set_precision(ranked, relevant), set_recall(ranked, relevant)
        f1, ap, rr = f1_score(p, r), average_precision(ranked, relevant), reciprocal_rank(ranked, relevant)
        for key, val in zip(acc, (p_k, r_k, p, r, f1, ap, rr)):
            acc[key].append(val)
        rows.append({
            "Query ID": int(q["id"]),
            "Query": q["query"][:90] + ("…" if len(q["query"]) > 90 else ""),
            "Relevant": len(relevant), "Retrieved": len(ranked),
            f"P@{k}": round(p_k, 4), f"R@{k}": round(r_k, 4),
            "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4),
            "AP": round(ap, 4), "RR": round(rr, 4),
        })

    def mean(key: str) -> float:
        return float(np.mean(acc[key])) if acc[key] else 0.0

    summary = {
        "precision_at_k": mean("p_at_k"), "recall_at_k": mean("r_at_k"),
        "precision": mean("precision"), "recall": mean("recall"), "f1": mean("f1"),
        "map": mean("ap"), "mrr": mean("rr"), "num_queries_evaluated": len(rows),
    }
    return summary, pd.DataFrame(rows)
