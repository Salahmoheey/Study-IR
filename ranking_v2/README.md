# Nova IR v2 — held-out retrieval evaluation

A deterministic split (seed 418) selects 52 tuning queries and 24 holdout queries from the original 76 judged CISI queries. All 1,460 documents are indexed without relevance judgments. Candidate configurations were evaluated using tuning MAP; the winner was then evaluated on the holdout. This is a controlled internal experiment, not an independent benchmark, because the original project used CISI previously.

Candidates include BM25 grids, LSA (32–128 dimensions), BM25 + LSA, and pseudo-relevance feedback (PRF). The tuning winner is BM25 + Rocchio-style PRF, not a neural embedding model.

| Model | MAP | MRR | P@10 | Recall@10 |
|---|---:|---:|---:|---:|
| TF-IDF | .2025 | .5373 | .3042 | .1273 |
| BM25 baseline | .2217 | .6198 | .3500 | .1838 |
| Tuned BM25 | .2241 | .7200 | .3500 | .1781 |
| **BM25 + feedback** | **.2360** | .6655 | .3458 | .1766 |

The new ranking improves MAP by 6.5% relative to baseline and 5.3% versus tuned BM25. Precision and Recall@10 decline slightly; MRR is lower than tuned BM25. The historical all-query optimization table remains separate.

Algorithm: rank with tuned BM25 (k1=2.5, b=.75); average normalized TF-IDF vectors of the initial top 10 hits; mix the normalized original query and centroid at .2/.8; normalize; score cosine. Final fusion is .25 × normalized BM25 + .75 × expanded cosine. Feedback assumes top hits are relevant and may drift.

## Reproduce

Install numpy, scipy, scikit-learn and Node.js, then run from the repository root:

```sh
python ranking_v2/experiment.py
python ranking_v2/test_feedback.py
python web/build_v2.py
```

The experiment records exact metrics, query IDs, and selected parameters in evaluation.json. The parity test checks the browser scoring implementation against independent Python reference calculations on both corpora. The original Streamlit application and notebooks remain intact.
