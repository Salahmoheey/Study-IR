# Nova IR web experience

**Live demo:** https://salahmoheey.github.io/Study-IR/

A standalone browser app with TF-IDF and BM25, real ranked results from the original crawled web and CISI collections, score explanations, architecture and benchmark results. The original Streamlit application and notebooks remain unchanged.

## Rebuild

From the repository root, install NumPy and NLTK, then run `python web/build.py`. The generator uses the existing Python engines to export a Porter-stemmed index into the self-contained root `index.html`. It does not fetch additional documents. The demo maps known corpus tokens to their stems; unseen variants may not match.

## Verify

With Node.js and Python dependencies installed, run `python web/test_rank.py` to compare ranked IDs and scores across both models and collections.

GitHub Pages publishes the root of `main`. The full lab remains available at https://study-ir-x4sittjrmaw95yynejudxj.streamlit.app/.
