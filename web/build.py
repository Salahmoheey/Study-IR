"""Build the self-contained Nova IR public demo using the existing Python engines."""
import json, sys, os, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "nova-ir-final/nova-ir"
sys.path.insert(0, str(SOURCE))
os.chdir(SOURCE)
import nltk
# An offline build deliberately uses the source project's regex/stopword fallback.
nltk.download = lambda *args, **kwargs: False
from collections_io import load_crawled, load_cisi
from preprocessing import Preprocessor, STOP_WORDS, tokenize
from ir_engine import TFIDFEngine, BM25Engine
from collections import Counter

def export(docs, fields):
    pre = Preprocessor("porter")
    eng = TFIDFEngine(docs, pre, fields)
    bm = BM25Engine(docs, pre, fields, eng.docs_tokens)
    pos = eng.pos
    mapping = {w:pre.normalize_word(w) for d in docs for f in fields
               for w in tokenize(str(d.get(f) or "")) if not pre.is_stop(w)}
    # Only publish a short searchable preview; the source remains in the original repository.
    byid=eng.by_id
    compact = [[d,byid[d].get("title") or "Untitled",byid[d].get("url") or "",
                byid[d].get("author") or "", (byid[d].get("text") or "")[:1400]]
               for d in eng.doc_ids]
    return dict(docs=compact, vocabulary=mapping, postings={t:[[pos[d],tf] for d,tf in p]
                    for t,p in eng.index.postings.items()}, norms=eng.doc_norms.tolist(),
                lengths=bm.doc_len.tolist(), avg=bm.avgdl, fields=fields,
                stats=eng.index.stats(), stop=sorted(STOP_WORDS))
data={"web":export(load_crawled(),("title","text")),
      "cisi":export(load_cisi()[0],("title","author","text"))}
with open("data/cisi/optimization_results.csv") as f:
    rows=list(csv.DictReader(f))
data["benchmark"]={"count":len(rows),"best":rows[0],"tfidf":max((r for r in rows if r["Model"]=="TF-IDF"),key=lambda r:float(r["MAP"])), "queries":len(load_cisi()[2]),"rows":rows[:12]}
raw=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
template=(ROOT/"web/template.html").read_text()
(ROOT/"index.html").write_text(template.replace("/*__CORPUS__*/",raw))
print("Built",ROOT/"index.html",(ROOT/"index.html").stat().st_size,"bytes")
