import json, os, sys, subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]
S=R/"nova-ir-final/nova-ir";sys.path.insert(0,str(S));os.chdir(S)
import nltk
nltk.download=lambda *a,**kw:False
from collections_io import load_crawled,load_cisi
from ir_engine import TFIDFEngine,BM25Engine
from preprocessing import Preprocessor
expect=[]
for corpus,docs,fields in [('web',load_crawled(),('title','text')),('cisi',load_cisi()[0],('title','author','text'))]:
 pre=Preprocessor()
 for model,E in [('tfidf',TFIDFEngine),('bm25',BM25Engine)]:
  engine=E(docs,pre,fields)
  for q in ['information retrieval','machine learning','inverted index','document classification','zzzzzunknown']:
   results=engine.search(q,top_k=5)
   expect.append({'corpus':corpus,'model':model,'query':q,'expected':[[r['id'],r['score']] for r in results]})
out=subprocess.run(['node',str(R/'web/test_rank.js'),str(R/'index.html')],input=json.dumps(expect),text=True,check=True)
