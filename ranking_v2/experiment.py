import json,re,random,math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
ROOT=Path(__file__).resolve().parents[1]
def data():
 h=(ROOT/'index.html').read_text()
 return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',h,re.S).group(1))
def matrices(c):
 terms=sorted(c['postings']); ids={t:i for i,t in enumerate(terms)}; N=len(c['docs'])
 row=[]; col=[]; val=[]
 for j,t in enumerate(terms):
  for i,n in c['postings'][t]: row.append(i);col.append(j);val.append(n)
 X=csr_matrix((val,(row,col)),shape=(N,len(terms)),dtype=np.float32)
 df=np.asarray((X>0).sum(axis=0)).ravel()
 length=np.asarray(c['lengths'],dtype=np.float32)
 return terms,ids,X,df,length
def representation(c,queries,ids):
 stop=set(c['stop']); result=[]
 for q in queries:
  counts={}
  for w in re.findall(r"[a-z]+(?:'[a-z]+)?|\d+",q.lower()):
   if w in stop: continue
   t=c['vocabulary'].get(w,w if w in ids else None)
   if t in ids: counts[ids[t]]=counts.get(ids[t],0)+1
  row=np.zeros(len(ids),dtype=np.float32)
  for i,n in counts.items():row[i]=n
  result.append(row)
 return np.array(result)
def tfidf(X,Q,df):
 N=X.shape[0]; idf=np.log10(N/df)
 Y=X.copy();Y.data=(1+np.log10(Y.data))*idf[Y.indices]
 Z=(1+np.log10(np.maximum(Q,1)))*idf*(Q>0)
 return normalize(Y),normalize(Z)
def bm25(X,Q,df,length,k,b):
 N=X.shape[0]; W=X.copy(); row=np.repeat(np.arange(N),np.diff(W.indptr))
 W.data=(W.data*(k+1))/(W.data+k*(1-b+b*length[row]/length.mean()))*np.log1p((N-df[W.indices]+.5)/(df[W.indices]+.5))
 return (W@Q.T).T
def rownorm(x):
 maxval=x.max(1,keepdims=True);return x/np.maximum(maxval,1e-9)
def stats(scores,docs,judgments,queries,subset):
 metrics=[]
 for i in subset:
  r=set(judgments[str(queries[i]['id'])]); s=scores[i]; order=np.argsort(-s,kind='stable'); rank=[docs[j][0] for j in order if s[j]>0]; hits=0; ap=0;rr=0
  for k,d in enumerate(rank,1):
   if d in r:
    hits+=1; ap+=hits/k
    if not rr:rr=1/k
  metrics.append((ap/len(r),rr,sum(d in r for d in rank[:10])/10,sum(d in r for d in rank[:10])/len(r)))
 return dict(zip(['map','mrr','p_at_10','r_at_10'],np.mean(metrics,axis=0).tolist()))
def run():
 D=data(); c=D['cisi']; path=ROOT/'nova-ir-final/nova-ir/data/cisi'; queries=json.loads((path/'queries.json').read_text()); rel=json.loads((path/'relevance.json').read_text()); queries=[q for q in queries if str(q['id']) in rel and rel[str(q['id'])]]
 order=list(range(len(queries))); random.Random(418).shuffle(order); tune=sorted(order[:52]); test=sorted(order[52:])
 terms,ids,X,df,l=matrices(c); Q=representation(c,[q['query'] for q in queries],ids);Y,Z=tfidf(X,Q,df)
 lexical=bm25(X,Q,df,l,1.5,.75); cosine=np.asarray(Y@Z.T).T
 configurations=[]; values={}
 def add(key,s):
  configurations.append((stats(s,c['docs'],rel,queries,tune)['map'],key)); values[key]=s
 add(('bm25',1.5,.75),lexical);add(('tfidf',),cosine)
 for k in [0.8,1.2,1.5,2,2.5]:
  for b in [0,.25,.5,.75,1]:
   if (k,b)==(1.5,.75):continue
   add(('bm25',k,b),bm25(X,Q,df,l,k,b))
 bestbm=max(x for x in configurations if x[1][0]=='bm25')
 for dim in [32,64,96,128]:
  svd=TruncatedSVD(n_components=dim,n_iter=5,random_state=418);dv=normalize(svd.fit_transform(Y)); qv=normalize(svd.transform(Z)); semantic=qv@dv.T
  for k,b in [(1.5,.75),bestbm[1][1:]]:
   lex=rownorm(values[('bm25',k,b)])
   for alpha in [.1,.2,.35,.5,.65,.8]:
    # positive semantic only; matches ranking display; no normalization beyond unit cosine
    add(('hybrid',dim,k,b,alpha), (1-alpha)*lex+alpha*np.maximum(semantic,0))
 # PRF/Rocchio: expand lexical query with centroid of top positive BM25 docs (TFIDF weights).
 for top in [3,5,10,20]:
  for k,b in [(1.5,.75),bestbm[1][1:]]:
   lex=values[('bm25',k,b)]; prf=[]
   for i,s in enumerate(lex):
    ranks=np.argsort(-s,kind='stable')[:top]; center=np.asarray(Y[ranks].mean(axis=0)).ravel()
    prf.append(center)
   feedback=normalize(np.array(prf))
   for mass in [.2,.35,.5,.65,.8]:
    candidate=normalize((1-mass)*Z+mass*feedback)
    scores=np.asarray(Y@candidate.T).T
    for alpha in [.25,.5,.75]:
     add(('feedback',top,k,b,mass,alpha),(1-alpha)*rownorm(lex)+alpha*np.maximum(scores,0))
 configurations.sort(reverse=True)
 print('Top tuning:',configurations[:15],flush=True)
 winner=configurations[0][1]; print('Winner:',winner,flush=True)
 candidates=[('TF-IDF',('tfidf',)),('BM25 baseline',('bm25',1.5,.75)),('Tuned BM25',bestbm[1]),('BM25 + feedback',winner)]
 results=[{'label':name,'config':list(key),'tuning':stats(values[key],c['docs'],rel,queries,tune),'test':stats(values[key],c['docs'],rel,queries,test)} for name,key in candidates]
 print('Test:',[(x['label'],x['test']) for x in results],flush=True)
 output={'method':'BM25 + pseudo-relevance feedback','selected_by':'Highest tuning MAP only','benchmark':'CISI','split_seed':418,
         'tuning_count':len(tune),'test_count':len(test),'tuning_query_ids':[queries[i]['id'] for i in tune],
         'test_query_ids':[queries[i]['id'] for i in test],'documents':len(c['docs']),
         'config':{'top':winner[1],'k1':winner[2],'b':winner[3],'feedbackMass':winner[4],'mix':winner[5]},
         'results':results,'tuning_candidates':len(configurations),
         'caveat':'Held-out for this experiment only; the original project used all CISI queries. The historical optimization table is not a held-out comparison. Feedback is lexical, not a trained neural embedding.'}
 (ROOT/'ranking_v2/evaluation.json').write_text(json.dumps(output,indent=2)+'\n')
 return D,queries,rel,tune,test,winner,values
if __name__=='__main__':run()
