"""Check browser feedback against Python sparse-matrix reference for both collections."""
import subprocess,json
import numpy as np
from experiment import ROOT,data,matrices,representation,tfidf,bm25,rownorm,normalize
queries=['information retrieval','machine learning','inverted index','document classification','zzzzzunknown']
def run():
 D=data(); expected=[]
 for corpus in ['web','cisi']:
  c=D[corpus]; terms,ids,X,df,l=matrices(c);Q=representation(c,queries,ids);Y,Z=tfidf(X,Q,df);lex=bm25(X,Q,df,l,2.5,.75)
  for i,q in enumerate(queries):
   s=lex[i]
   top=np.argsort(-s,kind='stable'); top=top[s[top]>0][:10]
   if len(top):
    centroid=normalize(np.asarray(Y[top].mean(0)))[0]
    combined=normalize((.2*Z[i]+.8*centroid)[None,:])[0]
    semantic=np.asarray(Y@combined).ravel()
    score=.25*s/max(s.max(),1e-9)+.75*semantic
    order=np.argsort(-score,kind='stable');order=order[score[order]>0][:10]
    ranked=[[int(c['docs'][j][0]),float(score[j])] for j in order]
   else: ranked=[]
   expected.append(dict(corpus=corpus,query=q,ranked=ranked))
 subprocess.run(['node',str(ROOT/'ranking_v2/test_feedback.js'),str(ROOT/'index.html'),str(ROOT/'ranking_v2/rank_feedback.js')],input=json.dumps(expected),text=True,check=True)
if __name__=='__main__':run()
