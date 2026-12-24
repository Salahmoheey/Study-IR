// Standalone browser PRF (Rocchio + BM25); returns the shape used by rank().
// Call rankFeedback(query, collection, optionalConfig). Use scores and counts.
// Scores are dimensionless fusion values, not probabilities or cosine.
function rankFeedback(q,c,config={top:10,k1:2.5,b:.75,feedbackMass:.8,mix:.75}){
 const own=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
 const stops=new Set(c.stop),counts=new Map();
 for(const w of q.toLowerCase().match(/[a-z]+(?:'[a-z]+)?|\d+/g)||[]){
  if(stops.has(w))continue;
  const t=(own(c.vocabulary,w)?c.vocabulary[w]:undefined)||(own(c.postings,w)?w:null);
  if(t&&own(c.postings,t))counts.set(t,(counts.get(t)||0)+1);
 }
 const N=c.docs.length, lex=new Float64Array(N);
 if(!counts.size)return {scores:[],counts,feedbackTerms:[]};
 const {top,k1,b,feedbackMass,mix}=config;
 for(const [t,n] of counts){
  const p=c.postings[t],df=p.length,idf=Math.log1p((N-df+.5)/(df+.5));
  for(const [i,tf] of p)lex[i]+=n*idf*tf*(k1+1)/(tf+k1*(1-b+b*c.lengths[i]/Math.max(c.avg,1e-9)));
 }
 const order=Array.from(lex,(score,i)=>({score,i})).filter(r=>r.score>0).sort((a,b)=>b.score-a.score||a.i-b.i);
 if(!order.length)return {scores:[],counts,feedbackTerms:[]};
 const topIds=new Set(order.slice(0,top).map(x=>x.i)), max=order[0].score;
 const qv=new Map(); let qsq=0;
 for(const [t,n] of counts){const v=(1+Math.log10(n))*Math.log10(N/c.postings[t].length);qv.set(t,v);qsq+=v*v;}
 const qnorm=Math.sqrt(qsq)||1, centroid=new Map();let csq=0;
 for(const [t,postings] of Object.entries(c.postings)){
  const idf=Math.log10(N/postings.length); if(!idf)continue;
  let v=0;
  for(const [i,tf] of postings)if(topIds.has(i)&&c.norms[i]>0)v+=(1+Math.log10(tf))*idf/c.norms[i];
  v/=topIds.size;
  if(v){centroid.set(t,v);csq+=v*v;}
 }
 const cnorm=Math.sqrt(csq)||1,expanded=new Map();let esq=0;
 for(const t of new Set([...qv.keys(),...centroid.keys()])){
  const v=(1-feedbackMass)*(qv.get(t)||0)/qnorm+feedbackMass*(centroid.get(t)||0)/cnorm;
  if(v>0){expanded.set(t,v);esq+=v*v;}
 }
 const en=Math.sqrt(esq)||1,sim=new Float64Array(N);
 for(const [t,v] of expanded){
  const postings=c.postings[t],idf=Math.log10(N/postings.length),weight=v/en;
  for(const [i,tf] of postings)if(c.norms[i]>0)sim[i]+=weight*(1+Math.log10(tf))*idf/c.norms[i];
 }
 const scores=Array.from(lex,(bm,i)=>({i,score:(1-mix)*bm/max+mix*sim[i]})).filter(r=>r.score>0).sort((a,b)=>b.score-a.score||a.i-b.i);
 const feedbackTerms=[...expanded].filter(([t])=>!counts.has(t)).sort((a,b)=>b[1]-a[1]).slice(0,12).map(([term,w])=>({term,weight:w/en}));
 return {scores,counts,feedbackTerms};
}
