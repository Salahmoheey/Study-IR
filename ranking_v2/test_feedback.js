const fs=require('fs'),vm=require('vm'),assert=require('assert');
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8').match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const ctx={};vm.createContext(ctx);vm.runInContext(fs.readFileSync(process.argv[3],'utf8')+';this.rankFeedback=rankFeedback',ctx);
const tests=JSON.parse(fs.readFileSync(0,'utf8'));
for(const t of tests){
 let c=data[t.corpus],a=ctx.rankFeedback(t.query,c).scores.slice(0,10).map(r=>[c.docs[r.i][0],r.score]);
 assert.equal(a.length,t.ranked.length,t.query);
 for(let i=0;i<a.length;i++){assert.equal(a[i][0],t.ranked[i][0],t.corpus+' '+t.query+' ID '+i);assert(Math.abs(a[i][1]-t.ranked[i][1])<1e-5,t.query+' score '+i)}
}
console.log('Verified BM25 + feedback parity:',tests.length,'queries; top 10 IDs and scores, tolerance 1e-5.');
