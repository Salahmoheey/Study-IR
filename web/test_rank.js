const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2],'utf8'),data=JSON.parse(html.match(/<script id="data" type="application\/json">([\s\S]*?)<\/script>/)[1]), script=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const core=script.slice(script.indexOf('const safe='),script.indexOf('function metric('));
const ctx={data};vm.createContext(ctx);vm.runInContext(core+';this.rank=rank;',ctx);
const tests=JSON.parse(fs.readFileSync(0,'utf8'));
for(const test of tests){const c=data[test.corpus],actual=ctx.rank(test.query,c,test.model).scores.slice(0,5).map(r=>[c.docs[r.i][0],Number(r.score.toFixed(4))]);assert.strictEqual(JSON.stringify(actual),JSON.stringify(test.expected),test.corpus+' '+test.model+' '+test.query)}
console.log('Parity verified:',tests.length,'queries/model/corpus combinations, ranking IDs and scores match original Python engines.');
