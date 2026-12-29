'use strict';
// Run with Node 20+ from any directory. No model, network, inference or compilation.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');
const root = path.join(__dirname, '..');
const doc = name => path.join(root, 'docs', name);
const json = name => JSON.parse(fs.readFileSync(path.join(root,name), 'utf8'));
const body = {innerHTML:'',contains:()=>false,querySelector:()=>null};
const browser = vm.createContext({
  atob, URLSearchParams, Blob, crypto:webcrypto,
  document:{addEventListener(){},querySelector:q=>q==='#exData'?body:null,querySelectorAll:()=>[]},
  setHash(){},lastURL:'',location:{href:''}
});
browser.window=browser;
for(const name of ['RQ.js','icons.js','reader.js','code.js','hardware.js','explorer-data.js','explorer.js',
    ...fs.readdirSync(doc('data')).filter(s=>s.endsWith('.js')).map(s=>'data/'+s)]){
  vm.runInContext(fs.readFileSync(doc(name),'utf8'),browser,{filename:name});
}
const {R,D,render}=vm.runInContext(`({
  R:RunQData,D,
  render(cfg,layer,params,chinese=false){
    zh=chinese;route=['explorer'];state={cfg,branch:cfg.split('_')[0]};
    Explorer.init(new URLSearchParams(params),layer);
    return Explorer.frame();
  }
})`,browser);
async function markup(cfg,layer,params,zh=false){
  body.innerHTML='';
  const first=render(cfg,layer,params,zh);
  if(first.includes('exLoading'))await new Promise(resolve=>setImmediate(resolve));
  const html=body.innerHTML||first;
  assert.doesNotMatch(html,/undefined|NaN|Infinity|exLoading|No values displayed|未顯示數值/);
  return html;
}
async function main(){
  const ids=D.config.slice(1),cfg='static_kv10';
  assert.equal(ids.length,4);
  assert.equal(R.files().length,6);
  const names=new Set();
  for(const id of ids){
    const def=json('decoder/configs/'+id+'.json');
    for(const value of Object.values({...def.arguments,...def.environment})){
      if(!value.startsWith('decoder/params/'))continue;
      names.add(value);
      if(!value.endsWith('.bin'))assert.ok(browser.RunQAssets.tables[value]?.length,value);
    }
    for(const t of R.tensors){
      const p=R.shape(t);
      for(let l=0;l<p.depth;l++){
        const data=await R.readGroup(id,t,l,0,p.groups-1);
        assert.equal(data.items.length,64);
        assert.equal(data.items[63].col,p.columns-1);
        if(data.gain)assert.ok(data.items.every(x=>x.code>=data.lo&&x.code<=data.hi));
        else{
          assert.equal(data.series.length,p.groups);
          assert.ok(data.series.every(v=>Number.isSafeInteger(v)&&v>=0&&v<2**data.coefficient.frac));
        }
      }
    }
    const wo=await R.readGroup(id,'Wo',27,0,47);
    assert.equal(wo.coefficient.path,def.environment.RUNQ_WO14_TABLE);
    assert.equal(wo.coefficient.frac,id.startsWith('static')?32:24);
    assert.equal(wo.coefficient.offset,8+16*(27*3072*48+47)+(id.startsWith('static')?8:0));
    const tied=await R.readGroup(id,'classifier',0,0,47);
    const embedding=await R.readGroup(id,'token',0,0,47);
    assert.equal(tied.offset,embedding.offset);
    assert.notEqual(tied.coefficient.path,embedding.coefficient.path);
    assert.equal((await R.readGroup(id,'Wq',0,1,0)).items.length,0);
    for(const [kind,n] of [['rope',524288],['rsqrt',256],['exp',50177],['recip',1024],['silu',55297]]){
      const a=R.lut(id,kind,2);
      assert.equal(a.n,n,kind);
      assert.ok(Number.isInteger(a.code(0))&&Number.isInteger(a.code(n-1)));
      const html=await markup(id,27,{view:'lut',lut:kind,index:n-1});
      assert.match(html,/exChosen/);
      assert.ok(html.includes(String(a.code(n-1))));
    }
  }
  assert.equal(names.size,32);
  const w=await markup(cfg,1,{tensor:'Wq'});
  for(const text of ['0x8D','1000 1101','0x13DCD78D','0.0005305733066052198','96829.46716116741','96,829','429,355,264']){
    assert.ok(w.includes(text),'Missing value or derivation: '+text);
  }
  const next=await markup(cfg,1,{tensor:'Wq',group:1},true);
  assert.ok(next.includes('81,744')&&next.includes('組和縮放係數'));
  for(const table of ['layer','integer','rms','input','qk','kv','attention','wo','res','ffn','final','settings']){
    for(const layer of [0,27])for(const zh of [false,true]){
      const html=await markup(cfg,layer,{view:'tables',table},zh);
      assert.equal((html.match(/data-select="cfg"/g)||[]).length,4);
    }
  }
  console.log('Passed: stored slices, gains, coefficient fields, LUT limits and displayed arithmetic.');
}
main().catch(err=>{console.error(err);process.exitCode=1});
