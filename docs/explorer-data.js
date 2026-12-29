'use strict';
// No network reads for private files. Packaged references are lazy classic scripts
// so that the same handbook also opens directly from disk.
window.RunQAssets = Object.create(null);
const RunQData = (() => {
 const A = window.RunQAssets, requests = new Map(), decoded = new Map();
 const model = 'model/llama3_2_3b_instruct_q8.bin';
 const attached = new Map(), blocks = new Map(), parts = new Map();
 const files = () => Object.keys(A.weights.chunks);
 const has = name => attached.has(name);
 const raw = text => new DataView(Uint8Array.from(atob(text), ch=>ch.charCodeAt(0)).buffer);
 const table = name => A.tables['decoder/params/'+name];
 const cfgPath = (cfg,k) => D.parameters[cfg].environment[k];
 function load(key) {
   if (A[key]) return Promise.resolve();
   if (!requests.has(key)) {
     const job = new Promise((resolve,reject)=>{
       const script=document.createElement('script');
       script.src='data/'+key+'.js';
       script.onload=()=>A[key]?resolve():reject(Error(key));
       script.onerror=()=>reject(Error(key));
       document.head.appendChild(script);
     });
     requests.set(key,job.catch(err=>{requests.delete(key);throw err}));
   }
   return requests.get(key);
 }
 function bank(key) {
   if(!decoded.has(key)) decoded.set(key,raw(A[key]));
   return decoded.get(key);
 }
 function clear(){
   attached.clear();blocks.clear();parts.clear();
 }
 async function readBlock(blob,key,i){
   const {block,chunks}=A.weights, start=i*block;
   const data=await blob.slice(start,start+block).arrayBuffer();
   const dig=await crypto.subtle.digest('SHA-256',data);
   const hex=Array.from(new Uint8Array(dig),c=>c.toString(16).padStart(2,'0')).join('');
   if(hex!==chunks[key][i])throw Error('mismatch');
   return new Uint8Array(data);
 }
 // Content, not just the filename, distinguishes the two equal-size wo.bin files.
 // First identify the source, then authenticate each block before displaying it.
 async function attach(list){
   const added=[],failed=[];
   if(!globalThis.crypto?.subtle)throw Error('crypto');
   const basename=model.split('/').pop(), half=D.banks[model].bytes/2;
   const items=[];
   for(const file of list){
     if(file.name.endsWith('.bin'))items.push(file);
     for(const k of [1,2])if(file.name===basename+'.part'+k){
       if(file.size!==half)failed.push(file.name);
       else parts.set(k,file);
     }
   }
   if(parts.size===2){
     // Serve a virtual concatenation. Never read or copy a whole 3 GiB file.
     const a=parts.get(1), b=parts.get(2);
     const joined={name:basename,size:2*half,slice(start,end){
       if(end<=half)return a.slice(start,end);
       if(start>=half)return b.slice(start-half,end-half);
       return new Blob([a.slice(start),b.slice(0,end-half)]);
     }};
     parts.clear();
     try{await readBlock(joined,model,Math.floor(half/A.weights.block));items.push(joined)}
     catch{failed.push(b.name)}
   }
   for(const file of items){
     const pool=files().filter(name=>name.endsWith('/'+file.name));
     if(!pool.length)continue;
     let ok=false;
     for(const name of pool){
       if(file.size!==D.banks[name].bytes)continue;
       try{await readBlock(file,name,0)}catch{continue}
       attached.set(name,file);blocks.clear();
       added.push(name);ok=true;break;
     }
     if(!ok)failed.push(file.name);
   }
   if(has(model))parts.clear();
   return {added,failed,missingPart:parts.size?(parts.has(1)?2:1):0};
 }
 async function readSlice(name,offset,length){
   const file=attached.get(name);
   if(!file)return null;
   if(offset<0||offset+length>file.size)throw Error('bounds');
   const out=new Uint8Array(length), step=A.weights.block;
   for(let n=0;n<length;){
     const address=offset+n,i=Math.floor(address/step),key=name+':'+i;
     if(!blocks.has(key)){
       if(blocks.size>=8)blocks.delete(blocks.keys().next().value);
       blocks.set(key,readBlock(file,name,i));
     }
     let part;
     try{part=await blocks.get(key)}
     catch(err){blocks.delete(key);throw err}
     const start=address%step,take=Math.min(length-n,part.length-start);
     if(take<=0)throw Error('bounds');
     out.set(part.subarray(start,start+take),n);n+=take;
   }
   return new DataView(out.buffer);
 }
 const tensors=['Wq','Wk','Wv','Wo','W1','W2','W3','token','classifier','attention_norm','ffn_norm','final_norm'];
 function shape(t){
   const key=t==='classifier'?'token':t;
   const p=A.weights.layout[key],gain=!p.layer_stride;
   return {...p, key, gain, nRows:gain?1:p.rows, depth:gain?p.rows:p.layers, groups:p.columns/64};
 }
 function plane(cfg,t,l,row,g){
   const env=D.parameters[cfg].environment;
   const base=(l*3072+row);
   if(t==='Wo'){
     const direct=env.RUNQ_WO14_MODE==='direct24';
     return {path:env.RUNQ_WO14_TABLE,start:8+16*(base*48+g),stride:16,field:direct?0:8,
             index:0,frac:direct?24:32,bytes:8};
   }
   if(t==='W2'){
     const index=Math.floor(Number(env.RUNQ_W20_MODE)/3);
     return {path:env.RUNQ_W20_COEFFICIENTS,start:4+4*((index*28*3072+base)*128+g),
             stride:4,field:0,index,frac:[16,24,32][index],bytes:4};
   }
   if(t==='token')return {path:env.RUNQ_EMB16_COEFFICIENTS,start:16+8*(row*48+g),
                          stride:8,field:0,index:0,frac:40,bytes:8};
   if(t==='classifier'){
     const frac=Number(env.RUNQ_C26_BITS),index=(frac-16)/8;
     return {path:env.RUNQ_C26_TABLE,start:16+4*((index*128256+row)*48+g),
             stride:4,field:0,index,frac,bytes:4};
   }
   return null;
 }
 function gainSlice(cfg,t,l,g){
   const p=shape(t), start=g*64;
   const data=raw(A.weights.slices[p.key][l]);
   const final=t==='final_norm',path=final?cfgPath(cfg,'RUNQ_F25_TABLE'):D.parameters[cfg].arguments['-c'];
   const rows=A.tables[path];
   let frac,bits,lo,hi;
   if(final){
     [,bits,frac]=rows[5].map(Number);
     lo=-(2**(bits-1));hi=-lo-1;
   }else{
     const tag=t==='attention_norm'?'att_rmsnorm_compute':'ffn_rmsnorm_compute';
     const r=rows.find(v=>v[0]===tag&&Number(v[1])===l), field=k=>Number(r[rows[0].indexOf('weight_'+k)]);
     frac=-Math.log2(field('step'));lo=Math.round(field('min')*2**frac);hi=Math.round(field('max')*2**frac);
     bits=Math.round(Math.log2(hi-lo+1));
   }
   const items=Array.from({length:64},(_,j)=>{
     const col=start+j, source=data.getFloat32(4*col,true);
     const scaled=source*2**frac,rounded=(scaled<0?-1:1)*Math.floor(Math.abs(scaled)+0.5);
     const code=final?Number(rows[9+col][0]):Math.max(lo,Math.min(hi,rounded));
     return {col,code,value:code*2**-frac,source,scaled,rounded};
   });
   return {items,offset:p.offset+4*(l*p.columns+start),frac,bits,lo,hi,gain:true,final,path};
 }
 async function readGroup(cfg,t,l,r,g){
   const p=shape(t);
   if(p.gain)return gainSlice(cfg,t,l,g);
   const offset=p.offset+l*p.layer_stride+r*p.columns+g*64;
   const scaleOffset=p.scale_offset+l*p.layer_stride+4*(r*p.groups+g);
   const bankInfo=plane(cfg,t,l,r,g);
   let codes=null,scales=null,coefficient=null,series=[];
   if(r===0){
     const [w,s]=A.weights.slices[p.key][l];
     codes=raw(w);scales=raw(s);
   }else if(has(model)){
     [codes,scales]=await Promise.all([readSlice(model,offset,64),readSlice(model,scaleOffset-4*g,4*p.groups)]);
   }
   const scale=scales?.getFloat32(g*4,true)??null;
   const groups=Array.from({length:p.groups},(_,j)=>j);
   if(bankInfo){
     const {path,start,field,index,stride,bytes,frac}=bankInfo;
     const v=r===0?raw(A.weights.coeff[path][index][l]):await readSlice(path,start-g*stride,stride*p.groups);
     if(v){
       series=groups.map(j=>{
         const address=j*stride+field;
         const code=bytes===8?Number(v.getBigUint64(address,true)):v.getUint32(address,true);
         if(!Number.isSafeInteger(code)||code>=2**frac)throw Error('width');
         return code;
       });
       coefficient={code:series[g],frac,offset:start+field,path,bytes};
     }
   }else if(scale!==null){
     const name=t==='W1'||t==='W3'?'ffn':'qkv',path='decoder/params/shared/'+name+'.csv';
     const input=Math.fround(Number(A.tables[path].find(a=>Number(a[0])===l)[1]));
     const frac=Number(D.parameters[cfg].environment.RUNQ_COMBINED_FRACTIONAL);
     series=groups.map(j=>{
       const code=Math.floor(scales.getFloat32(4*j,true)*input*2**frac+0.5);
       if(code<0||code>=2**frac)throw Error('width');
       return code;
     });
     coefficient={path,input,frac,code:series[g],before:scale*input*2**frac,bytes:4};
   }
   const items=codes?Array.from({length:64},(_,j)=>{
     const col=g*64+j, code=codes.getInt8(r===0?col:j);
     return {col,code,value:Math.fround(code*scale)};
   }):[];
   return {items,offset,scaleOffset,scale,coefficient,bankInfo,bits:8,series};
 }
 function silu(cfg,mode){
   const path=cfgPath(cfg,'RUNQ_S19_TABLE'),v=bank('silu-'+cfg.split('_')[0]);
   const u=i=>v.getUint32(i,true);
   if(u(0)!==0x53313931)throw Error('header');
   let h=8;
   for(let i=0;i<mode;i++)h+=132+4*u(h+16);
   return {grid:u(h),bits:u(h+4),frac:u(h+8),outBits:u(h+12),n:u(h+16),bound:u(4),
           outFracs:over28().map(l=>u(h+20+l*4)),start:h+132,v,path};
 }
 function lut(cfg,type,mode){
   if(type==='rsqrt'){
     const path=D.parameters[cfg].arguments['-I'];
     const a=A.tables[path].filter(x=>x[0]==='lut').sort((a,b)=>a[2]-b[2]);
     return {path,n:a.length,frac:23,bits:24,code:i=>Number(a[i][3]),x:i=>i};
   }
   if(type==='rope'){
     const v=bank('rope8192');
     return {path:cfgPath(cfg,'RUNQ_ROPE_LUT'),n:8192*64,frac:30,bits:32,signed:true,
       code:i=>v.getInt32(i*8,true),other:i=>v.getInt32(i*8+4,true),addr:i=>8*i,x:i=>Math.floor(i/64)};
   }
   if(type==='silu'){
     const c=silu(cfg,mode);
     return {...c,signed:true,code:i=>c.v.getInt32(c.start+4*i,true),
             addr:i=>c.start+4*i,x:i=>i*2**-c.grid-c.bound};
   }
   const v=bank('softmax'),grid=v.getUint32(0,true),count=v.getUint32(4,true);
   const exp=type==='exp',start=exp?8:8+4*count;
   return {path:cfgPath(cfg,'RUNQ_SOFTMAX_INTEGER_TABLE'),n:exp?count:1024,bits:32,frac:exp?30:31,
      code:i=>v.getUint32(start+i*4,true),addr:i=>start+i*4,x:i=>exp?i*2**-grid:i};
 }
 return {model,shape,tensors,readGroup,plane,files,has,attach,clear,load,lut,silu,table};
})();
