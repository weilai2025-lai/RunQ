'use strict';
const Explorer = (() => {
 const R=RunQData, A=window.RunQAssets;
 const choices = () => [['weights',T('Weights','權重')],['tables',T('Quantization','量化參數')],['lut',T('Lookup tables','查找表')]];
 const tables = () => [
  ['layer',T('Layer overview','逐層總覽')],['rms',T('RMSNorm · attention & FFN','RMSNorm · 注意力與前饋')],
  ['integer',T('RMSNorm · integer constants','RMSNorm · 整數常數')],['input',T('QKV & FFN · encoder','QKV 與前饋 · 輸入編碼')],
  ['qk',T('Q & K · before rotation','Q 與 K · 旋轉前')],['kv',T('KV cache · scales & writer','KV 快取 · 尺度與寫入')],
  ['attention',T('Scores & weighted V','注意力分數與 V 加權和')],['wo',T('Wo · input & scaling','Wo · 輸入與縮放')],
  ['res',T('Both residuals','兩處殘差')],['ffn',T('FFN · W1, W3, SiLU & W2','前饋 · W1、W3、SiLU 與 W2')],
  ['final',T('Final RMSNorm & classifier','最終正規化與分類器')],['settings',T('Configuration bindings','配置綁定')],
  ['source',T('Source table records','參數檔逐筆檢視')]];
 const lookups = () => [['rope','RoPE · cos / sin'],['rsqrt',T('RMSNorm · inverse square root','RMSNorm · 倒平方根')],['exp',T('Softmax · exponential','Softmax · 指數')],['recip',T('Softmax · reciprocal seed','Softmax · 倒數初值')],['silu','SiLU']];
 const names=()=>({token:T('Token embedding','詞嵌入'),classifier:T('Classifier','分類器'),attention_norm:T('Attention RMSNorm','注意力 RMSNorm'),ffn_norm:T('FFN RMSNorm','前饋 RMSNorm'),final_norm:T('Final RMSNorm','最終 RMSNorm')});
 const nameOf=t=>names()[t]||t;
 const capInt=(v,hi)=>Math.max(0,Math.min(hi,Math.trunc(+v)||0));
 const num=n=>Number(n).toLocaleString('en-US',{maximumFractionDigits:12});
 const sig=(n,d=9)=>Number(n.toPrecision(d)).toString();
 const bits=(code,width,radix=16)=>BigInt.asUintN(width,BigInt(code)).toString(radix).toUpperCase().padStart(Math.ceil(width/Math.log2(radix)),'0');
 const hex=(code,width)=>'0x'+bits(code,width);
 const fpHex=x=>{const v=new DataView(new ArrayBuffer(4));v.setFloat32(0,x);return hex(v.getUint32(0),32)};
 const word=(code,width)=>state.base==='hex'?hex(code,width):state.base==='bin'?bits(code,width,2):String(code);
 const OPT=(value,start,choices)=>choices.includes(value)?value:start;
 const ids=x=>x.map(v=>v[0]);
 const sourceFiles=()=>Object.entries({...D.parameters[state.cfg].arguments,...D.parameters[state.cfg].environment})
     .filter(([,v])=>v.startsWith('decoder/params/')&&!v.endsWith('.bin'))
     .sort(([a],[b])=>a.localeCompare(b)).map(([,v])=>v);
 const requested=()=>[state.cfg,state.tensor,state.l,state.xr,state.xg].join('/');
 let sliceKey='',slice=null,epoch=0,serial=0,shown=null;
 function init(p,layer){
   const s=state;
   s.l=layer===undefined?1:capInt(layer,27);
   s.view=OPT(p.get('view'),'weights',ids(choices()));
   s.tensor=OPT(p.get('tensor'),'Wq',R.tensors);
   s.xt=OPT(p.get('table'),'layer',ids(tables()));
   s.xlut=OPT(p.get('lut'),'rope',ids(lookups()));
   s.base=OPT(p.get('base'),'dec',['dec','hex','bin']);
   s.xm=p.has('mode')?capInt(p.get('mode'),3):2;
   s.xzoom=p.get('zoom')==='near'?'near':'full';
   s.xi=capInt(p.get('index'),524287);
   s.xr=capInt(p.get('row'),128255);s.xg=capInt(p.get('group'),127);s.xj=capInt(p.get('lane'),63);
   s.xfile=capInt(p.get('file'),sourceFiles().length-1);s.xrecord=capInt(p.get('record'),100000);
 }
 function hash(){
   const s=state, p=new URLSearchParams({view:s.view});
   const src=s.xt==='source'?{file:s.xfile,record:s.xrecord}:{};
   const values=s.view==='weights'?{tensor:s.tensor,row:s.xr,group:s.xg,lane:s.xj}:
     s.view==='lut'?{lut:s.xlut,index:s.xi,...s.xlut==='silu'?{mode:s.xm}:{}}:{table:s.xt,...src};
   for(const [k,v] of Object.entries(values))p.set(k,v);
   if(s.base!=='dec')p.set('base',s.base);
   if(s.view==='lut'&&s.xzoom==='near'&&s.xlut!=='rope')p.set('zoom','near');
   return `#explorer/${s.cfg}/${s.l}?${p}`;
 }
 function set(k,v){
   const s=state;
   if(k==='tensor'){s.xr=0;s.xg=0;s.xj=0}
   if(k==='xlut'){s.xi=0;s.xm=2;s.xzoom='full'}
   if(k==='xfile')s.xrecord=0;
   if(k==='xpos'){s.xi=capInt(v,8191)*64+s.xi%64;return}
   if(k==='xpair'){s.xi=Math.floor(s.xi/64)*64+capInt(v,63);return}
   if(k==='branch'){s.branch=v;s.cfg=v+'_'+s.cfg.split('_')[1];return}
   if(k==='cache'){s.cfg=s.branch+'_kv'+v;return}
   if(k==='xjump'){s.view='weights';s.tensor=v;s.xr=s.xg=s.xj=0;return}
   if(k==='xlook'){s.view='lut';s.xlut=v;s.xi=0;s.xm=2;return}
   if(k==='xparam'){s.view='tables';s.xt=v;return}
   s[k]=['l','xr','xg','xj','xi','xm','xfile','xrecord'].includes(k)?Number(v):v;
 }
 function pick(k,v,label,cls='',extra=''){
   return `<button type="button" class="${cls}" data-select="${k}" data-value="${e(v)}" ${extra}>${label}</button>`;
 }
 const tool=(act,ic,label,cls='')=>`<button type="button" class="exTool ${cls}" data-xdo="${act}" title="${label}" aria-label="${label}">${icon(ic,16)}${label}</button>`;
 function stepper(k,label,v,hi){
   const arrow=(d,ic)=>pick(k,v+d,icon(ic,15),'',`title="${label} ${d<0?'−1':'+1'}" aria-label="${label} ${d<0?'−1':'+1'}" ${(v+d<0||v+d>hi)?'disabled':''}`);
   return `<div class="control exStepper"><span>${label}</span><div>${arrow(-1,'ChevronLeft')}<input type="number" data-field="${k}" aria-label="${label}" value="${v}" min="0" max="${hi}" step="1">${arrow(1,'ChevronRight')}</div></div>`;
 }
 const bases=()=>tabs(T('Number format','顯示進位'),'base',state.base,[['dec','DEC'],['hex','HEX'],['bin','BIN']]);
 const small=(k,v,extra='')=>`<div><dt>${k}</dt><dd>${mono(v)}${extra}</dd></div>`;
 const srcRef=(path,tag='')=>fileLink(path,0,tag||path.replace('decoder/params/',''));
 const endLinks=(n,tensor='')=>`<div class="guideLinks">
   ${anchor('config/'+state.cfg+'/'+state.l,T('Layer map','逐層參數'))}
   ${anchor('code/'+state.cfg+'/'+n,T('C walkthrough','對應 C 程式'))}
   ${tensor?anchor('rtl/row/'+state.l+'/'+state.xg+'/'+state.cfg+'?tensor='+tensor+'&amp;row='+state.xr,T('RTL word layout','RTL 字組排列')):''}
   ${anchor('access',T('Model files','模型檔案'))}</div>`;
 function frame(){
   const s=state;
   return `<article class="ex ${s.branch==='direct24'?'direct':''}">
   <div class="exHeading"><h1>${T('Weights &amp; parameters','權重與量化參數')}</h1>
   ${tool('files','FolderOpen',T('Local files','本機檔案')+(R.has(R.model)?' ✓':''),'exConnect')}</div>
   <div class="exNav">${choices().map(([v,label])=>pick('view',v,icon(({weights:'LayoutGrid',tables:'SlidersHorizontal',lut:'ChartLine'})[v],17)+label,'',`aria-pressed="${s.view===v}"`)).join('')}</div>
   <div class="fields exConfig">
   <div class="control"><span>Wo</span>${branchTabs(s.branch)}</div>
   <div class="control"><span>${T('Cache','快取')}</span>${tabs('KV','cache',Number(s.cfg.split('kv')[1]),[[8,'KV8'],[10,'KV10']])}</div>
   ${opt(T('Layer','層號'),'l',s.l,over28())}<span class="exId">${mono(s.cfg)}</span></div>
   <div id="exData">${content()}</div></article>`;
 }
 function content(){
   const s=state, token=++serial;
   shown=null;
   const want=['tables'];
   if(s.view==='weights')want.push('weights');
   if(s.view==='lut'&&s.xlut!=='rsqrt')want.push(({rope:'rope8192',exp:'softmax',recip:'softmax',silu:'silu-'+s.branch})[s.xlut]);
   if(s.view==='tables'&&s.xt==='ffn')want.push('silu-static','silu-direct24');
   const waiting=p=>{
     const current=$('#exData'), active=document.activeElement;
     const profile=active?.matches('.exBar');
     const y=active?.getBoundingClientRect().top;
     const field=current?.contains(active)&&active.dataset.field;
     const keep=current?.querySelector('.exGrid')&&s.view==='weights';
     const open=keep?[...current.querySelectorAll('details[open]')].map(el=>el.className):[];
     const height=keep?current.offsetHeight:0;
     p.then(()=>{
       if(token!==serial||route[0]!=='explorer'||!$('#exData'))return;
       $('#exData').innerHTML=content();
       setHash();lastURL=location.href;
       for(const item of $$('#exData details'))if(open.includes(item.className))item.open=true;
       const target=profile?$('.exBar[aria-pressed=true]'):field?$('#exData [data-field="'+field+'"]'):null;
       if(target&&document.activeElement===document.body){
         target.focus({preventScroll:true});
         if(profile&&y>60&&y<innerHeight)window.scrollBy(0,target.getBoundingClientRect().top-y);
       }
     })
      .catch(()=>{if(token===serial&&$('#exData'))$('#exData').innerHTML=issue()});
     return `<p class="exLoading" style="height:${height}px" role="status">${T('Reading the selected data…','正在讀取選取的資料…')}</p>`;
   };
   if(want.some(k=>!A[k]))return waiting(Promise.all(want.map(R.load)));
   if(s.view==='lut')return lookView();
   if(s.view==='tables')return tableView();
   const p=R.shape(s.tensor);
   s.xr=capInt(s.xr,p.nRows-1);s.xg=capInt(s.xg,p.groups-1);
   const key=requested()+'/'+epoch;
   if(sliceKey===key)return weightView(slice,p);
   return waiting(R.readGroup(s.cfg,s.tensor,p.depth===1?0:s.l,s.xr,s.xg).then(result=>{
     if(token===serial){slice=result;sliceKey=key}
   }));
 }
 function issue(){
   return note(T('No values displayed','未顯示數值'),T('The source was unavailable or did not match this release. Reopen the original files, or return to the included row.','讀取失敗或檔案與此版本不符。請重新選取原始檔或回到內附的第 0 列。'),'warn')+
        `<div class="guideLinks">${tool('reset','RotateCcw',T('Reset view','重設檢視'))}${tool('files','FolderOpen',T('Local files','本機檔案'))}</div>`;
 }
 function heat(items,bitsCount,selected){
   const max=Math.max(...items.map(x=>Math.abs(x.code)),1);
   const codeCell=({code,col,value},j)=>{
     const a=Math.abs(code)/max;
     const c=!code?'#f1f5f5':code>0?'#0b7164':'#aa4e1e';
     const tint=!code?0:Math.round(9+91*a);
     const label=`${T('Column','欄')} ${col}: ${code} · ${hex(code,bitsCount)} · ${sig(value)}`;
     const display=state.base==='dec'?code:bits(code,bitsCount,state.base==='hex'?16:2);
     const short=String(display).length<7?display:String(display).match(/.{1,4}/g).join('<wbr>');
     return pick('xj',j,short,'exCell',`aria-pressed="${j===selected}" tabindex="${j===selected?0:-1}" title="${label}" aria-label="${label}" style="--tint:${tint}%;--tone:${c};--txt:${tint>=78?'white':'#081c21'}"`);
   };
   const range=Array.from({length:8},(_,i)=>i);
   return `<div class="exGrid ${bitsCount>8?'exWide':''} ex-${state.base}" role="group" aria-label="${T('64 stored codes','64 個編碼')}">
   <span></span>${range.map(i=>`<span>+${i}</span>`).join('')}
   ${range.map(i=>`<span>${items[i*8].col}</span>`+items.slice(i*8,i*8+8).map((x,k)=>codeCell(x,i*8+k)).join('')).join('')}</div>
   <div class="exScale"><span>−${num(max)}</span><i></i><span>0</span><i></i><span>+${num(max)}</span></div>`;
 }
 function histogram(items){
   const a=items.map(i=>i.code),lo=Math.min(...a),hi=Math.max(...a);
   const span=Math.max(Math.abs(lo),Math.abs(hi),1),w=Math.max(1,Math.ceil(span/8));
   const bins=Array(17).fill(0);
   for(const v of a)bins[8+Math.sign(v)*Math.ceil(Math.abs(v)/w)]++;
   const peak=Math.max(...bins);
   const label=i=>i===8?'0':i<8?`${(i-8)*w}…${(i-7)*w-1}`:`${(i-9)*w+1}…${(i-8)*w}`;
   return `<section class="exDist">
    <div class="sectionline"><h3>${T('Distribution · 64 codes','當前組分布 · 64 個編碼')}</h3><span class="minor">${T('Min','最小')} ${num(lo)} · ${T('Max','最大')} ${num(hi)} · ${T('Zeros','零值')} ${bins[8]}</span></div>
    <div class="exHist">${bins.map((n,i)=>`<div title="${label(i)}: ${n}"><i style="height:${n/peak*76}%;background:${i===8?'#7a8c90':i<8?'#b05a30':'#167868'}">${n?`<b>${n}</b>`:''}</i></div>`).join('')}</div>
    <div class="exAxis"><span>−${num(8*w)}</span><span>0</span><span>+${num(8*w)}</span></div>
    <p class="minor">${T('Signed code · count per bin. Bin width: ','有號編碼 · 每組區間的筆數。區間寬度：')}${num(w)}${T('; zero has its own bin.','；零值獨立計數。')}</p>
   </section>`;
 }
 function inspect(g,x){
   const a=g.offset+state.xj*(g.gain?4:1);
   return `<section class="exInspect" aria-live="polite">
     <div class="exEyeline">${T('Column','欄')} ${x.col} <span>${g.gain?'Q'+(g.bits-1-g.frac)+'.'+g.frac:'int8'}</span></div>
     <div class="exValue">${num(x.code)}</div>
     <div class="exRaw">${mono(hex(x.code,g.bits))} ${mono(bits(x.code,g.bits,2).match(/.{1,4}/g).join(' '))}</div>
     <dl>${g.gain?small(T('Original gain · FP32','原始增益 · FP32'),String(x.source)):
       small(T('Checkpoint scale · FP32','權重檔組尺度 · FP32'),String(g.scale))}
       ${small(g.gain?T('Decoded fixed-point gain','固定點增益還原值'):T('Reconstructed Q8 weight','Q8 權重還原值'),String(x.value))}
       ${small(T('Checkpoint byte','權重檔位元組偏移'),num(a)+' · '+hex(a,32))}
     </dl>
     <p class="exCalc">${g.gain?`${x.code} × 2<sup>−${g.frac}</sup>`:`FP32(${x.code} × ${g.scale})`} = ${x.value}</p>
   </section>`;
 }
 function rowWord(g){
   if(g.gain||!g.items.length)return '';
   const start=state.xj&~3, cells=g.items.slice(start,start+4);
   const bytes=cells.map(x=>bits(x.code,8));
   const index=cells[0].col/4, width=state.tensor==='token'?64:32;
   const coeffIndex=R.shape(state.tensor).columns/4+state.xg*width/32;
   const c=g.coefficient;
   const packed='0x'+bytes.slice().reverse().join('');
   return `<details class="exExplain exWord"><summary>${T('RTL row image','RTL 列映像')} · ${T('word','字組')} ${index} = ${packed}</summary>
    <p>${T('Each 32-bit word in row.bin packs four consecutive int8 codes. The lowest column goes in bits 7:0. The addresses below are local to that one row, not the checkpoint.','row.bin 的每個 32 位元字組存放 4 個連續的 int8 編碼，最小欄號放在位元 7:0。這裡的位址從該列起算，不是原始權重檔的位址。')}</p>
    <div class="exPacked">${cells.map((x,i)=>`<div class="${i===state.xj%4?'exSelected':''}"><span>${T('Col.','欄')} ${x.col} · [${8*i+7}:${8*i}]</span><code>${x.code} · 0x${bytes[i]}</code></div>`).reverse().join('')}</div>
    ${c?`<p>${T('Coefficient','係數')} · ${width} bit · ${T('word','字組')} ${coeffIndex}${width===64?'–'+(coeffIndex+1):''} · ${mono(hex(c.code,width))}${width===64?T(' · low word first',' · 低位字組在前'):''}</p>`:''}
    ${fileLink('rtl/images.py',98,'rtl/images.py · row_image')}</details>`;
 }
 function groupDetails(g){
   const x=g.items[state.xj],c=g.coefficient;
   if(g.gain)return `<details class="exExplain"><summary>${T('Gain encoding and source','增益編碼和來源')}</summary>
   ${srcRef(g.path)}<p>${g.final?T('This code comes from the final gain table.','編碼直接來自最終正規化增益表。'):
   T('Multiply the stored gain by the inverse step. Round ties away from zero, then clamp to the code range.','原始增益除以間距，恰好半格時向遠離零的方向取整，再限制於編碼範圍。')}</p>
   ${!g.final?mono(`${x.source} × 2^${g.frac} = ${x.scaled} → ${x.rounded} → ${x.code}`):''}
   <p>${T('Signed code range','有號編碼範圍')} ${mono(`[${g.lo}, ${g.hi}]`)} · ${T('Absolute gain error','增益絕對誤差')} ${mono(`|${x.source} − ${x.value}| = ${Math.abs(x.source-x.value)}`)}</p></details>`;
   if(!c)return '';
   const frac=c.frac,derived=c.input!==undefined;
   return `<section class="exCoef">
    <div class="sectionline"><h3>${state.tensor==='token'?T('Embedding multiplier','詞嵌入乘數'):T('Group multiplier','組和縮放係數')}</h3>
     ${srcRef(c.path)}</div>
    <dl class="exMetrics">${small(T('Unsigned code','無號編碼')+' · U0.'+frac,num(c.code))}
    ${small((derived?T('Prepared','預先算出'):T('File field','檔案欄位'))+' · '+(8*c.bytes)+' bit',hex(c.code,8*c.bytes))}
    ${small(T('Value · code / 2','代表值 · 編碼 / 2')+`<sup>${frac}</sup>`,sig(c.code*2**-frac,12))}
    ${derived?small(T('Activation scale','輸入尺度'),String(c.input)):small(T('File byte','檔案位元組偏移'),num(c.offset))}</dl>
    ${rowProfile(g.series)}
    <details class="exExplain"><summary>${T('Encoding and byte offsets','編碼與位元組位置')}</summary>
    <p>${mono(c.path)} · ${mono(bits(c.code,8*c.bytes,2).match(/.{4}/g).join(' '))}</p>
    ${derived?`<p>${T('Before inference, the two FP32 scales are multiplied in double precision. The positive result is rounded to the nearest code, with ties rounded up. During inference the integer group sum uses this fixed-point multiplier.','推論前先以雙精度計算兩個 FP32 尺度的乘積，換算成最接近的正整數編碼，恰好半格時進位。推論時，整數組和直接乘上這個固定點係數。')}</p>
      ${mono(`${g.scale} × ${c.input} × 2^${frac} = ${c.before}`)}<br>${mono(`floor(${c.before} + 0.5) = ${c.code} ∈ [0, ${2**frac-1}]`)}`:
      `<p>${T('Read the deployed field, little-endian. This is a stored coefficient, not a recalibration.','按小端序讀取所選配置的欄位，直接使用已儲存的係數，不重新校準。')} ${mono(hex(c.offset,32))} · ${mono(g.bankInfo.path.split('/').pop())} · ${state.tensor==='Wo'?(state.branch==='static'?'c.int8':'c.direct'):T('plane ','平面 ')+g.bankInfo.index}</p>`}
    ${x?`<p>${T('Q8 group / scale offsets in checkpoint (bytes)','Q8 組首與尺度在權重檔內的位元組偏移')} ${mono(num(g.offset)+' / '+num(g.scaleOffset))} · FP32 ${mono(fpHex(g.scale))}.</p>`:''}
    </details></section>`;
 }
 function rowProfile(codes){
   const s=state, hi=Math.max(...codes,1), range=T('Group','組號');
   return `<div class="exTrend exProfile">
    <div class="sectionline"><b>${T('Coefficients across row ','整列係數 · 列號 ')}${s.xr}</b>
    <span>${range} ${s.xg} · ${num(codes[s.xg])}</span></div>
    <div class="exBars" style="--groups:${codes.length}">${codes.map((v,i)=>{
      const msg=range+' '+i+': '+num(v);
      return pick('xg',i,`<i style="height:${v/hi*100}%"></i>`,'exBar',`aria-label="${msg}" title="${msg}" aria-pressed="${s.xg===i}" tabindex="${s.xg===i?0:-1}"`);
    }).join('')}</div>
    <div class="exAxis"><span>G0</span><span>${T('Code','編碼')} 0–${num(hi)}</span><span>G${codes.length-1}</span></div></div>`;
 }
 function weightView(g,p){
   const s=state, t=s.tensor, gain=g.gain, single=p.depth===1;
   const missing=!g.items.length, needPlane=g.bankInfo&&!g.coefficient;
   const mod={token:9,classifier:32,Wq:14,Wk:14,Wv:14,W1:27,W3:27,W2:29,Wo:24,final_norm:31,ffn_norm:26,attention_norm:11}[t];
   const b=s.xg*64;
   const provenance=gain?T('All gain vectors included','內附完整增益向量'):
     !s.xr?T('Row 0 included · connect local files for other rows','內附第 0 列，其他列由本機讀取'):
     missing?T('Checkpoint not connected','尚未選取權重檔'):T('Local checkpoint · checked blocks','本機權重 · 已核對所讀區塊');
   const needs=[missing&&R.model,needPlane&&g.bankInfo.path].filter(Boolean);
   if(!missing)shown={name:`${s.cfg}-${t}-L${single?0:s.l}-R${s.xr}-G${s.xg}`,rows:g.items.map((x,i)=>({
     configuration:s.cfg,tensor:t,layer:single?'global':s.l,row:s.xr,group:s.xg,column:x.col,
     checkpoint_byte:g.offset+i*(gain?4:1),code:x.code,hex:hex(x.code,g.bits),binary:bits(x.code,g.bits,2),
     original_gain:x.source,scale:g.scale,reconstructed:x.value,coefficient:g.coefficient?.code,fraction:g.coefficient?.frac??g.frac
   }))};
   return `<div class="fields exSelectors">
    ${opt(T('Tensor','矩陣'),'tensor',t,R.tensors.map(k=>[k,nameOf(k)]))}
    ${!gain?stepper('xr',T('Row','列號')+' · 0–'+(p.nRows-1),s.xr,p.nRows-1):''}
    ${stepper('xg',T(gain?'Block':'Group',gain?'區塊':'組號')+' · 0–'+(p.groups-1),s.xg,p.groups-1)}
    <div class="exRight">${bases()}</div></div>
    <div class="exOrigin">${icon(s.xr?'HardDrive':'Database',14)}${provenance}${single?' · '+T('Global tensor, independent of layer','全域矩陣，與層號無關'):''}</div>
    ${needs.length?note(T('Connect the matching files','請選取對應檔案'),needs.map(mono).join('<br>')+`<span class="guideLinks">${tool('files','FolderOpen',T('Local files','本機檔案'))} ${pick('xr',0,T('Return to row 0','返回第 0 列'),'exLink')}</span>`,'warn'):''}
    ${!missing?`<div class="exPair"><section>
     <div class="sectionline"><h2>${nameOf(t)} · ${T('columns','欄')} ${b}–${b+63}</h2>${tool('csv','Download','CSV')}</div>
     ${heat(g.items,g.bits,s.xj)}</section>${inspect(g,g.items[s.xj])}</div>`:''}
    ${!missing&&!gain?`<p class="minor exContext">${T('The FP32 scale reconstructs the stored weight for inspection. The fixed-point decoder uses integer codes and the group multiplier.','FP32 尺度用來還原權重檔中的數值，供讀者核對。固定點解碼器使用整數編碼和下方的縮放係數。')}</p>`:''}
    ${rowWord(g)}${groupDetails(g)}${!missing?histogram(g.items):''}
    ${endLinks(mod,gain?'':t)}`;
 }
 const stages=()=>['Input','Square','Sum of squares','Mean square','Inverse RMS','Gain','Normalized','Output'].map((n,i)=>T(n,['輸入','平方','平方和','均方','均方根倒數','增益','正規化結果','輸出'][i]));
 const qfmt=(bits,f,u=0)=>(+u?'U':'Q')+(Number(bits)-Number(f)-(+u?0:1))+'.'+f;
 function parameters(cfg,l,kind){
   const {r,groups,env,c,isStatic}=layerData(cfg,l);
   const tbl=path=>A.tables[path], rows=[], files=[];
   const file=(path)=>{files.push(path);return tbl(path)};
   const add=(title,val)=>rows.push([title,String(val===''||val===undefined?T('Bypassed','略過'):val)]);
   const put=(...index)=>index.forEach(i=>{
     for(const [k,desc,value] of groups[i][2])add(desc,value??r[k]);
   });
   if(kind==='layer'){
     put(0,1,2,3,4);
     add(T('Embedding · multiplier','詞嵌入 · 乘數'),'U0.40');
     add(T('Embedding · RMSNorm input','詞嵌入 · 正規化輸入'),'Q0.15');
     add(T('Embedding · skip fraction','詞嵌入 · 殘差小數位'),'31');
     add(T('RoPE · cosine / sine','RoPE · 餘弦與正弦'),'Q1.30');
     add(T('Softmax · probability fraction','Softmax · 機率小數位'),'30');
     files.push('decoder/layers.csv');
   }else if(kind==='rms'){
     const block=file(c.arguments['-c']);
     for(const [i,tag] of ['att','ffn'].entries()){
       const row=block.find(a=>a[0]===tag+'_rmsnorm_compute'&&+a[1]===l);
       const prefix=i?'FFN · ':'Attn · ';
       add(prefix+T('Nominal bits','基準位寬'),row[2]);
       add(prefix+T('Scale shift','尺度位移'),row[3]);
       stages().forEach((name,j)=>{
         const [step,min,max]=row.slice(4+3*j,7+3*j).map(Number);
         const width=Math.round(Math.log2((max-min)/step+1));
         add(prefix+name,qfmt(width,-Math.log2(step),min===0));
         add(prefix+name+T(' · step',' · 間距'),step);
         add(prefix+name+T(' · range',' · 範圍'),min+' … '+max);
       });
     }
   }else if(kind==='integer'){
     for(const [tag,k,j,v] of file(c.arguments['-I']).slice(1))if(tag!=='lut')add(tag+' · '+k,v);
   }else if(kind==='input'){
     put(0);
     for(const a of file(env.RUNQ_FIXED_ENCODER_TABLE).slice(1).filter(a=>+a[0]===l)){
       const site=+a[1]?'W1 / W3':'Q / K / V';
       add(site+T(' · input fraction',' · 輸入小數位'),a[2]);
       add(site+T(' · product bits',' · 乘積位寬'),a[5]);
     }
     add(T('Group coefficient fraction','組和係數小數位'),env.RUNQ_COMBINED_FRACTIONAL);
     files.push(c.arguments['-u'],c.arguments['-U']);
   }else if(kind==='qk'){
     add(T('Width before rotation','旋轉前位寬'),env.RUNQ_QK_BITS);
     add('Q',r.Q_before_RoPE);add('K',r.K_before_RoPE);
     add(T('Q at dot product','點積使用的 Q'),r.Q_at_dot);
     files.push(env.RUNQ_QK_TABLE,env.RUNQ_ATTENTION_INTEGER_TABLE);
   }else if(kind==='kv'){
     add(T('Bits per element','每個元素位寬'),r.cache_bits);
     const x=2**(+r.cache_bits-1)-1;
     add(T('Symmetric codes','對稱編碼範圍'),-x+' … '+x);
     for(const key of ['K','V']){
       add(key+T(' · scale',' · 尺度'),r[key+'_scale']);
       add(key+T(' · reciprocal code',' · 倒數編碼'),r[key+'_write_inverse_code']);
       add(key+T(' · fractional bits',' · 小數位'),r[key+'_write_inverse_f']);
     }
     files.push(c.arguments['-g'],env.RUNQ_KV27_TABLE);
   }else if(kind==='attention'){
     const att=file(env.RUNQ_ATTENTION_INTEGER_TABLE)[l+1], wv=file(env.RUNQ_WEIGHTED_V_TABLE)[l+1];
     add('Q · F',att[1]);add(T('Score format','分數格式'),r.score);
     add(T('K scale','K 尺度'),att[4]);add(T('Score scale','分數尺度'),att[5]);
     add(T('Score multiplier','分數乘數'),att[3]+' × 2^−'+r.score_factor_f);
     add('Softmax · '+T('grid fraction','格點小數位'),env.RUNQ_SOFTMAX_INTEGER_BITS);
     add('V · '+T('scale','尺度'),wv[4]);add(T('V multiplier','V 乘數'),wv[3]+' × 2^−'+wv[2]);
     add('Weighted V',r.weighted_V);
   }else if(kind==='wo'){
     for(const [k,desc,value] of groups[2][2].slice(0,4))add(desc,value??r[k]);
     add(T('Loaded field','使用欄位'),isStatic?'c.int8':'c.direct');
     add(T('Coefficient file','係數檔'),env.RUNQ_WO14_TABLE.replace('decoder/params/',''));
     if(isStatic)files.push(env.RUNQ_WO_STATIC_TABLE);
   }else if(kind==='res'){
     add(T('Shared width','共用位寬'),env.RUNQ_R22_BITS);
     add(T('Active sites · mask','啟用位置 · 遮罩'),env.RUNQ_R22_MASK);
     add(T('First residual','第一次殘差'),r.residual1);add(T('Second residual','第二次殘差'),r.residual2);
     files.push(env.RUNQ_RES15_FORMAT,env.RUNQ_R21_FORMAT);
   }else if(kind==='ffn'){
     put(3);
     const t=R.silu(cfg,+env.RUNQ_S19_MODE);
     add(T('SiLU grid fraction','SiLU 格點小數位'),t.grid);
     add(T('Gated output','閘控輸出'),qfmt(t.outBits,t.outFracs[l]));
     add(T('W2 group multiplier','W2 組和乘數'),'U0.32');
     files.push(env.RUNQ_F18_FORMAT,env.RUNQ_W20_FORMAT);
   }else if(kind==='final'){
     const a=file(env.RUNQ_F25_TABLE);
     stages().forEach((key,i)=>add(key,qfmt(...a[i].slice(1))));
     add(T('Epsilon code','ε 編碼'),a[8][0]);put(4);
   }else if(kind==='settings'){
     Object.entries({...c.arguments,...env}).forEach(([k,v])=>add(k,v));
     files.push('decoder/configs/'+cfg+'.json');
   }
   return {rows,files};
 }
 const rawHead={
   'kv_writer.csv':['layer','K=0 / V=1','cache bits','fraction','reciprocal code','scale'],
   'kv24.csv':['layer','K=0 / V=1','reciprocal bits','fraction','reciprocal code','scale'],
   'qk.csv':['layer','Q=0 / K=1','fraction'],
   'ffn18.txt':['layer','W1=0 / W3=1','F · 16','F · 24','F · 32'],
   'ffn_residual.txt':['layer','F · 16','F · 24','F · 32'],
   'w2.txt':['layer','F · 16','F · 24','F · 32']
 };
 function sourceView(){
   const s=state, files=sourceFiles(), path=files[s.xfile], rows=A.tables[path], key=path.split('/').pop();
   const header=rawHead[key]|| (key.endsWith('.csv')?rows[0]:null);
   const start=header===rows[0]?1:0,count=rows.length-start;
   s.xrecord=capInt(s.xrecord,count-1);
   const i=s.xrecord,row=rows[start+i];
   let labels=header;
   if(key==='attention_residual.txt')labels=['base bits',...over28().map(x=>'L'+x+' · F')];
   if(key==='final_norm.txt')labels=i<8?['stage','bits','fraction','unsigned']:i===8?['epsilon']:['gain ['+(i-9)+']'];
   shown={name:s.cfg+'-'+key+'-line-'+(start+i+1),rows:row.map((v,j)=>({field:labels?.[j]??j,value:v}))};
   const cols=shown.rows.map(({field,value})=>[e(field),mono(value),/^-?\d+$/.test(value)?mono((+value<0?'-':'')+'0x'+Math.abs(+value).toString(16).toUpperCase()):'']);
   return `<div class="fields exSelectors">${opt(T('Parameter file','參數檔'),'xfile',s.xfile,files.map((f,j)=>[j,f.replace('decoder/params/','')]))}
   ${stepper('xrecord',T('Record','資料列')+' · 0–'+(count-1),i,count-1)}${tool('csv','Download','CSV')}</div>
   <p class="minor">${T('File order, independent of the layer selector. Includes historical alternatives, not just active settings. Hex is numeric magnitude, not packed bits.','依檔案順序獨立選取，不跟隨層號。這裡包含未採用的候選值；十六進位顯示數值大小，不代表記憶體排列。')}</p>
   <div class="guideLinks">${fileLink(path,start+i+1,key+' · '+T('line ','第 ')+(start+i+1)+T('',' 行'))}</div>
   ${tab([T('Field','欄位'),T('Stored value','檔案原值'),'HEX'],cols,'wrap')}`;
 }
 function trend(key,label){
   const s=state, points=D.layers.filter(r=>r.configuration===s.cfg).sort((a,b)=>+a.layer- +b.layer);
   const vals=points.map(r=>Number(r[key])),hi=Math.max(...vals);
   return `<div class="exTrend"><div class="sectionline"><b>${label}</b><span>L${s.l} · ${mono(points[s.l][key])}</span></div>
    <div class="exBars">${vals.map((n,i)=>pick('l',i,`<i style="height:${n/hi*100}%"></i>`,'',`aria-label="${label} · L${i} · ${n}" title="L${i} · ${n}" aria-pressed="${s.l===i}"`)).join('')}</div>
    <div class="exAxis"><span>L0</span><span>${T('Scale','尺度')} 0–${sig(hi,5)}</span><span>L27</span></div></div>`;
 }
 function tableView(){
   const s=state, k=s.xt;
   const head=`<div class="fields exSelectors">${opt(T('Module','模組'),'xt',k,tables())}${k==='source'?'':tool('csv','Download',T('Compare · CSV','比較表 · CSV'))}</div>`;
   if(k==='source')return head+sourceView();
   const sets=options.map(cfg=>parameters(cfg,s.l,k));
   const rows=sets[0].rows.map(([key],i)=>[key,...sets.map(set=>{
      if(set.rows[i]?.[0]!==key)throw Error('Inconsistent comparison row: '+key);
      return set.rows[i][1];
   })]);
   const show=name=>`<th scope="col" class="${s.cfg===name?'exCurrent':''}"><button type="button" data-select="cfg" data-value="${name}" aria-pressed="${s.cfg===name}">${labelBranch(name.split('_')[0])}<br>${name.endsWith('8')?'KV8':'KV10'}</button></th>`;
   const compare=`<div class="scroll exTable" tabindex="0"><table><thead><tr><th>${T('Parameter','參數')}</th>${options.map(show).join('')}</tr></thead>
    <tbody>${rows.map(([key,...data])=>`<tr><th scope="row" class="${new Set(data).size>1?'exDiff':''}">${e(key)}</th>${data.map((v,i)=>`<td data-variant="${cfgName(options[i])}" class="${options[i]===s.cfg?'exCurrent':''}">${mono(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
   shown={name:'four-configurations-'+k+'-L'+s.l,rows:rows.map(([parameter,...vs])=>({layer:s.l,parameter,...Object.fromEntries(options.map((id,i)=>[id,vs[i]]))}))};
   const [module,jumps,extra]=({
    layer:[8,['token','Wq','Wk','Wv','Wo','W1','W3','W2','classifier']],
    rms:[11,['attention_norm','ffn_norm']],integer:[12,[],['rsqrt']],input:[13,['Wq','W1']],
    qk:[15,['Wq','Wk'],['rope']],kv:[17,['Wk','Wv']],attention:[19,['Wv'],['exp','recip']],
    wo:[24,['Wo']],res:[25,[]],ffn:[27,['W1','W3','W2'],['silu']],final:[31,['final_norm','classifier']],settings:[1,[]]
   })[k];
   const plot=({kv:[['K_scale','K'],['V_scale','V']],input:[['QKV_input_scale','Q / K / V'],['W1_W3_input_scale','W1 / W3']]})[k];
   const block=plot?`<div class="exTrends">${plot.map(p=>trend(...p)).join('')}</div>`:'';
   const refs=sets[options.indexOf(s.cfg)].files;
   return head+block+`<div class="guideLinks exJumps">${jumps.map(v=>pick('xjump',v,nameOf(v)+icon('ArrowRight',14),'exLink')).join('')}
   ${(extra||[]).map(v=>pick('xlook',v,lookups().find(x=>x[0]===v)[1]+icon('ArrowRight',14),'exLink')).join('')}</div>
   <div class="exKey"><span>${T('Selected configuration','選取的配置')}</span><span>${T('Values differ','各版數值不同')}</span></div>
   ${compare}
   <div class="guideLinks">${refs.map(path=>srcRef(path)).join('')}</div>${endLinks(module)}`;
 }
 function plotLUT(t,idx,rope){
   const n=rope?64:t.n,selected=idx%n, first=rope?idx-selected:0;
   const left=state.xzoom==='near'?Math.max(0,Math.min(n-96,selected-48)):0;
   const right=state.xzoom==='near'?Math.min(n-1,left+95):n-1;
   const vals=Array.from({length:Math.min(840,right-left+1)},(_,i)=>i);
   const indices=vals.map(i=>Math.round(left+i*(right-left)/(vals.length-1)));
   if(!indices.includes(selected)){indices.push(selected);indices.sort((a,b)=>a-b)}
   const series=[t.code,...t.other?[t.other]:[]].map(fn=>indices.map(i=>fn(first+i)/2**t.frac));
   const lo=rope?-1:Math.min(...series[0]),hi=rope?1:Math.max(...series[0]);
   const X=i=>((i-left)/(right-left)*1000).toFixed(2),Y=v=>hi===lo?83:((hi-v)/(hi-lo)*145+9).toFixed(2);
   const si=indices.indexOf(selected);
   return `<div class="exChart">
    <div class="exScaleY"><span>${sig(hi,5)}</span><span>${sig(lo,5)}</span></div>
    <div><svg viewBox="0 0 1000 164" preserveAspectRatio="none" aria-label="${T('Decoded values at sampled addresses','取樣地址的還原值')}" role="img" data-exchart data-start="${first+left}" data-end="${first+right}">
     ${[9,45.25,81.5,117.75,154].map(y=>`<line x1="0" x2="1000" y1="${y}" y2="${y}" stroke="#dce5e3"/>`).join('')}
     <line x1="${X(selected)}" x2="${X(selected)}" y1="2" y2="162" stroke="#394d53" stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>
     ${series.map((line,j)=>`<polyline vector-effect="non-scaling-stroke" fill="none" stroke-width="2.3" stroke="${j?'#b05a30':'#107363'}" points="${line.map((v,k)=>X(indices[k])+','+Y(v)).join(' ')}"/>`).join('')}
     ${series.map((line,j)=>`<line x1="${X(selected)}" x2="${X(selected)}" y1="${Y(line[si])}" y2="${Y(line[si])}" stroke="${j?'#b05a30':'#107363'}" stroke-width="8" stroke-linecap="round"/>`).join('')}
    </svg>
    <div class="exAxis"><span>${left}</span><span>${rope?T('Frequency pair','頻率組'):T('Table index','表格索引')}</span><span>${num(right)}</span></div></div></div>`;
 }
 function lookView(){
   const s=state,kind=s.xlut,rope=kind==='rope',sil=kind==='silu',t=R.lut(s.cfg,kind,s.xm);
   const n=t.n,i=s.xi=capInt(s.xi,n-1),f=t.frac, begin=Math.floor(i/16)*16;
   const active=+D.parameters[s.cfg].environment.RUNQ_S19_MODE;
   const label=({rope:'RoPE',rsqrt:'RMSNorm',exp:'Softmax · exp',recip:'Softmax · 1/x',silu:'SiLU'})[kind];
   const fmt=qfmt(t.bits,f,!t.signed);
   const input=j=>rope?'P'+Math.floor(j/64)+' · '+j%64:t.x(j);
   const record=j=>{
     const a=t.code(j), b=t.other?.(j);
     return {index:j,input:input(j),code:a,hex:hex(a,t.bits),binary:bits(a,t.bits,2),decoded:a/2**f,
      ...(rope?{sin_code:b,sin_hex:hex(b,t.bits),sin_binary:bits(b,t.bits,2),sin:b/2**f}:{}),byte:t.addr?.(j)};
   };
   const page=Array.from({length:Math.min(16,n-begin)},(_,j)=>record(begin+j));
   const joined=page.map(({index:j,code,decoded,sin_code:b,sin,byte})=>`<tr class="${i===j?'exChosen':''}">
    <th scope="row">${pick('xi',j,j,'exLink')}</th><td>${input(j)}</td>
    <td>${mono(word(code,t.bits))}</td><td>${mono(sig(decoded,12))}</td>
    ${rope?`<td>${mono(word(b,t.bits))}</td><td>${mono(sig(sin,12))}</td>`:''}
    ${t.addr?`<td>${byte}</td>`:''}</tr>`).join('');
   shown={name:`${s.cfg}-${kind}${sil?'-m'+s.xm:''}-${begin}`,rows:page};
   const prev=pick('xi',Math.max(begin-16,0),icon('ChevronLeft')+T('Previous','上一頁'),'exLink',!begin?'disabled':'');
   const next=pick('xi',begin+16,T('Next','下一頁')+icon('ChevronRight'),'exLink',begin+16>=n?'disabled':'');
   const unit=T('Decoded','還原值');
   return `<div class="fields exSelectors">
    ${opt(T('Lookup table','查找表'),'xlut',kind,lookups())}
    ${sil?opt(T('Mode','模式'),'xm',s.xm,[0,1,2,3].map(j=>[j,j+' · '+(j===active?T('Deployed','採用'):T('Trial','候選'))])):''}
    ${rope?stepper('xpos',T('Position','詞元位置')+' · 0–8191',Math.floor(i/64),8191)+stepper('xpair',T('Pair','頻率組')+' · 0–63',i%64,63):
       stepper('xi',T('Index','索引')+' · 0–'+(n-1),i,n-1)}
    ${bases()}</div>
    <div class="exOrigin">${srcRef(t.path)} · ${num(n)} ${T(rope?'pairs':'entries',rope?'組':'筆')} · ${fmt}${sil?' · '+T('Gate output','閘控輸出')+' L'+s.l+': '+qfmt(t.outBits,t.outFracs[s.l]):''}</div>
    ${sil&&s.xm!==active?note(T('Trial table','候選表格'),T('Only mode 2 is selected in the four final editions.','4 個最終配置都只使用模式 2。'),'warn'):''}
    <div class="sectionline exPlotHead"><h2>${label}</h2>
    ${rope?`<span class="exTrig"><b>cos</b><b>sin</b> · P${Math.floor(i/64)}</span>`:tabs(T('Chart window','繪圖區間'),'xzoom',s.xzoom||'full',[['full',T('Full range','全範圍')],['near',T('96 entries','局部 96 筆')]])}</div>
    ${plotLUT(t,i,rope)}
    <dl class="exMetrics exLutValues">
     ${small(T('Index','索引'),i)}
     ${small(rope?'cos · '+fmt:T('Stored code','儲存編碼'),word(t.code(i),t.bits))}
     ${small(rope?'cos · '+unit:unit,String(t.code(i)/2**f))}
     ${rope?small('sin · '+fmt,word(t.other(i),t.bits))+small('sin · '+unit,String(t.other(i)/2**f)):
       small(T('Fraction bits','小數位'),f)}
    </dl>
    <p class="minor">${T('Decoded value = code / 2','還原值 = 編碼 / 2')}<sup>${f}</sup>. ${t.addr?T('Byte offsets start at the beginning of the file.','位元組偏移從檔案開頭計算。'):T('Only the low 24 bits of each 32-bit ROM word carry the code.','每個 32 位元 ROM 字組的低 24 位為有效編碼。')}
    ${!rope&&n>840&&s.xzoom!=='near'?T('The curve samples the range; the table gives individual entries.','曲線採用取樣點，表格則逐筆列出。'):''}</p>
    <div class="exPages">${prev}<span>${begin}–${begin+page.length-1} / ${num(n)}</span>${next}${tool('csv','Download',T('Page CSV','本頁 CSV'))}</div>
    <div class="scroll exLookup" tabindex="0"><table><thead><tr>${[T('Index','索引'),rope?T('Pos · pair','位置 · 組'):kind==='exp'?T('Gap','分數差'):sil?'x':T('Address','表內位址'),rope?'cos':T('Code','編碼'),unit,...rope?['sin',unit]:[],...t.addr?[T('Byte','位元組')]:[]].map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${joined}</tbody></table></div>
    ${endLinks(({rope:16,rsqrt:12,exp:20,recip:20,silu:28})[kind])}`;
 }
 async function fileDialog(){
   await R.load('weights');
   const list=()=>R.files().map(name=>`<li><div>${mono(name)}<small>${(D.banks[name].bytes/1048576).toFixed(1)} MiB</small></div><span class="${R.has(name)?'exAttached':''}">${R.has(name)?icon('CircleCheck')+T('Connected','已連結'):T('Not selected','未選取')}</span></li>`).join('');
   modal(T('Connect model files','連結模型檔案'),`<div class="exDialog">
    <p>${T('All four configurations share the same Q8 weights. Choose the installed RunQ folder or select the checkpoint and five coefficient files individually. The tokenizer is not required.','4 個配置共用同一份 Q8 權重。選取已安裝的 RunQ 資料夾，或分別選取權重檔和 5 份係數檔。不需要分詞器。')}</p>
    <p>${T('Using the three release ZIPs? Extract them first. Select both .part1 and .part2 instead of a merged checkpoint. The two wo.bin files are distinguished by content.','若下載了 3 個 Release 壓縮檔，先解壓縮。權重可直接選 .part1 和 .part2，不必合併。兩份同名的 wo.bin 會依內容區分。')}</p>
    <p>${T('Files stay in this tab. Only the requested blocks and file signatures are read. Reloading clears access.','檔案只在這個分頁讀取，不會上傳。僅讀取辨識檔案及選取位置所需的區塊。重新整理後需再選取。')}</p>
    <div class="guideLinks">${anchor('access',T('Installation and license','安裝步驟與授權'))}${ext(repoUrl+'/releases/tag/'+D.release.tag,'GitHub Releases')}</div>
    <div class="exPickers">${tool('folder','FolderOpen',T('Choose RunQ folder','選取 RunQ 資料夾'))}${tool('choose','Files',T('Select files','個別選檔'))}</div>
    <input hidden id="exFolder" type="file" webkitdirectory multiple><input hidden id="exChoose" type="file" multiple>
    <p class="minor" id="exStatus" role="status"></p>
    <ul id="exFiles">${list()}</ul>
    <div class="sectionline">${tool('detach','X',T('Disconnect all','全部中斷'))}${tool('done','Check',T('Done','完成'),'exConnect')}</div></div>`);
   const panel=$('#dialog .exDialog');
   let busy=false;
   function show(msg){
      panel.querySelector('#exStatus').textContent=msg;
      panel.querySelector('#exFiles').innerHTML=list();epoch++;
      if(route[0]==='explorer')render();
   }
   panel.addEventListener('change',async ev=>{
     if(!ev.target.files||busy)return;
     busy=true;panel.querySelector('#exStatus').textContent=T('Checking file signatures…','正在核對檔案…');
     try{
       const {added,failed,missingPart}=await R.attach(ev.target.files);
       const msg=missingPart?T('Also select checkpoint volume .part','請再選取權重分卷 .part')+missingPart:
         added.length?T('Files connected: ','連結檔案：')+added.length:T('No matching files. Extract the ZIP archives first.','未找到可用的檔案，請先解壓縮。');
       show(msg+(failed.length?' '+T('Rejected: ','未通過檢查：')+failed.join(', '):''));
     }catch{show(T('Local checks require a secure browser context. Open the HTTPS handbook.','瀏覽器無法核對檔案。請使用 HTTPS 版手冊。'))}
     finally{busy=false;ev.target.value=''}
   });
   panel.addEventListener('click',ev=>{
     const a=ev.target.closest('button')?.dataset.xdo;
     if(busy)return;
     if(a==='choose')$('#exChoose').click();
     if(a==='folder')$('#exFolder').click();
     if(a==='detach'){R.clear();show(T('Disconnected.','已中斷。'))}
     if(a==='done')$('#dialog').close();
   });
 }
 document.addEventListener('click',ev=>{
   if(route[0]!=='explorer')return;
   const act=ev.target.closest('button')?.dataset.xdo;
   if(act==='files')fileDialog().catch(()=>toast(T('Cannot read the file index.','無法讀取檔案索引。')));
   if(act==='csv'&&shown)download(shown.name+'.csv',shown.rows,true);
   if(act==='reset'){R.clear();epoch++;state.xr=0;state.view='weights';state.tensor='Wq';render()}
   const chart=ev.target.closest('[data-exchart]');
   if(chart){
     const box=chart.getBoundingClientRect(),a=+chart.dataset.start,b=+chart.dataset.end;
     change('xi',Math.round(a+(ev.clientX-box.left)/box.width*(b-a)));
   }
 });
 document.addEventListener('keydown',ev=>{
   if(ev.target.matches('.exBar')&&['ArrowRight','ArrowLeft'].includes(ev.key)){
     ev.preventDefault();
     change('xg',capInt(state.xg+(ev.key==='ArrowRight'?1:-1),R.shape(state.tensor).groups-1));
     return;
   }
   const cell=ev.target.closest('.exCell');
   if(!cell)return;
   const d=({ArrowRight:1,ArrowLeft:-1,ArrowDown:8,ArrowUp:-8})[ev.key];
   if(!d)return;
   ev.preventDefault();
   const j=capInt(state.xj+d,63);change('xj',j);
   $('.exCell[aria-pressed="true"]')?.focus({preventScroll:true});
 });
 return {init,hash,frame,set};
})();
