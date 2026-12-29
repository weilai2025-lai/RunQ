'use strict';
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
const D=window.RQ, M=window.RQcharts, options=D.config.slice(1);
const get=(key,fallback='')=>{try{return localStorage.getItem('rq-'+key)||fallback}catch(e){return fallback}};
const save=(key,value)=>{try{localStorage.setItem('rq-'+key,value)}catch(e){}};
let zh=get('language')==='zh', route=[], state={}, opened=false;
const T=(en,cn)=>zh?cn:en, pair=a=>a[Number(zh)], pad=n=>String(n).padStart(2,'0'), id=n=>'e'+pad(n);
const ename=i=>readings[i][Number(zh)], eTitle=i=>pair(D.lessons[i-1].title);
const e=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icon=(name,size=17)=>`<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${RQicons[name]}</svg>`;
const ico=(action,name,title,extra='')=>`<button type="button" class="icon" data-act="${action}" aria-label="${e(title)}" title="${e(title)}" ${extra}>${icon(name,18)}</button>`;
const title=(k,v,intro='')=>`<div class="eyebrow">${k}</div><h1>${v}</h1>${intro?`<p class="intro">${intro}</p>`:''}`;
const arrow=(path,txt)=>`<a class="arrow" href="#${path}">${txt}${icon('ArrowRight',16)}</a>`;
const anchor=(path,txt)=>`<a href="#${path}">${txt}</a>`;
const mono=x=>`<code>${e(x)}</code>`;
const ext=(url,txt)=>`<a class="ext" href="${e(url)}" target="_blank" rel="noreferrer">${txt}${icon('ArrowUpRight',15)}</a>`;
const cap=(label,txt)=>`<figcaption><strong>${label}</strong> ${txt}</figcaption>`;
const btn=(name,txt,mode='',attrs='')=>`<button type="button" class="btn ${mode}" data-act="${name}" ${attrs}>${txt}</button>`;
const opt=(label,key,selected,items)=>`<label class="control"><span>${label}</span><span class="select"><select data-field="${key}" aria-label="${e(label)}">${items.map(item=>{
 const [v,t]=Array.isArray(item)?item:[item,item];return `<option value="${e(v)}" ${String(v)===String(selected)?'selected':''}>${e(t)}</option>`
}).join('')}</select>${icon('ChevronDown',15)}</span></label>`;
const tabs=(label,key,sel,items)=>`<div role="group" class="switch" aria-label="${label}">${items.map(([v,name])=>`<button data-select="${key}" data-value="${e(v)}" aria-pressed="${String(sel)===String(v)}">${name}</button>`).join('')}</div>`;
const cell=(header,txt)=>header?`<th scope="row">${txt}</th>`:`<td>${txt}</td>`;
const tab=(head,rows,style='')=>`<div class="scroll" tabindex="0"><table class="${style}"><thead><tr>${head.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((c,j)=>cell(j===0,c)).join('')}</tr>`).join('')}</tbody></table></div>`;
const note=(h,p,flag='')=>`<aside class="note ${flag}">${icon(flag==='warn'?'TriangleAlert':'Info',18)}<div><strong>${h}</strong><p>${p}</p></div></aside>`;
const codeBox=(str,language='')=>`<div class="copybox"><pre class="${language}"><code>${e(str)}</code></pre>${ico('copy','Copy',T('Copy','複製'))}</div>`;
const labelBranch=b=>b==='static'?T('Static int8','靜態 int8'):T('Direct 24-bit','直接 24-bit');
const cfgName=k=>k==='origin'?T('Original RunQ','原始 RunQ'):labelBranch(k.split('_')[0])+' / '+k.split('_')[1].toUpperCase();
const branchTabs=b=>tabs(T('Wo input','Wo 輸入'),'branch',b,['static','direct24'].map(k=>[k,labelBranch(k)]));
const navList=()=>[
 ['overview','BookOpen',T('Overview','總覽')],['experiments','ListTree',T('Experiment index','實驗索引')],
 ['config','SlidersHorizontal',T('Four configurations','4 個最終配置')],['rtl','Cpu',T('From C to RTL','從 C 到 RTL')],
 ['reproduce','Workflow',T('Reproduction guide','重現指南')],['access','Download',T('Model & weights','模型與權重')],
 ['code','CodeXml',T('C walkthrough','C 程式導讀')],
 ['explorer','LayoutGrid',T('Weights & parameters','權重與量化參數')]];
const direction=(link,name,before=false)=>`<a href="#${link}">${before?icon('ArrowLeft'):''}<span><small>${before?T('Previous','上一節'):T('Continue','下一節')}</small>${name}</span>${before?'':icon('ArrowRight')}</a>`;
const footer=(a,b)=>`<nav class="pager">${a?direction(...a,true):'<i></i>'}${b?direction(...b):'<i></i>'}</nav><footer>RunQ · Wei In Lai <span>Northwestern University · 2026</span></footer>`;
const expNo=()=>/^e(0[1-9]|1[0-9]|2[0-8])$/.test(route[0])?Number(route[0].slice(1)):0;
const phaseFor=n=>phaseInfo.findIndex(p=>n>=p[0]&&n<=p[1]);
const phaseName=p=>p[2+Number(zh)];
const pathName=()=>expNo()?eTitle(expNo()):navList().find(x=>x[0]===route[0])?.[2]||T('Overview','總覽');

function chrome(){
 const n=expNo(), phase=phaseFor(n);
 document.documentElement.lang=zh?'zh-Hant':'en';
 document.title=pathName()+' · RunQ';
 $('#skip').textContent=T('Skip to content','跳到正文');
 $('#top').innerHTML=`<div class="brandline">${ico('menu','Menu',T('Toggle navigation','開合目錄'))}<a class="brand" href="#overview"><img src="${window.runqImages?.['mark.svg']||'mark.svg'}" width="30" height="30" alt=""><b>RunQ</b><span>${T('Handbook','研究手冊')}</span></a></div>
 <div class="topline"><div class="crumb"><span>${n?T('Experiment','實驗')+' '+pad(n)+' / 28':T('Research edition','研究版')}</span>${icon('ChevronRight',13)}<strong>${e(pathName())}</strong></div>
 <div class="tools">${btn('search',icon('Search',16)+'<span>'+T('Search','搜尋')+'</span>','search') }${ico('link','Link',location.protocol==='file:'?T('Copy handbook reference','複製手冊定位碼'):T('Copy page link','複製本頁連結'))}
 ${tabs(T('Language','語言'),'lang',zh?'zh':'en',[['en','EN'],['zh','繁中']])}</div></div>`;
 const old=new Set($$('#side details[open]').map(el=>Number(el.dataset.idx)));
 $('#side').innerHTML=`<nav aria-label="${T('Handbook','研究手冊')}"><div class="navlist">${[0,1,2,7,6,3,4,5].map(i=>navList()[i]).map(([path,ic,name])=>`<a href="#${path}" ${route[0]===path?'aria-current="page"':''}>${icon(ic)}${name}</a>`).join('')}</div>
 <div class="subhead">${T('Experiments','實驗流程')}<span>01–28</span></div>
 ${phaseInfo.map((p,j)=>`<details data-idx="${j}" ${(j===phase||phase<0&&(old.size?old.has(j):j===0||j===1))?'open':''}><summary><span>${pad(p[0])}–${pad(p[1])}</span><b>${phaseName(p)}</b>${icon('ChevronDown',14)}</summary>
 ${Array.from({length:p[1]-p[0]+1},(_,k)=>k+p[0]).map(i=>`<a href="#${id(i)}" ${n===i?'aria-current="page"':''}><span>${pad(i)}</span>${ename(i)}</a>`).join('')}</details>`).join('')}</nav>
 <div class="sidefoot"><span>Built with Llama</span><span>3.2 · 3B Instruct</span></div>`;
 const current=$('#side [aria-current]');
 if(current){
 const y=current.getBoundingClientRect().top;
 if(y>innerHeight-72||y<70)$('#side').scrollTop+=y-200;
 else if(!n)$('#side').scrollTop=0;
 }
}
function roadmap(){
 const branch=b=>{
 const a=b==='static';
 return `<div class="lane ${b}">
 <a class="fork" href="#e13/${b}"><strong>${labelBranch(b)}</strong><small>${a?T('Re-encode','重新編碼'):T('Keep input','沿用原編碼')} · ${a?'8':'24'} × 8</small></a>
 <div class="connection"><span></span></div><a href="#e14/${b}" class="scaler"><strong>U0.${a?'32':'24'}</strong><small>${T('Group scale','組和係數')}</small></a><div class="connection end"><span></span></div>
 <div class="ports">${[8,10].map(w=>`<a class="port" href="#config/${b}_kv${w}/0" title="${cfgName(b+'_kv'+w)}">KV${w} ${icon('ArrowUpRight',14)}</a>`).join('')}</div>
 </div>`};
 return `<figure class="blueprint"><div class="ruler"><span>${T('01–12 · Attention','01–12 · 注意力')}</span><span>${T('13 · Wo input','13 · Wo 入口')}</span><span>${T('14 · Scaling','14 · 縮放')}</span><span>${T('27 · KV cache','27 · KV 快取')}</span></div>
 <div class="map"><a href="#e12" class="rootNode"><span class="vector" aria-hidden="true">${[14,25,19,31,16,24,11,18].map(h=>`<i style="height:${h}px"></i>`).join('')}</span>
 <strong>${T('Weighted V','V 加權和')}</strong><small>${T('24-bit vector','24 位元向量')}</small></a><div class="tree"><i></i></div>
 <div class="lanes">${branch('static')}${branch('direct24')}</div></div>
 ${cap(T('Design map.','配置路徑。'),T('Both branches retain the same int8 Wo weights. Each completes the decoder in E15–26, then pairs with two cache widths.','兩條分支沿用相同的 int8 Wo 權重，在第 15 至 26 項各自接通解碼路徑，再分別搭配兩種快取位寬。'))}</figure>`;
}
function overview(){
 return `<article class="home">${title(T('Computer engineering · Research handbook','電腦工程 · 研究操作手冊'),T('Fixed-point inference with RunQ','RunQ 固定點推論'),T('How 28 experiments turned a decoder with integer weights and floating-point operations into four fixed-point configurations for hardware design.','以 28 項實驗逐步將 RunQ 原本仍需浮點運算的部分改為固定點，最後保留 4 個配置，供硬體設計使用。'))}
 <div class="credit">Wei In Lai <i></i> Northwestern University <i></i> Llama 3.2 3B Instruct</div>
 <div class="guideLinks">${ext(repoUrl,'GitHub')}${anchor('code/static_kv10',T('C walkthrough','C 程式導讀'))}${anchor('explorer',T('Weights and parameters','權重與量化參數'))}${ext(repoUrl+'/blob/main/AGENTS.md',T('Agent guide','AI 交接說明'))}</div>
 ${roadmap()}
 <div class="entrylinks">${[['e01','BookOpen',T('Start with experiment 01','從第 01 章開始'),T('28 guided examples and their results','28 章算例、實測與設計取捨')],['config','Layers',T('Inspect the four paths','查看 4 個配置'),T('Formats and scales for each layer','逐層數值格式與尺度')],['rtl','Cpu',T('Start the RTL handoff','接手 RTL 設計'),T('C operators, memory and timing','C 運算、記憶體與時序')]].map(([path,ic,name,sub])=>`<a href="#${path}">${icon(ic,21)}<div><strong>${name}</strong><small>${sub}</small></div>${icon('ArrowRight',17)}</a>`).join('')}</div>
 <h2>${T('From one operation to a complete answer','從一次運算到完整作答')}</h2>
 <p>${T('Original RunQ computes integer dot products, then uses floating point to scale and combine them. Moving a single dot product into hardware still leaves that handoff. The experiments follow the values across each boundary until a token can be selected.','原始 RunQ 以整數計算點積，再用浮點數縮放並加總各組結果。只將點積搬進硬體，後面仍須交給浮點運算。這 28 項實驗逐段處理每一處交接，直到能選出下一個詞元。')}</p>
 <div class="phases">${phaseInfo.map(p=>`<a href="#${id(p[0])}"><code>${pad(p[0])}–${pad(p[1])}</code><b>${phaseName(p)}</b><span>${p[4+Number(zh)]}</span>${icon('ArrowRight')}</a>`).join('')}</div>
 ${btn('plate',icon('ArrowUpRight',16)+T('All 28 experiments on one page','完整 28 項實驗流程圖'),'plateLink')}
 ${method()}${footer(null,['e01',ename(1)])}</article>`;
}

function method(){
 const banks=[
 ['13',T('Calibration texts','校準文字'),T('Observe ranges and propose scales.','觀察範圍，提出候選尺度。')],
 ['12',T('Validation texts','數值驗證文字'),T('Track range events and numerical error.','追蹤超界與數值誤差。')],
 ['20',T('Development questions','開發短題'),T('Review complete first answers by question.','逐題評讀首輪完整回答。')],
 ['100',T('Article questions','長文題'),T('Evaluate four fixed paths and original RunQ.','比較 4 個固定點配置與原始 RunQ。')]];
 return `<h2>${T('Four input sets, four different jobs','4 組資料各自回答不同的問題')}</h2>
 <p>${T('A value can fit its range yet still round differently. A different integer can leave the answer unchanged. That is why the numerical checks and the reading evaluation use different records.','數值落在範圍內，取整後仍可能改變；整數編碼不同，最後也不一定答錯。因此數值檢查與作答評估使用不同的紀錄。')}</p><dl class="banks">${banks.map(([n,k,v])=>`<div><dt>${n}</dt><dd><b>${k}</b>${v}</dd></div>`).join('')}</dl>
 <p class="asidecopy">${T('All figures read saved records. The original C reference is a comparison point, not an answer key. RTL examples describe a proposed implementation, not measured silicon.','圖表取自已保存的紀錄。原始 C 程式用來比較運算，並非作答標準答案；RTL 範例則屬設計提案，不是晶片實測。')}</p>
 ${arrow('reproduce',T('How to reproduce the selected paths','如何重現選定的路徑'))}`;
}
function findEntries(q='',group='all'){
 const terms=q.toLowerCase().trim().split(/\s+/);
 const list=D.lessons.filter((x,j)=>{
 const i=x.step,b=phaseFor(i);
 const words=[id(i),pad(i),...readings[i],...tutorials[i].title,...tutorials[i].method,...x.title,...x.flow,...x.problem,...x.decision,x.symbol,x.file,x.archived_reference?.symbol,x.archived_reference?.sources?.static_kv10?.path].join(' ').toLowerCase();
 return (group==='all'||b===Number(group))&&terms.every(t=>words.includes(t));
 });
 return list;
}
function indexList(q='',group='all',brief=false){
 const query=q.trim();
 if(/^q\d{3}$/i.test(query)&&Object.hasOwn(D.roster,query.toLowerCase())){
  const row=D.roster[query.toLowerCase()];
  return `<a href="#e28?art=${row.question_id}"><span class="num">E28</span><b>${row.question_id} · ${row.dataset==='quality'?'QuALITY':'MultiFieldQA-en'}</b>${icon('ArrowRight')}</a>`;
 }
 if(/^#(?:e(?:0[1-9]|1\d|2[0-8])|overview|rtl|config|code|explorer|reproduce|access|experiments)(?:[/?][a-zA-Z0-9_./?%+&=-]*)?$/.test(query)){
  const key=query.split(/[/?]/)[0].slice(1);
  const desc=navList().find(x=>x[0]===key)?.[2]||eTitle(Number(key.slice(1)));
  return `<a href="${e(query)}">${icon('Link')}<b>${desc}</b>${icon('ArrowRight')}</a>`;
 }
 const found=findEntries(q,group);
 const more=brief?[...navList(),...options.map(k=>['config/'+k+'/0','SlidersHorizontal',cfgName(k)])].filter(([p,ic,n])=>(p+' '+n).toLowerCase().replaceAll('_',' ').includes(q.toLowerCase().trim().replaceAll('_',' '))):[];
 let html=more.map(([p,ic,n])=>`<a href="#${p}">${icon(ic)}<b>${n}</b>${icon('ArrowRight')}</a>`).join('');
 for(const [j,p] of phaseInfo.entries()){
 const rows=found.filter(x=>phaseFor(x.step)===j);
 if(!rows.length)continue;
 if(!brief)html+=`<div class="ph-title"><small>${pad(p[0])}–${pad(p[1])}</small><h2>${phaseName(p)}</h2></div>`;
 html+=rows.map(x=>`<a href="#${id(x.step)}"><span class="num">${id(x.step).toUpperCase()}</span><span><b>${e(pair(x.title))}</b>${brief?'':`<span class="desc">${e(pair(x.decision))}</span>`}</span>${icon('ArrowRight',16)}</a>`).join('');
 }
 return html||`<p>${T('No match. Try a step number, Wo or Softmax.','沒有符合的結果。可試試實驗編號、Wo 或 Softmax。')}</p>`;
}
function findBox(mode='index'){
 const hint=T('Operation, E14, q002, C symbol or reference','搜尋運算、E14、q002、C 函式或定位碼');
 return `<label class="find">${icon('Search')}<input id="${mode}-find" type="search" autocomplete="off" placeholder="${hint}" aria-label="${hint}"></label>`;
}
function indexPage(){
 return `<article>${title(T('Guide · 01–28','導覽 · 01–28'),T('Experiment index','實驗索引'),T('Each entry describes a design decision. The branches split at E13. At E27, each wider cache is compared with KV8 on its own branch.','每一項對應一個設計選擇。第 13 項起分成兩路。到第 27 項，各種加寬方案都與同一分支的 KV8 比較。'))}
 <div class="fields">${findBox()}${opt(T('Phase','階段'),'phase','all',[['all',T('All phases','所有階段')],...phaseInfo.map((p,j)=>[j,phaseName(p)])])}</div>
 <div class="index" id="entries">${indexList()}</div>${footer(['overview',navList()[0][2]],['e01',ename(1)])}</article>`;
}
