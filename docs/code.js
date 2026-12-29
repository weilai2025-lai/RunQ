'use strict';
const repoUrl='https://github.com/weilai2025-lai/RunQ';
const fileLink=(path,line,label)=>ext(repoUrl+'/blob/main/'+path+(line?'#L'+line:''),label);
function editionFor(branch){
 if(!expNo())return state.cfg;
 // Historical width sweeps include KV12 and KV16. The code excerpts are final editions only.
 return (branch==='direct24'?'direct24':'static')+'_kv10';
}
function moduleFor(lesson,branch){
 const rows=D.modules[editionFor(branch)];
 const common={1:17,4:13,6:5,16:9,21:30,23:10,27:17,28:6};
 const i=rows.findIndex(r=>r.step===lesson.step);
 return i>=0?i+1:(common[lesson.step]||8);
}
function codeGuide(){
 const {cfg,branch,module}=state,rows=D.modules[cfg], row=rows[module-1];
 const go=(j,dir)=>`<button type="button" data-select="module" data-value="${j}" ${!rows[j-1]?'disabled':''}>${dir<0?icon('ArrowLeft',15):''}${dir<0?T('Previous','上一站'):T('Next','下一站')}${dir>0?icon('ArrowRight',15):''}</button>`;
 const groups=[...new Set(rows.map(r=>pair(r.group)))];
 const jumps=groups.map(g=>{
   const j=rows.findIndex(r=>pair(r.group)===g);
   return `<button type="button" data-select="module" data-value="${j+1}" aria-pressed="${g===pair(row.group)}"><span>${pad(j+1)}</span>${g}</button>`;
 }).join('');
 const tip=branch==='static'?T('Weighted V is encoded once more before Wo.','V 加權和在 Wo 之前重新編成 int8。'):T('The original 24-bit weighted-V codes enter Wo directly.','V 加權和保留 24 位元編碼，直接送入 Wo。');
 const root='decoder/src/'+cfg+'/';
 const path=row.path.slice(root.length);
 const inspect={
   4:'tensor=Wq',5:'tensor=Wq',8:'table=layer',9:'tensor=token',10:'table=res',
   11:'tensor=attention_norm',12:'lut=rsqrt',13:'table=input',14:'tensor=Wq',
   15:'table=qk',16:'lut=rope',17:'table=kv',18:'table=attention',19:'table=attention',
   20:'lut=exp',21:'table=attention',22:'table=attention',23:'table=wo',24:'tensor=Wo',
   25:'table=res',26:'tensor=ffn_norm',27:'table=ffn',28:'lut=silu',29:'tensor=W2',
   30:'table=res',31:'tensor=final_norm',32:'tensor=classifier',33:'table=final'
 }[module]||'table=settings';
 const view=inspect.startsWith('table=')?'tables':inspect.startsWith('lut=')?'lut':'weights';
 const values=`explorer/${cfg}/1?view=${view}&amp;${inspect}`;
 const step=row.step?id(row.step)+(row.step>=13&&row.step<28?'/'+branch:''):'';
 return `<article class="codeGuide ${branch==='direct24'?'direct':''}">
 ${title(T('Implementation · C','軟體實作 · C'),T('C walkthrough','C 程式導讀'),T('One token moves through 28 layers. Start at the layer loop or follow a single operation from its C source to the recorded experiment.','一個詞元經過 28 層。可以從逐層運算開始，也可以選定一個模組，對照實作與當時的實驗。'))}
 <div class="codeOptions">
 <div class="fields"><div class="control"><span>Wo</span>${branchTabs(branch)}</div>
 <div class="control"><span>${T('Cache','快取')}</span>${tabs('KV','cache',Number(cfg.split('kv')[1]),[[8,'KV8'],[10,'KV10']])}</div>
 <div class="guideLinks">${fileLink(root+(zh?'README.zh-TW.md':'README.md'),0,T('Full source guide','完整導讀'))}${fileLink(root+'source.c',0,T('C entry','程式入口'))}${anchor('config/'+cfg+'/0',T('Layer map','逐層參數'))}</div></div>
 <p class="minor">${mono(cfg)} · ${tip} ${T('Cache payload: ','快取位寬：')}${cfg.split('kv')[1]} ${T('bits per K or V.','位元。')}</p>
 </div>
 <div class="codeTrack" role="group" aria-label="${T('Execution order','執行順序')}">${jumps}</div>
 <div class="moduleBar">${opt(T('Module','模組'),'module',module,rows.map((r,i)=>[i+1,pad(i+1)+'  '+pair(r.title)]))}
 <div class="moduleStep">${go(module-1,-1)}<span>${pad(module)}/${rows.length}</span>${go(module+1,1)}</div></div>
 <section aria-live="polite" class="sourceTour">
 <div class="sectionline"><h2>${pair(row.title)}</h2>${step?arrow(step,T('Experiment ','實驗 ')+pad(row.step)):''}</div>
 <p>${pair(row.description)}</p>
 <div class="codeFile">${fileLink(row.path,row.line,mono(path+':'+row.line))}<small>${T('Source excerpt','程式節錄')}</small></div>
 ${codeBox(D.extracts[cfg][module-1],'source')}
 </section>
 <div class="guideLinks">${anchor(values,T('Inspect values','查看數值'))}${anchor('rtl/ops/0/0/'+cfg,T('C to RTL','從 C 到 RTL'))}${anchor('access',T('Model and tables','模型與表格'))}${fileLink('decoder/configs/'+cfg+'.json',0,T('Configuration JSON','配置 JSON'))}${fileLink('decoder/src/origin/forward.h',0,T('Original RunQ','原始 RunQ'))}</div>
 <h2>${T('Build this edition','編譯這一版')}</h2>
 <p>${T('Native Apple Silicon macOS only. Compiling requires Clang, Python 3.10+ and PCRE 1, but no weights. The executable goes to','限原生 Apple Silicon Mac。編譯需要 Clang、Python 3.10 以上版本和 PCRE 1，不需要模型。執行檔會放在')} ${mono('work/bin/'+cfg)}.</p>
 ${codeBox('python3 runq.py build --config '+cfg)}
 ${footer(['config/'+cfg+'/0',navList()[2][2]],['rtl/row/1/0/'+cfg,navList()[3][2]])}
 </article>`;
}
