'use strict';
const fieldNames={
 n:['Values','數值筆數'],mae:['Mean absolute error','平均絕對誤差'],peak:['Max absolute error','最大絕對誤差'],occ:['Range used (%)','範圍使用率 (%)'],
 outside:['Out of range','超界次數'],minimum:['Observed min','觀測最小值'],maximum:['Observed max','觀測最大值'],local:['Recorded check','原檢查結果'],
 margin:['Margin factor','餘裕係數'],samples:['Paired samples','配對樣本'],edge:['End codes','端點編碼次數'],different:['Code differences','編碼差異次數'],
 product:['Peak product','最大乘積幅值'],coef:['Max relative coefficient error','係數最大相對誤差'],minCoeff:['Min coefficient','最小係數'],
 maxCoeff:['Max coefficient','最大係數'],prefix:['Peak running sum','部分和最大幅值'],group:['Peak group sum','組和最大幅值'],
 exact:['Exact matches','完全相同筆數'],fraction:['Fractional bits','小數位數'],bits:['Bits','位元數'],inherited:['Inherited events','上游事件'],
 l1:['Max row L1','整列 L1 最大值'],sumGap:['Max row-sum error','列和最大誤差'],expZero:['Zero exponentials','指數為零次數'],
 grid:['Grid bits','網格位元'],overflow:['Overflows','溢位次數'],zeroed:['Rounded to zero','非零取整成零'],eligible:['Numerically eligible','數值合格'],
 skipPeak:['Peak skip magnitude','殘差支路最大幅值'],woPeak:['Peak Wo magnitude','Wo 最大幅值'],sumPeak:['Peak sum magnitude','和的最大幅值'],
 delta:['Max code change','最大編碼變化'],rmsClip:['RMS clips','正規化截限'],skipDiff:['Skip differences','殘差支路差異次數'],clips:['Clips','截限次數'],
 mode:['Mode','模式'],siluMax:['SiLU peak error','SiLU 最大誤差'],gateMax:['Gate peak error','閘控最大誤差'],pair:['Scale / output bits','係數小數位 / 輸出位寬'],
 mismatch:['Interface mismatches','介面不一致次數'],codePeak:['Max error before rounding','取整前最大編碼誤差'],
 codeMean:['Mean error before rounding','取整前平均編碼誤差'],diff32:['Differences vs 32-bit','與 32 位元的差異次數'],
 diffDouble:['Differences vs FP64','與 FP64 的差異次數'],relPeak:['Max inverse RMS relative error','倒平方根最大相對誤差'],
 l2:['Output relative L2','輸出相對 L2'],top1:['Top-1 changes','第一名變動次數'],maxClips:['Max clips','最多截限次數'],ideal:['Differences vs ideal','與理想值的差異次數']
};
const sites={
 att:['Attention','注意力'],ffn:['Feed-forward','前饋網路'],input:['Input','輸入'],square:['Square','平方'],sum_squares:['Sum of squares','平方和'],
 mean_square:['Mean square','平方平均'],inv_rms:['Inverse RMS','倒平方根'],weight:['Gain','增益'],normalized:['Normalized','正規化向量'],output:['Output','輸出'],
 res1:['First residual','第一次殘差加法'],res2:['Second residual','第二次殘差加法'],gate:['Gated product','閘控乘積'],rms:['RMSNorm input','正規化輸入'],skip:['Skip path','殘差路徑'],logits:['Token scores','候選詞元分數']
};
function signalName(v){
 if(/^H\d+$/.test(v))return T('Head ','注意力頭 ')+v.slice(1);
 if(/^U0/.test(v))return v;
 return v.split('.').map(t=>sites[t]?pair(sites[t]):t).join(' · ');
}
const fname=k=>pair(fieldNames[k]);
const fmt=n=>typeof n==='boolean'?(n?T('Pass','通過'):T('Not met','未通過')):n==null?'—':typeof n!=='number'?e(n):Number.isInteger(n)?n.toLocaleString('en-US'):Math.abs(n)<0.001?n.toExponential(3).replace('e-','e−'):Number(n.toPrecision(5)).toString();
function axes(i){
 return i===24?T('Reciprocal width (bits)','倒數位寬（位元）'):[16,25].includes(i)?T('Validation text','驗證文字編號'):i===26?T('Fractional bits','係數小數位'):i===23?T('Destination layer','接收層'):T('Layer','層號');
}
const expKey=(i,b,w)=>i<13?id(i):i===27?'e27_'+b+'_kv'+w:id(i)+'_'+b;
function selectedSeries(i){
 const all=M.rows[i].filter(r=>!r.b||r.b===state.branch);
 const signals=[...new Set(all.map(r=>r.s))];
 const def=({2:'att.output',3:'att.inv_rms',14:state.branch==='static'?'U0.32':'U0.24',19:'gate',25:state.branch==='static'?'24 bit':'16 bit',27:'K · KV10'})[i];
 if(!signals.includes(state.signal))state.signal=def||signals[0];
 const series=all.filter(r=>r.s===state.signal).sort((a,b)=>a.l-b.l);
 const metrics=Object.keys(series[0].v);
 if(!metrics.includes(state.metric))state.metric=metrics[0];
 const r=series.find(r=>r.l===Number(state.l))||series.find(r=>r.l===({7:1,24:24,25:1,26:24})[i])||series[0];
 state.l=r.l;
 return {r,signals,series,metrics};
}
function dataTag(i){
 if(i===15)return T('Single text · 29 tokens','單份驗證文字 · 29 個詞元');
 if(i===26||i===24)return T('Candidate comparison','候選格式比較');
 return T('12 validation texts','12 份驗證文字');
}

function bars(i,series){
 const m=state.metric,vals=series.map(r=>r.v[m]),hi=Math.max(0,...vals),lo=Math.min(0,...vals);
 const y=n=>100*(hi-n)/(hi-lo||1);
 const grid=hi===lo?[0]:[hi,(hi+lo)/2,lo];
 const tick=j=>series.length<9||j===0||j===series.length-1||((j% (series.length>=25?4:3))===0&&j<series.length-2);
 return `<div class="plot" role="group" aria-label="${fname(m)}">${grid.map(v=>`<div class="gridline" style="top:${hi===lo?100:y(v)}%"><span>${fmt(v)}</span></div>`).join('')}
 <div class="cols">${series.map((r,j)=>{
 const v=r.v[m],h=Math.abs(y(v)-y(0));
 const msg=`${axes(i)} ${r.l} · ${fname(m)}: ${fmt(v)}`;
 return `<button class="col" data-select="l" data-value="${r.l}" title="${e(msg)}" aria-pressed="${r.l===state.l}" aria-label="${e(msg)}"><i style="top:${hi===lo?100:Math.min(y(v),y(0))}%;height:${h}%"></i>${tick(j)?`<span>${r.l}</span>`:''}</button>`}).join('')}</div>
 ${hi===lo?`<strong class="zero">${T('All recorded values are zero','紀錄值全為 0')}</strong>`:''}</div><div class="xtitle">${axes(i)}</div>`;
}
function binsFor(r){
 const h=r.h;
 if(r.k==='codes')return h.map((n,j)=>[String(j-127),n]);
 if(r.k==='decimal')return h.map((n,j)=>[j===0?'0':j===8?'> 10⁻²':(j===1?'(0':'(1e'+(j-10))+', 1e'+(j-9)+']',n]);
 const times=exp=>'2^'+exp;
 if(r.k==='binary')return [['0',h.zero],...h.bins.map(([j,n])=>[`[${times(h.base+j)}, ${times(h.base+j+1)})`,n])];
 const d=r.k==='log30'?30:31;
 return h.map((n,j)=>[!j?'[0, '+times(1-d)+')':j===h.length-1?'≥ '+times(j-d):'['+times(j-d)+', '+times(j-d+1)+')',n]);
}
function hist(r){
 const items=binsFor(r), codes=r.k==='codes', peak=Math.max(...items.map(a=>a[1]),1);
 const max=items.findIndex(a=>a[1]===peak);
 const ix=max<0?0:max;
 const short=(j,t)=>codes?t:t==='0'?'0':t.replace('[','').split(',')[0].replace('(','').replace('≥ ','');
 const labels=items.map(([v,n],j)=>`<option value="${j}">${e(v)} · ${fmt(n)}</option>`).join('');
 const show=j=>j===0||j===items.length-1||(codes?[63,127,191].includes(j):items.length>=8&&[Math.floor(items.length/3),Math.floor(items.length*2/3)].includes(j));
 return `<div class="hist">
 <div class="sectionline"><h4>${codes?T('Stored integer codes','實際整數編碼'):T('Absolute error by interval','絕對誤差分布')}</h4><small>${T('Count · linear scale','筆數 · 線性刻度')}</small></div>
 <div class="histplot"><div class="gridline" style="top:0"><span>${fmt(peak)}</span></div><div class="gridline" style="top:100%"><span>0</span></div>
 <div class="bins" aria-hidden="true">${items.map(([v,n],j)=>`<span data-j="${j}" class="${j===ix?'hit':''}"><i style="height:${100*n/peak}%"></i>${show(j)?`<small>${e(short(j,v))}</small>`:''}</span>`).join('')}</div></div>
 <div class="bin-label">${codes?T('Code','編碼'):T('Bin lower edge · 0 may be a separate bin','區間下界 · 0 可能獨立成組')}</div>
 <div class="bin-read"><label>${codes?T('Code','編碼'):T('Interval','區間')}<input type="range" min="0" max="${items.length-1}" value="${ix}" aria-label="${T('Inspect a bin','檢視分組')}" data-bin></label>
 <output>${e(items[ix][0])} · ${fmt(items[ix][1])}</output>
 <select class="hidden-bins" hidden>${labels}</select></div>
 ${r.k==='binary'?`<small>${T('Exact matches are shown at 0. Empty power-of-two intervals are omitted.','完全相同的結果列於 0；其餘僅顯示有紀錄的二次方區間。')}</small>`:''}</div>`;
}

function rmsTable(l,block){
 const x=M.rms.find(r=>Number(r.l)===l&&r.b===block);
 if(!x)return '';
 const power=n=>Number.isInteger(Math.log2(Number(n)))?`<span title="${n}">2<sup>${Math.log2(Number(n))}</sup></span>`:mono(n);
 const upper=(max,step)=>Number.isInteger(Math.log2(Number(max)+Number(step)))?`<span title="${max}">${Number(max)+Number(step)} − ${power(step)}</span>`:mono(max);
 return `<h4>${T('RMSNorm format map','RMSNorm 格式表')} · ${signalName(block)} · L${l}</h4>${tab([T('Stage','步驟'),T('Format','格式'),T('Sign','正負號'),T('Bits','位元'),T('Step','間距'),T('Minimum','最小值'),T('Maximum','最大值'),T('Above 16 bits?','超過 16 位元？')],
 x.v.map(([key,form,w,step,min,max])=>[signalName(({inv:'inv_rms',norm:'normalized'})[key]||key),mono(form),form.startsWith('U')?T('Unsigned','無號'):T('Signed','有號'),w,power(step),mono(min),upper(max,step),
 Number(w)<=16?T('No','否'):T('Yes · ','是 · ')+(String(form).startsWith('U')?T('unsigned reduction','無號歸約'):T('wider range','擴大範圍'))]),'measure')}
 <p class="minor">${T('Q adds a sign bit to the indicated integer and fractional bits. U is unsigned. Each upper bound is one step below the next power of two. Source: decoder/params/shared/rms.csv.','Q 在整數和小數位之外另含一個符號位，U 表示無號。上限比下一個 2 的冪次少一格。數值來源：decoder/params/shared/rms.csv。')}</p>`;
}
function measure(i){
 const {r,signals,series,metrics}=selectedSeries(i),b=state.branch;
 const sw=M.tables[i]?.[b]||M.tables[i]?.[''];
 const active=Object.entries(r.v).sort(([a],[b])=>Number(b===state.metric)-Number(a===state.metric));
 const sel=series.findIndex(x=>x.l===r.l);
 const fmtLabel=val=>val===true?`<span class="yes">${fmt(val)}</span>`:val===false?`<span class="no">${fmt(val)}</span>`:fmt(val);
 const shortlist=i===14;
 const candidates=sw?tab([...sw.labels.map(fname),...(shortlist?[T('Range check','範圍檢查')]:[])],sw.rows.map(row=>{
  const cells=row.map(fmtLabel);
  if(shortlist){
    const checked=D.woRange[b][row[0]];
    cells.push(checked==null?'—':fmtLabel(checked));
    if(checked&&row.at(-1))cells[0]=`<b class="yes">U0.${row[0]}</b>`;
  }
  return cells;
 }),'measure'):'';
 const control=`<div class="fields chartcontrols">
 ${signals.length>1?opt(T('Signal / format','訊號或格式'),'signal',state.signal,signals.map(x=>[x,signalName(x)])):''}
 ${opt(T('Measure','指標'),'metric',state.metric,metrics.map(k=>[k,fname(k)]))}
 <div class="stepfield">${opt(axes(i),'l',r.l,series.map(x=>[x.l,x.l]))}
 <div>${ico('less','ChevronLeft',T('Previous value','前一筆'),sel<=0?'disabled':'')}${ico('more','ChevronRight',T('Next value','下一筆'),sel>=series.length-1?'disabled':'')}</div></div></div>`;
 return `<section id="measurement" class="topic">
 <div class="sectionline"><h2>${T('Numerical evidence','數值證據')}</h2><small>${dataTag(i)}</small></div>
 <p>${readings[i][4+Number(zh)]}</p>
 <figure class="instrument">${control}
 <div class="chartbody"><div class="chart"><div class="chartlabel"><b>${signalName(r.s)}</b><span>${fname(state.metric)}</span></div>${bars(i,series)}</div>
 <dl class="readout"><div class="fact"><dt>${axes(i)} ${r.l}</dt><dd title="${r.v[state.metric]}">${fmt(r.v[state.metric])}</dd></div>
 ${r.id?`<div><dt>${mono(r.id)}</dt></div>`:''}
 ${active.slice(1).map(([k,x])=>`<div><dt>${fname(k)}</dt><dd title="${x}">${fmt(x)}</dd></div>`).join('')}
 ${r.n?`<div><dt>${fname('n')}</dt><dd>${fmt(r.n)}</dd></div>`:''}</dl></div>
 ${r.h?hist(r):''}
 <figcaption class="filebar"><span>${mono('workflow/views/'+id(i)+'.json')}</span>${btn('save-series',icon('Download',15)+' CSV','quiet')}</figcaption>
 </figure>
 ${i===2||i===3?rmsTable(r.l,r.s.split('.')[0]):''}
 ${sw?`<h4>${i===15?T('All validation texts','全部驗證文字'):T('Recorded candidates','當時測試的候選')}${i>=13?' · '+labelBranch(b):''}</h4>${candidates}`:''}
 ${shortlist?`<p class="minor">${T('The highlighted format passed both checks. A dash means no separate range check was recorded for that candidate.','標示的格式同時通過兩項檢查。範圍欄的橫線表示沒有該候選的獨立範圍檢查紀錄。')}</p>`:''}

 </section>`;
}

const verdict=v=>({pass:T('Pass','完全通過'),warning:T('Core with caveat','核心正確、有瑕疵'),fail:T('Miss','未答到核心')})[v];
const core=v=>v.rating!=='fail';
function comparison(i){
 const b=state.branch,final=i===27, k=final?b+'_kv'+state.width:expKey(i,b);
 const bank=final?D.final:D.early, ref=final?'origin':'e00', prev=final?b+'_kv8':D.plans[k].parent;
 const list=[...new Set([ref,prev,k])];
 const name=x=>x===ref?T('Original RunQ','原始 RunQ'):final?'KV'+x.split('_kv')[1]:x.split('_')[0].toUpperCase()+' · '+ename(Number(x.slice(1,3)));
 const baseline=i===1?T('Original RunQ · int8 projection weights, floating-point scaling and FP32 cache','原始 RunQ · int8 投影權重、浮點縮放與 FP32 快取'):name(prev)+(i>13?' · '+labelBranch(b):'');
 const delta=i===13?b==='static'?T('Re-encode weighted V as int8 before Wo.','在 Wo 前把 V 加權和重新編成 int8。'):T('Pass the 24-bit result to Wo without an extra int8 encoding.','將 24 位元加權結果直接送進 Wo，不再轉成 int8。'):i===14?(b==='static'?'U0.32':'U0.24')+' · '+pair(changes[i]):(final?'KV8 → KV'+state.width+' · ':'')+pair(changes[i]);
 const q=state.question||1;
 const picked=D.questions[q-1];
 const number=n=>String(n).padStart(2,'0');
 const diff=x=>{
 const before=bank[x],after=bank[k];
 const ids=up=>after.filter((r,j)=>core(r)===up&&core(before[j])!==up).map(r=>r.number);
 const mark=up=>ids(up).map(n=>`<button data-value="${n}" data-select="question" aria-pressed="${q===n}">${number(n)}</button>`).join('')||'—';
 return `<div><span>${T('vs','對照')} ${name(x)}</span><span class="gains">${T('Gained','改善')} ${mark(true)}</span><span class="loss">${T('Lost','退步')} ${mark(false)}</span></div>`;
 };
 const dotCell=a=>`<span class="dot ${a}" title="${verdict(a)}"></span>`;
 return `<section id="answers" class="topic"><div class="sectionline"><h2>${T('Answer comparison','逐題對照')}</h2><small>${T('20 development questions','20 道開發短題')}</small></div>
 ${final?cacheTable():''}
 <p>${T('A pass and a correct core with a minor flaw both count as core-correct. A gain or loss means the same question crossed that boundary, not just a change in phrasing.','完全通過和核心正確但有輕微瑕疵都計入核心正確。改善或退步是同一題跨過這條界線，而非單純改變用詞。')}</p>
 ${final?`<div class="fields">${tabs(T('Wider cache','加寬快取'),'width',state.width,[10,12,16].map(w=>[w,'KV'+w]))}<small>${labelBranch(b)} · ${T('Control: KV8','對照：KV8')}</small></div>`:''}
 <dl class="compared">
 <div><dt>${T('Baseline','比較基準')}</dt><dd>${baseline}</dd></div>
 <div><dt>${T('Same on both paths','相同條件')}</dt><dd>${T('Model weights, development questions and greedy decoding.','模型權重、開發短題與貪婪解碼。')}</dd></div>
 <div><dt>${T('Changed in candidate','這一步的變化')}</dt><dd>${delta}</dd></div>
 </dl>
 <div class="answer-map"><div class="legend">${['pass','warning','fail'].map(a=>`<span>${dotCell(a)}${verdict(a)}</span>`).join('')}</div>
 <div class="dotscroll"><div class="dots">
 <span></span>${Array.from({length:20},(_,j)=>`<button data-select="question" data-value="${j+1}" aria-pressed="${q===j+1}">${number(j+1)}</button>`).join('')}<small>${T('Core','核心')}</small>
 ${list.map(x=>`<b>${name(x)}</b>${bank[x].map((r,j)=>`<button data-select="question" data-value="${j+1}" aria-label="${e(name(x)+' · Q'+(j+1)+' · '+verdict(r.rating))}" aria-pressed="${q===j+1}">${dotCell(r.rating)}</button>`).join('')}<strong>${bank[x].filter(core).length}/20</strong>`).join('')}</div></div>
 <div class="differences">${[...new Set([prev,ref])].map(diff).join('')}</div></div>
 <div class="fields question">${opt(T('Question','題目'),'question',q,D.questions.map((p,j)=>[j+1,pad(j+1)+' · '+p[T('title_en','title_zh')]]))}
 ${ico('prevq','ChevronLeft',T('Previous question','上一題'),q===1?'disabled':'')}${ico('nextq','ChevronRight',T('Next question','下一題'),q===20?'disabled':'')}</div>
 <div class="input-text" lang="en">${e(picked.en)}</div>${zh?`<details><summary>題意中譯</summary><p class="pretext">${e(picked.zh)}</p></details>`:''}
 ${[...list].reverse().map(x=>{const r=bank[x][q-1];return `<details class="response" ${x!==ref||list.length===2?'open':''}><summary><strong>${name(x)}</strong><span>${dotCell(r.rating)} ${verdict(r.rating)}</span>${icon('ChevronDown')}</summary>
 <blockquote lang="en">${e(r.text)}</blockquote><p><b>${T('Review','評讀')}</b> ${e(r.reason[T('en','zh')])}</p></details>`}).join('')}
 <p class="minor">${T('Original response text, shown without translation. The assessment is the recorded human review, not an automatic score.','模型原答保留英文；評語沿用當時的人工評讀，不是自動評分。')}</p></section>`;
}
function cacheTable(){
 return `<p>${T('The first-turn record includes the matched response-budget supplement. Each branch starts from its own KV8 answers. Wider storage does not consistently improve both branches beyond KV10.','本表採用補齊作答長度後的首輪紀錄。兩條分支分別以自己的 KV8 回答作為起點。超過 KV10 後，額外儲存空間未能持續改善兩條分支。')}</p>
 ${tab([T('Core-correct / 20','核心正確 / 20'),'KV8','KV10','KV12','KV16'],['static','direct24'].map(b=>[labelBranch(b),...[8,10,12,16].map(w=>D.final[b+'_kv'+w].filter(core).length)]),'cachetable')}`;
}

function articles(){
 const choice=state.kind==='quality';
 const current=Object.values(D.roster).filter(q=>q.dataset===state.kind);
 if(!current.some(q=>q.question_id===state.art))state.art=current[0].question_id;
 const item=D.roster[state.art];
 const outcomes=D.outcomes.filter(x=>x.question_id===state.art);
 const answer=(q)=>choice?(q.invalid_format?T('Unparsed','無法辨識'):q.score===1?T('Correct','正確'):T('Wrong','錯誤')):({C:T('Correct','正確'),P:T('Partial','部分正確'),W:T('Wrong','錯誤')})[q.label];
 const color=q=>choice?(q.invalid_format?'unknown':q.score?'pass':'fail'):({C:'pass',P:'warning',W:'fail'})[q.label];
 const dist=D.config.map(c=>{
 const r=D.summary[c];
 const parts=choice?[r.mc_right,r.mc_n-r.mc_right-r.mc_unparsed,r.mc_unparsed]:[r.content.C,r.content.P,r.content.W];
 const labels=choice?[T('Correct','正確'),T('Wrong','錯誤'),T('Unparsed','無法辨識')]:[T('Correct','正確'),T('Partial','部分正確'),T('Wrong','錯誤')];
 const bar=`<div class="stacked">${parts.map((x,j)=>`<span class="${(choice?['pass','fail','unknown']:['pass','warning','fail'])[j]}" title="${labels[j]}: ${x}" style="width:${x*100/current.length}%">${x}</span>`).join('')}</div>`;
 return [cfgName(c),bar,choice?r.mc_percent+'%':r.answer_f1_percent.toFixed(2)];
 });
 const labels=choice?[['pass',T('Correct','答對')],['fail',T('Wrong','答錯')],['unknown',T('Unparsed','無法辨識')]]:[['pass',T('Correct','正確')],['warning',T('Partial','部分正確')],['fail',T('Wrong','錯誤')]];
 return `<section id="measurement" class="topic"><h2>${T('One roster, five decoders','相同的長文，5 個配置')}</h2>
 <p>${readings[28][4+Number(zh)]}</p>
 ${tabs(T('Dataset','資料集'),'kind',state.kind,[['quality','QuALITY · 40'],['multifieldqa_en','MultiFieldQA-en · 60']])}
 <div class="legend">${labels.map(([k,v])=>`<span><span class="dot ${k}"></span>${v}</span>`).join('')}</div>
 ${tab([T('Decoder','解碼器'),T('Answers','回答數')+' / '+current.length,choice?T('Accuracy','正確率'):T('Mean F1 / 100','平均 F1 / 100')],dist,'dist')}
 <p>${choice?T('With KV10, each branch answered four more questions correctly than with KV8: 23 to 27 for static int8 and 22 to 26 for direct 24-bit. Original RunQ answered 25 correctly. An unparsed response counts as a miss.','KV8 改為 KV10 後，兩條分支各多答對 4 題。靜態 int8 從 23 題增至 27 題，直接 24-bit 從 22 題增至 26 題，原始 RunQ 則答對 25 題。無法辨識選項的回答計為失分。'):T('All four fixed paths received 44 fully correct ratings out of 60, compared with 42 for RunQ. Raising the cache width decreased mean F1 on the static branch and increased it on the direct branch. F1 measures word overlap, not whether the requested fact is correct.','4 個固定點配置都完整答對 44 題，原始 RunQ 為 42 題。加寬快取後，靜態分支的平均 F1 下降，直接分支則上升。F1 衡量用詞重疊，並不直接判定事實是否正確。')}</p></section>
 <section class="topic" id="answers"><h2>${T('Inspect a question','逐題查看')}</h2>
 <div class="fields">${opt(T('Question ID','題號'),'art',state.art,current.map(r=>r.question_id))}
 <span class="minor">${fmt(item.full_input_tokens)} ${T('input tokens','個輸入詞元')}</span>
 <div class="legend qLegend">${labels.map(([k,v])=>`<span><span class="dot ${k}"></span>${v}</span>`).join('')}</div></div>
 <div class="matrixScroll"><div class="articleMatrix" style="--q:${current.length}">
 <small>${T('Article ID','文章編號')}</small>${current.map(x=>`<span class="qcode ${x.question_id===state.art?'marked':''}">${x.question_id}</span>`).join('')}
 <small class="lenkey">${T('Input length','輸入長度')}<em>0 – 8,192 ${T('tokens','個詞元')}</em></small>${current.map(x=>{
 const title=x.question_id+' · '+fmt(x.full_input_tokens)+' '+T('input tokens','個輸入詞元');
 return `<button class="inputlength" aria-label="${title}" title="${title}" data-select="art" data-value="${x.question_id}" aria-pressed="${state.art===x.question_id}"><i style="height:${100*x.full_input_tokens/8192}%"></i></button>`
 }).join('')}
 ${D.config.map(c=>`<small>${cfgName(c)}</small>${current.map(x=>{
 let a=D.outcomes.find(v=>v.config_id===c&&v.question_id===x.question_id);
 const description=cfgName(c)+' · '+x.question_id+' · '+answer(a);
 return `<button title="${description}" aria-label="${description}" data-select="art" data-value="${x.question_id}" aria-pressed="${state.art===x.question_id}"><span class="dot ${color(a)}"></span></button>`}).join('')}`).join('')}</div></div>
 ${tab([state.art,choice?T('Selected option','選取選項'):T('Answer F1 / 100','單題 F1 / 100'),T('Outcome','結果')],D.config.map(c=>{
 const row=outcomes.find(q=>q.config_id===c);
 return [cfgName(c),choice?row.parsed_label??'—':(row.score*100).toFixed(2),`<span class="dot ${color(row)}"></span> ${answer(row)}`]
 }))}
 <p class="minor">${T('Official ID','官方編號')} · ${mono(item.official_id)}</p>
 <p>${T('Each column is one article. The bar counts the entire input, including the question and instructions, on a common 8,192-token axis. It does not include the response. IDs follow the study roster.','每欄是一篇文章。上方的長條以 8,192 個詞元為共同刻度，表示含題目與作答指示的完整輸入，不含模型生成的回答。題號沿用研究清單。')} ${anchor('access',T('Dataset access','取得資料集'))}</p>
 ${codeBox('python3 runq.py articles --question '+state.art+' --config all --name '+state.art+'-study')}</section>`;
}

function wqExample(){
 const x=D.example, g=x.groups[state.group], scale=x.scales[state.group];
 return `<section class="topic" id="groups"><h2>${T('A row of Wq, group by group','逐組看一列 Wq')}</h2>
 <p>${T('The first token of val_short_umbrella reaches layer 1. Row 0 has 3,072 columns. Its 48 groups of 64 signed byte products share one input scale but use distinct weight scales. This E07 record starts at the signed group sums.','以 val_short_umbrella 第一個詞元在第 1 層的 Wq 第 0 列為例。3,072 欄分為 48 組，每組有 64 個有號 8 位元乘積。各組共用輸入尺度，但權重尺度分開保存。這份第 7 項紀錄從有號組和開始。')}</p>
 <div class="fields">${opt(T('Group','組號'),'group',state.group,x.groups.map(r=>r.group))}<small>${T('Columns','欄位')} ${g.group*64}–${g.group*64+63}</small>${arrow('rtl/row/1/'+g.group,T('Locate these bytes','查看對應位址'))}</div>
 <dl class="equations">
 <div><dt>${T('Input × weight scale','輸入尺度 × 權重尺度')}</dt><dd>${x.input_scale} × ${scale}</dd></div>
 <div><dt>${T('Unsigned coefficient','無號係數')} · U0.32</dt><dd>⌊${x.input_scale} × ${scale} × 2³² + 0.5⌋ = <b>${fmt(g.coefficient_code)}</b></dd></div>
 <div><dt>${T('Stored product','儲存的乘積')}</dt><dd>${fmt(g.group_sum)} × ${fmt(g.coefficient_code)} = <b>${fmt(g.product)}</b></dd></div>
 <div><dt>${T('Group value before encoding','係數編碼前的組值')}</dt><dd>${fmt(g.group_sum)} × ${x.input_scale} × ${scale} ≈ ${(g.group_sum*x.input_scale*scale).toPrecision(10)}</dd></div>
 <div><dt>${T('Reconstructed group','還原的組值')}</dt><dd>${fmt(g.product)} / 2³² ≈ ${(g.product/2**32).toPrecision(10)}</dd></div>
 <div><dt>${T('Group error · absolute','組值絕對誤差')}</dt><dd>|${(g.product/2**32).toPrecision(10)} − (${(g.group_sum*x.input_scale*scale).toPrecision(10)})| ≈ ${Math.abs(g.product/2**32-g.group_sum*x.input_scale*scale).toPrecision(4)}</dd></div></dl>
 <p>${T('Positive coefficients round to the nearest code, with halves rounded up. The code shown fits the unsigned interval 0 to 4,294,967,295. A hardware multiplier must zero-extend it before multiplying by a signed group sum.','正係數取最近的整數，恰好一半時往上取整。這筆編碼在 0 至 4,294,967,295 的無號範圍內。硬體須先為係數補上前導零，再與有號組和相乘。')}</p>
 <details><summary>${T('All 48 recorded group products','查看全部 48 組乘積')}</summary>
 ${tab([T('Group','組'),T('Signed sum','有號組和'),'U0.32',T('Product','乘積')],x.groups.map(g=>[g.group,fmt(g.group_sum),fmt(g.coefficient_code),fmt(g.product)]),'measure')}</details>
 <p>${T('Adding all 48 products gives','將 48 組乘積相加得到')} <b>−247,713,643</b>. ${T('Before E08 narrowing, the recorded output is','在第 8 項縮窄前，紀錄中的輸出為')} ${mono(x.output)}. ${T('The recorded reference for the same row is','同一列的參考值為')} ${mono(x.reference)}. ${T('These group sums do not contain the original 3,072 activation codes.','組和並未保存原本的 3,072 個激活編碼。')}</p></section>`;
}
function sourceBox(i,b){
 const x=D.lessons[i-1], s=x.sources[editionFor(b)];
 return `<div class="src"><div class="sectionline"><b>${mono(x.symbol)}</b>${btn('source',icon('CodeXml',15)+T('Read C','讀取 C 原碼'),'quiet',`data-step="${i}" data-branch="${b}"`)}</div><span>${fileLink(s.path,s.line,mono(s.path+':'+s.line))}</span></div>`;
}
function stepsCode(i){
 const b=state.branch;
 const k=expKey(i,b,state.width);
 const plan=D.plans[k];
 const bank=i<=26&&i>=13?' --bank validation':'';
 const cmd=i===28?'python3 runq.py articles --question q002 --config all --name toy-shop':
 'python3 runq.py stages --step '+i+bank+' --case 1 --name '+id(i)+'-one';
 return `<section id="implementation" class="topic">
 <h2>${T('Implementation','實作位置')}</h2><p>${pair(D.lessons[i-1].hardware)}</p>
 ${sourceBox(i,b)}
 <div class="guideLinks">${anchor("code/"+editionFor(b)+"/"+moduleFor(D.lessons[i-1],b),T("Follow this module in C","在 C 導讀追蹤這個模組"))}${plan?.source?fileLink(plan.source,0,T("Archived stage C","當時的 C 程式")):""}</div>
 <p class="minor">${[15,17,21].includes(i)?T('In all four configurations RUNQ_R22_MASK = 3 selects the consolidated residual path. A fallback inside the file is not an additional RTL block.','4 份設定中的 RUNQ_R22_MASK 都為 3，會使用整合後的殘差路徑。檔案內的備用分支不是另一個必做的 RTL 模組。'):T('This excerpt shows the final KV10 edition of the selected Wo branch, not an intermediate or wider-cache trial. The original stage is listed separately.','此處節錄該 Wo 分支的最終 KV10 程式，並非各階段當時的版本或更寬快取試驗。當時的程式另列於下方。')}</p>
 <details><summary>${T('Source files and reproduction commands','來源檔案與重現指令')}</summary>
 ${i===16?`<p class="minor">${T('This guide follows the embedding16 record used before E17. The separate entry16 trial is catalogued in workflow/evidence/e16/earlier-entry-index.json and is not the comparison shown here.','本章採用接續至 E17 的 embedding16 紀錄。另一次 entry16 嘗試列在 workflow/evidence/e16/earlier-entry-index.json，沒有混入本章比較。')}</p>`:''}<dl class="paths">${[
 [T('Recorded evidence','實驗紀錄'),[...D.refs[i].map(r=>r.file),...(i===28?[]:['workflow/views/'+id(i)+'.json'])]],
 [T('Stage snapshot','階段快照'),plan?[plan.source,plan.review]:[]],
 [T('Research recipes · text only','研究腳本 · 僅供閱讀'),D.recipes[i]]].filter(x=>x[1].length).map(([label,list])=>`<div><dt>${label}</dt><dd>${list.map(mono).join('<br>')}</dd></div>`).join('')}</dl>
 <p>${T('To read the archived decision without running the model:','僅讀取封存的決策，不執行推論：')}</p>
 ${codeBox('python3 runq.py replay --step '+i)}
 <p>${T('A new run requires authorized inputs. This command executes the selected stage paths for one case, not every historical candidate sweep.','新推論須先取得授權檔案。這個指令用單一案例執行該階段保留的路徑，不會重跑所有歷史候選。')} ${anchor('reproduce',T('Setup','環境設定'))}</p>
 ${codeBox(cmd)}</details></section>`;
}

function recordedRow(){
 // The running values illustrate the two rounding schedules on one saved row.
 let total=0, ref=0;
 const rows=D.row0.groups.map(g=>{
  total+=g.product;
  ref=Math.fround(ref+Math.fround(g.product/2**32));
  return [g.group,fmt(g.group_sum),fmt(g.coefficient_code),fmt(g.product),fmt(total),
          (total/2**32).toPrecision(10),ref.toPrecision(10)];
 });
 return `<details class="walkDetail"><summary>${T('Layer 0 · All 48 groups and running sums','第 0 層 · 48 組乘積與兩種逐步累加結果')}</summary>
 <p class="minor">${T('The first four columns come from the recorded row. The last three illustrate accumulation: the integer total, its value divided by 2³², and the FP32 sum with each addition rounded.','前四欄是原紀錄；後三欄以該列示範逐步累加，依序為整數和、整數和除以 2³² 的代表值，以及每步都取整的浮點和。')}</p>
 ${tab([T('Group','組'),T('Sum','組和'),'U0.32',T('Product','乘積'),'ΣP','ΣP ÷ 2³²',T('FP32 sum','浮點和')],rows,'measure')}</details>`;
}
function worked(i,w){
 const selected=state.workstep, count=w.steps.length;
 const pending=selected>0&&selected<count;
 const label=T('Steps in the example','算例步驟');
 const choices=[[0,T('All steps','全部步驟')],...w.steps.map((_,j)=>[j+1,j+1])];
 const controls=`<div class="workControls">${tabs(label,'workstep',selected,choices)}
 ${selected?`<div>${ico('prevstep','ChevronLeft',T('Previous step','上一步'),selected===1?'disabled':'')}${ico('nextstep','ChevronRight',T('Next step','下一步'),selected===count?'disabled':'')}</div>`:''}</div>`;
 const math=s=>s.split('\n').map(l=>`<span>${e(l)}</span>`).join('');
 return `<section id="example" class="topic worked" aria-labelledby="caseTitle">
 <div class="caseMeta"><span>${pair(caseTypes[w.kind])}</span>${i>=13&&i<=27?`<b>${labelBranch(state.branch)}</b>`:''}</div>
 <h2 id="caseTitle">${e(pair(w.title))}</h2>
 <p class="caseInput">${e(pair(w.source))}</p>
 ${controls}<ol class="walk" aria-live="polite" aria-label="${label}">
 ${w.steps.map((r,j)=>`<li value="${j+1}" ${selected&&selected!==j+1?'hidden':''}>
 <span class="walkNum" aria-hidden="true">${pad(j+1)}</span>
 <div class="walkBody"><h3>${e(pair(r.heading))}</h3>
 <div class="workedPair"><div class="working">${math(Array.isArray(r.math)?pair(r.math):r.math)}</div>
 <p>${e(pair(r.why))}</p></div></div></li>`).join('')}</ol>
 ${pending?`<button class="lessonLink continueStep" data-act="continue-step">${T('Next','下一步')} · ${e(pair(w.steps[selected].heading))} ${icon('ArrowRight',16)}</button>`:''}
 <div class="caseResult" ${pending?'hidden':''}>
 <p class="guideRead">${e(pair(w.finding))}</p>${i===7?recordedRow():''}
 ${i===27?`<button class="lessonLink" data-act="paired">${T('Read the two saved responses','對照這兩份原答')} ${icon('ChevronDown',16)}</button>`:''}
 ${i===28?`<div class="recordLinks">${['q002','q022'].map(q=>`<button class="lessonLink" data-act="paired" data-value="${q}">${T('Inspect','對照')} ${q} ${icon('ChevronDown',16)}</button>`).join('')}</div>`:''}
 </div></section>`;
}
function lesson(i){
 const p=phaseFor(i),x=D.lessons[i-1],b=state.branch,w=walkthrough(i,b);
 const next=n=>id(n)+(n>=13&&n<=27?'/'+b:'');
 const items=[['example',T('Example','算例')],['measurement',T('Evidence','量測')],['answers',T('Answers','作答')],['decision',T('Decision','決策')],['implementation',T('Source','程式')]];
 const flow=zh?[
 [],['K、V','編碼','KV8'],['x','RMSNorm','正規化後的 x'],['∑ x²','倒平方根查表','增益'],['RMSNorm','逐層縮放','QKV · W1/W3'],['固定點 x','乘上倒數','int8'],['輸入與權重尺度','U0.32','組和係數'],['64 項乘加','× U0.32','整列累加'],['整列累加','取整、截限','Q、K'],['Q、K','cos、sin','旋轉後的 Q、K'],['Q 與 K','點積 / √128','分數'],['分數','指數與倒數','權重'],['權重 × V','加總','有號 24 位元'],['V 加權和','int8 或 24 位元','Wo'],['整數組和','U0.32 或 U0.24','整列累加'],['殘差與 Wo','對齊','h'],['詞元編號','嵌入乘積','正規化與殘差'],['第一次殘差','分流','前饋正規化與殘差'],['前饋正規化','W1、W3','兩個向量'],['SiLU(W1)','× W3','閘控向量'],['8,192 個編碼','128 組','3,072 個編碼'],['h 與 W2','對齊','層輸出'],['兩次加法','40 或 48 位元','有號 40 位元'],['殘差 2','兩種對齊','下一層'],['K、V','乘上倒數','快取編碼'],['第 27 層','最終 RMSNorm','分類器輸入'],['128,256 列','選最高分','詞元編號'],['2 條分支','8、10、12、16','4 個配置'],['40 + 60 題','各 5 個版本','500 份回答']
 ][i]:x.flow;
 return `<article class="lesson ${b==='direct24'&&i>=13&&i<=27?'direct':''}">
 <div class="eyebrow">${T('Experiment','實驗')} ${pad(i)} <span> / 28</span><i></i> ${phaseName(phaseInfo[p])}</div>
 <h1>${e(pair(x.title))}</h1><p class="intro">${e(pair(w.intro))}</p>
 <div class="stream">${flow.map(s=>`<strong>${e(s)}</strong>`).join(''+icon('ArrowRight',21))}</div>
 <p class="caseMethod">${e(pair(w.method))}</p>
 <nav class="jump">${i>=13&&i<=27?branchTabs(b):''}<div class="jumps">${items.map(([name,t])=>`<button data-jump="${name}">${t}</button>`).join('')}</div></nav>
 ${worked(i,w)}
 ${i===28?articles():measure(i)+(i===7?wqExample():'')+comparison(i)}
 <section id="decision" class="topic inference ${i===11?'warn':''}">
 <h2>${i===11?T('Retained with a limitation','沿用，但保留限制'):i===28?T('What the comparison establishes','這批資料能說明的事'):T('Design decision','設計選擇')}</h2>
 <p class="takeaway">${e(pair(x.decision))}</p></section>
 ${stepsCode(i)}
 <div class="transition"><strong>${i===28?T('RTL handoff','RTL 交接'):T('Up next','接下來')}</strong>${e(pair(w.next))}</div>
 ${footer(i===1?['experiments',T('Index','實驗索引')]:[next(i-1),pad(i-1)+' · '+ename(i-1)],i===28?['config',navList()[2][2]]:[next(i+1),pad(i+1)+' · '+ename(i+1)])}</article>`;
}
